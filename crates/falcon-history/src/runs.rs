//! Run history: one JSON object per line in
//! `<data dir>/runs.jsonl`, newest run last in the file. The file
//! is bounded to 2000 lines: on append past the cap, the oldest
//! lines are dropped. A malformed line is skipped on read, never
//! fatal.
//!
//! Writers serialize on a lock file (`runs.lock`) next to the
//! history file, so parallel writers (two generations finishing
//! at once, server plus CLI, test threads) cannot lose records
//! to a read-modify-write race. The common path is a single
//! append; only the trim past the cap rewrites the file, and it
//! does so through a temp file plus rename while holding the
//! lock. A lock left behind by a crashed process is treated as
//! stale once its owner pid is gone (or after two minutes when
//! the pid cannot be checked), so a dead writer never blocks
//! later ones.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::{new_id, now_unix};

/// Maximum lines kept in `runs.jsonl`.
pub const MAX_RUN_LINES: usize = 2000;

/// One recorded generation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: String,
    pub started_unix: i64,
    /// "run", "chat" or "api".
    pub kind: String,
    pub model: String,
    /// Prompt tokens, when the backend reported a count.
    pub prompt_tokens: Option<u32>,
    pub generated_tokens: u32,
    /// Measured generation speed, when it could be computed.
    pub tokens_per_sec: Option<f32>,
    pub duration_ms: u64,
    /// "completed", "cancelled", "unfinished" or "error".
    pub outcome: String,
    /// Error text for outcome "error", else `None`.
    #[serde(default)]
    pub error: Option<String>,
}

impl RunRecord {
    /// A record with a fresh id and start time; fill the rest
    /// from the generation result before recording.
    pub fn new(kind: &str, model: &str) -> Self {
        Self {
            id: new_id(),
            started_unix: now_unix(),
            kind: kind.to_string(),
            model: model.to_string(),
            prompt_tokens: None,
            generated_tokens: 0,
            tokens_per_sec: None,
            duration_ms: 0,
            outcome: "completed".to_string(),
            error: None,
        }
    }
}

fn runs_path(data_dir: &Path) -> PathBuf {
    data_dir.join("runs.jsonl")
}

fn lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("runs.lock")
}

/// How long to wait for another writer before falling back
/// to an unlocked append.
const LOCK_WAIT: Duration = Duration::from_secs(10);
/// A lock older than this is stale when its owner pid cannot
/// be checked (non-Linux, or an unreadable lock file).
const LOCK_STALE_AFTER: Duration = Duration::from_secs(120);

/// The exclusive writer lock, released by removing the lock
/// file when dropped.
struct RunLock {
    path: PathBuf,
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// True when the lock file belongs to a writer that is no
/// longer running. On Linux the owner pid is checked against
/// /proc; anywhere else, or when the pid is unreadable, the
/// lock's age decides.
fn lock_is_stale(path: &Path) -> bool {
    if let Ok(text) = fs::read_to_string(path) {
        if let Ok(pid) = text.trim().parse::<u32>() {
            #[cfg(target_os = "linux")]
            {
                return !Path::new(&format!("/proc/{pid}")).exists();
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = pid;
            }
        }
    }
    fs::metadata(path)
        .and_then(|m| m.modified())
        .map(|t| t.elapsed().map(|e| e > LOCK_STALE_AFTER).unwrap_or(false))
        .unwrap_or(false)
}

/// Take the writer lock, waiting briefly for another writer.
/// Returns `None` when the lock could not be taken in time;
/// the caller then appends without it rather than dropping
/// the record.
fn acquire_lock(path: &Path) -> Option<RunLock> {
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(mut file) => {
                // Best effort: a lock file without a pid is
                // still a lock, it just cannot be stale-checked
                // by pid.
                let _ = writeln!(file, "{}", std::process::id());
                return Some(RunLock {
                    path: path.to_path_buf(),
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if lock_is_stale(path) {
                    let _ = fs::remove_file(path);
                    continue;
                }
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

/// Append a record, dropping the oldest lines past the cap.
/// Creates the data dir and the file when needed.
pub fn record_run(data_dir: &Path, record: &RunRecord) -> Result<()> {
    let path = runs_path(data_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| FalconError::Io {
            path: Some(parent.to_path_buf()),
            source: e,
        })?;
    }
    let line = serde_json::to_string(record)
        .map_err(|e| FalconError::Internal(format!("failed to render run record JSON: {e}")))?;
    // Serialize writers. The lock is held for the whole
    // read-or-append, so a trim cannot drop a record another
    // writer appended a moment earlier.
    let lock = acquire_lock(&lock_path(data_dir));
    let existing = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            return Err(FalconError::Io {
                path: Some(path.clone()),
                source: e,
            });
        }
    };
    let lines: Vec<&str> = existing.lines().collect();
    // Trim only while holding the lock: without it, a rewrite
    // could drop a line another writer appended meanwhile.
    // A missed trim just leaves the file one line over the cap
    // until the next locked write trims it.
    if lock.is_some() && lines.len() >= MAX_RUN_LINES {
        // Past the cap: keep the newest lines, then the new
        // one, so the total stays at the cap. Write through a
        // temp file plus rename, so a reader never sees a
        // half-written file.
        let drop = lines.len() - (MAX_RUN_LINES - 1);
        let mut text = String::new();
        for kept in &lines[drop..] {
            text.push_str(kept);
            text.push('\n');
        }
        text.push_str(&line);
        text.push('\n');
        let tmp = data_dir.join(format!("runs.jsonl.tmp-{}", std::process::id()));
        fs::write(&tmp, text).map_err(|e| FalconError::Io {
            path: Some(tmp.clone()),
            source: e,
        })?;
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(FalconError::Io {
                path: Some(path),
                source: e,
            });
        }
        return Ok(());
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| FalconError::Io {
            path: Some(path.clone()),
            source: e,
        })?;
    file.write_all(line.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .map_err(|e| FalconError::Io {
            path: Some(path),
            source: e,
        })?;
    Ok(())
}

/// Recent runs, newest first, up to `limit` entries. A bad line
/// is skipped, never fatal.
pub fn list_runs(data_dir: &Path, limit: usize) -> Result<Vec<RunRecord>> {
    let path = runs_path(data_dir);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(FalconError::Io {
                path: Some(path),
                source: e,
            });
        }
    };
    let mut runs: Vec<RunRecord> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    runs.reverse();
    runs.truncate(limit);
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn record(kind: &str, model: &str, generated: u32) -> RunRecord {
        let mut r = RunRecord::new(kind, model);
        r.generated_tokens = generated;
        r
    }

    #[test]
    fn record_and_list_round_trip() {
        let dir = dir();
        assert!(list_runs(dir.path(), 10).unwrap().is_empty());
        record_run(dir.path(), &record("run", "qwen", 5)).unwrap();
        record_run(dir.path(), &record("chat", "qwen", 9)).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 2);
        // Newest first.
        assert_eq!(runs[0].generated_tokens, 9);
        assert_eq!(runs[0].kind, "chat");
        assert_eq!(runs[1].generated_tokens, 5);
        let one = list_runs(dir.path(), 1).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].generated_tokens, 9);
    }

    #[test]
    fn record_ids_are_unique_hex() {
        let dir = dir();
        let a = record("run", "m", 1);
        let b = record("run", "m", 1);
        assert_ne!(a.id, b.id);
        assert_eq!(a.id.len(), 16);
        assert!(a.id.chars().all(|c| c.is_ascii_hexdigit()));
        record_run(dir.path(), &a).unwrap();
        record_run(dir.path(), &b).unwrap();
        assert_eq!(list_runs(dir.path(), 10).unwrap().len(), 2);
    }

    #[test]
    fn corrupt_lines_are_skipped() {
        let dir = dir();
        record_run(dir.path(), &record("run", "m", 3)).unwrap();
        let path = runs_path(dir.path());
        let mut text = fs::read_to_string(&path).unwrap();
        text.push_str("{broken json\n");
        text.push('\n');
        fs::write(&path, text).unwrap();
        record_run(dir.path(), &record("run", "m", 4)).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].generated_tokens, 4);
    }

    #[test]
    fn parallel_writers_lose_no_records() {
        // BUG-03 repro: concurrent record_run calls used to
        // lose records to the read-modify-write race. Eight
        // threads recording 25 runs each must leave all 200
        // lines in the file, each id exactly once.
        let dir = dir();
        let path = dir.path().to_path_buf();
        let threads = 8;
        let per_thread = 25;
        std::thread::scope(|s| {
            for _ in 0..threads {
                let path = &path;
                s.spawn(move || {
                    for _ in 0..per_thread {
                        record_run(path, &record("run", "m", 1)).unwrap();
                    }
                });
            }
        });
        let runs = list_runs(&path, threads * per_thread).unwrap();
        assert_eq!(runs.len(), threads * per_thread);
        let mut ids: Vec<&str> = runs.iter().map(|r| r.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), threads * per_thread);
    }

    #[test]
    fn file_is_bounded_at_2000_lines() {
        let dir = dir();
        // Seed 2005 lines directly, then one append must trim
        // the file back to the cap, keeping the newest.
        let path = runs_path(dir.path());
        let mut text = String::new();
        for i in 0..2005 {
            let mut r = record("run", "m", i);
            r.started_unix = i as i64;
            text.push_str(&serde_json::to_string(&r).unwrap());
            text.push('\n');
        }
        fs::write(&path, text).unwrap();
        let mut last = record("run", "m", 9999);
        last.started_unix = 2005;
        record_run(dir.path(), &last).unwrap();
        let lines = fs::read_to_string(&path).unwrap();
        assert_eq!(lines.lines().count(), MAX_RUN_LINES);
        let runs = list_runs(dir.path(), MAX_RUN_LINES).unwrap();
        assert_eq!(runs.len(), MAX_RUN_LINES);
        assert_eq!(runs[0].generated_tokens, 9999);
        // The oldest surviving run is #6 (0..5 dropped).
        assert_eq!(runs[1999].started_unix, 6);
    }
}
