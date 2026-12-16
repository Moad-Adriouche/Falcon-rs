//! Run history: one JSON object per line in
//! `<data dir>/runs.jsonl`, newest run last in the file. The file
//! never exceeds 2000 lines: appends past the cap trim the oldest
//! lines in batches (see `TRIM_BATCH`), so the steady state is a
//! plain append and the file oscillates between
//! `MAX_RUN_LINES - TRIM_BATCH + 1` and `MAX_RUN_LINES` lines. A
//! malformed line is skipped on read, never fatal, and is kept
//! as-is by a trim until it ages out like any other line.
//!
//! Writers serialize on a lock file (`runs.lock`) next to the
//! history file, so parallel writers (two generations finishing
//! at once, server plus CLI, test threads) cannot lose records
//! to a read-modify-write race. The lock carries an ownership
//! token plus the owner pid and, on Linux, the owner process
//! start time, so a stolen-and-recreated lock is never deleted
//! by its previous owner and a recycled pid does not make a dead
//! owner's lock look live; see `crate::file_lock`. A writer that
//! cannot take the lock in time appends without it rather than
//! dropping the record, and never trims unlocked.
//!
//! Append cost does not grow with the file. The line count is
//! cached in process against the file's length, mtime and inode,
//! so repeat appends from a long-lived process (the server) are
//! a stat plus one append plus fsync. On a cache miss (first
//! append, another process wrote, the file was replaced) only a
//! bounded tail is read: enough lines to decide the cap and, when
//! trimming, the lines that survive. The whole file is read only
//! when it is smaller than that tail. `list_runs` reads a tail
//! sized to the limit and grows it only while malformed lines
//! leave the limit unfilled, so listing the newest runs of a
//! large or externally bloated file stays bounded too.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::file_lock::{FileLock, LockOutcome, acquire as acquire_file_lock, atomic_write_bytes};
use crate::{new_id, now_unix};

/// Maximum lines kept in `runs.jsonl`. The file never holds
/// more than this after a locked append.
pub const MAX_RUN_LINES: usize = 2000;

/// Lines dropped per trim beyond the one that crossed the cap.
/// Trimming rewrites the surviving lines, so doing it one line
/// at a time would rewrite the whole file on every append once
/// the cap is reached. Batching keeps at least
/// `MAX_RUN_LINES - TRIM_BATCH + 1` lines at all times and makes
/// only one append in `TRIM_BATCH` pay the rewrite.
const TRIM_BATCH: usize = 100;

/// How long to wait for another writer before falling back
/// to an unlocked append.
const LOCK_WAIT: Duration = Duration::from_secs(10);
/// A lock older than this is stale when its owner pid cannot
/// be verified (non-Linux, or an unreadable lock file).
const LOCK_STALE_AFTER: Duration = Duration::from_secs(120);

/// First tail chunk for bounded reads. Typical record lines are
/// a few hundred bytes, so this covers a few hundred lines; the
/// chunk doubles only when more lines are needed.
const TAIL_CHUNK_MIN: u64 = 64 * 1024;
const TAIL_CHUNK_MAX: u64 = 1024 * 1024;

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
    /// Id of the parent run, for a delegated child run. `None`
    /// for a top-level run. Serde-default, so history written
    /// before delegation existed still parses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// Mission the run belonged to, when it ran as one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission: Option<String>,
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
            parent_id: None,
            mission: None,
        }
    }
}

fn runs_path(data_dir: &Path) -> PathBuf {
    data_dir.join("runs.jsonl")
}

fn lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("runs.lock")
}

fn io_err(path: &Path, source: std::io::Error) -> FalconError {
    FalconError::Io {
        path: Some(path.to_path_buf()),
        source,
    }
}

/// Take the writer lock, waiting briefly for another writer.
/// Returns `None` when the lock could not be taken in time or
/// the lock file itself failed; the caller then appends without
/// it rather than dropping the record.
fn acquire_lock(path: &Path) -> Option<FileLock> {
    acquire_lock_with(path, LOCK_WAIT)
}

fn acquire_lock_with(path: &Path, wait: Duration) -> Option<FileLock> {
    match acquire_file_lock(path, wait, LOCK_STALE_AFTER) {
        Ok(LockOutcome::Acquired(guard)) => Some(guard),
        Ok(LockOutcome::TimedOut) | Err(_) => None,
    }
}

/// A tail slice of the history file: `buf` holds the bytes
/// `[start, file_len)`. `start == 0` means the whole file.
struct Tail {
    buf: Vec<u8>,
    start: u64,
}

/// Read the last `chunk` bytes of the file, or the whole file
/// when it is smaller. `None` when the file does not exist.
fn read_tail_chunk(path: &Path, chunk: u64) -> Result<Option<Tail>> {
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(path, e)),
    };
    let len = file.metadata().map_err(|e| io_err(path, e))?.len();
    let start = len.saturating_sub(chunk.max(1));
    let mut buf = vec![0u8; (len - start) as usize];
    file.seek(SeekFrom::Start(start))
        .and_then(|_| file.read_exact(&mut buf))
        .map_err(|e| io_err(path, e))?;
    Ok(Some(Tail { buf, start }))
}

/// Complete lines in a tail buffer, oldest first, without their
/// newline. When the buffer does not start at the beginning of
/// the file, the first partial line is dropped. A final line
/// without a trailing newline still counts; empty lines count,
/// matching the line cap. Works on bytes, so a line that is not
/// valid UTF-8 is one malformed line, not a failed read.
fn line_slices(buf: &[u8], at_bof: bool) -> Vec<&[u8]> {
    let buf = if at_bof {
        buf
    } else {
        match buf.iter().position(|b| *b == b'\n') {
            Some(pos) => &buf[pos + 1..],
            None => return Vec::new(),
        }
    };
    if buf.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<&[u8]> = buf.split(|b| *b == b'\n').collect();
    if buf.ends_with(b"\n") {
        // The piece after the final newline is not a line.
        lines.pop();
    }
    lines
}

/// Initial tail size for a read that wants about `want_lines`
/// lines, clamped so a small limit stays a small read and a
/// huge limit does not preallocate the file.
fn initial_chunk(want_lines: usize) -> u64 {
    (want_lines as u64)
        .saturating_mul(256)
        .clamp(TAIL_CHUNK_MIN, TAIL_CHUNK_MAX)
}

/// Read a tail holding at least `want_lines` complete lines, or
/// the whole file when it has fewer. The chunk doubles until
/// enough lines are in hand, so the read stays proportional to
/// the lines wanted, not the file size. `None` when the file
/// does not exist.
fn read_tail_lines(path: &Path, want_lines: usize) -> Result<Option<Tail>> {
    let mut chunk = initial_chunk(want_lines);
    loop {
        let Some(tail) = read_tail_chunk(path, chunk)? else {
            return Ok(None);
        };
        if tail.start == 0 || line_slices(&tail.buf, false).len() >= want_lines {
            return Ok(Some(tail));
        }
        chunk = chunk.saturating_mul(2);
    }
}

// In-process line-count cache. Keyed by the history path as
// spelled by the caller, validated against length, mtime and
// inode under the writer lock before it is trusted. Another
// process appending changes the length, a trim replaces the
// inode, and an external rewrite changes at least one of the
// three in every realistic case; the residual miss is an
// in-place rewrite with identical length inside one mtime tick,
// which can leave the count stale until the next size change.
// The map is cleared rather than grown past a bound, since
// per-account data dirs could otherwise accumulate entries.
#[derive(Clone)]
struct CachedCount {
    len: u64,
    modified: Option<SystemTime>,
    file_id: Option<(u64, u64)>,
    count: usize,
    ends_with_newline: bool,
}

static COUNT_CACHE: Mutex<Option<HashMap<PathBuf, CachedCount>>> = Mutex::new(None);
const COUNT_CACHE_MAX: usize = 64;

#[cfg(unix)]
fn file_id_of(meta: &fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((meta.dev(), meta.ino()))
}

#[cfg(not(unix))]
fn file_id_of(_meta: &fs::Metadata) -> Option<(u64, u64)> {
    None
}

fn cache_lookup(path: &Path, meta: &fs::Metadata) -> Option<CachedCount> {
    let guard = COUNT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cached = guard.as_ref()?.get(path)?;
    let matches = cached.len == meta.len()
        && cached.modified == meta.modified().ok()
        && cached.file_id == file_id_of(meta);
    matches.then(|| cached.clone())
}

fn cache_store(path: &Path, count: usize) {
    // Stat after the write so the fingerprint describes the
    // file the count was computed for. A failed stat just means
    // the next append recounts from a tail read.
    let Ok(meta) = fs::metadata(path) else {
        cache_invalidate(path);
        return;
    };
    let mut guard = COUNT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if map.len() >= COUNT_CACHE_MAX && !map.contains_key(path) {
        map.clear();
    }
    map.insert(
        path.to_path_buf(),
        CachedCount {
            len: meta.len(),
            modified: meta.modified().ok(),
            file_id: file_id_of(&meta),
            count,
            // Every write path here ends the file with a newline.
            ends_with_newline: true,
        },
    );
}

fn cache_invalidate(path: &Path) {
    let mut guard = COUNT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.remove(path);
    }
}

/// Append `line` plus newline in one write, preceded by a
/// separator newline when the file does not end with one (a
/// crash mid-append or an external edit can leave a partial
/// last line; without the separator the new record would merge
/// into it and both would be lost). The append is fsynced
/// before returning, so a recorded run survives a crash.
fn append_line(path: &Path, line: &str, needs_separator: bool) -> Result<()> {
    let mut bytes = Vec::with_capacity(line.len() + 2);
    if needs_separator {
        bytes.push(b'\n');
    }
    bytes.extend_from_slice(line.as_bytes());
    bytes.push(b'\n');
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| io_err(path, e))?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_data())
        .map_err(|e| io_err(path, e))
}

/// Rewrite the file with the newest `keep` lines from `tail`
/// plus the new record, through a unique temp file, fsync and
/// rename. Returns the new line count.
fn trim_and_append(path: &Path, tail: &Tail, keep: usize, line: &str) -> Result<usize> {
    let lines = line_slices(&tail.buf, tail.start == 0);
    let kept = &lines[lines.len().saturating_sub(keep)..];
    let mut bytes = Vec::with_capacity(tail.buf.len() + line.len() + 1);
    for kept_line in kept {
        bytes.extend_from_slice(kept_line);
        bytes.push(b'\n');
    }
    bytes.extend_from_slice(line.as_bytes());
    bytes.push(b'\n');
    atomic_write_bytes(path, &bytes)?;
    Ok(kept.len() + 1)
}

/// Append a record, dropping the oldest lines past the cap.
/// Creates the data dir and the file when needed.
pub fn record_run(data_dir: &Path, record: &RunRecord) -> Result<()> {
    let path = runs_path(data_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    }
    let line = serde_json::to_string(record)
        .map_err(|e| FalconError::Internal(format!("failed to render run record JSON: {e}")))?;
    // Serialize writers. The lock is held for the whole
    // count-and-append, so a trim cannot drop a record another
    // writer appended a moment earlier.
    let Some(_lock) = acquire_lock(&lock_path(data_dir)) else {
        // No lock: append only, never trim. A rewrite here
        // could drop a line another writer appended meanwhile;
        // a missed trim just leaves the file over the cap until
        // the next locked write. The separator check is skipped
        // too, since the last byte can change under us; the
        // single write keeps the record itself intact.
        let result = append_line(&path, &line, false);
        cache_invalidate(&path);
        return result;
    };
    let meta = match fs::metadata(&path) {
        Ok(meta) => Some(meta),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(io_err(&path, e)),
    };
    // Decide append versus trim from the cached count when the
    // fingerprint still matches, else from a bounded tail read.
    // A tail that is not the whole file and already holds
    // MAX_RUN_LINES complete lines proves the file is over the
    // cap without counting the rest.
    let (count, ends_with_newline, tail) = match &meta {
        None => (0, true, None),
        Some(meta) => match cache_lookup(&path, meta) {
            Some(cached) => (cached.count, cached.ends_with_newline, None),
            None => {
                let tail = read_tail_lines(&path, MAX_RUN_LINES)?;
                match tail {
                    None => (0, true, None),
                    Some(tail) => {
                        let lines = line_slices(&tail.buf, tail.start == 0).len();
                        let count = if tail.start == 0 {
                            lines
                        } else {
                            // At least one partial line precedes
                            // the tail, so the true count is
                            // past the cap either way.
                            lines + 1
                        };
                        let ends = tail.buf.last() == Some(&b'\n');
                        (count, ends, Some(tail))
                    }
                }
            }
        },
    };
    if count < MAX_RUN_LINES {
        let needs_separator = meta.is_some_and(|m| m.len() > 0) && !ends_with_newline;
        if let Err(e) = append_line(&path, &line, needs_separator) {
            cache_invalidate(&path);
            return Err(e);
        }
        cache_store(&path, count + 1);
        return Ok(());
    }
    // Past the cap: keep the newest lines, then the new one.
    // Reuse the tail already read when there is one; on a cache
    // hit read just the surviving lines.
    let keep = MAX_RUN_LINES - TRIM_BATCH;
    let tail = match tail {
        Some(tail) if line_slices(&tail.buf, tail.start == 0).len() >= keep => tail,
        _ => match read_tail_lines(&path, keep)? {
            Some(tail) => tail,
            // The file vanished under the lock (external
            // delete): start fresh with this record.
            None => {
                append_line(&path, &line, false)?;
                cache_store(&path, 1);
                return Ok(());
            }
        },
    };
    match trim_and_append(&path, &tail, keep, &line) {
        Ok(new_count) => {
            cache_store(&path, new_count);
            Ok(())
        }
        Err(e) => {
            cache_invalidate(&path);
            Err(e)
        }
    }
}

/// Recent runs, newest first, up to `limit` entries. A bad line
/// is skipped, never fatal. Reads a tail sized to `limit`,
/// growing it only while malformed lines leave the limit
/// unfilled and older lines remain.
pub fn list_runs(data_dir: &Path, limit: usize) -> Result<Vec<RunRecord>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let path = runs_path(data_dir);
    let mut chunk = initial_chunk(limit);
    loop {
        let Some(tail) = read_tail_chunk(&path, chunk)? else {
            return Ok(Vec::new());
        };
        let mut runs = Vec::with_capacity(limit.min(MAX_RUN_LINES));
        for line in line_slices(&tail.buf, tail.start == 0).into_iter().rev() {
            if line.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            if let Ok(record) = serde_json::from_slice::<RunRecord>(line) {
                runs.push(record);
                if runs.len() >= limit {
                    break;
                }
            }
        }
        if runs.len() >= limit || tail.start == 0 {
            return Ok(runs);
        }
        chunk = chunk.saturating_mul(2);
    }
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

    /// Seed `n` records directly, started_unix 0..n, without
    /// going through record_run. Throwaway dirs only.
    fn seed(path: &Path, n: usize) {
        let mut text = String::new();
        for i in 0..n {
            let mut r = record("run", "m", i as u32);
            r.started_unix = i as i64;
            text.push_str(&serde_json::to_string(&r).unwrap());
            text.push('\n');
        }
        fs::write(path, text).unwrap();
    }

    fn line_count(path: &Path) -> usize {
        fs::read(path)
            .unwrap()
            .iter()
            .filter(|b| **b == b'\n')
            .count()
    }

    #[test]
    fn record_and_list_round_trip() {
        let dir = dir();
        assert!(list_runs(dir.path(), 10).unwrap().is_empty());
        assert!(list_runs(dir.path(), 0).unwrap().is_empty());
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
        assert!(list_runs(dir.path(), 0).unwrap().is_empty());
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
    fn invalid_utf8_line_is_skipped_not_fatal() {
        let dir = dir();
        let path = runs_path(dir.path());
        let mut bytes = serde_json::to_string(&record("run", "m", 3))
            .unwrap()
            .into_bytes();
        bytes.push(b'\n');
        bytes.extend_from_slice(b"\xff\xfe not utf8\n");
        fs::write(&path, bytes).unwrap();
        // Both listing and appending used to fail on the whole
        // file here; the bad line is one malformed line now.
        assert_eq!(list_runs(dir.path(), 10).unwrap().len(), 1);
        record_run(dir.path(), &record("run", "m", 4)).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].generated_tokens, 4);
    }

    #[test]
    fn append_after_partial_last_line_keeps_both() {
        let dir = dir();
        let path = runs_path(dir.path());
        // A record with no trailing newline, as a crash
        // mid-append or an external edit would leave.
        fs::write(
            &path,
            serde_json::to_string(&record("run", "m", 3)).unwrap(),
        )
        .unwrap();
        record_run(dir.path(), &record("run", "m", 4)).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].generated_tokens, 4);
        assert_eq!(runs[1].generated_tokens, 3);
    }

    #[test]
    fn parallel_writers_lose_no_records() {
        // Concurrent record_run calls must not lose records to
        // a read-modify-write race: eight threads recording 50
        // runs each leave all 400 lines, each id exactly once,
        // and no lock or temp files behind.
        let dir = dir();
        let path = dir.path().to_path_buf();
        let threads = 8;
        let per_thread = 50;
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
        let leftovers: Vec<String> = fs::read_dir(&path)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "runs.jsonl")
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    }

    #[test]
    fn old_history_lines_without_trace_fields_still_parse() {
        let dir = dir();
        let path = runs_path(dir.path());
        // A line in the pre-delegation shape.
        fs::write(
            &path,
            "{\"id\":\"abc\",\"started_unix\":1,\"kind\":\"api\",\
             \"model\":\"qwen\",\"prompt_tokens\":3,\"generated_tokens\":4,\
             \"tokens_per_sec\":null,\"duration_ms\":10,\"outcome\":\"completed\"}\n",
        )
        .unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].parent_id, None);
        assert_eq!(runs[0].mission, None);
        // A child record round-trips its trace fields.
        let mut child = record("api", "coder", 7);
        child.parent_id = Some("abc".to_string());
        child.mission = Some("code".to_string());
        record_run(dir.path(), &child).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs[0].parent_id.as_deref(), Some("abc"));
        assert_eq!(runs[0].mission.as_deref(), Some("code"));
    }

    #[test]
    fn file_never_exceeds_cap_and_trims_in_batches() {
        let dir = dir();
        // Seed past the cap directly, then one append trims
        // back under it in one batch, keeping the newest.
        let path = runs_path(dir.path());
        seed(&path, 2005);
        let mut last = record("run", "m", 9999);
        last.started_unix = 2005;
        record_run(dir.path(), &last).unwrap();
        let after_trim = MAX_RUN_LINES - TRIM_BATCH + 1;
        assert_eq!(line_count(&path), after_trim);
        let runs = list_runs(dir.path(), MAX_RUN_LINES).unwrap();
        assert_eq!(runs.len(), after_trim);
        assert_eq!(runs[0].generated_tokens, 9999);
        // The oldest surviving seeded run is #105: the newest
        // 1900 of 0..2005 were kept.
        assert_eq!(runs[after_trim - 1].started_unix, 105);
        // Appends refill to exactly the cap without trimming,
        // and the next append trims again. The cap is never
        // exceeded at any point.
        for i in 0..(TRIM_BATCH - 1) {
            record_run(dir.path(), &record("run", "m", i as u32)).unwrap();
            assert!(line_count(&path) <= MAX_RUN_LINES);
        }
        assert_eq!(line_count(&path), MAX_RUN_LINES);
        record_run(dir.path(), &record("run", "m", 7777)).unwrap();
        assert_eq!(line_count(&path), after_trim);
        let runs = list_runs(dir.path(), 1).unwrap();
        assert_eq!(runs[0].generated_tokens, 7777);
    }

    #[test]
    fn trim_preserves_malformed_lines_among_the_kept() {
        let dir = dir();
        let path = runs_path(dir.path());
        seed(&path, MAX_RUN_LINES);
        // One malformed line at the very end, inside the kept
        // region of the next trim.
        let mut text = fs::read_to_string(&path).unwrap();
        text.push_str("{broken json\n");
        fs::write(&path, text).unwrap();
        record_run(dir.path(), &record("run", "m", 9999)).unwrap();
        assert_eq!(line_count(&path), MAX_RUN_LINES - TRIM_BATCH + 1);
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("{broken json\n"), "malformed line kept");
        // Listing still skips it and finds the newest record.
        let runs = list_runs(dir.path(), 2).unwrap();
        assert_eq!(runs[0].generated_tokens, 9999);
        assert_eq!(runs[1].started_unix, (MAX_RUN_LINES - 1) as i64);
    }

    #[test]
    fn large_history_append_and_list_stay_bounded_and_correct() {
        let dir = dir();
        let path = runs_path(dir.path());
        // Ten times the cap, as an external writer or an old
        // unbounded build could leave behind.
        seed(&path, 20_000);
        // Listing a few newest must not need the whole file,
        // and must return exactly the newest in order.
        let runs = list_runs(dir.path(), 3).unwrap();
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].started_unix, 19_999);
        assert_eq!(runs[2].started_unix, 19_997);
        // One append trims the bloated file back under the cap,
        // keeping the newest seeded lines plus the new record.
        record_run(dir.path(), &record("run", "m", 9999)).unwrap();
        assert_eq!(line_count(&path), MAX_RUN_LINES - TRIM_BATCH + 1);
        let runs = list_runs(dir.path(), MAX_RUN_LINES).unwrap();
        assert_eq!(runs.len(), MAX_RUN_LINES - TRIM_BATCH + 1);
        assert_eq!(runs[0].generated_tokens, 9999);
        assert_eq!(runs[1].started_unix, 19_999);
        assert_eq!(runs[runs.len() - 1].started_unix, 20_000 - 1900);
    }

    #[test]
    fn list_grows_past_malformed_tail_to_fill_limit() {
        let dir = dir();
        let path = runs_path(dir.path());
        seed(&path, 500);
        // A long malformed tail: the first tail chunk holds no
        // valid records at all, so listing must grow the read
        // until the limit is filled from older lines.
        let mut text = fs::read_to_string(&path).unwrap();
        for _ in 0..5000 {
            text.push_str("{broken json padding padding padding\n");
        }
        fs::write(&path, text).unwrap();
        let runs = list_runs(dir.path(), 5).unwrap();
        assert_eq!(runs.len(), 5);
        assert_eq!(runs[0].started_unix, 499);
        assert_eq!(runs[4].started_unix, 495);
        // A limit past the valid count returns every valid run.
        let runs = list_runs(dir.path(), 10_000).unwrap();
        assert_eq!(runs.len(), 500);
        assert_eq!(runs[499].started_unix, 0);
    }

    #[test]
    fn external_writes_invalidate_the_count_cache() {
        let dir = dir();
        let path = runs_path(dir.path());
        record_run(dir.path(), &record("run", "m", 1)).unwrap();
        record_run(dir.path(), &record("run", "m", 2)).unwrap();
        // Another process appends directly: the length change
        // must invalidate the cached count.
        let mut text = fs::read_to_string(&path).unwrap();
        text.push_str(&serde_json::to_string(&record("run", "m", 3)).unwrap());
        text.push('\n');
        fs::write(&path, text).unwrap();
        record_run(dir.path(), &record("run", "m", 4)).unwrap();
        let runs = list_runs(dir.path(), 10).unwrap();
        assert_eq!(runs.len(), 4);
        assert_eq!(runs[0].generated_tokens, 4);
        // Another process replaces the file with a bloated one
        // (new inode): the next append must trim, not trust a
        // stale small count and append past the cap.
        let replacement = dir.path().join("replacement.jsonl");
        seed(&replacement, 3000);
        fs::rename(&replacement, &path).unwrap();
        record_run(dir.path(), &record("run", "m", 9999)).unwrap();
        assert_eq!(line_count(&path), MAX_RUN_LINES - TRIM_BATCH + 1);
        // And a replacement with a small file must not trigger
        // a spurious trim from a stale large count.
        let replacement = dir.path().join("replacement.jsonl");
        seed(&replacement, 2);
        fs::rename(&replacement, &path).unwrap();
        record_run(dir.path(), &record("run", "m", 5)).unwrap();
        assert_eq!(line_count(&path), 3);
        assert_eq!(list_runs(dir.path(), 10).unwrap().len(), 3);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stale_lock_from_dead_writer_does_not_block_append() {
        let dir = dir();
        // A lock left by a crashed writer, old pid-only format
        // and current format alike, is stolen at once.
        for content in ["4294967295\n", "4294967295\nold-token\n12345\n"] {
            fs::write(lock_path(dir.path()), content).unwrap();
            record_run(dir.path(), &record("run", "m", 1)).unwrap();
            assert!(!lock_path(dir.path()).exists());
        }
        assert_eq!(list_runs(dir.path(), 10).unwrap().len(), 2);
    }

    #[test]
    fn live_lock_is_not_stolen() {
        let dir = dir();
        // Hold the lock ourselves: a second writer in this
        // process must time out rather than steal it. (The
        // record_run fallback after that timeout is the
        // unlocked append in record_run; it is not exercised
        // here because the production wait is 10 seconds.)
        let guard = acquire_lock(&lock_path(dir.path())).expect("lock free");
        assert!(acquire_lock_with(&lock_path(dir.path()), Duration::from_millis(50)).is_none());
        drop(guard);
        assert!(!lock_path(dir.path()).exists());
        record_run(dir.path(), &record("run", "m", 1)).unwrap();
        assert_eq!(list_runs(dir.path(), 10).unwrap().len(), 1);
    }

    /// Manual synthetic measurement, throwaway dir only. Run
    /// with `cargo test -p falcon-history -- --ignored
    /// --nocapture synthetic`. Prints timings; asserts only
    /// correctness, never a duration.
    #[test]
    #[ignore = "manual synthetic measurement"]
    fn synthetic_large_history_measurement() {
        use std::time::Instant;
        let dir = dir();
        let path = runs_path(dir.path());
        seed(&path, 20_000);
        let started = Instant::now();
        for _ in 0..20 {
            assert_eq!(list_runs(dir.path(), 20).unwrap().len(), 20);
        }
        println!(
            "list_runs limit 20 on 20000 lines: {:?} per call",
            started.elapsed() / 20
        );
        // First append trims the bloated file; the next 299 run
        // at the cap, so the batch includes three trim rewrites
        // plus an fsync per append.
        let started = Instant::now();
        for _ in 0..300 {
            record_run(dir.path(), &record("run", "m", 1)).unwrap();
        }
        println!(
            "record_run at cap, 300 appends: {:?} per append",
            started.elapsed() / 300
        );
        assert!(line_count(&path) <= MAX_RUN_LINES);
        // Append growth from empty to past the cap.
        let fresh = tempfile::tempdir().unwrap();
        let started = Instant::now();
        for _ in 0..2500 {
            record_run(fresh.path(), &record("run", "m", 1)).unwrap();
        }
        println!(
            "record_run empty to 2500 appends: {:?} per append",
            started.elapsed() / 2500
        );
        assert!(line_count(&runs_path(fresh.path())) <= MAX_RUN_LINES);
    }
}
