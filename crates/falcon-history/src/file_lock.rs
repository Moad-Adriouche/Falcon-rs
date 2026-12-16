//! Shared advisory lock file and atomic write for this crate.
//!
//! The lock is a file created with `create_new`, so exactly one
//! process (or thread) holds it. The file records the owner pid,
//! a unique ownership token, and on Linux the owner's process
//! start time from `/proc/<pid>/stat`. The start time separates
//! a live owner from a recycled pid: a lock whose pid now belongs
//! to a process started at a different time is stale even though
//! the pid exists. Where the pid cannot be checked (non-Linux,
//! unreadable lock file, old lock files without a start time),
//! the lock file's age decides.
//!
//! Removal is ownership-checked and rename-based. Releasing or
//! stealing first renames the lock file to a unique trash name,
//! then verifies the renamed file is the one that was judged
//! ours or stale (same content, same inode where available)
//! before deleting it. A lock that was taken over in the meantime
//! is therefore never deleted from under its new holder by path
//! alone. The residual race is narrow: if a displaced live lock
//! cannot be restored because a third holder already created the
//! path, two holders can briefly coexist. That needs a steal of
//! a live lock first, which the pid plus start-time check makes
//! a crash-or-clock anomaly rather than a normal path.
//!
//! The API key store, model registry and MCP registry still carry
//! their own copies of this pattern; they live in other crates
//! and are not unified here.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use falcon_core::{FalconError, Result};

use crate::new_id;

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A suffix unique across processes and threads, for lock tokens
/// and temp file names: pid, a per-process counter, and random
/// hex. Two threads in one process never share a temp name.
pub(crate) fn unique_suffix() -> String {
    let n = UNIQUE_COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("{}-{n}-{}", std::process::id(), new_id())
}

fn io_err(path: &Path, source: std::io::Error) -> FalconError {
    FalconError::Io {
        path: Some(path.to_path_buf()),
        source,
    }
}

/// Device plus inode, where the platform exposes them. Used to
/// tell "the same file" apart from "a new file at the same path".
#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn file_id(_path: &Path) -> Option<(u64, u64)> {
    None
}

/// Process start time in clock ticks from `/proc/<pid>/stat`
/// (field 22), on Linux. `None` anywhere else or on any read or
/// parse failure.
#[cfg(target_os = "linux")]
fn proc_start_ticks(pid: u32) -> Option<u64> {
    let text = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The comm field in parentheses may contain spaces and
    // parentheses, so fields are counted from the last ')'.
    // Tokens after it start at field 3 (state), which puts
    // starttime (field 22) at index 19.
    let rest = text.rsplit_once(')')?.1;
    rest.split_whitespace().nth(19)?.parse().ok()
}

#[cfg(not(target_os = "linux"))]
fn proc_start_ticks(_pid: u32) -> Option<u64> {
    None
}

enum ProcState {
    /// The pid exists; carries its start time when readable.
    Alive(Option<u64>),
    /// The pid does not exist.
    Dead,
    /// Existence could not be determined.
    Unknown,
}

#[cfg(target_os = "linux")]
fn proc_state(pid: u32) -> ProcState {
    match fs::metadata(format!("/proc/{pid}")) {
        Ok(_) => ProcState::Alive(proc_start_ticks(pid)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => ProcState::Dead,
        Err(_) => ProcState::Unknown,
    }
}

#[cfg(not(target_os = "linux"))]
fn proc_state(_pid: u32) -> ProcState {
    ProcState::Unknown
}

/// What a lock file says about its owner. Old lock files hold
/// only a pid line; both missing fields stay `None` then.
struct LockInfo {
    pid: Option<u32>,
    start_ticks: Option<u64>,
}

fn parse_lock(text: &str) -> LockInfo {
    let mut lines = text.lines();
    let pid = lines.next().and_then(|l| l.trim().parse::<u32>().ok());
    let _token = lines.next();
    let start_ticks = lines.next().and_then(|l| l.trim().parse::<u64>().ok());
    LockInfo { pid, start_ticks }
}

fn lock_age_exceeds(path: &Path, stale_after: Duration) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .map(|t| t.elapsed().map(|e| e > stale_after).unwrap_or(false))
        .unwrap_or(false)
}

/// True when the lock file at `path`, whose current content is
/// `raw`, belongs to a writer that is no longer running.
///
/// A live pid with a matching start time is never stale, however
/// old the lock is: stealing from a slow but live holder would
/// put two writers in the critical section, while waiting (or
/// the caller's timeout path) only delays one record. Age only
/// decides when the pid cannot be verified, including old lock
/// files that record no start time, where a recycled pid would
/// otherwise block stealing forever.
fn lock_is_stale(path: &Path, raw: &str, stale_after: Duration) -> bool {
    let info = parse_lock(raw);
    if let Some(pid) = info.pid {
        match proc_state(pid) {
            ProcState::Dead => return true,
            ProcState::Alive(start_now) => {
                if let (Some(recorded), Some(now)) = (info.start_ticks, start_now) {
                    // Same pid, different start time: the owner
                    // died and the pid was recycled.
                    return recorded != now;
                }
                // Pid alive but start time unverifiable (old
                // lock file, or stat unreadable): fall through
                // to the age check so a recycled pid cannot
                // wedge the lock forever.
            }
            ProcState::Unknown => {}
        }
    }
    lock_age_exceeds(path, stale_after)
}

/// Rename the file at `path` aside and delete it only when it is
/// still the file described by `expected_raw` and `expected_id`.
/// Returns true when the path was cleared. When the renamed file
/// turns out to be a different (live) lock, it is restored by
/// hard link when the path is still free.
fn remove_if_matches(path: &Path, expected_raw: &str, expected_id: Option<(u64, u64)>) -> bool {
    // Re-check right before the rename to shrink the window in
    // which the file can be swapped under us.
    match fs::read_to_string(path) {
        Ok(raw) if raw == expected_raw => {}
        _ => return false,
    }
    if let Some(id) = expected_id {
        if file_id(path) != Some(id) {
            return false;
        }
    }
    let mut trash_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    trash_name.push(format!(".stale-{}", unique_suffix()));
    let trash = path.with_file_name(trash_name);
    if fs::rename(path, &trash).is_err() {
        // Another waiter moved or removed it first.
        return false;
    }
    let is_expected = fs::read_to_string(&trash).is_ok_and(|raw| raw == expected_raw)
        && expected_id.is_none_or(|id| file_id(&trash) == Some(id));
    if is_expected {
        let _ = fs::remove_file(&trash);
        return true;
    }
    // We displaced a different lock. Put it back if nobody has
    // taken the path in the meantime; either way the trash copy
    // goes, and the displaced holder's own release will see a
    // token mismatch and leave the path alone.
    let _ = fs::hard_link(&trash, path);
    let _ = fs::remove_file(&trash);
    false
}

/// The held lock. Dropping it removes the lock file, but only
/// when the file is still the one this guard created, so a lock
/// that was stolen and recreated is never deleted by its
/// previous owner.
pub(crate) struct FileLock {
    path: PathBuf,
    content: String,
    id: Option<(u64, u64)>,
}

impl Drop for FileLock {
    fn drop(&mut self) {
        remove_if_matches(&self.path, &self.content, self.id);
    }
}

pub(crate) enum LockOutcome {
    Acquired(FileLock),
    TimedOut,
}

/// Take the lock at `path`, waiting up to `timeout` for another
/// holder and stealing locks judged stale (see `lock_is_stale`;
/// `stale_after` bounds the age fallback). A timeout is reported
/// as an outcome, not an error, so callers can choose between
/// failing and proceeding unlocked. Other IO errors are errors.
pub(crate) fn acquire(
    path: &Path,
    timeout: Duration,
    stale_after: Duration,
) -> Result<LockOutcome> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
    }
    let pid = std::process::id();
    let content = format!(
        "{pid}\n{}\n{}\n",
        unique_suffix(),
        proc_start_ticks(pid)
            .map(|t| t.to_string())
            .unwrap_or_default()
    );
    let deadline = Instant::now() + timeout;
    loop {
        match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(mut file) => {
                if let Err(e) = file.write_all(content.as_bytes()) {
                    // A lock file without our token cannot be
                    // ownership-checked on release; do not hold
                    // it.
                    drop(file);
                    let _ = fs::remove_file(path);
                    return Err(io_err(path, e));
                }
                // Best effort: live processes see the token
                // through the page cache either way; the sync
                // only helps the token survive a crash, which
                // the stale check already handles.
                let _ = file.sync_all();
                return Ok(LockOutcome::Acquired(FileLock {
                    path: path.to_path_buf(),
                    content,
                    id: file_id(path),
                }));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if Instant::now() >= deadline {
                    return Ok(LockOutcome::TimedOut);
                }
                match fs::read_to_string(path) {
                    Ok(raw) => {
                        if lock_is_stale(path, &raw, stale_after) {
                            let id = file_id(path);
                            // Whether the steal cleared the path
                            // or another waiter won, retry the
                            // create; the deadline bounds this.
                            remove_if_matches(path, &raw, id);
                            continue;
                        }
                    }
                    // Vanished between create and read: retry.
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    // Unreadable lock file: judge by age alone.
                    Err(_) => {
                        if lock_age_exceeds(path, stale_after) {
                            let id = file_id(path);
                            if let Ok(raw) = fs::read_to_string(path) {
                                remove_if_matches(path, &raw, id);
                                continue;
                            }
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(io_err(path, e)),
        }
    }
}

/// Best-effort fsync of a directory, so a rename inside it
/// survives a crash. Some filesystems and platforms refuse to
/// sync a directory; that is not an error for the caller.
pub(crate) fn sync_dir(dir: &Path) {
    if let Ok(file) = fs::File::open(dir) {
        let _ = file.sync_all();
    }
}

/// Write `bytes` to `path` so readers only ever see the old file
/// or the new one: unique temp file in the same directory (pid,
/// counter and random hex, so concurrent writers never share a
/// temp name), fsync, rename, then fsync the directory so the
/// rename itself survives a crash.
pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp-{}", unique_suffix()));
    let tmp = path.with_file_name(tmp_name);
    let write = |tmp: &Path| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp)
            .map_err(|e| io_err(tmp, e))?;
        file.write_all(bytes).map_err(|e| io_err(tmp, e))?;
        file.sync_all().map_err(|e| io_err(tmp, e))?;
        Ok(())
    };
    if let Err(e) = write(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        io_err(path, e)
    })?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            sync_dir(parent);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock_path(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("thing.lock")
    }

    #[test]
    fn acquire_and_drop_removes_only_own_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_path(&dir);
        let guard = match acquire(&path, Duration::from_secs(1), Duration::from_secs(120)).unwrap()
        {
            LockOutcome::Acquired(guard) => guard,
            LockOutcome::TimedOut => panic!("lock should be free"),
        };
        assert!(path.exists());
        // A second acquirer in the same process (another thread
        // in real use) times out instead of stealing: the owner
        // pid is alive and its start time matches.
        match acquire(&path, Duration::from_millis(50), Duration::from_secs(120)).unwrap() {
            LockOutcome::TimedOut => {}
            LockOutcome::Acquired(_) => panic!("live lock must not be stolen"),
        }
        drop(guard);
        assert!(!path.exists());
    }

    #[test]
    fn stolen_lock_is_not_deleted_by_old_owner() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_path(&dir);
        let guard = match acquire(&path, Duration::from_secs(1), Duration::from_secs(120)).unwrap()
        {
            LockOutcome::Acquired(guard) => guard,
            LockOutcome::TimedOut => panic!("lock should be free"),
        };
        // Simulate a steal plus recreate: the file at the path
        // now belongs to a new holder with a different token.
        fs::remove_file(&path).unwrap();
        fs::write(&path, "4242\nnew-owner-token\n\n").unwrap();
        drop(guard);
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "4242\nnew-owner-token\n\n",
            "old owner must not delete the new holder's lock"
        );
    }

    // Pid liveness is only checkable on Linux; elsewhere the
    // age fallback decides and a fresh dead-owner lock waits.
    #[cfg(target_os = "linux")]
    #[test]
    fn dead_owner_lock_is_stolen() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_path(&dir);
        // A pid that cannot exist, in both the current format
        // and the old pid-only format.
        for content in ["4294967295\nold-token\n12345\n", "4294967295\n"] {
            fs::write(&path, content).unwrap();
            match acquire(&path, Duration::from_secs(1), Duration::from_secs(120)).unwrap() {
                LockOutcome::Acquired(guard) => drop(guard),
                LockOutcome::TimedOut => panic!("dead owner's lock should be stolen"),
            }
            assert!(!path.exists());
            // No trash files left behind by the steal.
            let leftovers: Vec<String> = fs::read_dir(dir.path())
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn recycled_pid_lock_is_stolen_but_live_owner_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_path(&dir);
        let pid = std::process::id();
        // Our pid with a start time that is not ours: the file
        // was left by a previous process whose pid we recycled.
        fs::write(&path, format!("{pid}\nold-token\n1\n")).unwrap();
        match acquire(&path, Duration::from_secs(1), Duration::from_secs(120)).unwrap() {
            LockOutcome::Acquired(guard) => drop(guard),
            LockOutcome::TimedOut => panic!("recycled pid lock should be stolen"),
        }
        // Our pid with our real start time: a live holder (a
        // thread of this process), never stolen.
        let start = proc_start_ticks(pid).expect("linux proc stat");
        fs::write(&path, format!("{pid}\nlive-token\n{start}\n")).unwrap();
        match acquire(&path, Duration::from_millis(50), Duration::from_secs(120)).unwrap() {
            LockOutcome::TimedOut => {}
            LockOutcome::Acquired(_) => panic!("live lock must not be stolen"),
        }
        assert!(path.exists());
    }
}
