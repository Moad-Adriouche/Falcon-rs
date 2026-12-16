//! Process diagnostics: live memory use, uptime, and bounded
//! recent history (errors and backend selections). The history is
//! capped so it cannot grow without limit over a long session.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use falcon_core::locking::LockRecover;
use serde::Serialize;

/// One recorded error: the message (truncated) and when it
/// happened. Paths are the caller's job to redact before recording.
#[derive(Debug, Clone, Serialize)]
pub struct ErrorRecord {
    pub message: String,
    pub at_unix: u64,
}

/// One backend selection: which backend was picked, for which
/// model, and when.
#[derive(Debug, Clone, Serialize)]
pub struct SelectionRecord {
    pub backend: String,
    pub model: String,
    pub at_unix: u64,
}

/// Plain snapshot of the diagnostics, for `GET /metrics` and for
/// tests.
#[derive(Debug, Clone, Serialize)]
pub struct DiagnosticsSnapshot {
    pub uptime_secs: u64,
    /// Process RSS in bytes, from `/proc/self/status`. `None`
    /// when it could not be read: unknown, never guessed.
    pub rss_bytes: Option<u64>,
    /// Open file descriptors, counted from `/proc/self/fd`.
    /// `None` when it could not be read. A count that climbs
    /// across repeated load/unload cycles points at a leak.
    pub open_fds: Option<usize>,
    pub recent_errors: Vec<ErrorRecord>,
    pub recent_selections: Vec<SelectionRecord>,
}

/// Process RSS in bytes, from the `VmRSS` line of
/// `/proc/self/status`. `None` when it cannot be read.
pub fn rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Open file descriptors, counted from `/proc/self/fd`. `None`
/// when the directory cannot be read. Reading the directory
/// opens one fd briefly; the count is taken after that open, so
/// it can read one high on some kernels. Treat it as an
/// approximate gauge, not an exact count.
pub fn open_fds() -> Option<usize> {
    std::fs::read_dir("/proc/self/fd").ok().map(|d| d.count())
}

/// Diagnostics for the process. `Clone` shares the same history.
#[derive(Debug)]
pub struct Diagnostics {
    started_at: Instant,
    max_records: usize,
    errors: Mutex<VecDeque<ErrorRecord>>,
    selections: Mutex<VecDeque<SelectionRecord>>,
}

impl Diagnostics {
    pub fn new(max_records: usize) -> Self {
        Self {
            started_at: Instant::now(),
            max_records: max_records.max(1),
            errors: Mutex::new(VecDeque::new()),
            selections: Mutex::new(VecDeque::new()),
        }
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Record an error message, truncating it so one huge message
    /// cannot bloat the history. Oldest entries drop off the end
    /// once the cap is reached.
    pub fn record_error(&self, message: &str) {
        let mut message = message.to_string();
        if message.len() > 256 {
            message.truncate(256);
        }
        let mut errors = self.errors.lock_recover();
        if errors.len() >= self.max_records {
            errors.pop_front();
        }
        errors.push_back(ErrorRecord {
            message,
            at_unix: now_unix(),
        });
    }

    /// Record a backend selection for a model.
    pub fn record_selection(&self, backend: &str, model: &str) {
        let mut selections = self.selections.lock_recover();
        if selections.len() >= self.max_records {
            selections.pop_front();
        }
        selections.push_back(SelectionRecord {
            backend: backend.to_string(),
            model: model.to_string(),
            at_unix: now_unix(),
        });
    }

    pub fn snapshot(&self) -> DiagnosticsSnapshot {
        DiagnosticsSnapshot {
            uptime_secs: self.uptime_secs(),
            rss_bytes: rss_bytes(),
            open_fds: open_fds(),
            recent_errors: self.errors.lock_recover().iter().cloned().collect(),
            recent_selections: self.selections.lock_recover().iter().cloned().collect(),
        }
    }
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self::new(32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rss_is_a_positive_number_on_linux() {
        let rss = rss_bytes().expect("VmRSS should be readable here");
        assert!(rss > 0);
    }

    #[test]
    fn open_fds_is_a_small_positive_number_on_linux() {
        let fds = open_fds().expect("/proc/self/fd should be readable here");
        assert!(fds > 0, "no open file descriptors at all");
        assert!(fds < 100, "suspiciously many open fds in a test: {fds}");
    }

    #[test]
    fn error_history_is_capped_and_truncates_long_messages() {
        let diagnostics = Diagnostics::new(2);
        diagnostics.record_error("first");
        diagnostics.record_error(&"x".repeat(300));
        diagnostics.record_error("third");
        let snap = diagnostics.snapshot();
        assert_eq!(snap.recent_errors.len(), 2);
        assert_eq!(snap.recent_errors[0].message.len(), 256);
        assert_eq!(snap.recent_errors[1].message, "third");
    }

    #[test]
    fn selection_history_records_backend_and_model() {
        let diagnostics = Diagnostics::new(4);
        diagnostics.record_selection("llama-cpp", "qwen2.5-0.5b");
        let snap = diagnostics.snapshot();
        assert_eq!(snap.recent_selections.len(), 1);
        assert_eq!(snap.recent_selections[0].backend, "llama-cpp");
        assert!(snap.uptime_secs < 60);
    }
}
