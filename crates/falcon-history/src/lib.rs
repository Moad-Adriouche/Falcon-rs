//! Conversation history and run history.
//!
//! Storage is plain files under the FALCON data dir, no database:
//! one JSON file per conversation in `<data dir>/conversations/`,
//! and one JSON object per line in `<data dir>/runs.jsonl`.

mod file_lock;
pub mod projects;
pub mod runs;
pub mod store;

pub use projects::{Project, ProjectStore, slugify_project_name, validate_project_name};
pub use runs::{RunRecord, list_runs, record_run};
pub use store::{Conversation, ConversationStore, Message, normalize_tags};

/// Seconds since the Unix epoch, or 0 when the clock is broken.
pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// A random 16-hex-char id, from 8 bytes of `/dev/urandom`.
pub fn new_id() -> String {
    let mut bytes = [0u8; 8];
    let read_ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| {
            use std::io::Read;
            f.read_exact(&mut bytes)
        })
        .is_ok();
    if !read_ok {
        // /dev/urandom is missing (not Linux): fall back to time
        // and pid, still unique enough for a local file name.
        // This path is not expected on the target.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        bytes = ((now as u64) ^ ((std::process::id() as u64) << 32)).to_le_bytes();
    }
    let mut out = String::with_capacity(16);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}
