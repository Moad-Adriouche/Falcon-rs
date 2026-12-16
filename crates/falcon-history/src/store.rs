//! The conversation store: one JSON file per conversation in
//! `<data dir>/conversations/<id>.json`. Files are written
//! atomically (unique temp file, fsync, rename, fsync of the
//! directory) so a crash mid-write never leaves a
//! half-written conversation behind. Read-modify-write
//! operations (append, star, delete) hold an advisory lock
//! file per conversation for the whole step, so two processes
//! appending at once keep both messages instead of the second
//! save overwriting the first.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::file_lock::{FileLock, LockOutcome, acquire as acquire_file_lock, atomic_write_bytes};
use crate::{new_id, now_unix};

/// One turn in a conversation. `role` is "system", "user" or
/// "assistant"; anything else is stored as-is, not rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: content.to_string(),
        }
    }
}

/// One saved conversation, as stored on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub model: String,
    #[serde(default)]
    pub project: Option<String>,
    pub created_unix: i64,
    pub updated_unix: i64,
    #[serde(default)]
    pub starred: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
}

/// Most tags one conversation may carry.
pub const MAX_TAGS: usize = 32;
/// Longest single tag, in characters.
pub const MAX_TAG_CHARS: usize = 48;

/// Clean a tag list for storage: trim each tag, drop a leading
/// `#`, drop empties, and dedupe case-insensitively keeping the
/// first spelling. A tag over [`MAX_TAG_CHARS`] characters, a
/// tag with control characters, or more than [`MAX_TAGS`] tags
/// is an error, never a silent truncation.
pub fn normalize_tags(tags: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for raw in tags {
        let tag = raw.trim().trim_start_matches('#').trim();
        if tag.is_empty() {
            continue;
        }
        if tag.chars().count() > MAX_TAG_CHARS {
            return Err(FalconError::Internal(format!(
                "tag '{tag}' is longer than {MAX_TAG_CHARS} characters"
            )));
        }
        if tag.chars().any(|c| c.is_control()) {
            return Err(FalconError::Internal(format!(
                "tag '{tag}' contains control characters"
            )));
        }
        if !out.iter().any(|kept| kept.eq_ignore_ascii_case(tag)) {
            out.push(tag.to_string());
        }
    }
    if out.len() > MAX_TAGS {
        return Err(FalconError::Internal(format!(
            "a conversation may carry at most {MAX_TAGS} tags"
        )));
    }
    Ok(out)
}

/// The store, rooted at `<data dir>/conversations/`.
#[derive(Debug, Clone)]
pub struct ConversationStore {
    dir: PathBuf,
}

// Cross-process write safety. The lock file plus atomic write
// pair lives in `crate::file_lock`, shared with run history.
// The API key store, model registry and MCP registry still
// carry their own copies in other crates.

/// How long a writer waits for the lock before giving up. The
/// critical sections are one small file read plus write, so
/// this is generous; hitting it means something is stuck.
const LOCK_TIMEOUT: Duration = Duration::from_secs(5);
/// Age after which a lock whose owner pid cannot be verified
/// is treated as abandoned. A verified live owner is never
/// stolen from, however old the lock is.
const LOCK_STALE_AFTER: Duration = Duration::from_secs(30);

fn lock_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".lock");
    path.with_file_name(name)
}

/// Hold the conversation lock for `path`, or fail with the
/// stuck-writer message when another holder keeps it past the
/// timeout.
fn lock_conversation(path: &Path) -> Result<FileLock> {
    let lock_path = lock_path_for(path);
    match acquire_file_lock(&lock_path, LOCK_TIMEOUT, LOCK_STALE_AFTER)? {
        LockOutcome::Acquired(guard) => Ok(guard),
        LockOutcome::TimedOut => Err(FalconError::Internal(format!(
            "timed out waiting for the lock on {} ({}); \
             another falcon process may be writing it",
            path.display(),
            lock_path.display()
        ))),
    }
}

/// Write `text` to `path` atomically; see
/// `crate::file_lock::atomic_write_bytes`.
fn atomic_write(path: &Path, text: &str) -> Result<()> {
    atomic_write_bytes(path, text.as_bytes())
}

impl ConversationStore {
    /// Open the store, creating the directory when needed.
    pub fn open(data_dir: &Path) -> Result<Self> {
        let dir = data_dir.join("conversations");
        fs::create_dir_all(&dir).map_err(|e| FalconError::Io {
            path: Some(dir.clone()),
            source: e,
        })?;
        Ok(Self { dir })
    }

    fn file_path(&self, id: &str) -> Result<PathBuf> {
        // Ids are ours (16 hex chars), but a caller-supplied id
        // must never escape the store directory.
        if id.is_empty()
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(FalconError::Internal(format!(
                "invalid conversation id '{id}'"
            )));
        }
        Ok(self.dir.join(format!("{id}.json")))
    }

    /// Atomic write of one conversation. Callers that read
    /// first (append, star) hold the conversation lock across
    /// the read and this write; `create` needs no lock because
    /// the id is freshly generated.
    fn save(&self, conv: &Conversation) -> Result<()> {
        let path = self.file_path(&conv.id)?;
        let text = serde_json::to_string_pretty(conv).map_err(|e| {
            FalconError::Internal(format!("failed to render conversation JSON: {e}"))
        })?;
        atomic_write(&path, &text)
    }

    fn load_file(path: &Path) -> Result<Conversation> {
        let text = fs::read_to_string(path).map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?;
        serde_json::from_str(&text).map_err(|e| {
            FalconError::Internal(format!(
                "failed to parse conversation '{}': {e}",
                path.display()
            ))
        })
    }

    /// Create an empty conversation. `project`, `starred` and
    /// `tags` start unset; set them afterwards when needed.
    pub fn create(&self, model: &str, title: &str) -> Result<Conversation> {
        self.create_with_project(model, title, None)
    }

    /// Create an empty conversation in a project (`None` means
    /// no project). The caller checks the project exists.
    pub fn create_with_project(
        &self,
        model: &str,
        title: &str,
        project: Option<&str>,
    ) -> Result<Conversation> {
        let now = now_unix();
        let conv = Conversation {
            id: new_id(),
            title: title.to_string(),
            model: model.to_string(),
            project: project.map(str::to_string),
            created_unix: now,
            updated_unix: now,
            starred: false,
            tags: Vec::new(),
            messages: Vec::new(),
        };
        self.save(&conv)?;
        Ok(conv)
    }

    /// Append one message, bumping `updated_unix`. The
    /// load-modify-save runs under the conversation lock, so
    /// concurrent appends from two processes both land.
    pub fn append(&self, id: &str, message: Message) -> Result<Conversation> {
        let _lock = lock_conversation(&self.file_path(id)?)?;
        let mut conv = self
            .get(id)?
            .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
        conv.messages.push(message);
        conv.updated_unix = now_unix();
        self.save(&conv)?;
        Ok(conv)
    }

    /// Load one conversation, or `None` when the id is unknown.
    pub fn get(&self, id: &str) -> Result<Option<Conversation>> {
        let path = self.file_path(id)?;
        match fs::read_to_string(&path) {
            Ok(_) => Ok(Some(Self::load_file(&path)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(FalconError::Io {
                path: Some(path),
                source: e,
            }),
        }
    }

    /// All conversations, newest first (by `updated_unix`).
    pub fn list(&self) -> Result<Vec<Conversation>> {
        let mut convs = Vec::new();
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(convs),
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(self.dir.clone()),
                    source: e,
                });
            }
        };
        for entry in entries {
            let entry = entry.map_err(|e| FalconError::Io {
                path: Some(self.dir.clone()),
                source: e,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            // One bad file must not hide the rest; it is logged
            // and skipped, like a bad registry entry.
            match Self::load_file(&path) {
                Ok(conv) => convs.push(conv),
                Err(e) => tracing::warn!("skipping '{}': {e}", path.display()),
            }
        }
        convs.sort_by(|a, b| {
            b.updated_unix
                .cmp(&a.updated_unix)
                .then_with(|| b.created_unix.cmp(&a.created_unix))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(convs)
    }

    /// Conversations for one model, newest first.
    pub fn list_by_model(&self, model: &str) -> Result<Vec<Conversation>> {
        Ok(self
            .list()?
            .into_iter()
            .filter(|c| c.model == model)
            .collect())
    }

    /// Conversations in one project, newest first.
    pub fn list_by_project(&self, project: &str) -> Result<Vec<Conversation>> {
        Ok(self
            .list()?
            .into_iter()
            .filter(|c| c.project.as_deref() == Some(project))
            .collect())
    }

    /// Case-insensitive search, newest first. The query is
    /// split on whitespace and every term must match somewhere
    /// in the title, model, project, tags, or a message role or
    /// body, so "rust borrow" narrows instead of widening. An
    /// empty query matches everything.
    pub fn search(&self, query: &str) -> Result<Vec<Conversation>> {
        let terms: Vec<String> = query
            .split_whitespace()
            .map(|term| term.to_lowercase())
            .collect();
        Ok(self
            .list()?
            .into_iter()
            .filter(|c| {
                terms.iter().all(|term| {
                    c.title.to_lowercase().contains(term)
                        || c.model.to_lowercase().contains(term)
                        || c.project
                            .as_deref()
                            .is_some_and(|p| p.to_lowercase().contains(term))
                        || c.tags.iter().any(|t| t.to_lowercase().contains(term))
                        || c.messages.iter().any(|m| {
                            m.role.to_lowercase().contains(term)
                                || m.content.to_lowercase().contains(term)
                        })
                })
            })
            .collect())
    }

    /// Delete a conversation. Returns `true` when one existed.
    /// Under the conversation lock, so an append racing the
    /// delete either lands first (and is then deleted) or
    /// finds the conversation gone; it never recreates a
    /// deleted conversation from a stale copy.
    pub fn delete(&self, id: &str) -> Result<bool> {
        let path = self.file_path(id)?;
        let _lock = lock_conversation(&path)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(FalconError::Io {
                path: Some(path),
                source: e,
            }),
        }
    }

    /// Locked load-modify-save for metadata edits. `bump`
    /// controls whether `updated_unix` moves: user edits bump
    /// it, bookkeeping such as unassigning a deleted project
    /// does not, so list order survives it.
    fn update(
        &self,
        id: &str,
        bump: bool,
        edit: impl FnOnce(&mut Conversation) -> Result<()>,
    ) -> Result<Conversation> {
        let _lock = lock_conversation(&self.file_path(id)?)?;
        let mut conv = self
            .get(id)?
            .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
        edit(&mut conv)?;
        if bump {
            conv.updated_unix = now_unix();
        }
        self.save(&conv)?;
        Ok(conv)
    }

    /// Star or unstar a conversation, under the conversation
    /// lock so it cannot overwrite a concurrent append.
    pub fn set_starred(&self, id: &str, starred: bool) -> Result<Conversation> {
        self.update(id, true, |conv| {
            conv.starred = starred;
            Ok(())
        })
    }

    /// Replace the tag list, normalized by [`normalize_tags`],
    /// under the conversation lock.
    pub fn set_tags(&self, id: &str, tags: &[String]) -> Result<Conversation> {
        let tags = normalize_tags(tags)?;
        self.update(id, true, |conv| {
            conv.tags = tags;
            Ok(())
        })
    }

    /// Add one tag (a no-op when already present, in any case).
    pub fn add_tag(&self, id: &str, tag: &str) -> Result<Conversation> {
        let tag = tag.to_string();
        self.update(id, true, |conv| {
            let mut tags = conv.tags.clone();
            tags.push(tag);
            conv.tags = normalize_tags(&tags)?;
            Ok(())
        })
    }

    /// Remove one tag, matched case-insensitively. Removing a
    /// tag that is not there is a no-op.
    pub fn remove_tag(&self, id: &str, tag: &str) -> Result<Conversation> {
        let wanted = tag.trim().trim_start_matches('#').trim().to_string();
        self.update(id, true, |conv| {
            conv.tags.retain(|kept| !kept.eq_ignore_ascii_case(&wanted));
            Ok(())
        })
    }

    /// Move a conversation into a project, or out of any
    /// project with `None`. The caller checks the project
    /// exists; the name is stored verbatim. Does not bump
    /// `updated_unix` when `bump` is false, which is what
    /// project deletion uses for the conversations it keeps.
    pub fn set_project(&self, id: &str, project: Option<&str>, bump: bool) -> Result<Conversation> {
        let project = project.map(str::to_string);
        self.update(id, bump, |conv| {
            conv.project = project;
            Ok(())
        })
    }

    /// The conversation as pretty JSON.
    pub fn export_json(&self, id: &str) -> Result<String> {
        let conv = self
            .get(id)?
            .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
        serde_json::to_string_pretty(&conv)
            .map_err(|e| FalconError::Internal(format!("failed to render conversation JSON: {e}")))
    }

    /// The conversation as Markdown: title, metadata, then one
    /// `## role` section per message.
    pub fn export_markdown(&self, id: &str) -> Result<String> {
        let conv = self
            .get(id)?
            .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
        let mut out = String::new();
        out.push_str(&format!("# {}\n\n", conv.title));
        out.push_str(&format!("- model: {}\n", conv.model));
        out.push_str(&format!("- id: {}\n", conv.id));
        if let Some(project) = &conv.project {
            out.push_str(&format!("- project: {project}\n"));
        }
        if !conv.tags.is_empty() {
            out.push_str(&format!("- tags: {}\n", conv.tags.join(", ")));
        }
        if conv.starred {
            out.push_str("- starred: yes\n");
        }
        out.push('\n');
        for message in &conv.messages {
            out.push_str(&format!("## {}\n\n{}\n\n", message.role, message.content));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, ConversationStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ConversationStore::open(dir.path()).unwrap();
        (dir, store)
    }

    #[test]
    fn create_get_round_trip() {
        let (_dir, store) = store();
        let conv = store.create("qwen", "hello").unwrap();
        assert_eq!(conv.id.len(), 16);
        assert!(conv.id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(conv.model, "qwen");
        assert!(!conv.starred);
        assert!(conv.messages.is_empty());
        let back = store.get(&conv.id).unwrap().unwrap();
        assert_eq!(back, conv);
        assert!(store.get("0123456789abcdef").unwrap().is_none());
    }

    #[test]
    fn ids_are_unique() {
        let (_dir, store) = store();
        let a = store.create("m", "a").unwrap();
        let b = store.create("m", "b").unwrap();
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn append_adds_messages_in_order() {
        let (_dir, store) = store();
        let conv = store.create("m", "t").unwrap();
        store.append(&conv.id, Message::new("user", "hi")).unwrap();
        let conv = store
            .append(&conv.id, Message::new("assistant", "hello"))
            .unwrap();
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(conv.messages[0].role, "user");
        assert_eq!(conv.messages[1].content, "hello");
        assert!(
            store
                .append("0123456789abcdef", Message::new("user", "x"))
                .is_err()
        );
    }

    #[test]
    fn list_is_newest_first() {
        let (_dir, store) = store();
        let first = store.create("m", "first").unwrap();
        std::thread::sleep(std::time::Duration::from_secs(1));
        let second = store.create("m", "second").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed[0].id, second.id);
        assert_eq!(listed[1].id, first.id);
        // Appending bumps the older one to the top.
        std::thread::sleep(std::time::Duration::from_secs(1));
        store
            .append(&first.id, Message::new("user", "bump"))
            .unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed[0].id, first.id);
    }

    #[test]
    fn list_by_model_and_project() {
        let (_dir, store) = store();
        let a = store.create("qwen", "a").unwrap();
        store.create("llama", "b").unwrap();
        assert_eq!(store.list_by_model("qwen").unwrap().len(), 1);
        assert_eq!(store.list_by_model("llama").unwrap().len(), 1);
        assert!(store.list_by_model("none").unwrap().is_empty());
        assert!(store.list_by_project("p").unwrap().is_empty());
        // Project is set by editing the stored file for now: no
        // CLI flag sets it yet, so the filter is tested through
        // a conversation whose project was filled in directly.
        let mut conv = store.get(&a.id).unwrap().unwrap();
        conv.project = Some("p".to_string());
        let path = store.dir.join(format!("{}.json", a.id));
        fs::write(&path, serde_json::to_string_pretty(&conv).unwrap()).unwrap();
        let found = store.list_by_project("p").unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, a.id);
    }

    #[test]
    fn search_is_case_insensitive_over_title_and_content() {
        let (_dir, store) = store();
        let a = store.create("m", "Rust questions").unwrap();
        store
            .append(&a.id, Message::new("user", "how do I borrow?"))
            .unwrap();
        let b = store.create("m", "Cooking").unwrap();
        store
            .append(&b.id, Message::new("user", "pasta recipe"))
            .unwrap();
        let found = store.search("RUST").unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, a.id);
        let found = store.search("borrow").unwrap();
        assert_eq!(found.len(), 1);
        let found = store.search("pasta").unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, b.id);
        assert!(store.search("nothing matches").unwrap().is_empty());
    }

    #[test]
    fn delete_removes_only_that_conversation() {
        let (_dir, store) = store();
        let a = store.create("m", "a").unwrap();
        let b = store.create("m", "b").unwrap();
        assert!(store.delete(&a.id).unwrap());
        assert!(!store.delete(&a.id).unwrap());
        assert!(store.get(&a.id).unwrap().is_none());
        assert_eq!(store.list().unwrap().len(), 1);
        assert_eq!(store.list().unwrap()[0].id, b.id);
    }

    #[test]
    fn set_starred_round_trip() {
        let (_dir, store) = store();
        let conv = store.create("m", "t").unwrap();
        let starred = store.set_starred(&conv.id, true).unwrap();
        assert!(starred.starred);
        assert!(store.get(&conv.id).unwrap().unwrap().starred);
        let unstarred = store.set_starred(&conv.id, false).unwrap();
        assert!(!unstarred.starred);
        assert!(store.set_starred("0123456789abcdef", true).is_err());
    }

    #[test]
    fn export_json_is_the_stored_conversation() {
        let (_dir, store) = store();
        let conv = store.create("m", "t").unwrap();
        store.append(&conv.id, Message::new("user", "hi")).unwrap();
        let text = store.export_json(&conv.id).unwrap();
        let back: Conversation = serde_json::from_str(&text).unwrap();
        assert_eq!(back.id, conv.id);
        assert_eq!(back.messages.len(), 1);
        assert!(store.export_json("0123456789abcdef").is_err());
    }

    #[test]
    fn export_markdown_has_title_and_turns() {
        let (_dir, store) = store();
        let conv = store.create("qwen", "My chat").unwrap();
        store
            .append(&conv.id, Message::new("user", "hello"))
            .unwrap();
        store
            .append(&conv.id, Message::new("assistant", "hi there"))
            .unwrap();
        let text = store.export_markdown(&conv.id).unwrap();
        assert!(text.starts_with("# My chat\n"));
        assert!(text.contains("- model: qwen\n"));
        assert!(text.contains("## user\n\nhello\n"));
        assert!(text.contains("## assistant\n\nhi there\n"));
        assert!(store.export_markdown("0123456789abcdef").is_err());
    }

    #[test]
    fn bad_id_cannot_escape_the_store() {
        let (_dir, store) = store();
        assert!(store.get("../registry").is_err());
        assert!(store.get("a/b").is_err());
        assert!(store.delete("../../etc/passwd").is_err());
    }

    #[test]
    fn concurrent_appends_lose_no_messages() {
        // Threads standing in for processes, each with its own
        // store handle on the same directory, appending to one
        // conversation at the same time.
        let (dir, store) = store();
        let conv = store.create("m", "race").unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for n in 0..4 {
            let data_dir = dir.path().to_path_buf();
            let id = conv.id.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                let store = ConversationStore::open(&data_dir).unwrap();
                barrier.wait();
                for i in 0..10 {
                    store
                        .append(&id, Message::new("user", &format!("w{n}-{i}")))
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let back = store.get(&conv.id).unwrap().unwrap();
        assert_eq!(back.messages.len(), 40);
        for n in 0..4 {
            for i in 0..10 {
                assert!(
                    back.messages
                        .iter()
                        .any(|m| m.content == format!("w{n}-{i}")),
                    "missing w{n}-{i}"
                );
            }
        }
        // Star racing appends must not drop messages either,
        // and no temp or lock files are left behind.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let star = {
            let data_dir = dir.path().to_path_buf();
            let id = conv.id.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let store = ConversationStore::open(&data_dir).unwrap();
                barrier.wait();
                for _ in 0..10 {
                    store.set_starred(&id, true).unwrap();
                }
            })
        };
        let append = {
            let data_dir = dir.path().to_path_buf();
            let id = conv.id.clone();
            std::thread::spawn(move || {
                let store = ConversationStore::open(&data_dir).unwrap();
                barrier.wait();
                for i in 0..10 {
                    store
                        .append(&id, Message::new("assistant", &format!("a{i}")))
                        .unwrap();
                }
            })
        };
        star.join().unwrap();
        append.join().unwrap();
        let back = store.get(&conv.id).unwrap().unwrap();
        assert_eq!(back.messages.len(), 50);
        assert!(back.starred);
        let leftovers: Vec<String> = fs::read_dir(&store.dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-") || name.ends_with(".lock"))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
        // Listing sees the one conversation, not the lock or
        // temp names.
        assert_eq!(store.list().unwrap().len(), 1);
    }

    #[test]
    fn tags_normalize_dedupe_and_round_trip() {
        let (_dir, store) = store();
        let conv = store.create("m", "t").unwrap();
        let tagged = store
            .set_tags(
                &conv.id,
                &[
                    " Rust ".to_string(),
                    "#rust".to_string(),
                    "".to_string(),
                    "borrow checker".to_string(),
                ],
            )
            .unwrap();
        assert_eq!(tagged.tags, vec!["Rust", "borrow checker"]);
        assert_eq!(store.get(&conv.id).unwrap().unwrap().tags, tagged.tags);
        let tagged = store.add_tag(&conv.id, "RUST").unwrap();
        assert_eq!(tagged.tags.len(), 2);
        let tagged = store.add_tag(&conv.id, "async").unwrap();
        assert_eq!(tagged.tags.len(), 3);
        let tagged = store.remove_tag(&conv.id, "#Async").unwrap();
        assert_eq!(tagged.tags, vec!["Rust", "borrow checker"]);
        // Limits are errors, not silent truncation.
        let many: Vec<String> = (0..=MAX_TAGS).map(|n| format!("t{n}")).collect();
        assert!(store.set_tags(&conv.id, &many).is_err());
        assert!(
            store
                .set_tags(&conv.id, &["x".repeat(MAX_TAG_CHARS + 1)])
                .is_err()
        );
        assert!(store.set_tags("0123456789abcdef", &[]).is_err());
        // Search reaches tags, model and project, term by term.
        assert_eq!(store.search("borrow").unwrap().len(), 1);
        assert_eq!(store.search("rust borrow").unwrap().len(), 1);
        assert!(store.search("rust pasta").unwrap().is_empty());
        assert_eq!(store.search("").unwrap().len(), 1);
    }

    #[test]
    fn set_project_moves_and_unassigns() {
        let (_dir, store) = store();
        let conv = store.create("m", "t").unwrap();
        let moved = store.set_project(&conv.id, Some("alpha"), true).unwrap();
        assert_eq!(moved.project.as_deref(), Some("alpha"));
        assert_eq!(store.list_by_project("alpha").unwrap().len(), 1);
        assert_eq!(store.search("alpha").unwrap().len(), 1);
        let kept = store.set_project(&conv.id, None, false).unwrap();
        assert!(kept.project.is_none());
        assert_eq!(kept.updated_unix, moved.updated_unix);
        assert!(store.list_by_project("alpha").unwrap().is_empty());
    }

    #[test]
    fn corrupt_file_is_skipped_by_list_not_fatal() {
        let (_dir, store) = store();
        let conv = store.create("m", "good").unwrap();
        fs::write(store.dir.join("bad.json"), "{not json").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, conv.id);
    }
}
