//! The conversation store: one JSON file per conversation in
//! `<data dir>/conversations/<id>.json`. Files are written
//! atomically (temp file + rename) so a crash mid-write never
//! leaves a half-written conversation behind.

use std::fs;
use std::path::{Path, PathBuf};

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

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

/// The store, rooted at `<data dir>/conversations/`.
#[derive(Debug, Clone)]
pub struct ConversationStore {
    dir: PathBuf,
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

    fn save(&self, conv: &Conversation) -> Result<()> {
        let path = self.file_path(&conv.id)?;
        let text = serde_json::to_string_pretty(conv).map_err(|e| {
            FalconError::Internal(format!("failed to render conversation JSON: {e}"))
        })?;
        // Write to a temp file in the same directory, then rename:
        // readers never see a partial file.
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, text).map_err(|e| FalconError::Io {
            path: Some(tmp.clone()),
            source: e,
        })?;
        fs::rename(&tmp, &path).map_err(|e| FalconError::Io {
            path: Some(path.clone()),
            source: e,
        })?;
        Ok(())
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

    /// Append one message, bumping `updated_unix`.
    pub fn append(&self, id: &str, message: Message) -> Result<Conversation> {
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

    /// Case-insensitive substring search over the title and all
    /// message content, newest first.
    pub fn search(&self, query: &str) -> Result<Vec<Conversation>> {
        let needle = query.to_lowercase();
        Ok(self
            .list()?
            .into_iter()
            .filter(|c| {
                c.title.to_lowercase().contains(&needle)
                    || c.messages
                        .iter()
                        .any(|m| m.content.to_lowercase().contains(&needle))
            })
            .collect())
    }

    /// Delete a conversation. Returns `true` when one existed.
    pub fn delete(&self, id: &str) -> Result<bool> {
        let path = self.file_path(id)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(FalconError::Io {
                path: Some(path),
                source: e,
            }),
        }
    }

    /// Star or unstar a conversation.
    pub fn set_starred(&self, id: &str, starred: bool) -> Result<Conversation> {
        let mut conv = self
            .get(id)?
            .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
        conv.starred = starred;
        conv.updated_unix = now_unix();
        self.save(&conv)?;
        Ok(conv)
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
    fn corrupt_file_is_skipped_by_list_not_fatal() {
        let (_dir, store) = store();
        let conv = store.create("m", "good").unwrap();
        fs::write(store.dir.join("bad.json"), "{not json").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, conv.id);
    }
}
