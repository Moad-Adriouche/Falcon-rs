//! Projects: named scoping for sessions and files, not a new
//! engine concept. One directory per project under
//! `<data dir>/projects/<name>/`, holding a single `project.json`
//! (`{name, model, created_unix}`). Conversations point at a
//! project by name; deleting a project deletes its conversations
//! too (see `delete_cascade`).

use std::fs;
use std::path::{Path, PathBuf};

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::file_lock::atomic_write_bytes;
use crate::now_unix;
use crate::store::ConversationStore;

/// One project, as stored in `project.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    /// Model path or registered name from `project create
    /// --model`, stored verbatim; `None` means no default model.
    #[serde(default)]
    pub model: Option<String>,
    pub created_unix: i64,
}

/// A project name is lowercase letters, digits, `-` and `_`
/// only, no spaces. The same rule keeps the name safe as a
/// directory name, so no escaping check is needed elsewhere.
pub fn validate_project_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(FalconError::Internal(
            "project name must not be empty".to_string(),
        ));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err(FalconError::Internal(format!(
            "invalid project name '{name}': use lowercase letters, digits, '-' and '_' only"
        )));
    }
    Ok(())
}

/// Turn free-form user input ("My Project!") into a valid
/// project name ("my-project"), or `None` when nothing usable
/// remains. Callers show the slug back before creating, so the
/// stored name is never a surprise.
pub fn slugify_project_name(input: &str) -> Option<String> {
    let mut slug = String::new();
    for c in input.trim().chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() { None } else { Some(slug) }
}

/// The project store, rooted at `<data dir>/projects/`.
#[derive(Debug, Clone)]
pub struct ProjectStore {
    dir: PathBuf,
}

impl ProjectStore {
    /// Open the store, creating the directory when needed.
    pub fn open(data_dir: &Path) -> Result<Self> {
        let dir = data_dir.join("projects");
        fs::create_dir_all(&dir).map_err(|e| FalconError::Io {
            path: Some(dir.clone()),
            source: e,
        })?;
        Ok(Self { dir })
    }

    fn project_dir(&self, name: &str) -> Result<PathBuf> {
        validate_project_name(name)?;
        Ok(self.dir.join(name))
    }

    fn file_path(&self, name: &str) -> Result<PathBuf> {
        Ok(self.project_dir(name)?.join("project.json"))
    }

    /// Create a project. Refuses a duplicate name.
    pub fn create(&self, name: &str, model: Option<&str>) -> Result<Project> {
        validate_project_name(name)?;
        let dir = self.project_dir(name)?;
        if dir.exists() {
            return Err(FalconError::Internal(format!(
                "project '{name}' already exists"
            )));
        }
        fs::create_dir_all(&dir).map_err(|e| FalconError::Io {
            path: Some(dir.clone()),
            source: e,
        })?;
        let project = Project {
            name: name.to_string(),
            model: model.map(str::to_string),
            created_unix: now_unix(),
        };
        let path = dir.join("project.json");
        let text = serde_json::to_string_pretty(&project)
            .map_err(|e| FalconError::Internal(format!("failed to render project JSON: {e}")))?;
        // Best effort cleanup: a failed write must not leave a
        // half-created project behind. The write itself is
        // atomic, like conversation saves.
        if let Err(e) = atomic_write_bytes(&path, text.as_bytes()) {
            fs::remove_dir_all(&dir).ok();
            return Err(e);
        }
        Ok(project)
    }

    /// Load one project, or `None` when the name is unknown.
    pub fn get(&self, name: &str) -> Result<Option<Project>> {
        let path = self.file_path(name)?;
        match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map(Some).map_err(|e| {
                FalconError::Internal(format!("failed to parse project '{name}': {e}"))
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(FalconError::Io {
                path: Some(path),
                source: e,
            }),
        }
    }

    /// All projects, sorted by name. A corrupt `project.json`
    /// is logged and skipped, like a bad conversation file.
    pub fn list(&self) -> Result<Vec<Project>> {
        let mut projects = Vec::new();
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(projects),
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
            let path = entry.path().join("project.json");
            if !path.is_file() {
                continue;
            }
            match fs::read_to_string(&path)
                .map_err(|e| FalconError::Io {
                    path: Some(path.clone()),
                    source: e,
                })
                .and_then(|text| {
                    serde_json::from_str(&text).map_err(|e| {
                        FalconError::Internal(format!(
                            "failed to parse project '{}': {e}",
                            path.display()
                        ))
                    })
                }) {
                Ok(project) => projects.push(project),
                Err(e) => tracing::warn!("skipping '{}': {e}", path.display()),
            }
        }
        projects.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(projects)
    }

    /// Project names, sorted. Handy for "unknown project" errors
    /// that list what exists.
    pub fn names(&self) -> Result<Vec<String>> {
        Ok(self.list()?.into_iter().map(|p| p.name).collect())
    }

    /// Remove a project directory. Returns `true` when one
    /// existed. Its conversations are left alone; use
    /// `delete_cascade` for the full removal.
    pub fn delete(&self, name: &str) -> Result<bool> {
        let dir = self.project_dir(name)?;
        // A symlinked project dir points outside the store;
        // removing through it could delete someone else's tree.
        if fs::symlink_metadata(&dir)
            .map(|meta| meta.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(FalconError::Internal(format!(
                "project '{name}' is a symbolic link; refusing to delete through it"
            )));
        }
        match fs::remove_dir_all(&dir) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(FalconError::Io {
                path: Some(dir),
                source: e,
            }),
        }
    }

    /// Remove a project and every conversation stored under it.
    /// Returns `(existed, conversations_removed)`.
    pub fn delete_cascade(
        &self,
        name: &str,
        conversations: &ConversationStore,
    ) -> Result<(bool, usize)> {
        validate_project_name(name)?;
        let convs = conversations.list_by_project(name)?;
        let mut removed = 0;
        for conv in &convs {
            if conversations.delete(&conv.id)? {
                removed += 1;
            }
        }
        let existed = self.delete(name)?;
        Ok((existed, removed))
    }

    /// Remove a project but keep its conversations, unassigning
    /// them first so none points at a project that is gone.
    /// Returns `(existed, conversations_kept)`. Conversations
    /// naming an already-missing project are unassigned too,
    /// so this also cleans up orphans.
    pub fn delete_keep_conversations(
        &self,
        name: &str,
        conversations: &ConversationStore,
    ) -> Result<(bool, usize)> {
        validate_project_name(name)?;
        let convs = conversations.list_by_project(name)?;
        let mut kept = 0;
        for conv in &convs {
            conversations.set_project(&conv.id, None, false)?;
            kept += 1;
        }
        let existed = self.delete(name)?;
        Ok((existed, kept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ConversationStore;

    fn stores() -> (tempfile::TempDir, ProjectStore, ConversationStore) {
        let dir = tempfile::tempdir().unwrap();
        let projects = ProjectStore::open(dir.path()).unwrap();
        let convs = ConversationStore::open(dir.path()).unwrap();
        (dir, projects, convs)
    }

    #[test]
    fn valid_names_pass() {
        for name in ["a", "falcon", "my-project_2", "x9-y_z"] {
            validate_project_name(name).unwrap();
        }
    }

    #[test]
    fn invalid_names_fail() {
        for name in [
            "",
            "MyProject",
            "has space",
            "has.dot",
            "has/slash",
            "..",
            "UPPER",
        ] {
            let err = validate_project_name(name).unwrap_err();
            assert!(err.to_string().contains("project name"), "{err}");
        }
    }

    #[test]
    fn create_get_round_trip() {
        let (_dir, projects, _convs) = stores();
        let project = projects.create("alpha", Some("qwen")).unwrap();
        assert_eq!(project.name, "alpha");
        assert_eq!(project.model.as_deref(), Some("qwen"));
        assert!(project.created_unix > 0);
        let back = projects.get("alpha").unwrap().unwrap();
        assert_eq!(back, project);
        assert!(projects.get("missing").unwrap().is_none());
        // project.json on disk has the expected shape.
        let text = fs::read_to_string(
            _dir.path()
                .join("projects")
                .join("alpha")
                .join("project.json"),
        )
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["name"], "alpha");
        assert_eq!(value["model"], "qwen");
        assert!(value["created_unix"].is_number());
    }

    #[test]
    fn create_without_model_stores_none() {
        let (_dir, projects, _convs) = stores();
        let project = projects.create("plain", None).unwrap();
        assert!(project.model.is_none());
    }

    #[test]
    fn duplicate_create_is_refused() {
        let (_dir, projects, _convs) = stores();
        projects.create("alpha", None).unwrap();
        let err = projects.create("alpha", None).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
    }

    #[test]
    fn list_is_sorted_by_name() {
        let (_dir, projects, _convs) = stores();
        projects.create("zeta", None).unwrap();
        projects.create("alpha", None).unwrap();
        projects.create("mid", None).unwrap();
        let names: Vec<_> = projects
            .list()
            .unwrap()
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert_eq!(names, vec!["alpha", "mid", "zeta"]);
        assert_eq!(projects.names().unwrap(), names);
    }

    #[test]
    fn delete_removes_only_that_project() {
        let (_dir, projects, _convs) = stores();
        projects.create("a", None).unwrap();
        projects.create("b", None).unwrap();
        assert!(projects.delete("a").unwrap());
        assert!(!projects.delete("a").unwrap());
        assert!(projects.get("a").unwrap().is_none());
        assert_eq!(projects.list().unwrap().len(), 1);
    }

    #[test]
    fn delete_cascade_removes_its_conversations_only() {
        let (_dir, projects, convs) = stores();
        projects.create("alpha", None).unwrap();
        projects.create("beta", None).unwrap();
        let in_alpha = convs
            .create_with_project("qwen", "in alpha", Some("alpha"))
            .unwrap();
        convs
            .create_with_project("qwen", "also alpha", Some("alpha"))
            .unwrap();
        let in_beta = convs
            .create_with_project("qwen", "in beta", Some("beta"))
            .unwrap();
        let outside = convs.create("qwen", "no project").unwrap();
        let (existed, removed) = projects.delete_cascade("alpha", &convs).unwrap();
        assert!(existed);
        assert_eq!(removed, 2);
        assert!(projects.get("alpha").unwrap().is_none());
        assert!(convs.get(&in_alpha.id).unwrap().is_none());
        assert!(convs.get(&in_beta.id).unwrap().is_some());
        assert!(convs.get(&outside.id).unwrap().is_some());
        assert!(projects.get("beta").unwrap().is_some());
    }

    #[test]
    fn delete_cascade_of_unknown_project_removes_nothing() {
        let (_dir, projects, convs) = stores();
        let conv = convs.create("qwen", "keep me").unwrap();
        let (existed, removed) = projects.delete_cascade("ghost", &convs).unwrap();
        assert!(!existed);
        assert_eq!(removed, 0);
        assert!(convs.get(&conv.id).unwrap().is_some());
    }

    #[test]
    fn slugify_makes_valid_names() {
        assert_eq!(
            slugify_project_name("My Project!").as_deref(),
            Some("my-project")
        );
        assert_eq!(
            slugify_project_name("  falcon_rs 2 ").as_deref(),
            Some("falcon_rs-2")
        );
        assert_eq!(slugify_project_name("!!!"), None);
        assert_eq!(slugify_project_name(""), None);
        for input in ["My Project!", "a/b", "..\\x", "UPPER_case"] {
            let slug = slugify_project_name(input).unwrap();
            validate_project_name(&slug).unwrap();
        }
    }

    #[test]
    fn delete_keep_conversations_unassigns_them() {
        let (_dir, projects, convs) = stores();
        projects.create("alpha", None).unwrap();
        let in_alpha = convs
            .create_with_project("qwen", "in alpha", Some("alpha"))
            .unwrap();
        let orphan = convs
            .create_with_project("qwen", "orphan", Some("ghost"))
            .unwrap();
        let (existed, kept) = projects.delete_keep_conversations("alpha", &convs).unwrap();
        assert!(existed);
        assert_eq!(kept, 1);
        assert!(projects.get("alpha").unwrap().is_none());
        let back = convs.get(&in_alpha.id).unwrap().unwrap();
        assert!(back.project.is_none());
        // Orphans naming a missing project are cleaned too.
        let (existed, kept) = projects.delete_keep_conversations("ghost", &convs).unwrap();
        assert!(!existed);
        assert_eq!(kept, 1);
        assert!(convs.get(&orphan.id).unwrap().unwrap().project.is_none());
    }

    #[test]
    fn corrupt_project_json_is_skipped_by_list() {
        let (_dir, projects, _convs) = stores();
        projects.create("good", None).unwrap();
        let bad = _dir.path().join("projects").join("bad");
        fs::create_dir_all(&bad).unwrap();
        fs::write(bad.join("project.json"), "{not json").unwrap();
        let listed = projects.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "good");
    }
}
