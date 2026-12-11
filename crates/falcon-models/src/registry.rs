//! The model registry: which model files FALCON knows about.
//! Persisted as TOML under the FALCON data dir. It stores metadata
//! only (name, path, format, and the pull source when known) -
//! never model weights, never state: a loaded model is not loaded
//! anymore after a restart, so state is runtime-only and comes
//! back as Registered.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use falcon_backends::ModelFormat;
use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::formats::identify;

/// Where the registry file lives: `<data dir>/registry.toml`.
pub fn default_registry_path() -> PathBuf {
    falcon_core::config::default_data_dir().join("registry.toml")
}

/// One persisted registry entry: metadata only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRecord {
    name: String,
    path: PathBuf,
    format: String,
    /// Where `falcon pull` got the file: `owner/repo/file.gguf`.
    /// Absent in registry files written before v0.0.3 and for
    /// local files, so it defaults to `None` on load and is not
    /// written back when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRegistry {
    #[serde(default)]
    models: Vec<StoredRecord>,
}

/// The in-memory registry. Records are keyed by name (the file
/// stem); two files with the same stem cannot both be registered.
#[derive(Debug, Default)]
pub struct ModelRegistry {
    records: BTreeMap<String, RegisteredModel>,
}

/// A model the registry knows about. State lives in the manager,
/// not here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredModel {
    pub name: String,
    pub path: PathBuf,
    pub format: ModelFormat,
    /// Pull source (`owner/repo/file.gguf`) when the model came
    /// from `falcon pull`; `None` for local files and for models
    /// pulled before the source was recorded.
    pub source: Option<String>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scan a directory for `*.gguf` files and add every new one
    /// as a registered record. Files already registered are left
    /// alone. Returns the names that were added.
    pub fn discover(&mut self, dir: &Path) -> Result<Vec<String>> {
        let mut added = Vec::new();
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(added),
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(dir.to_path_buf()),
                    source: e,
                });
            }
        };
        for entry in entries {
            let entry = entry.map_err(|e| FalconError::Io {
                path: Some(dir.to_path_buf()),
                source: e,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            let name = match path.file_stem().and_then(|s| s.to_str()) {
                Some(name) => name.to_string(),
                None => continue,
            };
            if self.records.contains_key(&name) {
                continue;
            }
            // One bad file must not break discovery of the rest.
            // It stays undiscovered and gets named in the log.
            let format = match identify(&path) {
                Ok(format) => format,
                Err(e) => {
                    tracing::warn!("skipping '{}': {e}", path.display());
                    continue;
                }
            };
            self.records.insert(
                name.clone(),
                RegisteredModel {
                    name: name.clone(),
                    path,
                    format,
                    source: None,
                },
            );
            added.push(name);
        }
        added.sort();
        Ok(added)
    }

    /// Register one model file. The name is the file stem; a second
    /// registration of the same name is an error.
    pub fn register(&mut self, path: &Path) -> Result<String> {
        let format = identify(path)?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                FalconError::Internal(format!("file '{}' has no usable name", path.display()))
            })?
            .to_string();
        if self.records.contains_key(&name) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is already registered"
            )));
        }
        self.records.insert(
            name.clone(),
            RegisteredModel {
                name: name.clone(),
                path: path.to_path_buf(),
                format,
                source: None,
            },
        );
        Ok(name)
    }

    /// Record where a model was pulled from, so update checks
    /// know what to compare against. Works on a record that
    /// already exists (a re-pull with `--force`); an unknown name
    /// is an error.
    pub fn set_source(&mut self, name: &str, source: &str) -> Result<()> {
        let record = self.records.get_mut(name).ok_or_else(|| {
            FalconError::Internal(format!("unknown model '{name}': cannot record its source"))
        })?;
        record.source = Some(source.to_string());
        Ok(())
    }

    /// Every record, by name.
    pub fn all(&self) -> impl Iterator<Item = &RegisteredModel> {
        self.records.values()
    }

    /// Remove a record by name. Returns it, or `None`.
    pub fn unregister(&mut self, name: &str) -> Option<RegisteredModel> {
        self.records.remove(name)
    }

    pub fn get(&self, name: &str) -> Option<&RegisteredModel> {
        self.records.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.records.contains_key(name)
    }

    pub fn names(&self) -> Vec<String> {
        self.records.keys().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Write the registry to disk. Creates the parent directory
    /// when needed. State is not written; see the module docs.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| FalconError::Io {
                path: Some(parent.to_path_buf()),
                source: e,
            })?;
        }
        let stored = StoredRegistry {
            models: self
                .records
                .values()
                .map(|r| StoredRecord {
                    name: r.name.clone(),
                    path: r.path.clone(),
                    format: r.format.to_string(),
                    source: r.source.clone(),
                })
                .collect(),
        };
        let text = toml::to_string_pretty(&stored)
            .map_err(|e| FalconError::Internal(format!("failed to render registry TOML: {e}")))?;
        fs::write(path, text).map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?;
        Ok(())
    }

    /// Read the registry back. A missing file means an empty
    /// registry, not an error. Entries whose file is gone are
    /// skipped; entries with an unknown format are an error.
    pub fn load(path: &Path) -> Result<Self> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::new()),
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(path.to_path_buf()),
                    source: e,
                });
            }
        };
        let stored: StoredRegistry = toml::from_str(&text).map_err(|e| {
            FalconError::Internal(format!(
                "failed to parse registry '{}': {e}",
                path.display()
            ))
        })?;
        let mut registry = Self::new();
        for record in stored.models {
            if !record.path.exists() {
                continue;
            }
            let format = match record.format.as_str() {
                "gguf" => ModelFormat::Gguf,
                other => {
                    return Err(FalconError::Internal(format!(
                        "registry '{}' has unknown format '{other}' for model '{}'",
                        path.display(),
                        record.name
                    )));
                }
            };
            registry.records.insert(
                record.name.clone(),
                RegisteredModel {
                    name: record.name,
                    path: record.path,
                    format,
                    source: record.source,
                },
            );
        }
        Ok(registry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn gguf_file(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        path
    }

    #[test]
    fn discover_finds_gguf_files_only() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "one.gguf");
        gguf_file(dir.path(), "two.gguf");
        fs::write(dir.path().join("notes.txt"), "not a model").unwrap();
        let mut registry = ModelRegistry::new();
        let added = registry.discover(dir.path()).unwrap();
        assert_eq!(added, vec!["one".to_string(), "two".to_string()]);
        assert_eq!(registry.len(), 2);
        // Discovering again adds nothing.
        assert!(registry.discover(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn discover_on_a_missing_dir_is_empty_not_an_error() {
        let mut registry = ModelRegistry::new();
        let added = registry.discover(Path::new("/no/such/dir")).unwrap();
        assert!(added.is_empty());
    }

    #[test]
    fn duplicate_registration_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        assert_eq!(registry.register(&path).unwrap(), "one");
        assert!(registry.register(&path).is_err());
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn registering_a_non_model_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plain.txt");
        fs::write(&path, "hello").unwrap();
        let mut registry = ModelRegistry::new();
        assert!(registry.register(&path).is_err());
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains("one"));
        assert!(!text.contains("GGUF"));
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains("one"));
    }

    #[test]
    fn source_round_trips_through_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        registry.set_source("one", "owner/repo/one.gguf").unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(
            text.contains(r#"source = "owner/repo/one.gguf""#),
            "registry file:\n{text}"
        );
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(
            loaded.get("one").unwrap().source.as_deref(),
            Some("owner/repo/one.gguf")
        );
    }

    #[test]
    fn old_registry_without_source_still_loads() {
        // The pre-v0.0.3 format: name, path, format, no source.
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(
            &file,
            format!(
                "[[models]]\nname = \"one\"\npath = \"{}\"\nformat = \"gguf\"\n",
                path.display()
            ),
        )
        .unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.get("one").unwrap().source, None);
        // Saving it back does not invent a source.
        loaded.save(&file).unwrap();
        assert!(!fs::read_to_string(&file).unwrap().contains("source"));
    }

    #[test]
    fn set_source_on_an_unknown_model_is_an_error() {
        let mut registry = ModelRegistry::new();
        assert!(registry.set_source("nope", "owner/repo/nope.gguf").is_err());
    }

    #[test]
    fn load_missing_file_is_an_empty_registry() {
        let loaded = ModelRegistry::load(Path::new("/no/such/registry.toml")).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn load_skips_entries_whose_file_is_gone() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        fs::remove_file(&path).unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert!(loaded.is_empty());
    }
}
