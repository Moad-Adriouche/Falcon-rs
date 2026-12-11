//! The model lifecycle state machine. One record per model, one
//! explicit state at a time; every transition is checked, and
//! anything else is an error.
//!
//! ```text
//! Discovered -> Registered -> Loading -> Loaded -> Running -> Loaded
//!                                  |        |          |
//!                                  v        v          v
//!                               Failed   Unloading  Failed
//!                                  |        |
//!                                  +-> Loading   Unloaded -> Loading
//! ```
//!
//! Rules: no unloading a Running model; no generation against a
//! non-Loaded model; a Failed model keeps its error and can be
//! retried only via an explicit load. State is runtime-only: the
//! persisted registry stores metadata, so records restored from
//! disk come back as Registered.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use falcon_backends::{BackendId, BackendRegistry, ModelHandle, ModelSpec};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;
use falcon_memory::{EstimateInputs, MemoryManager, ReservationId};

use crate::formats::identify;
use crate::loader::ModelLoader;
use crate::metadata::{ModelMetadata, read_metadata};
use crate::registry::ModelRegistry;

/// Lifecycle state of one model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelState {
    /// Found on disk, not registered yet.
    Discovered,
    /// Registered, ready to load.
    Registered,
    /// Load in progress.
    Loading,
    /// Loaded in a backend, ready to generate.
    Loaded,
    /// A generation is running against it.
    Running,
    /// Unload in progress.
    Unloading,
    /// Was loaded before, now unloaded.
    Unloaded,
    /// The last load or generation failed; the error is kept on the
    /// record until an explicit load retries it.
    Failed,
}

/// One model and where it is in its lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRecord {
    pub name: String,
    pub path: PathBuf,
    pub state: ModelState,
    /// Pull source (`owner/repo/file.gguf`) when known; mirrors
    /// the registry entry. `None` for local files.
    pub source: Option<String>,
    /// The error that put the record in `Failed`, if any.
    pub last_error: Option<String>,
}

/// What a removal deleted: the file and its registry entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedModel {
    pub name: String,
    pub path: PathBuf,
    /// Bytes freed by deleting the file. Zero when the file was
    /// already gone.
    pub bytes_freed: u64,
    /// True when the file was already gone and only the registry
    /// entry was left to clean up.
    pub file_was_missing: bool,
}

struct LoadedModel {
    backend_id: BackendId,
    handle: ModelHandle,
    /// Reservation held while the model is loaded; released on
    /// unload and on load failure. `None` when no memory manager
    /// is attached.
    reservation: Option<ReservationId>,
}

/// Owns the registry, the loader, and the lifecycle of every model.
pub struct ModelManager {
    registry: ModelRegistry,
    records: BTreeMap<String, ModelRecord>,
    loader: ModelLoader,
    loaded: BTreeMap<String, LoadedModel>,
    /// Memory manager, when attached. Without one, loads run with
    /// no budget check, as in Phases 5-6.
    memory: Option<MemoryManager>,
}

impl ModelManager {
    pub fn new(registry: ModelRegistry, backends: BackendRegistry) -> Self {
        let records = registry
            .names()
            .into_iter()
            .map(|name| {
                let stored = registry.get(&name).unwrap();
                (
                    name.clone(),
                    ModelRecord {
                        name,
                        path: stored.path.clone(),
                        state: ModelState::Registered,
                        source: stored.source.clone(),
                        last_error: None,
                    },
                )
            })
            .collect();
        Self {
            registry,
            records,
            loader: ModelLoader::new(backends),
            loaded: BTreeMap::new(),
            memory: None,
        }
    }

    /// Attach a memory manager. Loads from here on reserve memory
    /// before touching the backend; unloads release it.
    pub fn set_memory_manager(&mut self, memory: MemoryManager) {
        self.memory = Some(memory);
    }

    pub fn memory_manager(&self) -> Option<&MemoryManager> {
        self.memory.as_ref()
    }

    /// Manager with the default backends (llama.cpp as the CPU path).
    pub fn with_default_backends(registry: ModelRegistry) -> Self {
        Self::new(registry, falcon_backends::default_registry())
    }

    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    /// Discover `*.gguf` files under a directory. New files become
    /// Discovered records; files already known are left alone.
    pub fn discover(&mut self, dir: &Path) -> Result<Vec<String>> {
        let added = self.registry.discover(dir)?;
        for name in &added {
            if !self.records.contains_key(name) {
                let stored = self.registry.get(name).unwrap();
                self.records.insert(
                    name.clone(),
                    ModelRecord {
                        name: name.clone(),
                        path: stored.path.clone(),
                        state: ModelState::Discovered,
                        source: stored.source.clone(),
                        last_error: None,
                    },
                );
            }
        }
        Ok(added)
    }

    /// Register a model file by path. Returns its name. A file
    /// already discovered moves Discovered -> Registered. A file
    /// already registered at the same path is a no-op, so loading a
    /// model twice works; a different file under the same name, or a
    /// model mid-load, is an error.
    pub fn register(&mut self, path: &Path) -> Result<String> {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                FalconError::Internal(format!("file '{}' has no usable name", path.display()))
            })?
            .to_string();
        if let Some(record) = self.records.get(&name) {
            if record.path != path {
                return Err(FalconError::Internal(format!(
                    "model '{name}' is already registered at '{}'",
                    record.path.display()
                )));
            }
            match record.state {
                ModelState::Discovered => {
                    self.set_state(&name, ModelState::Registered);
                }
                ModelState::Registered | ModelState::Failed | ModelState::Unloaded => {}
                _ => {
                    return Err(FalconError::Internal(format!(
                        "model '{name}' is already registered"
                    )));
                }
            }
            return Ok(name);
        }
        let name = self.registry.register(path)?;
        let stored = self.registry.get(&name).unwrap();
        self.records.insert(
            name.clone(),
            ModelRecord {
                name: name.clone(),
                path: stored.path.clone(),
                state: ModelState::Registered,
                source: stored.source.clone(),
                last_error: None,
            },
        );
        Ok(name)
    }

    /// Record where a model was pulled from (`owner/repo/file.gguf`).
    /// Updates the registry entry and the live record, so the
    /// caller only has to save the registry afterwards.
    pub fn set_source(&mut self, name: &str, source: &str) -> Result<()> {
        self.registry.set_source(name, source)?;
        if let Some(record) = self.records.get_mut(name) {
            record.source = Some(source.to_string());
        }
        Ok(())
    }

    /// Remove a record. Refused while the model is loaded or in
    /// flight; unload it first.
    pub fn unregister(&mut self, name: &str) -> Result<ModelRecord> {
        let record = self.require_record(name)?;
        match record.state {
            ModelState::Discovered
            | ModelState::Registered
            | ModelState::Unloaded
            | ModelState::Failed => {}
            _ => {
                return Err(FalconError::Lifecycle(format!(
                    "cannot unregister model '{name}': it is {:?}",
                    record.state
                )));
            }
        }
        self.registry.unregister(name);
        Ok(self.records.remove(name).unwrap())
    }

    /// Remove a registered model: delete its file and drop its
    /// registry entry. Refused while the model is loaded or in
    /// flight; unload it first. A file that is already gone is a
    /// stale entry, not an error: plain `rm` cleans it up and says
    /// so, no `--force` needed. An unknown name is an error.
    pub fn remove(&mut self, name: &str) -> Result<RemovedModel> {
        let record = self.require_record(name)?;
        match record.state {
            ModelState::Discovered
            | ModelState::Registered
            | ModelState::Unloaded
            | ModelState::Failed => {}
            ModelState::Loaded => {
                return Err(FalconError::Lifecycle(format!(
                    "cannot remove model '{name}': it is loaded; unload it first (`falcon unload {name}`)"
                )));
            }
            _ => {
                return Err(FalconError::Lifecycle(format!(
                    "cannot remove model '{name}': it is {:?}",
                    record.state
                )));
            }
        }
        let path = record.path.clone();
        let bytes_freed = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        // Delete the file first, then drop the entry: a failure
        // here leaves the registry intact, so the model stays
        // listed instead of vanishing from the record while the
        // file is still on disk.
        let file_was_missing = match std::fs::remove_file(&path) {
            Ok(()) => false,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(path),
                    source: e,
                });
            }
        };
        self.registry.unregister(name);
        self.records.remove(name);
        Ok(RemovedModel {
            name: name.to_string(),
            path,
            bytes_freed,
            file_was_missing,
        })
    }

    pub fn state(&self, name: &str) -> Option<ModelState> {
        self.records.get(name).map(|r| r.state)
    }

    /// All records with their current state, by name.
    pub fn records(&self) -> &BTreeMap<String, ModelRecord> {
        &self.records
    }

    /// Metadata for a model file, from its GGUF header.
    pub fn inspect(&self, path: &Path) -> Result<ModelMetadata> {
        read_metadata(path)
    }

    /// Load a model through a backend. A load may start from
    /// Registered, Failed, or Unloaded. On failure the record goes
    /// to Failed with the error kept, and nothing is left
    /// half-loaded.
    pub fn load(
        &mut self,
        name: &str,
        context_tokens: u32,
        gpu_layers: Option<u32>,
        hardware: &HardwareProfile,
    ) -> Result<BackendId> {
        let record = self.require_record(name)?;
        if !matches!(
            record.state,
            ModelState::Registered | ModelState::Failed | ModelState::Unloaded
        ) {
            return Err(invalid_transition(&record, "Loading"));
        }
        self.set_state(name, ModelState::Loading);
        // Any failure from here on lands the record in Failed,
        // including a file that vanished after registration.
        // With a memory manager attached, the load reserves memory
        // first; a load that does not fit the budget is refused
        // here, before the backend ever sees the model.
        let result: Result<(BackendId, ModelHandle, Option<ReservationId>)> = (|| {
            let mut reservation = None;
            if let Some(memory) = &self.memory {
                let inputs = estimate_inputs(&record.path, context_tokens, gpu_layers, hardware);
                let snapshot = MemoryManager::snapshot(hardware);
                reservation = Some(memory.reserve(&record.name, &inputs, &snapshot)?);
            }
            let spec = ModelSpec {
                path: record.path.clone(),
                format: identify(&record.path)?,
                context_tokens,
                gpu_layers,
            };
            match self.loader.load(&spec, hardware) {
                Ok((backend_id, handle)) => Ok((backend_id, handle, reservation.map(|r| r.id))),
                Err(e) => {
                    if let (Some(memory), Some(res)) = (&self.memory, reservation) {
                        memory.release(res.id);
                    }
                    Err(e)
                }
            }
        })();
        match result {
            Ok((backend_id, handle, reservation)) => {
                self.loaded.insert(
                    name.to_string(),
                    LoadedModel {
                        backend_id: backend_id.clone(),
                        handle,
                        reservation,
                    },
                );
                self.set_state(name, ModelState::Loaded);
                Ok(backend_id)
            }
            Err(e) => {
                self.set_failed(name, &e.to_string());
                Err(e)
            }
        }
    }

    /// Unload a loaded model. A Running model cannot be unloaded.
    pub fn unload(&mut self, name: &str) -> Result<()> {
        let record = self.require_record(name)?;
        match record.state {
            ModelState::Running => {
                return Err(FalconError::Internal(format!(
                    "cannot unload model '{name}': a generation is running"
                )));
            }
            ModelState::Loaded => {}
            _ => return Err(invalid_transition(&record, "Unloading")),
        }
        self.set_state(name, ModelState::Unloading);
        let loaded = self.loaded.remove(name).unwrap();
        // The reservation is released whether the backend unload
        // succeeds or not: the model is gone either way, and
        // holding budget for a dropped handle would leak it.
        let reservation = loaded.reservation;
        let result = self.loader.unload(&loaded.backend_id, loaded.handle);
        if let (Some(memory), Some(id)) = (&self.memory, reservation) {
            memory.release(id);
        }
        match result {
            Ok(()) => {
                self.set_state(name, ModelState::Unloaded);
                Ok(())
            }
            Err(e) => {
                // The handle is dropped with the record; the backend
                // releases the model when it shuts down.
                self.set_failed(name, &e.to_string());
                Err(e)
            }
        }
    }

    /// Mark a loaded model as running a generation. Only Loaded
    /// models can start generating.
    pub fn begin_generation(&mut self, name: &str) -> Result<()> {
        let record = self.require_record(name)?;
        if record.state != ModelState::Loaded {
            return Err(invalid_transition(&record, "Running"));
        }
        self.set_state(name, ModelState::Running);
        Ok(())
    }

    /// Mark a running model idle again after its generation ended.
    pub fn end_generation(&mut self, name: &str) -> Result<()> {
        let record = self.require_record(name)?;
        if record.state != ModelState::Running {
            return Err(invalid_transition(&record, "Loaded"));
        }
        self.set_state(name, ModelState::Loaded);
        Ok(())
    }

    /// Mark a running model failed, keeping the error.
    pub fn fail_generation(&mut self, name: &str, error: &str) -> Result<()> {
        let record = self.require_record(name)?;
        if record.state != ModelState::Running {
            return Err(invalid_transition(&record, "Failed"));
        }
        self.set_failed(name, error);
        Ok(())
    }

    fn require_record(&self, name: &str) -> Result<ModelRecord> {
        self.records
            .get(name)
            .cloned()
            .ok_or_else(|| FalconError::Internal(format!("unknown model '{name}'")))
    }

    fn set_state(&mut self, name: &str, state: ModelState) {
        if let Some(record) = self.records.get_mut(name) {
            record.state = state;
            if state != ModelState::Failed {
                record.last_error = None;
            }
        }
    }

    fn set_failed(&mut self, name: &str, error: &str) {
        if let Some(record) = self.records.get_mut(name) {
            record.state = ModelState::Failed;
            record.last_error = Some(error.to_string());
        }
    }
}

fn invalid_transition(record: &ModelRecord, to: &str) -> FalconError {
    FalconError::Lifecycle(format!(
        "invalid model transition: {:?} -> {to} for model '{}'",
        record.state, record.name
    ))
}

/// Build estimate inputs for a load. Metadata is best effort: a
/// file whose header cannot be read still gets an estimate from its
/// size and the requested context, so a budget check never depends
/// on header parsing succeeding. The KV bytes per token come from
/// the header (layers, KV heads, head dim) when the header carries
/// them; otherwise the estimator's flat default applies. The
/// offload fraction comes from the layer count only when the
/// machine has a GPU with known dedicated VRAM; a shared-memory
/// GPU keeps the weights in RAM.
fn estimate_inputs(
    path: &Path,
    context_tokens: u32,
    gpu_layers: Option<u32>,
    hardware: &HardwareProfile,
) -> EstimateInputs {
    let file_size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let (architecture, quantization, layer_count, kv_bytes_per_token) = match read_metadata(path) {
        Ok(meta) => {
            let kv = meta.kv_bytes_per_token();
            (meta.architecture, meta.quantization, meta.layer_count, kv)
        }
        Err(_) => (None, None, None, None),
    };
    let dedicated_vram_known = hardware
        .gpus
        .iter()
        .any(|g| g.dedicated_memory_bytes.is_some());
    let gpu_offload_fraction = match (gpu_layers, layer_count) {
        (Some(layers), Some(total)) => {
            falcon_memory::offload_fraction(layers, total, dedicated_vram_known)
        }
        _ => None,
    };
    EstimateInputs {
        file_size_bytes,
        architecture,
        quantization,
        context_tokens,
        batch_tokens: 512,
        gpu_layers,
        gpu_offload_fraction,
        kv_bytes_per_token,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::BackendRegistry;
    use falcon_backends::mock::MockBackend;
    use falcon_hardware::detect;
    use std::io::Write;

    fn gguf_file(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        path
    }

    fn manager_with_mock(dir: &Path) -> (ModelManager, HardwareProfile) {
        let mut backends = BackendRegistry::new();
        backends.register(Box::new(MockBackend::cpu())).unwrap();
        let mut manager = ModelManager::new(ModelRegistry::new(), backends);
        manager.discover(dir).unwrap();
        (manager, detect().unwrap())
    }

    #[test]
    fn full_lifecycle_with_the_mock_backend() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        assert_eq!(manager.state("one"), Some(ModelState::Discovered));
        assert_eq!(manager.register(&path).unwrap(), "one");
        assert_eq!(manager.state("one"), Some(ModelState::Registered));
        // Registering the same file again is a no-op, so a second
        // load works; a different file under the same name is an error.
        assert_eq!(manager.register(&path).unwrap(), "one");
        let other = dir.path().join("sub").join("one.gguf");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        gguf_file(other.parent().unwrap(), "one.gguf");
        assert!(manager.register(&other).is_err());
        let backend = manager.load("one", 2048, None, &hardware).unwrap();
        assert_eq!(backend.as_str(), "cpu");
        assert_eq!(manager.state("one"), Some(ModelState::Loaded));
        // Registering while loaded is an error.
        assert!(manager.register(&path).is_err());
        manager.begin_generation("one").unwrap();
        assert_eq!(manager.state("one"), Some(ModelState::Running));
        manager.end_generation("one").unwrap();
        assert_eq!(manager.state("one"), Some(ModelState::Loaded));
        manager.unload("one").unwrap();
        assert_eq!(manager.state("one"), Some(ModelState::Unloaded));
        // Unloaded models load again.
        manager.load("one", 2048, None, &hardware).unwrap();
        manager.unload("one").unwrap();
    }

    #[test]
    fn all_invalid_transitions_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        // Discovered: nothing but register is valid.
        assert!(manager.load("one", 2048, None, &hardware).is_err());
        assert!(manager.unload("one").is_err());
        assert!(manager.begin_generation("one").is_err());
        assert!(manager.end_generation("one").is_err());
        assert!(manager.fail_generation("one", "x").is_err());
        assert_eq!(manager.state("one"), Some(ModelState::Discovered));

        let path2 = gguf_file(dir.path(), "two.gguf");
        manager.register(&path2).unwrap();
        manager.load("two", 2048, None, &hardware).unwrap();
        // Loaded: no second load, no end/fail without a generation.
        assert!(manager.load("two", 2048, None, &hardware).is_err());
        assert!(manager.end_generation("two").is_err());
        assert!(manager.fail_generation("two", "x").is_err());
        manager.begin_generation("two").unwrap();
        // Running: no unload, no second begin, no load.
        assert!(manager.unload("two").is_err());
        assert!(manager.begin_generation("two").is_err());
        assert!(manager.load("two", 2048, None, &hardware).is_err());
        // The refused unload left it Running.
        assert_eq!(manager.state("two"), Some(ModelState::Running));
        manager.end_generation("two").unwrap();
        manager.unload("two").unwrap();
        // Unloaded: no unload, no generation markers.
        assert!(manager.unload("two").is_err());
        assert!(manager.begin_generation("two").is_err());
        assert!(manager.end_generation("two").is_err());
        // Unknown model: everything fails.
        assert!(manager.load("nope", 2048, None, &hardware).is_err());
        assert!(manager.unload("nope").is_err());
    }

    #[test]
    fn load_failure_marks_failed_and_keeps_the_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        // The file vanishes between registration and load.
        std::fs::remove_file(&path).unwrap();
        let err = manager.load("one", 2048, None, &hardware).unwrap_err();
        assert_eq!(manager.state("one"), Some(ModelState::Failed));
        let record = manager.records().get("one").unwrap();
        assert_eq!(record.last_error.as_deref(), Some(err.to_string().as_str()));
        assert!(!manager.loaded.contains_key("one"));
        // A Failed model retries via an explicit load; restore the
        // file first and it loads.
        gguf_file(dir.path(), "one.gguf");
        manager.load("one", 2048, None, &hardware).unwrap();
        assert_eq!(manager.state("one"), Some(ModelState::Loaded));
        assert!(manager.records().get("one").unwrap().last_error.is_none());
    }

    #[test]
    fn unload_of_a_running_model_is_refused_and_state_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.load("one", 2048, None, &hardware).unwrap();
        manager.begin_generation("one").unwrap();
        let err = manager.unload("one").unwrap_err();
        assert!(err.to_string().contains("generation is running"));
        assert_eq!(manager.state("one"), Some(ModelState::Running));
    }

    #[test]
    fn unregister_refuses_loaded_models() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.load("one", 2048, None, &hardware).unwrap();
        assert!(manager.unregister("one").is_err());
        manager.unload("one").unwrap();
        assert!(manager.unregister("one").is_ok());
    }

    #[test]
    fn remove_deletes_the_file_and_drops_the_entry() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, _hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        let removed = manager.remove("one").unwrap();
        assert_eq!(removed.name, "one");
        assert_eq!(removed.path, path);
        assert_eq!(removed.bytes_freed, 4);
        assert!(!removed.file_was_missing);
        assert!(!path.exists());
        assert!(manager.records().get("one").is_none());
        assert!(!manager.registry().contains("one"));
        // Removing again is an unknown-name error.
        assert!(manager.remove("one").is_err());
    }

    #[test]
    fn remove_of_an_unknown_name_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "one.gguf");
        let (mut manager, _hardware) = manager_with_mock(dir.path());
        let err = manager.remove("nope").unwrap_err();
        assert!(err.to_string().contains("unknown model 'nope'"));
    }

    #[test]
    fn remove_refuses_a_loaded_model_until_it_is_unloaded() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.load("one", 2048, None, &hardware).unwrap();
        let err = manager.remove("one").unwrap_err();
        assert!(err.to_string().contains("it is loaded"));
        assert!(err.to_string().contains("unload it first"));
        assert_eq!(manager.state("one"), Some(ModelState::Loaded));
        assert!(path.exists());
        manager.unload("one").unwrap();
        assert!(manager.remove("one").is_ok());
        assert!(!path.exists());
    }

    #[test]
    fn remove_of_a_running_model_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.load("one", 2048, None, &hardware).unwrap();
        manager.begin_generation("one").unwrap();
        assert!(manager.remove("one").is_err());
        assert!(path.exists());
    }

    #[test]
    fn remove_of_a_stale_entry_cleans_it_up_without_force() {
        // The file vanished after registration; plain remove
        // drops the entry and reports the file was already gone.
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, _hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let removed = manager.remove("one").unwrap();
        assert!(removed.file_was_missing);
        assert_eq!(removed.bytes_freed, 0);
        assert!(manager.records().get("one").is_none());
        assert!(!manager.registry().contains("one"));
    }

    #[test]
    fn remove_of_failed_and_unloaded_models_is_allowed() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.load("one", 2048, None, &hardware).unwrap();
        manager.unload("one").unwrap();
        assert_eq!(manager.state("one"), Some(ModelState::Unloaded));
        assert!(manager.remove("one").is_ok());

        let path2 = gguf_file(dir.path(), "two.gguf");
        manager.register(&path2).unwrap();
        std::fs::remove_file(&path2).unwrap();
        assert!(manager.load("two", 2048, None, &hardware).is_err());
        assert_eq!(manager.state("two"), Some(ModelState::Failed));
        // The file is already gone, so this is a stale cleanup.
        assert!(manager.remove("two").is_ok());
    }

    #[test]
    fn remove_of_a_discovered_model_deletes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, _hardware) = manager_with_mock(dir.path());
        assert_eq!(manager.state("one"), Some(ModelState::Discovered));
        let removed = manager.remove("one").unwrap();
        assert!(!removed.file_was_missing);
        assert!(!path.exists());
        assert!(manager.records().get("one").is_none());
    }

    #[test]
    fn load_with_a_tiny_budget_is_refused_and_keeps_the_error() {
        use falcon_core::config::MemoryConfig;
        use falcon_memory::MemoryManager;

        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        // A 1 MiB cap is far below the estimate for any load.
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(1024 * 1024);
        manager.set_memory_manager(MemoryManager::new(config));
        let err = manager.load("one", 2048, None, &hardware).unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert_eq!(manager.state("one"), Some(ModelState::Failed));
        let record = manager.records().get("one").unwrap();
        assert!(
            record
                .last_error
                .as_deref()
                .unwrap()
                .contains("insufficient memory")
        );
        assert!(!manager.loaded.contains_key("one"));
    }

    #[test]
    fn twenty_load_unload_cycles_release_every_reservation() {
        // Repeated lifecycle operations: every cycle ends
        // Unloaded with no reservation held, so a long session
        // does not shrink the budget or strand a model record.
        use falcon_memory::MemoryManager;

        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
        for cycle in 0..20 {
            manager
                .load("one", 2048, None, &hardware)
                .unwrap_or_else(|e| panic!("cycle {cycle}: load failed: {e}"));
            assert_eq!(manager.state("one"), Some(ModelState::Loaded));
            assert_eq!(
                manager.memory_manager().unwrap().reservation_count(),
                1,
                "cycle {cycle}: reservation missing while loaded"
            );
            manager
                .unload("one")
                .unwrap_or_else(|e| panic!("cycle {cycle}: unload failed: {e}"));
            assert_eq!(manager.state("one"), Some(ModelState::Unloaded));
            assert_eq!(
                manager.memory_manager().unwrap().reservation_count(),
                0,
                "cycle {cycle}: reservation leaked"
            );
            assert_eq!(
                manager.memory_manager().unwrap().reserved_ram(),
                0,
                "cycle {cycle}: reserved RAM leaked"
            );
        }
    }

    #[test]
    fn a_failed_model_does_not_block_loading_another_model() {
        // One model's failure is contained: the failed record
        // keeps its error, and an unrelated model still loads.
        let dir = tempfile::tempdir().unwrap();
        let bad = gguf_file(dir.path(), "bad.gguf");
        let good = gguf_file(dir.path(), "good.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&bad).unwrap();
        manager.register(&good).unwrap();
        std::fs::remove_file(&bad).unwrap();
        assert!(manager.load("bad", 2048, None, &hardware).is_err());
        assert_eq!(manager.state("bad"), Some(ModelState::Failed));
        manager.load("good", 2048, None, &hardware).unwrap();
        assert_eq!(manager.state("good"), Some(ModelState::Loaded));
        assert_eq!(manager.state("bad"), Some(ModelState::Failed));
        manager.unload("good").unwrap();
    }

    #[test]
    fn load_holds_a_reservation_until_unload() {
        use falcon_memory::MemoryManager;

        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let (mut manager, hardware) = manager_with_mock(dir.path());
        manager.register(&path).unwrap();
        manager.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
        manager.load("one", 2048, None, &hardware).unwrap();
        assert_eq!(manager.memory_manager().unwrap().reservation_count(), 1);
        assert!(manager.memory_manager().unwrap().reserved_ram() > 0);
        manager.unload("one").unwrap();
        assert_eq!(manager.memory_manager().unwrap().reservation_count(), 0);
        assert_eq!(manager.memory_manager().unwrap().reserved_ram(), 0);
        // The model loads again after the reservation is freed.
        manager.load("one", 2048, None, &hardware).unwrap();
        manager.unload("one").unwrap();
    }
}
