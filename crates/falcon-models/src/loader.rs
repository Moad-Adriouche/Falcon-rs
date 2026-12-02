//! Loading through a backend. The loader picks a backend with the
//! selector and calls it; it reports success or failure only and
//! owns no model state. State lives in the manager.

use falcon_backends::{
    BackendId, BackendRegistry, ModelHandle, ModelRequirements, ModelSpec, SelectionRequest,
    WorkloadKind, select,
};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;

/// Loads and unloads models through the registered backends.
pub struct ModelLoader {
    registry: BackendRegistry,
}

impl ModelLoader {
    pub fn new(registry: BackendRegistry) -> Self {
        Self { registry }
    }

    pub fn registry(&self) -> &BackendRegistry {
        &self.registry
    }

    /// Select a backend for the model and load it. Returns the
    /// backend that was picked and the handle it issued.
    pub fn load(
        &mut self,
        spec: &ModelSpec,
        hardware: &HardwareProfile,
    ) -> Result<(BackendId, ModelHandle)> {
        let estimated_size_bytes = std::fs::metadata(&spec.path).ok().map(|m| m.len());
        let req = SelectionRequest {
            model: ModelRequirements {
                format: spec.format,
                context_tokens: spec.context_tokens,
                estimated_size_bytes,
                gpu_layers: spec.gpu_layers,
            },
            hardware,
            workload: WorkloadKind::Interactive,
        };
        let selection = select(&self.registry, &req)?;
        let backend = self
            .registry
            .get_mut(&selection.backend_id)
            .ok_or_else(|| {
                FalconError::Internal(format!(
                    "selected backend '{}' is not registered",
                    selection.backend_id
                ))
            })?;
        let handle = backend.load_model(spec)?;
        Ok((selection.backend_id, handle))
    }

    /// Unload a handle from the backend that issued it. An unknown
    /// backend or handle is an error.
    pub fn unload(&mut self, backend_id: &BackendId, handle: ModelHandle) -> Result<()> {
        let backend = self.registry.get_mut(backend_id).ok_or_else(|| {
            FalconError::Internal(format!("backend '{backend_id}' is not registered"))
        })?;
        backend.unload_model(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::ModelFormat;
    use falcon_backends::{MockBackend, default_registry};
    use falcon_hardware::detect;
    use std::io::Write;

    fn spec(path: std::path::PathBuf) -> ModelSpec {
        ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 2048,
            gpu_layers: None,
        }
    }

    #[test]
    fn load_with_the_mock_backend_round_trip() {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let mut loader = ModelLoader::new(registry);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"GGUF").unwrap();
        let hardware = detect().unwrap();
        let (backend_id, handle) = loader
            .load(&spec(file.path().to_path_buf()), &hardware)
            .unwrap();
        assert_eq!(backend_id, BackendId::new("cpu"));
        loader.unload(&backend_id, handle).unwrap();
    }

    #[test]
    fn load_failure_reports_and_loads_nothing() {
        let mut loader = ModelLoader::new(default_registry());
        let hardware = detect().unwrap();
        // The default registry is llama-cpp: a missing file fails
        // before the backend is even called.
        let err = loader
            .load(
                &spec(std::path::PathBuf::from("/no/such/model.gguf")),
                &hardware,
            )
            .unwrap_err();
        assert!(err.to_string().contains("no such model") || err.to_string().contains("not found"));
    }
}
