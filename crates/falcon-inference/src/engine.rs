//! The inference engine: owns a backend registry and at most one
//! loaded model. Selection, loading and generation go through here;
//! the CLI and (later) the API never touch a backend directly.

use falcon_backends::{
    BackendId, BackendRegistry, GenerationRequest, ModelHandle, ModelRequirements, ModelSpec,
    SelectionRequest, WorkloadKind, default_registry, select,
};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;

use crate::context::ContextWindow;
use crate::generation::{GeneratedText, drain};
use crate::request::validate_request;

struct Loaded {
    backend_id: BackendId,
    handle: ModelHandle,
    context_tokens: u32,
}

/// Owns the backends and the currently loaded model, if any.
pub struct InferenceEngine {
    registry: BackendRegistry,
    loaded: Option<Loaded>,
    window: ContextWindow,
}

impl InferenceEngine {
    pub fn new(registry: BackendRegistry) -> Self {
        Self {
            registry,
            loaded: None,
            window: ContextWindow::new(0),
        }
    }

    /// Engine with the default backends (llama.cpp as the CPU path).
    pub fn with_default_backends() -> Self {
        Self::new(default_registry())
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    pub fn loaded_backend(&self) -> Option<&BackendId> {
        self.loaded.as_ref().map(|l| &l.backend_id)
    }

    pub fn context_window(&self) -> &ContextWindow {
        &self.window
    }

    /// Select a backend for the model and load it. Replaces any
    /// model already loaded. Returns the backend that was picked.
    pub fn load(&mut self, spec: &ModelSpec, hardware: &HardwareProfile) -> Result<BackendId> {
        self.unload()?;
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
        self.loaded = Some(Loaded {
            backend_id: selection.backend_id.clone(),
            handle,
            context_tokens: spec.context_tokens,
        });
        self.window = ContextWindow::new(spec.context_tokens);
        Ok(selection.backend_id)
    }

    /// Generate text from the loaded model. Validates the request
    /// first; prompt fit is enforced by the backend, which owns the
    /// tokenizer.
    pub fn generate(&mut self, req: &GenerationRequest) -> Result<GeneratedText> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| FalconError::Internal("no model is loaded".to_string()))?;
        validate_request(req, loaded.context_tokens)?;
        self.window.try_reserve(0, req.max_tokens)?;
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        let mut stream = backend.generate(loaded.handle, req)?;
        let out = drain(&mut stream, &req.stop_sequences)?;
        self.window.record_generated(out.tokens_generated);
        Ok(out)
    }

    /// Unload the current model, if any. Never errors when nothing
    /// is loaded.
    pub fn unload(&mut self) -> Result<()> {
        let Some(loaded) = self.loaded.take() else {
            return Ok(());
        };
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        backend.unload_model(loaded.handle)?;
        self.window = ContextWindow::new(0);
        Ok(())
    }

    /// Unload the model and shut every backend down. Best effort:
    /// a backend that fails to shut down does not fail the call.
    pub fn shutdown(mut self) -> Result<()> {
        let _ = self.unload();
        for id in self.registry.ids() {
            if let Some(backend) = self.registry.get_mut(&id) {
                let _ = backend.shutdown();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::MockBackend;
    use falcon_hardware::detect;

    fn engine_with_mock() -> InferenceEngine {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        InferenceEngine::new(registry)
    }

    fn model_file() -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"fake gguf").unwrap();
        file
    }

    #[test]
    fn generate_without_a_model_is_an_error() {
        let mut engine = engine_with_mock();
        let err = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                ..Default::default()
            })
            .unwrap_err();
        assert!(err.to_string().contains("no model is loaded"));
    }

    #[test]
    fn load_generate_unload_with_the_mock_backend() {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        let spec = ModelSpec {
            path: file.path().to_path_buf(),
            format: falcon_backends::ModelFormat::Gguf,
            context_tokens: 2048,
            gpu_layers: None,
        };
        let backend_id = engine.load(&spec, &hardware).unwrap();
        assert_eq!(backend_id, BackendId::new("cpu"));
        assert!(engine.is_loaded());
        let out = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 2,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(out.text, "Hello from");
        assert!(out.finished);
        assert_eq!(engine.context_window().used_tokens(), 2);
        engine.unload().unwrap();
        assert!(!engine.is_loaded());
        assert!(engine.shutdown().is_ok());
    }

    #[test]
    fn invalid_request_is_rejected_before_the_backend_runs() {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        engine
            .load(
                &ModelSpec {
                    path: file.path().to_path_buf(),
                    format: falcon_backends::ModelFormat::Gguf,
                    context_tokens: 2048,
                    gpu_layers: None,
                },
                &hardware,
            )
            .unwrap();
        let err = engine
            .generate(&GenerationRequest {
                prompt: "".to_string(),
                ..Default::default()
            })
            .unwrap_err();
        assert!(err.to_string().contains("prompt must not be empty"));
    }

    #[test]
    fn unload_when_nothing_is_loaded_is_fine() {
        let mut engine = engine_with_mock();
        assert!(engine.unload().is_ok());
    }
}
