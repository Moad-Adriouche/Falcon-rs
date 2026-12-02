//! Stand-in backends. `MockBackend` is the CPU path until the
//! llama.cpp adapter lands in Phase 4, and the backend tests use in
//! every later phase. `FailingBackend` is the backend that always
//! says no, for failure-path tests.

use std::collections::HashSet;
use std::sync::mpsc;

use falcon_core::{FalconError, Result};

use crate::traits::InferenceBackend;
use crate::types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    GenerationEvent, GenerationRequest, GenerationStream, ModelFormat, ModelHandle, ModelSpec,
};

/// A backend that pretends to run a model. Loading only checks the
/// file exists and the format is supported; generation emits fixed
/// tokens so tests can drain a real stream.
pub struct MockBackend {
    id: BackendId,
    kind: BackendKind,
    capabilities: BackendCapabilities,
    health: BackendHealth,
    next_handle: u64,
    loaded: HashSet<ModelHandle>,
}

impl MockBackend {
    pub fn new(
        id: impl Into<String>,
        kind: BackendKind,
        capabilities: BackendCapabilities,
        health: BackendHealth,
    ) -> Self {
        Self {
            id: BackendId::new(id.into()),
            kind,
            capabilities,
            health,
            next_handle: 1,
            loaded: HashSet::new(),
        }
    }

    /// The CPU path: GGUF, 8k context, streaming, no GPU offload.
    pub fn cpu() -> Self {
        Self::new(
            "cpu",
            BackendKind::Cpu,
            BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                max_context_tokens: Some(8192),
                streaming: true,
                cancellation: true,
                gpu_offload: false,
                max_concurrent_generations: 1,
            },
            BackendHealth::Healthy,
        )
    }

    /// A healthy GPU backend, for selector tests on machines that
    /// have no real GPU.
    pub fn gpu() -> Self {
        Self::new(
            "gpu",
            BackendKind::Cuda,
            BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                max_context_tokens: Some(32768),
                streaming: true,
                cancellation: true,
                gpu_offload: true,
                max_concurrent_generations: 4,
            },
            BackendHealth::Healthy,
        )
    }

    pub fn with_health(mut self, health: BackendHealth) -> Self {
        self.health = health;
        self
    }
}

impl InferenceBackend for MockBackend {
    fn id(&self) -> BackendId {
        self.id.clone()
    }

    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities.clone()
    }

    fn health(&self) -> BackendHealth {
        self.health.clone()
    }

    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
        if !self.health.is_usable() {
            return Err(FalconError::Internal(format!(
                "backend '{}' is not usable",
                self.id
            )));
        }
        if !self.capabilities.formats.contains(&spec.format) {
            return Err(FalconError::Internal(format!(
                "backend '{}' does not support format {}",
                self.id, spec.format
            )));
        }
        if !spec.path.exists() {
            return Err(FalconError::Io {
                path: Some(spec.path.clone()),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "model file not found"),
            });
        }
        let handle = ModelHandle(self.next_handle);
        self.next_handle += 1;
        self.loaded.insert(handle);
        Ok(handle)
    }

    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        if self.loaded.remove(&handle) {
            Ok(())
        } else {
            Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )))
        }
    }

    fn generate(
        &mut self,
        handle: ModelHandle,
        req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        if req.prompt.trim().is_empty() {
            return Err(FalconError::Internal(
                "prompt must not be empty".to_string(),
            ));
        }
        // Fixed tokens, capped by max_tokens, sent from a worker
        // thread so the caller can drain the stream lazily.
        let tokens: Vec<String> = ["Hello", " from", " the", " mock", " backend", "."]
            .iter()
            .map(|s| s.to_string())
            .take(req.max_tokens as usize)
            .collect();
        let count = tokens.len() as u32;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for token in tokens {
                if tx.send(GenerationEvent::Token(token)).is_err() {
                    return;
                }
            }
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: count,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.loaded.clear();
        Ok(())
    }
}

/// A backend that always fails. Health is unavailable, so the
/// selector never picks it; direct calls fail too.
pub struct FailingBackend;

impl FailingBackend {
    pub fn new() -> Self {
        Self
    }
}

impl Default for FailingBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for FailingBackend {
    fn id(&self) -> BackendId {
        BackendId::new("failing")
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            max_context_tokens: Some(1024),
            streaming: false,
            cancellation: false,
            gpu_offload: false,
            max_concurrent_generations: 1,
        }
    }

    fn health(&self) -> BackendHealth {
        BackendHealth::Unavailable {
            reason: "always fails (test backend)".to_string(),
        }
    }

    fn load_model(&mut self, _spec: &ModelSpec) -> Result<ModelHandle> {
        Err(FalconError::Internal(
            "failing backend cannot load models".to_string(),
        ))
    }

    fn unload_model(&mut self, _handle: ModelHandle) -> Result<()> {
        Err(FalconError::Internal(
            "failing backend cannot unload models".to_string(),
        ))
    }

    fn generate(
        &mut self,
        _handle: ModelHandle,
        _req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        Err(FalconError::Internal(
            "failing backend cannot generate".to_string(),
        ))
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
}

/// The registry the engine starts with: the CPU path only. A GPU
/// backend joins it when an adapter exists (Phase 10); until then
/// there is nothing accelerated to register.
pub fn default_registry() -> crate::registry::BackendRegistry {
    let mut registry = crate::registry::BackendRegistry::new();
    registry
        .register(Box::new(MockBackend::cpu()))
        .expect("mock CPU backend has a unique id");
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn model_file() -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"fake gguf").unwrap();
        file
    }

    fn spec(path: std::path::PathBuf) -> ModelSpec {
        ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 2048,
            gpu_layers: None,
        }
    }

    #[test]
    fn load_generate_unload_round_trip() {
        let mut backend = MockBackend::cpu();
        let file = model_file();
        let handle = backend
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let req = GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 3,
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        let mut tokens = Vec::new();
        while let Some(event) = stream.next() {
            match event {
                GenerationEvent::Token(t) => tokens.push(t),
                GenerationEvent::Finished { tokens_generated } => {
                    assert_eq!(tokens_generated, 3);
                }
            }
        }
        assert_eq!(tokens, vec!["Hello", " from", " the"]);
        backend.unload_model(handle).unwrap();
        assert!(backend.generate(handle, &req).is_err());
    }

    #[test]
    fn load_missing_file_fails() {
        let mut backend = MockBackend::cpu();
        let err = backend
            .load_model(&spec(std::path::PathBuf::from("/no/such/model.gguf")))
            .unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }

    #[test]
    fn unload_unknown_handle_fails() {
        let mut backend = MockBackend::cpu();
        assert!(backend.unload_model(ModelHandle(99)).is_err());
    }

    #[test]
    fn failing_backend_fails_everything() {
        let mut backend = FailingBackend::new();
        assert!(!backend.health().is_usable());
        assert!(
            backend
                .load_model(&spec(std::path::PathBuf::from("x")))
                .is_err()
        );
        assert!(backend.shutdown().is_ok());
    }

    #[test]
    fn default_registry_has_only_the_cpu_path() {
        let registry = default_registry();
        assert_eq!(registry.ids(), vec![BackendId::new("cpu")]);
    }
}
