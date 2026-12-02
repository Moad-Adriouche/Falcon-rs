//! The llama.cpp adapter. The only module allowed to name
//! `llama-cpp-2` types; everything above it speaks `ModelSpec`,
//! `GenerationRequest`, `GenerationStream`.

mod generate;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use falcon_core::{FalconError, Result};
use llama_cpp_2::LlamaCppError;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;

use crate::traits::InferenceBackend;
use crate::types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    GenerationRequest, GenerationStream, ModelFormat, ModelHandle, ModelSpec,
};

/// The process-wide llama.cpp backend. `LlamaBackend::init` succeeds
/// exactly once per process, so every adapter shares this one static
/// instead of each trying to initialise.
static LLAMA_BACKEND: OnceLock<std::result::Result<LlamaBackend, LlamaCppError>> = OnceLock::new();

fn llama_backend() -> Result<&'static LlamaBackend> {
    let result = LLAMA_BACKEND.get_or_init(LlamaBackend::init);
    match result {
        Ok(backend) => Ok(backend),
        Err(e) => Err(FalconError::Internal(format!(
            "llama.cpp backend failed to initialise: {e}"
        ))),
    }
}

/// A loaded model, kept in the shared map so a generation worker can
/// take it out while it runs and put it back when it finishes.
struct LoadedModel {
    model: LlamaModel,
    spec: ModelSpec,
    file_size_bytes: u64,
}

/// `InferenceBackend` over llama.cpp. CPU-only in this phase
/// (`gpu_layers` is honoured when the build supports offload, which
/// this one does not).
pub struct LlamaCppBackend {
    loaded: Arc<Mutex<HashMap<ModelHandle, LoadedModel>>>,
    next_handle: AtomicU64,
}

impl LlamaCppBackend {
    /// Build the adapter. Initialises the process-wide llama.cpp
    /// backend on first call; later calls reuse it.
    pub fn new() -> Result<Self> {
        llama_backend()?;
        Ok(Self {
            loaded: Arc::new(Mutex::new(HashMap::new())),
            next_handle: AtomicU64::new(1),
        })
    }

    fn lock_models(&self) -> MutexGuard<'_, HashMap<ModelHandle, LoadedModel>> {
        self.loaded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl InferenceBackend for LlamaCppBackend {
    fn id(&self) -> BackendId {
        BackendId::new("llama-cpp")
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            // No fixed limit: the cap is per model (its training
            // context), so selection does not filter on it here.
            max_context_tokens: None,
            streaming: true,
            // Cancellation lands in Phase 6.
            cancellation: false,
            gpu_offload: llama_backend()
                .map(|b| b.supports_gpu_offload())
                .unwrap_or(false),
            max_concurrent_generations: 1,
        }
    }

    fn health(&self) -> BackendHealth {
        match llama_backend() {
            Ok(_) => BackendHealth::Healthy,
            Err(e) => BackendHealth::Unavailable {
                reason: e.to_string(),
            },
        }
    }

    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
        if spec.format != ModelFormat::Gguf {
            return Err(FalconError::Internal(format!(
                "llama.cpp backend only loads GGUF models, got {}",
                spec.format
            )));
        }
        // Guard: `load_from_file` debug-asserts on the path in debug
        // builds, so a missing file would panic instead of erroring.
        // Check first and never call into the crate with a bad path.
        if !spec.path.exists() {
            return Err(FalconError::Io {
                path: Some(spec.path.clone()),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "model file not found"),
            });
        }
        let backend = llama_backend()?;
        let params = LlamaModelParams::default().with_n_gpu_layers(spec.gpu_layers.unwrap_or(0));
        let model = LlamaModel::load_from_file(backend, &spec.path, &params).map_err(|e| {
            FalconError::Internal(format!(
                "llama.cpp failed to load model '{}': {e}",
                spec.path.display()
            ))
        })?;
        let file_size_bytes = std::fs::metadata(&spec.path).map(|m| m.len()).unwrap_or(0);
        let handle = ModelHandle(self.next_handle.fetch_add(1, Ordering::SeqCst));
        self.lock_models().insert(
            handle,
            LoadedModel {
                model,
                spec: spec.clone(),
                file_size_bytes,
            },
        );
        Ok(handle)
    }

    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        if self.lock_models().remove(&handle).is_some() {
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
        if req.prompt.trim().is_empty() {
            return Err(FalconError::Internal(
                "prompt must not be empty".to_string(),
            ));
        }
        if req.max_tokens == 0 {
            return Err(FalconError::Internal(
                "max_tokens must be at least 1".to_string(),
            ));
        }
        let loaded = match self.lock_models().remove(&handle) {
            Some(loaded) => loaded,
            None => {
                return Err(FalconError::Internal(format!(
                    "unknown model handle {}",
                    handle.0
                )));
            }
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = Arc::clone(&self.loaded);
        let req = req.clone();
        // The model runs on a worker thread so the caller can drain
        // the stream lazily. The model goes back in the map when the
        // thread finishes, whatever the outcome.
        std::thread::spawn(move || {
            let LoadedModel {
                mut model,
                spec,
                file_size_bytes,
            } = loaded;
            let result = generate::run(&mut model, &spec, &req, &tx);
            if let Ok(mut map) = shared.lock() {
                map.insert(
                    handle,
                    LoadedModel {
                        model,
                        spec,
                        file_size_bytes,
                    },
                );
            }
            if let Err(e) = result {
                tracing::warn!("llama.cpp generation failed: {e}");
            }
        });
        Ok(GenerationStream::new(rx))
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        // The one number this backend knows for sure: the size of the
        // model files it has loaded. llama.cpp's own usage (KV cache,
        // compute buffers) is not reported as a guess.
        let used_bytes = self.lock_models().values().map(|m| m.file_size_bytes).sum();
        BackendMemoryReport {
            used_bytes,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.lock_models().clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ModelFormat;

    fn spec(path: std::path::PathBuf) -> ModelSpec {
        ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 2048,
            gpu_layers: None,
        }
    }

    #[test]
    fn missing_model_returns_io_error_not_panic() {
        let mut backend = LlamaCppBackend::new().unwrap();
        let err = backend
            .load_model(&spec(std::path::PathBuf::from("/no/such/model.gguf")))
            .unwrap_err();
        assert!(
            matches!(err, FalconError::Io { .. }),
            "expected an I/O error, got {err}"
        );
        // The backend is still usable after the failed load.
        assert!(backend.unload_model(ModelHandle(99)).is_err());
        assert!(
            backend
                .generate(ModelHandle(99), &GenerationRequest::default())
                .is_err()
        );
        assert!(backend.shutdown().is_ok());
        assert!(backend.shutdown().is_ok());
    }

    #[test]
    fn second_backend_shares_the_one_process_backend() {
        // init is once per process; constructing a second adapter
        // must still work.
        assert!(LlamaCppBackend::new().is_ok());
        assert!(LlamaCppBackend::new().is_ok());
    }

    #[test]
    fn capabilities_report_gguf_and_streaming() {
        let backend = LlamaCppBackend::new().unwrap();
        assert!(backend.capabilities().formats.contains(&ModelFormat::Gguf));
        assert!(backend.capabilities().streaming);
        assert!(!backend.capabilities().cancellation);
        assert!(backend.health().is_usable());
        assert_eq!(backend.id(), BackendId::new("llama-cpp"));
        assert_eq!(backend.kind(), BackendKind::Cpu);
    }
}
