//! The inference engine: owns a backend registry and at most one
//! loaded model. Selection, loading and generation go through here;
//! the CLI and (later) the API never touch a backend directly.

use falcon_backends::{
    BackendId, BackendRegistry, ChatMessage, EmbeddingResult, GenerationRequest, GenerationStream,
    ModelHandle, ModelRequirements, ModelSpec, SelectionRequest, Token, WorkloadKind,
    default_registry, select,
};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;
use falcon_memory::{EstimateInputs, MemoryManager, ReservationId};

use crate::context::ContextWindow;
use crate::generation::GeneratedText;
use crate::request::{validate_chat_messages, validate_request};
use crate::streaming::drain_controlled;

struct Loaded {
    backend_id: BackendId,
    handle: ModelHandle,
    context_tokens: u32,
    /// Reservation held while the model is loaded; released on
    /// unload and on load failure. `None` when no memory manager
    /// is attached.
    reservation: Option<ReservationId>,
}

/// Owns the backends and the currently loaded model, if any.
pub struct InferenceEngine {
    registry: BackendRegistry,
    loaded: Option<Loaded>,
    window: ContextWindow,
    /// Memory manager, when attached. Without one, loads run with
    /// no budget check, as in Phases 4-7.
    memory: Option<MemoryManager>,
}

impl InferenceEngine {
    pub fn new(registry: BackendRegistry) -> Self {
        Self {
            registry,
            loaded: None,
            window: ContextWindow::new(0),
            memory: None,
        }
    }

    /// Attach a memory manager. Loads from here on reserve memory
    /// before touching the backend; unloads release it. This closes
    /// the Phase 7 gap on the engine path: `falcon run` / `falcon
    /// chat` now enforce the same budget as `models load`.
    pub fn set_memory_manager(&mut self, memory: MemoryManager) {
        self.memory = Some(memory);
    }

    pub fn memory_manager(&self) -> Option<&MemoryManager> {
        self.memory.as_ref()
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
    /// With a memory manager attached, the load reserves memory
    /// first; a load that does not fit is refused before the old
    /// model is unloaded and before the backend sees the new one.
    pub fn load(&mut self, spec: &ModelSpec, hardware: &HardwareProfile) -> Result<BackendId> {
        let mut reservation = None;
        if let Some(memory) = &self.memory {
            let inputs = EstimateInputs {
                file_size_bytes: std::fs::metadata(&spec.path)
                    .ok()
                    .map(|m| m.len())
                    .unwrap_or(0),
                architecture: None,
                quantization: None,
                context_tokens: spec.context_tokens,
                batch_tokens: 512,
                gpu_layers: spec.gpu_layers,
                gpu_offload_fraction: None,
                kv_bytes_per_token: None,
            };
            let snapshot = MemoryManager::snapshot(hardware);
            reservation = Some(memory.reserve("model", &inputs, &snapshot)?);
        }
        // Releasing the old reservation happens inside unload; if
        // the backend load below fails, the new reservation is
        // released too, so a failed load holds nothing.
        if let Err(e) = self.unload() {
            if let (Some(memory), Some(res)) = (&self.memory, reservation) {
                memory.release(res.id);
            }
            return Err(e);
        }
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
        let handle = match backend.load_model(spec) {
            Ok(handle) => handle,
            Err(e) => {
                if let (Some(memory), Some(res)) = (&self.memory, reservation) {
                    memory.release(res.id);
                }
                return Err(e);
            }
        };
        self.loaded = Some(Loaded {
            backend_id: selection.backend_id.clone(),
            handle,
            context_tokens: spec.context_tokens,
            reservation: reservation.map(|r| r.id),
        });
        self.window = ContextWindow::new(spec.context_tokens);
        Ok(selection.backend_id)
    }

    /// Generate text from the loaded model. Validates the request
    /// first; prompt fit is enforced by the backend, which owns the
    /// tokenizer. The request's timeout and cancellation token are
    /// honoured both by the backend and by the drain, so a slow
    /// backend still stops on time. The model stays loaded: call
    /// this as many times as needed without reloading.
    pub fn generate(&mut self, req: &GenerationRequest) -> Result<GeneratedText> {
        // Setup time is validation plus the `backend.generate()`
        // call, before the drain starts. It is recorded on the
        // result's timing, next to the drain's own split.
        let setup_started = std::time::Instant::now();
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| FalconError::Internal("no model is loaded".to_string()))?;
        validate_request(req, loaded.context_tokens)?;
        // The backend clears (or reuses only the shared prefix
        // of) the KV cache every generation, so tokens generated
        // by earlier generations are no longer in the window.
        // Resetting here keeps the window honest: it budgets this
        // generation only, instead of counting generated tokens
        // forever until the server wedges after about 31 full
        // generations at the default settings.
        self.window.reset();
        self.window.try_reserve(0, req.max_tokens)?;
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        let mut stream = backend.generate(loaded.handle, req)?;
        let setup = setup_started.elapsed();
        let mut out = drain_controlled(
            &mut stream,
            &req.stop_sequences,
            req.timeout,
            req.cancellation.as_ref(),
        )?;
        out.timing.setup = setup;
        self.window.record_generated(out.tokens_generated);
        Ok(out)
    }

    /// Generate a reply to a conversation. The messages are rendered
    /// through the loaded model's own chat template by the backend;
    /// FALCON never invents a template. `base` supplies the sampling
    /// settings; its prompt must be empty.
    pub fn generate_chat(
        &mut self,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GeneratedText> {
        validate_chat_messages(messages)?;
        if !base.prompt.trim().is_empty() {
            return Err(FalconError::Internal(
                "prompt and chat messages cannot both be set".to_string(),
            ));
        }
        let mut req = base.clone();
        req.chat_messages = messages.to_vec();
        self.generate(&req)
    }

    /// Start a generation and hand the caller the live token
    /// stream, instead of draining it here. The caller drains the
    /// stream (for example, the API forwards tokens as SSE) and
    /// then calls `record_generated` with the tokens that actually
    /// arrived, so the context window stays honest. The model
    /// stays loaded, and the caller must not start another
    /// generation on this engine until the stream is done: the
    /// API holds the engine lock for the whole drain, and the
    /// scheduler admits one generation per model at a time.
    pub fn generate_stream(&mut self, req: &GenerationRequest) -> Result<GenerationStream> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| FalconError::Internal("no model is loaded".to_string()))?;
        validate_request(req, loaded.context_tokens)?;
        // Same reset as `generate`: the window budgets this
        // generation only, and the caller records the tokens the
        // stream actually produced via `record_generated`.
        self.window.reset();
        self.window.try_reserve(0, req.max_tokens)?;
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        backend.generate(loaded.handle, req)
    }

    /// Streaming form of `generate_chat`: same template rules,
    /// returns the live stream instead of the drained text.
    pub fn generate_chat_stream(
        &mut self,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GenerationStream> {
        validate_chat_messages(messages)?;
        if !base.prompt.trim().is_empty() {
            return Err(FalconError::Internal(
                "prompt and chat messages cannot both be set".to_string(),
            ));
        }
        let mut req = base.clone();
        req.chat_messages = messages.to_vec();
        self.generate_stream(&req)
    }

    /// Tokenize text with the loaded model's own tokenizer. The
    /// model stays loaded. Fails when nothing is loaded, or when
    /// the backend has no tokenizer.
    pub fn tokenize(&mut self, text: &str) -> Result<Vec<Token>> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| FalconError::Internal("no model is loaded".to_string()))?;
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        backend.tokenize(loaded.handle, text)
    }

    /// Embed texts with the loaded model: one L2-normalised
    /// vector per text. Errors when no model is loaded. This is a
    /// blocking call: the API runs it on a blocking thread holding
    /// the engine lock, so it serialises with generations.
    pub fn embed(&mut self, texts: &[String]) -> Result<EmbeddingResult> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| FalconError::Internal("no model is loaded".to_string()))?;
        let backend = self.registry.get_mut(&loaded.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                loaded.backend_id
            ))
        })?;
        backend.embed(loaded.handle, texts)
    }

    /// Record tokens a streamed generation actually produced.
    /// Call once, when the stream ends, with the drained count.
    pub fn record_generated(&mut self, tokens: u32) {
        self.window.record_generated(tokens);
    }

    /// Unload the current model, if any. Never errors when nothing
    /// is loaded. The reservation is released whether the backend
    /// unload succeeds or not: the model is gone either way, and
    /// holding budget for a dropped handle would leak it.
    pub fn unload(&mut self) -> Result<()> {
        let Some(loaded) = self.loaded.take() else {
            return Ok(());
        };
        let reservation = loaded.reservation;
        if let (Some(memory), Some(id)) = (&self.memory, reservation) {
            memory.release(id);
        }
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
    fn tokenize_without_a_model_is_an_error() {
        let mut engine = engine_with_mock();
        let err = engine.tokenize("hi").unwrap_err();
        assert!(err.to_string().contains("no model is loaded"));
    }

    #[test]
    fn tokenize_uses_the_loaded_backends_tokenizer() {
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
        let tokens = engine.tokenize("hello brave new world").unwrap();
        assert_eq!(
            tokens,
            vec![
                Token::new(1000, "hello"),
                Token::new(1001, "brave"),
                Token::new(1002, "new"),
                Token::new(1003, "world"),
            ]
        );
        engine.unload().unwrap();
        assert!(engine.tokenize("hi").is_err());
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
    fn generate_stream_yields_tokens_and_records_them() {
        use crate::streaming::drain_controlled;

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
        let mut stream = engine
            .generate_stream(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 2,
                ..Default::default()
            })
            .unwrap();
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.text, "Hello from");
        assert!(out.finished);
        engine.record_generated(out.tokens_generated);
        assert_eq!(engine.context_window().used_tokens(), 2);
        engine.unload().unwrap();
    }

    #[test]
    fn two_sequential_requests_with_different_configs_no_reload() {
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
        let first = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 2,
                temperature: 0.0,
                top_k: 0,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(first.text, "Hello from");
        assert_eq!(first.tokens_generated, 2);
        assert!(first.finished);
        assert!(engine.is_loaded());
        let second = engine
            .generate(&GenerationRequest {
                prompt: "hi again".to_string(),
                max_tokens: 4,
                temperature: 0.9,
                top_k: 40,
                top_p: 0.5,
                repeat_penalty: 1.2,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(second.text, "Hello from the mock");
        assert_eq!(second.tokens_generated, 4);
        assert!(second.finished);
        assert!(engine.is_loaded());
        // The window resets per generation (B2 fix), so it holds
        // the second generation's 4 tokens, not the running total.
        assert_eq!(engine.context_window().used_tokens(), 4);
        engine.unload().unwrap();
    }

    #[test]
    fn many_small_generations_do_not_wedge_the_window() {
        // B2 repro, mock scale: a 10-token window with 2-token
        // generations would wedge after 5 generations if the
        // window kept counting forever (2 x 5 = 10, the 6th
        // reservation fails). Resetting per generation keeps
        // every generation answering.
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        engine
            .load(
                &ModelSpec {
                    path: file.path().to_path_buf(),
                    format: falcon_backends::ModelFormat::Gguf,
                    context_tokens: 10,
                    gpu_layers: None,
                },
                &hardware,
            )
            .unwrap();
        for turn in 0..12 {
            let out = engine
                .generate(&GenerationRequest {
                    prompt: "hi".to_string(),
                    max_tokens: 2,
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("turn {turn}: generation failed: {e}"));
            assert!(out.finished, "turn {turn}: generation did not finish");
            assert_eq!(engine.context_window().used_tokens(), 2);
        }
        engine.unload().unwrap();
    }

    #[test]
    fn pre_cancelled_request_is_cancelled_and_model_stays_loaded() {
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
        let out = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 6,
                cancellation: Some(falcon_backends::CancellationToken::cancelled()),
                ..Default::default()
            })
            .unwrap();
        assert!(out.cancelled);
        assert!(!out.finished);
        assert_eq!(out.tokens_generated, 0);
        assert!(engine.is_loaded());
        // The model still works after a cancelled request.
        let again = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 1,
                ..Default::default()
            })
            .unwrap();
        assert!(again.finished);
        engine.unload().unwrap();
    }

    #[test]
    fn chat_generation_uses_the_backend_template() {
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
        let out = engine
            .generate_chat(
                &[ChatMessage::user("hi")],
                &GenerationRequest {
                    max_tokens: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(out.text, "Hello from");
        assert!(out.finished);
        assert!(engine.is_loaded());
        engine.unload().unwrap();
    }

    #[test]
    fn chat_stream_yields_tokens_like_chat_generation() {
        use crate::streaming::drain_controlled;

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
        let mut stream = engine
            .generate_chat_stream(
                &[ChatMessage::user("hi")],
                &GenerationRequest {
                    max_tokens: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.text, "Hello from");
        assert!(out.finished);
        engine.record_generated(out.tokens_generated);
        assert_eq!(engine.context_window().used_tokens(), 2);
        engine.unload().unwrap();
    }

    #[test]
    fn chat_generation_rejects_a_prompt_in_the_base_request() {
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
            .generate_chat(
                &[ChatMessage::user("hi")],
                &GenerationRequest {
                    prompt: "hi".to_string(),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("cannot both be set"));
        engine.unload().unwrap();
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

    #[test]
    fn load_with_a_tiny_budget_is_refused_before_the_backend_runs() {
        use falcon_core::config::MemoryConfig;
        use falcon_memory::MemoryManager;

        let mut engine = engine_with_mock();
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(1024 * 1024);
        engine.set_memory_manager(MemoryManager::new(config));
        let hardware = detect().unwrap();
        let file = model_file();
        let err = engine
            .load(
                &ModelSpec {
                    path: file.path().to_path_buf(),
                    format: falcon_backends::ModelFormat::Gguf,
                    context_tokens: 2048,
                    gpu_layers: None,
                },
                &hardware,
            )
            .unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert!(!engine.is_loaded());
    }

    #[test]
    fn load_holds_a_reservation_until_unload() {
        use falcon_memory::MemoryManager;

        let mut engine = engine_with_mock();
        engine.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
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
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 1);
        assert!(engine.memory_manager().unwrap().reserved_ram() > 0);
        engine.unload().unwrap();
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 0);
        assert_eq!(engine.memory_manager().unwrap().reserved_ram(), 0);
    }

    #[test]
    fn twenty_five_load_unload_cycles_release_every_reservation() {
        // Repeated lifecycle operations with a memory manager:
        // every cycle must end with no reservation held, so the
        // budget does not shrink across a long session.
        use falcon_memory::MemoryManager;

        let mut engine = engine_with_mock();
        engine.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
        let hardware = detect().unwrap();
        let file = model_file();
        for cycle in 0..25 {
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
                .unwrap_or_else(|e| panic!("cycle {cycle}: load failed: {e}"));
            assert_eq!(
                engine.memory_manager().unwrap().reservation_count(),
                1,
                "cycle {cycle}: reservation missing while loaded"
            );
            let out = engine
                .generate(&GenerationRequest {
                    prompt: "hi".to_string(),
                    max_tokens: 1,
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("cycle {cycle}: generate failed: {e}"));
            assert!(out.finished, "cycle {cycle}: generation did not finish");
            engine
                .unload()
                .unwrap_or_else(|e| panic!("cycle {cycle}: unload failed: {e}"));
            assert!(!engine.is_loaded(), "cycle {cycle}: still loaded");
            assert_eq!(
                engine.memory_manager().unwrap().reservation_count(),
                0,
                "cycle {cycle}: reservation leaked"
            );
            assert_eq!(
                engine.memory_manager().unwrap().reserved_ram(),
                0,
                "cycle {cycle}: reserved RAM leaked"
            );
        }
    }

    #[test]
    fn failed_load_leaves_nothing_loaded_and_the_next_load_works() {
        // An interrupted or failed load must not leave the engine
        // half-loaded: the next load of a good model succeeds.
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let err = engine
            .load(
                &ModelSpec {
                    path: std::path::PathBuf::from("/no/such/model.gguf"),
                    format: falcon_backends::ModelFormat::Gguf,
                    context_tokens: 2048,
                    gpu_layers: None,
                },
                &hardware,
            )
            .unwrap_err();
        assert!(err.to_string().contains("not found") || err.to_string().contains("no such"));
        assert!(!engine.is_loaded());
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
        assert!(engine.is_loaded());
        let out = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 1,
                ..Default::default()
            })
            .unwrap();
        assert!(out.finished);
        engine.unload().unwrap();
    }

    #[test]
    fn zero_timeout_request_is_rejected_and_the_model_still_works() {
        // A request with a zero timeout is invalid, not a silent
        // instant cancellation: validation rejects it before the
        // backend runs, and the model stays loaded for the next
        // request.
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
                prompt: "hi".to_string(),
                max_tokens: 6,
                timeout: Some(std::time::Duration::from_nanos(0)),
                ..Default::default()
            })
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("timeout must be greater than zero")
        );
        assert!(engine.is_loaded());
        let again = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 2,
                ..Default::default()
            })
            .unwrap();
        assert!(again.finished, "model did not recover after rejection");
        assert_eq!(again.text, "Hello from");
        engine.unload().unwrap();
    }
}
