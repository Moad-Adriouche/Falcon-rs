//! The single-model engine: a thin wrapper over a one-entry
//! [`ModelPool`], kept for the CLI paths that load one model
//! and run it. There is one load path now, the pool's; this
//! type only fixes the name. Multi-model callers use the pool
//! directly.

use std::path::PathBuf;

use falcon_backends::{
    BackendId, BackendRegistry, ChatMessage, EmbeddingResult, GenerationRequest, GenerationStream,
    ModelSpec, Token,
};
use falcon_core::Result;
use falcon_hardware::HardwareProfile;
use falcon_memory::MemoryManager;

use crate::context::ContextWindow;
use crate::generation::GeneratedText;
use crate::pool::ModelPool;

/// Most input texts one embedding call accepts.
pub const MAX_EMBED_INPUTS: usize = 64;
/// Most tokens one embedding text may hold. Matches the
/// llama.cpp batch limit the embedding context decodes in one
/// batch; a smaller loaded context lowers it further.
pub const MAX_EMBED_TOKENS_PER_TEXT: u32 = 2048;
/// Most tokens one embedding call decodes in total, across all
/// its texts, so one request cannot hold the model for an
/// unbounded run of long texts.
pub const MAX_EMBED_TOKENS_TOTAL: u32 = 16384;

/// Pool name the single-model engine loads under.
const ENGINE_NAME: &str = "engine";

/// Owns the backends and at most one loaded model.
pub struct InferenceEngine {
    pool: ModelPool,
    /// Mirror of the pool entry window, so `context_window`
    /// can return a reference even with nothing loaded.
    window: ContextWindow,
    /// Mirrors of the loaded backend and file, for the same
    /// reason: the pool hands out owned values now that it
    /// is internally synchronised.
    backend: Option<BackendId>,
    path: Option<PathBuf>,
}

impl InferenceEngine {
    pub fn new(registry: BackendRegistry) -> Self {
        Self {
            pool: ModelPool::new(registry),
            window: ContextWindow::new(0),
            backend: None,
            path: None,
        }
    }

    /// Attach a memory manager. Loads from here on reserve
    /// memory before touching the backend; unloads release
    /// it, so `falcon run` / `falcon chat` enforce the same
    /// budget as `models load`.
    pub fn set_memory_manager(&mut self, memory: MemoryManager) {
        self.pool.set_memory_manager(memory);
    }

    pub fn memory_manager(&self) -> Option<&MemoryManager> {
        self.pool.memory_manager()
    }

    /// Engine with the default backends (llama.cpp as the CPU path).
    pub fn with_default_backends() -> Self {
        Self::new(falcon_backends::default_registry())
    }

    pub fn is_loaded(&self) -> bool {
        self.pool.is_loaded(ENGINE_NAME)
    }

    pub fn loaded_backend(&self) -> Option<&BackendId> {
        self.backend.as_ref()
    }

    /// File of the loaded model, if any. Identity check for
    /// callers that track the loaded model by name: after a
    /// failed switch this still names the old model, because
    /// the old model is still loaded (see `load`).
    pub fn loaded_path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }

    pub fn context_window(&self) -> &ContextWindow {
        &self.window
    }

    fn sync_window(&mut self) {
        self.window = self
            .pool
            .context_window(ENGINE_NAME)
            .unwrap_or_else(|| ContextWindow::new(0));
    }

    /// Select a backend for the model and load it, replacing
    /// any model already loaded. The new model loads before
    /// the old one drops, so a failed switch leaves the old
    /// model loaded and usable; both reservations are held
    /// during the switch, so a switch that only fits after
    /// unloading is refused up front instead of wedging
    /// half-switched.
    pub fn load(&mut self, spec: &ModelSpec, hardware: &HardwareProfile) -> Result<BackendId> {
        let backend = self.pool.load(ENGINE_NAME, spec, hardware)?;
        self.backend = Some(backend.clone());
        self.path = Some(spec.path.clone());
        self.sync_window();
        Ok(backend)
    }

    /// Generate text from the loaded model. Validates first;
    /// prompt fit is enforced by the backend, which owns the
    /// tokenizer. The model stays loaded.
    pub fn generate(&mut self, req: &GenerationRequest) -> Result<GeneratedText> {
        let out = self.pool.generate(ENGINE_NAME, req)?;
        self.sync_window();
        Ok(out)
    }

    /// Generate a reply to a conversation, rendered through
    /// the loaded model's own chat template by the backend.
    /// `base` supplies sampling; its prompt must be empty.
    pub fn generate_chat(
        &mut self,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GeneratedText> {
        let out = self.pool.generate_chat(ENGINE_NAME, messages, base)?;
        self.sync_window();
        Ok(out)
    }

    /// Start a generation and hand back the live token stream.
    /// The caller drains it, then calls `record_generated`
    /// with the tokens that actually arrived.
    pub fn generate_stream(&mut self, req: &GenerationRequest) -> Result<GenerationStream> {
        let stream = self.pool.generate_stream(ENGINE_NAME, req)?;
        self.sync_window();
        Ok(stream)
    }

    /// Streaming form of `generate_chat`.
    pub fn generate_chat_stream(
        &mut self,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GenerationStream> {
        let stream = self
            .pool
            .generate_chat_stream(ENGINE_NAME, messages, base)?;
        self.sync_window();
        Ok(stream)
    }

    /// Tokenize text with the loaded model's own tokenizer.
    pub fn tokenize(&mut self, text: &str) -> Result<Vec<Token>> {
        self.pool.tokenize(ENGINE_NAME, text)
    }

    /// Embed texts with the loaded model, bounded by the
    /// MAX_EMBED limits before the backend sees the work.
    /// Over-limit input is an `InvalidRequest` (API 400).
    pub fn embed(&mut self, texts: &[String]) -> Result<EmbeddingResult> {
        self.pool.embed(ENGINE_NAME, texts)
    }

    /// Record tokens a streamed generation actually produced.
    pub fn record_generated(&mut self, tokens: u32) {
        self.pool.record_generated(ENGINE_NAME, tokens);
        self.sync_window();
    }

    /// Unload the current model, if any. Never errors when
    /// nothing is loaded.
    pub fn unload(&mut self) -> Result<()> {
        let result = self.pool.unload(ENGINE_NAME);
        self.backend = None;
        self.path = None;
        self.sync_window();
        result
    }

    /// Unload the model and shut every backend down. Best
    /// effort: a backend that fails to shut down does not
    /// fail the call.
    pub fn shutdown(self) -> Result<()> {
        self.pool.shutdown()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::MockBackend;
    use falcon_core::FalconError;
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
        assert!(err.to_string().contains("is not loaded"));
    }

    #[test]
    fn tokenize_without_a_model_is_an_error() {
        let mut engine = engine_with_mock();
        let err = engine.tokenize("hi").unwrap_err();
        assert!(err.to_string().contains("is not loaded"));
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

    fn engine_with_loaded_mock(context_tokens: u32) -> (InferenceEngine, tempfile::NamedTempFile) {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        engine
            .load(
                &ModelSpec {
                    path: file.path().to_path_buf(),
                    format: falcon_backends::ModelFormat::Gguf,
                    context_tokens,
                    gpu_layers: None,
                },
                &hardware,
            )
            .unwrap();
        (engine, file)
    }

    #[test]
    fn embed_limits_are_invalid_requests_not_internal_errors() {
        let (mut engine, _file) = engine_with_loaded_mock(4096);
        // Mock tokenization is one token per word.
        let too_many: Vec<String> = (0..=MAX_EMBED_INPUTS)
            .map(|i| format!("text {i}"))
            .collect();
        let err = engine.embed(&too_many).unwrap_err();
        assert!(matches!(err, FalconError::InvalidRequest(_)), "{err}");
        assert!(err.to_string().contains("too many input texts"), "{err}");

        let long_text = vec!["word ".repeat(MAX_EMBED_TOKENS_PER_TEXT as usize + 1)];
        let err = engine.embed(&long_text).unwrap_err();
        assert!(matches!(err, FalconError::InvalidRequest(_)), "{err}");
        assert!(err.to_string().contains("per text"), "{err}");

        // Each text fits, the total does not.
        let many_long: Vec<String> = (0..9).map(|_| "word ".repeat(2000)).collect();
        let err = engine.embed(&many_long).unwrap_err();
        assert!(matches!(err, FalconError::InvalidRequest(_)), "{err}");
        assert!(err.to_string().contains("per request"), "{err}");

        let err = engine.embed(&[]).unwrap_err();
        assert!(matches!(err, FalconError::InvalidRequest(_)), "{err}");
        // Within the limits, embedding still works.
        let out = engine.embed(&["hello world".to_string()]).unwrap();
        assert_eq!(out.vectors.len(), 1);
        engine.unload().unwrap();
    }

    #[test]
    fn embed_per_text_limit_follows_a_small_context() {
        let (mut engine, _file) = engine_with_loaded_mock(8);
        let err = engine
            .embed(&["one two three four five six seven eight nine".to_string()])
            .unwrap_err();
        assert!(err.to_string().contains("(8 tokens per text)"), "{err}");
        engine.unload().unwrap();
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
    fn failed_switch_keeps_the_old_model_loaded_and_usable() {
        // Regression: load used to unload the old model first,
        // so a failed switch left nothing loaded while callers
        // still believed the old model was there.
        use falcon_memory::MemoryManager;

        let mut engine = engine_with_mock();
        engine.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
        let hardware = detect().unwrap();
        let old_file = model_file();
        let spec = |path: std::path::PathBuf, context_tokens: u32| ModelSpec {
            path,
            format: falcon_backends::ModelFormat::Gguf,
            context_tokens,
            gpu_layers: None,
        };
        engine
            .load(&spec(old_file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        let reserved_before = engine.memory_manager().unwrap().reserved_ram();
        assert!(reserved_before > 0);

        // Backend load failure: the file does not exist.
        let err = engine
            .load(
                &spec(std::path::PathBuf::from("/no/such/model.gguf"), 2048),
                &hardware,
            )
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");
        assert!(engine.is_loaded());
        assert_eq!(engine.loaded_path(), Some(old_file.path()));
        // No reservation leaked for the failed model, and the
        // old model's reservation is still the only one.
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 1);
        assert_eq!(
            engine.memory_manager().unwrap().reserved_ram(),
            reserved_before
        );
        // The old model still generates.
        let out = engine
            .generate(&GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 2,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(out.text, "Hello from");

        // Selection failure: context past the mock's 8192 max.
        // This path used to leak the new reservation as well.
        let other_file = model_file();
        let err = engine
            .load(&spec(other_file.path().to_path_buf(), 16384), &hardware)
            .unwrap_err();
        assert!(err.to_string().contains("no backend can run"), "{err}");
        assert_eq!(engine.loaded_path(), Some(old_file.path()));
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 1);
        assert_eq!(
            engine.memory_manager().unwrap().reserved_ram(),
            reserved_before
        );

        // A good switch still works after the failures, and
        // still holds exactly one reservation.
        engine
            .load(&spec(other_file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        assert_eq!(engine.loaded_path(), Some(other_file.path()));
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 1);
        engine.unload().unwrap();
        assert_eq!(engine.loaded_path(), None);
        assert_eq!(engine.memory_manager().unwrap().reservation_count(), 0);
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
        assert!(err.to_string().contains("timeout is out of range"));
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
