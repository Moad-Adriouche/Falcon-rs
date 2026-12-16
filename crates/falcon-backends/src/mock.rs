//! Stand-in backends. `MockBackend` is the CPU path until the
//! llama.cpp adapter lands in Phase 4, and the backend tests use in
//! every later phase. `FailingBackend` is the backend that always
//! says no, for failure-path tests.

use std::collections::HashSet;
use std::sync::mpsc;

use falcon_core::{FalconError, Result};

use crate::traits::InferenceBackend;
use crate::types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport, ChatMessage,
    EmbeddingResult, FinishReason, GenerationEvent, GenerationRequest, GenerationStream,
    ModelFormat, ModelHandle, ModelSpec, Token,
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

/// Deterministic mock embedding: hash the text, feed it to a
/// small LCG, take 8 values in [-1, 1], then L2-normalise. Same
/// text always gives the same vector; different texts differ.
fn mock_embedding(text: &str) -> Vec<f32> {
    let mut state: u64 = 0xcbf29ce484222325;
    for b in text.as_bytes() {
        state ^= *b as u64;
        state = state.wrapping_mul(0x100000001b3);
    }
    let mut out = Vec::with_capacity(8);
    for _ in 0..8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        out.push((unit * 2.0 - 1.0) as f32);
    }
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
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
        if req.prompt.trim().is_empty() && req.chat_messages.is_empty() {
            return Err(FalconError::Internal(
                "prompt must not be empty".to_string(),
            ));
        }
        // Fixed tokens, capped by max_tokens, sent from a worker
        // thread so the caller can drain the stream lazily. The token
        // and the timeout are checked before each token, so a
        // cancelled request ends with `Cancelled`, not `Finished`.
        // JSON mode emits JSON-shaped fixed tokens instead, so API
        // tests can check the output parses as JSON end to end.
        let words: &[&str] = if req.json_mode {
            &["{\"hello\":", " \"mock\"}"]
        } else {
            &["Hello", " from", " the", " mock", " backend", "."]
        };
        let tokens: Vec<String> = words
            .iter()
            .map(|s| s.to_string())
            .take(req.max_tokens as usize)
            .collect();
        let count = tokens.len() as u32;
        // The cap cut the fixed text short: that is a length
        // finish, like a real backend hitting max_tokens.
        let reason = if (req.max_tokens as usize) < words.len() {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        let deadline = req
            .timeout
            .and_then(|t| std::time::Instant::now().checked_add(t));
        let token = req.cancellation.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut sent = 0;
            for token_text in tokens {
                if token.as_ref().is_some_and(|t| t.is_cancelled())
                    || deadline.is_some_and(|d| std::time::Instant::now() >= d)
                {
                    let _ = tx.send(GenerationEvent::Cancelled {
                        tokens_generated: sent,
                    });
                    return;
                }
                if tx.send(GenerationEvent::Token(token_text)).is_err() {
                    return;
                }
                sent += 1;
            }
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: count,
                reason,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    /// Embed texts. Mock-only: 8-dim vectors from a hash of the
    /// text, L2-normalised like the real backend's. Similar texts
    /// do not land near each other; the mock only proves the
    /// plumbing, never similarity. Prompt tokens are whitespace
    /// word counts, not real tokenization.
    fn embed(&mut self, handle: ModelHandle, texts: &[String]) -> Result<EmbeddingResult> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        if texts.is_empty() {
            return Err(FalconError::invalid_request(
                "at least one text is required",
            ));
        }
        let mut vectors = Vec::with_capacity(texts.len());
        let mut prompt_tokens = 0u32;
        for text in texts {
            if text.trim().is_empty() {
                return Err(FalconError::invalid_request("text must not be empty"));
            }
            prompt_tokens += text.split_whitespace().count() as u32;
            vectors.push(mock_embedding(text));
        }
        Ok(EmbeddingResult {
            vectors,
            prompt_tokens,
        })
    }

    fn apply_chat_template(
        &mut self,
        handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        // Test stand-in only: the mock has no model template, so it
        // joins the turns as plain lines. The real backend always
        // uses the model's own template.
        Ok(messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn tokenize(&mut self, handle: ModelHandle, text: &str) -> Result<Vec<Token>> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        // Mock-only split, not a real tokenizer: one token per
        // whitespace-separated word, ids from 1000 up. Tests use
        // it to check plumbing, never as a real token count.
        Ok(text
            .split_whitespace()
            .enumerate()
            .map(|(i, word)| Token::new(1000 + i as i32, word))
            .collect())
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

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "failing backend cannot embed".to_string(),
        ))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        _messages: &[ChatMessage],
    ) -> Result<String> {
        Err(FalconError::Internal(
            "failing backend has no chat template".to_string(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::CancellationToken;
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
                GenerationEvent::PromptTokens { .. } => {
                    panic!("mock backend sends no prompt count")
                }
                GenerationEvent::Finished {
                    tokens_generated,
                    reason,
                } => {
                    assert_eq!(tokens_generated, 3);
                    // max_tokens cut the fixed text short.
                    assert_eq!(reason, FinishReason::Length);
                }
                GenerationEvent::Cancelled { .. } => panic!("mock generation was cancelled"),
                GenerationEvent::BackendTimings { .. } => {
                    panic!("mock backend sends no timings")
                }
                GenerationEvent::Error { message } => panic!("mock generation failed: {message}"),
                GenerationEvent::ContextSettingsMismatch { mismatches } => {
                    panic!("mock has no context to mismatch: {mismatches:?}")
                }
            }
        }
        assert_eq!(tokens, vec!["Hello", " from", " the"]);
        backend.unload_model(handle).unwrap();
        assert!(backend.generate(handle, &req).is_err());
    }

    #[test]
    fn cancelled_request_ends_with_cancelled_not_finished() {
        let mut backend = MockBackend::cpu();
        let file = model_file();
        let handle = backend
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let req = GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 6,
            cancellation: Some(CancellationToken::cancelled()),
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        let mut cancelled = false;
        let mut tokens = 0;
        while let Some(event) = stream.next() {
            match event {
                GenerationEvent::Token(_) => tokens += 1,
                GenerationEvent::PromptTokens { .. } => {
                    panic!("mock backend sends no prompt count")
                }
                GenerationEvent::Finished { .. } => panic!("cancelled request finished"),
                GenerationEvent::Cancelled { tokens_generated } => {
                    cancelled = true;
                    assert_eq!(tokens_generated, 0);
                }
                GenerationEvent::BackendTimings { .. } => {
                    panic!("mock backend sends no timings")
                }
                GenerationEvent::Error { message } => panic!("mock generation failed: {message}"),
                GenerationEvent::ContextSettingsMismatch { mismatches } => {
                    panic!("mock has no context to mismatch: {mismatches:?}")
                }
            }
        }
        assert!(cancelled, "expected a Cancelled event");
        assert_eq!(tokens, 0);
        backend.unload_model(handle).unwrap();
    }

    #[test]
    fn chat_template_joins_turns_for_the_mock() {
        let mut backend = MockBackend::cpu();
        let file = model_file();
        let handle = backend
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let rendered = backend
            .apply_chat_template(
                handle,
                &[ChatMessage::user("hi"), ChatMessage::assistant("hello")],
            )
            .unwrap();
        assert!(rendered.contains("user: hi"));
        assert!(rendered.contains("assistant: hello"));
        backend.unload_model(handle).unwrap();
    }

    #[test]
    fn tokenize_splits_on_whitespace_with_mock_ids() {
        let mut backend = MockBackend::cpu();
        let file = model_file();
        let handle = backend
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let tokens = backend.tokenize(handle, "hello brave new world").unwrap();
        assert_eq!(
            tokens,
            vec![
                Token::new(1000, "hello"),
                Token::new(1001, "brave"),
                Token::new(1002, "new"),
                Token::new(1003, "world"),
            ]
        );
        assert!(backend.tokenize(handle, "").unwrap().is_empty());
        assert!(backend.tokenize(handle, "  spaced   out  ").unwrap().len() == 2);
        backend.unload_model(handle).unwrap();
    }

    #[test]
    fn tokenize_unknown_handle_fails() {
        let mut backend = MockBackend::cpu();
        assert!(backend.tokenize(ModelHandle(99), "hi").is_err());
    }

    #[test]
    fn embed_returns_one_normalised_vector_per_text() {
        let mut backend = MockBackend::cpu();
        let file = model_file();
        let handle = backend
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let out = backend
            .embed(
                handle,
                &["hello world".to_string(), "hello world".to_string()],
            )
            .unwrap();
        assert_eq!(out.vectors.len(), 2);
        assert_eq!(out.vectors[0].len(), 8);
        // Same text gives the same vector, and it is unit length.
        assert_eq!(out.vectors[0], out.vectors[1]);
        let norm = out.vectors[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm was {norm}");
        // Mock prompt tokens are word counts: 2 + 2.
        assert_eq!(out.prompt_tokens, 4);
        // Unknown handle, empty input and empty text all fail.
        assert!(backend.embed(ModelHandle(99), &["x".to_string()]).is_err());
        assert!(backend.embed(handle, &[]).is_err());
        assert!(backend.embed(handle, &["  ".to_string()]).is_err());
        backend.unload_model(handle).unwrap();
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
    fn failure_then_recovery_on_a_working_backend() {
        // A backend failure must not poison the runtime: the
        // failing backend refuses the load, and the same model
        // then loads and generates on a working backend.
        let file = model_file();
        let mut failing = FailingBackend::new();
        assert!(
            failing
                .load_model(&spec(file.path().to_path_buf()))
                .is_err()
        );
        let mut working = MockBackend::cpu();
        let handle = working
            .load_model(&spec(file.path().to_path_buf()))
            .unwrap();
        let req = GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 2,
            ..Default::default()
        };
        let mut stream = working.generate(handle, &req).unwrap();
        let mut tokens = Vec::new();
        while let Some(event) = stream.next() {
            match event {
                GenerationEvent::Token(t) => tokens.push(t),
                GenerationEvent::Finished { .. } => {}
                GenerationEvent::Cancelled { .. } => panic!("recovered generation cancelled"),
                GenerationEvent::PromptTokens { .. } => {
                    panic!("mock backend sends no prompt count")
                }
                GenerationEvent::BackendTimings { .. } => {
                    panic!("mock backend sends no timings")
                }
                GenerationEvent::Error { message } => panic!("mock generation failed: {message}"),
                GenerationEvent::ContextSettingsMismatch { mismatches } => {
                    panic!("mock has no context to mismatch: {mismatches:?}")
                }
            }
        }
        assert_eq!(tokens, vec!["Hello", " from"]);
        working.unload_model(handle).unwrap();
    }

    #[test]
    fn fifty_load_unload_cycles_leave_no_handles_behind() {
        // Repeated lifecycle operations: every cycle loads,
        // generates, and unloads, and the backend ends with no
        // loaded handles and fresh handle ids each time.
        let mut backend = MockBackend::cpu();
        let file = model_file();
        for cycle in 0..50 {
            let handle = backend
                .load_model(&spec(file.path().to_path_buf()))
                .unwrap_or_else(|e| panic!("cycle {cycle}: load failed: {e}"));
            let req = GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 1,
                ..Default::default()
            };
            let mut stream = backend.generate(handle, &req).unwrap();
            let mut finished = false;
            while let Some(event) = stream.next() {
                if matches!(event, GenerationEvent::Finished { .. }) {
                    finished = true;
                }
            }
            assert!(finished, "cycle {cycle}: generation did not finish");
            backend
                .unload_model(handle)
                .unwrap_or_else(|e| panic!("cycle {cycle}: unload failed: {e}"));
            // The handle is dead after unload.
            assert!(
                backend.generate(handle, &req).is_err(),
                "cycle {cycle}: unloaded handle still generates"
            );
        }
        assert!(backend.shutdown().is_ok());
    }

    #[test]
    fn default_registry_has_the_llama_cpp_backend() {
        let registry = crate::default_registry();
        assert_eq!(registry.ids(), vec![BackendId::new("llama-cpp")]);
    }
}
