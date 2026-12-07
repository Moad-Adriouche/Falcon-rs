//! The backend boundary. One object-safe trait, `Send + Sync`, no
//! backend-specific types in the signatures. Everything above this
//! crate speaks `ModelSpec`, `GenerationRequest`, `GenerationStream`.

use falcon_core::{FalconError, Result};

use crate::types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport, ChatMessage,
    EmbeddingResult, GenerationRequest, GenerationStream, ModelHandle, ModelSpec, Token,
};

/// An inference backend. The llama.cpp adapter implements this in
/// Phase 4; until then the mock backends are the only implementations.
pub trait InferenceBackend: Send + Sync {
    fn id(&self) -> BackendId;
    fn kind(&self) -> BackendKind;
    fn capabilities(&self) -> BackendCapabilities;
    fn health(&self) -> BackendHealth;

    /// Load a model. Returns a handle the caller passes back to
    /// `generate` / `unload_model`. Loading is lazy where the backend
    /// allows it; the handle is valid until unloaded or shutdown.
    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle>;

    /// Unload a model loaded by this backend. Unknown handles are an
    /// error, not a silent no-op.
    fn unload_model(&mut self, handle: ModelHandle) -> Result<()>;

    /// Generate text from a loaded model. Returns a stream of token
    /// events; the caller drains it to completion or drops it to stop
    /// early (cancellation support is reported in capabilities).
    /// When the request carries `chat_messages`, the backend renders
    /// them through the model's own chat template first.
    fn generate(
        &mut self,
        handle: ModelHandle,
        req: &GenerationRequest,
    ) -> Result<GenerationStream>;

    /// Render a conversation through the loaded model's own chat
    /// template, returning the prompt text. Fails when the model has
    /// no chat template. FALCON never invents a template.
    fn apply_chat_template(
        &mut self,
        handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String>;

    /// Embed texts with a loaded model: one L2-normalised vector
    /// per text, in input order. The backend picks the pooling:
    /// the llama.cpp adapter uses mean pooling over the text's
    /// tokens. Empty input, or an empty text, is an error. A
    /// backend that cannot embed reports that instead of vectors.
    fn embed(&mut self, handle: ModelHandle, texts: &[String]) -> Result<EmbeddingResult>;

    /// Tokenize text with the loaded model's own tokenizer, in
    /// order, with the decoded piece for each token. The flags
    /// match generation: special tokens are added when the model
    /// adds them, and special tokens in the text are parsed. The
    /// default is an error: a backend without a tokenizer says so
    /// instead of making up a count.
    fn tokenize(&mut self, handle: ModelHandle, text: &str) -> Result<Vec<Token>> {
        let _ = (handle, text);
        Err(FalconError::Internal(format!(
            "backend '{}' has no tokenizer",
            self.id()
        )))
    }

    /// Memory the backend holds right now.
    fn memory_usage(&self) -> BackendMemoryReport;

    /// Release everything the backend owns. Idempotent: safe to call
    /// on an already-shut-down backend.
    fn shutdown(&mut self) -> Result<()>;
}
