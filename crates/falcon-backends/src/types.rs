//! Plain types shared by the backend trait, registry and selector.
//! No backend-specific types here: the llama.cpp adapter is the only
//! place that may name `llama-cpp-2` types.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// A cooperative cancellation token. Clones share one flag, so a
/// caller can hand a clone to another thread and cancel a generation
/// from there while the worker checks the flag between tokens.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A token that is already cancelled. Useful for tests and for
    /// requests that should stop before they start.
    pub fn cancelled() -> Self {
        let token = Self::new();
        token.cancel();
        token
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

// Two tokens are equal when they are the same token (same shared
// flag), not when they happen to agree on cancelled or not.
impl PartialEq for CancellationToken {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.flag, &other.flag)
    }
}

impl Eq for CancellationToken {}

/// One message in a conversation. The backend renders these through
/// the model's own chat template; FALCON never invents a template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
        }
    }
}

impl fmt::Display for ChatRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }
}

/// A backend's unique id, e.g. `cpu` or `llama-cpp`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendId(String);

impl BackendId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for BackendId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// What a backend executes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Vulkan,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendKind::Cpu => write!(f, "cpu"),
            BackendKind::Cuda => write!(f, "cuda"),
            BackendKind::Vulkan => write!(f, "vulkan"),
        }
    }
}

/// Model file formats a backend can load. GGUF first; more formats
/// get added here when a backend supports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Gguf,
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelFormat::Gguf => write!(f, "gguf"),
        }
    }
}

/// What a backend says it can do. Backends report this; FALCON does
/// not guess it for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Formats `load_model` accepts.
    pub formats: Vec<ModelFormat>,
    /// Largest context the backend will accept, if it has a limit.
    pub max_context_tokens: Option<u32>,
    /// `generate` streams tokens instead of returning one string.
    pub streaming: bool,
    /// A generation in progress can be cancelled.
    pub cancellation: bool,
    /// Some model layers can run on the GPU.
    pub gpu_offload: bool,
    /// Generations this backend runs at the same time.
    pub max_concurrent_generations: u32,
}

/// A backend's current health.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendHealth {
    Healthy,
    Degraded { reason: String },
    Unavailable { reason: String },
}

impl BackendHealth {
    /// Usable for selection. Degraded backends still run, but score
    /// lower; unavailable ones are never selected.
    pub fn is_usable(&self) -> bool {
        !matches!(self, BackendHealth::Unavailable { .. })
    }
}

/// Memory a backend reports for itself. FALCON does not pretend to
/// measure inside a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendMemoryReport {
    /// Bytes the backend currently holds.
    pub used_bytes: u64,
    /// Bytes still available to it, if it knows.
    pub available_bytes: Option<u64>,
}

/// A model to load: path, format and execution hints. The backend
/// decides how to honour `gpu_layers`; `None` means backend's choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub path: PathBuf,
    pub format: ModelFormat,
    /// Context window in tokens.
    pub context_tokens: u32,
    /// Layers to offload to the GPU. `Some(0)` forces CPU-only.
    pub gpu_layers: Option<u32>,
}

/// Opaque handle for a loaded model. Only the backend that issued it
/// understands the number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelHandle(pub u64);

/// One token from a model's own tokenizer: the vocabulary id and
/// the piece it decodes to. Joining the pieces in order gives back
/// the tokenized text, plus any special tokens the tokenizer added.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: i32,
    pub piece: String,
}

impl Token {
    pub fn new(id: i32, piece: impl Into<String>) -> Self {
        Self {
            id,
            piece: piece.into(),
        }
    }
}

/// One generation request. Validation (ranges, empty prompt, context
/// overflow) happens in `falcon-inference` before the backend sees
/// it, so every backend gets the same guarantees. Exactly one of
/// `prompt` and `chat_messages` must be set: a plain prompt, or a
/// conversation the backend renders through the model's own chat
/// template.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationRequest {
    pub prompt: String,
    pub chat_messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    /// Presence penalty, -2.0 to 2.0 (the OpenAI range). A
    /// positive value penalises tokens that already appeared,
    /// once, however often they appeared. 0.0 disables it.
    pub presence_penalty: f32,
    /// Frequency penalty, -2.0 to 2.0. A positive value
    /// penalises tokens in proportion to how often they already
    /// appeared. 0.0 disables it.
    pub frequency_penalty: f32,
    /// Minimum-p filtering, [0.0, 1.0]. 0.0 disables it.
    pub min_p: f32,
    /// Sampler seed. `None` means the backend picks one (currently
    /// the wall clock), so runs differ. A set seed repeats the run
    /// for the same model, prompt and flags; greedy decoding
    /// ignores it, since no sampling happens.
    pub seed: Option<u64>,
    /// Inference threads for the backend context. `None` means the
    /// backend default. Applies when the context is created, on the
    /// first generation after a load; a later request reuses it.
    pub threads: Option<u32>,
    /// Threads for prompt processing (batch decode) in the backend
    /// context. `None` means the same as `threads` when that is
    /// set, else the backend default. Split from `threads` because
    /// prompt processing is parallel-friendly while single-token
    /// generation is not. Also a context-creation setting.
    pub threads_batch: Option<u32>,
    /// Ask the backend for flash attention. `false` leaves the
    /// backend default. The backend warns and continues without it
    /// when it cannot honour the request.
    pub flash_attn: bool,
    pub stop_sequences: Vec<String>,
    /// Wall-clock limit for the generation. The backend stops and
    /// reports cancellation when it runs out; `None` means no limit.
    pub timeout: Option<Duration>,
    /// Cooperative cancellation. The backend checks the flag between
    /// tokens; cancelling it stops the generation. `None` means the
    /// request cannot be cancelled except by dropping the stream.
    pub cancellation: Option<CancellationToken>,
    /// JSON mode: constrain sampling to valid JSON (an object or
    /// array, any shape) with a grammar. Backends that cannot
    /// constrain sampling ignore this; the llama.cpp backend
    /// applies the JSON grammar. Not a schema: no field is
    /// guaranteed, only that the output parses as JSON.
    pub json_mode: bool,
}

impl Default for GenerationRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            chat_messages: Vec::new(),
            max_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            min_p: 0.0,
            seed: None,
            threads: None,
            threads_batch: None,
            flash_attn: false,
            stop_sequences: Vec::new(),
            timeout: None,
            cancellation: None,
            json_mode: false,
        }
    }
}

/// Why a generation finished. `Stop` is a natural end: EOS or a
/// stop sequence. `Length` means the `max_tokens` cap cut it off;
/// the model may have had more to say. The API reports these as
/// the OpenAI `finish_reason` values "stop" and "length".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    /// The OpenAI `finish_reason` string.
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

/// One event from a running generation.
#[derive(Debug, Clone, PartialEq)]
pub enum GenerationEvent {
    Token(String),
    /// How many tokens the backend counted in the prompt, from its
    /// own tokenization of the prompt it actually processed. Sent
    /// once, before the first token. Backends without a tokenizer
    /// send nothing, and the count stays unknown rather than made
    /// up. For chat requests the backend counts the rendered
    /// prompt, not the raw messages.
    PromptTokens {
        count: u32,
    },
    Finished {
        tokens_generated: u32,
        reason: FinishReason,
    },
    /// The backend failed mid-generation, after the stream had
    /// already started. Text sent before this event is partial:
    /// callers must surface the failure, not present the partial
    /// text as a finished reply. The message is the backend's
    /// error text, without any wrapper prefix.
    Error {
        message: String,
    },
    /// The generation stopped early because the cancellation token
    /// was cancelled or the timeout ran out. Text sent before this
    /// event is still valid.
    Cancelled {
        tokens_generated: u32,
    },
    /// What the backend measured about its own work, from its own
    /// perf counters (llama.cpp's `LlamaContext::timings`). Sent
    /// once, before `Finished` or `Cancelled`, when the backend
    /// has a context to measure. Backends without perf counters
    /// send nothing, and the numbers stay unknown rather than
    /// made up. Times are milliseconds.
    BackendTimings {
        prompt_eval_ms: f64,
        prompt_tokens: u32,
        eval_ms: f64,
        eval_tokens: u32,
        /// Total time spent in the sampler across this generation,
        /// milliseconds, measured in FALCON around each sample call.
        /// The binding exposes no sampler counter (llama.cpp keeps
        /// `t_sample_ms` in its perf struct, but `llama-cpp-2`
        /// 0.1.161 does not surface it), so this wall-clock sum
        /// around `sampler.sample` is the closest available number.
        /// 0.0 when the backend did not measure it.
        sample_ms: f64,
    },
}

/// What a timed wait on a stream found.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamPoll {
    Event(GenerationEvent),
    /// Nothing arrived before the wait ran out.
    Timeout,
    /// The backend closed the stream without a final event.
    Closed,
}

/// The receiving end of a generation. A channel, not a future: the
/// trait stays sync (D-01) and backends generate on worker threads.
pub struct GenerationStream {
    receiver: mpsc::Receiver<GenerationEvent>,
}

impl GenerationStream {
    pub fn new(receiver: mpsc::Receiver<GenerationEvent>) -> Self {
        Self { receiver }
    }

    /// Next event, blocking until one arrives or the backend closes
    /// the stream. `None` means the stream ended without `Finished`.
    pub fn next(&mut self) -> Option<GenerationEvent> {
        self.receiver.recv().ok()
    }

    /// Next event, waiting at most `timeout`. `Timeout` means
    /// nothing arrived in time; `Closed` means the backend went away
    /// without a final event.
    pub fn poll_timeout(&mut self, timeout: Duration) -> StreamPoll {
        match self.receiver.recv_timeout(timeout) {
            Ok(event) => StreamPoll::Event(event),
            Err(mpsc::RecvTimeoutError::Timeout) => StreamPoll::Timeout,
            Err(mpsc::RecvTimeoutError::Disconnected) => StreamPoll::Closed,
        }
    }
}

/// One embedding run: one vector per input text, in input order.
/// Every vector is L2-normalised (unit length) by the backend, so
/// cosine similarity is a plain dot product. `prompt_tokens` is the
/// total the backend tokenized across all texts, from its own
/// tokenizer, never a guess.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResult {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u32,
}

/// What a model needs from a backend. Used by the selector; the full
/// `ModelSpec` (with a file path) only exists once a model is picked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRequirements {
    pub format: ModelFormat,
    pub context_tokens: u32,
    /// Estimated size on disk / in RAM, if known.
    pub estimated_size_bytes: Option<u64>,
    /// Layers the model wants on the GPU. `Some(0)` forces CPU-only.
    pub gpu_layers: Option<u32>,
}

/// How the model will be used. Interactive work values streaming and
/// low latency; batch work values throughput.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    Interactive,
    Batch,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_token_clones_share_one_flag() {
        let token = CancellationToken::new();
        let shared = token.clone();
        assert!(!token.is_cancelled());
        shared.cancel();
        assert!(token.is_cancelled());
        assert_eq!(token, shared);
        assert_ne!(token, CancellationToken::new());
    }

    #[test]
    fn cancelled_token_starts_cancelled() {
        assert!(CancellationToken::cancelled().is_cancelled());
    }

    #[test]
    fn chat_message_constructors_set_role_and_content() {
        let msg = ChatMessage::user("hi");
        assert_eq!(msg.role, ChatRole::User);
        assert_eq!(msg.role.as_str(), "user");
        assert_eq!(msg.content, "hi");
        assert_eq!(ChatMessage::system("s").role, ChatRole::System);
        assert_eq!(ChatMessage::assistant("a").role, ChatRole::Assistant);
    }

    #[test]
    fn request_defaults_have_no_timeout_or_cancellation() {
        let req = GenerationRequest::default();
        assert!(req.timeout.is_none());
        assert!(req.cancellation.is_none());
        assert!(req.chat_messages.is_empty());
    }

    #[test]
    fn request_defaults_leave_new_sampling_fields_off() {
        let req = GenerationRequest::default();
        assert_eq!(req.min_p, 0.0);
        assert_eq!(req.seed, None);
        assert_eq!(req.threads, None);
        assert_eq!(req.threads_batch, None);
        assert!(!req.flash_attn);
    }
}
