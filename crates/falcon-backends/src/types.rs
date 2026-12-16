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
    /// KV cache element type for K (llama.cpp ggml type name,
    /// e.g. "q8_0"). `None` leaves the backend default (f16).
    /// Context-creation setting like `flash_attn`: the first
    /// generation after a load decides, and a later mismatch
    /// is reported on the stream as a
    /// `ContextSettingsMismatch` event (and logged), never
    /// silently pretended away. Smaller types shrink the KV cache at
    /// some quality cost; the API validates the allowed set.
    pub cache_type_k: Option<String>,
    /// KV cache element type for V. Same rules as
    /// `cache_type_k`. Note llama.cpp needs flash attention
    /// for quantized V on some paths; the backend logs what
    /// actually took effect.
    pub cache_type_v: Option<String>,
    /// Budget for the context compute buffer, in bytes.
    /// `None` keeps the backend micro-batch at
    /// `min(context, 2048)`, except on a floor-tier machine
    /// (under 6 GiB total RAM), where the backend applies
    /// the floor budget itself and caps the micro-batch at
    /// 512. `Some(budget)` caps the micro-batch at the
    /// widest width whose estimated compute reserve fits
    /// the budget (the estimator's
    /// `max_ubatch_for_compute_budget`), trading prompt
    /// width for a smaller buffer; a budget that fits no
    /// micro-batch at all fails context creation with the
    /// numbers named, instead of allocating anyway.
    /// Context-creation setting like the cache types: a
    /// later request whose budget implies a different
    /// micro-batch than the live context reports a
    /// `ContextSettingsMismatch` and reuses the context.
    pub compute_budget_bytes: Option<u64>,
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
            cache_type_k: None,
            cache_type_v: None,
            compute_budget_bytes: None,
            stop_sequences: Vec::new(),
            timeout: None,
            cancellation: None,
            json_mode: false,
        }
    }
}

/// The context-creation settings one generation asks for,
/// or the ones a live context was actually created with.
/// Threads, flash attention, KV cache types and the
/// micro-batch width are fixed when llama.cpp creates the
/// context; they cannot change on a reused context, so a
/// later request asking for different values gets the
/// difference reported, not applied.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ContextSettings {
    pub threads: Option<u32>,
    pub threads_batch: Option<u32>,
    pub flash_attn: bool,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    /// Micro-batch width (`n_ubatch`). On a request this is
    /// the width its compute budget (or the floor-tier
    /// budget) implies for the model's context; on a live
    /// context it is the width it was created with. `None`
    /// only where no width was ever decided.
    pub ubatch: Option<u32>,
}

/// One context setting a request asked for that the live
/// context does not have. Values are rendered the way the
/// request stated them (`"none"` for unset), so a response
/// can carry them verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextSettingsMismatch {
    /// Setting name: `threads`, `threads_batch`,
    /// `flash_attn`, `cache_type_k`, `cache_type_v` or
    /// `ubatch`.
    pub field: &'static str,
    /// What the request asked for.
    pub requested: String,
    /// What the live context was created with, and what
    /// this generation therefore ran with.
    pub applied: String,
}

fn render_option<T: fmt::Display>(value: &Option<T>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "none".to_string(),
    }
}

impl ContextSettings {
    /// Every setting in `requested` that differs from this
    /// (the applied) set, in a stable field order. Empty
    /// means the request ran exactly as asked.
    pub fn mismatches_against(&self, requested: &ContextSettings) -> Vec<ContextSettingsMismatch> {
        let mut mismatches = Vec::new();
        let mut check = |field: &'static str, requested: String, applied: String| {
            if requested != applied {
                mismatches.push(ContextSettingsMismatch {
                    field,
                    requested,
                    applied,
                });
            }
        };
        check(
            "threads",
            render_option(&requested.threads),
            render_option(&self.threads),
        );
        check(
            "threads_batch",
            render_option(&requested.threads_batch),
            render_option(&self.threads_batch),
        );
        check(
            "flash_attn",
            requested.flash_attn.to_string(),
            self.flash_attn.to_string(),
        );
        check(
            "cache_type_k",
            render_option(&requested.cache_type_k),
            render_option(&self.cache_type_k),
        );
        check(
            "cache_type_v",
            render_option(&requested.cache_type_v),
            render_option(&self.cache_type_v),
        );
        check(
            "ubatch",
            render_option(&requested.ubatch),
            render_option(&self.ubatch),
        );
        mismatches
    }
}

impl GenerationRequest {
    /// The context settings this request asks for, with
    /// `ubatch` the micro-batch width its compute budget
    /// implies (resolved by the backend, which knows the
    /// context size and the machine tier).
    pub fn requested_context_settings(&self, ubatch: Option<u32>) -> ContextSettings {
        ContextSettings {
            threads: self.threads,
            threads_batch: self.threads_batch,
            flash_attn: self.flash_attn,
            cache_type_k: self.cache_type_k.clone(),
            cache_type_v: self.cache_type_v.clone(),
            ubatch,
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
    /// Context-creation settings this request asked for
    /// that the reused context does not have, so the
    /// generation ran with the applied values instead.
    /// Sent once, before `PromptTokens` and any token, and
    /// only when the list is non-empty: no event means the
    /// request ran exactly as asked. This is the
    /// response-accessible form of what used to be a log
    /// warning only; stream collectors carry it into the
    /// response (for example a
    /// `context_settings_mismatches` field) so the client
    /// that asked for q8_0 KV can see it ran f16 and that
    /// a reload is what changes it.
    ContextSettingsMismatch {
        mismatches: Vec<ContextSettingsMismatch>,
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
    fn context_mismatches_name_requested_and_applied() {
        let applied = ContextSettings {
            threads: Some(2),
            threads_batch: None,
            flash_attn: false,
            cache_type_k: None,
            cache_type_v: None,
            ubatch: Some(512),
        };
        // Identical request: nothing to report.
        assert!(applied.mismatches_against(&applied.clone()).is_empty());
        let requested = ContextSettings {
            threads: Some(4),
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            ubatch: Some(2048),
            ..applied.clone()
        };
        let mismatches = applied.mismatches_against(&requested);
        assert_eq!(
            mismatches,
            vec![
                ContextSettingsMismatch {
                    field: "threads",
                    requested: "4".to_string(),
                    applied: "2".to_string(),
                },
                ContextSettingsMismatch {
                    field: "cache_type_k",
                    requested: "q8_0".to_string(),
                    applied: "none".to_string(),
                },
                ContextSettingsMismatch {
                    field: "cache_type_v",
                    requested: "q8_0".to_string(),
                    applied: "none".to_string(),
                },
                ContextSettingsMismatch {
                    field: "ubatch",
                    requested: "2048".to_string(),
                    applied: "512".to_string(),
                },
            ]
        );
    }

    #[test]
    fn requested_context_settings_mirror_the_request() {
        let req = GenerationRequest {
            threads: Some(2),
            flash_attn: true,
            cache_type_k: Some("q8_0".to_string()),
            compute_budget_bytes: Some(1024),
            ..GenerationRequest::default()
        };
        let settings = req.requested_context_settings(Some(512));
        assert_eq!(settings.threads, Some(2));
        assert_eq!(settings.threads_batch, None);
        assert!(settings.flash_attn);
        assert_eq!(settings.cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(settings.ubatch, Some(512));
        // The budget itself defaults to unset, which keeps
        // the historical micro-batch off floor tier.
        assert_eq!(GenerationRequest::default().compute_budget_bytes, None);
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
