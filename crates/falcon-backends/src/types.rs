//! Plain types shared by the backend trait, registry and selector.
//! No backend-specific types here: the llama.cpp adapter is the only
//! place that may name `llama-cpp-2` types.

use std::fmt;
use std::path::PathBuf;
use std::sync::mpsc;

/// A backend's unique id, e.g. `cpu` or `llama-cpp`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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

/// One generation request. Validation (ranges, empty prompt, context
/// overflow) happens in `falcon-inference` before the backend sees
/// it, so every backend gets the same guarantees.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub stop_sequences: Vec<String>,
    /// Overrides the model's context window for this request.
    pub context_limit: Option<u32>,
}

impl Default for GenerationRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            stop_sequences: Vec::new(),
            context_limit: None,
        }
    }
}

/// One event from a running generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationEvent {
    Token(String),
    Finished { tokens_generated: u32 },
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
