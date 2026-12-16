//! `falcon-backends`: the inference backend boundary.
//!
//! Trait, registry, selector, the llama.cpp adapter, and the mock
//! stand-ins. `llama_cpp` is the only module allowed to name
//! `llama-cpp-2` types.

pub mod gpu;
pub mod llama_cpp;
pub mod mock;
pub mod registry;
pub mod selector;
pub mod traits;
pub mod types;

pub use gpu::{GpuSupport, OffloadDecision, default_offload_layers, resolve_layers};

pub use llama_cpp::LlamaCppBackend;
pub use mock::{FailingBackend, MockBackend};
pub use registry::BackendRegistry;

/// The registry the engine starts with: the llama.cpp adapter as the
/// CPU path. The mock backends stay available for tests, but they are
/// no longer what the engine runs.
pub fn default_registry() -> BackendRegistry {
    let mut registry = BackendRegistry::new();
    registry
        .register(Box::new(
            LlamaCppBackend::new().expect("llama.cpp backend initialises once per process"),
        ))
        .expect("llama-cpp backend has a unique id");
    registry
}
pub use selector::{Selection, SelectionReason, SelectionRequest, select};
pub use traits::InferenceBackend;
pub use types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    CancellationToken, ChatMessage, ChatRole, ContextSettings, ContextSettingsMismatch,
    EmbeddingResult, FinishReason, GenerationEvent, GenerationRequest, GenerationStream,
    ModelFormat, ModelHandle, ModelRequirements, ModelSpec, StreamPoll, Token, WorkloadKind,
};
