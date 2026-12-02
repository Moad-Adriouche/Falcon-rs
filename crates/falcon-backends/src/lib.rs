//! `falcon-backends`: the inference backend boundary.
//!
//! Trait, registry, selector, and the mock stand-ins. The llama.cpp
//! adapter lands here in Phase 4; it is the only module allowed to
//! name `llama-cpp-2` types.

pub mod mock;
pub mod registry;
pub mod selector;
pub mod traits;
pub mod types;

pub use mock::{FailingBackend, MockBackend, default_registry};
pub use registry::BackendRegistry;
pub use selector::{Selection, SelectionReason, SelectionRequest, select};
pub use traits::InferenceBackend;
pub use types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    GenerationEvent, GenerationRequest, GenerationStream, ModelFormat, ModelHandle,
    ModelRequirements, ModelSpec, WorkloadKind,
};
