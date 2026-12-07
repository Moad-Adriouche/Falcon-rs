//! `falcon-models`: model lifecycle, registry, GGUF metadata.
//!
//! The manager owns the state machine; the loader talks to the
//! backend; the registry persists metadata only, never weights.

pub mod formats;
pub mod gguf;
pub mod loader;
pub mod manager;
pub mod metadata;
pub mod pull;
pub mod registry;

pub use manager::{ModelManager, ModelRecord, ModelState, RemovedModel};
pub use metadata::{ModelMetadata, read_metadata};
pub use registry::{ModelRegistry, default_registry_path};
