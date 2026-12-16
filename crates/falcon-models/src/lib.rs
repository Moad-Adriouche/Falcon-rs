//! `falcon-models`: model lifecycle, registry, GGUF metadata.
//!
//! The manager owns the state machine; the loader talks to the
//! backend; the registry persists metadata only, never weights.
//! Acquisition owns explicit pull jobs and local import: the
//! only paths that bring a new model file in, and neither
//! runs without a caller asking.

pub mod acquisition;
pub mod formats;
pub mod gguf;
pub mod loader;
pub mod manager;
pub mod metadata;
pub mod pull;
pub mod registry;

pub use acquisition::{
    AcquisitionConfig, DiskPrecheck, FileProgress, ImportMode, ImportOutcome, PullFileSpec,
    PullJobManager, PullJobSnapshot, PullJobSpec, PullJobState, available_bytes_for, disk_precheck,
    import_local,
};
pub use manager::{ModelManager, ModelRecord, ModelState, RemovedModel};
pub use metadata::{ModelMetadata, read_metadata};
pub use registry::{
    ModelOrigin, ModelRegistry, PullSource, RegisteredModel, default_registry_path,
    is_projector_file,
};
