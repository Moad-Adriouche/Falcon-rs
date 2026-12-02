//! Internal runtime events.
//!
//! Deliberately minimal in Phase 1: lifecycle events only. Later
//! phases add model, backend, scheduler, and API events here —
//! never as ad-hoc strings elsewhere in the codebase.

use std::path::PathBuf;

/// An event that happened inside the runtime, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FalconEvent {
    /// A configuration file was loaded (or defaults were used).
    ConfigLoaded {
        /// The file loaded, or `None` for built-in defaults.
        path: Option<PathBuf>,
    },
    /// The runtime finished initialising and is running.
    RuntimeStarted,
    /// Shutdown was requested.
    RuntimeStopping,
    /// Shutdown completed cleanly.
    ShutdownComplete,
}
