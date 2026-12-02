//! Internal runtime events. Lifecycle only for now; more event
//! kinds get added here as the engine grows.

use std::path::PathBuf;

/// An event that happened inside the runtime, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FalconEvent {
    /// A config file was loaded, or defaults were used.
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
