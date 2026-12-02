//! Application lifecycle management.
//!
//! The runtime moves through explicit states; illegal transitions are
//! errors, never silent no-ops. Later phases attach components to
//! these transitions (hardware detection on initialise, backend
//! shutdown on shutdown); Phase 1 only tracks the state itself.

use std::time::Instant;

use crate::config::FalconConfig;
use crate::error::{FalconError, Result};
use crate::events::FalconEvent;

/// Runtime state. The order is the only legal order (with
/// `ShuttingDown` reachable only from `Running`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeState {
    /// Created, not yet initialised.
    Initializing,
    /// Initialised and running.
    Running,
    /// Shutdown requested, cleanup in progress.
    ShuttingDown,
    /// Shut down cleanly.
    Stopped,
}

/// The FALCON runtime: owns the config and the lifecycle state.
/// Components are added in later phases; this struct is the place
/// they will be assembled, so that no component initialises an
/// unrelated subsystem on its own.
#[derive(Debug)]
pub struct Runtime {
    config: FalconConfig,
    state: RuntimeState,
    started_at: Option<Instant>,
    events: Vec<FalconEvent>,
}

impl Runtime {
    /// Create a runtime in the `Initializing` state. Does not
    /// initialise anything yet — call [`Runtime::initialize`].
    pub fn new(config: FalconConfig) -> Self {
        Self {
            config,
            state: RuntimeState::Initializing,
            started_at: None,
            events: Vec::new(),
        }
    }

    /// Current state.
    pub fn state(&self) -> RuntimeState {
        self.state
    }

    /// The runtime's configuration.
    pub fn config(&self) -> &FalconConfig {
        &self.config
    }

    /// Events recorded since creation, in order. Kept small and
    /// in-memory; persistence (if any) is a Phase 11 decision.
    pub fn events(&self) -> &[FalconEvent] {
        &self.events
    }

    /// How long the runtime has been running, if it has started.
    pub fn uptime(&self) -> Option<std::time::Duration> {
        self.started_at.map(|t| t.elapsed())
    }

    /// Initialise the runtime: `Initializing` -> `Running`.
    /// Calling this twice, or after shutdown, is an error.
    pub fn initialize(&mut self) -> Result<()> {
        match self.state {
            RuntimeState::Initializing => {
                self.state = RuntimeState::Running;
                self.started_at = Some(Instant::now());
                self.events.push(FalconEvent::RuntimeStarted);
                tracing::info!("FALCON runtime initialised");
                Ok(())
            }
            other => Err(FalconError::lifecycle(format!(
                "cannot initialise runtime while in state {other:?}"
            ))),
        }
    }

    /// Shut the runtime down gracefully: `Running` -> `ShuttingDown`
    /// -> `Stopped`. Shutting down an already-stopped runtime is a
    /// no-op success (idempotent, so cleanup code can call it freely).
    /// Shutting down before initialising is an error.
    pub fn shutdown(&mut self) -> Result<()> {
        match self.state {
            RuntimeState::Running => {
                self.state = RuntimeState::ShuttingDown;
                self.events.push(FalconEvent::RuntimeStopping);
                tracing::info!("FALCON runtime shutting down");
                // Component cleanup is attached here in later phases.
                self.state = RuntimeState::Stopped;
                self.events.push(FalconEvent::ShutdownComplete);
                Ok(())
            }
            RuntimeState::Stopped => Ok(()),
            other => Err(FalconError::lifecycle(format!(
                "cannot shut down runtime while in state {other:?}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime() -> Runtime {
        Runtime::new(FalconConfig::default())
    }

    #[test]
    fn starts_in_initializing_state() {
        assert_eq!(runtime().state(), RuntimeState::Initializing);
    }

    #[test]
    fn initialize_moves_to_running() {
        let mut rt = runtime();
        rt.initialize().unwrap();
        assert_eq!(rt.state(), RuntimeState::Running);
        assert!(rt.uptime().is_some());
        assert!(rt.events().contains(&FalconEvent::RuntimeStarted));
    }

    #[test]
    fn double_initialize_is_an_error() {
        let mut rt = runtime();
        rt.initialize().unwrap();
        assert!(rt.initialize().is_err());
    }

    #[test]
    fn shutdown_before_initialize_is_an_error() {
        let mut rt = runtime();
        assert!(rt.shutdown().is_err());
    }

    #[test]
    fn shutdown_moves_to_stopped() {
        let mut rt = runtime();
        rt.initialize().unwrap();
        rt.shutdown().unwrap();
        assert_eq!(rt.state(), RuntimeState::Stopped);
        assert!(rt.events().contains(&FalconEvent::ShutdownComplete));
    }

    #[test]
    fn shutdown_is_idempotent_once_stopped() {
        let mut rt = runtime();
        rt.initialize().unwrap();
        rt.shutdown().unwrap();
        rt.shutdown().unwrap();
        assert_eq!(rt.state(), RuntimeState::Stopped);
    }

    #[test]
    fn initialize_after_shutdown_is_an_error() {
        let mut rt = runtime();
        rt.initialize().unwrap();
        rt.shutdown().unwrap();
        assert!(rt.initialize().is_err());
    }
}
