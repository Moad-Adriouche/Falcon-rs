//! `falcon-core`: errors, config, lifecycle, events, logging,
//! and the shared MCP server registry.
//!
//! Shared foundation for the other crates. It depends on no other
//! workspace crate.

pub mod config;
pub mod error;
pub mod events;
pub mod lifecycle;
pub mod locking;
pub mod mcp;
pub mod paths;

pub use config::{ApiConfig, ApiSamplingConfig, FalconConfig, MissionConfig, load as load_config};
pub use error::{FalconError, Result};
pub use events::FalconEvent;
pub use lifecycle::{Runtime, RuntimeState};
pub use mcp::{McpRegistry, McpServer, McpServerView};

/// Crate version (from `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Set up process-wide logging from a level string
/// (`trace`/`debug`/`info`/`warn`/`error`, case-insensitive).
/// Returns an error on a second call instead of panicking.
pub fn init_logging(level: &str) -> Result<()> {
    use tracing_subscriber::{EnvFilter, fmt};

    let filter = EnvFilter::try_new(level)
        .map_err(|e| FalconError::config(format!("invalid log level '{level}': {e}")))?;
    fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_ansi(false)
        .try_init()
        .map_err(|e| FalconError::Internal(format!("failed to initialise logging: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_set() {
        assert!(!super::VERSION.is_empty());
        assert_eq!(super::VERSION, "0.1.0");
    }
}
