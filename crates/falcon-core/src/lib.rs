//! `falcon-core` — shared foundation for FALCON.rs.
//!
//! This crate owns the things every other FALCON crate needs and
//! nothing else: structured errors, configuration, runtime lifecycle,
//! internal events, and logging setup. It depends on no other
//! workspace crate, and no other crate's concerns (hardware,
//! backends, inference, HTTP) belong here.

pub mod config;
pub mod error;
pub mod events;
pub mod lifecycle;

pub use config::{FalconConfig, load as load_config};
pub use error::{FalconError, Result};
pub use events::FalconEvent;
pub use lifecycle::{Runtime, RuntimeState};

/// Crate version (from `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Initialise process-wide logging from a level string
/// (`trace` / `debug` / `info` / `warn` / `error`, case-insensitive).
///
/// Safe to call once; a second call returns an error instead of
/// panicking, so tests and the CLI can both attempt it.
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
