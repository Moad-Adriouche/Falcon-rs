//! Structured errors for FALCON.rs.
//!
//! Libraries in this workspace return [`FalconError`]. Application code
//! (the CLI, later the API) may add context around it, but must never
//! replace it with a bare string, and must never use `panic!` as normal
//! error handling.

use std::path::PathBuf;
use thiserror::Error;

/// The single error type shared by every FALCON crate.
#[derive(Debug, Error)]
pub enum FalconError {
    /// A configuration file could not be read, parsed, or validated.
    /// The message must name the file (when known), the key, and the reason.
    #[error("configuration error: {0}")]
    Config(String),

    /// A configuration value failed validation. Kept separate from
    /// [`FalconError::Config`] so callers can distinguish "bad file"
    /// from "bad value" without parsing a string.
    #[error("invalid configuration value for '{key}': {message}")]
    InvalidConfig {
        /// The dotted config key, e.g. `api.port`.
        key: String,
        /// What is wrong with the value.
        message: String,
        /// The file the value came from, when it came from a file.
        path: Option<PathBuf>,
    },

    /// An I/O operation failed. `path` is set whenever the operation
    /// was about a specific file.
    #[error("I/O error{path}: {source}", path = .path.as_ref().map(|p| format!(" at {}", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    /// The runtime was asked to make an illegal lifecycle transition,
    /// e.g. initialise twice, or shut down before initialising.
    #[error("invalid lifecycle transition: {0}")]
    Lifecycle(String),

    /// A requested feature or subsystem is not implemented yet.
    /// This exists so that a stub can fail loudly instead of silently
    /// pretending to work. It must never be used to hide a real failure.
    #[error("not implemented: {0}")]
    NotImplemented(String),

    /// Anything else that does not fit the cases above. Prefer a
    /// specific variant when one applies.
    #[error("internal error: {0}")]
    Internal(String),
}

/// Convenience alias used across the workspace.
pub type Result<T> = std::result::Result<T, FalconError>;

impl FalconError {
    /// Build a [`FalconError::Config`] from a message.
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    /// Build a [`FalconError::InvalidConfig`].
    pub fn invalid_config(
        key: impl Into<String>,
        message: impl Into<String>,
        path: Option<PathBuf>,
    ) -> Self {
        Self::InvalidConfig {
            key: key.into(),
            message: message.into(),
            path,
        }
    }

    /// Build a [`FalconError::Lifecycle`] from a message.
    pub fn lifecycle(message: impl Into<String>) -> Self {
        Self::Lifecycle(message.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_error_displays_its_message() {
        let err = FalconError::config("missing section [api]");
        assert_eq!(
            err.to_string(),
            "configuration error: missing section [api]"
        );
    }

    #[test]
    fn invalid_config_error_names_the_key() {
        let err = FalconError::invalid_config("api.port", "must be 1..=65535", None);
        assert_eq!(
            err.to_string(),
            "invalid configuration value for 'api.port': must be 1..=65535"
        );
    }

    #[test]
    fn lifecycle_error_displays_its_message() {
        let err = FalconError::lifecycle("already running");
        assert_eq!(
            err.to_string(),
            "invalid lifecycle transition: already running"
        );
    }

    #[test]
    fn io_error_includes_the_path_when_given() {
        let err = FalconError::Io {
            path: Some(PathBuf::from("/tmp/missing.toml")),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        };
        assert!(err.to_string().contains("/tmp/missing.toml"));
    }
}
