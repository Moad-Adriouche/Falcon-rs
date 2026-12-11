//! Shared error type for the workspace. Libraries return
//! [`FalconError`]; apps add context around it. No panics as error
//! handling.

use std::path::PathBuf;
use thiserror::Error;

/// The error type shared by every FALCON crate.
#[derive(Debug, Error)]
pub enum FalconError {
    /// A config file could not be read, parsed or validated.
    #[error("configuration error: {0}")]
    Config(String),

    /// A config value failed validation. Separate from `Config` so
    /// callers can tell "bad file" from "bad value" without parsing
    /// a string.
    #[error("invalid configuration value for '{key}': {message}")]
    InvalidConfig {
        /// Dotted key, e.g. `api.port`.
        key: String,
        message: String,
        /// File the value came from, if any.
        path: Option<PathBuf>,
    },

    /// An I/O operation failed.
    #[error("I/O error{path}: {source}", path = .path.as_ref().map(|p| format!(" at {}", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    /// Illegal lifecycle transition, e.g. initialise twice.
    #[error("invalid lifecycle transition: {0}")]
    Lifecycle(String),

    /// A load was refused because it does not fit the configured
    /// memory budget. The message names the numbers, so the caller
    /// can tell a too-small budget from a too-large model.
    #[error("insufficient memory: {0}")]
    Memory(String),

    /// A feature that is not implemented yet. Fails loudly instead
    /// of pretending to work.
    #[error("not implemented: {0}")]
    NotImplemented(String),

    /// The caller asked for something invalid: an over-limit
    /// embedding text, too many inputs, a bad sampling value.
    /// Separate from `Internal` so the API can answer 400 without
    /// guessing from the message text.
    #[error("{0}")]
    InvalidRequest(String),

    /// Anything else.
    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, FalconError>;

impl FalconError {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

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

    /// Build a [`FalconError::Memory`] from a message.
    pub fn memory(message: impl Into<String>) -> Self {
        Self::Memory(message.into())
    }

    /// Build a [`FalconError::InvalidRequest`] from a message.
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest(message.into())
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
    fn memory_error_names_the_shortage() {
        let err = FalconError::memory("model needs 2.00 GiB RAM, budget allows 1.00 GiB");
        assert!(err.to_string().starts_with("insufficient memory: "));
        assert!(matches!(err, FalconError::Memory(_)));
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
