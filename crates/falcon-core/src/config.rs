//! Runtime configuration.
//!
//! Format: TOML. Location: an explicit `--config` path, otherwise
//! `~/.config/falcon/config.toml` when it exists, otherwise built-in
//! defaults — a config file is never required.
//!
//! Invalid config is a startup error with file, key, and reason.
//! FALCON never silently falls back to defaults when a config file
//! exists but is wrong.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{FalconError, Result};

/// Default API bind address: localhost only. External access requires
/// an explicit config change (Phase 9).
pub const DEFAULT_API_HOST: &str = "127.0.0.1";
/// Default API port.
pub const DEFAULT_API_PORT: u16 = 8080;
/// Default OS memory headroom: 1 GiB. FALCON never assumes it may use
/// all available RAM (see `ARCHITECTURE.md` §8).
pub const DEFAULT_OS_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;
/// Default log level.
pub const DEFAULT_LOG_LEVEL: &str = "info";

fn default_model_dir() -> PathBuf {
    default_data_dir().join("models")
}

fn default_data_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("falcon")
    } else {
        PathBuf::from(".falcon")
    }
}

/// API (Phase 9) configuration. Present from Phase 1 so the shape is
/// stable; the server itself does not exist yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiConfig {
    /// Bind address. Default `127.0.0.1` — never `0.0.0.0` by default.
    #[serde(default = "default_api_host")]
    pub host: String,
    /// Bind port. Must be 1..=65535.
    #[serde(default = "default_api_port")]
    pub port: u16,
}

fn default_api_host() -> String {
    DEFAULT_API_HOST.to_string()
}

fn default_api_port() -> u16 {
    DEFAULT_API_PORT
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            host: default_api_host(),
            port: default_api_port(),
        }
    }
}

/// Memory-budget configuration (enforced in Phase 7; declared here
/// so the config shape does not change under users later).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Optional hard cap on RAM FALCON may reserve, in bytes.
    /// `None` means "no explicit cap beyond the OS headroom rule".
    #[serde(default)]
    pub max_ram_bytes: Option<u64>,
    /// RAM kept free for the OS, in bytes. Must be > 0.
    #[serde(default = "default_os_headroom_bytes")]
    pub os_headroom_bytes: u64,
}

fn default_os_headroom_bytes() -> u64 {
    DEFAULT_OS_HEADROOM_BYTES
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            os_headroom_bytes: default_os_headroom_bytes(),
        }
    }
}

/// Logging configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoggingConfig {
    /// One of `trace`, `debug`, `info`, `warn`, `error` (case-insensitive).
    #[serde(default = "default_log_level")]
    pub level: String,
}

fn default_log_level() -> String {
    DEFAULT_LOG_LEVEL.to_string()
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: default_log_level(),
        }
    }
}

/// The whole runtime configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FalconConfig {
    /// Directory where local GGUF models are discovered (Phase 5).
    #[serde(default = "default_model_dir")]
    pub model_dir: PathBuf,
    /// API configuration.
    #[serde(default)]
    pub api: ApiConfig,
    /// Memory-budget configuration.
    #[serde(default)]
    pub memory: MemoryConfig,
    /// Logging configuration.
    #[serde(default)]
    pub logging: LoggingConfig,
}

impl Default for FalconConfig {
    fn default() -> Self {
        Self {
            model_dir: default_model_dir(),
            api: ApiConfig::default(),
            memory: MemoryConfig::default(),
            logging: LoggingConfig::default(),
        }
    }
}

impl FalconConfig {
    /// Validate the config. Called after every load/parse, including
    /// for the built-in defaults, so a bad default is caught in tests.
    pub fn validate(&self, source: Option<&Path>) -> Result<()> {
        if self.model_dir.as_os_str().is_empty() {
            return Err(FalconError::invalid_config(
                "model_dir",
                "must not be empty",
                source.map(Path::to_path_buf),
            ));
        }
        if self.api.port == 0 {
            return Err(FalconError::invalid_config(
                "api.port",
                "must be 1..=65535",
                source.map(Path::to_path_buf),
            ));
        }
        if self.api.host.trim().is_empty() {
            return Err(FalconError::invalid_config(
                "api.host",
                "must not be empty",
                source.map(Path::to_path_buf),
            ));
        }
        if self.memory.os_headroom_bytes == 0 {
            return Err(FalconError::invalid_config(
                "memory.os_headroom_bytes",
                "must be greater than 0",
                source.map(Path::to_path_buf),
            ));
        }
        if let Some(max) = self.memory.max_ram_bytes {
            if max == 0 {
                return Err(FalconError::invalid_config(
                    "memory.max_ram_bytes",
                    "must be greater than 0 when set",
                    source.map(Path::to_path_buf),
                ));
            }
            if max <= self.memory.os_headroom_bytes {
                return Err(FalconError::invalid_config(
                    "memory.max_ram_bytes",
                    "must be greater than memory.os_headroom_bytes",
                    source.map(Path::to_path_buf),
                ));
            }
        }
        match self.logging.level.to_ascii_lowercase().as_str() {
            "trace" | "debug" | "info" | "warn" | "error" => {}
            other => {
                return Err(FalconError::invalid_config(
                    "logging.level",
                    format!(
                        "unknown log level '{other}': expected one of trace, debug, info, warn, error"
                    ),
                    source.map(Path::to_path_buf),
                ));
            }
        }
        Ok(())
    }

    /// Parse TOML text. `source` is used only in error messages.
    pub fn from_toml(text: &str, source: Option<&Path>) -> Result<Self> {
        let config: FalconConfig = toml::from_str(text).map_err(|e| {
            FalconError::config(format!(
                "failed to parse config{}: {e}",
                source
                    .map(|p| format!(" at {}", p.display()))
                    .unwrap_or_default()
            ))
        })?;
        config.validate(source)?;
        Ok(config)
    }

    /// Load from a file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?;
        Self::from_toml(&text, Some(path))
    }
}

/// The default config path: `~/.config/falcon/config.toml`.
/// Returns `None` when `HOME` is not set.
pub fn default_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("falcon")
            .join("config.toml")
    })
}

/// Load the runtime configuration.
///
/// - `Some(path)`: that file is required; a missing or invalid file is an error.
/// - `None`: use the default path when it exists, otherwise built-in defaults.
pub fn load(path: Option<&Path>) -> Result<FalconConfig> {
    match path {
        Some(explicit) => FalconConfig::from_file(explicit),
        None => match default_config_path() {
            Some(default) if default.exists() => FalconConfig::from_file(&default),
            _ => {
                let config = FalconConfig::default();
                config.validate(None)?;
                Ok(config)
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        FalconConfig::default().validate(None).unwrap();
        assert_eq!(FalconConfig::default().api.host, "127.0.0.1");
        assert_eq!(FalconConfig::default().api.port, 8080);
    }

    #[test]
    fn empty_toml_gives_defaults() {
        let config = FalconConfig::from_toml("", None).unwrap();
        assert_eq!(config, FalconConfig::default());
    }

    #[test]
    fn partial_toml_keeps_other_defaults() {
        let config = FalconConfig::from_toml("[api]\nport = 9090\n", None).unwrap();
        assert_eq!(config.api.port, 9090);
        assert_eq!(config.api.host, "127.0.0.1");
        assert_eq!(config.logging.level, "info");
    }

    #[test]
    fn invalid_toml_is_an_error() {
        let err = FalconConfig::from_toml("this is [not toml", None).unwrap_err();
        assert!(matches!(err, FalconError::Config(_)));
    }

    #[test]
    fn port_zero_is_rejected() {
        let err = FalconConfig::from_toml("[api]\nport = 0\n", None).unwrap_err();
        assert!(matches!(err, FalconError::InvalidConfig { .. }));
        assert!(err.to_string().contains("api.port"));
    }

    #[test]
    fn unknown_log_level_is_rejected() {
        let err = FalconConfig::from_toml("[logging]\nlevel = \"loud\"\n", None).unwrap_err();
        assert!(err.to_string().contains("logging.level"));
    }

    #[test]
    fn log_level_is_case_insensitive() {
        let config = FalconConfig::from_toml("[logging]\nlevel = \"INFO\"\n", None).unwrap();
        assert_eq!(config.logging.level, "INFO");
    }

    #[test]
    fn max_ram_must_exceed_headroom() {
        let err = FalconConfig::from_toml(
            "[memory]\nmax_ram_bytes = 512\nos_headroom_bytes = 1024\n",
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("memory.max_ram_bytes"));
    }

    #[test]
    fn missing_explicit_file_is_an_error() {
        let err = FalconConfig::from_file(Path::new("/nonexistent/falcon.toml")).unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }
}
