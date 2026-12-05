//! Runtime configuration (TOML).
//!
//! Explicit `--config` path, else `~/.config/falcon/config.toml`
//! when it exists, else built-in defaults. A bad config file is a
//! startup error, not a silent fallback to defaults.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{FalconError, Result};

/// Default API bind address: localhost only.
pub const DEFAULT_API_HOST: &str = "127.0.0.1";
/// Default API port.
pub const DEFAULT_API_PORT: u16 = 8080;
/// Default OS memory headroom: 1 GiB.
pub const DEFAULT_OS_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;
/// Default log level.
pub const DEFAULT_LOG_LEVEL: &str = "info";

fn default_model_dir() -> PathBuf {
    default_data_dir().join("models")
}

/// The FALCON data dir: `~/.local/share/falcon` (XDG), or `.falcon`
/// next to the working directory when HOME is not set.
pub fn default_data_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("falcon")
    } else {
        PathBuf::from(".falcon")
    }
}

/// API configuration (the server itself lands in Phase 9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiConfig {
    /// Bind address. Default `127.0.0.1` - never `0.0.0.0` by default.
    #[serde(default = "default_api_host")]
    pub host: String,
    /// Bind port. Must be 1..=65535.
    #[serde(default = "default_api_port")]
    pub port: u16,
    /// Bearer token for the admin endpoints (`/models/load`,
    /// `/models/unload`), D-06. When unset, the server generates
    /// one at startup and prints it once to stderr. Never logged.
    #[serde(default)]
    pub admin_token: Option<String>,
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
            admin_token: None,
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
    /// Optional hard cap on VRAM FALCON may reserve, in bytes.
    /// `None` means "no explicit cap". Only checked when the total
    /// VRAM is known; an integrated GPU with unknown VRAM is never
    /// capped by guessing a number.
    #[serde(default)]
    pub max_vram_bytes: Option<u64>,
    /// RAM kept free for the OS, in bytes. Must be > 0.
    #[serde(default = "default_os_headroom_bytes")]
    pub os_headroom_bytes: u64,
}

impl MemoryConfig {
    /// Effective OS headroom for a machine with `total_bytes` of
    /// RAM: the larger of the configured headroom and 10% of total
    /// RAM. The 10% floor is the plan's proposal; the configured
    /// value is a minimum, never a reduction.
    pub fn os_headroom_for(&self, total_bytes: u64) -> u64 {
        self.os_headroom_bytes.max(total_bytes / 10)
    }
}

fn default_os_headroom_bytes() -> u64 {
    DEFAULT_OS_HEADROOM_BYTES
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_bytes: None,
            os_headroom_bytes: default_os_headroom_bytes(),
        }
    }
}

/// GPU configuration (Phase 10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuConfig {
    /// Default layers to offload when a load does not name a
    /// count. `None` means CPU-only unless the caller asks. `Some(0)`
    /// forces CPU-only. A positive value offloads that many layers
    /// when the build and the machine support it, and falls back to
    /// CPU with a warning when they do not (see D-12). There is no
    /// upper-bound check here: the layer count is a property of the
    /// model, and llama.cpp clamps a request above it to "all".
    #[serde(default)]
    pub default_layers: Option<u32>,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            default_layers: None,
        }
    }
}

/// Telemetry configuration (Phase 11). Recording is lightweight
/// by design (atomics, one short lock per generation), and off by
/// default only when the user says so: when disabled, the API
/// records nothing and `GET /metrics` reports zeros.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryConfig {
    /// Record metrics, timing splits and diagnostics.
    #[serde(default = "default_telemetry_enabled")]
    pub enabled: bool,
}

fn default_telemetry_enabled() -> bool {
    true
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self { enabled: true }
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
    /// GPU configuration.
    #[serde(default)]
    pub gpu: GpuConfig,
    /// Telemetry configuration.
    #[serde(default)]
    pub telemetry: TelemetryConfig,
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
            gpu: GpuConfig::default(),
            telemetry: TelemetryConfig::default(),
            logging: LoggingConfig::default(),
        }
    }
}

impl FalconConfig {
    /// Validate the config. Runs after every load, including for
    /// the built-in defaults.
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
        if let Some(token) = &self.api.admin_token {
            if token.trim().is_empty() {
                return Err(FalconError::invalid_config(
                    "api.admin_token",
                    "must not be empty when set",
                    source.map(Path::to_path_buf),
                ));
            }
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
        if let Some(max) = self.memory.max_vram_bytes {
            if max == 0 {
                return Err(FalconError::invalid_config(
                    "memory.max_vram_bytes",
                    "must be greater than 0 when set",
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
    fn telemetry_defaults_to_enabled() {
        let config = FalconConfig::from_toml("[telemetry]\nenabled = false\n", None).unwrap();
        assert!(!config.telemetry.enabled);
        assert!(FalconConfig::default().telemetry.enabled);
    }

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
    fn os_headroom_is_the_larger_of_config_and_ten_percent() {
        let config = FalconConfig::default();
        // 16 GiB total: 10% is about 1.6 GiB, above the 1 GiB default.
        assert_eq!(
            config.memory.os_headroom_for(16 * 1024 * 1024 * 1024),
            1_717_986_918
        );
        // 4 GiB total: 10% is 0.4 GiB, the 1 GiB default wins.
        assert_eq!(
            config.memory.os_headroom_for(4 * 1024 * 1024 * 1024),
            1_073_741_824
        );
    }

    #[test]
    fn max_vram_zero_is_rejected() {
        let err = FalconConfig::from_toml("[memory]\nmax_vram_bytes = 0\n", None).unwrap_err();
        assert!(err.to_string().contains("memory.max_vram_bytes"));
    }

    #[test]
    fn missing_explicit_file_is_an_error() {
        let err = FalconConfig::from_file(Path::new("/nonexistent/falcon.toml")).unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }
}
