//! Runtime configuration (TOML).
//!
//! Explicit `--config` path, else `~/.config/falcon/config.toml`
//! when it exists, else built-in defaults. A bad config file is a
//! startup error, not a silent fallback to defaults.

use std::collections::BTreeMap;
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
/// Default context window for a mission, in tokens.
pub const DEFAULT_MISSION_CONTEXT: u32 = 4096;
/// Default max tokens for a mission generation.
pub const DEFAULT_MISSION_MAX_TOKENS: u32 = 128;
/// Default sampling temperature for a mission.
pub const DEFAULT_MISSION_TEMPERATURE: f32 = 0.7;
/// Default top-p for a mission.
pub const DEFAULT_MISSION_TOP_P: f32 = 0.9;

/// One named mission: a model plus the defaults used when that
/// mission runs. Missions live in the config file only; there is
/// no separate mission store. See `[missions.<name>]` in the
/// config, e.g. `[missions.code]` with `model`, `system`,
/// `context`, `temperature`, `top_p`, `max_tokens`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionConfig {
    /// Path to a GGUF file, or a registered model name. A
    /// registered name is resolved through the model registry
    /// (same rules as `falcon inspect <name>`); a path that
    /// exists on disk wins.
    pub model: String,
    /// System prompt sent as the first turn, when set.
    #[serde(default)]
    pub system: Option<String>,
    /// Context window in tokens. Default 4096.
    #[serde(default)]
    pub context: Option<u32>,
    /// Sampling temperature (0 = greedy). Default 0.7.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-p (nucleus) filtering, (0.0, 1.0]. Default 0.9.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Max tokens to generate. Default 128.
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

impl MissionConfig {
    /// Context window, with the default applied.
    pub fn effective_context(&self) -> u32 {
        self.context.unwrap_or(DEFAULT_MISSION_CONTEXT)
    }
    /// Sampling temperature, with the default applied.
    pub fn effective_temperature(&self) -> f32 {
        self.temperature.unwrap_or(DEFAULT_MISSION_TEMPERATURE)
    }
    /// Top-p, with the default applied.
    pub fn effective_top_p(&self) -> f32 {
        self.top_p.unwrap_or(DEFAULT_MISSION_TOP_P)
    }
    /// Max tokens, with the default applied.
    pub fn effective_max_tokens(&self) -> u32 {
        self.max_tokens.unwrap_or(DEFAULT_MISSION_MAX_TOKENS)
    }
}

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

/// Server-wide sampling defaults for the API (`[api.sampling]`).
/// Every field is optional: an unset field keeps the engine
/// default, a set field replaces it for every generation request
/// that does not name its own value. Request fields always win.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ApiSamplingConfig {
    /// Sampling temperature, 0.0-2.0 (0 = greedy).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-k filtering, 0-100 (0 disables it).
    #[serde(default)]
    pub top_k: Option<i32>,
    /// Top-p (nucleus) filtering, (0.0, 1.0].
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Min-p filtering, [0.0, 1.0] (0 disables it).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Repeat penalty, greater than 0 (1.0 disables it).
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Sampler seed. A set seed makes runs repeatable for the
    /// same model and prompt; greedy decoding ignores it.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Max tokens to generate when a request does not say.
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

/// API configuration (the server itself lands in Phase 9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Server-wide sampling defaults (`[api.sampling]`).
    #[serde(default)]
    pub sampling: ApiSamplingConfig,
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
            sampling: ApiSamplingConfig::default(),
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalconConfig {
    /// Directory where local GGUF models are discovered (Phase 5).
    #[serde(default = "default_model_dir")]
    pub model_dir: PathBuf,
    /// Directory for runtime data: run history (`runs.jsonl`)
    /// and API keys. Default `~/.local/share/falcon`.
    #[serde(default = "default_data_dir")]
    pub data_dir: PathBuf,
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
    /// Named missions, keyed by mission name (`[missions.<name>]`).
    /// Empty by default; a config with no missions is valid.
    #[serde(default)]
    pub missions: BTreeMap<String, MissionConfig>,
}

impl Default for FalconConfig {
    fn default() -> Self {
        Self {
            model_dir: default_model_dir(),
            data_dir: default_data_dir(),
            api: ApiConfig::default(),
            memory: MemoryConfig::default(),
            gpu: GpuConfig::default(),
            telemetry: TelemetryConfig::default(),
            logging: LoggingConfig::default(),
            missions: BTreeMap::new(),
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
        if self.data_dir.as_os_str().is_empty() {
            return Err(FalconError::invalid_config(
                "data_dir",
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
        // Server sampling defaults use the same ranges the API
        // checks per request, so a bad default fails at startup
        // with the config key named, not on the first request.
        let sampling = &self.api.sampling;
        let bad_sampling = |key: &str, message: String| {
            FalconError::invalid_config(
                format!("api.sampling.{key}"),
                message,
                source.map(Path::to_path_buf),
            )
        };
        if let Some(t) = sampling.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err(bad_sampling(
                    "temperature",
                    "must be between 0.0 and 2.0".to_string(),
                ));
            }
        }
        if let Some(k) = sampling.top_k {
            if !(0..=100).contains(&k) {
                return Err(bad_sampling(
                    "top_k",
                    "must be between 0 and 100".to_string(),
                ));
            }
        }
        if let Some(p) = sampling.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(bad_sampling("top_p", "must be in (0.0, 1.0]".to_string()));
            }
        }
        if let Some(p) = sampling.min_p {
            if !(0.0..=1.0).contains(&p) {
                return Err(bad_sampling(
                    "min_p",
                    "must be between 0.0 and 1.0".to_string(),
                ));
            }
        }
        if let Some(r) = sampling.repeat_penalty {
            if !(r > 0.0) {
                return Err(bad_sampling(
                    "repeat_penalty",
                    "must be greater than 0.0".to_string(),
                ));
            }
        }
        if let Some(n) = sampling.max_tokens {
            if n == 0 {
                return Err(bad_sampling(
                    "max_tokens",
                    "must be greater than 0".to_string(),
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
        for (name, mission) in &self.missions {
            let key = format!("missions.{name}");
            if mission.model.trim().is_empty() {
                return Err(FalconError::invalid_config(
                    format!("{key}.model"),
                    "must not be empty",
                    source.map(Path::to_path_buf),
                ));
            }
            if let Some(context) = mission.context {
                if context == 0 {
                    return Err(FalconError::invalid_config(
                        format!("{key}.context"),
                        "must be greater than 0",
                        source.map(Path::to_path_buf),
                    ));
                }
            }
            if let Some(max_tokens) = mission.max_tokens {
                if max_tokens == 0 {
                    return Err(FalconError::invalid_config(
                        format!("{key}.max_tokens"),
                        "must be greater than 0",
                        source.map(Path::to_path_buf),
                    ));
                }
            }
            if let Some(temperature) = mission.temperature {
                if !(0.0..=2.0).contains(&temperature) {
                    return Err(FalconError::invalid_config(
                        format!("{key}.temperature"),
                        "must be between 0.0 and 2.0",
                        source.map(Path::to_path_buf),
                    ));
                }
            }
            if let Some(top_p) = mission.top_p {
                if !(top_p > 0.0 && top_p <= 1.0) {
                    return Err(FalconError::invalid_config(
                        format!("{key}.top_p"),
                        "must be in (0.0, 1.0]",
                        source.map(Path::to_path_buf),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Names of the configured missions, in sorted order.
    pub fn mission_names(&self) -> Vec<&str> {
        self.missions.keys().map(String::as_str).collect()
    }

    /// Look up a mission by name. An unknown name is an error
    /// that lists the configured missions, so the user can see
    /// what exists instead of guessing.
    pub fn mission(&self, name: &str) -> Result<&MissionConfig> {
        match self.missions.get(name) {
            Some(mission) => Ok(mission),
            None => {
                let known = self.mission_names();
                let list = if known.is_empty() {
                    "no missions are configured".to_string()
                } else {
                    format!("configured missions: {}", known.join(", "))
                };
                Err(FalconError::Internal(format!(
                    "unknown mission '{name}' ({list})"
                )))
            }
        }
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

    #[test]
    fn mission_parses_with_defaults() {
        let config = FalconConfig::from_toml(
            "[missions.code]\nmodel = \"qwen2.5-0.5b-instruct-q4_k_m\"\nsystem = \"You write Rust.\"\n",
            None,
        )
        .unwrap();
        let mission = config.mission("code").unwrap();
        assert_eq!(mission.model, "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(mission.system.as_deref(), Some("You write Rust."));
        assert_eq!(mission.effective_context(), 4096);
        assert_eq!(mission.effective_temperature(), 0.7);
        assert_eq!(mission.effective_top_p(), 0.9);
        assert_eq!(mission.effective_max_tokens(), 128);
    }

    #[test]
    fn mission_parses_explicit_sampling_and_context() {
        let config = FalconConfig::from_toml(
            "[missions.code]\nmodel = \"/tmp/m.gguf\"\ncontext = 2048\ntemperature = 0.2\ntop_p = 0.95\nmax_tokens = 64\n",
            None,
        )
        .unwrap();
        let mission = config.mission("code").unwrap();
        assert_eq!(mission.effective_context(), 2048);
        assert_eq!(mission.effective_temperature(), 0.2);
        assert_eq!(mission.effective_top_p(), 0.95);
        assert_eq!(mission.effective_max_tokens(), 64);
    }

    #[test]
    fn mission_model_may_be_a_path() {
        let config = FalconConfig::from_toml(
            "[missions.chat]\nmodel = \"/home/user/models/qwen.gguf\"\n",
            None,
        )
        .unwrap();
        assert_eq!(
            config.mission("chat").unwrap().model,
            "/home/user/models/qwen.gguf"
        );
    }

    #[test]
    fn unknown_mission_error_lists_configured_missions() {
        let config = FalconConfig::from_toml(
            "[missions.code]\nmodel = \"qwen\"\n[missions.chat]\nmodel = \"qwen\"\n",
            None,
        )
        .unwrap();
        let err = config.mission("nope").unwrap_err();
        assert!(err.to_string().contains("unknown mission 'nope'"));
        assert!(err.to_string().contains("code"));
        assert!(err.to_string().contains("chat"));
    }

    #[test]
    fn unknown_mission_with_none_configured_says_so() {
        let config = FalconConfig::default();
        let err = config.mission("nope").unwrap_err();
        assert!(err.to_string().contains("no missions are configured"));
    }

    #[test]
    fn mission_names_are_sorted() {
        let config = FalconConfig::from_toml(
            "[missions.zeta]\nmodel = \"qwen\"\n[missions.alpha]\nmodel = \"qwen\"\n",
            None,
        )
        .unwrap();
        assert_eq!(config.mission_names(), vec!["alpha", "zeta"]);
    }

    #[test]
    fn mission_empty_model_is_rejected() {
        let err = FalconConfig::from_toml("[missions.code]\nmodel = \"\"\n", None).unwrap_err();
        assert!(err.to_string().contains("missions.code.model"));
    }

    #[test]
    fn mission_zero_context_is_rejected() {
        let err = FalconConfig::from_toml("[missions.code]\nmodel = \"qwen\"\ncontext = 0\n", None)
            .unwrap_err();
        assert!(err.to_string().contains("missions.code.context"));
    }

    #[test]
    fn mission_bad_top_p_is_rejected() {
        let err = FalconConfig::from_toml("[missions.code]\nmodel = \"qwen\"\ntop_p = 1.5\n", None)
            .unwrap_err();
        assert!(err.to_string().contains("missions.code.top_p"));
    }

    #[test]
    fn mission_bad_temperature_is_rejected() {
        let err = FalconConfig::from_toml(
            "[missions.code]\nmodel = \"qwen\"\ntemperature = -1.0\n",
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("missions.code.temperature"));
    }

    #[test]
    fn api_sampling_defaults_parse_and_default_to_unset() {
        let config = FalconConfig::from_toml(
            "[api.sampling]\ntemperature = 0.2\ntop_k = 20\ntop_p = 0.95\nmin_p = 0.05\nrepeat_penalty = 1.05\nseed = 42\nmax_tokens = 64\n",
            None,
        )
        .unwrap();
        let s = &config.api.sampling;
        assert_eq!(s.temperature, Some(0.2));
        assert_eq!(s.top_k, Some(20));
        assert_eq!(s.top_p, Some(0.95));
        assert_eq!(s.min_p, Some(0.05));
        assert_eq!(s.repeat_penalty, Some(1.05));
        assert_eq!(s.seed, Some(42));
        assert_eq!(s.max_tokens, Some(64));
        // No section at all: every field stays unset.
        assert_eq!(
            FalconConfig::default().api.sampling,
            ApiSamplingConfig::default()
        );
        assert_eq!(FalconConfig::default().api.sampling.temperature, None);
    }

    #[test]
    fn api_sampling_out_of_range_is_rejected_with_the_key() {
        for (toml, key) in [
            ("temperature = 2.5", "api.sampling.temperature"),
            ("top_k = 101", "api.sampling.top_k"),
            ("top_p = 0.0", "api.sampling.top_p"),
            ("min_p = 1.5", "api.sampling.min_p"),
            ("repeat_penalty = 0.0", "api.sampling.repeat_penalty"),
            ("max_tokens = 0", "api.sampling.max_tokens"),
        ] {
            let err =
                FalconConfig::from_toml(&format!("[api.sampling]\n{toml}\n"), None).unwrap_err();
            assert!(err.to_string().contains(key), "{toml}: {err}");
        }
    }
}
