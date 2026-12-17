//! Install choices, defaults, and the install plan.
//!
//! This module validates what the user picked and describes
//! exactly what an install would do, step by step. On Linux the
//! per-user, portable and custom modes are executable by
//! install.rs; system-wide mode and every non-Linux platform stay
//! non-executable with a plain reason, so the frontend can never
//! present them as a real install. The plan is structured data,
//! not text, and install.rs executes the same steps it lists.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::scan::home_dir;

/// What the wizard sends when it asks for a plan. Every field is a
/// user choice; defaults were already shown in the wizard, nothing
/// is silently filled in here.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlanRequest {
    /// en, ar or fr.
    pub language: String,
    /// auto, cpu or vulkan. The own-engine slot is not a valid
    /// value yet and is rejected, never faked.
    pub engine: String,
    /// Engine auto resolved to on this machine, from the scan.
    /// Ignored unless engine is "auto".
    pub auto_engine: String,
    /// Chosen model name, or None when the user skipped the model.
    pub model_name: Option<String>,
    /// Download size in GB when a model was chosen, for the plan
    /// text. Astrolabe records the choice; FALCON downloads it.
    pub model_size_gb: Option<f64>,
    /// Explicit consent to download the model. Required when a
    /// model is chosen; a model without consent is an error, not
    /// a silent download.
    pub model_consent: bool,
    /// per_user, portable, custom or system. System is a known
    /// value so the wizard can show it disabled with a reason;
    /// it is never executable in this build.
    pub location_mode: String,
    /// Folder for custom mode. Ignored in the other modes.
    pub custom_path: Option<String>,
}

/// One planned action. `kind` is a stable key the frontend
/// translates; `detail` carries the concrete value (a path, a model
/// name) that needs no translation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanStep {
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstallPlan {
    pub language: String,
    /// Engine after resolving auto: cpu or vulkan.
    pub engine: String,
    pub engine_was_auto: bool,
    pub model_name: Option<String>,
    pub location_mode: String,
    /// Folder the install would go to. For portable mode this is a
    /// description, because the real folder depends on where the
    /// user keeps Astrolabe; install.rs resolves it next to the
    /// executable at execution time.
    pub install_dir: String,
    pub steps: Vec<PlanStep>,
    /// True only for Linux per-user, portable and custom modes.
    /// The frontend enables Install on this and nothing else.
    pub executable: bool,
    pub not_executable_reason: String,
    /// Stable key for the reason (system_mode, non_linux) so the
    /// frontend can translate it. None when executable.
    pub not_executable_reason_key: Option<String>,
}

/// Default per-user install folder, no admin needed on any OS.
/// None when the home directory is unknown; the wizard then asks
/// for a custom folder instead of inventing a path.
pub fn per_user_dir() -> Option<PathBuf> {
    per_user_dir_for_home(&home_dir()?)
}

/// Per-user folder for an explicit home. install.rs and the tests
/// pass a throwaway home through here, never the real one.
pub fn per_user_dir_for_home(home: &PathBuf) -> Option<PathBuf> {
    let home = home.clone();
    #[cfg(windows)]
    {
        // %LOCALAPPDATA%\Programs\FALCON is the usual per-user spot.
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return Some(PathBuf::from(local).join("Programs").join("FALCON"));
        }
        Some(
            home.join("AppData")
                .join("Local")
                .join("Programs")
                .join("FALCON"),
        )
    }
    #[cfg(target_os = "macos")]
    {
        Some(home.join("Applications").join("FALCON.app"))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        Some(home.join(".local").join("share").join("falcon"))
    }
}

/// Local payload folder bundled next to Astrolabe, if any. The
/// packaging step places a `payload/` folder beside the Astrolabe
/// executable; FALCON_ASTROLABE_PAYLOAD overrides it for packaging
/// and tests. None means the install lays down a clearly labelled
/// placeholder structure instead of pretending FALCON is inside.
pub fn discover_payload_dir(exe_dir: Option<&std::path::Path>) -> Option<PathBuf> {
    // The old env name stays readable so scripts written before
    // the Astrolabe rename keep working.
    for var in ["FALCON_ASTROLABE_PAYLOAD", "FALCON_TALISMAN_PAYLOAD"] {
        if let Some(dir) = std::env::var_os(var) {
            let dir = PathBuf::from(dir);
            if dir.is_dir() {
                return Some(dir);
            }
        }
    }
    let exe_dir = exe_dir?;
    // Beside the executable (portable layout), one level up, and
    // the Tauri resource spots: deb/rpm/pacman put resources in
    // ../lib/Astrolabe/resources, AppImage under ../lib too, and
    // macOS bundles use ../Resources.
    let candidates = [
        exe_dir.join("payload"),
        exe_dir.join("..").join("payload"),
        exe_dir
            .join("..")
            .join("lib")
            .join("Astrolabe")
            .join("resources")
            .join("payload"),
        exe_dir
            .join("..")
            .join("lib")
            .join("astrolabe")
            .join("resources")
            .join("payload"),
        exe_dir.join("..").join("Resources").join("payload"),
        exe_dir.join("resources").join("payload"),
    ];
    for candidate in candidates {
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

/// A payload counts as present only when the folder holds at
/// least one entry; an empty folder is a placeholder install.
pub fn payload_present(dir: Option<&std::path::Path>) -> bool {
    match dir {
        Some(dir) => std::fs::read_dir(dir)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(false),
        None => false,
    }
}

fn step(kind: &str, detail: &str) -> PlanStep {
    PlanStep {
        kind: kind.to_string(),
        detail: detail.to_string(),
    }
}

/// Validate the choices and build the install plan. Pure apart
/// from reading the home directory for the per-user default, so
/// every refusal case is unit tested.
pub fn build_plan(req: &PlanRequest) -> Result<InstallPlan, String> {
    if !matches!(req.language.as_str(), "en" | "ar" | "fr") {
        return Err(format!("unsupported language: {}", req.language));
    }

    let (engine, engine_was_auto) = match req.engine.as_str() {
        "cpu" => ("cpu".to_string(), false),
        "vulkan" => ("vulkan".to_string(), false),
        "auto" => {
            if !matches!(req.auto_engine.as_str(), "cpu" | "vulkan") {
                return Err(format!("unknown auto engine: {}", req.auto_engine));
            }
            (req.auto_engine.clone(), true)
        }
        "own" => {
            return Err(
                "the FALCON own engine is not available yet, pick llama.cpp CPU or Vulkan"
                    .to_string(),
            )
        }
        other => return Err(format!("unknown engine: {other}")),
    };

    if req.model_name.is_some() && !req.model_consent {
        return Err(
            "a model was chosen without download consent; consent is explicit or the model is skipped"
                .to_string(),
        );
    }

    let install_dir = match req.location_mode.as_str() {
        "per_user" => per_user_dir()
            .map(|p| p.display().to_string())
            .ok_or_else(|| {
                "home directory is unknown on this machine, pick a custom folder".to_string()
            })?,
        "portable" => "FALCON folder next to Astrolabe (portable)".to_string(),
        "custom" => match req.custom_path.as_deref().map(str::trim) {
            Some(path) if !path.is_empty() => path.to_string(),
            _ => return Err("custom location needs a folder path".to_string()),
        },
        // Known so the wizard can show it disabled with the
        // reason. Never executable: no admin rights are asked
        // for and nothing is written outside the user folders.
        "system" => "/usr/local/share/falcon (system-wide)".to_string(),
        other => return Err(format!("unknown location mode: {other}")),
    };

    // The steps install.rs really runs, in order. No download
    // step: this build copies a payload bundled next to Astrolabe
    // or lays down a labelled placeholder, and a chosen model is
    // recorded for FALCON to download on first run, with the
    // consent already given here. The plan says exactly that.
    let mut steps = vec![
        step("create_dir", &install_dir),
        step("copy_payload", &engine),
        step("verify_copy", ""),
        step("write_config", &req.language),
        step("create_data_dir", ""),
        step("desktop_entry", ""),
        step("uninstall_script", ""),
    ];
    match &req.model_name {
        Some(name) => {
            let size = req
                .model_size_gb
                .map(|gb| format!("{name} ({gb:.2} GB)"))
                .unwrap_or_else(|| name.clone());
            steps.push(step("record_model", &size));
        }
        None => steps.push(step("skip_model", "")),
    }
    steps.push(step("launch_offer", ""));

    let (executable, not_executable_reason, not_executable_reason_key) = if req.location_mode
        == "system"
    {
        (
                false,
                "System-wide install is disabled in this build: it would need                  administrator rights. Per-user, portable and custom folders                  need none."
                    .to_string(),
                Some("system_mode".to_string()),
            )
    } else if cfg!(target_os = "linux") {
        (true, String::new(), None)
    } else {
        (
                false,
                "Real installation is Linux only in this build. Windows and                  macOS installs arrive with their own verified flows."
                    .to_string(),
                Some("non_linux".to_string()),
            )
    };

    Ok(InstallPlan {
        language: req.language.clone(),
        engine,
        engine_was_auto,
        model_name: req.model_name.clone(),
        location_mode: req.location_mode.clone(),
        install_dir,
        steps,
        executable,
        not_executable_reason,
        not_executable_reason_key,
    })
}

/// Defaults the wizard shows before the user changes anything.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstallDefaults {
    pub os: String,
    pub arch: String,
    /// Per-user folder, or None when home is unknown.
    pub per_user_dir: Option<String>,
    /// True when a real payload folder is bundled next to
    /// Astrolabe. False means an install lays down a labelled
    /// placeholder, and the summary must say so before Install.
    pub payload_present: bool,
}

pub fn defaults() -> InstallDefaults {
    InstallDefaults {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        per_user_dir: per_user_dir().map(|p| p.display().to_string()),
        payload_present: {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|p| p.to_path_buf()));
            payload_present(discover_payload_dir(exe_dir.as_deref()).as_deref())
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> PlanRequest {
        PlanRequest {
            language: "en".to_string(),
            engine: "auto".to_string(),
            auto_engine: "cpu".to_string(),
            model_name: None,
            model_size_gb: None,
            model_consent: false,
            location_mode: "portable".to_string(),
            custom_path: None,
        }
    }

    #[test]
    fn auto_resolves_and_linux_plan_is_executable() {
        let plan = build_plan(&request()).unwrap();
        assert_eq!(plan.engine, "cpu");
        assert!(plan.engine_was_auto);
        // Executable exactly on Linux; elsewhere the reason key
        // must explain the disabled Install button.
        assert_eq!(plan.executable, cfg!(target_os = "linux"));
        if plan.executable {
            assert!(plan.not_executable_reason_key.is_none());
        } else {
            assert_eq!(plan.not_executable_reason_key.as_deref(), Some("non_linux"));
        }
        // Skipping the model is a first-class plan, not an error.
        assert!(plan.steps.iter().any(|s| s.kind == "skip_model"));
        assert!(plan.steps.iter().any(|s| s.kind == "verify_copy"));
        assert!(plan.steps.iter().any(|s| s.kind == "uninstall_script"));
        // No step claims a download this build does not do.
        assert!(!plan.steps.iter().any(|s| s.kind.contains("download")));
    }

    #[test]
    fn system_mode_is_shown_disabled_with_reason() {
        let mut req = request();
        req.location_mode = "system".to_string();
        let plan = build_plan(&req).unwrap();
        assert!(!plan.executable);
        assert_eq!(
            plan.not_executable_reason_key.as_deref(),
            Some("system_mode")
        );
        assert!(plan.not_executable_reason.contains("administrator"));
    }

    #[test]
    fn model_without_consent_is_refused() {
        let mut req = request();
        req.model_name = Some("Qwen2.5-3B-Instruct".to_string());
        req.model_size_gb = Some(1.93);
        let err = build_plan(&req).unwrap_err();
        assert!(err.contains("consent"));
        req.model_consent = true;
        let plan = build_plan(&req).unwrap();
        let recorded = plan
            .steps
            .iter()
            .find(|s| s.kind == "record_model")
            .unwrap();
        assert!(recorded.detail.contains("1.93 GB"));
    }

    #[test]
    fn own_engine_is_never_faked() {
        let mut req = request();
        req.engine = "own".to_string();
        let err = build_plan(&req).unwrap_err();
        assert!(err.contains("not available yet"));
    }

    #[test]
    fn custom_location_needs_a_path() {
        let mut req = request();
        req.location_mode = "custom".to_string();
        assert!(build_plan(&req).is_err());
        req.custom_path = Some("  /opt/falcon  ".to_string());
        let plan = build_plan(&req).unwrap();
        assert_eq!(plan.install_dir, "/opt/falcon");
    }

    #[test]
    fn unknown_values_are_refused_not_defaulted() {
        let mut req = request();
        req.language = "de".to_string();
        assert!(build_plan(&req).is_err());
        let mut req = request();
        req.engine = "cuda".to_string();
        assert!(build_plan(&req).is_err());
        let mut req = request();
        req.location_mode = "everywhere".to_string();
        assert!(build_plan(&req).is_err());
    }
}
