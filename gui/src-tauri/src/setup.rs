// Astrolabe, integrated: the first-run wizard lives inside FALCON
// now, not in a separate installer app. This module is its small
// Rust side: is setup done, what does this machine look like, and
// record that setup finished. The wizard screens are frontend
// (setup.js); model download reuses the guarded GUI pull, so it
// only runs after the account step signs the user in.
//
// Open commands (see session.rs): state and scan run before any
// account exists. State exposes two booleans and the saved
// choices; scan reads local hardware only (/proc on Linux) and
// the tier suggestion table. Neither reads account data.
// Complete is guarded: it writes the flag, so it needs a session.
use crate::accounts;
use crate::api::{self, ModelSuggestion};
use crate::backend;
use crate::session;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupChoices {
    pub language: Option<String>,
    pub engine: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    // True when the wizard should not run on launch: either the
    // flag was written, or an account already exists (users from
    // before the integrated wizard skip straight to sign-in).
    pub completed: bool,
    pub has_account: bool,
    pub choices: SetupChoices,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupScan {
    pub cpu: Option<String>,
    pub logical_cores: Option<u64>,
    pub physical_cores: Option<u64>,
    pub ram_bytes: Option<u64>,
    pub gpu_names: Vec<String>,
    pub vulkan_proven: bool,
    pub suggestion: ModelSuggestion,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SetupFlag {
    completed_unix: u64,
    #[serde(default)]
    choices: SetupChoices,
}

fn flag_path() -> PathBuf {
    session::falcon_data_dir().join("setup.json")
}

fn read_flag_from(path: &PathBuf) -> Option<SetupFlag> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_flag_to(path: &PathBuf, choices: &SetupChoices) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("Could not create the data folder: {e}"))?;
    }
    let flag = SetupFlag {
        completed_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        choices: choices.clone(),
    };
    let text = serde_json::to_string_pretty(&flag)
        .map_err(|e| format!("Could not save setup state: {e}"))?;
    // Temp file then rename, so a crash never leaves half a flag
    // that reads as "not done" forever.
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("Could not save setup state: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("Could not save setup state: {e}"))
}

fn state_from(flag: Option<SetupFlag>, has_account: bool) -> SetupState {
    SetupState {
        completed: flag.is_some() || has_account,
        has_account,
        choices: flag.map(|f| f.choices).unwrap_or_default(),
    }
}

#[tauri::command]
pub async fn falcon_setup_state() -> Result<SetupState, String> {
    backend::run_blocking(|| {
        let has_account = !accounts::falcon_list_accounts().accounts.is_empty();
        Ok(state_from(read_flag_from(&flag_path()), has_account))
    })
    .await
}

// Local scan only. The backend is not running yet on first launch,
// and asking it would stall on a dead port; /proc gives RAM and
// CPU, which is all the tier table needs. GPU names stay empty
// here rather than guessed: the engines page reads the real
// profile once the backend is up.
#[tauri::command]
pub async fn falcon_setup_scan() -> Result<SetupScan, String> {
    backend::run_blocking(|| {
        let local = api::local_hardware();
        let ram_gb = local.ram_bytes.unwrap_or(0) as f64 / 1_073_741_824.0;
        let suggestion = api::suggest_model(
            ram_gb,
            local.cpu_brand.clone(),
            local.logical_cores,
            "local scan (first run)",
        );
        Ok(SetupScan {
            cpu: local.cpu_brand,
            logical_cores: local.logical_cores,
            physical_cores: local.physical_cores,
            ram_bytes: local.ram_bytes,
            gpu_names: local.gpu_names,
            vulkan_proven: local.vulkan_proven,
            suggestion,
        })
    })
    .await
}

#[tauri::command]
pub async fn falcon_setup_complete(choices: SetupChoices) -> Result<SetupState, String> {
    backend::run_guarded_blocking(move |_| {
        // Keep only known values, so a stray frontend string can
        // never land in the flag file.
        let clean = SetupChoices {
            language: choices
                .language
                .filter(|l| matches!(l.as_str(), "en" | "ar" | "fr")),
            engine: choices.engine.filter(|e| {
                matches!(
                    e.as_str(),
                    backend::ENGINE_CPU | backend::ENGINE_VULKAN | backend::ENGINE_OWN
                )
            }),
            model: choices.model.filter(|m| !m.trim().is_empty()),
        };
        write_flag_to(&flag_path(), &clean)?;
        Ok(state_from(read_flag_from(&flag_path()), true))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_flag(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "falcon-setup-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("setup.json")
    }

    #[test]
    fn no_flag_no_account_means_wizard_runs() {
        let state = state_from(None, false);
        assert!(!state.completed);
        assert!(!state.has_account);
    }

    #[test]
    fn existing_account_skips_wizard_without_flag() {
        // Users from before the integrated wizard have an account
        // and no flag; they must land on sign-in, not setup.
        let state = state_from(None, true);
        assert!(state.completed);
    }

    #[test]
    fn flag_round_trips_choices() {
        let path = temp_flag("roundtrip");
        let choices = SetupChoices {
            language: Some("ar".to_string()),
            engine: Some(backend::ENGINE_CPU.to_string()),
            model: Some("Qwen2.5-3B-Instruct".to_string()),
        };
        write_flag_to(&path, &choices).unwrap();
        let state = state_from(read_flag_from(&path), false);
        assert!(state.completed);
        assert_eq!(state.choices.language.as_deref(), Some("ar"));
        assert_eq!(state.choices.model.as_deref(), Some("Qwen2.5-3B-Instruct"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn corrupt_flag_reads_as_not_done() {
        let path = temp_flag("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "not json").unwrap();
        assert!(read_flag_from(&path).is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
