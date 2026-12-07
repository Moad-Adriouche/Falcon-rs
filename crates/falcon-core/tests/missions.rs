//! Integration tests: mission config loading from real files.

use std::io::Write;
use std::path::PathBuf;

use falcon_core::config::{FalconConfig, load};

fn write_temp_config(contents: &str) -> (tempfile::NamedTempFile, PathBuf) {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(contents.as_bytes()).unwrap();
    let path = file.path().to_path_buf();
    (file, path)
}

const MISSION_TOML: &str = "[missions.code]\nmodel = \"qwen2.5-0.5b-instruct-q4_k_m\"\nsystem = \"You write Rust.\"\ncontext = 2048\ntemperature = 0.2\ntop_p = 0.95\nmax_tokens = 64\n";

#[test]
fn load_mission_from_file() {
    let (_file, path) = write_temp_config(MISSION_TOML);
    let config = load(Some(&path)).unwrap();
    let mission = config.mission("code").unwrap();
    assert_eq!(mission.model, "qwen2.5-0.5b-instruct-q4_k_m");
    assert_eq!(mission.system.as_deref(), Some("You write Rust."));
    assert_eq!(mission.effective_context(), 2048);
    assert_eq!(mission.effective_temperature(), 0.2);
    assert_eq!(mission.effective_top_p(), 0.95);
    assert_eq!(mission.effective_max_tokens(), 64);
}

#[test]
fn load_mission_path_model_from_file() {
    let (_file, path) =
        write_temp_config("[missions.chat]\nmodel = \"/home/user/models/qwen.gguf\"\n");
    let config = load(Some(&path)).unwrap();
    assert_eq!(
        config.mission("chat").unwrap().model,
        "/home/user/models/qwen.gguf"
    );
}

#[test]
fn load_mission_defaults_from_file() {
    let (_file, path) = write_temp_config("[missions.code]\nmodel = \"qwen\"\n");
    let config = load(Some(&path)).unwrap();
    let mission = config.mission("code").unwrap();
    assert!(mission.system.is_none());
    assert_eq!(mission.effective_context(), 4096);
    assert_eq!(mission.effective_max_tokens(), 128);
}

#[test]
fn load_unknown_mission_lists_configured_ones() {
    let (_file, path) = write_temp_config(MISSION_TOML);
    let config = load(Some(&path)).unwrap();
    let err = config.mission("nope").unwrap_err();
    assert!(err.to_string().contains("unknown mission 'nope'"));
    assert!(err.to_string().contains("code"));
}

#[test]
fn load_invalid_mission_from_file_errors() {
    let (_file, path) = write_temp_config("[missions.code]\nmodel = \"qwen\"\ncontext = 0\n");
    let err = load(Some(&path)).unwrap_err();
    assert!(err.to_string().contains("missions.code.context"));
}

#[test]
fn config_without_missions_still_loads() {
    let (_file, path) = write_temp_config("[api]\nport = 9090\n");
    let config = load(Some(&path)).unwrap();
    assert!(config.missions.is_empty());
    assert_eq!(
        config,
        FalconConfig::from_toml("[api]\nport = 9090\n", None).unwrap()
    );
}
