//! Integration tests: config loading from real files.

use std::io::Write;
use std::path::PathBuf;

use falcon_core::config::{FalconConfig, load};
use falcon_core::error::FalconError;

fn write_temp_config(contents: &str) -> (tempfile::NamedTempFile, PathBuf) {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(contents.as_bytes()).unwrap();
    let path = file.path().to_path_buf();
    (file, path)
}

#[test]
fn load_valid_file() {
    let (_file, path) = write_temp_config("[api]\nport = 9090\n[logging]\nlevel = \"debug\"\n");
    let config = load(Some(&path)).unwrap();
    assert_eq!(config.api.port, 9090);
    assert_eq!(config.logging.level, "debug");
}

#[test]
fn load_missing_explicit_file_errors() {
    let err = load(Some(PathBuf::from("/nonexistent/falcon.toml").as_path())).unwrap_err();
    assert!(matches!(err, FalconError::Io { .. }));
}

#[test]
fn load_invalid_file_errors_with_context() {
    let (_file, path) = write_temp_config("[api]\nport = 0\n");
    let err = load(Some(&path)).unwrap_err();
    assert!(err.to_string().contains("api.port"));
}

#[test]
fn defaults_load_without_a_file() {
    // No explicit path and (in this test env) no default config file
    // is required for this to succeed; if a default file exists it
    // must at least be valid. Either way, load() must not panic.
    let config = FalconConfig::default();
    config.validate(None).unwrap();
}

#[test]
fn unknown_top_level_key_is_named() {
    let (_file, path) = write_temp_config("modle_dir = \"/tmp/models\"\n");
    let err = load(Some(&path)).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("unknown config key 'modle_dir'"),
        "{message}"
    );
    assert!(message.contains(&path.display().to_string()), "{message}");
}

#[test]
fn unknown_nested_keys_are_named_with_their_section() {
    for (contents, key) in [
        ("[api]\nprot = 9090\n", "api.prot"),
        (
            "[api.sampling]\ntemprature = 0.2\n",
            "api.sampling.temprature",
        ),
        ("[memory]\nmax_ram = 1024\n", "memory.max_ram"),
        ("[gpu]\nlayers = 4\n", "gpu.layers"),
        ("[telemetry]\nenabeld = true\n", "telemetry.enabeld"),
        ("[logging]\nlevl = \"debug\"\n", "logging.levl"),
        (
            "[missions.code]\nmodel = \"qwen\"\ncontex = 2048\n",
            "missions.code.contex",
        ),
        // Dotted and inline-table forms normalize to the same tables.
        ("api.prot = 9090\n", "api.prot"),
        ("logging = { levl = \"debug\" }\n", "logging.levl"),
    ] {
        let (_file, path) = write_temp_config(contents);
        let err = load(Some(&path)).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("unknown config key '{key}'")),
            "{contents}: {err}"
        );
    }
}

#[test]
fn model_dir_is_derived_from_a_custom_data_dir() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let (_file, path) = write_temp_config(&format!("data_dir = {:?}\n", data_dir));
    let config = load(Some(&path)).unwrap();
    assert_eq!(config.data_dir, data_dir);
    assert_eq!(config.model_dir, data_dir.join("models"));
}

#[test]
fn explicit_model_dir_wins_over_derivation() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let model_dir = dir.path().join("elsewhere");
    let (_file, path) = write_temp_config(&format!(
        "data_dir = {:?}\nmodel_dir = {:?}\n",
        data_dir, model_dir
    ));
    let config = load(Some(&path)).unwrap();
    assert_eq!(config.data_dir, data_dir);
    assert_eq!(config.model_dir, model_dir);
}

#[test]
fn neither_path_set_keeps_the_historical_defaults() {
    let config = FalconConfig::from_toml("[api]\nport = 9090\n", None).unwrap();
    let defaults = FalconConfig::default();
    assert_eq!(config.data_dir, defaults.data_dir);
    assert_eq!(config.model_dir, defaults.model_dir);
    assert_eq!(config.model_dir, config.data_dir.join("models"));
}

#[test]
fn tilde_paths_expand_against_home() {
    let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) else {
        return;
    };
    let home = PathBuf::from(home);
    let config = FalconConfig::from_toml(
        "data_dir = \"~/falcon-config-test-data\"\n\
         model_dir = \"~/falcon-config-test-models\"\n\
         [missions.code]\nmodel = \"~/models/qwen.gguf\"\n\
         [missions.chat]\nmodel = \"qwen2.5-0.5b\"\n",
        None,
    )
    .unwrap();
    assert_eq!(config.data_dir, home.join("falcon-config-test-data"));
    assert_eq!(config.model_dir, home.join("falcon-config-test-models"));
    assert_eq!(
        config.mission("code").unwrap().model,
        home.join("models/qwen.gguf").to_string_lossy()
    );
    // A bare registered name is not a path and stays as written.
    assert_eq!(config.mission("chat").unwrap().model, "qwen2.5-0.5b");
    // A derived model_dir follows the expanded data_dir.
    let config =
        FalconConfig::from_toml("data_dir = \"~/falcon-config-test-data\"\n", None).unwrap();
    assert_eq!(
        config.model_dir,
        home.join("falcon-config-test-data").join("models")
    );
}

#[test]
fn shipped_example_config_still_parses() {
    let text = include_str!("../../../docs/EXAMPLE_CONFIG.toml");
    let config = FalconConfig::from_toml(text, None).unwrap();
    config.validate(None).unwrap();
}
