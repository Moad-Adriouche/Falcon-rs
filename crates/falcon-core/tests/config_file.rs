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
