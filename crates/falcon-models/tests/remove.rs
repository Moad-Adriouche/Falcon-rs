//! `ModelManager::remove` against a real GGUF file. Ignored by
//! default: it needs a GGUF model file. Run with:
//!   FALCON_TEST_MODEL=/path/to/model.gguf cargo test -p falcon-models -- --ignored

use falcon_hardware::detect;
use falcon_models::{ModelManager, ModelRegistry, ModelState};

fn test_model_path() -> std::path::PathBuf {
    let path = std::env::var("FALCON_TEST_MODEL").expect("FALCON_TEST_MODEL must be set");
    let path = std::path::PathBuf::from(path);
    assert!(
        path.exists(),
        "model file does not exist: {}",
        path.display()
    );
    path
}

#[test]
#[ignore]
fn remove_real_model_deletes_file_and_entry() {
    let source = test_model_path();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(source.file_name().unwrap());
    std::fs::copy(&source, &path).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(size > 0);

    let mut manager = ModelManager::with_default_backends(ModelRegistry::new());
    let name = manager.register(&path).unwrap();
    let removed = manager.remove(&name).unwrap();
    assert_eq!(removed.name, name);
    assert_eq!(removed.path, path);
    assert_eq!(removed.bytes_freed, size);
    assert!(!removed.file_was_missing);
    assert!(!path.exists(), "model file still on disk after rm");
    assert!(manager.records().get(&name).is_none());
    assert!(manager.registry().get(&name).is_none());
    // A second remove is an unknown-name error.
    assert!(manager.remove(&name).is_err());
}

/// A real GGUF that llama.cpp loads as a language model. The
/// mmproj test file is a CLIP projector, not a loadable model, so
/// the load test needs the Qwen file instead. Skips (with a note)
/// when no loadable model is on this machine.
fn loadable_model_path() -> Option<std::path::PathBuf> {
    if let Ok(path) = std::env::var("FALCON_TEST_MODEL_LOADABLE") {
        let path = std::path::PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
        return None;
    }
    let home = std::env::var_os("HOME")?;
    let path = std::path::PathBuf::from(home)
        .join(".local/share/falcon/models")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    path.exists().then_some(path)
}

#[test]
#[ignore]
fn remove_refuses_a_loaded_real_model() {
    let Some(source) = loadable_model_path() else {
        eprintln!("skipped: no loadable test model (set FALCON_TEST_MODEL_LOADABLE)");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(source.file_name().unwrap());
    std::fs::copy(&source, &path).unwrap();

    let mut manager = ModelManager::with_default_backends(ModelRegistry::new());
    let name = manager.register(&path).unwrap();
    let hardware = detect().unwrap();
    manager.load(&name, 2048, None, &hardware).unwrap();
    assert_eq!(manager.state(&name), Some(ModelState::Loaded));
    let err = manager.remove(&name).unwrap_err();
    assert!(err.to_string().contains("it is loaded"));
    assert!(err.to_string().contains("unload it first"));
    assert!(path.exists(), "rm deleted a loaded model file");
    manager.unload(&name).unwrap();
    assert!(manager.remove(&name).is_ok());
    assert!(!path.exists());
}
