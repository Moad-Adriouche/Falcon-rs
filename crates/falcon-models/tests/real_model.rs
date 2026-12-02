//! Real-model integration test. Ignored by default: it needs a
//! GGUF model file. Run with:
//!   FALCON_TEST_MODEL=/path/to/model.gguf cargo test -p falcon-models -- --ignored

use falcon_hardware::detect;
use falcon_models::{ModelManager, ModelRegistry, ModelState};

#[test]
#[ignore]
fn real_model_discover_inspect_load_unload() {
    let path = std::env::var("FALCON_TEST_MODEL").expect("FALCON_TEST_MODEL must be set");
    let path = std::path::PathBuf::from(path);
    assert!(
        path.exists(),
        "model file does not exist: {}",
        path.display()
    );

    let mut manager = ModelManager::with_default_backends(ModelRegistry::new());
    let meta = manager
        .inspect(&path)
        .expect("inspect reads the GGUF header");
    assert_eq!(meta.format, falcon_backends::ModelFormat::Gguf);
    assert!(meta.size_bytes > 0);

    let name = manager.register(&path).expect("register");
    assert_eq!(name, meta.name);

    let hardware = detect().unwrap();
    let backend = manager
        .load(&name, 2048, None, &hardware)
        .expect("load through the manager");
    assert_eq!(manager.state(&name), Some(ModelState::Loaded));
    manager.unload(&name).expect("unload through the manager");
    assert_eq!(manager.state(&name), Some(ModelState::Unloaded));
    let _ = backend;
}
