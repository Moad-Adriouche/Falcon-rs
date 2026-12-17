//! End-to-end install flow through the public API, in a
//! throwaway folder tree. Never a real home directory, never
//! live FALCON data: every path is injected through InstallEnv.

use std::fs;
use std::path::PathBuf;

use astrolabe::install::{execute, InstallEnv, InstallOptions};
use astrolabe::plan::PlanRequest;

fn sandbox(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("astrolabe-flow-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    root
}

#[test]
fn full_flow_installs_then_uninstall_keeps_data() {
    let root = sandbox("full");
    let payload = root.join("payload");
    fs::create_dir_all(&payload).unwrap();
    let binary = payload.join("falcon-gui");
    fs::write(&binary, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&binary).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&binary, perms).unwrap();
    }

    let env = InstallEnv {
        home: Some(root.join("home")),
        exe_dir: Some(root.join("astrolabe")),
        payload_dir: Some(payload),
        applications_dir: Some(root.join("home/.local/share/applications")),
    };
    let request = PlanRequest {
        language: "fr".to_string(),
        engine: "cpu".to_string(),
        auto_engine: "cpu".to_string(),
        model_name: None,
        model_size_gb: None,
        model_consent: false,
        location_mode: "per_user".to_string(),
        custom_path: None,
    };

    let mut steps = Vec::new();
    let report = execute(&request, &env, &InstallOptions::default(), &mut |event| {
        steps.push(event.step);
    })
    .unwrap();
    assert_eq!(report.payload_kind, "payload");
    assert_eq!(report.language, "fr");
    assert!(steps.iter().any(|s| s == "copy_payload"));
    assert_eq!(steps.last().map(String::as_str), Some("done"));

    let install = PathBuf::from(&report.install_dir);
    fs::write(install.join("data/keep.txt"), "mine").unwrap();
    let out = std::process::Command::new("sh")
        .arg(&report.uninstall_path)
        .arg("--keep-data")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(!install.join("app").exists());
    assert_eq!(
        fs::read_to_string(install.join("data/keep.txt")).unwrap(),
        "mine"
    );

    let _ = fs::remove_dir_all(&root);
}
