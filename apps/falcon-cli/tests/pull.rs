//! `falcon pull` parses (D-16) and records its source. The
//! download itself is tested in falcon-models against a local
//! mock server; here one pull runs against a stub server under
//! a throwaway HOME to prove the registry entry.

mod common;

use common::falcon;

#[test]
fn pull_help_lists_the_command_and_its_flags() {
    let out = falcon()
        .args(["pull", "--help"])
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon pull --help: {e}"));
    assert!(out.status.success(), "falcon pull --help failed");
    let help = String::from_utf8(out.stdout).expect("falcon help is UTF-8");
    for flag in ["--file", "--model-dir", "--force"] {
        assert!(help.contains(flag), "pull --help does not list '{flag}'");
    }
    assert!(help.contains("Hugging Face"));
}

#[test]
fn pull_is_listed_in_top_level_help() {
    let out = falcon().arg("--help").output().unwrap();
    assert!(out.status.success(), "falcon --help failed");
    let help = String::from_utf8(out.stdout).expect("falcon help is UTF-8");
    assert!(help.contains("pull"));
}

#[test]
fn pull_without_a_model_is_an_error() {
    let out = falcon().arg("pull").output().unwrap();
    assert!(
        !out.status.success(),
        "falcon pull with no model should fail"
    );
}

#[test]
fn pull_records_the_source_in_the_registry() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    // Stub Hugging Face: one GGUF body for the resolve URL.
    let mut body = b"GGUF".to_vec();
    body.extend_from_slice(&[0u8; 1024]);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let served = body.clone();
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                served.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&served);
        }
    });
    let (mut cmd, home) = common::falcon_with_home();
    let out = cmd
        .env("FALCON_HF_BASE_URL", format!("http://{addr}"))
        .args(["pull", "owner/repo/model.gguf"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pull failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("source: owner/repo/model.gguf"), "{text}");
    let registry = home.join(".local/share/falcon/registry.toml");
    let saved = std::fs::read_to_string(&registry).unwrap();
    assert!(
        saved.contains(r#"source = "owner/repo/model.gguf""#),
        "registry:\n{saved}"
    );
}
