//! `falcon rm` / `falcon models remove` against the built binary.
//! Every run gets a temp HOME, so the data dir (and therefore the
//! registry and the model dir) is a scratch dir: the real registry
//! is never touched. The full flow needs a GGUF file; set
//! FALCON_TEST_MODEL, or let it fall back to the mmproj test file
//! under the real HOME. Help and unknown-name checks need no model
//! file and run by default.

mod common;

use common::falcon;

use std::path::{Path, PathBuf};
use std::process::Output;

fn run(home: &Path, args: &[&str]) -> Output {
    falcon()
        .env("HOME", home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"))
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("falcon stdout is UTF-8")
}

fn stderr(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).expect("falcon stderr is UTF-8")
}

/// Scratch HOME with an empty model dir under it. Removed by the
/// caller when the test is done.
fn temp_home(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("falcon-rm-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".local/share/falcon/models")).unwrap();
    dir
}

fn model_dir(home: &Path) -> PathBuf {
    home.join(".local/share/falcon/models")
}

/// The GGUF used for the full-flow test, or `None` when there is
/// no test model on this machine.
fn test_model_path() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FALCON_TEST_MODEL") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
        return None;
    }
    let home = std::env::var_os("HOME")?;
    let path = PathBuf::from(home)
        .join(".local/share/falcon/models")
        .join("mmproj-tinyopenjev-for-testing-Q8_0.gguf");
    path.exists().then_some(path)
}

#[test]
fn rm_appears_in_help() {
    let help = stdout(&run(&temp_home("help"), &["--help"]));
    assert!(help.contains("rm"), "--help does not list 'rm'");
    assert!(help.contains("models remove"));
    for args in [&["rm", "--help"][..], &["models", "remove", "--help"][..]] {
        let out = run(&temp_home("help"), args);
        assert!(out.status.success(), "falcon {args:?} failed");
    }
}

#[test]
fn rm_unknown_name_is_an_error() {
    let home = temp_home("unknown");
    for args in [&["rm", "nope"][..], &["models", "remove", "nope"][..]] {
        let out = run(&home, args);
        assert!(!out.status.success(), "falcon {args:?} should fail");
        assert!(
            stderr(&out).contains("unknown model 'nope'"),
            "falcon {args:?} stderr: {}",
            stderr(&out)
        );
    }
    let _ = std::fs::remove_dir_all(&home);
}

/// A stub server that answers every `GET /runtime` with the same
/// canned body, on a loopback port picked by the OS. The thread
/// runs until the test process exits; one request is all `rm`
/// makes. Returns the port to point the CLI config at.
fn stub_runtime_server(loaded_name: Option<&str>) -> u16 {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = match loaded_name {
        Some(name) => format!(
            r#"{{"loaded_model":{{"name":"{name}","backend":"llama-cpp","context_tokens":4096}}}}"#
        ),
        None => r#"{"loaded_model":null}"#.to_string(),
    };
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// Point the CLI at a server address by writing a config file
/// under the temp HOME. Only `[api]` is set; the rest defaults.
fn write_api_config(home: &Path, port: u16) {
    let dir = home.join(".config/falcon");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.toml"),
        format!("[api]\nhost = \"127.0.0.1\"\nport = {port}\n"),
    )
    .unwrap();
}

/// A port nothing listens on: bind, read the port, drop the
/// listener, so the next connect is refused.
fn closed_port() -> u16 {
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

/// A dummy model file in the temp model dir. Never the real
/// model: `rm` must refuse while the server holds it, and the
/// file must still be there afterwards.
fn dummy_model(home: &Path) -> PathBuf {
    let path = model_dir(home).join("dummy.gguf");
    std::fs::write(&path, b"GGUF").unwrap();
    path
}

#[test]
fn rm_refuses_a_model_the_server_holds() {
    let home = temp_home("held");
    let path = dummy_model(&home);
    let port = stub_runtime_server(Some("dummy"));
    write_api_config(&home, port);
    let out = run(&home, &["rm", "dummy"]);
    assert!(!out.status.success(), "rm should refuse a held model");
    let text = stderr(&out);
    assert!(text.contains("currently loaded"), "rm stderr: {text}");
    assert!(text.contains("Unload it first"), "rm stderr: {text}");
    assert!(path.exists(), "held model file was deleted");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn rm_proceeds_when_the_server_holds_another_model() {
    let home = temp_home("other");
    let path = dummy_model(&home);
    let port = stub_runtime_server(Some("other-model"));
    write_api_config(&home, port);
    let out = run(&home, &["rm", "dummy"]);
    assert!(out.status.success(), "rm failed: {}", stderr(&out));
    assert!(!path.exists(), "model file still on disk after rm");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn rm_proceeds_when_no_server_runs() {
    let home = temp_home("noserver");
    let path = dummy_model(&home);
    write_api_config(&home, closed_port());
    let out = run(&home, &["rm", "dummy"]);
    assert!(out.status.success(), "rm failed: {}", stderr(&out));
    assert!(!path.exists(), "model file still on disk after rm");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
#[ignore]
fn rm_real_model_removes_file_entry_and_listing() {
    let Some(source) = test_model_path() else {
        panic!("no test model: set FALCON_TEST_MODEL to a GGUF file");
    };
    let home = temp_home("real");
    let file_name = source.file_name().unwrap().to_string_lossy().into_owned();
    let name = file_name.strip_suffix(".gguf").unwrap().to_string();
    let path = model_dir(&home).join(&file_name);
    std::fs::copy(&source, &path).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(size > 0);

    // The copied file is discovered, so `list` shows it.
    let out = run(&home, &["list"]);
    assert!(out.status.success(), "falcon list failed: {}", stderr(&out));
    assert!(stdout(&out).contains(&name), "list does not show '{name}'");

    let out = run(&home, &["rm", &name]);
    assert!(out.status.success(), "falcon rm failed: {}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains(&format!("removed '{name}'")),
        "rm output: {text}"
    );
    assert!(
        text.contains("freed"),
        "rm output says nothing freed: {text}"
    );
    assert!(
        text.contains(&path.display().to_string()),
        "rm output: {text}"
    );
    assert!(!path.exists(), "model file still on disk after rm");

    // The registry the command saved no longer has the entry.
    let registry = home.join(".local/share/falcon/registry.toml");
    let saved = std::fs::read_to_string(&registry).unwrap();
    assert!(!saved.contains(&name), "registry still has '{name}'");

    // And `list` no longer shows it.
    let out = run(&home, &["list"]);
    assert!(out.status.success(), "falcon list failed: {}", stderr(&out));
    assert!(!stdout(&out).contains(&name), "list still shows '{name}'");

    // A second rm is an unknown-name error.
    let out = run(&home, &["models", "remove", &name]);
    assert!(!out.status.success(), "second rm should fail");
    assert!(
        stderr(&out).contains("unknown model"),
        "second rm stderr: {}",
        stderr(&out)
    );

    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn unload_of_a_server_held_model_says_so() {
    let home = temp_home("unload-held");
    dummy_model(&home);
    let port = stub_runtime_server(Some("dummy"));
    write_api_config(&home, port);
    let out = run(&home, &["unload", "dummy"]);
    assert!(!out.status.success(), "unload should refuse");
    let text = stderr(&out);
    assert!(text.contains("running server holds it"), "stderr: {text}");
    assert!(text.contains("falcon remote unload"), "stderr: {text}");
    assert!(
        !text.contains("invalid lifecycle transition"),
        "state machine leaked: {text}"
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn unload_with_nothing_loaded_is_a_clear_message() {
    let home = temp_home("unload-none");
    dummy_model(&home);
    // No server: point the config at a closed port.
    write_api_config(&home, closed_port());
    let out = run(&home, &["unload", "dummy"]);
    assert!(!out.status.success(), "unload should fail");
    let text = stderr(&out);
    assert!(text.contains("is not loaded"), "stderr: {text}");
    assert!(text.contains("falcon load dummy"), "stderr: {text}");
    assert!(
        !text.contains("invalid lifecycle transition"),
        "state machine leaked: {text}"
    );
    let _ = std::fs::remove_dir_all(&home);
}
