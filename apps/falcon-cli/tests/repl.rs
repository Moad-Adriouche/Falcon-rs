//! `falcon repl` end to end. Runs the built `falcon` binary with
//! a temp HOME, so the data dir never touches the real
//! `~/.local/share/falcon`. The real-model tests drive the REPL
//! with piped stdin against the Qwen model; they skip when the
//! model file is not there.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use tempfile::TempDir;

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

/// The Qwen model for the real-model tests. `FALCON_TEST_MODEL`
/// overrides it; otherwise the usual model-dir location under
/// the test process's own HOME.
fn test_model() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FALCON_TEST_MODEL") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
        return None;
    }
    let path = PathBuf::from(std::env::var("HOME").unwrap())
        .join(".local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    if path.exists() { Some(path) } else { None }
}

fn temp_home() -> TempDir {
    tempfile::tempdir().unwrap()
}

/// Run falcon with piped stdin, a temp HOME, stdout piped and
/// stderr discarded: the llama.cpp backend logs ~200KB to
/// stderr, which would fill a piped buffer and stall the child.
/// A stalled load or generation fails the test after 180s
/// instead of hanging the suite.
fn run_repl(home: &Path, args: &[&str], input: &str) -> Output {
    let mut child = falcon()
        .env("HOME", home)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        match child.try_wait().unwrap() {
            Some(_) => break,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    panic!("falcon {args:?} did not finish within 180s");
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    child.wait_with_output().unwrap()
}

/// Run falcon with no stdin and capture stdout and stderr. Only
/// for fast paths that fail before a model loads.
fn run_fast(home: &Path, args: &[&str]) -> (bool, String, String) {
    let out = falcon()
        .env("HOME", home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    (
        out.status.success(),
        String::from_utf8(out.stdout).expect("falcon stdout is UTF-8"),
        String::from_utf8(out.stderr).expect("falcon stderr is UTF-8"),
    )
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("falcon stdout is UTF-8")
}

fn repl_args(model: &Path) -> Vec<String> {
    vec![
        "repl".to_string(),
        "--model".to_string(),
        model.display().to_string(),
        "--max-tokens".to_string(),
        "32".to_string(),
        "--temperature".to_string(),
        "0".to_string(),
    ]
}

#[test]
fn repl_replies_and_exits_zero() {
    let Some(model) = test_model() else {
        eprintln!("skipping repl test: Qwen model not found");
        return;
    };
    let home = temp_home();
    let args = repl_args(&model);
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_repl(home.path(), &arg_refs, "Say hi.\n/help\n/quit\n");
    assert!(out.status.success(), "repl exits 0");
    let text = stdout(&out);
    assert!(text.contains("FALCON.rs repl"), "banner printed:\n{text}");
    assert!(text.contains("commands:"), "help lists commands:\n{text}");
    // Greedy Qwen reply to "Say hi.", streamed to stdout.
    assert!(
        text.contains("Hello! How can I assist you today?"),
        "reply streamed:\n{text}"
    );
}

#[test]
fn repl_save_persists_the_session() {
    let Some(model) = test_model() else {
        eprintln!("skipping repl test: Qwen model not found");
        return;
    };
    let home = temp_home();
    let mut args = repl_args(&model);
    args.push("--save".to_string());
    args.push("test repl".to_string());
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_repl(
        home.path(),
        &arg_refs,
        "My name is Karim.\nWhat is my name?\n/quit\n",
    );
    assert!(out.status.success(), "repl exits 0");
    let text = stdout(&out);
    assert!(
        text.contains("saved conversation 'test repl'"),
        "save reported:\n{text}"
    );
    // The second reply is coherent with the first turn.
    assert!(
        text.contains("Karim"),
        "second reply keeps context:\n{text}"
    );
    let (ok, list, _) = run_fast(home.path(), &["conversations", "list"]);
    assert!(ok, "conversations list runs");
    assert!(list.contains("test repl"), "saved title listed:\n{list}");
    assert!(list.contains("4 messages"), "both turns stored:\n{list}");
    let id = list
        .lines()
        .find(|line| line.contains("test repl"))
        .and_then(|line| line.split_whitespace().next())
        .expect("list line holds the id")
        .to_string();
    let (ok, shown, _) = run_fast(home.path(), &["conversations", "show", &id]);
    assert!(ok, "conversations show runs");
    assert!(
        shown.contains("My name is Karim."),
        "first turn kept:\n{shown}"
    );
    assert!(
        shown.contains("What is my name?"),
        "second turn kept:\n{shown}"
    );
}

#[test]
fn repl_unknown_project_fails_before_loading() {
    let home = temp_home();
    let (ok, _, err) = run_fast(
        home.path(),
        &["repl", "--model", "qwen.gguf", "--project", "nope"],
    );
    assert!(!ok, "unknown project fails");
    assert!(
        err.contains("unknown project 'nope'"),
        "clear error:\n{err}"
    );
}

#[test]
fn repl_missing_model_fails() {
    let home = temp_home();
    let (ok, _, err) = run_fast(home.path(), &["repl", "--model", "/no/such/model.gguf"]);
    assert!(!ok, "missing model fails");
    assert!(!err.is_empty(), "an error is reported");
}
