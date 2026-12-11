//! Sampling flags and prompt-from-file/stdin (Wave 1). The
//! parse and validation checks need no model; the generation
//! checks run the real Qwen model when it is present (path in
//! `FALCON_TEST_MODEL`, else the default model dir) and skip
//! with a notice when it is not.

mod common;

use common::falcon;

use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;

fn test_model() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FALCON_TEST_MODEL") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
        return None;
    }
    let home = std::env::var("HOME").ok()?;
    let path =
        PathBuf::from(home).join(".local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    path.exists().then_some(path)
}

fn help_output(args: &[&str]) -> String {
    let out = falcon()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    assert!(
        out.status.success(),
        "falcon {args:?} exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("falcon help is UTF-8")
}

#[test]
fn run_help_lists_sampling_flags_and_prompt_file() {
    let help = help_output(&["run", "--help"]);
    for flag in [
        "--seed",
        "--min-p",
        "--threads",
        "--flash-attn",
        "--prompt-file",
    ] {
        assert!(help.contains(flag), "run --help does not list '{flag}'");
    }
}

#[test]
fn chat_help_lists_sampling_flags_and_user_file() {
    let help = help_output(&["chat", "--help"]);
    for flag in [
        "--seed",
        "--min-p",
        "--threads",
        "--flash-attn",
        "--user-file",
    ] {
        assert!(help.contains(flag), "chat --help does not list '{flag}'");
    }
}

fn run_fails_with(args: &[&str], needle: &str) {
    let out = falcon()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    assert!(
        !out.status.success(),
        "falcon {args:?} should fail, but succeeded"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(needle),
        "falcon {args:?} stderr does not mention '{needle}': {stderr}"
    );
}

#[test]
fn min_p_out_of_range_is_rejected() {
    run_fails_with(
        &[
            "run", "--model", "x.gguf", "--prompt", "hi", "--min-p", "1.5",
        ],
        "min-p 1.5 is out of range (0.0-1.0)",
    );
    run_fails_with(
        &["run", "--model", "x.gguf", "--prompt", "hi", "--min-p=-0.1"],
        "min-p -0.1 is out of range (0.0-1.0)",
    );
}

#[test]
fn threads_zero_is_rejected() {
    run_fails_with(
        &[
            "run",
            "--model",
            "x.gguf",
            "--prompt",
            "hi",
            "--threads",
            "0",
        ],
        "threads must be at least 1",
    );
}

#[test]
fn prompt_and_prompt_file_conflict() {
    run_fails_with(
        &[
            "run",
            "--model",
            "x.gguf",
            "--prompt",
            "hi",
            "--prompt-file",
            "p.txt",
        ],
        "cannot be used with",
    );
}

#[test]
fn neither_prompt_nor_prompt_file_is_an_error() {
    run_fails_with(
        &["run", "--model", "x.gguf"],
        "provide --prompt or --prompt-file",
    );
}

#[test]
fn missing_prompt_file_fails_before_any_model_load() {
    // The model path does not exist either: a prompt-file error
    // proves the file was read before the model was touched.
    run_fails_with(
        &[
            "run",
            "--model",
            "/no/such/model.gguf",
            "--prompt-file",
            "/no/such/prompt.txt",
        ],
        "prompt file '/no/such/prompt.txt' not found (--prompt-file)",
    );
}

#[test]
fn invalid_utf8_prompt_file_fails_with_a_clear_message() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.txt");
    std::fs::write(&path, [0xff, 0xfe, 0x41]).unwrap();
    run_fails_with(
        &[
            "run",
            "--model",
            "/no/such/model.gguf",
            "--prompt-file",
            path.to_str().unwrap(),
        ],
        "is not valid UTF-8 (--prompt-file)",
    );
}

#[test]
fn missing_user_file_fails_before_any_model_load() {
    run_fails_with(
        &[
            "chat",
            "--model",
            "/no/such/model.gguf",
            "--user-file",
            "/no/such/user.txt",
        ],
        "prompt file '/no/such/user.txt' not found (--user-file)",
    );
}

/// Run the real model once and return stdout. Skips (passes with
/// a notice) when the test model is absent. The spawn goes
/// through the shared helper, so HOME is a throwaway dir and
/// the run record lands there, never in the live history.
fn generate(args: &[String], stdin_text: Option<&str>) -> Option<String> {
    let model = test_model()?;
    let (mut cmd, home) = common::falcon_with_home();
    cmd.arg("run")
        .arg("--model")
        .arg(&model)
        .arg("--max-tokens")
        .arg("8")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if stdin_text.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run falcon: {e}"));
    if let Some(text) = stdin_text {
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "falcon run {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Guard: the run record must be under the throwaway HOME.
    // This is the check that keeps test runs out of the live
    // runs.jsonl.
    let runs = home.join(".local/share/falcon/runs.jsonl");
    assert!(
        runs.exists(),
        "run history did not land under the throwaway HOME: {}",
        runs.display()
    );
    Some(String::from_utf8(out.stdout).expect("falcon output is UTF-8"))
}

#[test]
fn prompt_file_runs_the_real_model() {
    let Some(model) = test_model() else {
        eprintln!("notice: test model absent, skipping prompt-file run");
        return;
    };
    let _ = model;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prompt.txt");
    std::fs::write(&path, "Say the word apple.").unwrap();
    let out = generate(
        &[
            "--prompt-file".to_string(),
            path.to_str().unwrap().to_string(),
            "--seed".to_string(),
            "42".to_string(),
        ],
        None,
    );
    assert!(out.is_some_and(|t| !t.trim().is_empty()));
}

#[test]
fn prompt_file_dash_reads_stdin() {
    let Some(model) = test_model() else {
        eprintln!("notice: test model absent, skipping stdin run");
        return;
    };
    let _ = model;
    let out = generate(
        &[
            "--prompt-file".to_string(),
            "-".to_string(),
            "--seed".to_string(),
            "42".to_string(),
        ],
        Some("Say the word apple."),
    );
    assert!(out.is_some_and(|t| !t.trim().is_empty()));
}

#[test]
fn same_seed_repeats_the_same_output() {
    let Some(model) = test_model() else {
        eprintln!("notice: test model absent, skipping seed repeatability");
        return;
    };
    let _ = model;
    let args = [
        "--prompt".to_string(),
        "Say the word apple.".to_string(),
        "--seed".to_string(),
        "42".to_string(),
    ];
    let first = generate(&args, None).unwrap();
    let second = generate(&args, None).unwrap();
    assert!(
        !first.trim().is_empty(),
        "seed run produced no output at all"
    );
    assert_eq!(
        first, second,
        "same seed gave different output:\nfirst: {first}\nsecond: {second}"
    );
}

#[test]
fn threads_two_runs_the_real_model() {
    let Some(model) = test_model() else {
        eprintln!("notice: test model absent, skipping threads run");
        return;
    };
    let _ = model;
    let out = generate(
        &[
            "--prompt".to_string(),
            "Say the word apple.".to_string(),
            "--seed".to_string(),
            "42".to_string(),
            "--threads".to_string(),
            "2".to_string(),
        ],
        None,
    );
    assert!(out.is_some_and(|t| !t.trim().is_empty()));
}

#[test]
fn flash_attn_runs_the_real_model() {
    let Some(model) = test_model() else {
        eprintln!("notice: test model absent, skipping flash-attn run");
        return;
    };
    let _ = model;
    let out = generate(
        &[
            "--prompt".to_string(),
            "Say the word apple.".to_string(),
            "--seed".to_string(),
            "42".to_string(),
            "--flash-attn".to_string(),
        ],
        None,
    );
    assert!(out.is_some_and(|t| !t.trim().is_empty()));
}
