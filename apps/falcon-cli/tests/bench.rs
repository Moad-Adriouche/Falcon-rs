//! `falcon bench` parses and fails cleanly. The timed runs
//! themselves are covered by the unit tests in `bench.rs` (mock
//! backend) and by a real-model smoke run; no test here loads a
//! model.

use std::process::Command;

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

fn run_output(args: &[&str]) -> std::process::Output {
    falcon()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"))
}

#[test]
fn bench_help_page_parses() {
    let out = run_output(&["bench", "--help"]);
    assert!(out.status.success(), "bench --help failed");
    let help = String::from_utf8(out.stdout).expect("help is UTF-8");
    for flag in [
        "--model",
        "--prompt",
        "--prompt-file",
        "--context",
        "--max-tokens",
        "--repetitions",
        "--warmup",
        "--no-warmup",
        "--gpu-layers",
        "--json",
        "--output",
    ] {
        assert!(help.contains(flag), "bench --help does not list '{flag}'");
    }
}

#[test]
fn top_level_help_lists_bench() {
    let out = run_output(&["--help"]);
    assert!(out.status.success(), "--help failed");
    let help = String::from_utf8(out.stdout).expect("help is UTF-8");
    assert!(help.contains("bench"));
}

#[test]
fn bench_with_missing_model_fails_cleanly() {
    let out = run_output(&[
        "bench",
        "--model",
        "/no/such/model.gguf",
        "--repetitions",
        "1",
        "--no-warmup",
    ]);
    assert!(!out.status.success(), "bench with a missing model passed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("error:"),
        "bench failure printed no error: {stderr}"
    );
}

#[test]
fn bench_rejects_prompt_and_prompt_file_together() {
    let out = run_output(&[
        "bench",
        "--model",
        "/no/such/model.gguf",
        "--prompt",
        "hi",
        "--prompt-file",
        "-",
    ]);
    assert!(!out.status.success(), "conflicting prompt flags passed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot be used with") || stderr.contains("conflict"),
        "expected a clap conflict error, got: {stderr}"
    );
}

#[test]
fn bench_rejects_output_without_json() {
    let out = run_output(&[
        "bench",
        "--model",
        "/no/such/model.gguf",
        "--output",
        "/tmp/bench.json",
    ]);
    assert!(!out.status.success(), "--output without --json passed");
}

#[test]
fn bench_rejects_zero_repetitions() {
    let out = run_output(&[
        "bench",
        "--model",
        "/no/such/model.gguf",
        "--repetitions",
        "0",
    ]);
    assert!(!out.status.success(), "--repetitions 0 passed");
}

#[test]
fn bench_rejects_warmup_and_no_warmup_together() {
    let out = run_output(&[
        "bench",
        "--model",
        "/no/such/model.gguf",
        "--warmup",
        "--no-warmup",
    ]);
    assert!(!out.status.success(), "--warmup with --no-warmup passed");
}
