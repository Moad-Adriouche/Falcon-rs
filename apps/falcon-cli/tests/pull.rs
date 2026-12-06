//! `falcon pull` parses (D-16). Runs the built `falcon` binary
//! with `--help` only, so nothing downloads or touches the
//! registry. The download itself is tested in falcon-models
//! against a local mock server.

use std::process::Command;

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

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
