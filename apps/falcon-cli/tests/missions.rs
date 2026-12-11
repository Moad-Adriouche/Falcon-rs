//! Mission commands (config `[missions.<name>]`). Help and
//! list/show/error paths run the built `falcon` binary without
//! loading a model; the run tests do one small real generation
//! with the Qwen 0.5B model.

mod common;

use common::falcon;

fn qwen_path() -> String {
    // Read-only model lookup: FALCON_TEST_MODEL wins, so the test
    // process can run under a throwaway HOME. The spawned falcon
    // always gets its own scratch HOME from common::falcon.
    if let Ok(path) = std::env::var("FALCON_TEST_MODEL") {
        return path;
    }
    let home = std::env::var("HOME").expect("HOME is set");
    format!("{home}/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
}

/// A temp config file defining one mission (`code`) pointing at
/// the real Qwen model. Returns the path; the caller removes it.
/// The name is unique per call, so tests running in parallel do
/// not share (and delete) one another's file.
fn write_mission_config() -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "falcon-mission-test-{}-{}.toml",
        std::process::id(),
        n
    ));
    let contents = format!(
        "[missions.code]\nmodel = \"{}\"\nsystem = \"You answer in one short sentence.\"\ncontext = 2048\ntemperature = 0.0\ntop_p = 0.9\nmax_tokens = 16\n",
        qwen_path()
    );
    std::fs::write(&path, contents).expect("write temp mission config");
    path
}

fn run_falcon(args: &[&str]) -> std::process::Output {
    falcon()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"))
}

fn help_output(args: &[&str]) -> String {
    let out = run_falcon(args);
    assert!(
        out.status.success(),
        "falcon {args:?} exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("falcon help is UTF-8")
}

#[test]
fn mission_help_pages_parse() {
    for args in [
        &["mission", "--help"][..],
        &["mission", "list", "--help"][..],
        &["mission", "show", "--help"][..],
        &["mission", "run", "--help"][..],
    ] {
        help_output(&args);
    }
    let help = help_output(&["--help"]);
    assert!(help.contains("mission"));
    let chat_help = help_output(&["chat", "--help"]);
    assert!(chat_help.contains("--mission"));
}

#[test]
fn mission_list_and_show_print_the_mission() {
    let config = write_mission_config();
    let config_arg = format!("--config={}", config.display());
    let out = run_falcon(&[&config_arg, "mission", "list"]);
    assert!(
        out.status.success(),
        "mission list failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("list output is UTF-8");
    assert!(
        text.contains("code"),
        "list does not name the mission: {text}"
    );
    assert!(
        text.contains("qwen2.5-0.5b-instruct-q4_k_m.gguf"),
        "list does not show the model: {text}"
    );
    assert!(
        text.contains("system: yes"),
        "list does not flag the system prompt: {text}"
    );

    let out = run_falcon(&[&config_arg, "mission", "show", "code"]);
    assert!(
        out.status.success(),
        "mission show failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("show output is UTF-8");
    assert!(
        text.contains("You answer in one short sentence."),
        "show hides the system prompt: {text}"
    );
    assert!(text.contains("2048"), "show hides the context: {text}");
    assert!(text.contains("16"), "show hides max-tokens: {text}");
    std::fs::remove_file(&config).ok();
}

#[test]
fn mission_list_with_no_missions_says_so() {
    let path =
        std::env::temp_dir().join(format!("falcon-mission-empty-{}.toml", std::process::id()));
    std::fs::write(&path, "[api]\nport = 9090\n").unwrap();
    let config_arg = format!("--config={}", path.display());
    let out = run_falcon(&[&config_arg, "mission", "list"]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("no missions configured"),
        "empty list: {text}"
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn unknown_mission_error_lists_configured_missions() {
    let config = write_mission_config();
    let config_arg = format!("--config={}", config.display());
    let out = run_falcon(&[&config_arg, "mission", "show", "nope"]);
    assert!(!out.status.success(), "unknown mission should fail");
    let err = String::from_utf8(out.stderr).expect("stderr is UTF-8");
    assert!(err.contains("unknown mission 'nope'"), "error: {err}");
    assert!(err.contains("code"), "error does not list missions: {err}");
    std::fs::remove_file(&config).ok();
}

#[test]
fn chat_mission_conflicts_with_model_and_system() {
    let config = write_mission_config();
    let config_arg = format!("--config={}", config.display());
    let qwen = qwen_path();
    let out = run_falcon(&[
        &config_arg,
        "chat",
        "--mission",
        "code",
        "--model",
        &qwen,
        "--user",
        "hi",
    ]);
    assert!(!out.status.success(), "conflicting flags should fail");
    let err = String::from_utf8(out.stderr).expect("stderr is UTF-8");
    assert!(err.contains("cannot combine --mission"), "error: {err}");

    let out = run_falcon(&[
        &config_arg,
        "chat",
        "--mission",
        "code",
        "--system",
        "other",
        "--user",
        "hi",
    ]);
    assert!(!out.status.success(), "conflicting system should fail");
    let err = String::from_utf8(out.stderr).expect("stderr is UTF-8");
    assert!(err.contains("cannot combine --mission"), "error: {err}");
    std::fs::remove_file(&config).ok();
}

#[test]
fn chat_without_model_or_mission_is_an_error() {
    let out = run_falcon(&["chat", "--user", "hi"]);
    assert!(!out.status.success(), "chat with no model should fail");
    let err = String::from_utf8(out.stderr).expect("stderr is UTF-8");
    assert!(err.contains("--model"), "error: {err}");
}

#[test]
fn mission_run_generates_with_the_real_model() {
    let config = write_mission_config();
    let config_arg = format!("--config={}", config.display());
    let out = run_falcon(&[&config_arg, "mission", "run", "code", "--user", "Say hi."]);
    assert!(
        out.status.success(),
        "mission run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("run output is UTF-8");
    assert!(!text.trim().is_empty(), "mission run printed nothing");
    std::fs::remove_file(&config).ok();
}

#[test]
fn chat_with_mission_generates_with_the_real_model() {
    let config = write_mission_config();
    let config_arg = format!("--config={}", config.display());
    let out = run_falcon(&[
        &config_arg,
        "chat",
        "--mission",
        "code",
        "--user",
        "Say hi.",
    ]);
    assert!(
        out.status.success(),
        "chat --mission failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("chat output is UTF-8");
    assert!(!text.trim().is_empty(), "chat --mission printed nothing");
    std::fs::remove_file(&config).ok();
}
