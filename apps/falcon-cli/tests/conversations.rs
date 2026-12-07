//! `falcon conversations` and `falcon activity`. Runs the built
//! `falcon` binary with a temp HOME, so the data dir (which the
//! CLI resolves from HOME, like the registry) never touches the
//! real `~/.local/share/falcon`. Conversations are seeded by
//! writing the store's JSON files directly; the real-model save
//! path (`chat --save`) is covered by the manual smoke run in
//! the integration note, not here.

use std::process::Command;

use serde_json::json;

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

/// A temp home directory, as the binary's HOME.
fn temp_home() -> tempfile::TempDir {
    tempfile::tempdir().unwrap()
}

fn run(home: &tempfile::TempDir, args: &[&str]) -> (bool, String, String) {
    let out = falcon()
        .env("HOME", home.path())
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    (
        out.status.success(),
        String::from_utf8(out.stdout).expect("falcon stdout is UTF-8"),
        String::from_utf8(out.stderr).expect("falcon stderr is UTF-8"),
    )
}

fn data_dir(home: &tempfile::TempDir) -> std::path::PathBuf {
    home.path().join(".local").join("share").join("falcon")
}

fn seed_conversation(home: &tempfile::TempDir, id: &str, title: &str, model: &str) {
    let dir = data_dir(home).join("conversations");
    std::fs::create_dir_all(&dir).unwrap();
    let conv = json!({
        "id": id,
        "title": title,
        "model": model,
        "project": null,
        "created_unix": 1700000000,
        "updated_unix": 1700000100,
        "starred": false,
        "tags": [],
        "messages": [
            {"role": "user", "content": "hello there"},
            {"role": "assistant", "content": "hi, how can I help?"},
        ],
    });
    std::fs::write(
        dir.join(format!("{id}.json")),
        serde_json::to_string_pretty(&conv).unwrap(),
    )
    .unwrap();
}

fn seed_run(home: &tempfile::TempDir, kind: &str, model: &str, generated: u32) {
    let dir = data_dir(home);
    std::fs::create_dir_all(&dir).unwrap();
    let record = json!({
        "id": "0123456789abcdef",
        "started_unix": 1700000000,
        "kind": kind,
        "model": model,
        "prompt_tokens": 12,
        "generated_tokens": generated,
        "tokens_per_sec": 25.5,
        "duration_ms": 400,
        "outcome": "completed",
        "error": null,
    });
    std::fs::write(
        dir.join("runs.jsonl"),
        format!("{}\n", serde_json::to_string(&record).unwrap()),
    )
    .unwrap();
}

#[test]
fn top_level_help_lists_conversations_and_activity() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["--help"]);
    assert!(ok, "falcon --help failed");
    assert!(out.contains("conversations"));
    assert!(out.contains("activity"));
}

#[test]
fn conversations_and_activity_help_pages_parse() {
    let home = temp_home();
    for args in [
        &["conversations", "--help"][..],
        &["conversations", "list", "--help"][..],
        &["conversations", "show", "--help"][..],
        &["conversations", "delete", "--help"][..],
        &["conversations", "star", "--help"][..],
        &["conversations", "unstar", "--help"][..],
        &["conversations", "export", "--help"][..],
        &["activity", "--help"][..],
    ] {
        let (ok, _, err) = run(&home, &args);
        assert!(ok, "falcon {args:?} failed: {err}");
    }
}

#[test]
fn chat_help_lists_save() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["chat", "--help"]);
    assert!(ok, "falcon chat --help failed");
    assert!(out.contains("--save"));
}

#[test]
fn list_is_empty_on_a_fresh_home() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["conversations", "list"]);
    assert!(ok, "conversations list failed");
    assert!(out.contains("no conversations saved yet"));
}

#[test]
fn activity_is_empty_on_a_fresh_home() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["activity"]);
    assert!(ok, "activity failed");
    assert!(out.contains("no runs recorded yet"));
}

#[test]
fn unknown_conversation_ids_are_errors() {
    let home = temp_home();
    for args in [
        ["conversations", "show", "0123456789abcdef"],
        ["conversations", "delete", "0123456789abcdef"],
        ["conversations", "star", "0123456789abcdef"],
        ["conversations", "export", "0123456789abcdef"],
    ] {
        let (ok, _, err) = run(&home, &args);
        assert!(!ok, "falcon {args:?} should fail");
        assert!(err.contains("no conversation"), "stderr was: {err}");
    }
}

#[test]
fn list_show_export_star_delete_round_trip() {
    let home = temp_home();
    seed_conversation(&home, "0123456789abcdef", "My chat", "qwen");
    seed_conversation(&home, "fedcba9876543210", "Other chat", "llama");

    let (ok, out, _) = run(&home, &["conversations", "list"]);
    assert!(ok, "list failed");
    assert!(out.contains("My chat"));
    assert!(out.contains("Other chat"));
    assert!(out.contains("0123456789abcdef"));

    // Filters narrow the list.
    let (ok, out, _) = run(&home, &["conversations", "list", "--model", "qwen"]);
    assert!(ok, "list --model failed");
    assert!(out.contains("My chat"));
    assert!(!out.contains("Other chat"));
    let (ok, out, _) = run(&home, &["conversations", "list", "--search", "other"]);
    assert!(ok, "list --search failed");
    assert!(out.contains("Other chat"));
    assert!(!out.contains("My chat"));

    // Show prints the transcript.
    let (ok, out, _) = run(&home, &["conversations", "show", "0123456789abcdef"]);
    assert!(ok, "show failed");
    assert!(out.contains("My chat"));
    assert!(out.contains("user:"));
    assert!(out.contains("hello there"));
    assert!(out.contains("assistant:"));
    assert!(out.contains("hi, how can I help?"));

    // Export defaults to JSON; markdown has the title and turns.
    let (ok, out, _) = run(&home, &["conversations", "export", "0123456789abcdef"]);
    assert!(ok, "export failed");
    let value: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value["title"], "My chat");
    assert_eq!(value["messages"].as_array().unwrap().len(), 2);
    let (ok, out, _) = run(
        &home,
        &[
            "conversations",
            "export",
            "0123456789abcdef",
            "--format",
            "markdown",
        ],
    );
    assert!(ok, "export markdown failed");
    assert!(out.starts_with("# My chat\n"));
    assert!(out.contains("## user\n\nhello there"));

    // Star shows up in the list.
    let (ok, out, _) = run(&home, &["conversations", "star", "0123456789abcdef"]);
    assert!(ok, "star failed");
    assert!(out.contains("starred conversation 'My chat'"));
    let (ok, out, _) = run(&home, &["conversations", "list"]);
    assert!(ok, "list after star failed");
    assert!(out.contains("My chat *"));

    // Delete removes only that conversation.
    let (ok, out, _) = run(&home, &["conversations", "delete", "0123456789abcdef"]);
    assert!(ok, "delete failed");
    assert!(out.contains("deleted conversation 'My chat'"));
    let (ok, out, _) = run(&home, &["conversations", "list"]);
    assert!(ok, "list after delete failed");
    assert!(!out.contains("My chat"));
    assert!(out.contains("Other chat"));
}

#[test]
fn activity_lists_seeded_runs() {
    let home = temp_home();
    seed_run(&home, "chat", "qwen", 42);
    let (ok, out, _) = run(&home, &["activity"]);
    assert!(ok, "activity failed");
    assert!(out.contains("chat"));
    assert!(out.contains("qwen"));
    assert!(out.contains("42"));
    assert!(out.contains("completed"));
    assert!(out.contains("12/42"));
    assert!(out.contains("25.5 tok/s"));
    // The timestamp is UTC, 2023-11-14 from the seeded epoch.
    assert!(out.contains("2023-11-14"));
    let (ok, out, _) = run(&home, &["activity", "--limit", "1"]);
    assert!(ok, "activity --limit failed");
    assert!(out.contains("qwen"));
}
