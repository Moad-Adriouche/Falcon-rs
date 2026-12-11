//! `falcon project` commands and `falcon chat --project`. Runs
//! the built `falcon` binary with a temp HOME, so the data dir
//! (which the CLI resolves from HOME) never touches the real
//! `~/.local/share/falcon`. CRUD paths need no model; the one
//! real-model test at the bottom does a small generation with
//! the Qwen 0.5B model and checks the chat is filed under the
//! project.

mod common;

use common::falcon;

use serde_json::json;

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

fn seed_conversation(home: &tempfile::TempDir, id: &str, title: &str, project: Option<&str>) {
    let dir = data_dir(home).join("conversations");
    std::fs::create_dir_all(&dir).unwrap();
    let conv = json!({
        "id": id,
        "title": title,
        "model": "qwen",
        "project": project,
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

#[test]
fn top_level_help_lists_project_and_chat_help_lists_project_flag() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["--help"]);
    assert!(ok, "falcon --help failed");
    assert!(out.contains("project"));
    let (ok, out, _) = run(&home, &["chat", "--help"]);
    assert!(ok, "falcon chat --help failed");
    assert!(out.contains("--project"));
}

#[test]
fn project_help_pages_parse() {
    let home = temp_home();
    for args in [
        &["project", "--help"][..],
        &["project", "create", "--help"][..],
        &["project", "list", "--help"][..],
        &["project", "show", "--help"][..],
        &["project", "delete", "--help"][..],
    ] {
        let (ok, _, err) = run(&home, &args);
        assert!(ok, "falcon {args:?} failed: {err}");
    }
}

#[test]
fn list_is_empty_on_a_fresh_home() {
    let home = temp_home();
    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "project list failed");
    assert!(out.contains("no projects yet"));
}

#[test]
fn create_list_show_delete_round_trip() {
    let home = temp_home();

    let (ok, out, _) = run(&home, &["project", "create", "alpha", "--model", "qwen"]);
    assert!(ok, "project create failed");
    assert!(out.contains("created project 'alpha'"));
    assert!(out.contains("qwen"));

    // project.json on disk has the expected shape.
    let text = std::fs::read_to_string(
        data_dir(&home)
            .join("projects")
            .join("alpha")
            .join("project.json"),
    )
    .unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["name"], "alpha");
    assert_eq!(value["model"], "qwen");
    assert!(value["created_unix"].is_number());

    // A second project without a model shows "-" for it.
    let (ok, out, _) = run(&home, &["project", "create", "beta"]);
    assert!(ok, "second create failed");
    assert!(out.contains("created project 'beta'"));
    assert!(out.contains("model:   -"));

    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "project list failed");
    assert!(out.contains("alpha"));
    assert!(out.contains("beta"));
    assert!(out.contains("qwen"));
    assert!(out.contains("0 conversations"));
    // Created date is UTC, today.
    let today = chrono_free_today();
    assert!(out.contains(&today), "list hides the created date: {out}");

    let (ok, out, _) = run(&home, &["project", "show", "alpha"]);
    assert!(ok, "project show failed");
    assert!(out.contains("project 'alpha'"));
    assert!(out.contains("qwen"));
    assert!(out.contains("no conversations in this project yet"));

    // Delete removes the directory.
    let (ok, out, _) = run(&home, &["project", "delete", "beta"]);
    assert!(ok, "project delete failed");
    assert!(out.contains("deleted project 'beta'"));
    assert!(out.contains("0 conversations removed"));
    assert!(!data_dir(&home).join("projects").join("beta").exists());
    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "list after delete failed");
    assert!(out.contains("alpha"));
    assert!(!out.contains("beta"));
}

/// Today's UTC date as `YYYY-MM-DD`, without a calendar crate:
/// days since epoch through the same civil-date algorithm the
/// CLI uses for `format_unix`.
fn chrono_free_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let days = secs / 86_400;
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}")
}

#[test]
fn duplicate_create_is_refused() {
    let home = temp_home();
    let (ok, _, _) = run(&home, &["project", "create", "alpha"]);
    assert!(ok, "first create failed");
    let (ok, _, err) = run(&home, &["project", "create", "alpha"]);
    assert!(!ok, "duplicate create should fail");
    assert!(err.contains("already exists"), "stderr was: {err}");
}

#[test]
fn invalid_names_are_refused() {
    let home = temp_home();
    for name in ["MyProject", "has space", "has.dot", "has/slash"] {
        let (ok, _, err) = run(&home, &["project", "create", name]);
        assert!(!ok, "create '{name}' should fail");
        assert!(err.contains("invalid project name"), "stderr was: {err}");
    }
    // Nothing was created for the bad names.
    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "list failed");
    assert!(out.contains("no projects yet"));
}

#[test]
fn unknown_project_is_an_error_for_show_and_delete() {
    let home = temp_home();
    for args in [["project", "show", "ghost"], ["project", "delete", "ghost"]] {
        let (ok, _, err) = run(&home, &args);
        assert!(!ok, "falcon {args:?} should fail");
        assert!(err.contains("unknown project 'ghost'"), "stderr was: {err}");
    }
}

#[test]
fn chat_with_unknown_project_fails_before_loading_a_model() {
    let home = temp_home();
    let (ok, _, err) = run(
        &home,
        &[
            "chat",
            "--model",
            &qwen_path(),
            "--project",
            "ghost",
            "--user",
            "hi",
        ],
    );
    assert!(!ok, "chat with an unknown project should fail");
    assert!(err.contains("unknown project 'ghost'"), "stderr was: {err}");
    assert!(
        err.contains("no projects exist yet"),
        "error does not say how to fix it: {err}"
    );
    assert!(
        !err.contains("loaded model"),
        "model loaded before the project check: {err}"
    );
}

#[test]
fn chat_with_unknown_project_lists_existing_projects() {
    let home = temp_home();
    let (ok, _, _) = run(&home, &["project", "create", "alpha"]);
    assert!(ok, "create failed");
    let (ok, _, err) = run(
        &home,
        &[
            "chat",
            "--model",
            &qwen_path(),
            "--project",
            "ghost",
            "--user",
            "hi",
        ],
    );
    assert!(!ok, "chat with an unknown project should fail");
    assert!(err.contains("unknown project 'ghost'"), "stderr was: {err}");
    assert!(err.contains("alpha"), "error does not list projects: {err}");
}

#[test]
fn project_show_lists_its_conversations_and_list_counts_them() {
    let home = temp_home();
    let (ok, _, _) = run(&home, &["project", "create", "alpha"]);
    assert!(ok, "create failed");
    let (ok, _, _) = run(&home, &["project", "create", "beta"]);
    assert!(ok, "create failed");
    seed_conversation(&home, "0123456789abcdef", "Alpha chat", Some("alpha"));
    seed_conversation(&home, "fedcba9876543210", "Other alpha chat", Some("alpha"));
    seed_conversation(&home, "aaaaaaaaaaaaaaaa", "Beta chat", Some("beta"));
    seed_conversation(&home, "bbbbbbbbbbbbbbbb", "No project chat", None);

    let (ok, out, _) = run(&home, &["project", "show", "alpha"]);
    assert!(ok, "show failed");
    assert!(out.contains("Alpha chat"));
    assert!(out.contains("Other alpha chat"));
    assert!(out.contains("0123456789abcdef"));
    assert!(!out.contains("Beta chat"));
    assert!(!out.contains("No project chat"));

    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "list failed");
    assert!(out.contains("2 conversations"), "list: {out}");
    assert!(out.contains("1 conversation"), "list: {out}");

    // The Wave 1 filter agrees with `project show`.
    let (ok, out, _) = run(&home, &["conversations", "list", "--project", "alpha"]);
    assert!(ok, "conversations list --project failed");
    assert!(out.contains("Alpha chat"));
    assert!(out.contains("Other alpha chat"));
    assert!(!out.contains("Beta chat"));
}

#[test]
fn project_delete_cascades_to_its_conversations() {
    let home = temp_home();
    let (ok, _, _) = run(&home, &["project", "create", "alpha"]);
    assert!(ok, "create failed");
    seed_conversation(&home, "0123456789abcdef", "Alpha chat", Some("alpha"));
    seed_conversation(&home, "fedcba9876543210", "Other alpha chat", Some("alpha"));
    seed_conversation(&home, "aaaaaaaaaaaaaaaa", "Beta chat", Some("beta"));
    seed_conversation(&home, "bbbbbbbbbbbbbbbb", "No project chat", None);

    let (ok, out, _) = run(&home, &["project", "delete", "alpha"]);
    assert!(ok, "delete failed");
    assert!(out.contains("deleted project 'alpha'"));
    assert!(out.contains("2 conversations removed"));

    let (ok, out, _) = run(&home, &["conversations", "list"]);
    assert!(ok, "list after delete failed");
    assert!(!out.contains("Alpha chat"));
    assert!(!out.contains("Other alpha chat"));
    assert!(out.contains("Beta chat"));
    assert!(out.contains("No project chat"));
    let (ok, out, _) = run(&home, &["conversations", "list", "--project", "alpha"]);
    assert!(ok, "list --project after delete failed");
    assert!(out.contains("no conversations saved yet"));
}

#[test]
fn chat_with_project_saves_under_the_project_with_the_real_model() {
    let home = temp_home();
    let (ok, _, _) = run(&home, &["project", "create", "alpha"]);
    assert!(ok, "create failed");

    let (ok, out, err) = run(
        &home,
        &[
            "chat",
            "--model",
            &qwen_path(),
            "--project",
            "alpha",
            "--user",
            "Say hi.",
            "--max-tokens",
            "16",
            "--temperature",
            "0",
        ],
    );
    assert!(ok, "chat --project failed: {err}");
    assert!(!out.trim().is_empty(), "chat printed nothing");
    assert!(
        out.contains("saved conversation"),
        "chat did not save: {out}"
    );

    // The conversation is filed under the project.
    let (ok, out, _) = run(&home, &["conversations", "list", "--project", "alpha"]);
    assert!(ok, "conversations list --project failed");
    assert!(
        out.contains("Say hi."),
        "saved chat missing from project: {out}"
    );
    let (ok, out, _) = run(&home, &["project", "show", "alpha"]);
    assert!(ok, "project show failed");
    assert!(
        out.contains("Say hi."),
        "saved chat missing from show: {out}"
    );
    let (ok, out, _) = run(&home, &["project", "list"]);
    assert!(ok, "project list failed");
    assert!(out.contains("1 conversation"), "list: {out}");

    // Deleting the project removes the saved chat.
    let (ok, _, _) = run(&home, &["project", "delete", "alpha"]);
    assert!(ok, "delete failed");
    let (ok, out, _) = run(&home, &["conversations", "list", "--project", "alpha"]);
    assert!(ok, "list --project after delete failed");
    assert!(out.contains("no conversations saved yet"));
}
