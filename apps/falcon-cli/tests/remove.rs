//! `falcon rm` / `falcon models remove` against the built binary.
//! Every run gets a temp HOME, so the data dir (and therefore the
//! registry and the model dir) is a scratch dir: the real registry
//! is never touched. The full flow needs a GGUF file; set
//! FALCON_TEST_MODEL, or let it fall back to the mmproj test file
//! under the real HOME. Help and unknown-name checks need no model
//! file and run by default.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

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
