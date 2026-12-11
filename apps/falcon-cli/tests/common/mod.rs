//! Shared spawn helper for the CLI integration tests.
//!
//! Every spawned `falcon` gets a throwaway HOME (plus XDG dirs
//! under it), so the data dir, registry, config and run history
//! all land in scratch space. A test that forgets to isolate
//! itself once wrote 18 real runs into the live `runs.jsonl`;
//! routing every spawn through here makes that hard to repeat.
//! Tests that need a specific HOME set `.env("HOME", ...)` after
//! this, which overrides the throwaway one.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh scratch HOME for one spawned process. The directory
/// is left behind in the temp dir; it holds at most a registry
/// and a run-history line or two.
fn scratch_home() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let home =
        std::env::temp_dir().join(format!("falcon-cli-test-home-{}-{n}", std::process::id()));
    std::fs::create_dir_all(home.join(".local/share")).expect("create scratch HOME");
    std::fs::create_dir_all(home.join(".config")).expect("create scratch config dir");
    // Guard: the scratch HOME must never be the real one.
    if let Some(real) = std::env::var_os("HOME") {
        assert_ne!(
            home.as_os_str(),
            real.as_os_str(),
            "scratch HOME equals the real HOME"
        );
    }
    home
}

/// The built `falcon` binary, isolated under a throwaway HOME.
pub fn falcon() -> Command {
    falcon_with_home().0
}

/// Same as `falcon`, plus the scratch HOME path, for tests that
/// check where the run history landed.
pub fn falcon_with_home() -> (Command, PathBuf) {
    let home = scratch_home();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_falcon"));
    cmd.env("HOME", &home)
        .env("XDG_DATA_HOME", home.join(".local/share"))
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_CACHE_HOME", home.join(".cache"));
    (cmd, home)
}
