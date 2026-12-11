//! `falcon mcp` against a fake MCP server. The fake server is a
//! small Python script (python3 exists on this VM) that reads
//! JSON-RPC lines on stdin and answers `initialize` and
//! `tools/list`. The registry lives under a throwaway HOME so the
//! real `~/.local/share/falcon` is never touched.

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const FAKE_SERVER: &str = r#"import sys, json
for line in sys.stdin:
    try:
        req = json.loads(line)
    except Exception:
        continue
    method = req.get("method")
    rid = req.get("id")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "serverInfo": {"name": "fake-mcp", "version": "0.1.0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "echo", "description": "Echoes the input back"},
            {"name": "add", "description": "Adds two numbers"}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

struct Home {
    dir: PathBuf,
    script: PathBuf,
}

impl Home {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("falcon-mcp-cli-test-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake_mcp.py");
        fs::write(&script, FAKE_SERVER).unwrap();
        Self { dir, script }
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn falcon(home: &Home) -> Command {
    // Isolated by default; this HOME override is the test's own.
    let mut cmd = common::falcon();
    cmd.env("HOME", &home.dir);
    cmd
}

fn run_ok(home: &Home, args: &[&str]) -> String {
    let out = falcon(home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    assert!(
        out.status.success(),
        "falcon {args:?} exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("falcon output is UTF-8")
}

fn run_fail(home: &Home, args: &[&str]) -> String {
    let out = falcon(home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    assert!(
        !out.status.success(),
        "falcon {args:?} unexpectedly succeeded: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8(out.stderr).expect("falcon stderr is UTF-8")
}

#[test]
fn mcp_help_lists_the_subcommands() {
    let home = Home::new();
    let out = run_ok(&home, &["mcp", "--help"]);
    for sub in [
        "list", "add", "remove", "enable", "disable", "ping", "tools",
    ] {
        assert!(out.contains(sub), "mcp --help does not list '{sub}'");
    }
}

#[test]
fn mcp_register_ping_tools_remove_round_trip() {
    let home = Home::new();
    let script = home.script.to_string_lossy().to_string();

    let out = run_ok(&home, &["mcp", "list"]);
    assert!(out.contains("no MCP servers registered"));

    let out = run_ok(
        &home,
        &[
            "mcp",
            "add",
            "fake",
            "--command",
            "python3",
            "--env",
            "FALCON_MCP_TEST=1",
            "--args",
            "-u",
            &script,
        ],
    );
    assert!(out.contains("added MCP server 'fake'"));

    // The env pair landed in the registry file (it must sit
    // before --args, which consumes the rest of the line).
    let registry_text = fs::read_to_string(
        home.dir
            .join(".local")
            .join("share")
            .join("falcon")
            .join("mcp_servers.json"),
    )
    .unwrap();
    assert!(registry_text.contains("FALCON_MCP_TEST"));

    // A duplicate name is refused.
    let err = run_fail(
        &home,
        &[
            "mcp",
            "add",
            "fake",
            "--command",
            "python3",
            "--args",
            "-u",
            &script,
        ],
    );
    assert!(err.contains("already registered"), "stderr was: {err}");

    let out = run_ok(&home, &["mcp", "list"]);
    assert!(out.contains("fake"));
    assert!(out.contains("python3"));
    assert!(out.contains("enabled"));
    assert!(out.contains("stdio"));

    let out = run_ok(&home, &["mcp", "ping", "fake"]);
    assert!(
        out.contains("ok: fake-mcp (version 0.1.0)"),
        "stdout was: {out}"
    );

    let out = run_ok(&home, &["mcp", "tools", "fake"]);
    assert!(
        out.contains("echo - Echoes the input back"),
        "stdout was: {out}"
    );
    assert!(out.contains("add - Adds two numbers"), "stdout was: {out}");

    let out = run_ok(&home, &["mcp", "tools", "fake", "--json"]);
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("tools --json is valid JSON");
    assert_eq!(parsed.as_array().map(|a| a.len()), Some(2));

    // Disabled servers are skipped by ping and tools.
    let out = run_ok(&home, &["mcp", "disable", "fake"]);
    assert!(out.contains("disabled MCP server 'fake'"));
    let err = run_fail(&home, &["mcp", "ping", "fake"]);
    assert!(err.contains("disabled"), "stderr was: {err}");
    let err = run_fail(&home, &["mcp", "tools", "fake"]);
    assert!(err.contains("disabled"), "stderr was: {err}");

    let out = run_ok(&home, &["mcp", "enable", "fake"]);
    assert!(out.contains("enabled MCP server 'fake'"));
    let out = run_ok(&home, &["mcp", "ping", "fake"]);
    assert!(out.contains("ok: fake-mcp"));

    let out = run_ok(&home, &["mcp", "remove", "fake"]);
    assert!(out.contains("removed MCP server 'fake'"));
    let out = run_ok(&home, &["mcp", "list"]);
    assert!(out.contains("no MCP servers registered"));

    // Unknown names fail cleanly.
    let err = run_fail(&home, &["mcp", "ping", "fake"]);
    assert!(err.contains("unknown MCP server"), "stderr was: {err}");
    let err = run_fail(&home, &["mcp", "remove", "fake"]);
    assert!(err.contains("unknown MCP server"), "stderr was: {err}");
}

#[test]
fn mcp_add_rejects_bad_names_and_bad_env() {
    let home = Home::new();
    let err = run_fail(&home, &["mcp", "add", "Bad Name", "--command", "python3"]);
    assert!(err.contains("invalid MCP server name"), "stderr was: {err}");
    let err = run_fail(
        &home,
        &[
            "mcp",
            "add",
            "ok-name",
            "--command",
            "python3",
            "--env",
            "NOEQUALS",
        ],
    );
    assert!(err.contains("KEY=VALUE"), "stderr was: {err}");
}

#[test]
fn mcp_ping_reports_a_dead_server_as_fail() {
    let home = Home::new();
    run_ok(
        &home,
        &["mcp", "add", "dead", "--command", "/no/such/binary"],
    );
    let err = run_fail(&home, &["mcp", "ping", "dead"]);
    assert!(err.contains("failed"), "stderr was: {err}");
}
