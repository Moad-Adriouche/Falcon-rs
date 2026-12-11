// Auto backend lifecycle: detect, spawn, and stop `falcon serve`.
// The admin token lives in memory only, never on disk, and is
// never returned to the frontend (only a bool says it exists).
use crate::session;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8080;
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
const READY_TIMEOUT: Duration = Duration::from_secs(30);
const READY_POLL: Duration = Duration::from_millis(250);
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(60);
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);
const TOKEN_LINE_PREFIX: &str = "  admin token (generated for this run, printed once): ";

#[derive(Debug, Clone, Serialize)]
pub struct BackendStatus {
    pub running: bool,
    pub owned: bool,
    pub server_url: String,
    pub admin_token_present: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadLastResult {
    pub loaded: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Prefs {
    #[serde(default)]
    last_model: Option<String>,
    #[serde(default)]
    default_model: Option<String>,
}

#[derive(Debug, Clone)]
struct ApiConfig {
    host: String,
    port: u16,
    admin_token: Option<String>,
}

impl Default for ApiConfig {
    fn default() -> Self {
        ApiConfig {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            admin_token: None,
        }
    }
}

// One lock guards the child process, its token, and the loaded
// model name, so ensure/shutdown/load cannot race each other.
struct State {
    child: Option<Child>,
    spawned_token: Option<String>,
    last_loaded: Option<String>,
    stderr_tail: Vec<String>,
}

static STATE: Mutex<State> = Mutex::new(State {
    child: None,
    spawned_token: None,
    last_loaded: None,
    stderr_tail: Vec::new(),
});

fn config_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".config/falcon/config.toml"))
        .unwrap_or_else(|_| PathBuf::from(".config/falcon/config.toml"))
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    if value.len() >= 2 && value.starts_with('"') && value.ends_with('"') {
        value[1..value.len() - 1].to_string()
    } else if value.len() >= 2 && value.starts_with('\'') && value.ends_with('\'') {
        value[1..value.len() - 1].to_string()
    } else {
        value.to_string()
    }
}

// Tiny hand parser for the [api] section only. Any other section
// or key is ignored; a missing file means built-in defaults.
fn parse_api_config(text: &str) -> ApiConfig {
    let mut cfg = ApiConfig::default();
    let mut in_api = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_api = line == "[api]";
            continue;
        }
        if !in_api {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.split('#').next().unwrap_or("").trim();
        match key.trim() {
            "host" => {
                let host = unquote(value);
                if !host.is_empty() {
                    cfg.host = host;
                }
            }
            "port" => {
                if let Ok(port) = unquote(value).parse::<u16>() {
                    if port != 0 {
                        cfg.port = port;
                    }
                }
            }
            "admin_token" => {
                let token = unquote(value);
                if !token.is_empty() {
                    cfg.admin_token = Some(token);
                }
            }
            _ => {}
        }
    }
    cfg
}

fn read_api_config() -> ApiConfig {
    let path = config_path();
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_api_config(&text),
        Err(_) => ApiConfig::default(),
    }
}

// The exact stderr line the server prints once at startup.
fn parse_spawned_token(line: &str) -> Option<String> {
    line.strip_prefix(TOKEN_LINE_PREFIX)
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn agent_with_timeout(timeout: Duration) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .build(),
    )
}

fn health_ok(url: &str) -> bool {
    let agent = agent_with_timeout(HEALTH_TIMEOUT);
    match agent.get(format!("{url}/health")).call() {
        Ok(mut resp) => {
            if resp.status() != 200 {
                return false;
            }
            match resp.body_mut().read_json::<serde_json::Value>() {
                Ok(body) => body.get("status").and_then(|s| s.as_str()) == Some("ok"),
                Err(_) => false,
            }
        }
        Err(_) => false,
    }
}

fn port_accepts_tcp(host: &str, port: u16) -> bool {
    use std::net::TcpStream;
    TcpStream::connect((host, port)).is_ok()
}

fn find_falcon_binary() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HOME") {
        let local = PathBuf::from(&home).join(".local/bin/falcon");
        if local.is_file() {
            return Some(local);
        }
        let built = PathBuf::from(&home).join("workspace/falcon/target/release/falcon");
        if built.is_file() {
            return Some(built);
        }
    }
    // Last resort: whatever `falcon` resolves to on PATH.
    Some(PathBuf::from("falcon"))
}

fn spawn_server(cfg: &ApiConfig) -> Result<(), String> {
    let binary = find_falcon_binary()
        .ok_or_else(|| "falcon binary not found (looked in ~/.local/bin, PATH, and ~/workspace/falcon/target/release)".to_string())?;
    let mut cmd = Command::new(&binary);
    cmd.arg("serve")
        .arg("--host")
        .arg(&cfg.host)
        .arg("--port")
        .arg(cfg.port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!(
                "falcon binary not found at {}: {e}",
                binary.display()
            ));
        }
        Err(e) => return Err(format!("failed to start falcon serve: {e}")),
    };
    // Drain stderr on its own thread: capture the generated admin
    // token and keep the last lines for a useful spawn error.
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if let Some(token) = parse_spawned_token(&line) {
                    if let Ok(mut state) = STATE.lock() {
                        state.spawned_token = Some(token);
                    }
                }
                if let Ok(mut state) = STATE.lock() {
                    state.stderr_tail.push(line);
                    if state.stderr_tail.len() > 20 {
                        state.stderr_tail.remove(0);
                    }
                }
            }
        });
    }
    if let Ok(mut state) = STATE.lock() {
        state.child = Some(child);
        state.spawned_token = None;
        state.stderr_tail.clear();
    }
    Ok(())
}

fn child_alive() -> bool {
    let mut state = match STATE.lock() {
        Ok(state) => state,
        Err(_) => return false,
    };
    let Some(child) = state.child.as_mut() else {
        return false;
    };
    match child.try_wait() {
        Ok(None) => true,
        _ => false,
    }
}

fn take_child() -> Option<Child> {
    STATE.lock().ok().and_then(|mut s| s.child.take())
}

// Detect an already-running server, else spawn our own and wait
// for /health. Never claims success without a passing /health.
fn ensure_server() -> Result<bool, String> {
    let cfg = read_api_config();
    let url = format!("http://{}:{}", cfg.host, cfg.port);
    if child_alive() {
        if health_ok(&url) {
            return Ok(true);
        }
        // Our child is up but not answering yet: keep waiting below.
    } else if health_ok(&url) {
        // Somebody else runs the server; use it, never kill it.
        return Ok(false);
    } else {
        spawn_server(&cfg)?;
    }
    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        if health_ok(&url) {
            return Ok(true);
        }
        if !child_alive() {
            let tail = STATE
                .lock()
                .map(|s| s.stderr_tail.join("\n"))
                .unwrap_or_default();
            let detail = if tail.is_empty() {
                String::new()
            } else {
                format!(" Server output: {tail}")
            };
            return Err(format!(
                "falcon serve exited before becoming ready.{detail}"
            ));
        }
        if Instant::now() >= deadline {
            let _ = stop_owned_child();
            if port_accepts_tcp(&cfg.host, cfg.port) {
                return Err(format!(
                    "falcon serve did not answer /health within 30s and port {} still accepts connections: the port is probably held by a non-Falcon process",
                    cfg.port
                ));
            }
            return Err("falcon serve did not answer /health within 30s".to_string());
        }
        std::thread::sleep(READY_POLL);
    }
}

// SIGTERM, wait up to 5s, then SIGKILL. Only for a child we own.
fn stop_owned_child() -> Result<(), String> {
    let Some(mut child) = take_child() else {
        eprintln!("[falcon] shutdown: no owned server to stop");
        return Ok(());
    };
    let pid = child.id();
    eprintln!("[falcon] shutdown: stopping owned server (pid {pid})");
    // Plain `kill` keeps this std-only (no libc dep). SIGTERM
    // first so the server shuts down cleanly; SIGKILL only if
    // it is still alive after the wait.
    let _ = Command::new("kill")
        .arg("-TERM")
        .arg(pid.to_string())
        .output();
    let deadline = Instant::now() + SHUTDOWN_WAIT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return Ok(()),
            Ok(None) => {
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(format!("failed to wait for falcon serve: {e}")),
        }
    }
    child
        .kill()
        .map_err(|e| format!("failed to stop falcon serve: {e}"))?;
    let _ = child.wait();
    Ok(())
}

// Stop the owned server and clear the spawned token.
fn shutdown_owned() -> Result<(), String> {
    let result = stop_owned_child();
    if let Ok(mut state) = STATE.lock() {
        state.spawned_token = None;
        state.last_loaded = None;
    }
    result
}

// Stop only the server we own, without an unload round-trip first.
// Used by the SIGTERM handler: the server process dies with the
// GUI, so unloading first would only delay the exit.
pub fn stop_owned_server() {
    let _ = shutdown_owned();
}

// Forget a deleted model: drop last/default prefs pointing at it so
// the next boot does not try to reload a model that is gone.
pub fn forget_model(name: &str) {
    let mut prefs = read_prefs();
    let mut changed = false;
    if prefs.last_model.as_deref() == Some(name) {
        prefs.last_model = None;
        changed = true;
    }
    if prefs.default_model.as_deref() == Some(name) {
        prefs.default_model = None;
        changed = true;
    }
    if changed {
        let _ = write_prefs(&prefs);
    }
}

pub fn base_url() -> String {
    let cfg = read_api_config();
    format!("http://{}:{}", cfg.host, cfg.port)
}

pub fn admin_token() -> Option<String> {
    let cfg = read_api_config();
    if let Some(token) = cfg.admin_token {
        return Some(token);
    }
    STATE.lock().ok().and_then(|s| s.spawned_token.clone())
}

pub fn is_server_owned() -> bool {
    child_alive()
}

pub fn current_loaded_model() -> Option<String> {
    STATE.lock().ok().and_then(|s| s.last_loaded.clone())
}

fn post_admin(
    path: &str,
    body: serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    let url = format!("{}{}", base_url(), path);
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .build(),
    );
    let mut req = agent.post(&url);
    if let Some(token) = admin_token() {
        req = req.header("Authorization", format!("Bearer {token}"));
    }
    let mut resp = req
        .send_json(body)
        .map_err(|e| format!("request to {path} failed: {e}"))?;
    let status = resp.status().as_u16();
    let parsed: serde_json::Value = resp
        .body_mut()
        .read_json()
        .unwrap_or(serde_json::Value::Null);
    if status == 401 {
        return Err(
            "admin token missing or rejected (401): the server refused the admin token".to_string(),
        );
    }
    if !(200..300).contains(&status) {
        let detail = parsed
            .get("error")
            .and_then(|e| e.as_str())
            .or_else(|| parsed.get("message").and_then(|m| m.as_str()))
            .unwrap_or("");
        if detail.is_empty() {
            return Err(format!("{path} failed with HTTP {status}"));
        }
        return Err(format!("{path} failed with HTTP {status}: {detail}"));
    }
    Ok(parsed)
}

pub fn load_model(name: &str, context_tokens: u32) -> Result<String, String> {
    let body = serde_json::json!({"model": name, "context_tokens": context_tokens});
    let reply = post_admin("/models/load", body, LOAD_TIMEOUT)?;
    let backend = reply
        .get("backend")
        .and_then(|b| b.as_str())
        .unwrap_or("")
        .to_string();
    if let Ok(mut state) = STATE.lock() {
        state.last_loaded = Some(name.to_string());
    }
    let mut prefs = read_prefs();
    prefs.last_model = Some(name.to_string());
    let _ = write_prefs(&prefs);
    Ok(backend)
}

pub fn unload_model(name: &str) -> Result<(), String> {
    let body = serde_json::json!({"model": name});
    post_admin("/models/unload", body, UNLOAD_TIMEOUT)?;
    if let Ok(mut state) = STATE.lock() {
        if state.last_loaded.as_deref() == Some(name) {
            state.last_loaded = None;
        }
    }
    Ok(())
}

// Best-effort unload used at shutdown; errors are swallowed.
fn unload_current_best_effort() {
    if let Some(name) = current_loaded_model() {
        let _ = unload_model(&name);
    }
}

// Shutdown logic shared by the command and the lib.rs exit hook.
pub fn shutdown() {
    unload_current_best_effort();
    let _ = shutdown_owned();
}

// --- Preferences ---

fn prefs_path(dir: &Path) -> PathBuf {
    dir.join("prefs.json")
}

fn read_prefs_at(dir: &Path) -> Prefs {
    match std::fs::read_to_string(prefs_path(dir)) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
        Err(_) => Prefs::default(),
    }
}

fn write_prefs_at(dir: &Path, prefs: &Prefs) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create prefs dir {}: {e}", dir.display()))?;
    let text =
        serde_json::to_string_pretty(prefs).map_err(|e| format!("cannot serialize prefs: {e}"))?;
    let tmp = prefs_path(dir).with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("cannot write prefs: {e}"))?;
    std::fs::rename(&tmp, prefs_path(dir)).map_err(|e| format!("cannot save prefs: {e}"))?;
    Ok(())
}

fn prefs_dir() -> PathBuf {
    session::current_account_data_dir().unwrap_or_else(session::falcon_data_dir)
}

fn read_prefs() -> Prefs {
    read_prefs_at(&prefs_dir())
}

fn write_prefs(prefs: &Prefs) -> Result<(), String> {
    write_prefs_at(&prefs_dir(), prefs)
}

// Last-used model wins over the default model.
fn pick_model_to_load(prefs: &Prefs) -> Option<String> {
    prefs
        .last_model
        .clone()
        .or_else(|| prefs.default_model.clone())
}

// --- Tauri commands (pre-registered in lib.rs) ---

#[tauri::command]
pub fn falcon_backend_ensure() -> BackendStatus {
    let url = base_url();
    match ensure_server() {
        Ok(owned) => BackendStatus {
            running: true,
            owned,
            server_url: url,
            admin_token_present: admin_token().is_some(),
            error: None,
        },
        Err(e) => BackendStatus {
            running: false,
            owned: false,
            server_url: url,
            admin_token_present: admin_token().is_some(),
            error: Some(e),
        },
    }
}

#[tauri::command]
pub fn falcon_backend_load_last_or_default() -> LoadLastResult {
    match ensure_server() {
        Ok(_) => {}
        Err(e) => {
            return LoadLastResult {
                loaded: None,
                error: Some(e),
            };
        }
    }
    let Some(name) = pick_model_to_load(&read_prefs()) else {
        return LoadLastResult {
            loaded: None,
            error: None,
        };
    };
    match load_model(&name, 4096) {
        Ok(_) => LoadLastResult {
            loaded: Some(name),
            error: None,
        },
        Err(e) => LoadLastResult {
            loaded: None,
            error: Some(e),
        },
    }
}

#[tauri::command]
pub fn falcon_backend_status() -> BackendStatus {
    let url = base_url();
    BackendStatus {
        running: health_ok(&url),
        owned: is_server_owned(),
        server_url: url,
        admin_token_present: admin_token().is_some(),
        error: None,
    }
}

#[tauri::command]
pub fn falcon_backend_shutdown() {
    shutdown();
}

#[tauri::command]
pub fn falcon_backend_set_default_model(model: Option<String>) -> Result<(), String> {
    let mut prefs = read_prefs();
    prefs.default_model = model;
    write_prefs(&prefs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_line_parses_generated_token() {
        let line = "  admin token (generated for this run, printed once): abc123def456";
        assert_eq!(parse_spawned_token(line).as_deref(), Some("abc123def456"));
    }

    #[test]
    fn token_line_ignores_other_lines() {
        assert!(parse_spawned_token("FALCON.rs API listening on http://127.0.0.1:8080").is_none());
        assert!(parse_spawned_token("  admin token: from config (api.admin_token)").is_none());
        assert!(
            parse_spawned_token("  admin token (generated for this run, printed once): ").is_none()
        );
    }

    #[test]
    fn config_parses_api_section() {
        let text = "[api]\nhost = \"127.0.0.1\"\nport = 9090\nadmin_token = \"secret-token\"\n\n[memory]\nos_headroom_bytes = 1\n";
        let cfg = parse_api_config(text);
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 9090);
        assert_eq!(cfg.admin_token.as_deref(), Some("secret-token"));
    }

    #[test]
    fn config_missing_file_means_defaults() {
        let cfg = parse_api_config("");
        assert_eq!(cfg.host, DEFAULT_HOST);
        assert_eq!(cfg.port, DEFAULT_PORT);
        assert!(cfg.admin_token.is_none());
    }

    #[test]
    fn config_ignores_keys_outside_api_section() {
        let text = "port = 1234\n[other]\nadmin_token = \"nope\"\n";
        let cfg = parse_api_config(text);
        assert_eq!(cfg.port, DEFAULT_PORT);
        assert!(cfg.admin_token.is_none());
    }

    #[test]
    fn config_rejects_zero_port() {
        let cfg = parse_api_config("[api]\nport = 0\n");
        assert_eq!(cfg.port, DEFAULT_PORT);
    }

    #[test]
    fn prefs_round_trip_in_temp_dir() {
        let dir = std::env::temp_dir().join(format!("falcon-backend-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let prefs = Prefs {
            last_model: Some("alpha".to_string()),
            default_model: Some("beta".to_string()),
        };
        write_prefs_at(&dir, &prefs).unwrap();
        let back = read_prefs_at(&dir);
        assert_eq!(back.last_model.as_deref(), Some("alpha"));
        assert_eq!(back.default_model.as_deref(), Some("beta"));
        // No temp file left behind after the atomic rename.
        assert!(!dir.join("prefs.json.tmp").exists());
        // Clearing the default persists as None.
        let mut cleared = back.clone();
        cleared.default_model = None;
        write_prefs_at(&dir, &cleared).unwrap();
        assert!(read_prefs_at(&dir).default_model.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefs_missing_file_is_empty() {
        let dir =
            std::env::temp_dir().join(format!("falcon-backend-missing-{}", std::process::id()));
        let prefs = read_prefs_at(&dir);
        assert!(prefs.last_model.is_none());
        assert!(prefs.default_model.is_none());
    }

    #[test]
    fn last_model_beats_default_model() {
        let prefs = Prefs {
            last_model: Some("last-one".to_string()),
            default_model: Some("default-one".to_string()),
        };
        assert_eq!(pick_model_to_load(&prefs).as_deref(), Some("last-one"));
        let prefs = Prefs {
            last_model: None,
            default_model: Some("default-one".to_string()),
        };
        assert_eq!(pick_model_to_load(&prefs).as_deref(), Some("default-one"));
        assert!(pick_model_to_load(&Prefs::default()).is_none());
    }

    // Live check against the real `falcon serve` binary: spawn,
    // wait for /health, then stop only the server we spawned.
    // Skipped when a server is already listening on 8080.
    #[test]
    fn live_spawn_health_and_shutdown() {
        if health_ok(&base_url()) {
            return;
        }
        let status = falcon_backend_ensure();
        assert!(status.running, "ensure failed: {:?}", status.error);
        assert!(status.owned, "expected an owned server");
        assert!(status.admin_token_present);
        assert!(health_ok(&status.server_url));
        falcon_backend_shutdown();
        assert!(!is_server_owned());
        assert!(!health_ok(&base_url()));
    }
}
