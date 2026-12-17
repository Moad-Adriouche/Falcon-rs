// Auto backend lifecycle: detect, spawn, and stop `falcon serve`.
// The admin token lives in memory only, never on disk, and is
// never returned to the frontend (only a bool says it exists).
use crate::api;
use crate::session;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    // Engine and acceleration choices, per account. The serve
    // API has no engines endpoint, so these live GUI-side and
    // apply through gpu_layers on the next model load.
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    acceleration: Option<String>,
    #[serde(default)]
    mission_engines: BTreeMap<String, String>,
}

// Engine ids. Stable strings: they are persisted in prefs and
// sent over IPC, so they must not change spelling.
pub const ENGINE_CPU: &str = "llama-cpp-cpu";
pub const ENGINE_VULKAN: &str = "llama-cpp-vulkan";
pub const ENGINE_OWN: &str = "falcon-own";

// Layers requested when Vulkan offload is chosen. llama.cpp
// clamps a request above the model's layer count to "all", and
// the server accepts up to 10000; when the build or machine
// cannot offload, the core falls back to CPU with a warning.
const VULKAN_GPU_LAYERS: u32 = 999;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub status: String,
    pub detail: String,
    pub active: bool,
    pub available: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineList {
    pub engines: Vec<EngineInfo>,
    pub active_engine_id: String,
    pub acceleration: String,
    pub mission_assignments: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MissionAssignment {
    pub mission_id: String,
    pub engine_id: String,
    pub assignments: BTreeMap<String, String>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AccelerationState {
    pub mode: String,
    pub effective_gpu_layers: Option<u32>,
    pub detail: String,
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
    // Bundled sidecar first: the deb/AppImage ship the backend
    // next to the GUI binary, so a fresh install works with no
    // falcon on PATH. A stale ~/.local/bin copy must not shadow
    // the version that matches this GUI.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in ["falcon", "falcon.exe"] {
                let sidecar = dir.join(name);
                if sidecar.is_file() {
                    return Some(sidecar);
                }
            }
        }
    }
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
    let url = format!("http://{}:{}", host_for_url(&cfg.host), cfg.port);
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
pub fn forget_model_for_account(name: &str, account: Option<&str>) {
    let Some(dir) = account_dir(account) else {
        return;
    };
    let mut prefs = read_prefs_at(&dir);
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
        let _ = write_prefs_at(&dir, &prefs);
    }
}

// Data dir for a named account, or the signed-in account when
// no name is given. None signed out: account prefs never fall
// back to the shared dir.
fn account_dir(account: Option<&str>) -> Option<PathBuf> {
    match account {
        Some(name) => {
            if name.is_empty() || name == "." || name == ".." || name.contains('/') {
                None
            } else {
                Some(session::falcon_data_dir().join("accounts").join(name))
            }
        }
        None => session::require_account_data_dir().ok(),
    }
}

// IPv6 hosts need brackets in a URL authority.
fn host_for_url(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

pub fn base_url() -> String {
    let cfg = read_api_config();
    format!("http://{}:{}", host_for_url(&cfg.host), cfg.port)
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

// Load body for POST /models/load. gpu_layers is sent only
// when the account made an explicit engine or acceleration
// choice; absent, the server config default decides, as before.
fn load_body(name: &str, context_tokens: u32, gpu_layers: Option<u32>) -> serde_json::Value {
    let mut body = serde_json::json!({"model": name, "context_tokens": context_tokens});
    if let Some(layers) = gpu_layers {
        body["gpu_layers"] = serde_json::json!(layers);
    }
    body
}

// Account-captured: a load can take minutes, and the
// engine choice plus the last-model pref belong to the account
// that started it, not to whoever is signed in when it lands.
pub fn load_model_for_account(
    name: &str,
    context_tokens: u32,
    account: Option<&str>,
) -> Result<String, String> {
    let dir = account_dir(account);
    let prefs = dir.as_deref().map(read_prefs_at).unwrap_or_default();
    let body = load_body(name, context_tokens, effective_gpu_layers(&prefs));
    let reply = post_admin("/models/load", body, LOAD_TIMEOUT)?;
    let backend = reply
        .get("backend")
        .and_then(|b| b.as_str())
        .unwrap_or("")
        .to_string();
    if let Ok(mut state) = STATE.lock() {
        state.last_loaded = Some(name.to_string());
    }
    if let Some(dir) = dir {
        let mut prefs = read_prefs_at(&dir);
        prefs.last_model = Some(name.to_string());
        let _ = write_prefs_at(&dir, &prefs);
    }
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

// --- Engines and acceleration ---
//
// `falcon serve` has no engines endpoint and no mission store:
// routes are health, models, load/unload, keys, hardware,
// runtime and metrics, and missions live in config.toml. So
// engine choice, acceleration mode and mission assignments are
// GUI-side per-account prefs. They take effect on the next
// model load through the gpu_layers field of POST /models/load;
// switching never restarts the server or reloads a model by
// itself, and the detail strings say so.

fn acceleration_mode(prefs: &Prefs) -> String {
    match prefs.acceleration.as_deref() {
        Some("cpu") => "cpu".to_string(),
        Some("vulkan") => "vulkan".to_string(),
        _ => "auto".to_string(),
    }
}

// The gpu_layers a load should request for these prefs.
// Acceleration cpu/vulkan wins; auto follows an explicit
// engine choice; no explicit choice at all sends nothing and
// the server config default (gpu.default_layers) decides.
fn effective_gpu_layers(prefs: &Prefs) -> Option<u32> {
    match acceleration_mode(prefs).as_str() {
        "cpu" => Some(0),
        "vulkan" => Some(VULKAN_GPU_LAYERS),
        _ => match prefs.engine.as_deref() {
            Some(ENGINE_VULKAN) => Some(VULKAN_GPU_LAYERS),
            Some(ENGINE_CPU) => Some(0),
            _ => None,
        },
    }
}

// The engine that counts as active: the stored choice while it
// is still available, else the CPU engine. A stored Vulkan
// choice on a machine that no longer reports proven offload
// falls back instead of claiming an engine that is not there.
fn active_engine_id(prefs: &Prefs, vulkan_proven: bool) -> String {
    match prefs.engine.as_deref() {
        Some(ENGINE_VULKAN) if vulkan_proven => ENGINE_VULKAN.to_string(),
        _ => ENGINE_CPU.to_string(),
    }
}

// Pure list builder. The Vulkan engine is present only when
// the backend reports proven GPU offload capability (a GPU
// whose acceleration APIs include Vulkan in /hardware); a
// loader or GPU name alone does not add it. Even then its
// status stays unverified: offload has not been proven on the
// target hardware, and the core falls back to CPU when a load
// cannot offload.
fn build_engine_list(prefs: &Prefs, profile: &api::HardwareProfileInfo) -> EngineList {
    let active = active_engine_id(prefs, profile.vulkan_proven);
    let mut engines = vec![EngineInfo {
        id: ENGINE_CPU.to_string(),
        name: "llama.cpp (CPU)".to_string(),
        kind: "cpu".to_string(),
        status: "ready".to_string(),
        detail: if !profile.vulkan_proven && profile.vulkan_loader_present {
            "Runs GGUF models on the CPU. Always available; a switch to it applies on the next model load (gpu_layers 0). A Vulkan loader was found, but the backend does not report proven GPU offload, so no Vulkan engine is offered."
                .to_string()
        } else {
            "Runs GGUF models on the CPU. Always available; a switch to it applies on the next model load (gpu_layers 0)."
                .to_string()
        },
        active: active == ENGINE_CPU,
        available: true,
    }];
    if profile.vulkan_proven {
        let gpu = profile
            .gpu_names
            .first()
            .map(|g| format!(" on {g}"))
            .unwrap_or_default();
        engines.push(EngineInfo {
            id: ENGINE_VULKAN.to_string(),
            name: "llama.cpp (Vulkan)".to_string(),
            kind: "vulkan".to_string(),
            status: "unverified".to_string(),
            detail: format!(
                "GPU offload reported by the backend{gpu}, but unverified on target hardware. Selecting it applies on the next model load (gpu_layers {VULKAN_GPU_LAYERS}); if offload fails the core falls back to CPU."
            ),
            active: active == ENGINE_VULKAN,
            available: true,
        });
    }
    engines.push(EngineInfo {
        id: ENGINE_OWN.to_string(),
        name: "FALCON engine".to_string(),
        kind: "falcon".to_string(),
        status: "not yet available".to_string(),
        detail: "FALCON's own inference engine is not built yet. It cannot be selected."
            .to_string(),
        active: false,
        available: false,
    });
    EngineList {
        engines,
        active_engine_id: active,
        acceleration: acceleration_mode(prefs),
        mission_assignments: prefs.mission_engines.clone(),
    }
}

pub fn engines_list() -> EngineList {
    build_engine_list(&read_prefs(), &api::hardware_profile())
}

// An engine id is selectable only when it is in the list and
// available: CPU always, Vulkan only with proven offload, the
// own engine never (yet), anything else is unknown.
fn validate_engine_choice(engine_id: &str, vulkan_proven: bool) -> Result<(), String> {
    match engine_id {
        ENGINE_CPU => Ok(()),
        ENGINE_VULKAN if vulkan_proven => Ok(()),
        ENGINE_VULKAN => Err(
            "llama.cpp (Vulkan) is not available: the backend does not report proven GPU offload capability on this machine."
                .to_string(),
        ),
        ENGINE_OWN => Err(
            "The FALCON engine is not yet available and cannot be selected.".to_string(),
        ),
        other => Err(format!(
            "Unknown engine id: {other}. Known ids: {ENGINE_CPU}, {ENGINE_VULKAN}, {ENGINE_OWN}."
        )),
    }
}

pub fn switch_engine(engine_id: &str) -> Result<EngineList, String> {
    let profile = api::hardware_profile();
    validate_engine_choice(engine_id, profile.vulkan_proven)?;
    let mut prefs = read_prefs();
    prefs.engine = Some(engine_id.to_string());
    write_prefs(&prefs)?;
    Ok(build_engine_list(&prefs, &profile))
}

// Persist a mission to engine assignment for this account.
// Missions are defined in config.toml and the serve API has no
// mission routing, so this is a stored GUI-side preference: it
// records the choice and does not change a running model.
pub fn assign_mission_engine(
    mission_id: &str,
    engine_id: &str,
) -> Result<MissionAssignment, String> {
    let mission_id = mission_id.trim();
    if mission_id.is_empty() {
        return Err("No mission id given.".to_string());
    }
    if !api::configured_mission_ids()
        .iter()
        .any(|id| id == mission_id)
    {
        return Err(format!(
            "Mission {mission_id} is not defined in the falcon config ([missions.{mission_id}])."
        ));
    }
    let profile = api::hardware_profile();
    validate_engine_choice(engine_id, profile.vulkan_proven)?;
    let mut prefs = read_prefs();
    prefs
        .mission_engines
        .insert(mission_id.to_string(), engine_id.to_string());
    write_prefs(&prefs)?;
    Ok(MissionAssignment {
        mission_id: mission_id.to_string(),
        engine_id: engine_id.to_string(),
        assignments: prefs.mission_engines.clone(),
        detail: "Assignment stored GUI-side for this account. Missions live in the falcon config and the server has no mission routing yet, so this records the choice without changing a running model."
            .to_string(),
    })
}

fn acceleration_state(prefs: &Prefs) -> AccelerationState {
    let mode = acceleration_mode(prefs);
    let detail = match mode.as_str() {
        "cpu" => "CPU only. Applies on the next model load (gpu_layers 0); a loaded model keeps its current layers until reloaded."
            .to_string(),
        "vulkan" => format!(
            "Vulkan offload requested on the next model load (gpu_layers {VULKAN_GPU_LAYERS}). Unverified on target hardware; if the build or machine cannot offload, the core falls back to CPU with a warning."
        ),
        _ => "Auto: follows the selected engine, or the server config default (gpu.default_layers) when no engine was explicitly selected. Applies on the next model load."
            .to_string(),
    };
    AccelerationState {
        effective_gpu_layers: effective_gpu_layers(prefs),
        mode,
        detail,
    }
}

pub fn acceleration_get() -> AccelerationState {
    acceleration_state(&read_prefs())
}

pub fn acceleration_set(mode: &str) -> Result<AccelerationState, String> {
    let mode = mode.trim().to_lowercase();
    if !matches!(mode.as_str(), "auto" | "cpu" | "vulkan") {
        return Err(format!(
            "Unknown acceleration mode: {mode}. Use auto, cpu or vulkan."
        ));
    }
    let mut prefs = read_prefs();
    prefs.acceleration = Some(mode);
    write_prefs(&prefs)?;
    Ok(acceleration_state(&prefs))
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

fn read_prefs() -> Prefs {
    // Signed out there are no account prefs; never read the shared dir.
    match session::require_account_data_dir() {
        Ok(dir) => read_prefs_at(&dir),
        Err(_) => Prefs::default(),
    }
}

fn write_prefs(prefs: &Prefs) -> Result<(), String> {
    let dir = session::require_account_data_dir()?;
    write_prefs_at(&dir, prefs)
}

// Last-used model wins over the default model.
fn pick_model_to_load(prefs: &Prefs) -> Option<String> {
    prefs
        .last_model
        .clone()
        .or_else(|| prefs.default_model.clone())
}

// --- Async command plumbing ---
//
// Sync Tauri commands run on the UI thread, so a model load or
// a backend boot used to freeze the window for its whole
// duration. Blocking commands are async now and run their work
// on Tauri's blocking pool; signatures and results are the
// same as before. The session guard runs before the spawn and
// again inside it: if the account changed while the work was
// queued, the command fails instead of touching the new
// account's data. Long work that writes on completion (chat
// persistence, load prefs) captures the account up front.

pub(crate) async fn run_blocking<T, F>(work: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| format!("background task failed: {e}"))?
}

pub(crate) async fn run_guarded_blocking<T, F>(work: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(String) -> Result<T, String> + Send + 'static,
{
    let account = session::require_session()?;
    run_blocking(move || {
        if session::current_account().as_deref() != Some(account.as_str()) {
            return Err(session::SIGNED_OUT_ERROR.to_string());
        }
        work(account)
    })
    .await
}

// --- Tauri commands (pre-registered in lib.rs) ---

#[tauri::command]
pub async fn falcon_backend_ensure() -> Result<BackendStatus, String> {
    run_guarded_blocking(|_| {
        let url = base_url();
        Ok(match ensure_server() {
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
        })
    })
    .await
}

#[tauri::command]
pub async fn falcon_backend_load_last_or_default() -> Result<LoadLastResult, String> {
    run_guarded_blocking(|account| {
        if let Err(e) = ensure_server() {
            return Ok(LoadLastResult {
                loaded: None,
                error: Some(e),
            });
        }
        let prefs = account_dir(Some(&account))
            .as_deref()
            .map(read_prefs_at)
            .unwrap_or_default();
        let Some(name) = pick_model_to_load(&prefs) else {
            return Ok(LoadLastResult {
                loaded: None,
                error: None,
            });
        };
        Ok(match load_model_for_account(&name, 4096, Some(&account)) {
            Ok(_) => LoadLastResult {
                loaded: Some(name),
                error: None,
            },
            Err(e) => LoadLastResult {
                loaded: None,
                error: Some(e),
            },
        })
    })
    .await
}

#[tauri::command]
pub async fn falcon_backend_status() -> BackendStatus {
    // Open command (connection state only), but the health
    // check can block for its timeout, so it still leaves the
    // UI thread. A failed background task reads as not running.
    run_blocking(|| {
        let url = base_url();
        Ok(BackendStatus {
            running: health_ok(&url),
            owned: is_server_owned(),
            server_url: url,
            admin_token_present: admin_token().is_some(),
            error: None,
        })
    })
    .await
    .unwrap_or_else(|e| BackendStatus {
        running: false,
        owned: false,
        server_url: base_url(),
        admin_token_present: false,
        error: Some(e),
    })
}

#[tauri::command]
pub async fn falcon_backend_shutdown() -> Result<(), String> {
    run_guarded_blocking(|_| {
        shutdown();
        Ok(())
    })
    .await
}

#[tauri::command]
pub async fn falcon_backend_set_default_model(model: Option<String>) -> Result<(), String> {
    run_guarded_blocking(move |account| {
        let dir =
            account_dir(Some(&account)).ok_or_else(|| session::SIGNED_OUT_ERROR.to_string())?;
        let mut prefs = read_prefs_at(&dir);
        prefs.default_model = model;
        write_prefs_at(&dir, &prefs)
    })
    .await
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
            ..Prefs::default()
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
            ..Prefs::default()
        };
        assert_eq!(pick_model_to_load(&prefs).as_deref(), Some("last-one"));
        let prefs = Prefs {
            last_model: None,
            default_model: Some("default-one".to_string()),
            ..Prefs::default()
        };
        assert_eq!(pick_model_to_load(&prefs).as_deref(), Some("default-one"));
        assert!(pick_model_to_load(&Prefs::default()).is_none());
    }

    fn profile(vulkan_proven: bool) -> api::HardwareProfileInfo {
        api::HardwareProfileInfo {
            connected: true,
            gpu_names: vec!["Test GPU".to_string()],
            vulkan_proven,
            vulkan_loader_present: true,
            ..api::HardwareProfileInfo::default()
        }
    }

    #[test]
    fn engine_list_without_proven_offload_has_no_vulkan() {
        let list = build_engine_list(&Prefs::default(), &profile(false));
        let ids: Vec<&str> = list.engines.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec![ENGINE_CPU, ENGINE_OWN]);
        assert_eq!(list.active_engine_id, ENGINE_CPU);
        assert_eq!(list.acceleration, "auto");
        let cpu = &list.engines[0];
        assert_eq!(cpu.status, "ready");
        assert!(cpu.active && cpu.available);
        let own = &list.engines[1];
        assert_eq!(own.status, "not yet available");
        assert!(!own.active && !own.available);
    }

    #[test]
    fn engine_list_with_proven_offload_shows_unverified_vulkan() {
        let mut prefs = Prefs::default();
        prefs.engine = Some(ENGINE_VULKAN.to_string());
        let list = build_engine_list(&prefs, &profile(true));
        let ids: Vec<&str> = list.engines.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec![ENGINE_CPU, ENGINE_VULKAN, ENGINE_OWN]);
        assert_eq!(list.active_engine_id, ENGINE_VULKAN);
        let vulkan = &list.engines[1];
        assert_eq!(vulkan.status, "unverified");
        assert!(vulkan.active && vulkan.available);
        assert!(vulkan.detail.contains("unverified on target hardware"));
        assert!(vulkan.detail.contains("next model load"));
        // The same stored choice falls back when offload is no
        // longer reported, instead of claiming a missing engine.
        let fallen = build_engine_list(&prefs, &profile(false));
        assert_eq!(fallen.active_engine_id, ENGINE_CPU);
    }

    #[test]
    fn engine_list_serializes_camel_case_contract() {
        let list = build_engine_list(&Prefs::default(), &profile(true));
        let v = serde_json::to_value(&list).unwrap();
        for key in [
            "engines",
            "activeEngineId",
            "acceleration",
            "missionAssignments",
        ] {
            assert!(v.get(key).is_some(), "missing {key}");
        }
        for key in [
            "id",
            "name",
            "kind",
            "status",
            "detail",
            "active",
            "available",
        ] {
            assert!(v["engines"][0].get(key).is_some(), "missing {key}");
        }
    }

    #[test]
    fn engine_choice_validation() {
        assert!(validate_engine_choice(ENGINE_CPU, false).is_ok());
        assert!(validate_engine_choice(ENGINE_VULKAN, true).is_ok());
        assert!(validate_engine_choice(ENGINE_VULKAN, false).is_err());
        assert!(validate_engine_choice(ENGINE_OWN, true).is_err());
        assert!(validate_engine_choice("nope", true).is_err());
    }

    #[test]
    fn gpu_layers_follow_acceleration_then_engine() {
        // No explicit choice: send nothing, server default wins.
        assert_eq!(effective_gpu_layers(&Prefs::default()), None);
        assert!(load_body("m", 4096, None).get("gpu_layers").is_none());

        let mut prefs = Prefs::default();
        prefs.engine = Some(ENGINE_CPU.to_string());
        assert_eq!(effective_gpu_layers(&prefs), Some(0));
        prefs.engine = Some(ENGINE_VULKAN.to_string());
        assert_eq!(effective_gpu_layers(&prefs), Some(VULKAN_GPU_LAYERS));
        assert_eq!(
            load_body("m", 4096, Some(VULKAN_GPU_LAYERS))["gpu_layers"],
            VULKAN_GPU_LAYERS
        );

        // Acceleration mode wins over the engine choice.
        prefs.acceleration = Some("cpu".to_string());
        assert_eq!(effective_gpu_layers(&prefs), Some(0));
        prefs.engine = Some(ENGINE_CPU.to_string());
        prefs.acceleration = Some("vulkan".to_string());
        assert_eq!(effective_gpu_layers(&prefs), Some(VULKAN_GPU_LAYERS));
        prefs.acceleration = Some("bogus".to_string());
        assert_eq!(acceleration_mode(&prefs), "auto");
        assert_eq!(effective_gpu_layers(&prefs), Some(0));
    }

    #[test]
    fn engine_prefs_round_trip_and_old_prefs_still_parse() {
        let dir = std::env::temp_dir().join(format!("falcon-engine-prefs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut prefs = Prefs::default();
        prefs.engine = Some(ENGINE_CPU.to_string());
        prefs.acceleration = Some("vulkan".to_string());
        prefs
            .mission_engines
            .insert("code".to_string(), ENGINE_CPU.to_string());
        write_prefs_at(&dir, &prefs).unwrap();
        let back = read_prefs_at(&dir);
        assert_eq!(back.engine.as_deref(), Some(ENGINE_CPU));
        assert_eq!(back.acceleration.as_deref(), Some("vulkan"));
        assert_eq!(
            back.mission_engines.get("code").map(|s| s.as_str()),
            Some(ENGINE_CPU)
        );
        // A prefs file from before these fields existed parses
        // with the new fields at their defaults.
        std::fs::write(
            prefs_path(&dir),
            "{\"last_model\": \"alpha\", \"default_model\": null}",
        )
        .unwrap();
        let old = read_prefs_at(&dir);
        assert_eq!(old.last_model.as_deref(), Some("alpha"));
        assert!(old.engine.is_none() && old.acceleration.is_none());
        assert!(old.mission_engines.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn guarded_blocking_runs_off_thread_and_fails_signed_out() {
        let _lock = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let here = std::thread::current().id();
        session::set_current_account(None);
        let err = tauri::async_runtime::block_on(run_guarded_blocking(|_| Ok(1u32))).unwrap_err();
        assert_eq!(err, session::SIGNED_OUT_ERROR);

        session::set_current_account(Some("alice".to_string()));
        let (account, worker) = tauri::async_runtime::block_on(run_guarded_blocking(|account| {
            Ok((account, std::thread::current().id()))
        }))
        .unwrap();
        assert_eq!(account, "alice");
        assert_ne!(worker, here, "work must leave the calling thread");
        session::set_current_account(None);
    }

    // Live check against the real `falcon serve` binary: spawn,
    // wait for /health, then stop only the server we spawned.
    // Skipped when a server is already listening on 8080.
    #[test]
    fn live_spawn_health_and_shutdown() {
        if health_ok(&base_url()) {
            return;
        }
        let owned = ensure_server().expect("ensure failed");
        assert!(owned, "expected an owned server");
        assert!(admin_token().is_some());
        assert!(health_ok(&base_url()));
        shutdown();
        assert!(!is_server_owned());
        assert!(!health_ok(&base_url()));
    }
}
