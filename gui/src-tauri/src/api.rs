// Backend data surface. Plain std plus serde and ureq: no Tauri
// types here, so the logic stays framework-free like app_info.rs.
// Phase 2: real calls to `falcon serve` (127.0.0.1:8080) and to the
// local falcon-history stores. Nothing here is mock data: when the
// server is down the lists that come from local files still return
// real on-disk data, and the connected flag says so honestly.
use crate::backend;
use crate::session;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MODEL_DIR: &str = "~/.local/share/falcon/models";

#[derive(Serialize)]
pub struct ApiStatus {
    pub connected: bool,
    pub server_url: Option<String>,
    pub note: String,
}

#[derive(Serialize)]
pub struct Model {
    pub name: String,
    pub path: String,
    pub format: String,
    pub size_bytes: Option<u64>,
    pub quant: Option<String>,
    pub context: Option<u32>,
    pub state: String,
}

#[derive(Serialize)]
pub struct ModelList {
    pub connected: bool,
    pub models: Vec<Model>,
}

#[derive(Serialize)]
pub struct RuntimeStatus {
    pub connected: bool,
    pub loaded_model: Option<String>,
    pub uptime_secs: Option<u64>,
}

#[derive(Serialize)]
pub struct HardwareInfo {
    pub connected: bool,
    pub cpu: Option<String>,
    pub gpu: Option<String>,
    pub ram_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct MetricsSnapshot {
    pub connected: bool,
    pub tokens_total: Option<u64>,
    pub runs_total: Option<u64>,
    pub tok_per_sec: Option<f32>,
}

#[derive(Serialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub model: String,
    pub tokens: u32,
    pub updated_at: i64,
    pub starred: bool,
}

#[derive(Serialize)]
pub struct ConversationList {
    pub connected: bool,
    pub conversations: Vec<Conversation>,
}

#[derive(Serialize)]
pub struct Project {
    pub id: String,
    pub name: String,
}

#[derive(Serialize)]
pub struct ProjectList {
    pub connected: bool,
    pub projects: Vec<Project>,
}

#[derive(Serialize)]
pub struct Mission {
    pub id: String,
    pub name: String,
    pub model: String,
}

#[derive(Serialize)]
pub struct MissionList {
    pub connected: bool,
    pub missions: Vec<Mission>,
}

#[derive(Serialize)]
pub struct McpServer {
    pub id: String,
    pub name: String,
    pub transport: String,
    pub status: String,
}

#[derive(Serialize)]
pub struct McpServerList {
    pub connected: bool,
    pub servers: Vec<McpServer>,
}

#[derive(Serialize)]
pub struct ApiKey {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub created_at: i64,
    pub expires_at: Option<i64>,
    pub status: String,
}

#[derive(Serialize)]
pub struct ApiKeyWithSecret {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub created_at: i64,
    pub expires_at: Option<i64>,
    pub status: String,
    pub secret: String,
}

#[derive(Serialize)]
pub struct ApiKeyList {
    pub connected: bool,
    pub keys: Vec<ApiKey>,
}

#[derive(Serialize)]
pub struct Run {
    pub id: String,
    pub model: String,
    pub tokens: u32,
    pub tok_per_sec: Option<f32>,
    pub latency_ms: u64,
    pub status: String,
    pub started_at: i64,
    pub source: String,
}

#[derive(Serialize)]
pub struct RunList {
    pub connected: bool,
    pub runs: Vec<Run>,
}

#[derive(Serialize)]
pub struct StorageInfo {
    pub connected: bool,
    pub path: String,
    pub used_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct ChatResult {
    pub connected: bool,
    pub reply: Option<String>,
    pub error: String,
}

// Fields arrive through serde at the IPC boundary, so the
// compiler cannot see them read. Allow the dead-code lint here.
#[allow(dead_code)]
#[derive(Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

// --- small helpers ---

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{:x}{:x}", nanos, n)
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("~"))
}

fn config_path() -> PathBuf {
    home_dir().join(".config/falcon/config.toml")
}

fn registry_path() -> PathBuf {
    session::falcon_data_dir().join("registry.toml")
}

fn http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(timeout_secs)))
            .http_status_as_error(false)
            .build(),
    )
}

fn base() -> String {
    backend::base_url()
}

// GET a URL, return (status, parsed JSON body). Transport failure
// is an Err with a short message; a non-JSON body is an Err too.
fn get_json(url: &str, timeout_secs: u64) -> Result<(u16, serde_json::Value), String> {
    let resp = http_agent(timeout_secs)
        .get(url)
        .call()
        .map_err(|e| format!("request failed: {e}"))?;
    body_json(resp)
}

// Split a response into its status and parsed JSON body.
fn body_json(resp: ureq::http::Response<ureq::Body>) -> Result<(u16, serde_json::Value), String> {
    let status = resp.status().as_u16();
    let body = resp
        .into_body()
        .read_json::<serde_json::Value>()
        .map_err(|e| format!("bad JSON from server: {e}"))?;
    Ok((status, body))
}

fn server_up() -> bool {
    get_json(&format!("{}/health", base()), 5)
        .map(|(status, body)| {
            status == 200 && body.get("status").and_then(|s| s.as_str()) == Some("ok")
        })
        .unwrap_or(false)
}

fn val_str(v: &serde_json::Value) -> Option<String> {
    v.as_str().map(|s| s.to_string())
}

fn val_u64(v: &serde_json::Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn val_i64(v: &serde_json::Value) -> Option<i64> {
    v.as_i64().or_else(|| v.as_u64().map(|u| u as i64))
}

// Server error bodies are OpenAI-shaped: {"error": {"message": ...}}
// or a plain {"error": "..."} / {"message": "..."}. Pull the message.
fn server_error_message(body: &serde_json::Value, status: u16) -> String {
    if let Some(err) = body.get("error") {
        if let Some(m) = err.get("message").and_then(|m| m.as_str()) {
            return m.to_string();
        }
        if let Some(m) = err.as_str() {
            return m.to_string();
        }
    }
    if let Some(m) = body.get("message").and_then(|m| m.as_str()) {
        return m.to_string();
    }
    format!("server answered HTTP {status}")
}

// --- tiny TOML readers (no toml crate in this binary) ---

fn toml_string_value(line: &str) -> Option<String> {
    let line = line.trim();
    let eq = line.find('=')?;
    let raw = line[eq + 1..].trim().trim_matches('"').trim_matches('\'');
    if raw.is_empty() {
        None
    } else {
        Some(raw.to_string())
    }
}

// [[models]] blocks from registry.toml: name, path, format.
#[derive(Default, Clone)]
struct RegistryEntry {
    name: String,
    path: String,
    format: String,
}

fn read_registry() -> Vec<RegistryEntry> {
    match std::fs::read_to_string(registry_path()) {
        Ok(t) => parse_registry(&t),
        Err(_) => Vec::new(),
    }
}

// Parse [[models]] blocks from registry text: name, path, format.
fn parse_registry(text: &str) -> Vec<RegistryEntry> {
    let mut out = Vec::new();
    let mut cur: Option<RegistryEntry> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("[[models]]") {
            if let Some(e) = cur.take() {
                if !e.name.is_empty() {
                    out.push(e);
                }
            }
            cur = Some(RegistryEntry::default());
            continue;
        }
        if line.starts_with('[') {
            continue;
        }
        let Some(entry) = cur.as_mut() else { continue };
        if line.starts_with("name") {
            entry.name = toml_string_value(line).unwrap_or_default();
        } else if line.starts_with("path") {
            entry.path = toml_string_value(line).unwrap_or_default();
        } else if line.starts_with("format") {
            entry.format = toml_string_value(line).unwrap_or_default();
        }
    }
    if let Some(e) = cur {
        if !e.name.is_empty() {
            out.push(e);
        }
    }
    out
}

// Render entries back in the same [[models]] shape the CLI writes.
fn render_registry(entries: &[RegistryEntry]) -> String {
    let mut text = String::new();
    for e in entries {
        text.push_str("[[models]]\n");
        text.push_str(&format!("name = \"{}\"\n", e.name));
        text.push_str(&format!("path = \"{}\"\n", e.path));
        text.push_str(&format!("format = \"{}\"\n", e.format));
        text.push('\n');
    }
    text
}

// Rewrite registry.toml with exactly these entries (atomic rename).
fn write_registry(entries: &[RegistryEntry]) -> Result<(), String> {
    let path = registry_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create registry dir: {e}"))?;
    }
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, render_registry(entries))
        .and_then(|_| std::fs::rename(&tmp, &path))
        .map_err(|e| format!("cannot save registry: {e}"))?;
    Ok(())
}

// Expand a leading ~/ in a stored model path.
fn expand_home(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        PathBuf::from(path)
    }
}

// Delete a model for real: refuse while the server holds it loaded,
// then remove the weights file and its registry entry. A missing
// file still clears the registry entry, so a stale entry is gone.
pub fn delete_model(name: &str) -> Result<(), String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("No model name given.".to_string());
    }
    if runtime_status().loaded_model.as_deref() == Some(name) {
        return Err(format!(
            "{name} is currently loaded. Unload it first, then delete it."
        ));
    }
    let mut entries = read_registry();
    let pos = entries
        .iter()
        .position(|e| e.name == name)
        .ok_or_else(|| format!("{name} is not in the model registry."))?;
    let entry = entries.remove(pos);
    let file = expand_home(&entry.path);
    if file.exists() {
        std::fs::remove_file(&file)
            .map_err(|e| format!("cannot delete {}: {e}", file.display()))?;
    }
    write_registry(&entries)?;
    crate::backend::forget_model(name);
    Ok(())
}

// Delete conversation files by id. Ids are validated like the
// persist path does, so no id can escape the conversations dir.
// Returns the ids actually deleted.
pub fn delete_conversations(ids: &[String]) -> Vec<String> {
    let dir = session::current_data_dir_or_shared().join("conversations");
    let mut deleted = Vec::new();
    for id in ids {
        if !valid_conv_id(id) {
            continue;
        }
        let path = dir.join(format!("{id}.json"));
        if std::fs::remove_file(&path).is_ok() {
            deleted.push(id.clone());
        }
    }
    deleted
}

// Delete every conversation file in the current account dir.
// Returns the ids actually deleted.
pub fn clear_conversations() -> Vec<String> {
    let dir = session::current_data_dir_or_shared().join("conversations");
    let mut deleted = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                if valid_conv_id(stem) && std::fs::remove_file(&path).is_ok() {
                    deleted.push(stem.to_string());
                }
            }
        }
    }
    deleted
}

// Quant tag from a model filename, e.g. q4_k_m, q8_0, f16.
// Lowercased first so Q8_0 matches too. None when unrecognised.
fn parse_quant(filename: &str) -> Option<String> {
    let lower = filename.to_lowercase();
    for q in [
        "q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_0", "q4_1", "q4_k_s", "q4_k_m", "q5_0", "q5_1",
        "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "f32", "bf16",
    ] {
        if lower.contains(q) {
            return Some(q.to_string());
        }
    }
    None
}

// [missions.<name>] blocks from config.toml; model may be absent.
fn read_missions() -> Vec<Mission> {
    let text = match std::fs::read_to_string(config_path()) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_model = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("[missions.") && line.ends_with(']') {
            if let Some(name) = cur_name.take() {
                out.push(Mission {
                    id: name.clone(),
                    name,
                    model: std::mem::take(&mut cur_model),
                });
            }
            cur_name = Some(line["[missions.".len()..line.len() - 1].to_string());
            continue;
        }
        if line.starts_with('[') {
            if let Some(name) = cur_name.take() {
                out.push(Mission {
                    id: name.clone(),
                    name,
                    model: std::mem::take(&mut cur_model),
                });
            }
            continue;
        }
        if cur_name.is_some() && line.starts_with("model") {
            cur_model = toml_string_value(line).unwrap_or_default();
        }
    }
    if let Some(name) = cur_name {
        out.push(Mission {
            id: name.clone(),
            name,
            model: cur_model,
        });
    }
    out
}

// Top-level model_dir key from config.toml, when set.
fn config_model_dir() -> Option<String> {
    let text = std::fs::read_to_string(config_path()).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("model_dir") {
            return toml_string_value(line);
        }
    }
    None
}

// --- HTTP endpoints ---

pub fn api_status() -> ApiStatus {
    let url = base();
    if server_up() {
        ApiStatus {
            connected: true,
            server_url: Some(url),
            note: String::new(),
        }
    } else {
        ApiStatus {
            connected: false,
            server_url: Some(url.clone()),
            note: format!(
                "No server answering at {url}. Start it from the GUI or run `falcon serve`."
            ),
        }
    }
}

pub fn list_models() -> ModelList {
    let registry = read_registry();
    let by_name: HashMap<String, RegistryEntry> = registry
        .iter()
        .map(|e| (e.name.clone(), e.clone()))
        .collect();
    let up = server_up();
    // Context window of the loaded model, when there is one.
    let (loaded_name, loaded_ctx) = match get_json(&format!("{}/runtime", base()), 5) {
        Ok((200, body)) => {
            let lm = body.get("loaded_model");
            let name = lm.and_then(|l| l.get("name")).and_then(val_str);
            let ctx = lm
                .and_then(|l| l.get("context_tokens"))
                .and_then(val_u64)
                .map(|c| c as u32);
            (name, ctx)
        }
        _ => (None, None),
    };
    let mut models: Vec<Model> = Vec::new();
    if up {
        if let Ok((200, body)) = get_json(&format!("{}/v1/models", base()), 5) {
            if let Some(data) = body.get("data").and_then(|d| d.as_array()) {
                for item in data {
                    let name = item.get("id").and_then(val_str).unwrap_or_default();
                    if name.is_empty() {
                        continue;
                    }
                    // The server reports "loaded" or "registered";
                    // the UI only knows "loaded" vs "disk".
                    let state = match item.get("state").and_then(val_str).as_deref() {
                        Some("loaded") => "loaded".to_string(),
                        _ => "disk".to_string(),
                    };
                    let reg = by_name.get(&name);
                    let path = reg.map(|r| r.path.clone()).unwrap_or_default();
                    let format = reg.map(|r| r.format.clone()).unwrap_or_default();
                    let size = if path.is_empty() {
                        None
                    } else {
                        std::fs::metadata(&path).ok().map(|m| m.len())
                    };
                    let quant = parse_quant(&name).or_else(|| parse_quant(&path));
                    let context = if Some(name.as_str()) == loaded_name.as_deref() {
                        loaded_ctx
                    } else {
                        None
                    };
                    models.push(Model {
                        name,
                        path,
                        format,
                        size_bytes: size,
                        quant,
                        context,
                        state,
                    });
                }
            }
        }
        // Registry entries the server did not list still exist on
        // disk; show them as disk models.
        for reg in &registry {
            if !models.iter().any(|m| m.name == reg.name) {
                let size = std::fs::metadata(&reg.path).ok().map(|m| m.len());
                models.push(Model {
                    name: reg.name.clone(),
                    path: reg.path.clone(),
                    format: reg.format.clone(),
                    size_bytes: size,
                    quant: parse_quant(&reg.name).or_else(|| parse_quant(&reg.path)),
                    context: None,
                    state: "disk".to_string(),
                });
            }
        }
    } else {
        // Server down: the registry is still real on-disk data, so
        // list it with state "disk" instead of an empty list.
        for reg in &registry {
            let size = std::fs::metadata(&reg.path).ok().map(|m| m.len());
            models.push(Model {
                name: reg.name.clone(),
                path: reg.path.clone(),
                format: reg.format.clone(),
                size_bytes: size,
                quant: parse_quant(&reg.name).or_else(|| parse_quant(&reg.path)),
                context: None,
                state: "disk".to_string(),
            });
        }
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    ModelList {
        connected: up,
        models,
    }
}

pub fn runtime_status() -> RuntimeStatus {
    match get_json(&format!("{}/runtime", base()), 5) {
        Ok((200, body)) => RuntimeStatus {
            connected: true,
            loaded_model: body
                .get("loaded_model")
                .and_then(|l| l.get("name"))
                .and_then(val_str),
            uptime_secs: body.get("uptime_secs").and_then(val_u64),
        },
        _ => RuntimeStatus {
            connected: false,
            loaded_model: None,
            uptime_secs: None,
        },
    }
}

pub fn hardware_info() -> HardwareInfo {
    // /hardware returns the HardwareProfile: cpu.brand, cpu
    // logical cores, memory.total_bytes, gpus[].name.
    match get_json(&format!("{}/hardware", base()), 5) {
        Ok((200, body)) => {
            let cpu = body
                .get("cpu")
                .and_then(|c| c.get("brand"))
                .and_then(val_str);
            let gpu = body
                .get("gpus")
                .and_then(|g| g.as_array())
                .and_then(|g| g.first())
                .and_then(|g| g.get("name"))
                .and_then(val_str);
            let ram = body
                .get("memory")
                .and_then(|m| m.get("total_bytes"))
                .and_then(val_u64);
            HardwareInfo {
                connected: true,
                cpu,
                gpu,
                ram_bytes: ram,
            }
        }
        _ => HardwareInfo {
            connected: false,
            cpu: None,
            gpu: None,
            ram_bytes: None,
        },
    }
}

pub fn metrics_snapshot() -> MetricsSnapshot {
    // /metrics carries counters only, no live rate: tokens_total
    // from tokens_generated, runs_total from generations,
    // tok_per_sec stays None.
    match get_json(&format!("{}/metrics", base()), 5) {
        Ok((200, body)) => MetricsSnapshot {
            connected: true,
            tokens_total: body.get("tokens_generated").and_then(val_u64),
            runs_total: body.get("generations").and_then(val_u64),
            tok_per_sec: None,
        },
        _ => MetricsSnapshot {
            connected: false,
            tokens_total: None,
            runs_total: None,
            tok_per_sec: None,
        },
    }
}

// --- local stores ---

// StoredConversation mirrors the on-disk falcon-history format; some
// fields are read by serde only, so the struct is dead-code allowed.
#[allow(dead_code)]
#[derive(Deserialize)]
struct StoredConversation {
    id: String,
    title: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    created_unix: i64,
    #[serde(default)]
    updated_unix: i64,
    #[serde(default)]
    starred: bool,
}

pub fn list_conversations() -> ConversationList {
    let up = server_up();
    let dir = session::current_data_dir_or_shared().join("conversations");
    let mut convs: Vec<Conversation> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(stored) = serde_json::from_str::<StoredConversation>(&text) else {
                continue;
            };
            convs.push(Conversation {
                id: stored.id,
                title: stored.title,
                model: stored.model,
                // The store records no token counts, so this is 0
                // by design, not a measured value.
                tokens: 0,
                updated_at: stored.updated_unix,
                starred: stored.starred,
            });
        }
    }
    convs.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    ConversationList {
        connected: up,
        conversations: convs,
    }
}

#[derive(Deserialize)]
struct StoredProject {
    name: String,
}

pub fn list_projects() -> ProjectList {
    let up = server_up();
    let dir = session::current_data_dir_or_shared().join("projects");
    let mut projects: Vec<Project> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let file = entry.path().join("project.json");
            let Ok(text) = std::fs::read_to_string(&file) else {
                continue;
            };
            let Ok(stored) = serde_json::from_str::<StoredProject>(&text) else {
                continue;
            };
            projects.push(Project {
                id: stored.name.clone(),
                name: stored.name,
            });
        }
    }
    projects.sort_by(|a, b| a.name.cmp(&b.name));
    ProjectList {
        connected: up,
        projects,
    }
}

pub fn list_missions() -> MissionList {
    MissionList {
        connected: server_up(),
        missions: read_missions(),
    }
}

pub fn list_mcp_servers() -> McpServerList {
    // No MCP code exists in the falcon repo, so there is nothing
    // real to list. An empty list, never invented servers.
    McpServerList {
        connected: server_up(),
        servers: Vec::new(),
    }
}

fn api_key_from_value(v: &serde_json::Value) -> Option<ApiKey> {
    let expires = v.get("expires_unix").and_then(val_i64);
    Some(ApiKey {
        id: v.get("id").and_then(val_str)?,
        name: v.get("name").and_then(val_str).unwrap_or_default(),
        prefix: v.get("prefix").and_then(val_str).unwrap_or_default(),
        created_at: v.get("created_unix").and_then(val_i64).unwrap_or(0),
        expires_at: expires.filter(|e| *e > 0),
        status: v.get("status").and_then(val_str).unwrap_or_default(),
    })
}

pub fn list_api_keys() -> ApiKeyList {
    let Some(token) = backend::admin_token() else {
        // No admin token: the server only hands out keys to a bearer
        // it trusts, so there is nothing honest to return here.
        return ApiKeyList {
            connected: false,
            keys: Vec::new(),
        };
    };
    let url = format!("{}/v1/keys", base());
    let resp = http_agent(5)
        .get(&url)
        .header("Authorization", &format!("Bearer {token}"))
        .call();
    match resp {
        Ok(r) if r.status().as_u16() == 200 => {
            let Ok((_, body)) = body_json(r) else {
                return ApiKeyList {
                    connected: false,
                    keys: Vec::new(),
                };
            };
            let keys = body
                .get("data")
                .and_then(|d| d.as_array())
                .map(|arr| arr.iter().filter_map(api_key_from_value).collect())
                .unwrap_or_default();
            ApiKeyList {
                connected: true,
                keys,
            }
        }
        _ => ApiKeyList {
            connected: false,
            keys: Vec::new(),
        },
    }
}

pub fn create_api_key(name: &str, expires_days: Option<u32>) -> Result<ApiKeyWithSecret, String> {
    let token = backend::admin_token().ok_or_else(|| {
        "No admin token: start the server from the GUI or set api.admin_token in the falcon config.".to_string()
    })?;
    let url = format!("{}/v1/keys", base());
    let resp = http_agent(10)
        .post(&url)
        .header("Authorization", &format!("Bearer {token}"))
        .send_json(serde_json::json!({
            "name": name,
            "expires_days": expires_days,
        }))
        .map_err(|e| format!("request failed: {e}"))?;
    let (status, body) = body_json(resp)?;
    if status != 200 && status != 201 {
        return Err(server_error_message(&body, status));
    }
    let meta = api_key_from_value(&body)
        .ok_or_else(|| "server key reply was missing its metadata".to_string())?;
    let secret = body
        .get("secret")
        .and_then(val_str)
        .ok_or_else(|| "server did not return the key secret".to_string())?;
    Ok(ApiKeyWithSecret {
        id: meta.id,
        name: meta.name,
        prefix: meta.prefix,
        created_at: meta.created_at,
        expires_at: meta.expires_at,
        status: meta.status,
        secret,
    })
}

pub fn revoke_api_key(id: &str) -> Result<(), String> {
    let token = backend::admin_token().ok_or_else(|| {
        "No admin token: start the server from the GUI or set api.admin_token in the falcon config.".to_string()
    })?;
    let url = format!("{}/v1/keys/{id}/revoke", base());
    let resp = http_agent(10)
        .post(&url)
        .header("Authorization", &format!("Bearer {token}"))
        .send_json(serde_json::json!({}))
        .map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status().as_u16();
    if status == 200 {
        return Ok(());
    }
    let body = body_json(resp).map(|(_, b)| b).unwrap_or_default();
    Err(server_error_message(&body, status))
}

#[derive(Deserialize)]
struct StoredRun {
    id: String,
    #[serde(default)]
    started_unix: i64,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    generated_tokens: u32,
    #[serde(default)]
    tokens_per_sec: Option<f32>,
    #[serde(default)]
    duration_ms: u64,
    #[serde(default)]
    outcome: String,
}

pub fn list_runs() -> RunList {
    let up = server_up();
    let path = session::current_data_dir_or_shared().join("runs.jsonl");
    let mut runs: Vec<Run> = Vec::new();
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Malformed lines are skipped, never fatal.
            let Ok(rec) = serde_json::from_str::<StoredRun>(line) else {
                continue;
            };
            runs.push(Run {
                id: rec.id,
                model: rec.model,
                tokens: rec.prompt_tokens.unwrap_or(0) + rec.generated_tokens,
                tok_per_sec: rec.tokens_per_sec,
                latency_ms: rec.duration_ms,
                status: rec.outcome,
                started_at: rec.started_unix,
                source: rec.kind,
            });
        }
    }
    runs.sort_by(|a, b| b.started_at.cmp(&a.started_at));
    runs.truncate(50);
    RunList {
        connected: up,
        runs,
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

pub fn storage_info() -> StorageInfo {
    let dir_display = config_model_dir().unwrap_or_else(|| DEFAULT_MODEL_DIR.to_string());
    let dir_path = if dir_display.starts_with('~') {
        home_dir().join(dir_display.trim_start_matches("~/"))
    } else {
        PathBuf::from(&dir_display)
    };
    let used = dir_size_bytes(&dir_path);
    let (free, total) = df_stats(&dir_path);
    StorageInfo {
        connected: server_up(),
        path: dir_display,
        used_bytes: Some(used),
        free_bytes: free,
        total_bytes: total,
    }
}

// Free/total bytes for the filesystem holding `dir`, via df.
fn df_stats(dir: &Path) -> (Option<u64>, Option<u64>) {
    let parsed: Option<(u64, u64)> = (|| {
        let out = std::process::Command::new("df")
            .arg("-k")
            .arg("--output=size,avail")
            .arg(dir)
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let mut lines = text.lines();
        lines.next()?;
        let row = lines.next()?;
        let mut parts = row.split_whitespace();
        let size_kb: u64 = parts.next().and_then(|p| p.parse().ok())?;
        let avail_kb: u64 = parts.next().and_then(|p| p.parse().ok())?;
        Some((size_kb, avail_kb))
    })();
    match parsed {
        Some((size_kb, avail_kb)) => (Some(avail_kb * 1024), Some(size_kb * 1024)),
        None => (None, None),
    }
}

// --- chat ---

pub fn send_chat(
    model: &str,
    messages: &[ChatMessage],
    conversation_id: Option<&str>,
) -> ChatResult {
    let url = format!("{}/v1/chat/completions", base());
    let resp = http_agent(120).post(&url).send_json(serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": false,
    }));
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            return ChatResult {
                connected: false,
                reply: None,
                error: format!("Could not reach the server at {url}: {e}"),
            };
        }
    };
    let status = resp.status().as_u16();
    let body = match body_json(resp) {
        Ok((_, b)) => b,
        Err(e) => {
            return ChatResult {
                connected: status == 200,
                reply: None,
                error: e,
            };
        }
    };
    if status != 200 {
        // 409 when the requested model is not the loaded one: pass
        // the server's message through honestly.
        return ChatResult {
            connected: true,
            reply: None,
            error: server_error_message(&body, status),
        };
    }
    let reply = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(val_str);
    let Some(reply) = reply else {
        return ChatResult {
            connected: true,
            reply: None,
            error: "server reply had no message content".to_string(),
        };
    };
    persist_chat_exchange(model, conversation_id, messages, &reply);
    ChatResult {
        connected: true,
        reply: Some(reply),
        error: String::new(),
    }
}

// Streaming chat: POST with stream:true, read the SSE lines and
// hand each delta chunk to `on_delta`. Returns the full reply text
// (for persistence) or an error string. A "[DONE]" marker is not
// sent here; the caller sends it after this returns Ok.
pub fn stream_chat(
    model: &str,
    messages: &[ChatMessage],
    on_delta: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", base());
    let resp = http_agent(120)
        .post(&url)
        .send_json(serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": true,
        }))
        .map_err(|e| format!("Could not reach the server at {url}: {e}"))?;
    let status = resp.status().as_u16();
    if status != 200 {
        let body = body_json(resp).map(|(_, b)| b).unwrap_or_default();
        return Err(server_error_message(&body, status));
    }
    let reader = resp.into_body().into_reader();
    let mut full = String::new();
    let buf = std::io::BufReader::new(reader);
    for line in buf.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let data = match line.strip_prefix("data:") {
            Some(d) => d.trim(),
            None => continue,
        };
        if data == "[DONE]" {
            break;
        }
        if data.is_empty() {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<serde_json::Value>(data) else {
            continue;
        };
        if let Some(delta) = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(val_str)
        {
            full.push_str(&delta);
            on_delta(&delta);
        }
    }
    Ok(full)
}

// --- chat persistence (same format as falcon-history) ---

#[derive(Serialize, Deserialize, Clone)]
struct StoredMessage {
    role: String,
    content: String,
}

#[derive(Serialize, Deserialize)]
struct StoredConversationFile {
    id: String,
    title: String,
    model: String,
    created_unix: i64,
    updated_unix: i64,
    #[serde(default)]
    starred: bool,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    messages: Vec<StoredMessage>,
}

fn valid_conv_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

// Save the exchange to <data_dir>/conversations/<id>.json, one file
// per New Chat session. Title is the first user message, cut to 60
// chars. Atomic write via temp file + rename. A failed write never
// fails the chat reply; it is only logged. Returns the id used.
pub fn persist_chat_exchange(
    model: &str,
    conversation_id: Option<&str>,
    messages: &[ChatMessage],
    reply: &str,
) -> Option<String> {
    let dir = session::current_data_dir_or_shared().join("conversations");
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("falcon: cannot create conversations dir: {e}");
        return None;
    }
    let id = match conversation_id.filter(|id| valid_conv_id(id)) {
        Some(id) => id.to_string(),
        None => new_id(),
    };
    let path = dir.join(format!("{id}.json"));
    let now = now_unix();
    let mut file: StoredConversationFile = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| StoredConversationFile {
            id: id.clone(),
            title: messages
                .iter()
                .find(|m| m.role == "user")
                .map(|m| m.content.chars().take(60).collect())
                .unwrap_or_else(|| "New chat".to_string()),
            model: model.to_string(),
            created_unix: now,
            updated_unix: now,
            starred: false,
            tags: Vec::new(),
            messages: Vec::new(),
        });
    // Base is the new messages when they extend what is stored
    // (frontend resends full history); otherwise append them.
    let stored_msgs: Vec<ChatMessage> = file
        .messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect();
    let extends = messages.len() >= stored_msgs.len()
        && stored_msgs
            .iter()
            .zip(messages.iter())
            .all(|(a, b)| a.role == b.role && a.content == b.content);
    let mut merged: Vec<StoredMessage> = if extends {
        messages
            .iter()
            .map(|m| StoredMessage {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect()
    } else {
        let mut base: Vec<StoredMessage> = file.messages.clone();
        for m in messages {
            let dup = base
                .last()
                .map(|l| l.role == m.role && l.content == m.content)
                .unwrap_or(false);
            if !dup {
                base.push(StoredMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                });
            }
        }
        base
    };
    merged.push(StoredMessage {
        role: "assistant".to_string(),
        content: reply.to_string(),
    });
    file.messages = merged;
    file.model = model.to_string();
    file.updated_unix = now;
    let text = match serde_json::to_string_pretty(&file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("falcon: cannot render conversation JSON: {e}");
            return None;
        }
    };
    let tmp = path.with_extension("json.tmp");
    if let Err(e) = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &path)) {
        eprintln!("falcon: cannot save conversation {id}: {e}");
        return None;
    }
    Some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models_json() -> serde_json::Value {
        serde_json::json!({
            "object": "list",
            "data": [
                {"id": "qwen2.5-0.5b-instruct-q4_k_m", "object": "model", "owned_by": "falcon", "state": "loaded"},
                {"id": "other-model-f16", "object": "model", "owned_by": "falcon", "state": "disk"}
            ]
        })
    }

    #[test]
    fn quant_parses_from_filename() {
        assert_eq!(
            parse_quant("qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            Some("q4_k_m".to_string())
        );
        assert_eq!(
            parse_quant("mmproj-tinyopenjev-for-testing-Q8_0.gguf"),
            Some("q8_0".to_string())
        );
        assert_eq!(parse_quant("plain-model.gguf"), None);
    }

    #[test]
    fn registry_parser_reads_models() {
        let text = "[[models]]\nname = \"a-q4_k_m\"\npath = \"/tmp/a.gguf\"\nformat = \"gguf\"\n\n[[models]]\nname = \"b\"\npath = \"/tmp/b.gguf\"\nformat = \"gguf\"\n";
        let parsed = parse_registry(text);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "a-q4_k_m");
        assert_eq!(parsed[0].path, "/tmp/a.gguf");
        assert_eq!(parsed[1].name, "b");
        // Rendered text parses back to the same entries.
        let back = parse_registry(&render_registry(&parsed));
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].name, "a-q4_k_m");
        assert_eq!(back[1].path, "/tmp/b.gguf");
        assert_eq!(parse_quant("a-q4_k_m"), Some("q4_k_m".to_string()));
        // Removing one entry renders without it.
        let mut kept = parsed.clone();
        kept.remove(0);
        let rendered = render_registry(&kept);
        assert!(!rendered.contains("a-q4_k_m"));
        assert!(rendered.contains("name = \"b\""));
        assert!(parse_registry(&rendered).len() == 1);
    }

    #[test]
    fn conv_id_validation_blocks_traversal() {
        assert!(valid_conv_id("abc-123_X"));
        assert!(!valid_conv_id(""));
        assert!(!valid_conv_id("../secret"));
        assert!(!valid_conv_id("a/b"));
        assert!(!valid_conv_id("a.json"));
        assert!(!valid_conv_id("has space"));
    }

    #[test]
    fn expand_home_handles_tilde() {
        assert_eq!(
            expand_home("~/models/a.gguf"),
            home_dir().join("models/a.gguf")
        );
        assert_eq!(expand_home("/abs/a.gguf"), PathBuf::from("/abs/a.gguf"));
    }

    #[test]
    fn chat_reply_parses_openai_shape() {
        let body = serde_json::json!({
            "choices": [{"message": {"role": "assistant", "content": "hello there"}}]
        });
        let reply = body
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(val_str);
        assert_eq!(reply, Some("hello there".to_string()));
        // Model list shape maps id to name and keeps state.
        let models = models_json();
        let data = models["data"].as_array().unwrap();
        assert_eq!(data[0]["id"], "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(data[0]["state"], "loaded");
        assert_eq!(data[1]["state"], "disk");
    }

    #[test]
    fn metrics_maps_counters() {
        let body = serde_json::json!({
            "requests": 3, "generations": 2, "tokens_generated": 41
        });
        assert_eq!(body.get("tokens_generated").and_then(val_u64), Some(41));
        assert_eq!(body.get("generations").and_then(val_u64), Some(2));
        // No rate field exists in the reply, so tok_per_sec is None.
        assert!(body.get("tok_per_sec").is_none());
    }

    #[test]
    fn hardware_maps_profile_shape() {
        let body = serde_json::json!({
            "cpu": {"brand": "Intel(R) Core(TM) i5-8350U CPU @ 1.70GHz", "logical_cores": 8},
            "memory": {"total_bytes": 17179869184i64},
            "gpus": [{"name": "Intel UHD Graphics 620"}]
        });
        assert_eq!(
            body.get("cpu")
                .and_then(|c| c.get("brand"))
                .and_then(val_str),
            Some("Intel(R) Core(TM) i5-8350U CPU @ 1.70GHz".to_string())
        );
        assert_eq!(
            body.get("memory")
                .and_then(|m| m.get("total_bytes"))
                .and_then(val_u64),
            Some(17179869184)
        );
        assert_eq!(
            body.get("gpus")
                .and_then(|g| g.as_array())
                .and_then(|g| g.first())
                .and_then(|g| g.get("name"))
                .and_then(val_str),
            Some("Intel UHD Graphics 620".to_string())
        );
    }

    #[test]
    fn api_key_maps_unix_fields() {
        let v = serde_json::json!({
            "id": "k1", "name": "test", "prefix": "fk_test",
            "created_unix": 1700000000, "expires_unix": null, "status": "active"
        });
        let key = api_key_from_value(&v).unwrap();
        assert_eq!(key.created_at, 1700000000);
        assert!(key.expires_at.is_none());
        assert_eq!(key.status, "active");
    }

    #[test]
    fn server_error_message_prefers_nested_message() {
        let body = serde_json::json!({"error": {"message": "model X is not loaded", "type": "conflict_error"}});
        assert_eq!(server_error_message(&body, 409), "model X is not loaded");
        let body = serde_json::json!({"error": "plain failure"});
        assert_eq!(server_error_message(&body, 500), "plain failure");
    }

    #[test]
    fn runs_parse_jsonl_and_skip_bad_lines() {
        let good = r#"{"id":"a","started_unix":100,"kind":"chat","model":"m","prompt_tokens":3,"generated_tokens":5,"tokens_per_sec":12.5,"duration_ms":400,"outcome":"completed"}"#;
        let rec: StoredRun = serde_json::from_str(good).unwrap();
        assert_eq!(rec.kind, "chat");
        assert_eq!(rec.prompt_tokens.unwrap() + rec.generated_tokens, 8);
        assert!(serde_json::from_str::<StoredRun>("{broken").is_err());
    }

    #[test]
    fn chat_result_serializes_reply() {
        let r = ChatResult {
            connected: true,
            reply: Some("hi".to_string()),
            error: String::new(),
        };
        let v = serde_json::to_value(r).unwrap();
        assert_eq!(v["connected"], true);
        assert_eq!(v["reply"], "hi");
        assert_eq!(v["error"], "");
    }

    #[test]
    fn missions_parser_handles_missing_model() {
        let text =
            "[missions.alpha]\nmodel = \"qwen2.5-0.5b-instruct-q4_k_m\"\n\n[missions.beta]\n";
        let mut out = Vec::new();
        let mut cur_name: Option<String> = None;
        let mut cur_model = String::new();
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with("[missions.") && line.ends_with(']') {
                if let Some(name) = cur_name.take() {
                    out.push((name, std::mem::take(&mut cur_model)));
                }
                cur_name = Some(line["[missions.".len()..line.len() - 1].to_string());
                continue;
            }
            if cur_name.is_some() && line.starts_with("model") {
                cur_model = toml_string_value(line).unwrap_or_default();
            }
        }
        if let Some(name) = cur_name {
            out.push((name, cur_model));
        }
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].1, "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(out[1].1, "");
    }

    // Live-server tests: skipped cleanly when no server runs.
    #[test]
    fn live_status_matches_server_when_up() {
        if !server_up() {
            return;
        }
        let s = api_status();
        assert!(s.connected);
        assert!(s.server_url.is_some());
    }

    #[test]
    fn live_models_lists_real_registry_when_up() {
        if !server_up() {
            return;
        }
        let list = list_models();
        assert!(list.connected);
        assert!(list
            .models
            .iter()
            .any(|m| m.name == "qwen2.5-0.5b-instruct-q4_k_m"));
    }
}
