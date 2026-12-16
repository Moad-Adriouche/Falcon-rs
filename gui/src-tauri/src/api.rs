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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MODEL_DIR: &str = "~/.local/share/falcon/models";

// Per-account subdir, or None signed out. Account data must never
// fall back to the shared dir: signed-out callers get empty results.
fn account_subdir(name: &str) -> Option<PathBuf> {
    session::require_account_data_dir()
        .ok()
        .map(|dir| dir.join(name))
}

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

// Richer hardware view for the engines page and the model
// suggestion. `vulkan_proven` is true only when the server
// reports a GPU whose proven acceleration APIs include Vulkan;
// a Vulkan loader or a GPU name alone is not proof of offload.
#[derive(Debug, Clone, Default)]
pub struct HardwareProfileInfo {
    pub connected: bool,
    pub cpu_brand: Option<String>,
    pub logical_cores: Option<u64>,
    pub physical_cores: Option<u64>,
    pub ram_bytes: Option<u64>,
    pub gpu_names: Vec<String>,
    pub vulkan_proven: bool,
    pub vulkan_loader_present: bool,
}

// One suggested model. Sizes are the published GGUF file sizes,
// rounded to two decimals; nothing here downloads anything.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SuggestedModel {
    pub name: String,
    pub repo: String,
    pub file: String,
    pub size_gb: f64,
    pub quant: String,
    pub reason: String,
    pub pull_command: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSuggestion {
    pub tier: String,
    pub ram_gb: f64,
    pub cpu: Option<String>,
    pub logical_cores: Option<u64>,
    pub hardware_source: String,
    pub recommendation: SuggestedModel,
    pub alternatives: Vec<SuggestedModel>,
    pub floor_note: String,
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
    // True when `reply` is present but cut off (token limit or a
    // cancelled generation), so the UI never shows it as complete.
    pub incomplete: bool,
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

/// In-flight streaming chat that the Stop button can cancel.
/// One GUI window streams one reply at a time in practice; the
/// registry still keys by conversation id so a cancel for a
/// different conversation never stops the wrong reply. Setting
/// the flag makes the stream reader stop at the next SSE line
/// and drop the connection, which the server treats as a
/// disconnect and cancels generation (v0.0.5 behaviour).
static CHAT_CANCEL: Mutex<Option<(String, std::sync::Arc<AtomicBool>)>> = Mutex::new(None);

fn register_chat_cancel(conversation_id: Option<&str>) -> std::sync::Arc<AtomicBool> {
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    if let Ok(mut slot) = CHAT_CANCEL.lock() {
        *slot = Some((
            conversation_id.unwrap_or_default().to_string(),
            flag.clone(),
        ));
    }
    flag
}

fn clear_chat_cancel(flag: &std::sync::Arc<AtomicBool>) {
    if let Ok(mut slot) = CHAT_CANCEL.lock() {
        if slot
            .as_ref()
            .map(|(_, f)| std::sync::Arc::ptr_eq(f, flag))
            .unwrap_or(false)
        {
            *slot = None;
        }
    }
}

/// Cancel the in-flight streamed reply for `conversation_id`
/// (empty id cancels whatever is streaming, for a brand-new
/// chat whose id is not assigned yet). Returns true only when
/// a matching stream was actually signalled.
pub fn cancel_chat(conversation_id: &str) -> bool {
    if let Ok(slot) = CHAT_CANCEL.lock() {
        if let Some((id, flag)) = slot.as_ref() {
            if conversation_id.is_empty() || id.is_empty() || id == conversation_id {
                flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
    }
    false
}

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

// Chat timeouts. A generation on the target CPU can run for
// minutes, so chat never gets a total-duration cap that could cut
// a live reply. Streaming uses an idle limit instead: the per-read
// timeout restarts on every chunk, so only a stream that sends
// nothing for the whole window counts as dead. The window is wide
// because prompt processing sends no bytes at all until the first
// token, and a long history on a slow CPU takes minutes there.
const CHAT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const CHAT_SEND_TIMEOUT: Duration = Duration::from_secs(60);
const CHAT_STREAM_HEADERS_TIMEOUT: Duration = Duration::from_secs(60);
const CHAT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
// Non-streaming chat sends no headers until the reply is done, so
// there is no idle signal to watch. The wait gets a ceiling far
// beyond any real generation instead of the old 120 s cap.
const CHAT_NONSTREAM_WAIT_TIMEOUT: Duration = Duration::from_secs(3600);
const CHAT_NONSTREAM_BODY_TIMEOUT: Duration = Duration::from_secs(60);

fn chat_stream_agent() -> ureq::Agent {
    chat_stream_agent_with_idle(CHAT_STREAM_IDLE_TIMEOUT)
}

fn chat_stream_agent_with_idle(idle: Duration) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_connect(Some(CHAT_CONNECT_TIMEOUT))
            .timeout_send_request(Some(CHAT_CONNECT_TIMEOUT))
            .timeout_send_body(Some(CHAT_SEND_TIMEOUT))
            .timeout_recv_response(Some(CHAT_STREAM_HEADERS_TIMEOUT))
            .timeout_per_read(Some(idle))
            .http_status_as_error(false)
            .build(),
    )
}

fn chat_agent() -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_connect(Some(CHAT_CONNECT_TIMEOUT))
            .timeout_send_request(Some(CHAT_CONNECT_TIMEOUT))
            .timeout_send_body(Some(CHAT_SEND_TIMEOUT))
            .timeout_recv_response(Some(CHAT_NONSTREAM_WAIT_TIMEOUT))
            .timeout_recv_body(Some(CHAT_NONSTREAM_BODY_TIMEOUT))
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
// Account-captured: the async command passes the
// account that was signed in when it started, so a sign-out or
// account switch mid-delete cannot clear another account's
// last/default model prefs.
pub fn delete_model_for_account(name: &str, account: Option<&str>) -> Result<(), String> {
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
    crate::backend::forget_model_for_account(name, account);
    Ok(())
}

// Delete conversation files by id. Ids are validated like the
// persist path does, so no id can escape the conversations dir.
// Returns the ids actually deleted.
pub fn delete_conversations(ids: &[String]) -> Vec<String> {
    let Some(dir) = account_subdir("conversations") else {
        return Vec::new();
    };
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
    let Some(dir) = account_subdir("conversations") else {
        return Vec::new();
    };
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
    let profile = hardware_profile();
    HardwareInfo {
        connected: profile.connected,
        cpu: profile.cpu_brand,
        gpu: profile.gpu_names.into_iter().next(),
        ram_bytes: profile.ram_bytes,
    }
}

// Parse a /hardware body (the HardwareProfile shape: cpu.brand,
// cpu logical/physical cores, memory.total_bytes, gpus[].name,
// gpus[].apis, vulkan_loader_present) into the flat view above.
fn parse_hardware_profile(body: &serde_json::Value) -> HardwareProfileInfo {
    let cpu = body.get("cpu");
    let gpus = body
        .get("gpus")
        .and_then(|g| g.as_array())
        .cloned()
        .unwrap_or_default();
    let gpu_names = gpus
        .iter()
        .filter_map(|g| g.get("name").and_then(val_str))
        .collect();
    // Proven offload only: an "apis" entry naming Vulkan. The
    // loader flag and a GPU name do not prove a usable device.
    let vulkan_proven = gpus.iter().any(|g| {
        g.get("apis")
            .and_then(|a| a.as_array())
            .map(|apis| {
                apis.iter()
                    .any(|api| api.as_str() == Some("Vulkan") || api.as_str() == Some("vulkan"))
            })
            .unwrap_or(false)
    });
    HardwareProfileInfo {
        connected: true,
        cpu_brand: cpu.and_then(|c| c.get("brand")).and_then(val_str),
        logical_cores: cpu.and_then(|c| c.get("logical_cores")).and_then(val_u64),
        physical_cores: cpu.and_then(|c| c.get("physical_cores")).and_then(val_u64),
        ram_bytes: body
            .get("memory")
            .and_then(|m| m.get("total_bytes"))
            .and_then(val_u64),
        gpu_names,
        vulkan_proven,
        vulkan_loader_present: body
            .get("vulkan_loader_present")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    }
}

// Hardware as the running server reports it. Disconnected (the
// default profile) when no server answers; callers that need a
// machine view before the backend starts use local_hardware().
pub fn hardware_profile() -> HardwareProfileInfo {
    match get_json(&format!("{}/hardware", base()), 5) {
        Ok((200, body)) => parse_hardware_profile(&body),
        _ => HardwareProfileInfo::default(),
    }
}

// Local fallback from /proc, so the model suggestion works
// before `falcon serve` is up. Linux only; elsewhere this
// returns the empty profile and the suggestion stays at the
// safe floor tier. It never claims a GPU or Vulkan support.
pub fn local_hardware() -> HardwareProfileInfo {
    parse_local_hardware(
        std::fs::read_to_string("/proc/meminfo").ok().as_deref(),
        std::fs::read_to_string("/proc/cpuinfo").ok().as_deref(),
    )
}

fn parse_local_hardware(meminfo: Option<&str>, cpuinfo: Option<&str>) -> HardwareProfileInfo {
    let mut profile = HardwareProfileInfo::default();
    if let Some(text) = meminfo {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                // "MemTotal:       16384000 kB"
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok())
                {
                    profile.ram_bytes = Some(kb * 1024);
                }
            }
        }
    }
    if let Some(text) = cpuinfo {
        let mut processors = 0u64;
        for line in text.lines() {
            if line.starts_with("processor") {
                processors += 1;
            } else if profile.cpu_brand.is_none() && line.starts_with("model name") {
                if let Some((_, value)) = line.split_once(':') {
                    let brand = value.trim();
                    if !brand.is_empty() {
                        profile.cpu_brand = Some(brand.to_string());
                    }
                }
            } else if profile.physical_cores.is_none() && line.starts_with("cpu cores") {
                profile.physical_cores = line
                    .split_once(':')
                    .and_then(|(_, v)| v.trim().parse::<u64>().ok());
            }
        }
        if processors > 0 {
            profile.logical_cores = Some(processors);
        }
    }
    profile
}

// --- model suggestion ---
//
// Tier table by reported RAM (GiB), with thresholds below the
// nominal size because a 16 GB machine reports about 15.4 GiB
// of usable memory: floor under 6, small under 12 (8 GB class),
// medium under 24 (16 GB class), large from 24 (32 GB class).
// A dual-core machine is capped at the small tier however much
// RAM it has, and unknown RAM gets the floor pick. Every pick
// is Q4_K_M and runs CPU-only; the suggestion never downloads.

fn suggested(name: &str, repo: &str, file: &str, size_gb: f64, reason: &str) -> SuggestedModel {
    SuggestedModel {
        name: name.to_string(),
        repo: repo.to_string(),
        file: file.to_string(),
        size_gb,
        quant: "Q4_K_M".to_string(),
        reason: reason.to_string(),
        pull_command: format!("falcon pull {repo}/{file}"),
    }
}

fn model_05b(reason: &str) -> SuggestedModel {
    suggested(
        "Qwen2.5-0.5B-Instruct",
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        0.49,
        reason,
    )
}

fn model_15b(reason: &str) -> SuggestedModel {
    suggested(
        "Qwen2.5-1.5B-Instruct",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        0.99,
        reason,
    )
}

fn model_3b(reason: &str) -> SuggestedModel {
    suggested(
        "Qwen2.5-3B-Instruct",
        "bartowski/Qwen2.5-3B-Instruct-GGUF",
        "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        1.93,
        reason,
    )
}

fn model_coder_3b(reason: &str) -> SuggestedModel {
    suggested(
        "Qwen2.5-Coder-3B-Instruct",
        "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
        "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        1.93,
        reason,
    )
}

fn model_7b(reason: &str) -> SuggestedModel {
    suggested(
        "Qwen2.5-7B-Instruct",
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        4.68,
        reason,
    )
}

// Pure tier pick, kept separate from hardware reading so the
// table is unit tested including the floor.
pub fn suggest_model(
    ram_gb: f64,
    cpu: Option<String>,
    logical_cores: Option<u64>,
    hardware_source: &str,
) -> ModelSuggestion {
    let dual_core = logical_cores.map(|c| c <= 2).unwrap_or(false);
    let (tier, recommendation, alternatives) = if ram_gb < 6.0 {
        (
            "floor",
            model_05b(
                "Smallest proven pick: fits a 4 GB dual-core machine with no GPU and leaves room for the OS and GUI.",
            ),
            vec![model_15b(
                "Better answers if RAM stays free, still small enough for the floor tier.",
            )],
        )
    } else if ram_gb < 12.0 || dual_core {
        (
            "small",
            model_15b(if dual_core && ram_gb >= 12.0 {
                "RAM is ample but the CPU has two cores or fewer, so a 1.5B model keeps replies responsive."
            } else {
                "Fits an 8 GB machine comfortably and stays responsive on a modest CPU."
            }),
            vec![
                model_3b("Better quality on 8 GB if slower replies are acceptable."),
                model_05b("Fastest option when memory or CPU is tight."),
            ],
        )
    } else if ram_gb < 24.0 {
        (
            "medium",
            model_3b(
                "Best speed and quality balance for a 16 GB CPU-only machine; about 3.3 GB of RAM at 8K context.",
            ),
            vec![
                model_coder_3b(
                    "Same size as the recommendation, tuned for code instead of general chat.",
                ),
                model_15b("Faster replies with lower quality."),
            ],
        )
    } else {
        (
            "large",
            model_7b(
                "A 32 GB machine holds the 7B weights and a long context with headroom to spare.",
            ),
            vec![
                model_3b("Much faster on CPU, with a quality step down."),
                model_coder_3b("Code-tuned option at the faster 3B size."),
            ],
        )
    };
    let floor_note = if ram_gb <= 0.0 {
        "RAM could not be read, so this is the safe floor pick for a 4 GB dual-core machine with no GPU. Nothing is downloaded automatically: run the pull command yourself when ready."
            .to_string()
    } else {
        "Every tier runs CPU-only, so no GPU is required; the floor pick targets 4 GB of RAM and a dual-core CPU. Nothing is downloaded automatically: run the pull command yourself when ready."
            .to_string()
    };
    ModelSuggestion {
        tier: tier.to_string(),
        ram_gb: (ram_gb * 10.0).round() / 10.0,
        cpu,
        logical_cores,
        hardware_source: hardware_source.to_string(),
        recommendation,
        alternatives,
        floor_note,
    }
}

// Suggestion from live hardware: the server profile when the
// backend answers with a RAM figure, else the local /proc read.
pub fn model_suggestion() -> ModelSuggestion {
    let server = hardware_profile();
    if server.connected && server.ram_bytes.is_some() {
        let ram_gb = server.ram_bytes.unwrap_or(0) as f64 / 1_073_741_824.0;
        return suggest_model(
            ram_gb,
            server.cpu_brand,
            server.logical_cores,
            "falcon serve /hardware",
        );
    }
    let local = local_hardware();
    let ram_gb = local.ram_bytes.unwrap_or(0) as f64 / 1_073_741_824.0;
    suggest_model(
        ram_gb,
        local.cpu_brand,
        local.logical_cores,
        "local /proc (backend not running)",
    )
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
    let dir = account_subdir("conversations");
    let mut convs: Vec<Conversation> = Vec::new();
    if let Some(entries) = dir.as_deref().and_then(|d| std::fs::read_dir(d).ok()) {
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

/// One conversation with its messages, for reopening in chat.
/// Reads the signed-in account's file; an unknown or malformed
/// id is an error, never another account's data.
#[derive(Serialize)]
pub struct ConversationDetail {
    pub id: String,
    pub title: String,
    pub model: String,
    pub messages: Vec<ConversationMessage>,
}

#[derive(Serialize)]
pub struct ConversationMessage {
    pub role: String,
    pub content: String,
    pub incomplete: bool,
}

pub fn get_conversation(id: &str) -> Result<ConversationDetail, String> {
    if !valid_conv_id(id) {
        return Err("invalid conversation id".to_string());
    }
    let dir = account_subdir("conversations").ok_or_else(|| "not signed in".to_string())?;
    let path = dir.join(format!("{id}.json"));
    let text =
        std::fs::read_to_string(&path).map_err(|_| format!("conversation '{id}' not found"))?;
    let file: StoredConversationFile =
        serde_json::from_str(&text).map_err(|e| format!("conversation file is corrupt: {e}"))?;
    Ok(ConversationDetail {
        id: file.id,
        title: file.title,
        model: file.model,
        messages: file
            .messages
            .into_iter()
            .map(|m| ConversationMessage {
                role: m.role,
                content: m.content,
                incomplete: m.incomplete,
            })
            .collect(),
    })
}

pub fn list_projects() -> ProjectList {
    let up = server_up();
    let dir = account_subdir("projects");
    let mut projects: Vec<Project> = Vec::new();
    if let Some(entries) = dir.as_deref().and_then(|d| std::fs::read_dir(d).ok()) {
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

// Mission names from the falcon config, without a server round
// trip. Missions live in config.toml ([missions.<name>]); the
// serve API has no mission endpoint.
pub(crate) fn configured_mission_ids() -> Vec<String> {
    read_missions().into_iter().map(|m| m.id).collect()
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
    let path = account_subdir("runs.jsonl");
    let mut runs: Vec<Run> = Vec::new();
    if let Some(text) = path
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
    {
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

// Why a reply that arrived is still not a finished reply, from the
// server finish_reason. "stop" is a natural end; anything else the
// server names means the text was cut short.
fn incomplete_reason_for_finish(finish_reason: Option<&str>) -> Option<String> {
    match finish_reason {
        Some("length") => Some("Reply cut off at the token limit.".to_string()),
        Some("cancelled") => Some("Reply cut off: generation was cancelled.".to_string()),
        _ => None,
    }
}

// Account-captured, same reason as delete_model: the
// saved exchange belongs to the account that asked, even if
// the session changes while the reply is generating. None
// means whoever is signed in when the reply lands.
pub fn send_chat_for_account(
    model: &str,
    messages: &[ChatMessage],
    conversation_id: Option<&str>,
    account: Option<&str>,
) -> ChatResult {
    let url = format!("{}/v1/chat/completions", base());
    let resp = chat_agent().post(&url).send_json(serde_json::json!({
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
                incomplete: false,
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
                incomplete: false,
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
            incomplete: false,
        };
    }
    let choice = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first());
    let reply = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(val_str);
    let Some(reply) = reply else {
        return ChatResult {
            connected: true,
            reply: None,
            error: "server reply had no message content".to_string(),
            incomplete: false,
        };
    };
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|f| f.as_str());
    let cut_off = incomplete_reason_for_finish(finish);
    persist_chat_exchange_marked_for_account(
        account,
        model,
        conversation_id,
        messages,
        &reply,
        cut_off.as_deref(),
    );
    ChatResult {
        connected: true,
        reply: Some(reply),
        error: cut_off.clone().unwrap_or_default(),
        incomplete: cut_off.is_some(),
    }
}

// Outcome of one streamed reply. `incomplete_reason` is set when
// the stream ended without a finished reply: a server error event,
// a dropped or idle-timed-out connection, EOF before "[DONE]", or
// a finish_reason that says the text was cut short. The partial
// text is kept in `reply` so it can be shown and saved as what it
// is, never as a complete answer.
pub struct ChatStreamOutcome {
    pub reply: String,
    pub incomplete_reason: Option<String>,
}

// Read SSE lines until "[DONE]", EOF or a read failure, handing
// each delta chunk to `on_delta`. Pure over the reader so tests
// can feed it canned streams.
fn read_chat_stream<R: BufRead>(
    reader: R,
    idle: Duration,
    on_delta: &mut dyn FnMut(&str),
) -> ChatStreamOutcome {
    read_chat_stream_cancellable(reader, idle, on_delta, None)
}

fn read_chat_stream_cancellable<R: BufRead>(
    reader: R,
    idle: Duration,
    on_delta: &mut dyn FnMut(&str),
    cancel: Option<&AtomicBool>,
) -> ChatStreamOutcome {
    let mut full = String::new();
    let mut saw_done = false;
    let mut server_error: Option<String> = None;
    let mut finish_reason: Option<String> = None;
    let mut read_error: Option<String> = None;
    let mut event_name = String::new();
    let mut stopped_by_user = false;
    for line in reader.lines() {
        if cancel.map(|f| f.load(Ordering::SeqCst)).unwrap_or(false) {
            stopped_by_user = true;
            break;
        }
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                read_error = Some(e.to_string());
                break;
            }
        };
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            event_name.clear();
            continue;
        }
        if let Some(name) = line.strip_prefix("event:") {
            event_name = name.trim().to_string();
            continue;
        }
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        if data.is_empty() {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<serde_json::Value>(data) else {
            // An error event with a non-JSON body still counts.
            if event_name == "error" && server_error.is_none() {
                server_error = Some(data.to_string());
            }
            continue;
        };
        // The server reports a failed generation as an SSE error
        // event, then still closes with "[DONE]". That close must
        // not turn the partial text into a success.
        if let Some(err) = chunk.get("error") {
            if server_error.is_none() {
                server_error = Some(
                    err.get("message")
                        .and_then(|m| m.as_str())
                        .or_else(|| err.as_str())
                        .unwrap_or("generation failed")
                        .to_string(),
                );
            }
            continue;
        }
        if event_name == "error" && server_error.is_none() {
            server_error = Some("generation failed".to_string());
            continue;
        }
        let choice = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first());
        if let Some(reason) = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(|f| f.as_str())
        {
            finish_reason = Some(reason.to_string());
        }
        if let Some(delta) = choice
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(val_str)
        {
            full.push_str(&delta);
            on_delta(&delta);
        }
    }
    let incomplete_reason = if stopped_by_user {
        Some("Stopped by user.".to_string())
    } else if let Some(msg) = server_error {
        Some(format!("Reply cut off: {msg}"))
    } else if let Some(e) = read_error {
        if e.to_lowercase().contains("timeout") || e.to_lowercase().contains("timed out") {
            Some(format!(
                "Reply cut off: no data from the server for {} seconds.",
                idle.as_secs()
            ))
        } else {
            Some(format!("Reply cut off: the stream stopped ({e})."))
        }
    } else if !saw_done {
        Some("Reply cut off: the stream ended before it finished.".to_string())
    } else {
        incomplete_reason_for_finish(finish_reason.as_deref())
    };
    ChatStreamOutcome {
        reply: full,
        incomplete_reason,
    }
}

// One streaming request against `url` with a ready agent. Err is
// only for failures before a stream exists (unreachable server,
// HTTP error status); a stream that starts and then fails comes
// back as an outcome with `incomplete_reason` set.
fn stream_chat_from(
    url: &str,
    agent: ureq::Agent,
    idle: Duration,
    model: &str,
    messages: &[ChatMessage],
    on_delta: &mut dyn FnMut(&str),
) -> Result<ChatStreamOutcome, String> {
    stream_chat_from_cancellable(url, agent, idle, model, messages, on_delta, None)
}

#[allow(clippy::too_many_arguments)]
fn stream_chat_from_cancellable(
    url: &str,
    agent: ureq::Agent,
    idle: Duration,
    model: &str,
    messages: &[ChatMessage],
    on_delta: &mut dyn FnMut(&str),
    cancel: Option<&AtomicBool>,
) -> Result<ChatStreamOutcome, String> {
    let resp = agent
        .post(url)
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
    let reader = std::io::BufReader::new(resp.into_body().into_reader());
    Ok(read_chat_stream_cancellable(reader, idle, on_delta, cancel))
}

// Streaming chat with persistence: the reply is saved complete
// only when the stream finished cleanly, and saved marked
// incomplete (with the reason) when it was cut off. An empty
// reply saves nothing, as before. The caller reports
// `incomplete_reason` to the UI; it must not send a plain success
// marker for a cut-off reply.
pub fn stream_chat_outcome_for_account(
    model: &str,
    messages: &[ChatMessage],
    conversation_id: Option<&str>,
    account: Option<&str>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<ChatStreamOutcome, String> {
    let url = format!("{}/v1/chat/completions", base());
    let cancel_flag = register_chat_cancel(conversation_id);
    let outcome = stream_chat_from_cancellable(
        &url,
        chat_stream_agent(),
        CHAT_STREAM_IDLE_TIMEOUT,
        model,
        messages,
        on_delta,
        Some(&cancel_flag),
    );
    clear_chat_cancel(&cancel_flag);
    let outcome = outcome?;
    if !outcome.reply.is_empty() {
        persist_chat_exchange_marked_for_account(
            account,
            model,
            conversation_id,
            messages,
            &outcome.reply,
            outcome.incomplete_reason.as_deref(),
        );
    }
    Ok(outcome)
}

// Streaming chat without persistence, kept for the current command
// wrapper. A cut-off stream is an Err here, so the partial text
// (already shown through `on_delta`) is never persisted or
// reported as a finished reply.
pub fn stream_chat(
    model: &str,
    messages: &[ChatMessage],
    on_delta: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", base());
    let outcome = stream_chat_from(
        &url,
        chat_stream_agent(),
        CHAT_STREAM_IDLE_TIMEOUT,
        model,
        messages,
        on_delta,
    )?;
    match outcome.incomplete_reason {
        Some(reason) => Err(reason),
        None => Ok(outcome.reply),
    }
}

// --- chat persistence (same format as falcon-history) ---

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Serialize, Deserialize, Clone)]
struct StoredMessage {
    role: String,
    content: String,
    // Set only on an assistant reply that was cut off, with the
    // reason next to it. Absent on complete messages, so old
    // conversation files and the CLI history reader (which ignores
    // unknown fields) keep working unchanged.
    #[serde(default, skip_serializing_if = "is_false")]
    incomplete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    incomplete_reason: Option<String>,
}

impl StoredMessage {
    fn plain(role: &str, content: &str) -> Self {
        StoredMessage {
            role: role.to_string(),
            content: content.to_string(),
            incomplete: false,
            incomplete_reason: None,
        }
    }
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
    persist_chat_exchange_marked_for_account(None, model, conversation_id, messages, reply, None)
}

// Same save, but the assistant reply carries an incomplete mark
// when `incomplete_reason` is set, so a cut-off reply is never
// stored as a finished one.
// Save into a named account's conversations dir. The name comes
// from the session, never from IPC, and is still checked so it
// cannot escape the accounts dir. None keeps the old behaviour:
// the currently signed-in account, or no save signed out.
pub fn persist_chat_exchange_marked_for_account(
    account: Option<&str>,
    model: &str,
    conversation_id: Option<&str>,
    messages: &[ChatMessage],
    reply: &str,
    incomplete_reason: Option<&str>,
) -> Option<String> {
    let dir = match account {
        Some(name) => account_conversations_dir(name)?,
        None => account_subdir("conversations")?,
    };
    persist_chat_exchange_in(
        &dir,
        model,
        conversation_id,
        messages,
        reply,
        incomplete_reason,
    )
}

fn account_conversations_dir(username: &str) -> Option<PathBuf> {
    if username.is_empty()
        || username == "."
        || username == ".."
        || username.contains('/')
        || username.contains('\\')
    {
        return None;
    }
    Some(
        session::falcon_data_dir()
            .join("accounts")
            .join(username)
            .join("conversations"),
    )
}

fn persist_chat_exchange_in(
    dir: &Path,
    model: &str,
    conversation_id: Option<&str>,
    messages: &[ChatMessage],
    reply: &str,
    incomplete_reason: Option<&str>,
) -> Option<String> {
    if let Err(e) = std::fs::create_dir_all(dir) {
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
        // The frontend resends plain role/content history, so carry
        // any incomplete mark over from the stored copy of the
        // same message instead of silently completing it.
        messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mut stored = StoredMessage::plain(&m.role, &m.content);
                if let Some(old) = file.messages.get(i) {
                    if old.role == m.role && old.content == m.content {
                        stored.incomplete = old.incomplete;
                        stored.incomplete_reason = old.incomplete_reason.clone();
                    }
                }
                stored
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
                base.push(StoredMessage::plain(&m.role, &m.content));
            }
        }
        base
    };
    merged.push(StoredMessage {
        role: "assistant".to_string(),
        content: reply.to_string(),
        incomplete: incomplete_reason.is_some(),
        incomplete_reason: incomplete_reason.map(|r| r.to_string()),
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
            incomplete: false,
        };
        let v = serde_json::to_value(r).unwrap();
        assert_eq!(v["connected"], true);
        assert_eq!(v["reply"], "hi");
        assert_eq!(v["error"], "");
        assert_eq!(v["incomplete"], false);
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

    #[test]
    fn chat_agents_have_no_total_duration_cap() {
        let stream = chat_stream_agent();
        let t = stream.config().timeouts();
        assert_eq!(t.global, None);
        assert_eq!(t.per_call, None);
        assert_eq!(t.recv_body, None);
        assert_eq!(t.connect, Some(CHAT_CONNECT_TIMEOUT));
        assert_eq!(t.recv_response, Some(CHAT_STREAM_HEADERS_TIMEOUT));
        assert_eq!(
            stream.config().timeout_per_read(),
            Some(CHAT_STREAM_IDLE_TIMEOUT)
        );
        let plain = chat_agent();
        let t = plain.config().timeouts();
        assert_eq!(t.global, None);
        assert_eq!(t.per_call, None);
        assert_eq!(t.connect, Some(CHAT_CONNECT_TIMEOUT));
        assert_eq!(t.recv_response, Some(CHAT_NONSTREAM_WAIT_TIMEOUT));
        assert_eq!(plain.config().timeout_per_read(), None);
    }

    fn sse_delta(text: &str) -> String {
        format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n"
        )
    }

    #[test]
    fn stream_parser_marks_cut_off_replies() {
        let idle = Duration::from_secs(300);
        // Clean finish: final chunk, then [DONE].
        let wire = format!(
            "{}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
            sse_delta("hello")
        );
        let mut seen = String::new();
        let out = read_chat_stream(std::io::Cursor::new(wire), idle, &mut |d| seen.push_str(d));
        assert_eq!(out.reply, "hello");
        assert_eq!(seen, "hello");
        assert_eq!(out.incomplete_reason, None);

        // Server error event, then [DONE]: still incomplete, and
        // the partial text survives for display.
        let wire = format!(
            "{}event: error\ndata: {{\"error\":{{\"message\":\"backend died\",\"type\":\"internal_error\"}}}}\n\ndata: [DONE]\n\n",
            sse_delta("part")
        );
        let out = read_chat_stream(std::io::Cursor::new(wire), idle, &mut |_| {});
        assert_eq!(out.reply, "part");
        assert_eq!(
            out.incomplete_reason.as_deref(),
            Some("Reply cut off: backend died")
        );

        // EOF before [DONE]: incomplete, never a success.
        let out = read_chat_stream(std::io::Cursor::new(sse_delta("half")), idle, &mut |_| {});
        assert_eq!(out.reply, "half");
        assert!(out
            .incomplete_reason
            .as_deref()
            .unwrap()
            .contains("ended before it finished"));

        // Token limit finish: text arrived, reply still cut off.
        let wire = format!(
            "{}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"length\"}}]}}\n\ndata: [DONE]\n\n",
            sse_delta("long")
        );
        let out = read_chat_stream(std::io::Cursor::new(wire), idle, &mut |_| {});
        assert_eq!(
            out.incomplete_reason.as_deref(),
            Some("Reply cut off at the token limit.")
        );
    }

    // Tiny fake SSE server on loopback: sends each chunk after its
    // delay, then closes. Returns the chat URL.
    fn fake_sse_server(chunks: Vec<(Duration, String)>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let Ok((mut sock, _)) = listener.accept() else {
                return;
            };
            let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
            // Drain the request headers and body before answering.
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match sock.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        req.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&req);
                        if let Some(head_end) = text.find("\r\n\r\n") {
                            let want: usize = text[..head_end]
                                .lines()
                                .find_map(|l| {
                                    l.to_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse().ok())
                                })
                                .unwrap_or(0);
                            if req.len() >= head_end + 4 + want {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = sock.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            for (delay, data) in chunks {
                std::thread::sleep(delay);
                let frame = format!("{:x}\r\n{}\r\n", data.len(), data);
                if sock.write_all(frame.as_bytes()).is_err() {
                    return;
                }
                let _ = sock.flush();
            }
            let _ = sock.write_all(b"0\r\n\r\n");
            let _ = sock.flush();
        });
        format!("http://{addr}/v1/chat/completions")
    }

    fn one_user_msg() -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }]
    }

    #[test]
    fn slow_drip_stream_is_not_cut_by_total_duration() {
        // Idle limit 500 ms, chunks every 200 ms, total run well
        // past the idle limit. A total cap at the idle value (the
        // old design, scaled down) would cut this; per-read idle
        // must not.
        let idle = Duration::from_millis(500);
        let mut chunks: Vec<(Duration, String)> = (0..8)
            .map(|_| (Duration::from_millis(200), sse_delta("tok ")))
            .collect();
        chunks.push((
            Duration::from_millis(200),
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                .to_string(),
        ));
        let url = fake_sse_server(chunks);
        let started = std::time::Instant::now();
        let mut seen = String::new();
        let out = stream_chat_from(
            &url,
            chat_stream_agent_with_idle(idle),
            idle,
            "m",
            &one_user_msg(),
            &mut |d| seen.push_str(d),
        )
        .unwrap();
        assert!(started.elapsed() > idle * 3, "drip really ran long");
        assert_eq!(out.incomplete_reason, None);
        assert_eq!(out.reply, "tok ".repeat(8));
        assert_eq!(seen, out.reply);
    }

    #[test]
    fn stalled_stream_is_cut_by_idle_timeout() {
        let idle = Duration::from_millis(400);
        let url = fake_sse_server(vec![
            (Duration::ZERO, sse_delta("partial")),
            (Duration::from_secs(3), "data: [DONE]\n\n".to_string()),
        ]);
        let started = std::time::Instant::now();
        let out = stream_chat_from(
            &url,
            chat_stream_agent_with_idle(idle),
            idle,
            "m",
            &one_user_msg(),
            &mut |_| {},
        )
        .unwrap();
        // Detected by the idle limit, not by waiting out the stall.
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(out.reply, "partial");
        let reason = out.incomplete_reason.expect("stalled stream is incomplete");
        assert!(reason.contains("Reply cut off"), "{reason}");
    }

    #[test]
    fn truncated_reply_persists_marked_incomplete() {
        let dir = std::env::temp_dir().join(format!("falcon-gui-test-{}", new_id()));
        let conv_dir = dir.join("conversations");
        let msgs = one_user_msg();
        let id = persist_chat_exchange_in(
            &conv_dir,
            "m",
            Some("testconv1"),
            &msgs,
            "half an answer",
            Some("Reply cut off: backend died"),
        )
        .unwrap();
        let text = std::fs::read_to_string(conv_dir.join(format!("{id}.json"))).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&text).unwrap();
        let last = saved["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(last["content"], "half an answer");
        assert_eq!(last["incomplete"], true);
        assert_eq!(last["incomplete_reason"], "Reply cut off: backend died");

        // Next exchange resends plain history including that reply;
        // the mark must survive, and the new complete reply must
        // carry no mark.
        let history = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "half an answer".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "again".to_string(),
            },
        ];
        persist_chat_exchange_in(&conv_dir, "m", Some("testconv1"), &history, "full", None)
            .unwrap();
        let text = std::fs::read_to_string(conv_dir.join("testconv1.json")).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&text).unwrap();
        let messages = saved["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1]["incomplete"], true);
        assert!(messages[3].get("incomplete").is_none());
        assert!(messages[3].get("incomplete_reason").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn suggestion_floor_tier_for_4gb_dual_core() {
        let s = suggest_model(4.0, Some("old cpu".to_string()), Some(2), "test");
        assert_eq!(s.tier, "floor");
        assert_eq!(s.recommendation.name, "Qwen2.5-0.5B-Instruct");
        assert_eq!(s.recommendation.quant, "Q4_K_M");
        assert_eq!(
            s.recommendation.pull_command,
            "falcon pull bartowski/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        );
        assert_eq!(s.alternatives[0].name, "Qwen2.5-1.5B-Instruct");
        assert!(s.floor_note.contains("Nothing is downloaded automatically"));
    }

    #[test]
    fn suggestion_tiers_follow_ram_table() {
        let small = suggest_model(8.0, None, Some(4), "test");
        assert_eq!(small.tier, "small");
        assert_eq!(small.recommendation.name, "Qwen2.5-1.5B-Instruct");
        assert!(small
            .alternatives
            .iter()
            .any(|a| a.name == "Qwen2.5-3B-Instruct"));

        // A 16 GB machine reports about 15.4 GiB usable.
        let medium = suggest_model(15.4, None, Some(8), "test");
        assert_eq!(medium.tier, "medium");
        assert_eq!(medium.recommendation.name, "Qwen2.5-3B-Instruct");
        assert_eq!(
            medium.recommendation.repo,
            "bartowski/Qwen2.5-3B-Instruct-GGUF"
        );
        assert_eq!(medium.recommendation.size_gb, 1.93);
        assert!(medium
            .alternatives
            .iter()
            .any(|a| a.name == "Qwen2.5-Coder-3B-Instruct"));

        let large = suggest_model(32.0, None, Some(8), "test");
        assert_eq!(large.tier, "large");
        assert_eq!(large.recommendation.name, "Qwen2.5-7B-Instruct");
        assert_eq!(large.recommendation.size_gb, 4.68);
    }

    #[test]
    fn suggestion_unknown_ram_and_dual_core_stay_safe() {
        let unknown = suggest_model(0.0, None, None, "test");
        assert_eq!(unknown.tier, "floor");
        assert!(unknown.floor_note.contains("could not be read"));
        // Ample RAM does not lift a dual-core machine past small.
        let capped = suggest_model(32.0, None, Some(2), "test");
        assert_eq!(capped.tier, "small");
        assert_eq!(capped.recommendation.name, "Qwen2.5-1.5B-Instruct");
    }

    #[test]
    fn suggestion_serializes_camel_case_contract() {
        let s = suggest_model(16.0, Some("cpu".to_string()), Some(8), "test");
        let v = serde_json::to_value(&s).unwrap();
        for key in [
            "tier",
            "ramGb",
            "cpu",
            "logicalCores",
            "hardwareSource",
            "recommendation",
            "alternatives",
            "floorNote",
        ] {
            assert!(v.get(key).is_some(), "missing {key}");
        }
        for key in [
            "name",
            "repo",
            "file",
            "sizeGb",
            "quant",
            "reason",
            "pullCommand",
        ] {
            assert!(v["recommendation"].get(key).is_some(), "missing {key}");
        }
    }

    #[test]
    fn hardware_profile_requires_proven_vulkan_api() {
        let loader_only = serde_json::json!({
            "cpu": {"brand": "cpu", "logical_cores": 8, "physical_cores": 4},
            "memory": {"total_bytes": 17179869184i64},
            "gpus": [{"name": "Intel UHD Graphics 620", "apis": []}],
            "vulkan_loader_present": true
        });
        let profile = parse_hardware_profile(&loader_only);
        assert!(profile.connected);
        assert_eq!(profile.logical_cores, Some(8));
        assert_eq!(profile.gpu_names, vec!["Intel UHD Graphics 620"]);
        assert!(profile.vulkan_loader_present);
        assert!(!profile.vulkan_proven, "loader alone is not proof");

        let proven = serde_json::json!({
            "cpu": {"brand": "cpu", "logical_cores": 8},
            "memory": {"total_bytes": 17179869184i64},
            "gpus": [{"name": "Some GPU", "apis": ["Vulkan"]}],
            "vulkan_loader_present": true
        });
        assert!(parse_hardware_profile(&proven).vulkan_proven);
    }

    #[test]
    fn local_hardware_parses_proc_shapes() {
        let meminfo = "MemTotal:       16384000 kB\nMemFree: 100 kB\n";
        let cpuinfo = "processor\t: 0\nmodel name\t: Test CPU\ncpu cores\t: 4\nprocessor\t: 1\n";
        let profile = parse_local_hardware(Some(meminfo), Some(cpuinfo));
        assert!(!profile.connected);
        assert_eq!(profile.ram_bytes, Some(16384000 * 1024));
        assert_eq!(profile.cpu_brand.as_deref(), Some("Test CPU"));
        assert_eq!(profile.logical_cores, Some(2));
        assert_eq!(profile.physical_cores, Some(4));
        assert!(!profile.vulkan_proven);
        let empty = parse_local_hardware(None, None);
        assert!(empty.ram_bytes.is_none() && empty.cpu_brand.is_none());
    }

    #[test]
    fn account_conversations_dir_blocks_traversal() {
        assert!(account_conversations_dir("alice").is_some());
        assert!(account_conversations_dir("").is_none());
        assert!(account_conversations_dir("..").is_none());
        assert!(account_conversations_dir("../bob").is_none());
        assert!(account_conversations_dir("a/b").is_none());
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

    #[test]
    fn cancel_chat_signals_only_the_matching_conversation() {
        let flag = register_chat_cancel(Some("conv-a"));
        assert!(!cancel_chat("conv-b"));
        assert!(!flag.load(Ordering::SeqCst));
        assert!(cancel_chat("conv-a"));
        assert!(flag.load(Ordering::SeqCst));
        clear_chat_cancel(&flag);
        assert!(!cancel_chat("conv-a"));
    }

    #[test]
    fn get_conversation_rejects_malformed_ids() {
        assert!(get_conversation("../etc/passwd").is_err());
        assert!(get_conversation("").is_err());
        assert!(get_conversation("a/b").is_err());
    }
}
