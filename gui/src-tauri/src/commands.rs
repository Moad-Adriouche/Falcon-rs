// Tauri commands. Each one is a thin wrapper over plain logic so the
// logic itself stays framework-free.
use crate::api::{
    self, ApiKeyList, ApiKeyWithSecret, ApiStatus, ChatMessage, ChatResult, ConversationList,
    HardwareInfo, McpServerList, MetricsSnapshot, MissionList, ModelList, ProjectList, RunList,
    RuntimeStatus, StorageInfo,
};
use crate::app_info::{app_info, AppInfo};
use crate::backend;
use crate::icons::{self, DesktopIconState, InstallReport, StyleInfo};
use tauri::ipc::Channel;
use tauri::Manager;

#[tauri::command]
pub fn get_app_info() -> AppInfo {
    app_info()
}

// Backend data commands. Thin wrappers over api.rs: each one calls
// the real `falcon serve` endpoint or local store behind it.

#[tauri::command]
pub fn falcon_get_status() -> ApiStatus {
    api::api_status()
}

#[tauri::command]
pub fn falcon_list_models() -> ModelList {
    api::list_models()
}

#[tauri::command]
pub fn falcon_get_runtime() -> RuntimeStatus {
    api::runtime_status()
}

#[tauri::command]
pub fn falcon_get_hardware() -> HardwareInfo {
    api::hardware_info()
}

#[tauri::command]
pub fn falcon_get_metrics() -> MetricsSnapshot {
    api::metrics_snapshot()
}

#[tauri::command]
pub fn falcon_list_conversations() -> ConversationList {
    api::list_conversations()
}

#[tauri::command]
pub fn falcon_list_projects() -> ProjectList {
    api::list_projects()
}

#[tauri::command]
pub fn falcon_list_missions() -> MissionList {
    api::list_missions()
}

#[tauri::command]
pub fn falcon_list_mcp_servers() -> McpServerList {
    api::list_mcp_servers()
}

#[tauri::command]
pub fn falcon_list_api_keys() -> ApiKeyList {
    api::list_api_keys()
}

#[tauri::command]
pub fn falcon_list_runs() -> RunList {
    api::list_runs()
}

#[tauri::command]
pub fn falcon_get_storage() -> StorageInfo {
    api::storage_info()
}

#[tauri::command]
pub fn falcon_send_chat(
    model: String,
    messages: Vec<ChatMessage>,
    conversation_id: Option<String>,
) -> ChatResult {
    api::send_chat(&model, &messages, conversation_id.as_deref())
}

// New wrappers: load/unload and API keys go through the lifecycle
// worker's backend module (token handling lives there).
#[tauri::command]
pub fn falcon_load_model(model: String, context_tokens: Option<u32>) -> Result<String, String> {
    backend::load_model(&model, context_tokens.unwrap_or(4096))
}

#[tauri::command]
pub fn falcon_unload_model(model: String) -> Result<(), String> {
    backend::unload_model(&model)
}

#[tauri::command]
pub fn falcon_create_api_key(
    name: String,
    expires_days: Option<u32>,
) -> Result<ApiKeyWithSecret, String> {
    api::create_api_key(&name, expires_days)
}

#[tauri::command]
pub fn falcon_revoke_api_key(id: String) -> Result<(), String> {
    api::revoke_api_key(&id)
}

// Deletes are real: the model weights file and registry entry, or
// the conversation JSON files, are removed from disk. Model delete
// refuses while the server holds the model loaded.
#[tauri::command]
pub fn falcon_delete_model(model: String) -> Result<(), String> {
    api::delete_model(&model)
}

#[tauri::command]
pub fn falcon_delete_conversations(ids: Vec<String>) -> Vec<String> {
    api::delete_conversations(&ids)
}

#[tauri::command]
pub fn falcon_clear_conversations() -> Vec<String> {
    api::clear_conversations()
}

// Streaming chat: each SSE delta goes through the channel, then a
// final "[DONE]" marker. The full reply is persisted like a normal
// send. A failed stream returns the error string instead.
#[tauri::command]
pub fn falcon_send_chat_stream(
    model: String,
    messages: Vec<ChatMessage>,
    conversation_id: Option<String>,
    on_delta: Channel<String>,
) -> Result<(), String> {
    let channel = on_delta.clone();
    let result = api::stream_chat(&model, &messages, &mut |chunk| {
        let _ = channel.send(chunk.to_string());
    });
    match result {
        Ok(full) => {
            if !full.is_empty() {
                api::persist_chat_exchange(&model, conversation_id.as_deref(), &messages, &full);
            }
            let _ = on_delta.send("[DONE]".to_string());
            Ok(())
        }
        Err(e) => Err(e),
    }
}

#[tauri::command]
pub fn report_frontend_event(level: String, message: String) {
    // Frontend log/error forwarder. The bridge shim in the frontend uses
    // it to surface page errors in the Rust process output, so a headless
    // run can prove the page loads clean.
    eprintln!("[frontend:{level}] {message}");
}

#[tauri::command]
pub fn get_desktop_icon(app: tauri::AppHandle) -> DesktopIconState {
    let config_dir = app.path().app_config_dir().unwrap_or_default();
    let current = icons::read_choice(&config_dir)
        .filter(|s| icons::style_known(s))
        .unwrap_or_else(|| icons::DEFAULT_STYLE.to_string());
    DesktopIconState {
        current,
        styles: icons::STYLES
            .iter()
            .map(|s| StyleInfo {
                id: s.id.to_string(),
                label: s.label.to_string(),
            })
            .collect(),
    }
}

#[tauri::command]
pub fn set_desktop_icon(
    app: tauri::AppHandle,
    window: tauri::Window,
    style: String,
) -> Result<InstallReport, String> {
    let home = app
        .path()
        .home_dir()
        .map_err(|e| format!("cannot resolve home dir: {e}"))?;
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("cannot resolve config dir: {e}"))?;
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("cannot resolve resource dir: {e}"))?;
    let exe = std::env::current_exe().map_err(|e| format!("cannot resolve exe path: {e}"))?;
    let mut report = icons::install_desktop_icon(&style, &home, &config_dir, &resource_dir, &exe)?;
    if let Some(bytes) = icons::window_icon_bytes(&style, &resource_dir) {
        if let Some((rgba, width, height)) = icons::decode_png_rgba(&bytes) {
            if window
                .set_icon(tauri::image::Image::new_owned(rgba, width, height))
                .is_ok()
            {
                report.window_icon_applied = true;
            }
        }
    }
    Ok(report)
}
