// Tauri commands. Each one is a thin wrapper over plain logic so the
// logic itself stays framework-free.
//
// Session guard: every command here calls session::require_session()
// first, except get_app_info, report_frontend_event and
// falcon_get_status, which are on the open list in session.rs with
// the reasons. Signed out, a guarded command fails before it reads
// or writes anything; it never falls back to shared data.
//
// Blocking work (HTTP to `falcon serve`, file IO, model load,
// chat generation) runs on Tauri's blocking pool through
// backend::run_guarded_blocking, so the UI thread never waits on
// the backend. Command names, arguments and results are
// unchanged by that; only the waiting moved off the window.
use crate::api::{
    self, ApiKeyList, ApiKeyWithSecret, ApiStatus, ChatMessage, ChatResult, ConversationDetail,
    HardwareInfo, MetricsSnapshot, MissionList, ModelList, ModelSuggestion, RunList, RuntimeStatus,
    StorageInfo,
};
use crate::app_info::{app_info, AppInfo};
use crate::backend::{
    self, run_blocking, run_guarded_blocking, AccelerationState, EngineList, MissionAssignment,
};
use crate::backup::{self, BackupInfo, BackupSummary, RestoreSummary};
use crate::icons::{self, DesktopIconState, InstallReport, StyleInfo};
use crate::library;
use std::collections::BTreeMap;
use tauri::ipc::Channel;
use tauri::Manager;

#[tauri::command]
pub fn get_app_info() -> AppInfo {
    app_info()
}

// Backend data commands. Thin wrappers over api.rs: each one calls
// the real `falcon serve` endpoint or local store behind it.

#[tauri::command]
pub async fn falcon_get_status() -> ApiStatus {
    // Open command, but the health check can block, so it still
    // leaves the UI thread.
    run_blocking(|| Ok(api::api_status()))
        .await
        .unwrap_or_else(|e| ApiStatus {
            connected: false,
            server_url: None,
            note: e,
        })
}

#[tauri::command]
pub async fn falcon_list_models() -> Result<ModelList, String> {
    run_guarded_blocking(|_| Ok(api::list_models())).await
}

#[tauri::command]
pub async fn falcon_get_runtime() -> Result<RuntimeStatus, String> {
    run_guarded_blocking(|_| Ok(api::runtime_status())).await
}

#[tauri::command]
pub async fn falcon_get_hardware() -> Result<HardwareInfo, String> {
    run_guarded_blocking(|_| Ok(api::hardware_info())).await
}

#[tauri::command]
pub async fn falcon_get_metrics() -> Result<MetricsSnapshot, String> {
    run_guarded_blocking(|_| Ok(api::metrics_snapshot())).await
}

#[tauri::command]
pub async fn falcon_list_conversations() -> Result<serde_json::Value, String> {
    run_guarded_blocking(|account| conversation_list_value(&account, None)).await
}

#[tauri::command]
pub async fn falcon_get_conversation(id: String) -> Result<ConversationDetail, String> {
    run_guarded_blocking(move |_| api::get_conversation(&id)).await
}

#[derive(serde::Serialize)]
pub struct CancelChatResult {
    pub cancelled: bool,
}

#[tauri::command]
pub async fn falcon_cancel_chat(
    conversation_id: Option<String>,
) -> Result<CancelChatResult, String> {
    run_guarded_blocking(move |_| {
        Ok(CancelChatResult {
            cancelled: api::cancel_chat(conversation_id.as_deref().unwrap_or_default()),
        })
    })
    .await
}

#[tauri::command]
pub async fn falcon_list_projects() -> Result<serde_json::Value, String> {
    run_guarded_blocking(|account| {
        let projects = library::list_projects(&account_dir_for(&account));
        Ok(serde_json::json!({
            "connected": true,
            "projects": projects,
        }))
    })
    .await
}

#[tauri::command]
pub async fn falcon_list_missions() -> Result<MissionList, String> {
    run_guarded_blocking(|_| Ok(api::list_missions())).await
}

#[tauri::command]
pub async fn falcon_list_mcp_servers() -> Result<serde_json::Value, String> {
    run_guarded_blocking(|_| mcp_list_value()).await
}

#[tauri::command]
pub async fn falcon_list_api_keys() -> Result<ApiKeyList, String> {
    run_guarded_blocking(|_| Ok(api::list_api_keys())).await
}

#[tauri::command]
pub async fn falcon_list_runs() -> Result<RunList, String> {
    run_guarded_blocking(|_| Ok(api::list_runs())).await
}

#[tauri::command]
pub async fn falcon_get_storage() -> Result<StorageInfo, String> {
    run_guarded_blocking(|_| Ok(api::storage_info())).await
}

#[tauri::command]
pub async fn falcon_send_chat(
    model: String,
    messages: Vec<ChatMessage>,
    conversation_id: Option<String>,
) -> Result<ChatResult, String> {
    run_guarded_blocking(move |account| {
        Ok(api::send_chat_for_account(
            &model,
            &messages,
            conversation_id.as_deref(),
            Some(&account),
        ))
    })
    .await
}

// v0.0.9 library, MCP and settings commands. The frontend
// shapes are adapted here so library.rs and falcon-core stay
// framework-free and shared with the CLI where that matters.

fn conversation_value(c: &library::ConversationSummary) -> serde_json::Value {
    serde_json::json!({
        "id": c.id,
        "title": c.title,
        "model": c.model,
        "project": c.project,
        "tags": c.tags,
        "starred": c.starred,
        "message_count": c.message_count,
        "preview": c.preview,
        "created_unix": c.created_unix,
        "updated_unix": c.updated_unix,
        "updated_at": c.updated_unix,
        "tokens": null,
    })
}

fn conversation_list_value(
    account: &str,
    query: Option<&str>,
) -> Result<serde_json::Value, String> {
    let dir = account_dir_for(account);
    let mut conversations = Vec::new();
    let mut offset = 0usize;
    loop {
        let page = library::list_conversations(
            &dir,
            &library::ConversationQuery {
                query: query.map(str::to_string),
                offset,
                limit: library::MAX_PAGE_LIMIT,
                ..library::ConversationQuery::default()
            },
        )?;
        let total = page.total;
        conversations.extend(page.conversations.iter().map(conversation_value));
        if !page.has_more || conversations.len() >= total {
            return Ok(serde_json::json!({
                "connected": true,
                "conversations": conversations,
                "total": total,
                "offset": 0,
                "limit": total,
                "has_more": false,
            }));
        }
        offset = conversations.len();
    }
}

#[tauri::command]
pub async fn falcon_search_conversations(query: String) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| conversation_list_value(&account, Some(&query))).await
}

#[tauri::command]
pub async fn falcon_set_conversation_starred(
    id: String,
    starred: bool,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let summary = library::set_conversation_starred(&account_dir_for(&account), &id, starred)?;
        Ok(conversation_value(&summary))
    })
    .await
}

#[tauri::command]
pub async fn falcon_set_conversation_tags(
    id: String,
    tags: Vec<String>,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let summary = library::set_conversation_tags(&account_dir_for(&account), &id, &tags)?;
        Ok(conversation_value(&summary))
    })
    .await
}

#[tauri::command]
pub async fn falcon_set_conversation_project(
    id: String,
    project: Option<String>,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let summary = library::move_conversation_to_project(
            &account_dir_for(&account),
            &id,
            project.as_deref(),
        )?;
        Ok(conversation_value(&summary))
    })
    .await
}

#[tauri::command]
pub async fn falcon_export_conversations(
    ids: Vec<String>,
    format: String,
    path: String,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let format = match format.as_str() {
            "markdown" => library::ExportFormat::Markdown,
            "json" => library::ExportFormat::Json,
            _ => return Err("Export format must be markdown or json.".to_string()),
        };
        let written = library::write_export(
            &account_dir_for(&account),
            &ids,
            format,
            std::path::Path::new(&path),
        )?;
        Ok(serde_json::json!({
            "path": written.path,
            "filename": written.filename,
            "format": written.format,
            "count": written.conversation_ids.len(),
            "conversation_ids": written.conversation_ids,
            "bytes": written.bytes,
        }))
    })
    .await
}

#[tauri::command]
pub async fn falcon_create_project(
    name: String,
    model: Option<String>,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let slug = library::slugify_project_name(&name)
            .ok_or_else(|| "Give the project a name with letters or numbers.".to_string())?;
        let project = library::create_project(&account_dir_for(&account), &slug, model.as_deref())?;
        serde_json::to_value(project).map_err(|e| e.to_string())
    })
    .await
}

#[tauri::command]
pub async fn falcon_delete_project(
    name: String,
    delete_conversations: bool,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |account| {
        let mode = if delete_conversations {
            library::ProjectDeleteMode::DeleteConversations
        } else {
            library::ProjectDeleteMode::KeepConversations
        };
        let result = library::delete_project(&account_dir_for(&account), &name, mode)?;
        Ok(serde_json::json!({
            "name": result.name,
            "deleted": result.deleted,
            "conversationsDeleted": result.conversations_deleted,
            "conversationsKept": result.conversations_kept,
        }))
    })
    .await
}

fn mcp_registry_path() -> std::path::PathBuf {
    falcon_core::mcp::registry_path_in(&crate::session::falcon_data_dir())
}

fn mcp_server_value(server: &falcon_core::mcp::McpServerView) -> serde_json::Value {
    serde_json::json!({
        "id": server.name,
        "name": server.name,
        "command": server.command,
        "args": server.args,
        "envKeys": server.env_keys,
        "transport": server.transport,
        "enabled": server.enabled,
        "status": if server.enabled { "enabled" } else { "disabled" },
    })
}

fn mcp_list_value() -> Result<serde_json::Value, String> {
    let servers =
        falcon_core::mcp::list_server_views(&mcp_registry_path()).map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "connected": true,
        "servers": servers.iter().map(mcp_server_value).collect::<Vec<_>>(),
    }))
}

#[tauri::command]
pub async fn falcon_add_mcp_server(
    name: String,
    command: String,
    args: Vec<String>,
    env: BTreeMap<String, String>,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |_| {
        let server = falcon_core::mcp::McpServer::new(&name, command, args, env)
            .map_err(|e| e.to_string())?;
        falcon_core::mcp::add_server(&mcp_registry_path(), server).map_err(|e| e.to_string())?;
        mcp_list_value()
    })
    .await
}

#[tauri::command]
pub async fn falcon_remove_mcp_server(name: String) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |_| {
        falcon_core::mcp::remove_server(&mcp_registry_path(), &name).map_err(|e| e.to_string())?;
        mcp_list_value()
    })
    .await
}

#[tauri::command]
pub async fn falcon_set_mcp_server_enabled(
    name: String,
    enabled: bool,
) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |_| {
        falcon_core::mcp::set_server_enabled(&mcp_registry_path(), &name, enabled)
            .map_err(|e| e.to_string())?;
        mcp_list_value()
    })
    .await
}

#[tauri::command]
pub async fn falcon_ping_mcp_server(name: String) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |_| {
        let info = falcon_core::mcp::ping_server(&mcp_registry_path(), &name)
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "ok": true,
            "serverName": info.name,
            "serverVersion": info.version,
        }))
    })
    .await
}

#[tauri::command]
pub async fn falcon_list_mcp_tools(name: String) -> Result<serde_json::Value, String> {
    run_guarded_blocking(move |_| {
        let (tools, _raw) = falcon_core::mcp::list_server_tools(&mcp_registry_path(), &name)
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "tools": tools.iter().map(|tool| serde_json::json!({
                "name": tool.name,
                "description": tool.description,
            })).collect::<Vec<_>>(),
        }))
    })
    .await
}

#[tauri::command]
pub async fn falcon_open_models_folder() -> Result<serde_json::Value, String> {
    run_guarded_blocking(|_| {
        let info = api::storage_info();
        let path = if let Some(rest) = info.path.strip_prefix("~/") {
            falcon_core::paths::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("~"))
                .join(rest)
        } else if info.path == "~" {
            falcon_core::paths::home_dir().unwrap_or_else(|| std::path::PathBuf::from("~"))
        } else {
            std::path::PathBuf::from(&info.path)
        };
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("Could not create the models folder: {e}"))?;
        #[cfg(target_os = "macos")]
        let mut command = std::process::Command::new("open");
        #[cfg(windows)]
        let mut command = std::process::Command::new("explorer");
        #[cfg(not(any(target_os = "macos", windows)))]
        let mut command = std::process::Command::new("xdg-open");
        command
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Could not open the models folder: {e}"))?;
        Ok(serde_json::json!({ "path": path.display().to_string() }))
    })
    .await
}

#[tauri::command]
pub async fn falcon_check_for_updates() -> Result<serde_json::Value, String> {
    run_guarded_blocking(|_| {
        Ok(serde_json::json!({
            "currentVersion": env!("CARGO_PKG_VERSION"),
            "latestVersion": null,
            "updateAvailable": false,
            "url": null,
            "note": "Update checks need signed public releases, which do not exist yet. This build does not phone home.",
        }))
    })
    .await
}

fn update_is_available(current_sha256: Option<&str>, latest_etag: Option<&str>) -> bool {
    let Some(current) = current_sha256 else {
        return false;
    };
    let Some(latest) = latest_etag else {
        return false;
    };
    let latest = latest.trim().trim_matches('"').trim_start_matches("W/");
    !latest.is_empty() && !latest.eq_ignore_ascii_case(current)
}

#[tauri::command]
pub async fn falcon_check_model_updates() -> Result<serde_json::Value, String> {
    let sources = crate::model_acquisition::falcon_model_source_list().await?;
    run_guarded_blocking(move |_| {
        let agent = ureq::Agent::new_with_config(
            ureq::Agent::config_builder()
                .timeout_global(Some(std::time::Duration::from_secs(20)))
                .http_status_as_error(false)
                .build(),
        );
        let mut checked = 0usize;
        let mut updates = Vec::new();
        let mut unknown = Vec::new();
        for entry in sources {
            let crate::model_acquisition::ModelOrigin::Pull { source } = entry.origin else {
                unknown.push(entry.name);
                continue;
            };
            let revision = source.revision.as_deref().unwrap_or("main");
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                source.repo, revision, source.file
            );
            let response = agent
                .head(&url)
                .call()
                .map_err(|e| format!("Could not check {}: {e}", entry.name))?;
            if !(200..400).contains(&response.status().as_u16()) {
                return Err(format!(
                    "Could not check {}: HTTP {}",
                    entry.name,
                    response.status()
                ));
            }
            checked += 1;
            let etag = response
                .headers()
                .get("x-linked-etag")
                .or_else(|| response.headers().get("etag"))
                .and_then(|value| value.to_str().ok());
            if update_is_available(source.sha256.as_deref(), etag) {
                updates.push(serde_json::json!({
                    "name": entry.name,
                    "repo": source.repo,
                    "file": source.file,
                    "currentSha256": source.sha256,
                    "latestSha256": etag.map(|value| value.trim().trim_matches('"').to_string()),
                }));
            }
        }
        Ok(serde_json::json!({
            "checked": checked,
            "updates": updates,
            "unknownSource": unknown,
        }))
    })
    .await
}

// Load/unload and API keys go through the lifecycle worker's
// backend module (token handling lives there). A load also
// carries the account's engine/acceleration choice as
// gpu_layers; see backend::effective_gpu_layers.
#[tauri::command]
pub async fn falcon_load_model(
    model: String,
    context_tokens: Option<u32>,
) -> Result<String, String> {
    run_guarded_blocking(move |account| {
        backend::load_model_for_account(&model, context_tokens.unwrap_or(4096), Some(&account))
    })
    .await
}

#[tauri::command]
pub async fn falcon_unload_model(model: String) -> Result<(), String> {
    run_guarded_blocking(move |_| backend::unload_model(&model)).await
}

#[tauri::command]
pub async fn falcon_create_api_key(
    name: String,
    expires_days: Option<u32>,
) -> Result<ApiKeyWithSecret, String> {
    run_guarded_blocking(move |_| api::create_api_key(&name, expires_days)).await
}

#[tauri::command]
pub async fn falcon_revoke_api_key(id: String) -> Result<(), String> {
    run_guarded_blocking(move |_| api::revoke_api_key(&id)).await
}

// Deletes are real: the model weights file and registry entry, or
// the conversation JSON files, are removed from disk. Model delete
// refuses while the server holds the model loaded.
#[tauri::command]
pub async fn falcon_delete_model(model: String) -> Result<(), String> {
    run_guarded_blocking(move |account| api::delete_model_for_account(&model, Some(&account))).await
}

#[tauri::command]
pub async fn falcon_delete_conversations(ids: Vec<String>) -> Result<Vec<String>, String> {
    run_guarded_blocking(move |_| Ok(api::delete_conversations(&ids))).await
}

#[tauri::command]
pub async fn falcon_clear_conversations() -> Result<Vec<String>, String> {
    run_guarded_blocking(|_| Ok(api::clear_conversations())).await
}

// Engines, acceleration and the model suggestion. The serve API
// has no engines endpoint, so engine state is GUI-side per
// account and applies on the next model load; the detail
// strings in backend.rs say exactly that.
#[tauri::command]
pub async fn falcon_engines_list() -> Result<EngineList, String> {
    run_guarded_blocking(|_| Ok(backend::engines_list())).await
}

#[tauri::command]
pub async fn falcon_engine_switch(engine_id: String) -> Result<EngineList, String> {
    run_guarded_blocking(move |_| backend::switch_engine(&engine_id)).await
}

#[tauri::command]
pub async fn falcon_mission_assign_engine(
    mission_id: String,
    engine_id: String,
) -> Result<MissionAssignment, String> {
    run_guarded_blocking(move |_| backend::assign_mission_engine(&mission_id, &engine_id)).await
}

#[tauri::command]
pub async fn falcon_acceleration_get() -> Result<AccelerationState, String> {
    run_guarded_blocking(|_| Ok(backend::acceleration_get())).await
}

#[tauri::command]
pub async fn falcon_acceleration_set(mode: String) -> Result<AccelerationState, String> {
    run_guarded_blocking(move |_| backend::acceleration_set(&mode)).await
}

// Hardware-tier model suggestion. Reads the server hardware
// profile, or local /proc before the backend is up. It never
// downloads: the reply carries a pull command for the user.
#[tauri::command]
pub async fn falcon_model_suggestion() -> Result<ModelSuggestion, String> {
    run_guarded_blocking(|_| Ok(api::model_suggestion())).await
}

// Streaming chat: each SSE delta goes through the channel, then a
// final "[DONE]" marker on a clean finish, or an incomplete marker
// carrying the reason when the reply was cut off. Persistence
// happens in stream_chat_outcome_for_account, marked incomplete
// when cut off, so a truncated reply is never saved as a success,
// and saved under the account that started the chat.
#[tauri::command]
pub async fn falcon_send_chat_stream(
    model: String,
    messages: Vec<ChatMessage>,
    conversation_id: Option<String>,
    on_delta: Channel<String>,
) -> Result<(), String> {
    run_guarded_blocking(move |account| {
        let channel = on_delta.clone();
        let result = api::stream_chat_outcome_for_account(
            &model,
            &messages,
            conversation_id.as_deref(),
            Some(&account),
            &mut |chunk| {
                let _ = channel.send(chunk.to_string());
            },
        );
        match result {
            Ok(outcome) => {
                match outcome.incomplete_reason {
                    Some(reason) => {
                        let _ = on_delta.send(format!("\0FALCON_INCOMPLETE\0{reason}"));
                    }
                    None => {
                        let _ = on_delta.send("[DONE]".to_string());
                    }
                }
                Ok(())
            }
            Err(e) => Err(e),
        }
    })
    .await
}

// Account backup and restore. Guarded like everything else that
// touches account data, and bound to the signed-in account: the
// frontend picks file paths, never a target account, so restore
// cannot land in another account's dir. Export refuses to
// overwrite an existing file unless overwrite is set; restore
// refuses to replace existing account data unless
// confirm_overwrite is set (inspect reports would_replace so the
// confirmation dialog can name what is at stake). See backup.rs
// for the archive format and what is excluded and why.
fn account_dir_for(account: &str) -> std::path::PathBuf {
    crate::session::falcon_data_dir()
        .join("accounts")
        .join(account)
}

#[tauri::command]
pub async fn falcon_backup_export(path: String, overwrite: bool) -> Result<BackupSummary, String> {
    run_guarded_blocking(move |account| {
        backup::export_account(
            &account_dir_for(&account),
            Some(&account),
            std::path::Path::new(&path),
            overwrite,
        )
    })
    .await
}

#[tauri::command]
pub async fn falcon_backup_inspect(path: String) -> Result<BackupInfo, String> {
    run_guarded_blocking(move |account| {
        backup::inspect_backup(std::path::Path::new(&path), &account_dir_for(&account))
    })
    .await
}

#[tauri::command]
pub async fn falcon_backup_restore(
    path: String,
    confirm_overwrite: bool,
) -> Result<RestoreSummary, String> {
    let summary = run_guarded_blocking(move |account| {
        backup::restore_backup(
            std::path::Path::new(&path),
            &account_dir_for(&account),
            confirm_overwrite,
        )
    })
    .await?;
    if summary.categories_restored.iter().any(|c| c == "vault") {
        // The vault file was replaced; any unlocked key in memory
        // belongs to the old vault, so lock it. Locking is safe
        // even if the session changed in the meantime.
        let _ = crate::vault::vault_lock().await;
    }
    Ok(summary)
}

#[tauri::command]
pub fn report_frontend_event(level: String, message: String) {
    // Frontend log/error forwarder. The bridge shim in the frontend uses
    // it to surface page errors in the Rust process output, so a headless
    // run can prove the page loads clean.
    eprintln!("[frontend:{level}] {message}");
}

#[tauri::command]
pub async fn get_desktop_icon(app: tauri::AppHandle) -> Result<DesktopIconState, String> {
    let config_dir = app.path().app_config_dir().unwrap_or_default();
    run_guarded_blocking(move |_| {
        let current = icons::read_choice(&config_dir)
            .filter(|s| icons::style_known(s))
            .unwrap_or_else(|| icons::DEFAULT_STYLE.to_string());
        Ok(DesktopIconState {
            current,
            styles: icons::STYLES
                .iter()
                .map(|s| StyleInfo {
                    id: s.id.to_string(),
                    label: s.label.to_string(),
                })
                .collect(),
        })
    })
    .await
}

#[tauri::command]
pub async fn set_desktop_icon(
    app: tauri::AppHandle,
    window: tauri::Window,
    style: String,
) -> Result<InstallReport, String> {
    // Resolve paths on the calling side, install on the blocking
    // pool, then apply the window icon back here.
    crate::session::require_session()?;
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
    let icon_style = style.clone();
    let icon_resource_dir = resource_dir.clone();
    let mut report = run_guarded_blocking(move |_| {
        icons::install_desktop_icon(&style, &home, &config_dir, &resource_dir, &exe)
    })
    .await?;
    if let Some(bytes) = icons::window_icon_bytes(&icon_style, &icon_resource_dir) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session;
    use std::fs;
    use std::path::PathBuf;

    fn seed_conversation(dir: &PathBuf, id: &str) -> PathBuf {
        let conv = dir.join("conversations");
        fs::create_dir_all(&conv).unwrap();
        let path = conv.join(format!("{id}.json"));
        fs::write(&path, "{}").unwrap();
        path
    }

    // Signed out, a guarded delete fails and touches nothing, not
    // even the shared store it used to fall back to. Signed in, it
    // deletes only that account's file.
    #[test]
    fn guarded_delete_fails_signed_out_and_stays_in_account() {
        let _lock = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = std::env::temp_dir().join(format!("falcon-guard-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        std::env::set_var("FALCON_GUI_DATA_DIR", &base);
        let shared = seed_conversation(&base, "chat1");
        let alice = seed_conversation(&base.join("accounts").join("alice"), "chat1");
        let bob = seed_conversation(&base.join("accounts").join("bob"), "chat1");

        session::set_current_account(None);
        let err =
            tauri::async_runtime::block_on(falcon_delete_conversations(vec!["chat1".to_string()]))
                .unwrap_err();
        assert_eq!(err, session::SIGNED_OUT_ERROR);
        assert!(tauri::async_runtime::block_on(falcon_clear_conversations()).is_err());
        assert!(tauri::async_runtime::block_on(falcon_list_conversations()).is_err());
        assert!(shared.exists() && alice.exists() && bob.exists());

        session::set_current_account(Some("alice".to_string()));
        let deleted =
            tauri::async_runtime::block_on(falcon_delete_conversations(vec!["chat1".to_string()]))
                .unwrap();
        assert_eq!(deleted, vec!["chat1".to_string()]);
        assert!(!alice.exists(), "alice file deleted");
        assert!(bob.exists(), "bob file untouched");
        assert!(shared.exists(), "shared file untouched");

        session::set_current_account(None);
        std::env::remove_var("FALCON_GUI_DATA_DIR");
        let _ = fs::remove_dir_all(&base);
    }

    // Engine, acceleration and suggestion commands: guarded
    // signed out, and per-account once signed in. The hardware
    // probe may or may not find a server, so assertions hold
    // either way; prefs land in the throwaway data dir.
    #[test]
    fn engine_commands_guard_and_persist_per_account() {
        let _lock = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base =
            std::env::temp_dir().join(format!("falcon-engine-cmd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        std::env::set_var("FALCON_GUI_DATA_DIR", &base);

        session::set_current_account(None);
        assert_eq!(
            tauri::async_runtime::block_on(falcon_engines_list()).unwrap_err(),
            session::SIGNED_OUT_ERROR
        );
        assert!(
            tauri::async_runtime::block_on(falcon_engine_switch("llama-cpp-cpu".to_string()))
                .is_err()
        );
        assert!(tauri::async_runtime::block_on(falcon_acceleration_get()).is_err());
        assert!(
            tauri::async_runtime::block_on(falcon_acceleration_set("cpu".to_string())).is_err()
        );
        assert!(tauri::async_runtime::block_on(falcon_model_suggestion()).is_err());
        assert!(tauri::async_runtime::block_on(falcon_mission_assign_engine(
            "code".to_string(),
            "llama-cpp-cpu".to_string()
        ))
        .is_err());

        session::set_current_account(Some("alice".to_string()));
        let list = tauri::async_runtime::block_on(falcon_engines_list()).unwrap();
        assert!(list
            .engines
            .iter()
            .any(|e| e.id == "llama-cpp-cpu" && e.available));
        let own = list.engines.iter().find(|e| e.id == "falcon-own").unwrap();
        assert!(!own.available);
        assert!(
            tauri::async_runtime::block_on(falcon_engine_switch("falcon-own".to_string())).is_err()
        );
        assert!(tauri::async_runtime::block_on(falcon_engine_switch("bogus".to_string())).is_err());
        let switched =
            tauri::async_runtime::block_on(falcon_engine_switch("llama-cpp-cpu".to_string()))
                .unwrap();
        assert_eq!(switched.active_engine_id, "llama-cpp-cpu");

        assert!(
            tauri::async_runtime::block_on(falcon_acceleration_set("bogus".to_string())).is_err()
        );
        let accel =
            tauri::async_runtime::block_on(falcon_acceleration_set("cpu".to_string())).unwrap();
        assert_eq!(accel.mode, "cpu");
        assert_eq!(accel.effective_gpu_layers, Some(0));
        assert_eq!(
            tauri::async_runtime::block_on(falcon_acceleration_get())
                .unwrap()
                .mode,
            "cpu"
        );

        // A mission that is not in the config cannot be assigned.
        assert!(tauri::async_runtime::block_on(falcon_mission_assign_engine(
            "worker-b-no-such-mission".to_string(),
            "llama-cpp-cpu".to_string()
        ))
        .is_err());

        let suggestion = tauri::async_runtime::block_on(falcon_model_suggestion()).unwrap();
        assert!(!suggestion.tier.is_empty());
        assert!(suggestion
            .recommendation
            .pull_command
            .starts_with("falcon pull "));

        // Bob sees none of Alice's choices.
        session::set_current_account(Some("bob".to_string()));
        assert_eq!(
            tauri::async_runtime::block_on(falcon_acceleration_get())
                .unwrap()
                .mode,
            "auto"
        );

        session::set_current_account(None);
        std::env::remove_var("FALCON_GUI_DATA_DIR");
        let _ = fs::remove_dir_all(&base);
    }
}
