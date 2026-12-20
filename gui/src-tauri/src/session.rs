// Current signed-in account for this GUI session. Plain std only:
// no Tauri types here, so accounts, backend, wiring and terminal
// all share one definition of "whose data dir is active".
//
// Session guard: every IPC command that reads or writes account
// data, settings or files, or that acts on the backend or the
// machine, must call require_session() first and fail signed out.
// The lock screen alone is not a guard: IPC callers bypass it.
// Only the commands in OPEN_COMMANDS may run signed out. A new
// command must be added to exactly one of the two lists below.
use std::path::PathBuf;
use std::sync::Mutex;

static CURRENT_ACCOUNT: Mutex<Option<String>> = Mutex::new(None);

// Commands allowed signed out, and why:
// - get_app_info: static app name/version, shown on the lock screen.
// - report_frontend_event: log forwarder only, reads no data; the
//   lock screen itself needs it to surface page errors.
// - falcon_list_accounts: the lock screen account picker. Exposes
//   username, display name and last-used time only, no data dirs.
// - falcon_create_account, falcon_sign_in: how a session starts.
// - falcon_sign_out: idempotent; must work even if the session is
//   already cleared, and it stops the backend either way.
// - falcon_current_account: answers "who is signed in", None when
//   signed out. That answer is the lock check itself.
// - falcon_get_status, falcon_backend_status: connection state
//   only (running or not, server URL, token present or not). No
//   account data, no action taken.
// - falcon_setup_state, falcon_setup_scan: the integrated
//   Astrolabe first-run wizard runs before any account exists.
//   State is two booleans plus saved choices; scan reads local
//   hardware only. Neither touches account data. Writing the
//   setup flag (falcon_setup_complete) stays guarded.
pub const OPEN_COMMANDS: &[&str] = &[
    "get_app_info",
    "report_frontend_event",
    "falcon_list_accounts",
    "falcon_create_account",
    "falcon_sign_in",
    "falcon_sign_out",
    "falcon_current_account",
    "falcon_get_status",
    "falcon_backend_status",
    "falcon_setup_state",
    "falcon_setup_scan",
];

// Commands that require a signed-in session. Everything that
// touches conversations, projects, runs, API keys, settings,
// prefs, terminal runs/history, model files, or that loads,
// unloads, chats, deletes, starts or stops anything.
pub const GUARDED_COMMANDS: &[&str] = &[
    "get_desktop_icon",
    "set_desktop_icon",
    "falcon_list_models",
    "falcon_get_runtime",
    "falcon_get_hardware",
    "falcon_get_metrics",
    "falcon_list_conversations",
    "falcon_get_conversation",
    "falcon_cancel_chat",
    "falcon_list_projects",
    "falcon_list_missions",
    "falcon_list_mcp_servers",
    "falcon_search_conversations",
    "falcon_set_conversation_starred",
    "falcon_set_conversation_tags",
    "falcon_set_conversation_project",
    "falcon_export_conversations",
    "falcon_create_project",
    "falcon_delete_project",
    "falcon_add_mcp_server",
    "falcon_remove_mcp_server",
    "falcon_set_mcp_server_enabled",
    "falcon_ping_mcp_server",
    "falcon_list_mcp_tools",
    "falcon_open_models_folder",
    "falcon_check_for_updates",
    "falcon_check_model_updates",
    "falcon_model_pull_start",
    "falcon_model_pull_get",
    "falcon_model_pull_list",
    "falcon_model_pull_cancel",
    "falcon_model_pull_resume",
    "falcon_model_import",
    "falcon_model_source_list",
    "falcon_list_api_keys",
    "falcon_list_runs",
    "falcon_get_storage",
    "falcon_send_chat",
    "falcon_send_chat_stream",
    "falcon_load_model",
    "falcon_unload_model",
    "falcon_create_api_key",
    "falcon_revoke_api_key",
    "falcon_delete_model",
    "falcon_delete_conversations",
    "falcon_clear_conversations",
    "falcon_delete_account",
    "falcon_change_account_password",
    "falcon_backend_ensure",
    "falcon_backend_load_last_or_default",
    "falcon_backend_shutdown",
    "falcon_backend_set_default_model",
    "falcon_terminal_run",
    "falcon_terminal_kill",
    "falcon_terminal_output",
    "falcon_terminal_history",
    "falcon_terminal_approve",
    "falcon_terminal_set_auto_run",
    "falcon_engines_list",
    "falcon_engine_switch",
    "falcon_mission_assign_engine",
    "falcon_acceleration_get",
    "falcon_acceleration_set",
    "falcon_model_suggestion",
    "falcon_backup_export",
    "falcon_backup_inspect",
    "falcon_backup_restore",
    "vault_status",
    "vault_setup",
    "vault_unlock",
    "vault_lock",
    "vault_list",
    "vault_add",
    "vault_update",
    "vault_delete",
    "vault_reveal",
    "vault_copy",
    "vault_generate",
    "vault_export",
    "vault_import",
    "vault_set_autolock",
    "vault_change_passphrase",
    "falcon_setup_complete",
];

pub const SIGNED_OUT_ERROR: &str = "You are signed out. Sign in first.";

pub fn set_current_account(username: Option<String>) {
    if let Ok(mut slot) = CURRENT_ACCOUNT.lock() {
        *slot = username;
    }
}

pub fn current_account() -> Option<String> {
    CURRENT_ACCOUNT.lock().ok().and_then(|slot| slot.clone())
}

// The guard. Ok carries the signed-in username; signed out is an
// error the frontend can show as-is. Never fall back to shared
// data on Err: the caller must stop here.
pub fn require_session() -> Result<String, String> {
    current_account().ok_or_else(|| SIGNED_OUT_ERROR.to_string())
}

pub fn falcon_data_dir() -> PathBuf {
    // Test hook, same idea as the terminal history override: point
    // the data dir at a temp dir so unit tests never touch the
    // real account data. Set by whoever launches the app, never
    // reachable from IPC.
    if let Ok(dir) = std::env::var("FALCON_GUI_DATA_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    falcon_core::config::resolved_data_dir()
}

pub fn current_account_data_dir() -> Option<PathBuf> {
    current_account().map(|u| falcon_data_dir().join("accounts").join(u))
}

// Guard plus the signed-in account's data dir in one call, for
// code that would otherwise fall back to the shared dir.
pub fn require_account_data_dir() -> Result<PathBuf, String> {
    let username = require_session()?;
    Ok(falcon_data_dir().join("accounts").join(username))
}

// Per-account dir when signed in, else the shared falcon data dir.
// Only call this after require_session() has passed, or from code
// that genuinely serves the shared store (model registry, CLI
// data). A signed-out IPC command must never reach it.
pub fn current_data_dir_or_shared() -> PathBuf {
    current_account_data_dir().unwrap_or_else(falcon_data_dir)
}

// Serializes tests that flip the global session or the data-dir
// override, since unit tests share one process.
#[cfg(test)]
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn open_and_guarded_lists_are_exact_and_disjoint() {
        // The full IPC surface registered in lib.rs. If a command
        // is added there, it must land in exactly one list here
        // and in this set, or this test fails on purpose.
        let all: HashSet<&str> = [
            "get_app_info",
            "report_frontend_event",
            "get_desktop_icon",
            "set_desktop_icon",
            "falcon_get_status",
            "falcon_list_models",
            "falcon_get_runtime",
            "falcon_get_hardware",
            "falcon_get_metrics",
            "falcon_list_conversations",
            "falcon_get_conversation",
            "falcon_cancel_chat",
            "falcon_list_projects",
            "falcon_list_missions",
            "falcon_list_mcp_servers",
            "falcon_search_conversations",
            "falcon_set_conversation_starred",
            "falcon_set_conversation_tags",
            "falcon_set_conversation_project",
            "falcon_export_conversations",
            "falcon_create_project",
            "falcon_delete_project",
            "falcon_add_mcp_server",
            "falcon_remove_mcp_server",
            "falcon_set_mcp_server_enabled",
            "falcon_ping_mcp_server",
            "falcon_list_mcp_tools",
            "falcon_open_models_folder",
            "falcon_check_for_updates",
            "falcon_check_model_updates",
            "falcon_model_pull_start",
            "falcon_model_pull_get",
            "falcon_model_pull_list",
            "falcon_model_pull_cancel",
            "falcon_model_pull_resume",
            "falcon_model_import",
            "falcon_model_source_list",
            "falcon_list_api_keys",
            "falcon_list_runs",
            "falcon_get_storage",
            "falcon_send_chat",
            "falcon_load_model",
            "falcon_unload_model",
            "falcon_create_api_key",
            "falcon_revoke_api_key",
            "falcon_delete_model",
            "falcon_delete_conversations",
            "falcon_clear_conversations",
            "falcon_list_accounts",
            "falcon_create_account",
            "falcon_sign_in",
            "falcon_sign_out",
            "falcon_current_account",
            "falcon_delete_account",
            "falcon_change_account_password",
            "falcon_backend_ensure",
            "falcon_backend_load_last_or_default",
            "falcon_backend_status",
            "falcon_backend_shutdown",
            "falcon_backend_set_default_model",
            "falcon_send_chat_stream",
            "falcon_terminal_run",
            "falcon_terminal_kill",
            "falcon_terminal_output",
            "falcon_terminal_history",
            "falcon_terminal_approve",
            "falcon_terminal_set_auto_run",
            "falcon_engines_list",
            "falcon_engine_switch",
            "falcon_mission_assign_engine",
            "falcon_acceleration_get",
            "falcon_acceleration_set",
            "falcon_model_suggestion",
            "falcon_backup_export",
            "falcon_backup_inspect",
            "falcon_backup_restore",
            "vault_status",
            "vault_setup",
            "vault_unlock",
            "vault_lock",
            "vault_list",
            "vault_add",
            "vault_update",
            "vault_delete",
            "vault_reveal",
            "vault_copy",
            "vault_generate",
            "vault_export",
            "vault_import",
            "vault_set_autolock",
            "vault_change_passphrase",
            "falcon_setup_state",
            "falcon_setup_scan",
            "falcon_setup_complete",
        ]
        .into_iter()
        .collect();
        let open: HashSet<&str> = OPEN_COMMANDS.iter().copied().collect();
        let guarded: HashSet<&str> = GUARDED_COMMANDS.iter().copied().collect();
        assert_eq!(open.len(), OPEN_COMMANDS.len(), "duplicate open command");
        assert_eq!(
            guarded.len(),
            GUARDED_COMMANDS.len(),
            "duplicate guarded command"
        );
        assert!(open.is_disjoint(&guarded), "command in both lists");
        assert_eq!(&open | &guarded, all, "lists must cover every command");
        assert_eq!(OPEN_COMMANDS.len(), 11);
        assert_eq!(GUARDED_COMMANDS.len(), 83);
    }

    #[test]
    fn guard_fails_signed_out_and_names_the_account_signed_in() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = std::env::temp_dir().join(format!("falcon-session-test-{}", std::process::id()));
        std::env::set_var("FALCON_GUI_DATA_DIR", &base);

        set_current_account(None);
        assert_eq!(require_session().unwrap_err(), SIGNED_OUT_ERROR);
        assert_eq!(require_account_data_dir().unwrap_err(), SIGNED_OUT_ERROR);

        set_current_account(Some("alice".to_string()));
        assert_eq!(require_session().unwrap(), "alice");
        assert_eq!(
            require_account_data_dir().unwrap(),
            base.join("accounts").join("alice")
        );

        set_current_account(Some("bob".to_string()));
        assert_eq!(
            require_account_data_dir().unwrap(),
            base.join("accounts").join("bob")
        );

        set_current_account(None);
        std::env::remove_var("FALCON_GUI_DATA_DIR");
    }
}
