// Tauri app setup. This module is the only place that knows about Tauri:
// commands live in commands.rs, plain data in app_info.rs, desktop icon
// logic in icons.rs, and the frontend is a static SPA. A future switch
// to another GUI framework replaces this file, not the rest of the app.
mod accounts;
mod api;
mod app_info;
mod backend;
mod backup;
mod commands;
mod icons;
mod library;
mod model_acquisition;
mod session;
mod setup;
mod terminal;
mod vault;
mod window_state;

use tauri::Manager;

pub fn run() {
    let data_dir = session::falcon_data_dir();
    match window_state::acquire_instance(&data_dir) {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("[falcon] FALCON is already running; asked it to focus");
            return;
        }
        Err(e) => {
            eprintln!("[falcon] single-instance check failed, continuing: {e}");
        }
    }
    // SIGTERM (and SIGINT/SIGHUP) must stop an owned `falcon serve`:
    // a plain kill otherwise leaves the server holding port 8080 and
    // the loaded model in RAM. ctrlc runs the closure on its own
    // thread, so calling the backend shutdown from here is safe.
    if let Err(e) = ctrlc::set_handler(|| {
        eprintln!("[falcon] signal received, stopping owned server");
        backend::stop_owned_server();
        std::process::exit(0);
    }) {
        eprintln!("[falcon] signal handler not installed: {e}");
    }
    tauri::Builder::default()
        // Clipboard is used from Rust only (vault copy), never
        // exposed to the frontend, so no capability grant for it.
        .plugin(tauri_plugin_clipboard_manager::init())
        .setup(|app| {
            // Restore the persisted desktop icon as the window icon.
            // A missing choice or file just leaves the bundle default.
            window_state::watch_activation(app.handle().clone(), session::falcon_data_dir());
            if let Some(window) = app.get_webview_window("main") {
                window_state::restore_window(&window, &session::falcon_data_dir());
                let config_dir = app.path().app_config_dir().unwrap_or_default();
                if let Some(style) =
                    icons::read_choice(&config_dir).filter(|s| icons::style_known(s))
                {
                    if let Ok(resource_dir) = app.path().resource_dir() {
                        if let Some(bytes) = icons::window_icon_bytes(&style, &resource_dir) {
                            if let Some((rgba, width, height)) = icons::decode_png_rgba(&bytes) {
                                let _ = window
                                    .set_icon(tauri::image::Image::new_owned(rgba, width, height));
                            }
                        }
                    }
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_app_info,
            commands::report_frontend_event,
            commands::get_desktop_icon,
            commands::set_desktop_icon,
            commands::falcon_get_status,
            commands::falcon_list_models,
            commands::falcon_get_runtime,
            commands::falcon_get_hardware,
            commands::falcon_get_metrics,
            commands::falcon_list_conversations,
            commands::falcon_get_conversation,
            commands::falcon_cancel_chat,
            commands::falcon_list_projects,
            commands::falcon_list_missions,
            commands::falcon_list_mcp_servers,
            commands::falcon_search_conversations,
            commands::falcon_set_conversation_starred,
            commands::falcon_set_conversation_tags,
            commands::falcon_set_conversation_project,
            commands::falcon_export_conversations,
            commands::falcon_create_project,
            commands::falcon_delete_project,
            commands::falcon_add_mcp_server,
            commands::falcon_remove_mcp_server,
            commands::falcon_set_mcp_server_enabled,
            commands::falcon_ping_mcp_server,
            commands::falcon_list_mcp_tools,
            commands::falcon_open_models_folder,
            commands::falcon_check_for_updates,
            commands::falcon_check_model_updates,
            model_acquisition::falcon_model_pull_start,
            model_acquisition::falcon_model_pull_get,
            model_acquisition::falcon_model_pull_list,
            model_acquisition::falcon_model_pull_cancel,
            model_acquisition::falcon_model_pull_resume,
            model_acquisition::falcon_model_import,
            model_acquisition::falcon_model_source_list,
            commands::falcon_list_api_keys,
            commands::falcon_list_runs,
            commands::falcon_get_storage,
            commands::falcon_send_chat,
            commands::falcon_load_model,
            commands::falcon_unload_model,
            commands::falcon_create_api_key,
            commands::falcon_revoke_api_key,
            commands::falcon_delete_model,
            commands::falcon_delete_conversations,
            commands::falcon_clear_conversations,
            accounts::falcon_list_accounts,
            accounts::falcon_create_account,
            accounts::falcon_sign_in,
            accounts::falcon_sign_out,
            accounts::falcon_current_account,
            accounts::falcon_delete_account,
            accounts::falcon_change_account_password,
            backend::falcon_backend_ensure,
            backend::falcon_backend_load_last_or_default,
            backend::falcon_backend_status,
            backend::falcon_backend_shutdown,
            backend::falcon_backend_set_default_model,
            commands::falcon_send_chat_stream,
            commands::falcon_engines_list,
            commands::falcon_engine_switch,
            commands::falcon_mission_assign_engine,
            commands::falcon_acceleration_get,
            commands::falcon_acceleration_set,
            commands::falcon_model_suggestion,
            commands::falcon_backup_export,
            commands::falcon_backup_inspect,
            commands::falcon_backup_restore,
            terminal::falcon_terminal_run,
            terminal::falcon_terminal_kill,
            terminal::falcon_terminal_output,
            terminal::falcon_terminal_history,
            terminal::falcon_terminal_approve,
            terminal::falcon_terminal_set_auto_run,
            vault::vault_status,
            vault::vault_setup,
            vault::vault_unlock,
            vault::vault_lock,
            vault::vault_list,
            vault::vault_add,
            vault::vault_update,
            vault::vault_delete,
            vault::vault_reveal,
            vault::vault_copy,
            vault::vault_generate,
            vault::vault_export,
            vault::vault_import,
            vault::vault_set_autolock,
            vault::vault_change_passphrase,
            setup::falcon_setup_state,
            setup::falcon_setup_scan,
            setup::falcon_setup_complete
        ])
        .build(tauri::generate_context!())
        .expect("FALCON window failed to start")
        .run(|app, event| match event {
            tauri::RunEvent::WindowEvent {
                ref label,
                event:
                    tauri::WindowEvent::Resized(_)
                    | tauri::WindowEvent::Moved(_)
                    | tauri::WindowEvent::CloseRequested { .. },
                ..
            } if label == "main" => {
                if let Some(window) = app.get_webview_window("main") {
                    window_state::capture_window(&window, &session::falcon_data_dir());
                }
                if matches!(
                    event,
                    tauri::RunEvent::WindowEvent {
                        event: tauri::WindowEvent::CloseRequested { .. },
                        ..
                    }
                ) {
                    eprintln!("[falcon] app exit requested, running backend shutdown");
                    backend::shutdown();
                    window_state::release_instance();
                }
            }
            tauri::RunEvent::ExitRequested { .. } => {
                if let Some(window) = app.get_webview_window("main") {
                    window_state::capture_window(&window, &session::falcon_data_dir());
                }
                eprintln!("[falcon] app exit requested, running backend shutdown");
                backend::shutdown();
                window_state::release_instance();
            }
            _ => {}
        });
}
