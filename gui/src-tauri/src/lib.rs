// Tauri app setup. This module is the only place that knows about Tauri:
// commands live in commands.rs, plain data in app_info.rs, desktop icon
// logic in icons.rs, and the frontend is a static SPA. A future switch
// to another GUI framework replaces this file, not the rest of the app.
mod accounts;
mod api;
mod app_info;
mod backend;
mod commands;
mod icons;
mod session;
mod terminal;

use tauri::Manager;

pub fn run() {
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
        .setup(|app| {
            // Restore the persisted desktop icon as the window icon.
            // A missing choice or file just leaves the bundle default.
            if let Some(window) = app.get_webview_window("main") {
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
            commands::falcon_list_projects,
            commands::falcon_list_missions,
            commands::falcon_list_mcp_servers,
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
            backend::falcon_backend_ensure,
            backend::falcon_backend_load_last_or_default,
            backend::falcon_backend_status,
            backend::falcon_backend_shutdown,
            backend::falcon_backend_set_default_model,
            commands::falcon_send_chat_stream,
            terminal::falcon_terminal_run,
            terminal::falcon_terminal_kill,
            terminal::falcon_terminal_output,
            terminal::falcon_terminal_history
        ])
        .build(tauri::generate_context!())
        .expect("FALCON window failed to start")
        .run(|_app, event| match event {
            tauri::RunEvent::ExitRequested { .. }
            | tauri::RunEvent::WindowEvent {
                event: tauri::WindowEvent::CloseRequested { .. },
                ..
            } => {
                eprintln!("[falcon] app exit requested, running backend shutdown");
                backend::shutdown();
            }
            _ => {}
        });
}
