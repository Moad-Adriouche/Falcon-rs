//! Astrolabe, the standalone FALCON installer.
//!
//! Language first (English, Arabic with RTL, French), a real
//! hardware scan, engine and model choices, install location,
//! privacy note, and a summary with the exact install plan. On
//! Linux the per-user, portable and custom modes really install:
//! install.rs copies a payload bundled next to Astrolabe (or lays
//! down a labelled placeholder when none is bundled), writes the
//! install config with the language choice, creates the data
//! folder and a desktop entry, and generates an uninstall script
//! with a keep-data option. System-wide mode stays disabled with
//! its reason, and no administrator rights are ever asked for.
//!
//! This module is the only place that knows about Tauri. Scan
//! logic lives in scan.rs, plan logic in plan.rs, execution in
//! install.rs, and the frontend is a static SPA with no build
//! step, mirroring the main GUI. The installer uses blurry
//! (frosted) glass; the main GUI keeps liquid glass.

pub mod install;
pub mod plan;
mod scan;

use install::{InstallEnv, InstallOptions, InstallReport, ProgressEvent};
use plan::{InstallDefaults, InstallPlan, PlanRequest};
use scan::ScanReport;
use tauri::Emitter;

/// Progress events for the install step. The frontend listens
/// before invoking execute_install.
pub const INSTALL_PROGRESS_EVENT: &str = "astrolabe://install-progress";

/// Scan this machine. Runs on a blocking thread because detection
/// reads sysfs and CPUID; the window stays responsive meanwhile.
#[tauri::command]
async fn scan_hardware() -> Result<ScanReport, String> {
    match tauri::async_runtime::spawn_blocking(scan::scan).await {
        Ok(result) => result,
        Err(e) => Err(format!("scan task failed: {e}")),
    }
}

/// Per-user default folder, platform names and payload presence
/// for the wizard.
#[tauri::command]
fn install_defaults() -> InstallDefaults {
    plan::defaults()
}

/// Validate the wizard choices and return the install plan. The
/// plan says whether Install may run (Linux per-user, portable
/// and custom modes) and, when it may not, why.
#[tauri::command]
fn build_install_plan(request: PlanRequest) -> Result<InstallPlan, String> {
    plan::build_plan(&request)
}

/// Execute the plan on Linux, emitting progress events as each
/// step runs. Runs on a blocking thread because it copies files;
/// a failure rolls the partial install back before returning.
#[tauri::command]
async fn execute_install(
    app: tauri::AppHandle,
    request: PlanRequest,
) -> Result<InstallReport, String> {
    let work = tauri::async_runtime::spawn_blocking(move || {
        let env = InstallEnv::real();
        let options = InstallOptions::default();
        install::execute(&request, &env, &options, &mut |event: ProgressEvent| {
            // A closed window must not fail the install; the
            // report still returns to whoever invoked us.
            let _ = app.emit(INSTALL_PROGRESS_EVENT, event);
        })
    });
    match work.await {
        Ok(result) => result,
        Err(e) => Err(format!("install task failed: {e}")),
    }
}

/// Launch the FALCON binary recorded in an install config.
/// install::resolve_launch refuses placeholder installs and any
/// path outside the install folder.
#[tauri::command]
fn launch_installed(install_dir: String) -> Result<String, String> {
    install::launch(std::path::Path::new(&install_dir)).map(|path| path.display().to_string())
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            scan_hardware,
            install_defaults,
            build_install_plan,
            execute_install,
            launch_installed
        ])
        .run(tauri::generate_context!())
        .expect("error while running Astrolabe");
}
