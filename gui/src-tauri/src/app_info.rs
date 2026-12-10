// Plain app metadata. No Tauri dependency here, so any future GUI
// framework can reuse it as-is.
use serde::Serialize;

#[derive(Serialize)]
pub struct AppInfo {
    pub name: &'static str,
    pub version: &'static str,
}

pub fn app_info() -> AppInfo {
    AppInfo {
        name: "FALCON",
        version: env!("CARGO_PKG_VERSION"),
    }
}
