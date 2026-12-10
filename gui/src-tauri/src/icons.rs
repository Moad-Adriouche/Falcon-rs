// Desktop icon styles and the Linux install logic. Plain std plus
// serde_json only: no Tauri types here, so the logic is unit-testable
// and stays usable if the app shell changes framework later.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

pub const DEFAULT_STYLE: &str = "falcon-glass-dark";

pub struct IconStyle {
    pub id: &'static str,
    pub label: &'static str,
}

pub const STYLES: &[IconStyle] = &[
    IconStyle {
        id: "falcon-glass-dark",
        label: "Dark glass tile",
    },
    IconStyle {
        id: "falcon-glass-light",
        label: "Light glass tile",
    },
    IconStyle {
        id: "falcon-neon",
        label: "Neon glow",
    },
    IconStyle {
        id: "falcon-engraved",
        label: "Engraved glass",
    },
    IconStyle {
        id: "falcon-flat",
        label: "Flat original",
    },
    IconStyle {
        id: "falcon-wordmark",
        label: "Dark glass wordmark",
    },
    IconStyle {
        id: "falcon-gold",
        label: "Gold metal",
    },
    IconStyle {
        id: "falcon-outline",
        label: "White outline",
    },
    IconStyle {
        id: "falcon-gradient",
        label: "Blue-teal gradient",
    },
    IconStyle {
        id: "falcon-frosted",
        label: "Frosted milky glass",
    },
];

pub fn style_known(id: &str) -> bool {
    STYLES.iter().any(|s| s.id == id)
}

#[derive(Serialize)]
pub struct StyleInfo {
    pub id: String,
    pub label: String,
}

#[derive(Serialize)]
pub struct DesktopIconState {
    pub current: String,
    pub styles: Vec<StyleInfo>,
}

#[derive(Serialize)]
pub struct InstallReport {
    pub style: String,
    pub icon_path: String,
    pub desktop_path: String,
    pub window_icon_applied: bool,
    pub cache_refreshed: bool,
    pub warnings: Vec<String>,
}

fn config_file(config_dir: &Path) -> PathBuf {
    config_dir.join("desktop-icon.json")
}

pub fn read_choice(config_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(config_file(config_dir)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value.get("style")?.as_str().map(|s| s.to_string())
}

pub fn persist_choice(config_dir: &Path, style: &str) -> Result<(), String> {
    fs::create_dir_all(config_dir).map_err(|e| format!("cannot create config dir: {e}"))?;
    let text = serde_json::json!({ "style": style }).to_string();
    fs::write(config_file(config_dir), text)
        .map_err(|e| format!("cannot write desktop icon choice: {e}"))
}

// Bundled icon files live under resources/. In a dev run the bundle
// is not built, so fall back to the crate source tree.
fn find_resource(resource_dir: &Path, sub: &str, style: &str, ext: &str) -> Option<PathBuf> {
    let bundled = resource_dir.join(sub).join(format!("{style}.{ext}"));
    if bundled.is_file() {
        return Some(bundled);
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join(sub)
        .join(format!("{style}.{ext}"));
    if dev.is_file() {
        return Some(dev);
    }
    None
}

pub fn window_icon_bytes(style: &str, resource_dir: &Path) -> Option<Vec<u8>> {
    let path = find_resource(resource_dir, "brand-png", style, "png")?;
    fs::read(path).ok()
}

// Decode PNG bytes to raw RGBA pixels plus dimensions, the form
// tauri::image::Image::new_owned takes for a window icon.
pub fn decode_png_rgba(bytes: &[u8]) -> Option<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some((rgba.into_raw(), width, height))
}

// The installed .desktop file is named after the product (FALCON.desktop
// in the .deb); older or dev installs may use the identifier name.
// The user override must carry the SAME file name to shadow the
// installed entry instead of adding a duplicate launcher item.
fn system_desktop_entry() -> Option<PathBuf> {
    for name in ["rs.falcon.desktop", "FALCON.desktop"] {
        let path = Path::new("/usr/share/applications").join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn override_file_name(system: Option<&Path>) -> String {
    match system {
        Some(path) => path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "rs.falcon.desktop".to_string()),
        None => "rs.falcon.desktop".to_string(),
    }
}

// Install one style as the Linux desktop icon:
// copy the SVG to the user icon dir, write a user-level .desktop
// override that points Icon at it, refresh the icon cache and the
// desktop database (best effort), persist the choice. The installed
// /usr/share/applications file is never touched.
pub fn install_desktop_icon(
    style: &str,
    home: &Path,
    config_dir: &Path,
    resource_dir: &Path,
    exe_path: &Path,
) -> Result<InstallReport, String> {
    if !style_known(style) {
        return Err(format!("unknown desktop icon style: {style}"));
    }
    let svg = find_resource(resource_dir, "brand-svg", style, "svg")
        .ok_or_else(|| format!("icon file missing for style: {style}"))?;

    let icon_dir = home.join(".local/share/icons/hicolor/scalable/apps");
    fs::create_dir_all(&icon_dir).map_err(|e| format!("cannot create icon dir: {e}"))?;
    let icon_path = icon_dir.join("falcon.svg");
    fs::copy(&svg, &icon_path).map_err(|e| format!("cannot copy icon: {e}"))?;

    let apps_dir = home.join(".local/share/applications");
    fs::create_dir_all(&apps_dir).map_err(|e| format!("cannot create applications dir: {e}"))?;
    let system_entry = system_desktop_entry();
    let desktop_path = apps_dir.join(override_file_name(system_entry.as_deref()));

    let mut text = match &system_entry {
        Some(path) => fs::read_to_string(path).unwrap_or_default(),
        None => String::new(),
    };
    if text.trim().is_empty() {
        text = format!(
            "[Desktop Entry]\nName=FALCON\nExec={}\nIcon={}\nType=Application\nCategories=Utility;\nTerminal=false\n",
            exe_path.display(),
            icon_path.display()
        );
    }
    text = set_icon_line(&text, &icon_path);
    fs::write(&desktop_path, &text).map_err(|e| format!("cannot write desktop file: {e}"))?;

    persist_choice(config_dir, style)?;

    // Cache refreshes are best effort: a missing tool must not fail
    // the install, it only delays the launcher picking the new icon.
    let mut warnings = Vec::new();
    let cache_ok = refresh(&icon_dir, &apps_dir, &mut warnings);

    Ok(InstallReport {
        style: style.to_string(),
        icon_path: icon_path.display().to_string(),
        desktop_path: desktop_path.display().to_string(),
        window_icon_applied: false,
        cache_refreshed: cache_ok,
        warnings,
    })
}

// Replace the Icon= line of a .desktop file, or add one if missing.
fn set_icon_line(text: &str, icon_path: &Path) -> String {
    let mut out = String::new();
    let mut done = false;
    for line in text.lines() {
        if line.starts_with("Icon=") {
            out.push_str(&format!("Icon={}\n", icon_path.display()));
            done = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !done {
        out.push_str(&format!("Icon={}\n", icon_path.display()));
    }
    out
}

fn refresh(icon_dir: &Path, apps_dir: &Path, warnings: &mut Vec<String>) -> bool {
    let mut ok = true;
    let cache = Command::new("gtk-update-icon-cache")
        .args(["-f", "-t"])
        .arg(icon_dir.parent().unwrap_or(icon_dir))
        .output();
    match cache {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            ok = false;
            warnings.push(format!(
                "gtk-update-icon-cache exited {}",
                out.status.code().unwrap_or(-1)
            ));
        }
        Err(e) => {
            ok = false;
            warnings.push(format!("gtk-update-icon-cache not run: {e}"));
        }
    }
    let db = Command::new("update-desktop-database")
        .arg(apps_dir)
        .output();
    match db {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            ok = false;
            warnings.push(format!(
                "update-desktop-database exited {}",
                out.status.code().unwrap_or(-1)
            ));
        }
        Err(e) => {
            ok = false;
            warnings.push(format!("update-desktop-database not run: {e}"));
        }
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn scratch(name: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "falcon-icon-test-{}-{}-{}",
            std::process::id(),
            n,
            name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fake_resources(dir: &Path) -> PathBuf {
        let svg_dir = dir.join("resources/brand-svg");
        let png_dir = dir.join("resources/brand-png");
        fs::create_dir_all(&svg_dir).unwrap();
        fs::create_dir_all(&png_dir).unwrap();
        fs::write(svg_dir.join("falcon-neon.svg"), "<svg/>").unwrap();
        fs::write(png_dir.join("falcon-neon.png"), b"fake-png").unwrap();
        dir.join("resources")
    }

    #[test]
    fn style_lookup() {
        assert!(style_known("falcon-glass-dark"));
        assert!(style_known("falcon-neon"));
        assert!(!style_known("falcon-nope"));
        assert_eq!(DEFAULT_STYLE, "falcon-glass-dark");
        assert_eq!(STYLES.len(), 10);
    }

    #[test]
    fn override_name_shadows_installed_entry() {
        assert_eq!(
            override_file_name(Some(Path::new("/usr/share/applications/FALCON.desktop"))),
            "FALCON.desktop"
        );
        assert_eq!(
            override_file_name(Some(Path::new("/usr/share/applications/rs.falcon.desktop"))),
            "rs.falcon.desktop"
        );
        assert_eq!(override_file_name(None), "rs.falcon.desktop");
    }

    #[test]
    fn install_writes_icon_desktop_and_choice() {
        let base = scratch("install");
        let home = base.join("home");
        let config = base.join("config");
        let resources = fake_resources(&base);
        let exe = Path::new("/usr/bin/falcon-gui");

        let report = install_desktop_icon("falcon-neon", &home, &config, &resources, exe).unwrap();
        assert_eq!(report.style, "falcon-neon");
        assert!(Path::new(&report.icon_path).is_file());
        assert_eq!(fs::read_to_string(&report.icon_path).unwrap(), "<svg/>");
        assert!(Path::new(&report.desktop_path).is_file());
        let desktop = fs::read_to_string(&report.desktop_path).unwrap();
        assert!(desktop.contains("Icon="));
        assert!(desktop.contains(&report.icon_path));
        assert!(desktop.contains("Exec=/usr/bin/falcon-gui"));
        assert_eq!(read_choice(&config).as_deref(), Some("falcon-neon"));
        assert!(!report.window_icon_applied);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn install_rejects_unknown_style() {
        let base = scratch("reject");
        let home = base.join("home");
        let config = base.join("config");
        let resources = fake_resources(&base);
        let exe = Path::new("/usr/bin/falcon-gui");

        assert!(install_desktop_icon("falcon-nope", &home, &config, &resources, exe).is_err());
        assert!(read_choice(&config).is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn find_resource_missing_returns_none() {
        // No .xyz file exists in the fake resources or the real tree,
        // so the lookup must miss in both places.
        let base = scratch("missing");
        let resources = fake_resources(&base);
        assert!(find_resource(&resources, "brand-svg", "falcon-neon", "xyz").is_none());
        assert!(find_resource(&resources, "brand-png", "falcon-neon", "xyz").is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn icon_line_replaced_not_duplicated() {
        let text = "[Desktop Entry]\nName=FALCON\nIcon=old-icon\nType=Application\n";
        let out = set_icon_line(
            text,
            Path::new("/home/u/.local/share/icons/hicolor/scalable/apps/falcon.svg"),
        );
        assert_eq!(out.matches("Icon=").count(), 1);
        assert!(out.contains("Icon=/home/u/.local/share/icons/hicolor/scalable/apps/falcon.svg"));
        assert!(out.contains("Name=FALCON"));
    }

    #[test]
    fn icon_line_added_when_missing() {
        let text = "[Desktop Entry]\nName=FALCON\nType=Application\n";
        let out = set_icon_line(text, Path::new("/icons/falcon.svg"));
        assert!(out.contains("Icon=/icons/falcon.svg"));
    }

    #[test]
    fn window_icon_bytes_round_trip() {
        let base = scratch("png");
        let resources = fake_resources(&base);
        assert_eq!(
            window_icon_bytes("falcon-neon", &resources).as_deref(),
            Some(b"fake-png".as_slice())
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn choice_round_trip() {
        let base = scratch("choice");
        let config = base.join("config");
        assert!(read_choice(&config).is_none());
        persist_choice(&config, "falcon-gold").unwrap();
        assert_eq!(read_choice(&config).as_deref(), Some("falcon-gold"));
        let _ = fs::remove_dir_all(&base);
    }
}
