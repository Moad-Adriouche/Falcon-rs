// Single-instance guard and main-window state.
//
// The guard is a small lock file in the FALCON data dir. A second
// launch writes an activation request beside it and exits; the
// first process polls that file at a low rate and focuses its
// window. This avoids another plugin dependency and works the
// same in portable and installed builds. A lock whose owner pid
// is gone is stale and can be taken over. Where pid liveness
// cannot be checked, only a very old lock is treated as stale.

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const LOCK_FILE: &str = "gui-instance.lock";
const ACTIVATE_FILE: &str = "gui-instance.activate";
const WINDOW_FILE: &str = "gui-window.json";
const UNKNOWN_OWNER_STALE_AFTER: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowState {
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
    pub maximized: bool,
}

impl WindowState {
    pub fn sane(self) -> Option<Self> {
        if !(640..=16384).contains(&self.width) || !(480..=16384).contains(&self.height) {
            return None;
        }
        if !(-16384..=32768).contains(&self.x) || !(-16384..=32768).contains(&self.y) {
            return None;
        }
        Some(self)
    }
}

pub struct InstanceGuard {
    lock_path: PathBuf,
    token: String,
}

static GUARD: Mutex<Option<InstanceGuard>> = Mutex::new(None);
static ACTIVATION_SEEN: Mutex<Option<String>> = Mutex::new(None);
static WATCHING: AtomicBool = AtomicBool::new(false);

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn owner_pid(text: &str) -> Option<u32> {
    text.split_whitespace().next()?.parse().ok()
}

fn pid_alive(pid: u32) -> Option<bool> {
    if pid == std::process::id() {
        return Some(true);
    }
    #[cfg(target_os = "linux")]
    {
        return Some(Path::new(&format!("/proc/{pid}")).exists());
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

fn lock_is_stale(path: &Path) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return true;
    };
    if let Some(pid) = owner_pid(&text) {
        if let Some(alive) = pid_alive(pid) {
            return !alive;
        }
    }
    fs::metadata(path)
        .and_then(|m| m.modified())
        .and_then(|m| m.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age >= UNKNOWN_OWNER_STALE_AFTER)
}

fn write_activation(dir: &Path) {
    let path = dir.join(ACTIVATE_FILE);
    let value = format!("{} {}\n", std::process::id(), now_nanos());
    let tmp = dir.join(format!(".{ACTIVATE_FILE}.tmp-{}", std::process::id()));
    if fs::write(&tmp, value).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

/// Acquire the GUI instance lock in `dir`. Returns false when a
/// live first instance was asked to focus instead.
pub fn acquire_instance(dir: &Path) -> std::io::Result<bool> {
    fs::create_dir_all(dir)?;
    let lock_path = dir.join(LOCK_FILE);
    let token = format!("{} {}\n", std::process::id(), now_nanos());
    for _ in 0..3 {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                file.write_all(token.as_bytes())?;
                file.sync_all()?;
                let mut slot = GUARD.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(InstanceGuard { lock_path, token });
                return Ok(true);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if lock_is_stale(&lock_path) {
                    let _ = fs::remove_file(&lock_path);
                    continue;
                }
                write_activation(dir);
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
    }
    write_activation(dir);
    Ok(false)
}

pub fn release_instance() {
    let mut slot = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(guard) = slot.take() {
        if fs::read_to_string(&guard.lock_path).is_ok_and(|text| text == guard.token) {
            let _ = fs::remove_file(&guard.lock_path);
        }
    }
}

fn activation_changed(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join(ACTIVATE_FILE)) else {
        return false;
    };
    let mut seen = ACTIVATION_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.as_deref() == Some(text.as_str()) {
        false
    } else {
        *seen = Some(text);
        true
    }
}

/// Watch for second-launch activation requests and focus the
/// main window. Polling four times a second on one tiny file is
/// cheaper than another dependency for this job.
pub fn watch_activation(app: tauri::AppHandle, dir: PathBuf) {
    if WATCHING.swap(true, Ordering::SeqCst) {
        return;
    }
    // Requests from before this process started are not ours.
    let _ = activation_changed(&dir);
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(250));
        if activation_changed(&dir) {
            use tauri::Manager;
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }
    });
}

pub fn load_window_state(dir: &Path) -> Option<WindowState> {
    let text = fs::read_to_string(dir.join(WINDOW_FILE)).ok()?;
    serde_json::from_str::<WindowState>(&text).ok()?.sane()
}

pub fn save_window_state(dir: &Path, state: WindowState) {
    let Some(state) = state.sane() else {
        return;
    };
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    let Ok(text) = serde_json::to_string(&state) else {
        return;
    };
    let tmp = dir.join(format!(".{WINDOW_FILE}.tmp-{}", std::process::id()));
    if fs::write(&tmp, text).is_ok() {
        let _ = fs::rename(&tmp, dir.join(WINDOW_FILE));
    }
}

pub fn restore_window(window: &tauri::WebviewWindow, dir: &Path) {
    let Some(state) = load_window_state(dir) else {
        return;
    };
    let _ = window.set_size(tauri::PhysicalSize::new(state.width, state.height));
    let _ = window.set_position(tauri::PhysicalPosition::new(state.x, state.y));
    if state.maximized {
        let _ = window.maximize();
    }
}

pub fn capture_window(window: &tauri::WebviewWindow, dir: &Path) {
    let Ok(size) = window.inner_size() else {
        return;
    };
    let Ok(position) = window.outer_position() else {
        return;
    };
    let maximized = window.is_maximized().unwrap_or(false);
    if maximized {
        if let Some(mut previous) = load_window_state(dir) {
            previous.maximized = true;
            save_window_state(dir, previous);
            return;
        }
    }
    save_window_state(
        dir,
        WindowState {
            width: size.width,
            height: size.height,
            x: position.x,
            y: position.y,
            maximized,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "falcon-window-state-{}-{n}-{}",
            std::process::id(),
            now_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn window_state_round_trip_and_sanity() {
        let dir = temp_dir();
        let state = WindowState {
            width: 1280,
            height: 800,
            x: 40,
            y: 30,
            maximized: true,
        };
        save_window_state(&dir, state);
        assert_eq!(load_window_state(&dir), Some(state));
        save_window_state(&dir, WindowState { width: 10, ..state });
        assert_eq!(load_window_state(&dir), Some(state));
        fs::write(dir.join(WINDOW_FILE), "not json").unwrap();
        assert_eq!(load_window_state(&dir), None);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn stale_lock_is_taken_over_and_live_lock_activates() {
        let dir = temp_dir();
        fs::write(dir.join(LOCK_FILE), "999999999 old\n").unwrap();
        assert!(acquire_instance(&dir).unwrap());
        assert!(!acquire_instance(&dir).unwrap());
        assert!(dir.join(ACTIVATE_FILE).exists());
        release_instance();
        assert!(!dir.join(LOCK_FILE).exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn activation_change_is_reported_once() {
        let dir = temp_dir();
        write_activation(&dir);
        assert!(activation_changed(&dir));
        assert!(!activation_changed(&dir));
        let _ = fs::remove_dir_all(dir);
    }
}
