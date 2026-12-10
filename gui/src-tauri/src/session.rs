// Current signed-in account for this GUI session. Plain std only:
// no Tauri types here, so accounts, backend, wiring and terminal
// all share one definition of "whose data dir is active".
use std::path::PathBuf;
use std::sync::Mutex;

static CURRENT_ACCOUNT: Mutex<Option<String>> = Mutex::new(None);

pub fn set_current_account(username: Option<String>) {
    if let Ok(mut slot) = CURRENT_ACCOUNT.lock() {
        *slot = username;
    }
}

pub fn current_account() -> Option<String> {
    CURRENT_ACCOUNT.lock().ok().and_then(|slot| slot.clone())
}

pub fn falcon_data_dir() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".local/share/falcon"))
        .unwrap_or_else(|_| PathBuf::from(".local/share/falcon"))
}

pub fn current_account_data_dir() -> Option<PathBuf> {
    current_account().map(|u| falcon_data_dir().join("accounts").join(u))
}

// Per-account dir when signed in, else the shared falcon data dir.
pub fn current_data_dir_or_shared() -> PathBuf {
    current_account_data_dir().unwrap_or_else(falcon_data_dir)
}
