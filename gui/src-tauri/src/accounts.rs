// Local accounts: Argon2-hashed passwords, per-account data dirs.
// Store: ~/.config/rs.falcon.desktop/accounts/accounts.json (dir 0700, file 0600).
// Passwords are stored as Argon2id PHC strings only, never plaintext.
// The shared data dir (~/.local/share/falcon/) is never moved or deleted.
use crate::session;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountPublic {
    pub username: String,
    pub display_name: String,
    pub last_used_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountList {
    pub accounts: Vec<AccountPublic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AccountRecord {
    id: String,
    username: String,
    display_name: String,
    password_hash: String,
    created_unix: u64,
    last_used_unix: u64,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn store_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".config")
        .join("rs.falcon.desktop")
        .join("accounts")
}

fn store_path() -> PathBuf {
    store_dir().join("accounts.json")
}

fn load_store_from(path: &PathBuf) -> Result<Vec<AccountRecord>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text =
        fs::read_to_string(path).map_err(|e| format!("Could not read account store: {e}"))?;
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str(&text).map_err(|_| "Account store is unreadable.".to_string())
}

fn save_store_to(dir: &PathBuf, path: &PathBuf, records: &[AccountRecord]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Could not create account store: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    let text = serde_json::to_string_pretty(records)
        .map_err(|e| format!("Could not save accounts: {e}"))?;
    // Write to a temp file then rename, so a crash never leaves half a store.
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, text).map_err(|e| format!("Could not save accounts: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, path).map_err(|e| format!("Could not save accounts: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn load_store() -> Result<Vec<AccountRecord>, String> {
    load_store_from(&store_path())
}

fn save_store(records: &[AccountRecord]) -> Result<(), String> {
    save_store_to(&store_dir(), &store_path(), records)
}

fn valid_username(username: &str) -> bool {
    username.len() >= 3
        && username
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn validate_username(username: &str) -> Result<String, String> {
    let name = username.trim().to_string();
    if !valid_username(&name) {
        return Err("Pick a username (letters, numbers, _ or -).".to_string());
    }
    Ok(name)
}

fn validate_password(password: &str) -> Result<(), String> {
    if password.chars().count() < 8 {
        return Err("Use at least 8 characters.".to_string());
    }
    Ok(())
}

fn hash_password(password: &str) -> Result<String, String> {
    let salt = SaltString::generate(&mut OsRng);
    Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map(|h| h.to_string())
        .map_err(|e| format!("Could not hash password: {e}"))
}

fn verify_password(password: &str, hash: &str) -> bool {
    let parsed = match PasswordHash::new(hash) {
        Ok(h) => h,
        Err(_) => return false,
    };
    Argon2::default()
        .verify_password(password.as_bytes(), &parsed)
        .is_ok()
}

fn new_id() -> String {
    let mut bytes = [0u8; 8];
    OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn to_public(record: &AccountRecord) -> AccountPublic {
    AccountPublic {
        username: record.username.clone(),
        display_name: record.display_name.clone(),
        last_used_unix: record.last_used_unix,
    }
}

// Create conversations/ and projects/ under the signed-in account dir.
// The shared dir is left completely untouched.
fn ensure_account_dirs() {
    if let Some(dir) = session::current_account_data_dir() {
        let _ = fs::create_dir_all(dir.join("conversations"));
        let _ = fs::create_dir_all(dir.join("projects"));
    }
}

#[tauri::command]
pub fn falcon_list_accounts() -> AccountList {
    let mut records = load_store().unwrap_or_default();
    records.sort_by(|a, b| b.last_used_unix.cmp(&a.last_used_unix));
    AccountList {
        accounts: records.iter().map(to_public).collect(),
    }
}

#[tauri::command]
pub fn falcon_create_account(
    display_name: String,
    username: String,
    password: String,
) -> Result<AccountPublic, String> {
    let display_name = display_name.trim().to_string();
    if display_name.is_empty() {
        return Err("Give your account a display name.".to_string());
    }
    let username = validate_username(&username)?;
    validate_password(&password)?;
    let mut records = load_store()?;
    if records
        .iter()
        .any(|r| r.username.eq_ignore_ascii_case(&username))
    {
        return Err("That username is already taken on this device.".to_string());
    }
    let now = now_unix();
    let record = AccountRecord {
        id: new_id(),
        username: username.clone(),
        display_name,
        password_hash: hash_password(&password)?,
        created_unix: now,
        last_used_unix: now,
    };
    let public = to_public(&record);
    records.push(record);
    save_store(&records)?;
    session::set_current_account(Some(username));
    ensure_account_dirs();
    Ok(public)
}

#[tauri::command]
pub fn falcon_sign_in(username: String, password: String) -> Result<AccountPublic, String> {
    // Same generic error for unknown user and wrong password: no enumeration.
    let generic = "Incorrect username or password.".to_string();
    let mut records = load_store().map_err(|_| generic.clone())?;
    let found = records
        .iter_mut()
        .find(|r| r.username.eq_ignore_ascii_case(username.trim()));
    let record = match found {
        Some(r) => r,
        None => return Err(generic),
    };
    if !verify_password(&password, &record.password_hash) {
        return Err(generic);
    }
    record.last_used_unix = now_unix();
    let public = to_public(record);
    save_store(&records)?;
    session::set_current_account(Some(public.username.clone()));
    ensure_account_dirs();
    Ok(public)
}

#[tauri::command]
pub fn falcon_sign_out() {
    // Sign-out must not hand the next account a loaded model or a
    // running server: unload whatever /runtime reports, stop a
    // server we own, then clear the session. The next sign-in boots
    // the backend again from scratch (renderBoot in accounts.js).
    if let Some(name) = crate::api::runtime_status().loaded_model {
        let _ = crate::backend::unload_model(&name);
    }
    crate::backend::shutdown();
    session::set_current_account(None);
}

#[tauri::command]
pub fn falcon_current_account() -> Option<AccountPublic> {
    let current = session::current_account()?;
    let records = load_store().ok()?;
    records
        .iter()
        .find(|r| r.username.eq_ignore_ascii_case(&current))
        .map(to_public)
}

#[tauri::command]
pub fn falcon_delete_account(username: String, password: String) -> Result<(), String> {
    let current = session::current_account()
        .ok_or_else(|| "Sign in before deleting an account.".to_string())?;
    if !current.eq_ignore_ascii_case(username.trim()) {
        return Err("You can only delete the account you are signed in to.".to_string());
    }
    let mut records = load_store()?;
    let pos = records
        .iter()
        .position(|r| r.username.eq_ignore_ascii_case(&current))
        .ok_or_else(|| "Account not found on this device.".to_string())?;
    if !verify_password(&password, &records[pos].password_hash) {
        return Err("Incorrect password.".to_string());
    }
    // Capture the data dir before clearing the session.
    let data_dir = session::current_account_data_dir();
    records.remove(pos);
    save_store(&records)?;
    session::set_current_account(None);
    if let Some(dir) = data_dir {
        let _ = fs::remove_dir_all(dir);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_store() -> (PathBuf, PathBuf) {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("falcon-accounts-test-{n}-{}", now_unix()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("accounts.json");
        (dir, path)
    }

    #[test]
    fn username_validation() {
        assert!(valid_username("falcon"));
        assert!(valid_username("user-1_x"));
        assert!(valid_username("Ab3"));
        assert!(!valid_username("ab"));
        assert!(!valid_username(""));
        assert!(!valid_username("has space"));
        assert!(!valid_username("bad!"));
        assert!(validate_username("  falcon  ").is_ok());
        assert!(validate_username("x").is_err());
    }

    #[test]
    fn password_validation() {
        assert!(validate_password("12345678").is_ok());
        assert!(validate_password("short").is_err());
        assert!(validate_password("").is_err());
    }

    #[test]
    fn argon2_hash_round_trip() {
        let hash = hash_password("correct horse battery").expect("hash");
        assert!(hash.starts_with("$argon2id$"));
        assert!(verify_password("correct horse battery", &hash));
        assert!(!verify_password("wrong password", &hash));
        assert!(!verify_password("correct horse batter", &hash));
    }

    #[test]
    fn store_round_trip_in_temp_dir() {
        let (dir, path) = temp_store();
        let record = AccountRecord {
            id: new_id(),
            username: "falcon".to_string(),
            display_name: "Falcon User".to_string(),
            password_hash: hash_password("s3cretpass").unwrap(),
            created_unix: 100,
            last_used_unix: 200,
        };
        assert_eq!(record.id.len(), 16);
        save_store_to(&dir, &path, &[record]).unwrap();
        let loaded = load_store_from(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].username, "falcon");
        assert_eq!(loaded[0].display_name, "Falcon User");
        assert!(verify_password("s3cretpass", &loaded[0].password_hash));
        assert!(!verify_password("nope-nope-no", &loaded[0].password_hash));
        // Missing file loads as an empty store.
        let missing = dir.join("nope.json");
        assert!(load_store_from(&missing).unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sign_in_wrong_password_errors() {
        let hash = hash_password("right-password").unwrap();
        assert!(!verify_password("wrong-password", &hash));
        // Same generic error path for unknown user: verify against a
        // dummy hash still fails, so both branches return one error.
        assert!(!verify_password("anything", "$argon2id$v=19$m=19456,t=2,p=1$AAAAAAAAAAAAAAAAAAAAAA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"));
    }
}
