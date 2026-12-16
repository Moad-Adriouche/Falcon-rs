// Local accounts: Argon2-hashed passwords, per-account data dirs.
// Store: ~/.config/rs.falcon.desktop/accounts/accounts.json (dir 0700, file 0600).
// Passwords are stored as Argon2id PHC strings only, never plaintext.
// The shared data dir (~/.local/share/falcon/) is never moved or deleted.
// Session guard: list/create/sign-in/sign-out/current-account are on
// the open list in session.rs (the lock screen needs them, and they
// expose no account data). Delete is guarded below.
//
// Sign-in throttling: every attempt runs exactly one Argon2 verify,
// against the account hash when the username exists and against a
// fixed dummy hash when it does not, so unknown user, wrong password
// and locked account all take the same time and return the same
// generic error. Failures are counted per username; from the fifth
// failure the username locks for 30 seconds, doubling per further
// failure up to 15 minutes. Attempts during a lock still verify (for
// timing) but are always refused and neither extend the lock nor add
// to the counter, so an attacker cannot keep a real user locked out
// forever and guesses made during a lock reveal nothing. A success
// resets the counter. Counters for real accounts persist in the
// account record; counters for unknown usernames live only in memory
// (persisting them would let strangers grow the store), so a restart
// clears unknown-name locks but not real-account locks.
use crate::session;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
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
    // Sign-in throttling state. Defaulted so stores written before
    // throttling existed still load.
    #[serde(default)]
    failed_sign_ins: u32,
    #[serde(default)]
    locked_until_unix: u64,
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

// Fixed hash with the same Argon2id parameters Argon2::default()
// hashes with (m=19456, t=2, p=1), verified against when the
// username does not exist so that path costs the same Argon2 work
// as a wrong password for a real account. The salt and hash bytes
// are all zero; no password verifies against it in practice, and
// the result is discarded either way.
const DUMMY_HASH: &str = "$argon2id$v=19$m=19456,t=2,p=1$AAAAAAAAAAAAAAAAAAAAAA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

// Failures allowed before locking starts, the first lock length,
// and the longest a lock can grow to.
const FREE_FAILURES: u32 = 4;
const FIRST_LOCK_SECS: u64 = 30;
const MAX_LOCK_SECS: u64 = 15 * 60;

/// Lock length after `failures` consecutive failures: none for the
/// first few (typos), then doubling from 30 seconds, capped.
fn lockout_secs(failures: u32) -> u64 {
    if failures <= FREE_FAILURES {
        return 0;
    }
    let doublings = (failures - FREE_FAILURES - 1).min(10);
    (FIRST_LOCK_SECS << doublings).min(MAX_LOCK_SECS)
}

/// Per-username failure counter and lock deadline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Throttle {
    failures: u32,
    locked_until_unix: u64,
}

impl Throttle {
    fn is_locked(&self, now: u64) -> bool {
        now < self.locked_until_unix
    }

    /// Count one failure at `now` and set the lock it earns.
    /// Callers must not call this while locked: locked attempts
    /// neither extend the lock nor grow the counter.
    fn record_failure(&mut self, now: u64) {
        self.failures = self.failures.saturating_add(1);
        self.locked_until_unix = now + lockout_secs(self.failures);
    }

    fn record_success(&mut self) {
        *self = Throttle::default();
    }
}

// Failure counters for usernames with no account, keyed by
// lowercased username. Bounded: once the map is full, entries that
// are not currently locked are dropped to make room, so spraying
// invented usernames cannot grow it without limit. Dropping an
// unlocked counter only resets that name towards its first lock.
const MAX_UNKNOWN_THROTTLES: usize = 512;

fn unknown_throttles() -> &'static Mutex<HashMap<String, Throttle>> {
    static MAP: OnceLock<Mutex<HashMap<String, Throttle>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn unknown_throttle(username_key: &str) -> Throttle {
    unknown_throttles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(username_key)
        .copied()
        .unwrap_or_default()
}

fn note_unknown_failure(username_key: &str, now: u64) {
    let mut map = unknown_throttles()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if map.len() >= MAX_UNKNOWN_THROTTLES && !map.contains_key(username_key) {
        map.retain(|_, t| t.is_locked(now));
    }
    if map.len() < MAX_UNKNOWN_THROTTLES || map.contains_key(username_key) {
        map.entry(username_key.to_string())
            .or_default()
            .record_failure(now);
    }
}

fn clear_unknown_throttle(username_key: &str) {
    unknown_throttles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(username_key);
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
        failed_sign_ins: 0,
        locked_until_unix: 0,
    };
    let public = to_public(&record);
    records.push(record);
    save_store(&records)?;
    // Failed guesses against this name before it existed must not
    // lock the brand new account.
    clear_unknown_throttle(&username.to_lowercase());
    session::set_current_account(Some(username));
    ensure_account_dirs();
    Ok(public)
}

#[tauri::command]
pub fn falcon_sign_in(username: String, password: String) -> Result<AccountPublic, String> {
    // Same generic error for unknown user, wrong password and locked
    // account: no enumeration. Every path also runs exactly one
    // Argon2 verify, so the timing matches too.
    let generic = "Incorrect username or password.".to_string();
    let now = now_unix();
    let username_key = username.trim().to_lowercase();
    let mut records = match load_store() {
        Ok(records) => records,
        Err(_) => {
            let _ = verify_password(&password, DUMMY_HASH);
            return Err(generic);
        }
    };
    let pos = records
        .iter()
        .position(|r| r.username.eq_ignore_ascii_case(username.trim()));
    let Some(pos) = pos else {
        // Unknown username: dummy verify for timing, then count the
        // failure in memory so invented names throttle like real
        // ones. A locked name is refused without extending its lock.
        let throttle = unknown_throttle(&username_key);
        let _ = verify_password(&password, DUMMY_HASH);
        if !throttle.is_locked(now) {
            note_unknown_failure(&username_key, now);
        }
        return Err(generic);
    };
    let record = &mut records[pos];
    let mut throttle = Throttle {
        failures: record.failed_sign_ins,
        locked_until_unix: record.locked_until_unix,
    };
    let locked = throttle.is_locked(now);
    // Verify even while locked, so a locked attempt costs the same
    // as any other and reveals nothing about the password.
    let password_ok = verify_password(&password, &record.password_hash);
    if locked {
        return Err(generic);
    }
    if !password_ok {
        throttle.record_failure(now);
        record.failed_sign_ins = throttle.failures;
        record.locked_until_unix = throttle.locked_until_unix;
        // A store that cannot save must not change the error.
        let _ = save_store(&records);
        return Err(generic);
    }
    throttle.record_success();
    record.failed_sign_ins = throttle.failures;
    record.locked_until_unix = throttle.locked_until_unix;
    record.last_used_unix = now;
    let public = to_public(record);
    save_store(&records)?;
    clear_unknown_throttle(&username_key);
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

fn change_password_in_store(
    dir: &PathBuf,
    path: &PathBuf,
    username: &str,
    old_password: &str,
    new_password: &str,
) -> Result<(), String> {
    validate_password(new_password)?;
    if old_password == new_password {
        return Err("Choose a different password.".to_string());
    }
    let mut records = load_store_from(path)?;
    let pos = records
        .iter()
        .position(|r| r.username.eq_ignore_ascii_case(username.trim()))
        .ok_or_else(|| "Account not found on this device.".to_string())?;
    if !verify_password(old_password, &records[pos].password_hash) {
        let mut throttle = Throttle {
            failures: records[pos].failed_sign_ins,
            locked_until_unix: records[pos].locked_until_unix,
        };
        if !throttle.is_locked(now_unix()) {
            throttle.record_failure(now_unix());
            records[pos].failed_sign_ins = throttle.failures;
            records[pos].locked_until_unix = throttle.locked_until_unix;
            let _ = save_store_to(dir, path, &records);
        }
        return Err("Incorrect current password.".to_string());
    }
    records[pos].password_hash = hash_password(new_password)?;
    records[pos].failed_sign_ins = 0;
    records[pos].locked_until_unix = 0;
    records[pos].last_used_unix = now_unix();
    save_store_to(dir, path, &records)
}

#[tauri::command]
pub fn falcon_change_account_password(
    old_password: String,
    new_password: String,
) -> Result<(), String> {
    let current = session::require_session()?;
    change_password_in_store(
        &store_dir(),
        &store_path(),
        &current,
        &old_password,
        &new_password,
    )
}

#[tauri::command]
pub fn falcon_delete_account(username: String, password: String) -> Result<(), String> {
    let current = session::require_session()?;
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
            failed_sign_ins: 3,
            locked_until_unix: 400,
        };
        assert_eq!(record.id.len(), 16);
        save_store_to(&dir, &path, &[record]).unwrap();
        let loaded = load_store_from(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].username, "falcon");
        assert_eq!(loaded[0].display_name, "Falcon User");
        assert_eq!(loaded[0].failed_sign_ins, 3);
        assert_eq!(loaded[0].locked_until_unix, 400);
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
        assert!(!verify_password("anything", DUMMY_HASH));
    }

    #[test]
    fn dummy_hash_parses_with_default_parameters() {
        // The dummy must parse (a parse failure would skip the
        // Argon2 work and reopen the timing leak) and carry the
        // same cost parameters a fresh hash gets.
        let parsed = PasswordHash::new(DUMMY_HASH).expect("dummy hash parses");
        assert_eq!(parsed.algorithm.as_str(), "argon2id");
        let fresh = hash_password("some-password").unwrap();
        let fresh = PasswordHash::new(&fresh).unwrap();
        assert_eq!(parsed.params, fresh.params);
        assert_eq!(parsed.salt.map(|s| s.len()), fresh.salt.map(|s| s.len()));
    }

    #[test]
    fn lockout_schedule_doubles_then_caps() {
        assert_eq!(lockout_secs(0), 0);
        assert_eq!(lockout_secs(FREE_FAILURES), 0);
        assert_eq!(lockout_secs(FREE_FAILURES + 1), 30);
        assert_eq!(lockout_secs(FREE_FAILURES + 2), 60);
        assert_eq!(lockout_secs(FREE_FAILURES + 3), 120);
        assert_eq!(lockout_secs(FREE_FAILURES + 5), 480);
        assert_eq!(lockout_secs(FREE_FAILURES + 6), MAX_LOCK_SECS);
        assert_eq!(lockout_secs(u32::MAX), MAX_LOCK_SECS);
    }

    #[test]
    fn throttle_locks_after_free_failures_and_success_resets() {
        let mut t = Throttle::default();
        let start = 1_000;
        for _ in 0..FREE_FAILURES {
            t.record_failure(start);
            assert!(!t.is_locked(start));
        }
        t.record_failure(start);
        assert!(t.is_locked(start));
        assert!(t.is_locked(start + 29));
        assert!(!t.is_locked(start + 30));
        // The next failure after the lock expires doubles it.
        t.record_failure(start + 30);
        assert!(t.is_locked(start + 30 + 59));
        assert!(!t.is_locked(start + 30 + 60));
        t.record_success();
        assert_eq!(t, Throttle::default());
        assert!(!t.is_locked(start));
    }

    #[test]
    fn old_store_without_throttle_fields_loads() {
        let (dir, path) = temp_store();
        let old = r#"[{"id":"0123456789abcdef","username":"falcon","display_name":"Falcon User","password_hash":"$argon2id$v=19$m=19456,t=2,p=1$AAAAAAAAAAAAAAAAAAAAAA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA","created_unix":100,"last_used_unix":200}]"#;
        fs::write(&path, old).unwrap();
        let loaded = load_store_from(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].failed_sign_ins, 0);
        assert_eq!(loaded[0].locked_until_unix, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn change_password_requires_old_and_resets_throttle() {
        let (dir, path) = temp_store();
        let record = AccountRecord {
            id: new_id(),
            username: "falcon".to_string(),
            display_name: "Falcon User".to_string(),
            password_hash: hash_password("old-password").unwrap(),
            created_unix: 100,
            last_used_unix: 200,
            failed_sign_ins: 3,
            locked_until_unix: 0,
        };
        save_store_to(&dir, &path, &[record]).unwrap();
        assert!(
            change_password_in_store(&dir, &path, "falcon", "wrong-password", "new-password")
                .is_err()
        );
        let loaded = load_store_from(&path).unwrap();
        assert_eq!(loaded[0].failed_sign_ins, 4);
        assert!(verify_password("old-password", &loaded[0].password_hash));
        change_password_in_store(&dir, &path, "falcon", "old-password", "new-password").unwrap();
        let loaded = load_store_from(&path).unwrap();
        assert!(!verify_password("old-password", &loaded[0].password_hash));
        assert!(verify_password("new-password", &loaded[0].password_hash));
        assert_eq!(loaded[0].failed_sign_ins, 0);
        assert_eq!(loaded[0].locked_until_unix, 0);
        assert!(
            change_password_in_store(&dir, &path, "falcon", "new-password", "new-password")
                .is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_account_fails_signed_out() {
        let _lock = session::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        session::set_current_account(None);
        let err =
            falcon_delete_account("alice".to_string(), "whatever-pass".to_string()).unwrap_err();
        assert_eq!(err, session::SIGNED_OUT_ERROR);
    }
}
