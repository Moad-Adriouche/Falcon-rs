//! API key store for the admin endpoints (extends D-06).
//!
//! Keys live in `<data dir>/api_keys.json` (the resolved data
//! dir, the per-OS default from `falcon_core::paths`). A key is
//! either admin-scoped (accepted wherever the D-06 admin token
//! is accepted) or chat-scoped (generation and read endpoints
//! only; the route guard in `routes` refuses it on admin
//! routes). Keys written before scopes existed have no `scope`
//! field and load as admin, so old stores keep working. Only
//! the SHA-256 hash of a secret is stored; the full secret is
//! shown once at creation and never again. The file is re-read
//! on every auth check, so CLI changes take effect without a
//! server restart. A missing or unreadable file means D-06
//! token only: never fail open, never fail closed on it.
//!
//! Writers (CLI create/revoke/delete, the server recording
//! `last_used_unix`) hold an advisory lock file next to the
//! store for the whole load-modify-save, and saves are atomic
//! (unique temp file, fsync, rename, fsync of the directory),
//! so two processes cannot lose each other's update or
//! resurrect a revoked key.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use falcon_core::config::resolved_data_dir;
use falcon_core::error::{FalconError, Result};

/// File name of the key store inside the FALCON data dir.
pub const KEYS_FILE_NAME: &str = "api_keys.json";

/// Where the key store lives inside a data dir:
/// `<data dir>/api_keys.json`. Callers with a config in hand
/// pass `falcon_core::config::resolve_data_dir(Some(&config.data_dir))`
/// so an explicit `--config` file decides the location.
pub fn keys_path_in(data_dir: &Path) -> PathBuf {
    data_dir.join(KEYS_FILE_NAME)
}

/// The key store path when no config is in hand.
/// `FALCON_API_KEYS_PATH` is a test seam: point the store at
/// another path. Only read here and in tests, never a user
/// option. Mirrors the `FALCON_HF_BASE_URL` seam used by
/// `falcon pull`, and stays more specific than the data-dir
/// resolution, so it wins when both are set. Without it, the
/// store goes through the one resolution path (env var, then
/// the default config file's `data_dir`, then the built-in
/// default). Before v0.0.6 this hardcoded the built-in
/// default, so a custom `data_dir` moved run history but not
/// the keys.
pub fn keys_path() -> PathBuf {
    if let Some(path) = std::env::var_os("FALCON_API_KEYS_PATH") {
        PathBuf::from(path)
    } else {
        keys_path_in(&resolved_data_dir())
    }
}

/// What a key may do. `Admin` is the pre-scope behaviour: the
/// key stands in for the D-06 token everywhere. `Chat` covers
/// generation and read endpoints only, never load/unload or
/// key management. Serialized lowercase: `"admin"` / `"chat"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KeyScope {
    #[default]
    Admin,
    Chat,
}

impl KeyScope {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeyScope::Admin => "admin",
            KeyScope::Chat => "chat",
        }
    }

    /// Parse the wire form (`"admin"` or `"chat"`), for the CLI
    /// flag and the create-key request body.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "admin" => Some(KeyScope::Admin),
            "chat" => Some(KeyScope::Chat),
            _ => None,
        }
    }
}

/// One stored key. `hash` is the SHA-256 hex of the full secret;
/// no plaintext is ever written to disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyEntry {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub hash: String,
    pub created_unix: i64,
    pub expires_unix: Option<i64>,
    pub revoked: bool,
    /// Absent in stores written before scopes: those keys were
    /// full admin keys, so the default is `Admin`.
    #[serde(default)]
    pub scope: KeyScope,
    /// Last successful auth, unix seconds. Absent until the
    /// key is first used. Writes are throttled (see
    /// `record_last_used`), so this can lag real use by up to
    /// `LAST_USED_THROTTLE_SECS`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_unix: Option<i64>,
}

impl ApiKeyEntry {
    /// Display status at `now`: active, revoked, or expired.
    /// Revoked wins over expired: a revoked key stays revoked.
    pub fn status(&self, now: i64) -> &'static str {
        if self.revoked {
            "revoked"
        } else if self.is_expired(now) {
            "expired"
        } else {
            "active"
        }
    }

    pub fn is_expired(&self, now: i64) -> bool {
        match self.expires_unix {
            Some(expires) => now >= expires,
            None => false,
        }
    }
}

/// The whole store file: a list of entries, append-only by id.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApiKeyStore {
    #[serde(default)]
    pub keys: Vec<ApiKeyEntry>,
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Read exactly `n` random bytes from the OS, through
/// `falcon_core::paths::os_random_bytes` (`/dev/urandom` on
/// Unix, `BCryptGenRandom` on Windows). Key secrets and ids
/// come from here, so there is no predictable fallback.
fn random_bytes(n: usize) -> Result<Vec<u8>> {
    falcon_core::paths::os_random_bytes(n)
        .map_err(|e| FalconError::Internal(format!("cannot read OS random bytes: {e}")))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// SHA-256 hex of a presented secret. Compared against the
/// stored hash; the secret itself is never stored or logged.
pub fn hash_secret(secret: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    hex(&hasher.finalize())
}

/// Constant-time compare, so a wrong value does not fail faster
/// than a right one. Same shape as the D-06 token compare.
fn hashes_equal(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Load the store. A missing file is an empty store; a corrupt
/// file is an error, so a damaged store fails loudly in the CLI
/// instead of silently dropping keys.
pub fn load(path: &Path) -> Result<ApiKeyStore> {
    match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| FalconError::Internal(format!("cannot parse {}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ApiKeyStore::default()),
        Err(e) => Err(FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        }),
    }
}

/// Load for auth checks: any failure means an empty store, so a
/// missing or unreadable file falls back to D-06 token only.
fn load_lenient(path: &Path) -> ApiKeyStore {
    load(path).unwrap_or_default()
}

// Cross-process write safety. The same small lock + atomic
// write pair is repeated in the model registry, the MCP
// registry and the conversation store; there is no shared
// crate all four may grow without touching other files.

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// How long a writer waits for the lock before giving up. The
/// critical sections are one small file read plus write, so
/// this is generous; hitting it means something is stuck.
const LOCK_TIMEOUT: Duration = Duration::from_secs(5);
/// A lock file older than this is treated as abandoned (the
/// holder crashed) and taken over. Far longer than any real
/// critical section, so a live holder is never stolen from.
const LOCK_STALE_AFTER: Duration = Duration::from_secs(30);

fn io_err(path: &Path, source: std::io::Error) -> FalconError {
    FalconError::Io {
        path: Some(path.to_path_buf()),
        source,
    }
}

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
    }
    Ok(())
}

/// Advisory lock: `<file>.lock` created with `create_new`, so
/// exactly one process (or thread) holds it. The file holds a
/// unique token; dropping the guard removes the file only when
/// the token is still ours, so a lock that was taken over as
/// stale is never deleted from under its new holder.
struct FileLock {
    lock_path: PathBuf,
    token: String,
}

impl FileLock {
    fn acquire(path: &Path, timeout: Duration) -> Result<Self> {
        Self::acquire_with(path, timeout, LOCK_STALE_AFTER)
    }

    fn acquire_with(path: &Path, timeout: Duration, stale_after: Duration) -> Result<Self> {
        ensure_parent(path)?;
        let lock_path = lock_path_for(path);
        let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let token = format!("{}-{n}", std::process::id());
        let deadline = Instant::now() + timeout;
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut file) => {
                    // Best effort: the token only guards the
                    // stale takeover and drop paths.
                    let _ = file.write_all(token.as_bytes());
                    let _ = file.sync_all();
                    return Ok(Self { lock_path, token });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if lock_is_stale(&lock_path, stale_after) {
                        // Re-check before removing: another
                        // waiter may have taken over already and
                        // the file we saw is gone or replaced.
                        let seen = fs::read_to_string(&lock_path).unwrap_or_default();
                        if lock_is_stale(&lock_path, stale_after)
                            && fs::read_to_string(&lock_path).unwrap_or_default() == seen
                        {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                    if Instant::now() >= deadline {
                        return Err(FalconError::Internal(format!(
                            "timed out waiting for the lock on {} ({}); \
                             another falcon process may be writing it",
                            path.display(),
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => return Err(io_err(&lock_path, e)),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if fs::read_to_string(&self.lock_path).is_ok_and(|text| text == self.token) {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".lock");
    path.with_file_name(name)
}

fn lock_is_stale(lock_path: &Path, stale_after: Duration) -> bool {
    fs::metadata(lock_path)
        .and_then(|meta| meta.modified())
        .and_then(|modified| modified.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age >= stale_after)
}

/// Write `text` to `path` so readers only ever see the old
/// file or the new one: unique temp file in the same
/// directory (pid plus counter, so concurrent writers never
/// share a temp name), fsync, rename, then fsync the
/// directory so the rename itself survives a crash. `mode`
/// sets permissions on the temp file before the rename.
fn atomic_write(path: &Path, text: &str, mode: Option<u32>) -> Result<()> {
    ensure_parent(path)?;
    let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp-{}-{n}-{nanos}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let write = |tmp: &Path| -> Result<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp)
            .map_err(|e| io_err(tmp, e))?;
        #[cfg(unix)]
        if let Some(mode) = mode {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(mode))
                .map_err(|e| io_err(tmp, e))?;
        }
        #[cfg(not(unix))]
        let _ = mode;
        file.write_all(text.as_bytes())
            .map_err(|e| io_err(tmp, e))?;
        file.sync_all().map_err(|e| io_err(tmp, e))?;
        Ok(())
    };
    if let Err(e) = write(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        io_err(path, e)
    })?;
    // Best effort: some filesystems refuse to sync a directory.
    if let Some(parent) = path.parent() {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

/// Save the store atomically with 0600 permissions, so a
/// half-written file never replaces a good one and other users
/// cannot read the hashes. Callers hold the lock; this only
/// makes the write itself atomic.
fn save(path: &Path, store: &ApiKeyStore) -> Result<()> {
    let text = serde_json::to_string_pretty(store)
        .map_err(|e| FalconError::Internal(format!("cannot render key store: {e}")))?;
    atomic_write(path, &text, Some(0o600))
}

/// Create an admin-scoped key. This is the original behaviour
/// and stays the default for the existing CLI and GUI flows;
/// use `create_scoped` for a chat-scoped key.
pub fn create(path: &Path, name: &str, expires_days: Option<i64>) -> Result<(ApiKeyEntry, String)> {
    create_scoped(path, name, expires_days, KeyScope::Admin)
}

/// Create a key with an explicit scope: generate the secret,
/// store only its hash, and return the entry plus the secret.
/// The caller prints the secret once; it is never stored or
/// returned again. The load-modify-save runs under the lock,
/// so a concurrent revoke cannot be overwritten (and a revoked
/// key cannot come back) whatever order processes run in.
pub fn create_scoped(
    path: &Path,
    name: &str,
    expires_days: Option<i64>,
    scope: KeyScope,
) -> Result<(ApiKeyEntry, String)> {
    let name = name.trim();
    if name.is_empty() {
        return Err(FalconError::Internal(
            "key name must not be empty".to_string(),
        ));
    }
    if let Some(days) = expires_days {
        if !(1..=3650).contains(&days) {
            return Err(FalconError::Internal(format!(
                "expires_days {days} is out of range (1 to 3650, or omit for no expiry)"
            )));
        }
    }
    let random = hex(&random_bytes(16)?);
    let secret = format!("fk_live_{random}");
    let prefix = format!("fk_live_{}", &random[..4]);
    let now = now_unix();
    let entry = ApiKeyEntry {
        id: format!("key_{}", hex(&random_bytes(6)?)),
        name: name.to_string(),
        prefix,
        hash: hash_secret(&secret),
        created_unix: now,
        expires_unix: expires_days.map(|days| now.saturating_add(days.saturating_mul(86_400))),
        revoked: false,
        scope,
        last_used_unix: None,
    };
    let _lock = FileLock::acquire(path, LOCK_TIMEOUT)?;
    let mut store = load(path)?;
    store.keys.push(entry.clone());
    save(path, &store)?;
    Ok((entry, secret))
}

/// Resolve an id or prefix to one entry. Exact id wins, then
/// exact prefix, then a unique prefix of an id or prefix.
/// Ambiguous or unknown input is an error.
fn resolve<'a>(store: &'a ApiKeyStore, arg: &str) -> Result<&'a ApiKeyEntry> {
    if let Some(entry) = store.keys.iter().find(|k| k.id == arg) {
        return Ok(entry);
    }
    if let Some(entry) = store.keys.iter().find(|k| k.prefix == arg) {
        return Ok(entry);
    }
    let matches: Vec<&ApiKeyEntry> = store
        .keys
        .iter()
        .filter(|k| k.id.starts_with(arg) || k.prefix.starts_with(arg))
        .collect();
    match matches.len() {
        1 => Ok(matches[0]),
        0 => Err(FalconError::Internal(format!("no API key matches '{arg}'"))),
        _ => Err(FalconError::Internal(format!(
            "'{arg}' matches {} API keys; use the full id",
            matches.len()
        ))),
    }
}

/// Mark a key revoked. The record stays in the store. Runs
/// under the lock, so a concurrent create re-reads the store
/// after the revoke lands instead of overwriting it with a
/// stale copy where the key is still live.
pub fn revoke(path: &Path, arg: &str) -> Result<ApiKeyEntry> {
    let _lock = FileLock::acquire(path, LOCK_TIMEOUT)?;
    let mut store = load(path)?;
    let id = resolve(&store, arg)?.id.clone();
    let entry = store.keys.iter_mut().find(|k| k.id == id).unwrap();
    if entry.revoked {
        return Err(FalconError::Internal(format!(
            "API key '{}' is already revoked",
            entry.id
        )));
    }
    entry.revoked = true;
    let out = entry.clone();
    save(path, &store)?;
    Ok(out)
}

/// Remove a key from the store entirely, under the lock like
/// every other writer.
pub fn delete(path: &Path, arg: &str) -> Result<ApiKeyEntry> {
    let _lock = FileLock::acquire(path, LOCK_TIMEOUT)?;
    let mut store = load(path)?;
    let id = resolve(&store, arg)?.id.clone();
    let pos = store.keys.iter().position(|k| k.id == id).unwrap();
    let entry = store.keys.remove(pos);
    save(path, &store)?;
    Ok(entry)
}

/// How stale `last_used_unix` may get before a successful
/// auth rewrites the store. One write per key per minute at
/// most, instead of one per request.
const LAST_USED_THROTTLE_SECS: i64 = 60;
/// Auth must not stall behind a writer: if the lock is busy,
/// skip the bookkeeping and let the next request record it.
const LAST_USED_LOCK_TIMEOUT: Duration = Duration::from_millis(250);

/// Record a successful auth on the key, throttled. Best
/// effort: every failure is swallowed, because bookkeeping
/// must never fail an otherwise valid request. The store is
/// re-read under the lock and only `last_used_unix` changes,
/// and only when the key is still live there, so this can
/// never resurrect a key revoked in the meantime.
fn record_last_used(path: &Path, entry: &ApiKeyEntry, now: i64) {
    if entry
        .last_used_unix
        .is_some_and(|last| now.saturating_sub(last) < LAST_USED_THROTTLE_SECS)
    {
        return;
    }
    let Ok(_lock) = FileLock::acquire(path, LAST_USED_LOCK_TIMEOUT) else {
        return;
    };
    let Ok(mut store) = load(path) else {
        return;
    };
    let Some(stored) = store.keys.iter_mut().find(|k| k.id == entry.id) else {
        return;
    };
    if stored.revoked || stored.is_expired(now) {
        return;
    }
    if stored
        .last_used_unix
        .is_some_and(|last| now.saturating_sub(last) < LAST_USED_THROTTLE_SECS)
    {
        return;
    }
    stored.last_used_unix = Some(now);
    let _ = save(path, &store);
}

/// Check a presented bearer against the stored keys: hash it,
/// compare against live (not revoked, not expired) entries,
/// and return the matching key's scope. The file is re-read
/// on every call, so CLI changes apply without a server
/// restart. A successful check records `last_used_unix`
/// (throttled, best effort).
pub fn verify_scoped(path: &Path, presented: &str) -> Option<KeyScope> {
    if presented.is_empty() || !presented.starts_with("fk_live_") {
        return None;
    }
    let store = load_lenient(path);
    let now = now_unix();
    let hash = hash_secret(presented);
    let entry = store
        .keys
        .iter()
        .find(|k| !k.revoked && !k.is_expired(now) && hashes_equal(&k.hash, &hash))?;
    let scope = entry.scope;
    record_last_used(path, entry, now);
    Some(scope)
}

/// Check a presented bearer against the stored keys, any
/// scope. Kept for callers that only need yes or no; new code
/// should use `verify_scoped` or `authenticate`.
pub fn verify_key(path: &Path, presented: &str) -> bool {
    verify_scoped(path, presented).is_some()
}

/// Authenticate a presented bearer: the D-06 token counts as
/// admin scope, a live stored key as its own scope, anything
/// else as `None`. The route guard uses this to tell a valid
/// chat key (403 on admin routes) from an invalid credential
/// (401 anywhere).
pub fn authenticate(admin_token: &str, presented: &str) -> Option<KeyScope> {
    authenticate_at(&keys_path(), admin_token, presented)
}

/// `authenticate` against an explicit store path. The router
/// resolves the path once at startup and passes it here, so
/// tests never touch the real store.
pub fn authenticate_at(path: &Path, admin_token: &str, presented: &str) -> Option<KeyScope> {
    if !presented.is_empty() && hashes_equal(admin_token, presented) {
        return Some(KeyScope::Admin);
    }
    verify_scoped(path, presented)
}

/// Admin auth: the D-06 token, or a live admin-scoped stored
/// key. A chat-scoped key does not pass. Used by
/// `require_admin` in the handlers; the route guard runs
/// first and answers a chat key with 403 instead of the 401
/// this check alone would produce.
pub fn verify_admin(admin_token: &str, presented: &str) -> bool {
    authenticate(admin_token, presented) == Some(KeyScope::Admin)
}

/// Public metadata for one key: everything except the hash.
pub fn public_metadata(entry: &ApiKeyEntry) -> serde_json::Value {
    let now = now_unix();
    serde_json::json!({
        "id": entry.id,
        "name": entry.name,
        "prefix": entry.prefix,
        "created_unix": entry.created_unix,
        "expires_unix": entry.expires_unix,
        "status": entry.status(now),
        "scope": entry.scope.as_str(),
        "last_used_unix": entry.last_used_unix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path() -> PathBuf {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("api_keys.json");
        // Keep the temp dir alive: the store only reads the path.
        let _ = Box::leak(Box::new(dir));
        path
    }

    #[test]
    fn keys_path_honors_a_custom_data_dir() {
        let dir = tempfile::tempdir().unwrap();
        // A config with a custom data_dir resolves the store
        // inside it, not under the built-in default.
        let config = falcon_core::config::FalconConfig::from_toml(
            &format!("data_dir = {:?}\n", dir.path().to_string_lossy()),
            None,
        )
        .unwrap();
        let resolved = falcon_core::config::resolve_data_dir(Some(&config.data_dir));
        // FALCON_DATA_DIR outranks the config file when set.
        let expected = std::env::var_os("FALCON_DATA_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| dir.path().to_path_buf());
        assert_eq!(keys_path_in(&resolved), expected.join("api_keys.json"));
        assert_eq!(keys_path_in(dir.path()), dir.path().join(KEYS_FILE_NAME));
    }

    #[test]
    fn secret_format_and_hash_roundtrip() {
        let path = tmp_path();
        let (entry, secret) = create(&path, "smoke", None).unwrap();
        assert!(secret.starts_with("fk_live_"));
        assert_eq!(secret.len(), "fk_live_".len() + 32);
        assert!(
            secret["fk_live_".len()..]
                .chars()
                .all(|c| c.is_ascii_hexdigit())
        );
        assert_eq!(entry.prefix, format!("fk_live_{}", &secret[8..12]));
        assert_eq!(entry.hash, hash_secret(&secret));
        assert!(verify_key(&path, &secret));
    }

    #[test]
    fn no_plaintext_is_stored() {
        let path = tmp_path();
        let (_, secret) = create(&path, "plain", None).unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(!raw.contains(&secret));
        assert!(!raw.contains(&secret["fk_live_".len()..]));
        // The hash is there, and on Unix the file is 0600.
        // Windows has no mode bits; the store gets default
        // ACLs there (see docs/PLATFORM_MATRIX.md).
        assert!(raw.contains(&hash_secret(&secret)));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn generate_list_revoke_delete() {
        let path = tmp_path();
        let (first, _) = create(&path, "one", None).unwrap();
        let (second, second_secret) = create(&path, "two", None).unwrap();
        let store = load(&path).unwrap();
        assert_eq!(store.keys.len(), 2);
        let revoked = revoke(&path, &first.id).unwrap();
        assert!(revoked.revoked);
        // The other key is untouched and still verifies.
        assert!(verify_key(&path, &second_secret));
        // Revoke by prefix works, and a second revoke is an error.
        revoke(&path, &second.prefix).unwrap();
        assert!(!verify_key(&path, &second_secret));
        assert!(revoke(&path, &second.id).is_err());
        let store = load(&path).unwrap();
        assert!(store.keys.iter().all(|k| k.revoked));
        let deleted = delete(&path, &first.id).unwrap();
        assert_eq!(deleted.id, first.id);
        assert_eq!(load(&path).unwrap().keys.len(), 1);
        assert!(delete(&path, &first.id).is_err());
    }

    #[test]
    fn expired_key_is_rejected_and_reported() {
        let path = tmp_path();
        let (mut entry, secret) = create(&path, "short", Some(1)).unwrap();
        // Backdate the expiry to the past by editing the file.
        entry.expires_unix = Some(now_unix() - 10);
        let mut store = load(&path).unwrap();
        store.keys[0] = entry.clone();
        save(&path, &store).unwrap();
        assert!(!verify_key(&path, &secret));
        assert_eq!(entry.status(now_unix()), "expired");
    }

    #[test]
    fn wrong_key_and_wrong_prefix_are_rejected() {
        let path = tmp_path();
        let (_, secret) = create(&path, "real", None).unwrap();
        assert!(!verify_key(
            &path,
            "fk_live_00000000000000000000000000000000"
        ));
        assert!(!verify_key(&path, "not-a-key"));
        assert!(!verify_key(&path, ""));
        assert!(!verify_key(&path, &format!("{secret}x")));
    }

    #[test]
    fn missing_file_means_no_keys_not_an_error() {
        let path = tmp_path();
        assert!(!verify_key(
            &path,
            "fk_live_9f83000000000000000000000000000000"
        ));
        assert!(load(&path).unwrap().keys.is_empty());
    }

    #[test]
    fn verify_admin_accepts_d06_token_or_live_key() {
        let path = tmp_path();
        let (_, secret) = create(&path, "api", None).unwrap();
        // Point the seam at the temp file for this check.
        let old = std::env::var_os("FALCON_API_KEYS_PATH");
        unsafe { std::env::set_var("FALCON_API_KEYS_PATH", &path) };
        let d06 = "d06-token-for-test";
        assert!(verify_admin(d06, d06));
        assert!(verify_admin(d06, &secret));
        assert!(!verify_admin(
            d06,
            "fk_live_00000000000000000000000000000000"
        ));
        assert!(!verify_admin(d06, ""));
        match old {
            Some(v) => unsafe { std::env::set_var("FALCON_API_KEYS_PATH", v) },
            None => unsafe { std::env::remove_var("FALCON_API_KEYS_PATH") },
        }
    }

    #[test]
    fn create_rejects_empty_name_and_bad_expiry() {
        let path = tmp_path();
        assert!(create(&path, "  ", None).is_err());
        assert!(create(&path, "x", Some(0)).is_err());
        assert!(create(&path, "x", Some(-3)).is_err());
    }

    #[test]
    fn corrupt_store_is_an_error_for_the_cli() {
        let path = tmp_path();
        fs::write(&path, "{not json").unwrap();
        assert!(load(&path).is_err());
        // Auth still falls back to D-06 only, never fails open.
        assert!(!verify_key(
            &path,
            "fk_live_9f83000000000000000000000000000000"
        ));
    }

    #[test]
    fn old_store_without_scope_or_last_used_loads_as_admin() {
        // The pre-scope file shape, written by hand.
        let path = tmp_path();
        let secret = "fk_live_0123456789abcdef0123456789abcdef";
        let text = serde_json::json!({
            "keys": [{
                "id": "key_old",
                "name": "old",
                "prefix": "fk_live_0123",
                "hash": hash_secret(secret),
                "created_unix": 1_700_000_000,
                "expires_unix": null,
                "revoked": false,
            }]
        })
        .to_string();
        fs::write(&path, text).unwrap();
        let store = load(&path).unwrap();
        assert_eq!(store.keys[0].scope, KeyScope::Admin);
        assert_eq!(store.keys[0].last_used_unix, None);
        assert_eq!(verify_scoped(&path, secret), Some(KeyScope::Admin));
        assert_eq!(public_metadata(&store.keys[0])["scope"], "admin");
    }

    #[test]
    fn chat_scoped_key_verifies_as_chat_not_admin() {
        let path = tmp_path();
        let (entry, secret) = create_scoped(&path, "chatty", None, KeyScope::Chat).unwrap();
        assert_eq!(entry.scope, KeyScope::Chat);
        assert_eq!(verify_scoped(&path, &secret), Some(KeyScope::Chat));
        assert_eq!(
            authenticate_at(&path, "d06-token", &secret),
            Some(KeyScope::Chat)
        );
        assert_eq!(
            authenticate_at(&path, "d06-token", "d06-token"),
            Some(KeyScope::Admin)
        );
        assert_eq!(authenticate_at(&path, "d06-token", "nope"), None);
        // The stored form is the lowercase wire name.
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("\"scope\": \"chat\""), "{raw}");
        assert_eq!(KeyScope::parse("chat"), Some(KeyScope::Chat));
        assert_eq!(KeyScope::parse("root"), None);
    }

    #[test]
    fn last_used_is_recorded_and_throttled() {
        let path = tmp_path();
        let (_, secret) = create(&path, "used", None).unwrap();
        assert_eq!(load(&path).unwrap().keys[0].last_used_unix, None);
        assert!(verify_key(&path, &secret));
        let recorded = load(&path).unwrap().keys[0].last_used_unix.unwrap();
        assert!((now_unix() - recorded).abs() <= 2);
        // Inside the throttle window the file is not rewritten:
        // backdate by 30s and the value must survive a verify.
        let mut store = load(&path).unwrap();
        store.keys[0].last_used_unix = Some(now_unix() - 30);
        save(&path, &store).unwrap();
        let before = fs::read_to_string(&path).unwrap();
        assert!(verify_key(&path, &secret));
        assert_eq!(fs::read_to_string(&path).unwrap(), before);
        // Past the window it is recorded again.
        let mut store = load(&path).unwrap();
        store.keys[0].last_used_unix = Some(now_unix() - 3_600);
        save(&path, &store).unwrap();
        assert!(verify_key(&path, &secret));
        let recorded = load(&path).unwrap().keys[0].last_used_unix.unwrap();
        assert!((now_unix() - recorded).abs() <= 2);
        // A failed auth records nothing.
        let mut store = load(&path).unwrap();
        store.keys[0].last_used_unix = None;
        save(&path, &store).unwrap();
        assert!(!verify_key(
            &path,
            "fk_live_00000000000000000000000000000000"
        ));
        assert_eq!(load(&path).unwrap().keys[0].last_used_unix, None);
    }

    #[test]
    fn concurrent_create_and_revoke_never_resurrects_the_key() {
        // Two writers racing on one store, the way the CLI and
        // the server do: one revokes a key while others create
        // new keys. Without the lock, a create that loaded the
        // store before the revoke would save the key back live.
        let path = tmp_path();
        let (victim, victim_secret) = create(&path, "victim", None).unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(5));
        let mut handles = Vec::new();
        {
            let path = path.clone();
            let barrier = barrier.clone();
            let victim_id = victim.id.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                revoke(&path, &victim_id).unwrap();
            }));
        }
        for n in 0..4 {
            let path = path.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..10 {
                    create(&path, &format!("writer-{n}-{i}"), None).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let store = load(&path).unwrap();
        assert_eq!(store.keys.len(), 41);
        let victim = store.keys.iter().find(|k| k.id == victim.id).unwrap();
        assert!(victim.revoked, "revoked key came back: {victim:?}");
        assert!(!verify_key(&path, &victim_secret));
        // No temp or lock files are left behind.
        let leftovers: Vec<String> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "api_keys.json")
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    }

    #[test]
    fn stale_lock_is_taken_over_and_live_lock_times_out() {
        let path = tmp_path();
        create(&path, "x", None).unwrap();
        // An abandoned lock file: with a zero stale window the
        // next writer takes it over instead of waiting.
        fs::write(lock_path_for(&path), "dead-holder").unwrap();
        let lock =
            FileLock::acquire_with(&path, Duration::from_millis(500), Duration::ZERO).unwrap();
        drop(lock);
        assert!(!lock_path_for(&path).exists());
        // A live holder blocks a second writer until its
        // timeout, and the error names the store.
        let held = FileLock::acquire(&path, Duration::from_millis(500)).unwrap();
        let err = FileLock::acquire_with(&path, Duration::from_millis(120), LOCK_STALE_AFTER)
            .err()
            .unwrap();
        assert!(err.to_string().contains("timed out"), "{err}");
        drop(held);
        // Once released, writers proceed again.
        create(&path, "y", None).unwrap();
        assert_eq!(load(&path).unwrap().keys.len(), 2);
    }
}
