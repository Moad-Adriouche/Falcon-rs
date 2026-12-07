//! API key store for the admin endpoints (extends D-06).
//!
//! Keys live in `~/.local/share/falcon/api_keys.json` and are
//! accepted wherever the D-06 admin token is accepted. Only the
//! SHA-256 hash of a secret is stored; the full secret is shown
//! once at creation and never again. The file is re-read on
//! every auth check, so CLI changes take effect without a
//! server restart. A missing or unreadable file means D-06
//! token only: never fail open, never fail closed on it.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use falcon_core::config::default_data_dir;
use falcon_core::error::{FalconError, Result};

/// File name of the key store inside the FALCON data dir.
pub const KEYS_FILE_NAME: &str = "api_keys.json";

/// Test seam: point the store at another path. Only read here
/// and in tests, never a user option. Mirrors the
/// `FALCON_HF_BASE_URL` seam used by `falcon pull`.
pub fn keys_path() -> PathBuf {
    if let Some(path) = std::env::var_os("FALCON_API_KEYS_PATH") {
        PathBuf::from(path)
    } else {
        default_data_dir().join(KEYS_FILE_NAME)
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

/// Read exactly `n` random bytes from the OS.
fn random_bytes(n: usize) -> Result<Vec<u8>> {
    let mut file = fs::File::open("/dev/urandom")
        .map_err(|e| FalconError::Internal(format!("cannot read /dev/urandom: {e}")))?;
    let mut bytes = vec![0u8; n];
    file.read_exact(&mut bytes)
        .map_err(|e| FalconError::Internal(format!("cannot read /dev/urandom: {e}")))?;
    Ok(bytes)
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

/// Save the store atomically (temp file plus rename) with 0600
/// permissions, so a half-written file never replaces a good one
/// and other users cannot read the hashes.
fn save(path: &Path, store: &ApiKeyStore) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| FalconError::Io {
            path: Some(parent.to_path_buf()),
            source: e,
        })?;
    }
    let text = serde_json::to_string_pretty(store)
        .map_err(|e| FalconError::Internal(format!("cannot render key store: {e}")))?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, text).map_err(|e| FalconError::Io {
        path: Some(tmp.clone()),
        source: e,
    })?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(|e| FalconError::Io {
        path: Some(tmp.clone()),
        source: e,
    })?;
    fs::rename(&tmp, path).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })?;
    Ok(())
}

/// Create a key: generate the secret, store only its hash, and
/// return the entry plus the secret. The caller prints the secret
/// once; it is never stored or returned again.
pub fn create(path: &Path, name: &str, expires_days: Option<i64>) -> Result<(ApiKeyEntry, String)> {
    let name = name.trim();
    if name.is_empty() {
        return Err(FalconError::Internal(
            "key name must not be empty".to_string(),
        ));
    }
    if let Some(days) = expires_days {
        if days <= 0 {
            return Err(FalconError::Internal(
                "--expires-days must be greater than 0".to_string(),
            ));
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
        expires_unix: expires_days.map(|days| now + days * 86_400),
        revoked: false,
    };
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

/// Mark a key revoked. The record stays in the store.
pub fn revoke(path: &Path, arg: &str) -> Result<ApiKeyEntry> {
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

/// Remove a key from the store entirely.
pub fn delete(path: &Path, arg: &str) -> Result<ApiKeyEntry> {
    let mut store = load(path)?;
    let id = resolve(&store, arg)?.id.clone();
    let pos = store.keys.iter().position(|k| k.id == id).unwrap();
    let entry = store.keys.remove(pos);
    save(path, &store)?;
    Ok(entry)
}

/// Check a presented bearer against the stored keys: hash it,
/// compare against live (not revoked, not expired) entries.
/// The file is re-read on every call, so CLI changes apply
/// without a server restart.
pub fn verify_key(path: &Path, presented: &str) -> bool {
    if presented.is_empty() || !presented.starts_with("fk_live_") {
        return false;
    }
    let store = load_lenient(path);
    let now = now_unix();
    let hash = hash_secret(presented);
    store
        .keys
        .iter()
        .any(|k| !k.revoked && !k.is_expired(now) && hashes_equal(&k.hash, &hash))
}

/// Admin auth: the D-06 token, or any live stored key. Used by
/// `require_admin` in the handlers.
pub fn verify_admin(admin_token: &str, presented: &str) -> bool {
    if !presented.is_empty() && hashes_equal(admin_token, presented) {
        return true;
    }
    verify_key(&keys_path(), presented)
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
        // The hash is there, and the file is 0600.
        assert!(raw.contains(&hash_secret(&secret)));
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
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
}
