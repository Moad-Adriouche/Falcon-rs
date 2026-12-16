// Local password vault, one file per account:
// <account data dir>/vault.json, mode 0600, written atomically.
//
// Crypto: Argon2id derives a wrapping key from the vault
// passphrase (own salt and parameters in the header, domain
// separated from the account password, so the same text can be
// reused safely and an account password change never touches the
// vault). The wrapping key encrypts a random 32-byte vault key.
// Each entry is XChaCha20-Poly1305 under the vault key with a
// random 24-byte nonce and AAD bound to the entry id and format
// version, so ciphertexts cannot be swapped between entries or
// vaults. Metadata lives inside the encrypted entry; the file
// reveals only the entry count and sizes. There is no recovery:
// a lost passphrase means a lost vault, and setup says so.
//
// Passphrase change rewraps the same vault key under a fresh
// salt and nonce; entries are not re-encrypted. Failed-unlock
// backoff persists in vault-backoff.json beside the vault (failure
// count and deadline only, no secret material), so restarting the
// GUI does not reset it. The sidecar is a throttle, not a security
// boundary: anyone who can delete files in the account dir can
// reset it, and Argon2id cost is the real barrier, same as the
// account lockout next door.
//
// Session guard: every command calls require_account_data_dir()
// first, like the other guarded commands. The unlocked key is
// bound to the account dir it was unlocked for; a sign-out or
// account switch drops it (checked on every command, plus a
// background sweep for idle auto-lock). Locked state holds no
// key material. Plaintext crosses IPC only on explicit reveal
// (and the generator, which exists to fill a form). Copy goes
// through the clipboard in Rust and clears after 20 seconds if
// the clipboard still holds the copied value.
use crate::session;
use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use rand::rngs::OsRng;
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri_plugin_clipboard_manager::ClipboardExt;
use zeroize::{Zeroize, Zeroizing};

const FORMAT: &str = "falcon-vault";
const FORMAT_VERSION: u32 = 1;
const FILE_NAME: &str = "vault.json";
const BACKOFF_FILE_NAME: &str = "vault-backoff.json";
// Same floor at setup and at passphrase change.
const MIN_PASSPHRASE_CHARS: usize = 8;
// OWASP floor, same parameters the account hashes already use.
// Stored in the header, so they can rise later without a break.
const KDF_M_KIB: u32 = 19456;
const KDF_T: u32 = 2;
const KDF_P: u32 = 1;
const DEFAULT_AUTOLOCK_MINUTES: u64 = 5;
const CLIPBOARD_CLEAR_SECONDS: u64 = 20;
const GENERIC_UNLOCK_ERROR: &str =
    "Could not unlock the vault. Check the passphrase and try again.";
const PLAINTEXT_EXPORT_CONFIRMATION: &str = "EXPORT PLAINTEXT";

// ---------- stored format ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KdfParams {
    m_kib: u32,
    t: u32,
    p: u32,
    salt_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredEntry {
    id: String,
    nonce_hex: String,
    ciphertext_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VaultFile {
    format: String,
    version: u32,
    kdf: KdfParams,
    wrap_nonce_hex: String,
    wrapped_key_hex: String,
    #[serde(default = "default_autolock")]
    autolock_minutes: u64,
    entries: Vec<StoredEntry>,
}

fn default_autolock() -> u64 {
    DEFAULT_AUTOLOCK_MINUTES
}

// Plaintext entry. Zeroized on drop; clones are short lived.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct EntryPlain {
    id: String,
    title: String,
    #[serde(default)]
    username: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    notes: String,
    #[serde(default)]
    tags: Vec<String>,
    created_unix: u64,
    updated_unix: u64,
}

impl Drop for EntryPlain {
    fn drop(&mut self) {
        self.password.zeroize();
        self.notes.zeroize();
        self.username.zeroize();
    }
}

// ---------- IPC shapes ----------

#[derive(Debug, Serialize)]
pub struct VaultStatus {
    // "no_vault" | "locked" | "unlocked"
    pub state: String,
    pub autolock_minutes: u64,
    // Only reported while unlocked.
    pub entry_count: Option<usize>,
    pub retry_after_seconds: u64,
}

#[derive(Debug, Serialize)]
pub struct VaultSetupResult {
    pub state: String,
    pub warning: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EntryInput {
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub password: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct EntryMeta {
    pub id: String,
    pub title: String,
    pub username: String,
    pub url: String,
    pub tags: Vec<String>,
    pub created_unix: u64,
    pub updated_unix: u64,
}

#[derive(Debug, Serialize)]
pub struct EntryReveal {
    pub id: String,
    pub title: String,
    pub username: String,
    pub url: String,
    pub password: String,
    pub notes: String,
    pub tags: Vec<String>,
    pub created_unix: u64,
    pub updated_unix: u64,
}

#[derive(Debug, Serialize)]
pub struct VaultList {
    pub entries: Vec<EntryMeta>,
}

#[derive(Debug, Serialize)]
pub struct CopyResult {
    pub copied: bool,
    pub clears_in_seconds: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GenerateOptions {
    pub length: Option<usize>,
    pub lowercase: Option<bool>,
    pub uppercase: Option<bool>,
    pub digits: Option<bool>,
    pub symbols: Option<bool>,
    pub avoid_ambiguous: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct GenerateResult {
    pub password: String,
}

#[derive(Debug, Serialize)]
pub struct ExportResult {
    pub format: String,
    // Set when the caller gave no path and takes the data itself.
    pub data: Option<String>,
    pub path: Option<String>,
    pub plaintext_warning: bool,
}

#[derive(Debug, Serialize)]
pub struct ImportResult {
    pub imported: usize,
    pub skipped_identical: usize,
    // Entry ids present in both vaults with different content.
    // Never overwritten silently; the caller shows these.
    pub conflicts: Vec<String>,
    pub plaintext_warning: bool,
}

// ---------- small helpers ----------

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    OsRng.fill_bytes(&mut buf);
    buf
}

fn new_id() -> String {
    hex_encode(&random_bytes::<16>())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hex_decode(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err("vault file is damaged".to_string());
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    let bytes = text.as_bytes();
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err("vault file is damaged".to_string()),
        }
    };
    for pair in bytes.chunks(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

fn vault_path(dir: &Path) -> PathBuf {
    dir.join(FILE_NAME)
}

fn load_file(dir: &Path) -> Result<Option<VaultFile>, String> {
    let path = vault_path(dir);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("could not read vault: {e}"))?;
    parse_file(&text).map(Some)
}

fn parse_file(text: &str) -> Result<VaultFile, String> {
    let file: VaultFile =
        serde_json::from_str(text).map_err(|_| "vault file is damaged".to_string())?;
    if file.format != FORMAT || file.version != FORMAT_VERSION {
        return Err("unsupported vault format".to_string());
    }
    Ok(file)
}

fn save_file(dir: &Path, file: &VaultFile) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("could not create account dir: {e}"))?;
    let text = serde_json::to_string_pretty(file).map_err(|e| e.to_string())?;
    write_private_atomic(&vault_path(dir), text.as_bytes())
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    // Unique temp name: concurrent writers in one process must not
    // share a temp file. On any failure the temp is removed and
    // the destination keeps its previous contents.
    let tmp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        hex_encode(&random_bytes::<4>())
    ));
    let write = (|| -> Result<(), String> {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("could not write file: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        f.write_all(bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| format!("could not write file: {e}"))
    })();
    if let Err(e) = write {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("could not write file: {e}"));
    }
    // Make the rename itself durable where the platform allows.
    #[cfg(unix)]
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn validate_passphrase(passphrase: &str) -> Result<(), String> {
    if passphrase.chars().count() < MIN_PASSPHRASE_CHARS {
        return Err(format!(
            "Use a vault passphrase of at least {MIN_PASSPHRASE_CHARS} characters."
        ));
    }
    Ok(())
}

// ---------- persisted unlock backoff ----------
// Beside the vault, outside the ciphertext: consecutive failure
// count and the unix deadline before which unlock attempts are
// refused. Reveals timing only. Success deletes the file.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct PersistedBackoff {
    failures: u32,
    backoff_until_unix: u64,
}

impl PersistedBackoff {
    fn retry_after_seconds(&self, now: u64) -> u64 {
        self.backoff_until_unix.saturating_sub(now)
    }
}

fn backoff_path(dir: &Path) -> PathBuf {
    dir.join(BACKOFF_FILE_NAME)
}

fn save_backoff(dir: &Path, backoff: &PersistedBackoff) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("could not create account dir: {e}"))?;
    let text = serde_json::to_string(backoff).map_err(|e| e.to_string())?;
    write_private_atomic(&backoff_path(dir), text.as_bytes())
}

// Missing file means no failures. A damaged or unreadable file
// fails closed: it is repaired to the capped wait from now, so
// corruption cannot reset the throttle and cannot brick the
// vault either. A deadline further out than the cap can only be
// clock movement or tampering, so it is clamped the same way.
fn load_backoff(dir: &Path, now: u64) -> PersistedBackoff {
    let text = match fs::read_to_string(backoff_path(dir)) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return PersistedBackoff::default();
        }
        Err(_) => return repair_backoff(dir, now),
    };
    let mut backoff: PersistedBackoff = match serde_json::from_str(&text) {
        Ok(backoff) => backoff,
        Err(_) => return repair_backoff(dir, now),
    };
    if backoff.retry_after_seconds(now) > MAX_BACKOFF_SECONDS {
        backoff.backoff_until_unix = now.saturating_add(MAX_BACKOFF_SECONDS);
        let _ = save_backoff(dir, &backoff);
    }
    backoff
}

fn repair_backoff(dir: &Path, now: u64) -> PersistedBackoff {
    // Failure count at the cap, so the next failure after the
    // wait earns the capped wait again.
    let backoff = PersistedBackoff {
        failures: 10,
        backoff_until_unix: now.saturating_add(MAX_BACKOFF_SECONDS),
    };
    let _ = save_backoff(dir, &backoff);
    backoff
}

fn record_unlock_failure(dir: &Path, now: u64) -> PersistedBackoff {
    let mut backoff = load_backoff(dir, now);
    backoff.failures = backoff.failures.saturating_add(1);
    let wait = backoff_seconds(backoff.failures);
    backoff.backoff_until_unix = if wait > 0 {
        now.saturating_add(wait)
    } else {
        0
    };
    // Best effort, like account lockout: a sidecar that cannot
    // save must not change the generic unlock error.
    let _ = save_backoff(dir, &backoff);
    backoff
}

fn clear_backoff(dir: &Path) {
    if fs::remove_file(backoff_path(dir)).is_err() && backoff_path(dir).exists() {
        let _ = save_backoff(dir, &PersistedBackoff::default());
    }
}

// Settle one passphrase attempt against the persisted throttle.
// The caller runs the Argon2 derivation first, even during
// backoff, so a refused attempt costs the same time as a real
// one and reveals nothing. Attempts during backoff are refused
// without counting or extending the wait. A correct passphrase
// resets the throttle; a wrong one is recorded on disk. Holds no
// state in memory, so a restart changes nothing.
fn settle_unlock_attempt(
    dir: &Path,
    attempt: Result<Zeroizing<[u8; 32]>, String>,
    now: u64,
) -> Result<Zeroizing<[u8; 32]>, String> {
    if load_backoff(dir, now).retry_after_seconds(now) > 0 {
        return Err(GENERIC_UNLOCK_ERROR.to_string());
    }
    match attempt {
        Ok(key) => {
            clear_backoff(dir);
            Ok(key)
        }
        Err(e) => {
            record_unlock_failure(dir, now);
            Err(e)
        }
    }
}

// ---------- crypto core ----------

fn derive_wrapping_key(passphrase: &str, kdf: &KdfParams) -> Result<Zeroizing<[u8; 32]>, String> {
    let salt = hex_decode(&kdf.salt_hex)?;
    let params = Params::new(kdf.m_kib, kdf.t, kdf.p, Some(32))
        .map_err(|_| "vault file is damaged".to_string())?;
    let argon = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    // Domain separation: the vault key is unrelated to the account
    // password hash even when the user reuses the same text.
    let mut input = Zeroizing::new(Vec::with_capacity(passphrase.len() + 16));
    input.extend_from_slice(b"falcon-vault-v1\0");
    input.extend_from_slice(passphrase.as_bytes());
    let mut out = Zeroizing::new([0u8; 32]);
    argon
        .hash_password_into(&input, &salt, out.as_mut())
        .map_err(|_| "could not derive vault key".to_string())?;
    Ok(out)
}

fn cipher(key: &[u8; 32]) -> XChaCha20Poly1305 {
    XChaCha20Poly1305::new(key.into())
}

fn entry_aad(id: &str) -> Vec<u8> {
    format!("falcon-vault-entry-v{FORMAT_VERSION}:{id}").into_bytes()
}

fn create_vault(
    passphrase: &str,
    m_kib: u32,
    t: u32,
    p: u32,
) -> Result<(VaultFile, Zeroizing<[u8; 32]>), String> {
    let kdf = KdfParams {
        m_kib,
        t,
        p,
        salt_hex: hex_encode(&random_bytes::<16>()),
    };
    let wrapping = derive_wrapping_key(passphrase, &kdf)?;
    let vault_key = Zeroizing::new(random_bytes::<32>());
    let nonce = random_bytes::<24>();
    let wrapped = cipher(&wrapping)
        .encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: vault_key.as_ref(),
                aad: b"falcon-vault-wrap-v1",
            },
        )
        .map_err(|_| "could not create vault".to_string())?;
    let file = VaultFile {
        format: FORMAT.to_string(),
        version: FORMAT_VERSION,
        kdf,
        wrap_nonce_hex: hex_encode(&nonce),
        wrapped_key_hex: hex_encode(&wrapped),
        autolock_minutes: DEFAULT_AUTOLOCK_MINUTES,
        entries: Vec::new(),
    };
    Ok((file, vault_key))
}

// Wrong passphrase and damaged header look the same on purpose.
fn unlock_file(file: &VaultFile, passphrase: &str) -> Result<Zeroizing<[u8; 32]>, String> {
    let wrapping =
        derive_wrapping_key(passphrase, &file.kdf).map_err(|_| GENERIC_UNLOCK_ERROR.to_string())?;
    let nonce = hex_decode(&file.wrap_nonce_hex).map_err(|_| GENERIC_UNLOCK_ERROR.to_string())?;
    let wrapped =
        hex_decode(&file.wrapped_key_hex).map_err(|_| GENERIC_UNLOCK_ERROR.to_string())?;
    if nonce.len() != 24 {
        return Err(GENERIC_UNLOCK_ERROR.to_string());
    }
    let plain = cipher(&wrapping)
        .decrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: &wrapped,
                aad: b"falcon-vault-wrap-v1",
            },
        )
        .map_err(|_| GENERIC_UNLOCK_ERROR.to_string())?;
    let plain = Zeroizing::new(plain);
    if plain.len() != 32 {
        return Err(GENERIC_UNLOCK_ERROR.to_string());
    }
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&plain);
    Ok(key)
}

fn encrypt_entry(key: &[u8; 32], entry: &EntryPlain) -> Result<StoredEntry, String> {
    let plain = Zeroizing::new(serde_json::to_vec(entry).map_err(|e| e.to_string())?);
    let nonce = random_bytes::<24>();
    let ciphertext = cipher(key)
        .encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: &plain,
                aad: &entry_aad(&entry.id),
            },
        )
        .map_err(|_| "could not encrypt entry".to_string())?;
    Ok(StoredEntry {
        id: entry.id.clone(),
        nonce_hex: hex_encode(&nonce),
        ciphertext_hex: hex_encode(&ciphertext),
    })
}

fn decrypt_entry(key: &[u8; 32], stored: &StoredEntry) -> Result<EntryPlain, String> {
    let nonce = hex_decode(&stored.nonce_hex)?;
    let ciphertext = hex_decode(&stored.ciphertext_hex)?;
    if nonce.len() != 24 {
        return Err("vault entry is damaged".to_string());
    }
    let plain = cipher(key)
        .decrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: &ciphertext,
                aad: &entry_aad(&stored.id),
            },
        )
        .map_err(|_| "vault entry is damaged or was tampered with".to_string())?;
    let plain = Zeroizing::new(plain);
    let entry: EntryPlain =
        serde_json::from_slice(&plain).map_err(|_| "vault entry is damaged".to_string())?;
    if entry.id != stored.id {
        return Err("vault entry is damaged".to_string());
    }
    Ok(entry)
}

fn decrypt_all(file: &VaultFile, key: &[u8; 32]) -> Result<Vec<EntryPlain>, String> {
    file.entries.iter().map(|e| decrypt_entry(key, e)).collect()
}

// Re-encrypt every entry with fresh nonces and save. Vaults are
// small; this keeps one simple write path for all mutations.
fn store_entries(
    dir: &Path,
    file: &mut VaultFile,
    key: &[u8; 32],
    entries: &[EntryPlain],
) -> Result<(), String> {
    file.entries = entries
        .iter()
        .map(|e| encrypt_entry(key, e))
        .collect::<Result<Vec<_>, _>>()?;
    save_file(dir, file)
}

// ---------- passphrase change (rewrap) ----------
// The vault key does not change, so entries stay byte-identical
// and old exports or backups still open with the old passphrase.
// Changing the passphrase protects the current file going
// forward; it cannot revoke copies that already left the disk.

// Wrap the existing vault key under a new passphrase with a fresh
// salt and nonce. Everything else in the file is carried over
// untouched, entries included.
fn rewrap_file(
    file: &VaultFile,
    vault_key: &[u8; 32],
    new_passphrase: &str,
    m_kib: u32,
    t: u32,
    p: u32,
) -> Result<VaultFile, String> {
    let kdf = KdfParams {
        m_kib,
        t,
        p,
        salt_hex: hex_encode(&random_bytes::<16>()),
    };
    let wrapping = derive_wrapping_key(new_passphrase, &kdf)?;
    let nonce = random_bytes::<24>();
    let wrapped = cipher(&wrapping)
        .encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: vault_key.as_slice(),
                aad: b"falcon-vault-wrap-v1",
            },
        )
        .map_err(|_| "could not change the vault passphrase".to_string())?;
    let mut rewrapped = file.clone();
    rewrapped.kdf = kdf;
    rewrapped.wrap_nonce_hex = hex_encode(&nonce);
    rewrapped.wrapped_key_hex = hex_encode(&wrapped);
    Ok(rewrapped)
}

// Replace the vault file atomically, then read it back and
// verify. If the file on disk does not verify, the original is
// written back, so a failed change leaves the old passphrase
// working. The rename is atomic, so a crash mid-change leaves
// either the old file or the verified-in-memory new file.
fn replace_vault_verified(
    dir: &Path,
    original: &VaultFile,
    replacement: &VaultFile,
    verify: impl Fn(&VaultFile) -> bool,
) -> Result<(), String> {
    save_file(dir, replacement)?;
    let on_disk = load_file(dir).ok().flatten();
    if on_disk.as_ref().is_some_and(&verify) {
        return Ok(());
    }
    match save_file(dir, original) {
        Ok(()) => Err(
            "The passphrase change could not be verified and was rolled back. \
             The old passphrase still works."
                .to_string(),
        ),
        Err(_) => Err(
            "The passphrase change could not be verified and rollback failed. \
             Try the new passphrase first, then the old one."
                .to_string(),
        ),
    }
}

fn change_passphrase_in_dir(dir: &Path, old: &str, new: &str) -> Result<(), String> {
    change_passphrase_in_dir_at(dir, old, new, None, now_unix())
}

// params None means production parameters, raised to at least
// what the file already uses so a change never weakens the KDF.
// Tests pass weak parameters and a fixed clock.
fn change_passphrase_in_dir_at(
    dir: &Path,
    old: &str,
    new: &str,
    params: Option<(u32, u32, u32)>,
    now: u64,
) -> Result<(), String> {
    let file = load_file(dir)?.ok_or_else(|| "No vault exists yet.".to_string())?;
    // Old-passphrase proof goes through the same persisted
    // throttle as unlock, so this path is not a guessing oracle
    // that skips the backoff. A wrong old passphrase counts as a
    // failed unlock; a correct one resets the throttle even if
    // the new passphrase is then refused.
    let attempt = unlock_file(&file, old);
    let vault_key = settle_unlock_attempt(dir, attempt, now)?;
    validate_passphrase(new)?;
    if new == old {
        return Err("The new passphrase must be different from the old one.".to_string());
    }
    let (m_kib, t, p) = params.unwrap_or((
        file.kdf.m_kib.max(KDF_M_KIB),
        file.kdf.t.max(KDF_T),
        file.kdf.p.max(KDF_P),
    ));
    let rewrapped = rewrap_file(&file, &vault_key, new, m_kib, t, p)?;
    // Prove the envelope opens with the new passphrase and holds
    // the same vault key before anything touches disk.
    let check = unlock_file(&rewrapped, new)?;
    if *check != *vault_key {
        return Err("could not change the vault passphrase".to_string());
    }
    let original_entries = file.entries.clone();
    replace_vault_verified(dir, &file, &rewrapped, |on_disk| {
        on_disk.entries == original_entries
            && unlock_file(on_disk, new).is_ok_and(|key| *key == *vault_key)
    })
}

// ---------- unlocked session state ----------

struct VaultSession {
    // Account dir the key belongs to. A different dir (sign-out,
    // account switch) means the key is dropped, never reused.
    dir: Option<PathBuf>,
    key: Option<Zeroizing<[u8; 32]>>,
    last_activity: Option<Instant>,
    autolock_minutes: u64,
}

impl VaultSession {
    const fn new() -> Self {
        Self {
            dir: None,
            key: None,
            last_activity: None,
            autolock_minutes: DEFAULT_AUTOLOCK_MINUTES,
        }
    }

    fn lock(&mut self) {
        self.key = None;
        self.dir = None;
        self.last_activity = None;
    }

    fn is_unlocked_for(&self, dir: &Path) -> bool {
        self.key.is_some() && self.dir.as_deref() == Some(dir)
    }

    // True when the idle timeout passed and the key was dropped.
    // autolock_minutes 0 means never auto-lock (user choice).
    fn expire_if_idle(&mut self, now: Instant) -> bool {
        if self.key.is_none() || self.autolock_minutes == 0 {
            return false;
        }
        let idle_limit = Duration::from_secs(self.autolock_minutes * 60);
        match self.last_activity {
            Some(last) if now.duration_since(last) >= idle_limit => {
                self.lock();
                true
            }
            _ => false,
        }
    }
}

static SESSION: Mutex<VaultSession> = Mutex::new(VaultSession::new());
static SWEEP_ONCE: Once = Once::new();

// Background sweep: idle auto-lock and sign-out lock even when no
// vault command runs. accounts.rs has no lock hook, so the sweep
// watches the session account dir instead.
fn start_sweep() {
    SWEEP_ONCE.call_once(|| {
        std::thread::spawn(|| loop {
            std::thread::sleep(Duration::from_secs(5));
            if let Ok(mut state) = SESSION.lock() {
                if state.key.is_some()
                    && session::current_account_data_dir().as_deref() != state.dir.as_deref()
                {
                    state.lock();
                }
                state.expire_if_idle(Instant::now());
            }
        });
    });
}

const MAX_BACKOFF_SECONDS: u64 = 900;

// Same shape as sign-in throttling: free tries first, then a
// doubling wait capped at 15 minutes.
fn backoff_seconds(failures: u32) -> u64 {
    if failures < 5 {
        0
    } else {
        (30u64 << (failures - 5).min(5)).min(MAX_BACKOFF_SECONDS)
    }
}

// Guard plus unlocked key. Also the point where sign-out, account
// switch and idle expiry take effect immediately.
fn require_unlocked(dir: &Path) -> Result<Zeroizing<[u8; 32]>, String> {
    let mut state = SESSION
        .lock()
        .map_err(|_| "vault state unavailable".to_string())?;
    if state.key.is_some() && !state.is_unlocked_for(dir) {
        state.lock();
    }
    state.expire_if_idle(Instant::now());
    match &state.key {
        Some(key) => {
            let copy = Zeroizing::new(**key);
            state.last_activity = Some(Instant::now());
            Ok(copy)
        }
        None => Err("The vault is locked. Unlock it first.".to_string()),
    }
}

fn status_for(dir: &Path) -> Result<VaultStatus, String> {
    start_sweep();
    let file = load_file(dir)?;
    let mut state = SESSION
        .lock()
        .map_err(|_| "vault state unavailable".to_string())?;
    if state.key.is_some() && !state.is_unlocked_for(dir) {
        state.lock();
    }
    state.expire_if_idle(Instant::now());
    let autolock = file
        .as_ref()
        .map(|f| f.autolock_minutes)
        .unwrap_or(state.autolock_minutes);
    let (name, count) = match &file {
        None => ("no_vault", None),
        Some(f) if state.is_unlocked_for(dir) => ("unlocked", Some(f.entries.len())),
        Some(_) => ("locked", None),
    };
    // Backoff comes from disk, so status is honest right after a
    // restart too. No vault means no throttle to report.
    let retry_after_seconds = if file.is_some() {
        let now = now_unix();
        load_backoff(dir, now).retry_after_seconds(now)
    } else {
        0
    };
    Ok(VaultStatus {
        state: name.to_string(),
        autolock_minutes: autolock,
        entry_count: count,
        retry_after_seconds,
    })
}

fn load_unlocked(dir: &Path) -> Result<(VaultFile, Zeroizing<[u8; 32]>, Vec<EntryPlain>), String> {
    let key = require_unlocked(dir)?;
    let file = load_file(dir)?.ok_or_else(|| "No vault exists yet.".to_string())?;
    let entries = decrypt_all(&file, &key)?;
    Ok((file, key, entries))
}

fn validate_input(input: &EntryInput) -> Result<(), String> {
    if input.title.trim().is_empty() {
        return Err("An entry needs a title.".to_string());
    }
    let caps = [
        ("title", &input.title, 200),
        ("username", &input.username, 500),
        ("url", &input.url, 2000),
        ("password", &input.password, 2000),
        ("notes", &input.notes, 10000),
    ];
    for (name, value, cap) in caps {
        if value.chars().count() > cap {
            return Err(format!("The {name} is too long."));
        }
    }
    if input.tags.len() > 32 || input.tags.iter().any(|t| t.chars().count() > 64) {
        return Err("Too many tags, or a tag is too long.".to_string());
    }
    Ok(())
}

fn meta_of(entry: &EntryPlain) -> EntryMeta {
    EntryMeta {
        id: entry.id.clone(),
        title: entry.title.clone(),
        username: entry.username.clone(),
        url: entry.url.clone(),
        tags: entry.tags.clone(),
        created_unix: entry.created_unix,
        updated_unix: entry.updated_unix,
    }
}

// ---------- generator ----------

fn generate_password(options: &GenerateOptions) -> Result<String, String> {
    let length = options.length.unwrap_or(20);
    if !(8..=128).contains(&length) {
        return Err("Password length must be between 8 and 128.".to_string());
    }
    let avoid = options.avoid_ambiguous.unwrap_or(false);
    let mut classes: Vec<&str> = Vec::new();
    if options.lowercase.unwrap_or(true) {
        classes.push(if avoid {
            "abcdefghjkmnpqrstuvwxyz"
        } else {
            "abcdefghijklmnopqrstuvwxyz"
        });
    }
    if options.uppercase.unwrap_or(true) {
        classes.push(if avoid {
            "ABCDEFGHJKMNPQRSTUVWXYZ"
        } else {
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        });
    }
    if options.digits.unwrap_or(true) {
        classes.push(if avoid { "23456789" } else { "0123456789" });
    }
    if options.symbols.unwrap_or(true) {
        classes.push("!@#$%^&*()-_=+[]{};:,.?");
    }
    if classes.is_empty() {
        return Err("Pick at least one character class.".to_string());
    }
    if length < classes.len() {
        return Err("Password length is shorter than the picked classes.".to_string());
    }
    let mut rng = OsRng;
    let pick = |rng: &mut OsRng, class: &str| -> char {
        let bytes = class.as_bytes();
        bytes[rng.gen_range(0..bytes.len())] as char
    };
    // One from each class first, then fill, then shuffle, so the
    // class promise holds without a fixed pattern.
    let mut chars: Vec<char> = classes.iter().map(|c| pick(&mut rng, c)).collect();
    let all: String = classes.concat();
    while chars.len() < length {
        chars.push(pick(&mut rng, &all));
    }
    for i in (1..chars.len()).rev() {
        let j = rng.gen_range(0..=i);
        chars.swap(i, j);
    }
    Ok(chars.into_iter().collect())
}

// ---------- CSV ----------

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn entries_to_csv(entries: &[EntryPlain]) -> String {
    let mut out = String::from("title,url,username,password,notes,tags,id\n");
    for e in entries {
        let row = [
            e.title.as_str(),
            e.url.as_str(),
            e.username.as_str(),
            e.password.as_str(),
            e.notes.as_str(),
            &e.tags.join(";"),
            e.id.as_str(),
        ];
        out.push_str(
            &row.iter()
                .map(|f| csv_escape(f))
                .collect::<Vec<_>>()
                .join(","),
        );
        out.push('\n');
    }
    out
}

// Small RFC 4180 reader: quoted fields, doubled quotes, CRLF.
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
        } else {
            match c {
                '"' if field.is_empty() => in_quotes = true,
                ',' => row.push(std::mem::take(&mut field)),
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                }
                '\r' => {}
                _ => field.push(c),
            }
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows.into_iter()
        .filter(|r| r.iter().any(|f| !f.trim().is_empty()))
        .collect()
}

// Accepts browser exports (name,url,username,password,note) and
// our own export. Rows without a title fall back to the URL host
// text as-is; rows with neither are skipped.
fn entries_from_csv(text: &str) -> Result<Vec<EntryPlain>, String> {
    let rows = parse_csv(text);
    if rows.is_empty() {
        return Err("The CSV file is empty.".to_string());
    }
    let header: Vec<String> = rows[0].iter().map(|h| h.trim().to_lowercase()).collect();
    let col = |names: &[&str]| header.iter().position(|h| names.contains(&h.as_str()));
    let title_c = col(&["title", "name"]);
    let url_c = col(&["url", "website", "site"]);
    let user_c = col(&["username", "user", "login", "email"]);
    let pass_c = col(&["password"]);
    let notes_c = col(&["notes", "note", "comment"]);
    let tags_c = col(&["tags", "tag", "folder"]);
    let id_c = col(&["id"]);
    if pass_c.is_none() && title_c.is_none() {
        return Err("This does not look like a password CSV export.".to_string());
    }
    let get = |row: &[String], c: Option<usize>| -> String {
        c.and_then(|i| row.get(i)).cloned().unwrap_or_default()
    };
    let now = now_unix();
    let mut entries = Vec::new();
    for row in &rows[1..] {
        let mut title = get(row, title_c).trim().to_string();
        let url = get(row, url_c).trim().to_string();
        if title.is_empty() {
            title = url.clone();
        }
        if title.is_empty() {
            continue;
        }
        let id = get(row, id_c).trim().to_string();
        entries.push(EntryPlain {
            id: if id.is_empty() { new_id() } else { id },
            title,
            username: get(row, user_c),
            url,
            password: get(row, pass_c),
            notes: get(row, notes_c),
            tags: get(row, tags_c)
                .split([';', '|'])
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            created_unix: now,
            updated_unix: now,
        });
    }
    Ok(entries)
}

// Merge by id. Identical entries skip, different content under
// the same id is a listed conflict and the current entry wins.
fn merge_entries(
    current: Vec<EntryPlain>,
    incoming: Vec<EntryPlain>,
) -> (Vec<EntryPlain>, usize, usize, Vec<String>) {
    let mut merged = current;
    let (mut imported, mut skipped) = (0, 0);
    let mut conflicts = Vec::new();
    for entry in incoming {
        match merged.iter().find(|e| e.id == entry.id) {
            None => {
                merged.push(entry);
                imported += 1;
            }
            Some(existing)
                if existing.title == entry.title
                    && existing.username == entry.username
                    && existing.url == entry.url
                    && existing.password == entry.password
                    && existing.notes == entry.notes
                    && existing.tags == entry.tags =>
            {
                skipped += 1;
            }
            Some(_) => conflicts.push(entry.id.clone()),
        }
    }
    (merged, imported, skipped, conflicts)
}

// FNV-1a plus length: enough to tell whether the clipboard still
// holds the value we copied, without keeping the secret around.
fn clipboard_fingerprint(text: &str) -> (u64, usize) {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in text.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    (hash, text.len())
}

// ---------- Tauri commands ----------
// All async: Argon2 and file work must not run on the main
// thread. Every command is session guarded first.

#[tauri::command]
pub async fn vault_status() -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    status_for(&dir)
}

#[tauri::command]
pub async fn vault_setup(mut passphrase: String) -> Result<VaultSetupResult, String> {
    let dir = session::require_account_data_dir()?;
    start_sweep();
    let result = (|| {
        validate_passphrase(&passphrase)?;
        if load_file(&dir)?.is_some() {
            return Err("A vault already exists for this account.".to_string());
        }
        let (file, key) = create_vault(&passphrase, KDF_M_KIB, KDF_T, KDF_P)?;
        save_file(&dir, &file)?;
        let mut state = SESSION
            .lock()
            .map_err(|_| "vault state unavailable".to_string())?;
        // A fresh vault starts with a clean throttle, even if a
        // stale sidecar survived a deleted vault file.
        clear_backoff(&dir);
        state.dir = Some(dir.clone());
        state.key = Some(key);
        state.last_activity = Some(Instant::now());
        state.autolock_minutes = file.autolock_minutes;
        Ok(VaultSetupResult {
            state: "unlocked".to_string(),
            warning: "There is no recovery. If you lose this passphrase, \
                      the vault cannot be opened again."
                .to_string(),
        })
    })();
    passphrase.zeroize();
    result
}

#[tauri::command]
pub async fn vault_unlock(mut passphrase: String) -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    start_sweep();
    let result = (|| {
        let file = load_file(&dir)?.ok_or_else(|| "No vault exists yet.".to_string())?;
        // Always run the derivation, even during backoff, so a
        // locked-out attempt costs the same time as a real one.
        // The throttle itself is persisted beside the vault and
        // settled under the session lock, so concurrent attempts
        // in this process cannot lose a failure count.
        let attempt = unlock_file(&file, &passphrase);
        let mut state = SESSION
            .lock()
            .map_err(|_| "vault state unavailable".to_string())?;
        let key = settle_unlock_attempt(&dir, attempt, now_unix())?;
        state.dir = Some(dir.clone());
        state.key = Some(key);
        state.last_activity = Some(Instant::now());
        state.autolock_minutes = file.autolock_minutes;
        drop(state);
        status_for(&dir)
    })();
    passphrase.zeroize();
    result
}

#[tauri::command]
pub async fn vault_lock() -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    if let Ok(mut state) = SESSION.lock() {
        state.lock();
    }
    status_for(&dir)
}

// Change the passphrase by rewrapping the vault key. Needs the
// old passphrase as proof, works locked or unlocked, and drops
// the unlocked session on success, so the next use unlocks with
// the new passphrase. A secret already revealed to the frontend
// cannot be un-revealed from here; the caller clears its reveal
// UI, and a copied secret still auto-clears from the clipboard.
#[tauri::command]
pub async fn vault_change_passphrase(
    mut old_passphrase: String,
    mut new_passphrase: String,
) -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    start_sweep();
    let result = (|| {
        // Hold the session lock across the change so an unlock or
        // entry write in this process cannot interleave with the
        // rewrap and its backoff accounting.
        let mut state = SESSION
            .lock()
            .map_err(|_| "vault state unavailable".to_string())?;
        change_passphrase_in_dir(&dir, &old_passphrase, &new_passphrase)?;
        state.lock();
        drop(state);
        status_for(&dir)
    })();
    old_passphrase.zeroize();
    new_passphrase.zeroize();
    result
}

#[tauri::command]
pub async fn vault_list(query: Option<String>) -> Result<VaultList, String> {
    let dir = session::require_account_data_dir()?;
    let (_file, _key, entries) = load_unlocked(&dir)?;
    let needle = query.unwrap_or_default().trim().to_lowercase();
    let mut metas: Vec<EntryMeta> = entries
        .iter()
        .filter(|e| {
            needle.is_empty()
                || e.title.to_lowercase().contains(&needle)
                || e.username.to_lowercase().contains(&needle)
                || e.url.to_lowercase().contains(&needle)
                || e.tags.iter().any(|t| t.to_lowercase().contains(&needle))
        })
        .map(meta_of)
        .collect();
    metas.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase()));
    Ok(VaultList { entries: metas })
}

#[tauri::command]
pub async fn vault_add(entry: EntryInput) -> Result<EntryMeta, String> {
    let dir = session::require_account_data_dir()?;
    validate_input(&entry)?;
    let (mut file, key, mut entries) = load_unlocked(&dir)?;
    let id = match entry.id.clone().filter(|i| !i.trim().is_empty()) {
        Some(id) => {
            if entries.iter().any(|e| e.id == id) {
                return Err("An entry with this id already exists.".to_string());
            }
            id
        }
        None => new_id(),
    };
    let now = now_unix();
    let plain = EntryPlain {
        id,
        title: entry.title.trim().to_string(),
        username: entry.username,
        url: entry.url,
        password: entry.password,
        notes: entry.notes,
        tags: entry.tags,
        created_unix: now,
        updated_unix: now,
    };
    let meta = meta_of(&plain);
    entries.push(plain);
    store_entries(&dir, &mut file, &key, &entries)?;
    Ok(meta)
}

#[tauri::command]
pub async fn vault_update(entry: EntryInput) -> Result<EntryMeta, String> {
    let dir = session::require_account_data_dir()?;
    validate_input(&entry)?;
    let id = entry
        .id
        .clone()
        .filter(|i| !i.trim().is_empty())
        .ok_or_else(|| "Updating an entry needs its id.".to_string())?;
    let (mut file, key, mut entries) = load_unlocked(&dir)?;
    let slot = entries
        .iter_mut()
        .find(|e| e.id == id)
        .ok_or_else(|| "Entry not found.".to_string())?;
    slot.title = entry.title.trim().to_string();
    slot.username = entry.username;
    slot.url = entry.url;
    slot.password = entry.password;
    slot.notes = entry.notes;
    slot.tags = entry.tags;
    slot.updated_unix = now_unix();
    let meta = meta_of(slot);
    store_entries(&dir, &mut file, &key, &entries)?;
    Ok(meta)
}

#[tauri::command]
pub async fn vault_delete(id: String) -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    let (mut file, key, mut entries) = load_unlocked(&dir)?;
    let before = entries.len();
    entries.retain(|e| e.id != id);
    if entries.len() == before {
        return Err("Entry not found.".to_string());
    }
    store_entries(&dir, &mut file, &key, &entries)?;
    status_for(&dir)
}

// The only command that returns a stored secret to the frontend,
// and only for the one entry the user explicitly revealed.
#[tauri::command]
pub async fn vault_reveal(id: String) -> Result<EntryReveal, String> {
    let dir = session::require_account_data_dir()?;
    let (_file, _key, entries) = load_unlocked(&dir)?;
    let e = entries
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| "Entry not found.".to_string())?;
    Ok(EntryReveal {
        id: e.id.clone(),
        title: e.title.clone(),
        username: e.username.clone(),
        url: e.url.clone(),
        password: e.password.clone(),
        notes: e.notes.clone(),
        tags: e.tags.clone(),
        created_unix: e.created_unix,
        updated_unix: e.updated_unix,
    })
}

// Copy in Rust: the secret never reaches the frontend. Clears
// after 20 seconds only if the clipboard still holds our value.
#[tauri::command]
pub async fn vault_copy(app: tauri::AppHandle, id: String) -> Result<CopyResult, String> {
    let dir = session::require_account_data_dir()?;
    let (_file, _key, entries) = load_unlocked(&dir)?;
    let entry = entries
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| "Entry not found.".to_string())?;
    if entry.password.is_empty() {
        return Err("This entry has no password to copy.".to_string());
    }
    let fingerprint = clipboard_fingerprint(&entry.password);
    app.clipboard()
        .write_text(entry.password.clone())
        .map_err(|e| format!("could not use the clipboard: {e}"))?;
    let handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(CLIPBOARD_CLEAR_SECONDS));
        if let Ok(current) = handle.clipboard().read_text() {
            if clipboard_fingerprint(&current) == fingerprint {
                let _ = handle.clipboard().write_text(String::new());
            }
        }
    });
    Ok(CopyResult {
        copied: true,
        clears_in_seconds: CLIPBOARD_CLEAR_SECONDS,
    })
}

#[tauri::command]
pub async fn vault_generate(options: Option<GenerateOptions>) -> Result<GenerateResult, String> {
    session::require_session()?;
    Ok(GenerateResult {
        password: generate_password(&options.unwrap_or_default())?,
    })
}

// format "encrypted" (default) exports the vault file itself.
// format "csv" is plaintext and needs the typed confirmation.
// With no path, the data is returned for the caller to save.
#[tauri::command]
pub async fn vault_export(
    path: Option<String>,
    format: Option<String>,
    confirmation: Option<String>,
) -> Result<ExportResult, String> {
    let dir = session::require_account_data_dir()?;
    let format = format.unwrap_or_else(|| "encrypted".to_string());
    let (data, plaintext_warning) = match format.as_str() {
        "encrypted" => {
            // Still require unlocked: export is not a locked action.
            let (file, _key, _entries) = load_unlocked(&dir)?;
            (
                serde_json::to_string_pretty(&file).map_err(|e| e.to_string())?,
                false,
            )
        }
        "csv" => {
            if confirmation.as_deref() != Some(PLAINTEXT_EXPORT_CONFIRMATION) {
                return Err(format!(
                    "Plaintext CSV export needs the typed confirmation: {PLAINTEXT_EXPORT_CONFIRMATION}"
                ));
            }
            let (_file, _key, entries) = load_unlocked(&dir)?;
            (entries_to_csv(&entries), true)
        }
        _ => return Err("Export format must be \"encrypted\" or \"csv\".".to_string()),
    };
    match path.filter(|p| !p.trim().is_empty()) {
        Some(path) => {
            write_private_atomic(Path::new(&path), data.as_bytes())?;
            Ok(ExportResult {
                format,
                data: None,
                path: Some(path),
                plaintext_warning,
            })
        }
        None => Ok(ExportResult {
            format,
            data: Some(data),
            path: None,
            plaintext_warning,
        }),
    }
}

// Encrypted import needs the source vault passphrase; entries are
// decrypted there and re-encrypted under this vault key. CSV
// import is flagged plaintext in the result so the UI can warn
// and prompt to delete the source file. Format is inferred from
// the content when not given.
#[tauri::command]
pub async fn vault_import(
    data: Option<String>,
    path: Option<String>,
    format: Option<String>,
    mut passphrase: Option<String>,
) -> Result<ImportResult, String> {
    let dir = session::require_account_data_dir()?;
    let result = (|| {
        let text = match (data, path) {
            (Some(data), _) => data,
            (None, Some(path)) => {
                fs::read_to_string(&path).map_err(|e| format!("could not read import: {e}"))?
            }
            (None, None) => return Err("Import needs data or a path.".to_string()),
        };
        let format = format.unwrap_or_else(|| {
            if text.trim_start().starts_with('{') {
                "encrypted".to_string()
            } else {
                "csv".to_string()
            }
        });
        let (incoming, plaintext_warning) = match format.as_str() {
            "encrypted" => {
                let source = parse_file(&text)?;
                let pass = passphrase.as_deref().ok_or_else(|| {
                    "Encrypted import needs the source vault passphrase.".to_string()
                })?;
                let source_key = unlock_file(&source, pass)?;
                (decrypt_all(&source, &source_key)?, false)
            }
            "csv" => (entries_from_csv(&text)?, true),
            _ => return Err("Import format must be \"encrypted\" or \"csv\".".to_string()),
        };
        let (mut file, key, entries) = load_unlocked(&dir)?;
        let (merged, imported, skipped, conflicts) = merge_entries(entries, incoming);
        store_entries(&dir, &mut file, &key, &merged)?;
        Ok(ImportResult {
            imported,
            skipped_identical: skipped,
            conflicts,
            plaintext_warning,
        })
    })();
    if let Some(pass) = passphrase.as_mut() {
        pass.zeroize();
    }
    result
}

// minutes 0 means never auto-lock. Persisted in the header;
// requires unlocked so a locked vault cannot be weakened.
#[tauri::command]
pub async fn vault_set_autolock(minutes: u64) -> Result<VaultStatus, String> {
    let dir = session::require_account_data_dir()?;
    if minutes > 1440 {
        return Err("Auto-lock must be between 0 and 1440 minutes.".to_string());
    }
    let (mut file, _key, _entries) = load_unlocked(&dir)?;
    file.autolock_minutes = minutes;
    save_file(&dir, &file)?;
    if let Ok(mut state) = SESSION.lock() {
        state.autolock_minutes = minutes;
        state.last_activity = Some(Instant::now());
    }
    status_for(&dir)
}

// ---------- tests ----------
// Throwaway temp dirs only, weak KDF parameters for speed. Never
// a live account dir, never the session globals.

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "falcon-vault-test-{tag}-{}-{}",
            std::process::id(),
            hex_encode(&random_bytes::<4>())
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample(id: &str, title: &str, password: &str) -> EntryPlain {
        EntryPlain {
            id: id.to_string(),
            title: title.to_string(),
            username: "user@example.com".to_string(),
            url: "https://example.com".to_string(),
            password: password.to_string(),
            notes: "a note".to_string(),
            tags: vec!["web".to_string()],
            created_unix: 100,
            updated_unix: 100,
        }
    }

    fn test_vault() -> (VaultFile, Zeroizing<[u8; 32]>) {
        create_vault("correct horse battery", 1024, 1, 1).unwrap()
    }

    #[test]
    fn roundtrip_through_file() {
        let dir = temp_dir("roundtrip");
        let (mut file, key) = test_vault();
        let entries = vec![
            sample("aa", "Mail", "s3cret"),
            sample("bb", "Bank", "hunter2"),
        ];
        store_entries(&dir, &mut file, &key, &entries).unwrap();

        // Nothing readable in the file: no title, no password.
        let raw = fs::read_to_string(vault_path(&dir)).unwrap();
        assert!(!raw.contains("Mail"));
        assert!(!raw.contains("s3cret"));

        let loaded = load_file(&dir).unwrap().unwrap();
        let unlocked = unlock_file(&loaded, "correct horse battery").unwrap();
        let back = decrypt_all(&loaded, &unlocked).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].title, "Mail");
        assert_eq!(back[0].password, "s3cret");
        assert_eq!(back[1].tags, vec!["web".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_passphrase_is_generic() {
        let (file, _key) = test_vault();
        let err = unlock_file(&file, "wrong passphrase").unwrap_err();
        assert_eq!(err, GENERIC_UNLOCK_ERROR);
    }

    #[test]
    fn tampered_ciphertext_fails() {
        let (file, key) = test_vault();
        let mut stored = encrypt_entry(&key, &sample("aa", "Mail", "s3cret")).unwrap();
        let mut bytes = hex_decode(&stored.ciphertext_hex).unwrap();
        bytes[0] ^= 0xff;
        stored.ciphertext_hex = hex_encode(&bytes);
        assert!(decrypt_entry(&key, &stored).is_err());
        // Tampered wrapped key also fails generically.
        let mut bad = file.clone();
        let mut wrapped = hex_decode(&bad.wrapped_key_hex).unwrap();
        wrapped[0] ^= 0xff;
        bad.wrapped_key_hex = hex_encode(&wrapped);
        assert_eq!(
            unlock_file(&bad, "correct horse battery").unwrap_err(),
            GENERIC_UNLOCK_ERROR
        );
    }

    #[test]
    fn aad_swap_between_entries_fails() {
        let (_file, key) = test_vault();
        let a = encrypt_entry(&key, &sample("aa", "Mail", "s3cret")).unwrap();
        let b = encrypt_entry(&key, &sample("bb", "Bank", "hunter2")).unwrap();
        // Swap ciphertexts, keep ids and nonces with the slot.
        let swapped = StoredEntry {
            id: a.id.clone(),
            nonce_hex: b.nonce_hex.clone(),
            ciphertext_hex: b.ciphertext_hex.clone(),
        };
        assert!(decrypt_entry(&key, &swapped).is_err());
    }

    #[test]
    fn autolock_state_transitions() {
        let dir = PathBuf::from("/tmp/falcon-vault-state-test");
        let mut state = VaultSession::new();
        assert!(!state.is_unlocked_for(&dir));
        state.dir = Some(dir.clone());
        state.key = Some(Zeroizing::new([7u8; 32]));
        state.autolock_minutes = 5;
        let start = Instant::now();
        state.last_activity = Some(start);
        assert!(state.is_unlocked_for(&dir));
        // Inside the window: stays unlocked.
        assert!(!state.expire_if_idle(start + Duration::from_secs(4 * 60)));
        assert!(state.is_unlocked_for(&dir));
        // Past the window: locks and holds no key.
        assert!(state.expire_if_idle(start + Duration::from_secs(5 * 60)));
        assert!(!state.is_unlocked_for(&dir));
        assert!(state.key.is_none());
        // Zero minutes means never.
        state.dir = Some(dir.clone());
        state.key = Some(Zeroizing::new([7u8; 32]));
        state.autolock_minutes = 0;
        state.last_activity = Some(start);
        assert!(!state.expire_if_idle(start + Duration::from_secs(86400)));
        assert!(state.is_unlocked_for(&dir));
        // Explicit lock.
        state.lock();
        assert!(state.key.is_none());
    }

    #[test]
    fn backoff_grows_and_caps() {
        assert_eq!(backoff_seconds(0), 0);
        assert_eq!(backoff_seconds(4), 0);
        assert_eq!(backoff_seconds(5), 30);
        assert_eq!(backoff_seconds(6), 60);
        assert_eq!(backoff_seconds(9), 480);
        assert_eq!(backoff_seconds(10), 900);
        assert_eq!(backoff_seconds(100), 900);
    }

    #[test]
    fn generator_respects_classes() {
        let all = generate_password(&GenerateOptions {
            length: Some(24),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(all.chars().count(), 24);
        assert!(all.chars().any(|c| c.is_ascii_lowercase()));
        assert!(all.chars().any(|c| c.is_ascii_uppercase()));
        assert!(all.chars().any(|c| c.is_ascii_digit()));
        assert!(all.chars().any(|c| !c.is_ascii_alphanumeric()));

        let digits = generate_password(&GenerateOptions {
            length: Some(12),
            lowercase: Some(false),
            uppercase: Some(false),
            digits: Some(true),
            symbols: Some(false),
            avoid_ambiguous: Some(true),
        })
        .unwrap();
        assert!(digits.chars().all(|c| "23456789".contains(c)));

        assert!(generate_password(&GenerateOptions {
            length: Some(4),
            ..Default::default()
        })
        .is_err());
        assert!(generate_password(&GenerateOptions {
            lowercase: Some(false),
            uppercase: Some(false),
            digits: Some(false),
            symbols: Some(false),
            ..Default::default()
        })
        .is_err());
    }

    #[test]
    fn import_merge_conflicts_listed_not_overwritten() {
        let current = vec![sample("aa", "Mail", "old"), sample("bb", "Bank", "hunter2")];
        let incoming = vec![
            sample("aa", "Mail", "new"),     // conflict
            sample("bb", "Bank", "hunter2"), // identical
            sample("cc", "Forum", "pw"),     // new
        ];
        let (merged, imported, skipped, conflicts) = merge_entries(current, incoming);
        assert_eq!(imported, 1);
        assert_eq!(skipped, 1);
        assert_eq!(conflicts, vec!["aa".to_string()]);
        assert_eq!(merged.len(), 3);
        assert_eq!(
            merged.iter().find(|e| e.id == "aa").unwrap().password,
            "old"
        );
    }

    #[test]
    fn csv_roundtrip_and_browser_format() {
        let mut entry = sample("aa", "Mail, work", "x");
        entry.password = "p,\"q\"".to_string();
        entry.notes = "line one\nline two".to_string();
        let entries = vec![entry];
        let csv = entries_to_csv(&entries);
        let back = entries_from_csv(&csv).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].id, "aa");
        assert_eq!(back[0].title, "Mail, work");
        assert_eq!(back[0].password, "p,\"q\"");
        assert_eq!(back[0].notes, "line one\nline two");

        let browser = "name,url,username,password,note\n\
                       Example,https://example.com,me,pw,hi\n";
        let parsed = entries_from_csv(browser).unwrap();
        assert_eq!(parsed[0].title, "Example");
        assert_eq!(parsed[0].password, "pw");
        assert!(!parsed[0].id.is_empty());
    }

    #[test]
    fn encrypted_export_imports_into_other_vault() {
        // Source vault with one entry, exported as file text, then
        // decrypted with its passphrase and merged elsewhere.
        let (mut source, source_key) = test_vault();
        let dir = temp_dir("export");
        store_entries(
            &dir,
            &mut source,
            &source_key,
            &[sample("aa", "Mail", "s3cret")],
        )
        .unwrap();
        let exported = fs::read_to_string(vault_path(&dir)).unwrap();
        let parsed = parse_file(&exported).unwrap();
        let key = unlock_file(&parsed, "correct horse battery").unwrap();
        let incoming = decrypt_all(&parsed, &key).unwrap();
        let (merged, imported, _, conflicts) = merge_entries(Vec::new(), incoming);
        assert_eq!(imported, 1);
        assert!(conflicts.is_empty());
        assert_eq!(merged[0].password, "s3cret");
        let _ = fs::remove_dir_all(&dir);
    }

    const WEAK: Option<(u32, u32, u32)> = Some((1024, 1, 1));

    fn stored_test_vault(tag: &str) -> PathBuf {
        let dir = temp_dir(tag);
        let (mut file, key) = test_vault();
        file.autolock_minutes = 9;
        let entries = vec![
            sample("aa", "Mail", "s3cret"),
            sample("bb", "Bank", "hunter2"),
        ];
        store_entries(&dir, &mut file, &key, &entries).unwrap();
        dir
    }

    #[test]
    fn rewrap_old_fails_new_works_entries_unchanged() {
        let dir = stored_test_vault("rewrap");
        let before = load_file(&dir).unwrap().unwrap();
        change_passphrase_in_dir_at(
            &dir,
            "correct horse battery",
            "a brand new passphrase",
            WEAK,
            1000,
        )
        .unwrap();
        let after = load_file(&dir).unwrap().unwrap();
        // Envelope changed, entries byte-identical, settings kept.
        assert_ne!(after.kdf.salt_hex, before.kdf.salt_hex);
        assert_ne!(after.wrap_nonce_hex, before.wrap_nonce_hex);
        assert_ne!(after.wrapped_key_hex, before.wrapped_key_hex);
        assert_eq!(after.entries, before.entries);
        assert_eq!(after.autolock_minutes, 9);
        // Old passphrase is dead, new one opens the same entries.
        assert_eq!(
            unlock_file(&after, "correct horse battery").unwrap_err(),
            GENERIC_UNLOCK_ERROR
        );
        let key = unlock_file(&after, "a brand new passphrase").unwrap();
        let entries = decrypt_all(&after, &key).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].password, "s3cret");
        assert_eq!(entries[1].password, "hunter2");
        // Correct old proof left no throttle behind.
        assert_eq!(load_backoff(&dir, 1000), PersistedBackoff::default());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrap_wrong_old_refused_and_counted() {
        let dir = stored_test_vault("rewrap-wrong");
        let bytes_before = fs::read(vault_path(&dir)).unwrap();
        let err = change_passphrase_in_dir_at(
            &dir,
            "not the passphrase",
            "a brand new passphrase",
            WEAK,
            1000,
        )
        .unwrap_err();
        assert_eq!(err, GENERIC_UNLOCK_ERROR);
        assert_eq!(fs::read(vault_path(&dir)).unwrap(), bytes_before);
        // The guess counted toward the persisted throttle.
        assert_eq!(load_backoff(&dir, 1000).failures, 1);
        let file = load_file(&dir).unwrap().unwrap();
        assert!(unlock_file(&file, "correct horse battery").is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrap_weak_or_same_new_refused() {
        let dir = stored_test_vault("rewrap-weak");
        let bytes_before = fs::read(vault_path(&dir)).unwrap();
        // Same strength floor as setup.
        let err = change_passphrase_in_dir_at(&dir, "correct horse battery", "short", WEAK, 1000)
            .unwrap_err();
        assert!(err.contains("at least 8 characters"), "{err}");
        let err = change_passphrase_in_dir_at(
            &dir,
            "correct horse battery",
            "correct horse battery",
            WEAK,
            1000,
        )
        .unwrap_err();
        assert!(err.contains("different"), "{err}");
        assert_eq!(fs::read(vault_path(&dir)).unwrap(), bytes_before);
        // Correct old proof is not a failure.
        assert_eq!(load_backoff(&dir, 1000).failures, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewrap_rollback_restores_original() {
        let dir = stored_test_vault("rewrap-rollback");
        let original = load_file(&dir).unwrap().unwrap();
        let (replacement, _key) = create_vault("a brand new passphrase", 1024, 1, 1).unwrap();
        // Verification fails, so the original file comes back.
        let err = replace_vault_verified(&dir, &original, &replacement, |_| false).unwrap_err();
        assert!(err.contains("rolled back"), "{err}");
        let after = load_file(&dir).unwrap().unwrap();
        assert_eq!(after.wrapped_key_hex, original.wrapped_key_hex);
        assert_eq!(after.entries, original.entries);
        assert!(unlock_file(&after, "correct horse battery").is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn backoff_survives_reload_and_blocks_until_deadline() {
        let dir = stored_test_vault("backoff-persist");
        let file = load_file(&dir).unwrap().unwrap();
        // Five wrong attempts at t=1000, settled the way the
        // unlock command settles them. Nothing is kept in memory
        // between calls, so each settle is a restart simulation.
        for _ in 0..5 {
            let attempt = unlock_file(&file, "wrong passphrase");
            assert!(settle_unlock_attempt(&dir, attempt, 1000).is_err());
        }
        // Fresh read from disk: the wait is still there.
        let reloaded = load_backoff(&dir, 1000);
        assert_eq!(reloaded.failures, 5);
        assert_eq!(reloaded.retry_after_seconds(1000), 30);
        assert_eq!(reloaded.retry_after_seconds(1029), 1);
        assert_eq!(reloaded.retry_after_seconds(1030), 0);
        // The sidecar holds timing only, no secret material.
        let raw = fs::read_to_string(backoff_path(&dir)).unwrap();
        assert!(!raw.contains("correct horse"));
        assert!(!raw.contains("s3cret"));
        // Even the correct passphrase is refused during the wait,
        // through both the unlock settle and the change path, and
        // refused attempts neither count nor extend.
        let attempt = unlock_file(&file, "correct horse battery");
        assert_eq!(
            settle_unlock_attempt(&dir, attempt, 1010).unwrap_err(),
            GENERIC_UNLOCK_ERROR
        );
        assert_eq!(
            change_passphrase_in_dir_at(
                &dir,
                "correct horse battery",
                "a brand new passphrase",
                WEAK,
                1010,
            )
            .unwrap_err(),
            GENERIC_UNLOCK_ERROR
        );
        assert_eq!(load_backoff(&dir, 1010).failures, 5);
        assert_eq!(load_backoff(&dir, 1010).retry_after_seconds(1010), 20);
        // After the deadline the correct passphrase works and
        // success resets the throttle on disk.
        let attempt = unlock_file(&file, "correct horse battery");
        assert!(settle_unlock_attempt(&dir, attempt, 1030).is_ok());
        assert!(!backoff_path(&dir).exists());
        assert_eq!(load_backoff(&dir, 1030), PersistedBackoff::default());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn backoff_damaged_sidecar_fails_closed_then_expires() {
        let dir = stored_test_vault("backoff-damaged");
        fs::write(backoff_path(&dir), "not json").unwrap();
        // Corruption earns the capped wait, not a reset.
        let repaired = load_backoff(&dir, 1000);
        assert_eq!(repaired.retry_after_seconds(1000), MAX_BACKOFF_SECONDS);
        // The repair is persisted and expires normally.
        assert_eq!(
            load_backoff(&dir, 1000).retry_after_seconds(1000),
            MAX_BACKOFF_SECONDS
        );
        assert_eq!(load_backoff(&dir, 1900).retry_after_seconds(1900), 0);
        // A deadline absurdly far out (clock moved) is clamped.
        save_backoff(
            &dir,
            &PersistedBackoff {
                failures: 5,
                backoff_until_unix: 1000 + 86400,
            },
        )
        .unwrap();
        assert_eq!(
            load_backoff(&dir, 1000).retry_after_seconds(1000),
            MAX_BACKOFF_SECONDS
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
