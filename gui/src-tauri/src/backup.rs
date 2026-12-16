// Account backup and restore, one archive per account.
//
// Archive format (version 1): a single JSON file, suggested
// extension .falconbackup, with this shape:
//   {
//     "format": "falcon-account-backup",
//     "version": 1,
//     "app_version": "0.0.8",
//     "created_unix": 0,
//     "source_username": "alice",
//     "categories": ["prefs", "conversations", "projects", "vault"],
//     "files": [
//       { "path": "prefs.json", "size_bytes": 0,
//         "sha256": "<hex>", "content_base64": "..." }
//     ],
//     "excluded": ["..."],
//     "manifest_sha256": "<hex>"
//   }
// manifest_sha256 covers the format, version, app version,
// creation time, source username, category list and every file
// path, size and per-file sha256, so editing any of those fields
// without recomputing the manifest is refused, and editing file
// content is caught by the per-file checksum. Checksums prove
// the archive is intact, not who made it: there is no signature,
// so only restore archives from sources you trust. The archive
// is not encrypted. Conversations, projects and prefs are plain
// text inside it, so treat the file itself as private. The vault
// file is copied byte for byte and stays encrypted under its own
// passphrase; backup never sees vault plaintext.
//
// Included, when present in the account data dir:
// - prefs.json (settings: models, engine, acceleration, mission
//   engine choices)
// - conversations/<id>.json (one file per conversation)
// - projects/<name>/project.json
// - vault.json (encrypted, as-is)
// Categories record which of those existed at export time, even
// when a directory was empty, so restore can tell "no vault in
// this backup" (leave the current vault alone) apart from "the
// conversations were empty" (clear them).
//
// Excluded on purpose, and listed in every archive:
// - account credentials (accounts.json with password hashes lives
//   outside the account data dir and is never read here)
// - API keys: they are system-wide server state, not owned by an
//   account, and key secrets must not travel in a backup; revoke
//   and reissue keys on the new machine instead
// - terminal-history.json: shell commands can contain secrets
// - runs.jsonl: run telemetry, not account content
// - model weights and the shared registry: shared, large, and
//   re-downloadable; prefs only remember model names
// - webview-local UI state (theme, language): not reachable from
//   the backend, so it cannot be exported honestly
// - anything else in the account dir: export walks an allowlist,
//   never the whole tree, and reports what it skipped
//
// Restore rules:
// - The Tauri commands only ever touch the signed-in account's
//   data dir. There is no target-account parameter, so IPC cannot
//   restore into another account. The plain functions below take
//   explicit directories so tests can use throwaway dirs.
// - If the target already holds data in any category the archive
//   would replace, restore refuses unless confirm_overwrite is
//   set. Nothing is silently overwritten.
// - The archive is fully verified in memory (version, manifest,
//   checksums, sizes, allowlisted paths, JSON shape) before any
//   file is written. Paths outside the allowlist, including
//   traversal and absolute paths, refuse the whole archive.
// - Verified files are staged in a temp dir inside the target,
//   then swapped in per category. The replaced data is held in a
//   rollback dir until every category has landed; a failure
//   mid-swap puts the original data back.
// - A category absent from the archive is left untouched. A
//   category present replaces the target category wholesale, so
//   stale conversations do not survive a restore.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const BACKUP_FORMAT: &str = "falcon-account-backup";
pub const BACKUP_VERSION: u32 = 1;

const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
const MAX_FILE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_FILES: usize = 20_000;

const CATEGORIES: [&str; 4] = ["prefs", "conversations", "projects", "vault"];

const EXCLUDED: [&str; 7] = [
    "account credentials and password hashes",
    "API keys (system-wide, not account-owned; reissue instead)",
    "terminal history (commands can contain secrets)",
    "run history (runs.jsonl telemetry)",
    "model weights and the shared model registry",
    "webview-local UI state such as theme and language",
    "any other files in the account directory",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArchiveFile {
    path: String,
    size_bytes: u64,
    sha256: String,
    content_base64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Archive {
    format: String,
    version: u32,
    app_version: String,
    created_unix: u64,
    source_username: Option<String>,
    categories: Vec<String>,
    files: Vec<ArchiveFile>,
    #[serde(default)]
    excluded: Vec<String>,
    manifest_sha256: String,
}

/// What the frontend shows after a successful export.
#[derive(Debug, Clone, Serialize)]
pub struct BackupSummary {
    pub path: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub archive_bytes: u64,
    pub categories: Vec<String>,
    /// Account-dir entries the allowlist skipped, by relative path.
    pub skipped: Vec<String>,
    pub created_unix: u64,
}

/// One file entry as shown by inspect, without its content.
#[derive(Debug, Clone, Serialize)]
pub struct BackupFileInfo {
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Verified archive metadata for the restore confirmation dialog.
/// Inspect never writes anything.
#[derive(Debug, Clone, Serialize)]
pub struct BackupInfo {
    pub format: String,
    pub version: u32,
    pub app_version: String,
    pub created_unix: u64,
    pub source_username: Option<String>,
    pub categories: Vec<String>,
    pub files: Vec<BackupFileInfo>,
    pub total_bytes: u64,
    pub excluded: Vec<String>,
    /// Categories that already hold data in the target and would
    /// be replaced. Non-empty means restore needs confirmation.
    pub would_replace: Vec<String>,
}

/// What the frontend shows after a successful restore.
#[derive(Debug, Clone, Serialize)]
pub struct RestoreSummary {
    pub file_count: usize,
    pub total_bytes: u64,
    pub categories_restored: Vec<String>,
    pub source_username: Option<String>,
    pub created_unix: u64,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unique_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("{}-{}-{n}", std::process::id(), now_unix())
}

fn category_of(path: &str) -> Option<&'static str> {
    match path {
        "prefs.json" => Some("prefs"),
        "vault.json" => Some("vault"),
        _ if path.starts_with("conversations/") => Some("conversations"),
        _ if path.starts_with("projects/") => Some("projects"),
        _ => None,
    }
}

/// The on-disk name a category swaps as a unit.
fn category_item(category: &str) -> Option<&'static str> {
    match category {
        "prefs" => Some("prefs.json"),
        "vault" => Some("vault.json"),
        "conversations" => Some("conversations"),
        "projects" => Some("projects"),
        _ => None,
    }
}

fn valid_segment(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.starts_with('.')
        && name != ".."
        && !name
            .chars()
            .any(|c| c == '/' || c == '\\' || c.is_control())
}

/// Allowlist check for archive paths. This is the traversal
/// guard: only the exact shapes export can produce are accepted,
/// so no archive entry can name a file outside the account dir
/// or an unexpected file inside it.
fn validate_archive_path(path: &str) -> Result<(), String> {
    let parts: Vec<&str> = path.split('/').collect();
    let ok = match parts.as_slice() {
        ["prefs.json"] | ["vault.json"] => true,
        ["conversations", name] => {
            valid_segment(name) && name.ends_with(".json") && name.len() > ".json".len()
        }
        ["projects", dir, "project.json"] => valid_segment(dir),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "Backup contains a path that is not allowed: {path}. Restore refused."
        ))
    }
}

fn manifest_hash(archive: &Archive) -> String {
    let mut text = String::new();
    text.push_str(&format!("{}\n", archive.format));
    text.push_str(&format!("{}\n", archive.version));
    text.push_str(&format!("{}\n", archive.app_version));
    text.push_str(&format!("{}\n", archive.created_unix));
    text.push_str(&format!(
        "{}\n",
        archive.source_username.as_deref().unwrap_or("")
    ));
    text.push_str(&format!("{}\n", archive.categories.join(",")));
    let mut files: Vec<&ArchiveFile> = archive.files.iter().collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    for file in files {
        text.push_str(&format!(
            "{}\0{}\0{}\n",
            file.path, file.size_bytes, file.sha256
        ));
    }
    sha256_hex(text.as_bytes())
}

/// Every exported file is JSON the app itself wrote. Checking the
/// shape at export and restore means a backup this build makes is
/// a backup this build can restore, and a hand-built archive with
/// garbage in place of prefs or the vault is refused up front
/// instead of breaking the account after the swap.
fn validate_json_shape(path: &str, bytes: &[u8]) -> Result<(), String> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|_| format!("{path} is not valid JSON. Backup refused."))?;
    let object = value
        .as_object()
        .ok_or_else(|| format!("{path} is not a JSON object. Backup refused."))?;
    if path == "vault.json" {
        let format = object.get("format").and_then(|v| v.as_str());
        if format != Some("falcon-vault") {
            return Err("vault.json is not a FALCON vault file. Backup refused.".to_string());
        }
    }
    Ok(())
}

struct Collected {
    categories: Vec<String>,
    files: Vec<(String, Vec<u8>)>,
    skipped: Vec<String>,
}

fn read_regular_file(path: &Path, rel: &str) -> Result<Vec<u8>, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|e| format!("Could not read {rel} for backup: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "{rel} is not a regular file. Backup refused rather than following it."
        ));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("{rel} is too large to back up."));
    }
    fs::read(path).map_err(|e| format!("Could not read {rel} for backup: {e}"))
}

fn collect(account_dir: &Path) -> Result<Collected, String> {
    let meta = fs::symlink_metadata(account_dir)
        .map_err(|e| format!("Account data directory is not readable: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err("Account data directory is not a directory.".to_string());
    }
    let mut categories: Vec<String> = Vec::new();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();

    for (category, name) in [("prefs", "prefs.json"), ("vault", "vault.json")] {
        let path = account_dir.join(name);
        if path.exists() || fs::symlink_metadata(&path).is_ok() {
            let bytes = read_regular_file(&path, name)?;
            validate_json_shape(name, &bytes)?;
            categories.push(category.to_string());
            files.push((name.to_string(), bytes));
        }
    }

    let conversations = account_dir.join("conversations");
    if conversations.is_dir() && !is_symlink(&conversations) {
        categories.push("conversations".to_string());
        for entry in sorted_entries(&conversations)? {
            let name = entry.file_name().to_string_lossy().to_string();
            let rel = format!("conversations/{name}");
            if validate_archive_path(&rel).is_ok() && is_regular_file(&entry.path()) {
                let bytes = read_regular_file(&entry.path(), &rel)?;
                validate_json_shape(&rel, &bytes)?;
                files.push((rel, bytes));
            } else {
                skipped.push(rel);
            }
        }
    } else if fs::symlink_metadata(&conversations).is_ok() {
        skipped.push("conversations".to_string());
    }

    let projects = account_dir.join("projects");
    if projects.is_dir() && !is_symlink(&projects) {
        categories.push("projects".to_string());
        for entry in sorted_entries(&projects)? {
            let name = entry.file_name().to_string_lossy().to_string();
            let dir = entry.path();
            if !valid_segment(&name) || !dir.is_dir() || is_symlink(&dir) {
                skipped.push(format!("projects/{name}"));
                continue;
            }
            for inner in sorted_entries(&dir)? {
                let inner_name = inner.file_name().to_string_lossy().to_string();
                let rel = format!("projects/{name}/{inner_name}");
                if inner_name == "project.json" && is_regular_file(&inner.path()) {
                    let bytes = read_regular_file(&inner.path(), &rel)?;
                    validate_json_shape(&rel, &bytes)?;
                    files.push((rel, bytes));
                } else {
                    skipped.push(rel);
                }
            }
        }
    } else if fs::symlink_metadata(&projects).is_ok() {
        skipped.push("projects".to_string());
    }

    // Anything else at the top level is reported, not exported.
    // The known exclusions are named in the archive header; this
    // list is for surprises the user might expect to be included.
    for entry in sorted_entries(account_dir)? {
        let name = entry.file_name().to_string_lossy().to_string();
        let known = matches!(
            name.as_str(),
            "prefs.json"
                | "vault.json"
                | "conversations"
                | "projects"
                | "terminal-history.json"
                | "runs.jsonl"
        ) || name.starts_with(".falcon-restore-");
        if !known {
            skipped.push(name);
        }
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    skipped.sort();
    if files.len() > MAX_FILES {
        return Err("Account has too many files to back up.".to_string());
    }
    let total: u64 = files.iter().map(|(_, b)| b.len() as u64).sum();
    if total > MAX_TOTAL_BYTES {
        return Err("Account data is too large to back up.".to_string());
    }
    // Stable category order regardless of discovery order.
    categories.sort_by_key(|c| CATEGORIES.iter().position(|k| k == c).unwrap_or(usize::MAX));
    Ok(Collected {
        categories,
        files,
        skipped,
    })
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn is_regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.is_file() && !m.file_type().is_symlink())
        .unwrap_or(false)
}

fn sorted_entries(dir: &Path) -> Result<Vec<fs::DirEntry>, String> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| format!("Could not read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    Ok(entries)
}

/// Lexically absolute form of a path, for containment checks.
/// The parent is canonicalized when it exists so symlinked
/// parents cannot hide that a destination sits inside the
/// account dir.
fn absolute(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    if let (Some(parent), Some(name)) = (out.parent(), out.file_name()) {
        if let Ok(real_parent) = fs::canonicalize(parent) {
            return real_parent.join(name);
        }
    }
    out
}

fn path_inside(path: &Path, dir: &Path) -> bool {
    let real_dir = fs::canonicalize(dir).unwrap_or_else(|_| absolute(dir));
    absolute(path).starts_with(&real_dir)
}

#[cfg(unix)]
fn restrict_permissions(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path, _mode: u32) {}

/// Export the account data dir at `account_dir` to `destination`.
/// Refuses to overwrite an existing destination unless
/// `overwrite` is set, and refuses destinations inside the
/// account dir itself.
pub fn export_account(
    account_dir: &Path,
    username: Option<&str>,
    destination: &Path,
    overwrite: bool,
) -> Result<BackupSummary, String> {
    if destination.as_os_str().is_empty() {
        return Err("Choose where to save the backup.".to_string());
    }
    if path_inside(destination, account_dir) {
        return Err("Save the backup outside the account data directory.".to_string());
    }
    if destination.is_dir() {
        return Err("Backup destination is a directory.".to_string());
    }
    if !overwrite && fs::symlink_metadata(destination).is_ok() {
        return Err(
            "That file already exists. Choose another name or confirm overwrite.".to_string(),
        );
    }
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    if !parent.is_dir() {
        return Err("Backup destination folder does not exist.".to_string());
    }

    let collected = collect(account_dir)?;
    let created_unix = now_unix();
    let total_bytes: u64 = collected.files.iter().map(|(_, b)| b.len() as u64).sum();
    let mut archive = Archive {
        format: BACKUP_FORMAT.to_string(),
        version: BACKUP_VERSION,
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        created_unix,
        source_username: username.map(|u| u.to_string()),
        categories: collected.categories.clone(),
        files: collected
            .files
            .iter()
            .map(|(path, bytes)| ArchiveFile {
                path: path.clone(),
                size_bytes: bytes.len() as u64,
                sha256: sha256_hex(bytes),
                content_base64: base64_encode(bytes),
            })
            .collect(),
        excluded: EXCLUDED.iter().map(|s| s.to_string()).collect(),
        manifest_sha256: String::new(),
    };
    archive.manifest_sha256 = manifest_hash(&archive);
    let text = serde_json::to_string_pretty(&archive)
        .map_err(|e| format!("Could not build the backup archive: {e}"))?;

    // Write beside the destination, then rename, so an interrupted
    // export never leaves a half-written archive at the final name.
    let tmp = parent.join(format!(".falcon-backup-{}.tmp", unique_suffix()));
    let write_result = (|| -> Result<(), String> {
        let mut file =
            fs::File::create(&tmp).map_err(|e| format!("Could not write the backup: {e}"))?;
        restrict_permissions(&tmp, 0o600);
        file.write_all(text.as_bytes())
            .map_err(|e| format!("Could not write the backup: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Could not write the backup: {e}"))?;
        drop(file);
        if overwrite {
            fs::rename(&tmp, destination).map_err(|e| format!("Could not save the backup: {e}"))?;
        } else {
            // Hard link fails if the destination appeared since the
            // check above, so no-overwrite holds under races too.
            fs::hard_link(&tmp, destination).map_err(|_| {
                "That file already exists. Choose another name or confirm overwrite.".to_string()
            })?;
            let _ = fs::remove_file(&tmp);
        }
        restrict_permissions(destination, 0o600);
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_result?;

    Ok(BackupSummary {
        path: destination.to_string_lossy().to_string(),
        file_count: archive.files.len(),
        total_bytes,
        archive_bytes: text.len() as u64,
        categories: collected.categories,
        skipped: collected.skipped,
        created_unix,
    })
}

struct Verified {
    archive: Archive,
    contents: Vec<(String, Vec<u8>)>,
    total_bytes: u64,
}

/// Read and fully verify an archive. Any problem refuses the
/// whole archive; there is no partial restore.
fn read_verified(source: &Path) -> Result<Verified, String> {
    let meta = fs::metadata(source).map_err(|_| "Backup file could not be read.".to_string())?;
    if !meta.is_file() {
        return Err("Backup path is not a file.".to_string());
    }
    if meta.len() > MAX_ARCHIVE_BYTES {
        return Err("Backup file is too large.".to_string());
    }
    let text =
        fs::read_to_string(source).map_err(|_| "Backup file could not be read.".to_string())?;
    let archive: Archive = serde_json::from_str(&text)
        .map_err(|_| "That file is not a FALCON account backup.".to_string())?;
    if archive.format != BACKUP_FORMAT {
        return Err("That file is not a FALCON account backup.".to_string());
    }
    if archive.version != BACKUP_VERSION {
        return Err(format!(
            "Backup version {} is not supported by this build (version {}). Restore refused.",
            archive.version, BACKUP_VERSION
        ));
    }
    if archive.files.len() > MAX_FILES {
        return Err("Backup contains too many files. Restore refused.".to_string());
    }
    let mut seen_categories = BTreeSet::new();
    for category in &archive.categories {
        if !CATEGORIES.contains(&category.as_str()) || !seen_categories.insert(category.clone()) {
            return Err("Backup category list is invalid. Restore refused.".to_string());
        }
    }
    if manifest_hash(&archive) != archive.manifest_sha256 {
        return Err(
            "Backup manifest checksum does not match. The archive is corrupt or was modified. Restore refused."
                .to_string(),
        );
    }
    let mut seen_paths = BTreeSet::new();
    let mut contents: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for file in &archive.files {
        validate_archive_path(&file.path)?;
        if !seen_paths.insert(file.path.clone()) {
            return Err(format!(
                "Backup lists {} twice. Restore refused.",
                file.path
            ));
        }
        let category = category_of(&file.path).unwrap_or_default();
        if !seen_categories.contains(category) {
            return Err(format!(
                "Backup file {} is outside its declared categories. Restore refused.",
                file.path
            ));
        }
        if file.size_bytes > MAX_FILE_BYTES {
            return Err(format!("Backup file {} is too large.", file.path));
        }
        let bytes = base64_decode(&file.content_base64).map_err(|_| {
            format!(
                "Backup file {} is corrupt (invalid encoding). Restore refused.",
                file.path
            )
        })?;
        if bytes.len() as u64 != file.size_bytes || sha256_hex(&bytes) != file.sha256 {
            return Err(format!(
                "Backup file {} failed its checksum. The archive is corrupt or was modified. Restore refused.",
                file.path
            ));
        }
        validate_json_shape(&file.path, &bytes)?;
        total_bytes += bytes.len() as u64;
        if total_bytes > MAX_TOTAL_BYTES {
            return Err("Backup contents are too large. Restore refused.".to_string());
        }
        contents.push((file.path.clone(), bytes));
    }
    // Single-file categories must carry their file; directory
    // categories may legitimately be empty.
    for category in ["prefs", "vault"] {
        if seen_categories.contains(category)
            && !contents
                .iter()
                .any(|(p, _)| category_of(p) == Some(category))
        {
            return Err(format!(
                "Backup declares {category} but contains no file for it. Restore refused."
            ));
        }
    }
    Ok(Verified {
        archive,
        contents,
        total_bytes,
    })
}

/// Categories in `target_dir` that already hold data and appear
/// in the archive, so restoring would replace them.
fn would_replace(categories: &[String], target_dir: &Path) -> Vec<String> {
    let mut replace = Vec::new();
    for category in categories {
        let Some(item) = category_item(category) else {
            continue;
        };
        let path = target_dir.join(item);
        let holds_data = match category.as_str() {
            "prefs" | "vault" => fs::symlink_metadata(&path).is_ok(),
            _ => {
                path.is_dir()
                    && fs::read_dir(&path)
                        .map(|mut entries| entries.next().is_some())
                        .unwrap_or(false)
            }
        };
        if holds_data {
            replace.push(category.clone());
        }
    }
    replace
}

/// Verify an archive and describe it against a target dir,
/// without writing anything.
pub fn inspect_backup(source: &Path, target_dir: &Path) -> Result<BackupInfo, String> {
    let verified = read_verified(source)?;
    Ok(BackupInfo {
        format: verified.archive.format.clone(),
        version: verified.archive.version,
        app_version: verified.archive.app_version.clone(),
        created_unix: verified.archive.created_unix,
        source_username: verified.archive.source_username.clone(),
        categories: verified.archive.categories.clone(),
        files: verified
            .archive
            .files
            .iter()
            .map(|f| BackupFileInfo {
                path: f.path.clone(),
                size_bytes: f.size_bytes,
                sha256: f.sha256.clone(),
            })
            .collect(),
        total_bytes: verified.total_bytes,
        excluded: verified.archive.excluded.clone(),
        would_replace: would_replace(&verified.archive.categories, target_dir),
    })
}

/// Restore a verified archive into `target_dir`. The caller
/// decides which directory that is: the commands pass the
/// signed-in account dir, tests pass throwaway dirs. Refuses to
/// replace existing data unless `confirm_overwrite` is set.
pub fn restore_backup(
    source: &Path,
    target_dir: &Path,
    confirm_overwrite: bool,
) -> Result<RestoreSummary, String> {
    if path_inside(source, target_dir) {
        return Err(
            "Move the backup file outside the account data directory before restoring.".to_string(),
        );
    }
    let verified = read_verified(source)?;
    if let Ok(meta) = fs::symlink_metadata(target_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err("Restore target is not a directory.".to_string());
        }
    }
    let replace = would_replace(&verified.archive.categories, target_dir);
    if !replace.is_empty() && !confirm_overwrite {
        return Err(format!(
            "Restore would replace existing {} data. Confirm overwrite to continue.",
            replace.join(", ")
        ));
    }

    fs::create_dir_all(target_dir)
        .map_err(|e| format!("Could not create the account data directory: {e}"))?;
    restrict_permissions(target_dir, 0o700);

    let suffix = unique_suffix();
    let staging = target_dir.join(format!(".falcon-restore-staging-{suffix}"));
    let rollback = target_dir.join(format!(".falcon-restore-rollback-{suffix}"));
    let staged = stage_files(&verified, &staging);
    if let Err(e) = staged {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }

    // Swap category by category, holding replaced data in the
    // rollback dir until every category has landed.
    let swap = (|| -> Result<(), String> {
        fs::create_dir_all(&rollback)
            .map_err(|e| format!("Could not prepare restore rollback: {e}"))?;
        restrict_permissions(&rollback, 0o700);
        let mut placed: Vec<&'static str> = Vec::new();
        let mut held: Vec<&'static str> = Vec::new();
        let attempt = (|| -> Result<(), String> {
            for category in &verified.archive.categories {
                let item = category_item(category).unwrap_or_default();
                let current = target_dir.join(item);
                if fs::symlink_metadata(&current).is_ok() {
                    fs::rename(&current, rollback.join(item))
                        .map_err(|e| format!("Could not set aside current {item}: {e}"))?;
                    held.push(item);
                }
                fs::rename(staging.join(item), &current)
                    .map_err(|e| format!("Could not restore {item}: {e}"))?;
                placed.push(item);
            }
            Ok(())
        })();
        if let Err(e) = attempt {
            // Put the original data back, newest first.
            let mut rollback_ok = true;
            for item in placed.iter().rev() {
                let current = target_dir.join(item);
                let _ = if current.is_dir() && !is_symlink(&current) {
                    fs::remove_dir_all(&current)
                } else {
                    fs::remove_file(&current)
                };
            }
            for item in held.iter().rev() {
                if fs::rename(rollback.join(item), target_dir.join(item)).is_err() {
                    rollback_ok = false;
                }
            }
            if rollback_ok {
                return Err(format!("{e} Original data was put back."));
            }
            return Err(format!(
                "{e} Rollback did not fully succeed; replaced data is kept in {}.",
                rollback.display()
            ));
        }
        Ok(())
    })();

    let _ = fs::remove_dir_all(&staging);
    if swap.is_ok() {
        let _ = fs::remove_dir_all(&rollback);
    }
    swap?;

    Ok(RestoreSummary {
        file_count: verified.contents.len(),
        total_bytes: verified.total_bytes,
        categories_restored: verified.archive.categories.clone(),
        source_username: verified.archive.source_username.clone(),
        created_unix: verified.archive.created_unix,
    })
}

fn stage_files(verified: &Verified, staging: &Path) -> Result<(), String> {
    fs::create_dir_all(staging).map_err(|e| format!("Could not stage the restore: {e}"))?;
    restrict_permissions(staging, 0o700);
    for category in &verified.archive.categories {
        if matches!(category.as_str(), "conversations" | "projects") {
            let dir = staging.join(category);
            fs::create_dir_all(&dir).map_err(|e| format!("Could not stage the restore: {e}"))?;
            restrict_permissions(&dir, 0o700);
        }
    }
    for (rel, bytes) in &verified.contents {
        // rel passed the allowlist, so joining it cannot escape
        // the staging dir.
        let path = staging.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Could not stage {rel}: {e}"))?;
            restrict_permissions(parent, 0o700);
        }
        let mut file =
            fs::File::create(&path).map_err(|e| format!("Could not stage {rel}: {e}"))?;
        restrict_permissions(&path, 0o600);
        file.write_all(bytes)
            .map_err(|e| format!("Could not stage {rel}: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Could not stage {rel}: {e}"))?;
    }
    Ok(())
}

// ---------- SHA-256 and base64, kept local ----------
//
// Neither is a direct dependency of the GUI crate, and this
// point adds none. Both implementations are small, standard and
// covered by known-answer tests below.

fn sha256_hex(data: &[u8]) -> String {
    sha256(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(BASE64[(n >> 18) as usize & 63] as char);
        out.push(BASE64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            BASE64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            BASE64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Strict decode: canonical alphabet and padding only, no
/// whitespace, no stray bits in the final partial group.
fn base64_decode(text: &str) -> Result<Vec<u8>, ()> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(());
    }
    let value = |b: u8| -> Result<u32, ()> {
        match b {
            b'A'..=b'Z' => Ok((b - b'A') as u32),
            b'a'..=b'z' => Ok((b - b'a') as u32 + 26),
            b'0'..=b'9' => Ok((b - b'0') as u32 + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(()),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let last = (index + 1) * 4 == bytes.len();
        let padding = chunk.iter().filter(|&&b| b == b'=').count();
        if padding > 0 && (!last || padding > 2 || chunk[4 - padding..].iter().any(|&b| b != b'='))
        {
            return Err(());
        }
        let mut n: u32 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            let v = if b == b'=' { 0 } else { value(b)? };
            n |= v << (18 - 6 * i);
        }
        // Bits that padding discards must be zero, so one payload
        // has exactly one encoding.
        if padding == 1 && n & 0xff != 0 {
            return Err(());
        }
        if padding == 2 && n & 0xffff != 0 {
            return Err(());
        }
        out.push((n >> 16) as u8);
        if padding < 2 {
            out.push((n >> 8) as u8);
        }
        if padding < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn throwaway(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("falcon-backup-test-{name}-{}", unique_suffix()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn seed_account(dir: &Path) {
        fs::create_dir_all(dir.join("conversations")).unwrap();
        fs::create_dir_all(dir.join("projects").join("demo")).unwrap();
        fs::write(
            dir.join("prefs.json"),
            r#"{"last_model":"qwen","engine":"llama-cpp-cpu"}"#,
        )
        .unwrap();
        fs::write(
            dir.join("conversations").join("chat1.json"),
            r#"{"id":"chat1","messages":[]}"#,
        )
        .unwrap();
        fs::write(
            dir.join("projects").join("demo").join("project.json"),
            r#"{"name":"demo"}"#,
        )
        .unwrap();
        fs::write(
            dir.join("vault.json"),
            r#"{"format":"falcon-vault","version":1,"entries":[]}"#,
        )
        .unwrap();
        // Excluded data that must never reach the archive.
        fs::write(
            dir.join("terminal-history.json"),
            r#"[{"command":"export TOKEN=terminal-secret-marker"}]"#,
        )
        .unwrap();
        fs::write(dir.join("runs.jsonl"), "{\"id\":\"run1\"}\n").unwrap();
        fs::write(dir.join("mystery.txt"), "unknown").unwrap();
    }

    fn export_seed(base: &Path) -> (PathBuf, PathBuf) {
        let account = base.join("account");
        seed_account(&account);
        let archive = base.join("alice.falconbackup");
        export_account(&account, Some("alice"), &archive, false).unwrap();
        (account, archive)
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn base64_round_trip_and_strict_decode() {
        for data in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            assert_eq!(base64_decode(&base64_encode(data)).unwrap(), data);
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert!(base64_decode("Zm9v YmFy").is_err());
        assert!(base64_decode("Zm9vYmF").is_err());
        assert!(base64_decode("Zg=").is_err());
        assert!(base64_decode("Zh==").is_err(), "non-zero discarded bits");
        assert!(base64_decode("Zg==Zg==").is_err(), "padding mid-stream");
    }

    #[test]
    fn round_trip_into_throwaway_account() {
        let base = throwaway("round-trip");
        let (account, archive) = export_seed(&base);

        let text = fs::read_to_string(&archive).unwrap();
        assert!(!text.contains("terminal-secret-marker"));
        assert!(!text.contains("runs.jsonl\""), "no runs file entry");
        assert!(text.contains("terminal history"), "exclusions documented");

        let target = base.join("throwaway-account");
        let info = inspect_backup(&archive, &target).unwrap();
        assert_eq!(info.version, BACKUP_VERSION);
        assert_eq!(info.source_username.as_deref(), Some("alice"));
        assert_eq!(info.files.len(), 4);
        assert!(info.would_replace.is_empty());

        // Empty target needs no confirmation.
        let summary = restore_backup(&archive, &target, false).unwrap();
        assert_eq!(summary.file_count, 4);
        for rel in [
            "prefs.json",
            "vault.json",
            "conversations/chat1.json",
            "projects/demo/project.json",
        ] {
            assert_eq!(
                fs::read(target.join(rel)).unwrap(),
                fs::read(account.join(rel)).unwrap(),
                "{rel} restored byte for byte"
            );
        }
        assert!(!target.join("terminal-history.json").exists());
        assert!(!target.join("runs.jsonl").exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn export_skips_and_reports_unknown_files() {
        let base = throwaway("skipped");
        let account = base.join("account");
        seed_account(&account);
        fs::write(
            account.join("projects").join("demo").join("notes.txt"),
            "notes",
        )
        .unwrap();
        let summary =
            export_account(&account, Some("alice"), &base.join("a.falconbackup"), false).unwrap();
        assert!(summary.skipped.contains(&"mystery.txt".to_string()));
        assert!(summary
            .skipped
            .contains(&"projects/demo/notes.txt".to_string()));
        assert_eq!(
            summary.categories,
            vec!["prefs", "conversations", "projects", "vault"]
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn checksum_corruption_refused_and_target_untouched() {
        let base = throwaway("corrupt");
        let (_account, archive) = export_seed(&base);
        let mut parsed: Archive =
            serde_json::from_str(&fs::read_to_string(&archive).unwrap()).unwrap();
        // Flip one payload character, keeping valid base64, so the
        // per-file checksum is what catches it.
        let file = &mut parsed.files[0];
        let mut chars: Vec<char> = file.content_base64.chars().collect();
        chars[0] = if chars[0] == 'A' { 'B' } else { 'A' };
        file.content_base64 = chars.into_iter().collect();
        fs::write(&archive, serde_json::to_string_pretty(&parsed).unwrap()).unwrap();

        let target = base.join("target");
        seed_account(&target);
        let before = fs::read(target.join("prefs.json")).unwrap();
        let err = restore_backup(&archive, &target, true).unwrap_err();
        assert!(err.contains("checksum"), "{err}");
        assert_eq!(fs::read(target.join("prefs.json")).unwrap(), before);

        // Manifest tampering is caught even when payloads are fine.
        let (_account, archive) = export_seed(&base.join("second"));
        let mut parsed: Archive =
            serde_json::from_str(&fs::read_to_string(&archive).unwrap()).unwrap();
        parsed.created_unix += 1;
        fs::write(&archive, serde_json::to_string_pretty(&parsed).unwrap()).unwrap();
        let err = inspect_backup(&archive, &target).unwrap_err();
        assert!(err.contains("manifest"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn traversal_paths_refused() {
        let base = throwaway("traversal");
        for evil in [
            "../evil.json",
            "conversations/../../evil.json",
            "/tmp/evil.json",
            "conversations/..\\evil.json",
            "accounts.json",
            "terminal-history.json",
        ] {
            let bytes = b"{}".to_vec();
            let mut archive = Archive {
                format: BACKUP_FORMAT.to_string(),
                version: BACKUP_VERSION,
                app_version: "0.0.8".to_string(),
                created_unix: 1,
                source_username: Some("mallory".to_string()),
                categories: vec!["conversations".to_string()],
                files: vec![ArchiveFile {
                    path: evil.to_string(),
                    size_bytes: bytes.len() as u64,
                    sha256: sha256_hex(&bytes),
                    content_base64: base64_encode(&bytes),
                }],
                excluded: Vec::new(),
                manifest_sha256: String::new(),
            };
            archive.manifest_sha256 = manifest_hash(&archive);
            let path = base.join("evil.falconbackup");
            fs::write(&path, serde_json::to_string_pretty(&archive).unwrap()).unwrap();
            let target = base.join("target");
            let err = restore_backup(&path, &target, true).unwrap_err();
            assert!(err.contains("not allowed"), "{evil}: {err}");
            assert!(!base.join("evil.json").exists());
            assert!(!target.join("evil.json").exists());
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn unsupported_version_and_format_refused() {
        let base = throwaway("version");
        let (_account, archive) = export_seed(&base);
        let mut parsed: Archive =
            serde_json::from_str(&fs::read_to_string(&archive).unwrap()).unwrap();
        parsed.version = BACKUP_VERSION + 1;
        parsed.manifest_sha256 = manifest_hash(&parsed);
        fs::write(&archive, serde_json::to_string_pretty(&parsed).unwrap()).unwrap();
        let err = restore_backup(&archive, &base.join("target"), true).unwrap_err();
        assert!(err.contains("not supported"), "{err}");

        parsed.version = BACKUP_VERSION;
        parsed.format = "something-else".to_string();
        parsed.manifest_sha256 = manifest_hash(&parsed);
        fs::write(&archive, serde_json::to_string_pretty(&parsed).unwrap()).unwrap();
        let err = inspect_backup(&archive, &base.join("target")).unwrap_err();
        assert!(err.contains("not a FALCON account backup"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn overwrite_refused_without_confirmation_then_replaces() {
        let base = throwaway("overwrite");
        let (_account, archive) = export_seed(&base);
        let target = base.join("live-account");
        seed_account(&target);
        fs::write(target.join("prefs.json"), r#"{"last_model":"other"}"#).unwrap();
        fs::write(
            target.join("conversations").join("stale.json"),
            r#"{"id":"stale"}"#,
        )
        .unwrap();

        let info = inspect_backup(&archive, &target).unwrap();
        assert!(info.would_replace.contains(&"prefs".to_string()));
        assert!(info.would_replace.contains(&"vault".to_string()));

        let err = restore_backup(&archive, &target, false).unwrap_err();
        assert!(err.contains("Confirm overwrite"), "{err}");
        assert_eq!(
            fs::read_to_string(target.join("prefs.json")).unwrap(),
            r#"{"last_model":"other"}"#,
            "refused restore changed nothing"
        );
        assert!(target.join("conversations").join("stale.json").exists());

        restore_backup(&archive, &target, true).unwrap();
        assert!(fs::read_to_string(target.join("prefs.json"))
            .unwrap()
            .contains("qwen"));
        assert!(
            !target.join("conversations").join("stale.json").exists(),
            "category replaced wholesale"
        );
        assert!(target.join("conversations").join("chat1.json").exists());
        // No staging or rollback dirs are left behind.
        let leftovers: Vec<String> = fs::read_dir(&target)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.starts_with(".falcon-restore-"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn absent_category_leaves_target_data_alone() {
        let base = throwaway("absent");
        // Source has conversations only: no prefs, no vault.
        let source = base.join("source");
        fs::create_dir_all(source.join("conversations")).unwrap();
        fs::write(source.join("conversations").join("c.json"), "{}").unwrap();
        let archive = base.join("partial.falconbackup");
        let summary = export_account(&source, Some("alice"), &archive, false).unwrap();
        assert_eq!(summary.categories, vec!["conversations"]);

        let target = base.join("target");
        seed_account(&target);
        let vault_before = fs::read(target.join("vault.json")).unwrap();
        // Only conversations would be replaced, so confirmation is
        // still required for that category.
        assert!(restore_backup(&archive, &target, false).is_err());
        restore_backup(&archive, &target, true).unwrap();
        assert_eq!(fs::read(target.join("vault.json")).unwrap(), vault_before);
        assert!(target.join("prefs.json").exists());
        assert!(target.join("conversations").join("c.json").exists());
        assert!(!target.join("conversations").join("chat1.json").exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn export_refuses_existing_destination_and_account_dir() {
        let base = throwaway("export-guards");
        let account = base.join("account");
        seed_account(&account);
        let destination = base.join("a.falconbackup");
        export_account(&account, Some("alice"), &destination, false).unwrap();
        let err = export_account(&account, Some("alice"), &destination, false).unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        export_account(&account, Some("alice"), &destination, true).unwrap();

        let inside = account.join("conversations").join("backup.json");
        let err = export_account(&account, Some("alice"), &inside, false).unwrap_err();
        assert!(err.contains("outside the account"), "{err}");
        assert!(!inside.exists());

        // Restoring an archive that sits inside the target is
        // refused too: the swap must never delete its own source.
        let inside_archive = account.join("copy.falconbackup");
        fs::copy(&destination, &inside_archive).unwrap();
        let err = restore_backup(&inside_archive, &account, true).unwrap_err();
        assert!(err.contains("outside the account"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_account_file_refused_at_export() {
        let base = throwaway("symlink");
        let account = base.join("account");
        seed_account(&account);
        let outside = base.join("outside.json");
        fs::write(&outside, "{}").unwrap();
        fs::remove_file(account.join("prefs.json")).unwrap();
        std::os::unix::fs::symlink(&outside, account.join("prefs.json")).unwrap();
        let err = export_account(&account, Some("alice"), &base.join("a.falconbackup"), false)
            .unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }
}
