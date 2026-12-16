//! The model registry: which model files FALCON knows about.
//! Persisted as TOML under the FALCON data dir. It stores metadata
//! only (name, path, format, the pull source when known, and an
//! optional vision projector path) - never model weights, never
//! state: a loaded model is not loaded anymore after a restart,
//! so state is runtime-only and comes back as Registered.
//!
//! A vision model is a pair: the language model GGUF plus an
//! mmproj projector GGUF (CLIP architecture). The projector is
//! not a loadable model, so it never gets its own record. It
//! hangs off the language model's record as `projector_path`,
//! is excluded from discovery and from `register`, and is
//! removed together with its model. Registry files written
//! before pairs existed have no projector field and load as
//! text-only models, unchanged.
//!
//! Several processes share the file (the CLI registers and
//! removes models while a server is running), so saves are
//! guarded: an advisory lock file serializes writers, the
//! write itself is atomic (unique temp file, fsync, rename,
//! fsync of the directory), and a registry that was loaded
//! from disk merges on save. The merge applies only this
//! copy's changes (added, changed, or removed records,
//! compared with the copy as loaded) onto the current file,
//! so a model another process registered in the meantime is
//! not lost, and one it removed is not brought back. Two
//! processes changing the same record still resolve as
//! last-writer-wins for that record.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use falcon_backends::ModelFormat;
use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::formats::identify;

/// Where the registry file lives inside a data dir:
/// `<data dir>/registry.toml`. Callers with a config in hand
/// pass `falcon_core::config::resolve_data_dir(Some(&config.data_dir))`
/// so an explicit `--config` file decides the location.
pub fn registry_path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("registry.toml")
}

/// The registry path when no config is in hand, through the
/// one resolution path (env var, then the default config
/// file's `data_dir`, then the built-in default). Before
/// v0.0.6 this hardcoded the built-in default, so a custom
/// `data_dir` moved run history but not the registry.
pub fn default_registry_path() -> PathBuf {
    registry_path_in(&falcon_core::config::resolved_data_dir())
}

/// Where a pulled file came from, recorded at pull time so a
/// later user-triggered update check knows what to compare
/// against. `revision`, `etag` and `sha256` are whatever the
/// server sent or the pull computed; each is `None` when it
/// was not available, never invented after the fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullSource {
    /// `owner/repo` on Hugging Face.
    pub repo: String,
    /// File name inside the repo.
    pub file: String,
    /// Revision that was resolved, when recorded. Older pulls
    /// recorded only repo and file, so this is often `None`
    /// for them even though `main` was what resolved.
    pub revision: Option<String>,
    pub etag: Option<String>,
    /// Lowercase hex SHA-256 of the whole file, when the
    /// server sent one or the pull computed it.
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
}

impl PullSource {
    /// The legacy one-string form, `owner/repo/file.gguf`,
    /// still written to the registry so older readers and
    /// `falcon check-updates` keep working unchanged.
    pub fn spec(&self) -> String {
        format!("{}/{}", self.repo, self.file)
    }

    /// Parse the legacy one-string form. Revision, etag and
    /// checksum were not recorded then and stay `None`: that
    /// is the honest backfill for an old entry, not a guess.
    pub fn from_legacy_spec(spec: &str) -> Option<Self> {
        let (repo, file) = crate::pull::parse_pull_spec(spec, None).ok()?;
        Some(Self {
            repo,
            file,
            revision: None,
            etag: None,
            sha256: None,
            size_bytes: None,
        })
    }
}

/// How a model file got here. `Unknown` is the backfill for
/// entries written before origins were recorded and for
/// hand-placed files found by discovery: update checks must
/// say unknown for them, never guess a repo. `LocalImport`
/// is a file the user registered from disk on purpose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModelOrigin {
    Unknown,
    LocalImport,
    Pull { source: PullSource },
}

impl ModelOrigin {
    pub fn pull_source(&self) -> Option<&PullSource> {
        match self {
            ModelOrigin::Pull { source } => Some(source),
            _ => None,
        }
    }

    /// Stable string for payloads and the registry file:
    /// `unknown`, `local` or `pull`.
    pub fn kind_str(&self) -> &'static str {
        match self {
            ModelOrigin::Unknown => "unknown",
            ModelOrigin::LocalImport => "local",
            ModelOrigin::Pull { .. } => "pull",
        }
    }
}

/// One persisted registry entry: metadata only. The origin is
/// stored as flat optional fields next to the legacy `source`
/// string, so the file stays hand-readable and hand-editable
/// and older readers simply ignore fields they do not know.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRecord {
    name: String,
    path: PathBuf,
    format: String,
    /// Where `falcon pull` got the file: `owner/repo/file.gguf`.
    /// Absent in registry files written before v0.0.3 and for
    /// local files, so it defaults to `None` on load and is not
    /// written back when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    /// `unknown`, `local` or `pull`. Absent in older files:
    /// load backfills it from `source` (a parseable spec is a
    /// pull with unrecorded revision and checksum; no source
    /// at all is unknown) and the next save writes it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_etag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_size_bytes: Option<u64>,
    /// Vision projector (mmproj) paired with this model, when
    /// it is one half of a vision pair. Absent in registry
    /// files written before pairs existed and for text-only
    /// models, so it defaults to `None` on load and is not
    /// written back when there is no projector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_path: Option<PathBuf>,
    /// Projector pull source, same shape as the model fields
    /// above. A pair pulled together records both halves; a
    /// projector attached from disk is `local`; one recorded
    /// before origins existed backfills as unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_etag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projector_source_size_bytes: Option<u64>,
}

/// Build an origin from the stored flat fields, backfilling
/// older files as described on `StoredRecord::origin`.
#[allow(clippy::too_many_arguments)]
fn origin_from_stored(
    origin: Option<&str>,
    legacy_source: Option<&str>,
    repo: Option<String>,
    file: Option<String>,
    revision: Option<String>,
    etag: Option<String>,
    sha256: Option<String>,
    size_bytes: Option<u64>,
) -> ModelOrigin {
    match origin {
        Some("local") => return ModelOrigin::LocalImport,
        Some("unknown") => return ModelOrigin::Unknown,
        _ => {}
    }
    if let (Some(repo), Some(file)) = (repo, file) {
        return ModelOrigin::Pull {
            source: PullSource {
                repo,
                file,
                revision,
                etag,
                sha256,
                size_bytes,
            },
        };
    }
    if let Some(source) = legacy_source.and_then(PullSource::from_legacy_spec) {
        return ModelOrigin::Pull { source };
    }
    ModelOrigin::Unknown
}

/// Render one record in stored form. The origin is always
/// written, including `unknown`: that is the explicit
/// backfill, so a reader can tell "recorded as unknown" from
/// a file too old to say. The legacy `source` string is
/// written for pulls, and kept as-is otherwise.
fn stored_record(r: &RegisteredModel) -> StoredRecord {
    let pull = r.origin.pull_source();
    let projector_pull = r.projector_origin.as_ref().and_then(|o| o.pull_source());
    StoredRecord {
        name: r.name.clone(),
        path: r.path.clone(),
        format: r.format.to_string(),
        source: pull.map(|s| s.spec()).or_else(|| r.source.clone()),
        origin: Some(r.origin.kind_str().to_string()),
        source_repo: pull.map(|s| s.repo.clone()),
        source_file: pull.map(|s| s.file.clone()),
        source_revision: pull.and_then(|s| s.revision.clone()),
        source_etag: pull.and_then(|s| s.etag.clone()),
        source_sha256: pull.and_then(|s| s.sha256.clone()),
        source_size_bytes: pull.and_then(|s| s.size_bytes),
        projector_path: r.projector_path.clone(),
        projector_source: projector_pull
            .map(|s| s.spec())
            .or_else(|| r.projector_source.clone()),
        projector_origin: r
            .projector_origin
            .as_ref()
            .map(|o| o.kind_str().to_string()),
        projector_source_repo: projector_pull.map(|s| s.repo.clone()),
        projector_source_file: projector_pull.map(|s| s.file.clone()),
        projector_source_revision: projector_pull.and_then(|s| s.revision.clone()),
        projector_source_etag: projector_pull.and_then(|s| s.etag.clone()),
        projector_source_sha256: projector_pull.and_then(|s| s.sha256.clone()),
        projector_source_size_bytes: projector_pull.and_then(|s| s.size_bytes),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRegistry {
    #[serde(default)]
    models: Vec<StoredRecord>,
}

/// The in-memory registry. Records are keyed by name (the file
/// stem); two files with the same stem cannot both be registered.
#[derive(Debug, Default)]
pub struct ModelRegistry {
    records: BTreeMap<String, RegisteredModel>,
    /// The records as loaded from disk, and from where. `save`
    /// diffs against this to merge instead of overwriting; a
    /// registry built from scratch has no baseline and merges
    /// as pure additions. See the module docs.
    base: Option<(PathBuf, BTreeMap<String, RegisteredModel>)>,
}

/// A model the registry knows about. State lives in the manager,
/// not here. Every record is a loadable language model; a vision
/// projector only ever appears as `projector_path` on one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredModel {
    pub name: String,
    pub path: PathBuf,
    pub format: ModelFormat,
    /// Pull source (`owner/repo/file.gguf`) when the model came
    /// from `falcon pull`; `None` for local files and for models
    /// pulled before the source was recorded. Kept in sync with
    /// `origin` for older readers; new code reads `origin`.
    pub source: Option<String>,
    /// How the model file got here, with the full pull source
    /// when it was pulled. `Unknown` for hand-placed files and
    /// entries from before origins were recorded.
    pub origin: ModelOrigin,
    /// Vision projector (mmproj GGUF) paired with this model.
    /// `None` for text-only models. The path is kept even when
    /// the file is temporarily missing (an unmounted drive must
    /// not silently unpair a model); callers that need the file
    /// check `projector_exists` and say so plainly.
    pub projector_path: Option<PathBuf>,
    /// Projector pull source in legacy one-string form, kept
    /// in sync with `projector_origin`.
    pub projector_source: Option<String>,
    /// How the projector file got here. `None` exactly when
    /// there is no projector; a paired projector whose origin
    /// was never recorded is `Some(Unknown)`, not `None`, so
    /// update checks can say unknown instead of staying silent.
    pub projector_origin: Option<ModelOrigin>,
}

impl RegisteredModel {
    /// True when this model carries a vision projector.
    pub fn is_vision_pair(&self) -> bool {
        self.projector_path.is_some()
    }

    /// True when a projector is paired and its file is present.
    pub fn projector_exists(&self) -> bool {
        self.projector_path.as_ref().is_some_and(|p| p.exists())
    }

    /// Projector file size in bytes; 0 with no projector or a
    /// missing projector file.
    pub fn projector_size_bytes(&self) -> u64 {
        self.projector_path
            .as_ref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0)
    }

    /// Model plus projector file sizes: what the pair costs on
    /// disk and, roughly, resident once loaded. This is the
    /// figure size accounting and the memory estimator must
    /// price; pricing the language model alone undercounts a
    /// vision pair by the whole projector.
    pub fn pair_size_bytes(&self) -> u64 {
        let model = fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        model.saturating_add(self.projector_size_bytes())
    }
}

/// True when a file is a vision projector rather than a loadable
/// language model. Two signals, either is enough: the GGUF
/// header says `general.architecture = "clip"` (what every
/// mmproj file carries), or the file name contains `mmproj`
/// (the naming every publisher uses, and the only signal left
/// when the header cannot be read). A projector must never be
/// registered, discovered, or loaded as a model on its own.
pub fn is_projector_file(path: &Path) -> bool {
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if stem.to_ascii_lowercase().contains("mmproj") {
            return true;
        }
    }
    matches!(
        crate::gguf::read_gguf_header(path),
        Ok(info) if info.architecture.as_deref() == Some("clip")
    )
}

// Cross-process write safety. The same small lock + atomic
// write pair is repeated in the API key store, the MCP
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
    fn acquire(path: &Path) -> Result<Self> {
        Self::acquire_with(path, LOCK_TIMEOUT, LOCK_STALE_AFTER)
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
/// directory so the rename itself survives a crash.
fn atomic_write(path: &Path, text: &str) -> Result<()> {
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

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scan a directory for `*.gguf` files and add every new one
    /// as a registered record. Files already registered are left
    /// alone. Vision projectors are skipped: they are not
    /// loadable models, and discovery never guesses which model
    /// a projector belongs to. Pairing is explicit, through
    /// `register_pair` or `attach_projector`. Returns the names
    /// that were added.
    pub fn discover(&mut self, dir: &Path) -> Result<Vec<String>> {
        let mut added = Vec::new();
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(added),
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(dir.to_path_buf()),
                    source: e,
                });
            }
        };
        for entry in entries {
            let entry = entry.map_err(|e| FalconError::Io {
                path: Some(dir.to_path_buf()),
                source: e,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            let name = match path.file_stem().and_then(|s| s.to_str()) {
                Some(name) => name.to_string(),
                None => continue,
            };
            if self.records.contains_key(&name) {
                continue;
            }
            // A projector is half of a vision pair, never a
            // loadable model. One already attached to a record
            // is skipped even if its name and header hide it.
            if is_projector_file(&path)
                || self
                    .records
                    .values()
                    .any(|r| r.projector_path.as_deref() == Some(path.as_path()))
            {
                tracing::debug!(
                    "skipping vision projector '{}': not a loadable model",
                    path.display()
                );
                continue;
            }
            // One bad file must not break discovery of the rest.
            // It stays undiscovered and gets named in the log.
            let format = match identify(&path) {
                Ok(format) => format,
                Err(e) => {
                    tracing::warn!("skipping '{}': {e}", path.display());
                    continue;
                }
            };
            self.records.insert(
                name.clone(),
                RegisteredModel {
                    name: name.clone(),
                    path,
                    format,
                    source: None,
                    // Hand-placed file: origin unknown until the
                    // user says otherwise. Discovery never
                    // guesses a repo from a file name.
                    origin: ModelOrigin::Unknown,
                    projector_path: None,
                    projector_source: None,
                    projector_origin: None,
                },
            );
            added.push(name);
        }
        added.sort();
        Ok(added)
    }

    /// Register one model file. The name is the file stem; a second
    /// registration of the same name is an error. A vision
    /// projector is refused: it is not loadable on its own and
    /// belongs on its language model's record.
    pub fn register(&mut self, path: &Path) -> Result<String> {
        let format = identify(path)?;
        if is_projector_file(path) {
            return Err(FalconError::Internal(format!(
                "'{}' is a vision projector (mmproj), not a loadable model; \
                 register it together with its language model as a pair",
                path.display()
            )));
        }
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                FalconError::Internal(format!("file '{}' has no usable name", path.display()))
            })?
            .to_string();
        if self.records.contains_key(&name) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is already registered"
            )));
        }
        self.records.insert(
            name.clone(),
            RegisteredModel {
                name: name.clone(),
                path: path.to_path_buf(),
                format,
                source: None,
                // Explicit registration of a file on disk is a
                // local import until a pull records otherwise.
                // The pull flow registers, then immediately
                // records the pull source over this.
                origin: ModelOrigin::LocalImport,
                projector_path: None,
                projector_source: None,
                projector_origin: None,
            },
        );
        Ok(name)
    }

    /// Register a vision pair: a language model plus its mmproj
    /// projector, as one record named after the language model.
    /// Both files are validated before anything is recorded, so
    /// a bad projector never leaves a half-registered pair.
    pub fn register_pair(&mut self, model: &Path, projector: &Path) -> Result<String> {
        self.validate_projector(model, projector, None)?;
        let name = self.register(model)?;
        // Cannot fail: the record was just inserted and the
        // projector was validated above.
        let record = self.records.get_mut(&name).expect("record just inserted");
        record.projector_path = Some(projector.to_path_buf());
        record.projector_origin = Some(ModelOrigin::LocalImport);
        Ok(name)
    }

    /// Attach a vision projector to an already registered model,
    /// replacing any projector it had. The old projector file is
    /// left on disk; only the pairing changes.
    pub fn attach_projector(&mut self, name: &str, projector: &Path) -> Result<()> {
        let model = self
            .records
            .get(name)
            .ok_or_else(|| {
                FalconError::Internal(format!("unknown model '{name}': cannot attach a projector"))
            })?
            .path
            .clone();
        self.validate_projector(&model, projector, Some(name))?;
        let record = self.records.get_mut(name).expect("record checked above");
        // Re-attaching the same projector keeps its recorded
        // origin; a different file starts as a local import
        // until a pull records its source.
        if record.projector_path.as_deref() != Some(projector) {
            record.projector_source = None;
            record.projector_origin = Some(ModelOrigin::LocalImport);
        }
        record.projector_path = Some(projector.to_path_buf());
        Ok(())
    }

    /// Drop a model's projector pairing, returning the projector
    /// path. The file itself is not deleted. `None` when the
    /// model is unknown or had no projector.
    pub fn detach_projector(&mut self, name: &str) -> Option<PathBuf> {
        let record = self.records.get_mut(name)?;
        record.projector_source = None;
        record.projector_origin = None;
        record.projector_path.take()
    }

    /// Pair validation, shared by `register_pair` and
    /// `attach_projector`. `owner` is the record the projector
    /// would belong to, when it already exists, so re-attaching
    /// the same projector to its own model is allowed while
    /// stealing another model's projector is not.
    fn validate_projector(
        &self,
        model: &Path,
        projector: &Path,
        owner: Option<&str>,
    ) -> Result<()> {
        // The projector must be a real GGUF file, present now:
        // pairing with a missing file is a typo, not a pair.
        identify(projector)?;
        if projector == model {
            return Err(FalconError::Internal(format!(
                "model '{}' cannot be its own vision projector",
                model.display()
            )));
        }
        if is_projector_file(model) {
            return Err(FalconError::Internal(format!(
                "'{}' is itself a vision projector (mmproj); \
                 a pair needs a language model plus its projector",
                model.display()
            )));
        }
        if !is_projector_file(projector) {
            return Err(FalconError::Internal(format!(
                "'{}' does not look like a vision projector: expected an \
                 mmproj GGUF (CLIP architecture), not a language model",
                projector.display()
            )));
        }
        for record in self.records.values() {
            if record.path == projector {
                return Err(FalconError::Internal(format!(
                    "projector '{}' is already registered as model '{}'",
                    projector.display(),
                    record.name
                )));
            }
            if record.projector_path.as_deref() == Some(projector)
                && Some(record.name.as_str()) != owner
            {
                return Err(FalconError::Internal(format!(
                    "projector '{}' already belongs to model '{}'",
                    projector.display(),
                    record.name
                )));
            }
        }
        Ok(())
    }

    /// Record where a model was pulled from, so update checks
    /// know what to compare against. Works on a record that
    /// already exists (a re-pull with `--force`); an unknown name
    /// is an error.
    pub fn set_source(&mut self, name: &str, source: &str) -> Result<()> {
        let record = self.records.get_mut(name).ok_or_else(|| {
            FalconError::Internal(format!("unknown model '{name}': cannot record its source"))
        })?;
        record.source = Some(source.to_string());
        // Keep the structured origin in sync: a parseable spec
        // is a pull with unrecorded revision and checksum; an
        // unparseable string is kept for older readers but the
        // origin stays honestly unknown.
        record.origin = match PullSource::from_legacy_spec(source) {
            Some(parsed) => ModelOrigin::Pull { source: parsed },
            None => ModelOrigin::Unknown,
        };
        Ok(())
    }

    /// Record the full pull source of a model: repo, file,
    /// revision, etag and checksum as far as they are known.
    /// Also writes the legacy `source` string, so older
    /// readers see the same pull.
    pub fn set_pull_source(&mut self, name: &str, source: PullSource) -> Result<()> {
        let record = self.records.get_mut(name).ok_or_else(|| {
            FalconError::Internal(format!("unknown model '{name}': cannot record its source"))
        })?;
        record.source = Some(source.spec());
        record.origin = ModelOrigin::Pull { source };
        Ok(())
    }

    /// Record the full pull source of a model's projector.
    /// The model must already carry a projector; recording a
    /// source for a projector that is not paired is an error,
    /// not a silent half-pair.
    pub fn set_projector_pull_source(&mut self, name: &str, source: PullSource) -> Result<()> {
        let record = self.records.get_mut(name).ok_or_else(|| {
            FalconError::Internal(format!(
                "unknown model '{name}': cannot record its projector source"
            ))
        })?;
        if record.projector_path.is_none() {
            return Err(FalconError::Internal(format!(
                "model '{name}' has no vision projector: cannot record a projector source"
            )));
        }
        record.projector_source = Some(source.spec());
        record.projector_origin = Some(ModelOrigin::Pull { source });
        Ok(())
    }

    /// Mark a model (and its projector, when paired) as a
    /// local import: the user registered files from disk on
    /// purpose, so update checks skip them instead of calling
    /// their origin unknown.
    pub fn mark_local_import(&mut self, name: &str) -> Result<()> {
        let record = self.records.get_mut(name).ok_or_else(|| {
            FalconError::Internal(format!("unknown model '{name}': cannot mark its origin"))
        })?;
        record.source = None;
        record.origin = ModelOrigin::LocalImport;
        if record.projector_path.is_some() {
            record.projector_source = None;
            record.projector_origin = Some(ModelOrigin::LocalImport);
        }
        Ok(())
    }

    /// Every record, by name. Every record is loadable;
    /// projectors never appear here on their own.
    pub fn all(&self) -> impl Iterator<Item = &RegisteredModel> {
        self.records.values()
    }

    /// Only the records that carry a vision projector.
    pub fn vision_pairs(&self) -> impl Iterator<Item = &RegisteredModel> {
        self.records.values().filter(|r| r.is_vision_pair())
    }

    /// Remove a record by name. Returns it, or `None`.
    pub fn unregister(&mut self, name: &str) -> Option<RegisteredModel> {
        self.records.remove(name)
    }

    pub fn get(&self, name: &str) -> Option<&RegisteredModel> {
        self.records.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.records.contains_key(name)
    }

    pub fn names(&self) -> Vec<String> {
        self.records.keys().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Write the registry to disk, merging with whatever is
    /// there now (see the module docs). Creates the parent
    /// directory when needed. State is not written. A corrupt
    /// file on disk is an error rather than something to
    /// silently overwrite: move it aside to start over.
    pub fn save(&self, path: &Path) -> Result<()> {
        let _lock = FileLock::acquire(path)?;
        self.save_locked(path)
    }

    /// `save` with the lock already held, for `update`.
    fn save_locked(&self, path: &Path) -> Result<()> {
        // Start from the file as it is now, then apply only
        // this copy's changes against its loaded baseline.
        // Records this copy never touched keep the on-disk
        // version, whoever wrote it last.
        let mut merged = Self::load(path)?.records;
        let empty = BTreeMap::new();
        let base = match &self.base {
            Some((base_path, base)) if base_path == path => base,
            _ => &empty,
        };
        for name in base.keys() {
            if !self.records.contains_key(name) {
                merged.remove(name);
            }
        }
        for (name, record) in &self.records {
            if base.get(name) == Some(record) {
                continue;
            }
            // Deleted by another writer since we loaded: the
            // deletion wins over our edit, so a removed model
            // is never brought back by a stale copy.
            if base.contains_key(name) && !merged.contains_key(name) {
                continue;
            }
            merged.insert(name.clone(), record.clone());
        }
        let stored = StoredRegistry {
            models: merged.values().map(stored_record).collect(),
        };
        let text = toml::to_string_pretty(&stored)
            .map_err(|e| FalconError::Internal(format!("failed to render registry TOML: {e}")))?;
        atomic_write(path, &text)
    }

    /// Load, change, and save as one locked step: the closure
    /// sees the file as it is now, and no other writer can
    /// slip in between. Prefer this over a separate `load`
    /// plus `save` for new callers. The closure must not call
    /// `save` or `update` itself; the lock is already held
    /// and it would wait for itself.
    pub fn update<T>(path: &Path, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let _lock = FileLock::acquire(path)?;
        let mut registry = Self::load(path)?;
        let out = change(&mut registry)?;
        registry.save_locked(path)?;
        Ok(out)
    }

    /// Read the registry back. A missing file means an empty
    /// registry, not an error. Entries whose file is gone are
    /// skipped; entries with an unknown format are an error.
    /// An entry that is itself a vision projector (registered
    /// as a model before pairs existed) is skipped with a
    /// warning, so it leaves the loadable list instead of
    /// failing every load attempt later. A projector path is
    /// kept even when its file is missing; only a projector
    /// claimed by two entries is dropped from the later one.
    /// The loaded records are kept as the merge baseline for
    /// `save`.
    pub fn load(path: &Path) -> Result<Self> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut registry = Self::new();
                registry.base = Some((path.to_path_buf(), BTreeMap::new()));
                return Ok(registry);
            }
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(path.to_path_buf()),
                    source: e,
                });
            }
        };
        let stored: StoredRegistry = toml::from_str(&text).map_err(|e| {
            FalconError::Internal(format!(
                "failed to parse registry '{}': {e}",
                path.display()
            ))
        })?;
        let mut registry = Self::new();
        for record in stored.models {
            if !record.path.exists() {
                continue;
            }
            let format = match record.format.as_str() {
                "gguf" => ModelFormat::Gguf,
                other => {
                    return Err(FalconError::Internal(format!(
                        "registry '{}' has unknown format '{other}' for model '{}'",
                        path.display(),
                        record.name
                    )));
                }
            };
            if is_projector_file(&record.path) {
                tracing::warn!(
                    "registry '{}': '{}' is a vision projector, not a loadable \
                     model; skipping it (pair it with its language model instead)",
                    path.display(),
                    record.name
                );
                continue;
            }
            // One projector, one owner. A hand-edited or merged
            // file claiming it twice keeps the first pairing;
            // the later model stays registered as text-only.
            let mut projector_path = record.projector_path;
            if let Some(projector) = &projector_path {
                let claimed = projector == &record.path
                    || registry.records.values().any(|r| {
                        &r.path == projector || r.projector_path.as_ref() == Some(projector)
                    });
                if claimed {
                    tracing::warn!(
                        "registry '{}': projector '{}' for model '{}' is \
                         already claimed; keeping '{}' as text-only",
                        path.display(),
                        projector.display(),
                        record.name,
                        record.name
                    );
                    projector_path = None;
                }
            }
            let origin = origin_from_stored(
                record.origin.as_deref(),
                record.source.as_deref(),
                record.source_repo,
                record.source_file,
                record.source_revision,
                record.source_etag,
                record.source_sha256,
                record.source_size_bytes,
            );
            // No projector, no projector origin. A paired
            // projector from an older file backfills as
            // unknown through the same helper.
            let projector_origin = projector_path.as_ref().map(|_| {
                origin_from_stored(
                    record.projector_origin.as_deref(),
                    record.projector_source.as_deref(),
                    record.projector_source_repo.clone(),
                    record.projector_source_file.clone(),
                    record.projector_source_revision.clone(),
                    record.projector_source_etag.clone(),
                    record.projector_source_sha256.clone(),
                    record.projector_source_size_bytes,
                )
            });
            registry.records.insert(
                record.name.clone(),
                RegisteredModel {
                    name: record.name,
                    path: record.path,
                    format,
                    source: record.source,
                    origin,
                    projector_source: if projector_path.is_some() {
                        record.projector_source
                    } else {
                        None
                    },
                    projector_path,
                    projector_origin,
                },
            );
        }
        registry.base = Some((path.to_path_buf(), registry.records.clone()));
        Ok(registry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn gguf_file(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        path
    }

    #[test]
    fn registry_path_honors_a_custom_data_dir() {
        let dir = tempfile::tempdir().unwrap();
        // A config with a custom data_dir resolves the
        // registry inside it, not under the built-in default.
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
        assert_eq!(registry_path_in(&resolved), expected.join("registry.toml"));
        assert_eq!(
            registry_path_in(dir.path()),
            dir.path().join("registry.toml")
        );
        // The no-config helper is the same file name under
        // whatever the one resolution path returns.
        assert_eq!(
            default_registry_path(),
            registry_path_in(&falcon_core::config::resolved_data_dir())
        );
    }

    #[test]
    fn discover_finds_gguf_files_only() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "one.gguf");
        gguf_file(dir.path(), "two.gguf");
        fs::write(dir.path().join("notes.txt"), "not a model").unwrap();
        let mut registry = ModelRegistry::new();
        let added = registry.discover(dir.path()).unwrap();
        assert_eq!(added, vec!["one".to_string(), "two".to_string()]);
        assert_eq!(registry.len(), 2);
        // Discovering again adds nothing.
        assert!(registry.discover(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn discover_on_a_missing_dir_is_empty_not_an_error() {
        let mut registry = ModelRegistry::new();
        let added = registry.discover(Path::new("/no/such/dir")).unwrap();
        assert!(added.is_empty());
    }

    #[test]
    fn duplicate_registration_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        assert_eq!(registry.register(&path).unwrap(), "one");
        assert!(registry.register(&path).is_err());
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn registering_a_non_model_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plain.txt");
        fs::write(&path, "hello").unwrap();
        let mut registry = ModelRegistry::new();
        assert!(registry.register(&path).is_err());
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains("one"));
        assert!(!text.contains("GGUF"));
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains("one"));
    }

    #[test]
    fn source_round_trips_through_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        registry.set_source("one", "owner/repo/one.gguf").unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(
            text.contains(r#"source = "owner/repo/one.gguf""#),
            "registry file:\n{text}"
        );
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(
            loaded.get("one").unwrap().source.as_deref(),
            Some("owner/repo/one.gguf")
        );
    }

    #[test]
    fn old_registry_without_source_still_loads() {
        // The pre-v0.0.3 format: name, path, format, no source.
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(
            &file,
            format!(
                "[[models]]\nname = \"one\"\npath = \"{}\"\nformat = \"gguf\"\n",
                path.display()
            ),
        )
        .unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.get("one").unwrap().source, None);
        // The origin backfills as unknown, explicitly: saving
        // writes `origin = "unknown"` and invents no repo.
        assert_eq!(loaded.get("one").unwrap().origin, ModelOrigin::Unknown);
        loaded.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains(r#"origin = "unknown""#), "registry:\n{text}");
        assert!(!text.contains("source_repo"), "registry:\n{text}");
        assert!(!text.contains("source ="), "registry:\n{text}");
        let reloaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(reloaded.get("one").unwrap().origin, ModelOrigin::Unknown);
    }

    #[test]
    fn legacy_source_backfills_as_pull_with_unknown_details() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(
            &file,
            format!(
                "[[models]]\nname = \"one\"\npath = \"{}\"\nformat = \"gguf\"\nsource = \"owner/repo/one.gguf\"\n",
                path.display()
            ),
        )
        .unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        let origin = &loaded.get("one").unwrap().origin;
        let source = origin.pull_source().expect("legacy pull origin");
        assert_eq!(source.repo, "owner/repo");
        assert_eq!(source.file, "one.gguf");
        // Not recorded then, not invented now.
        assert_eq!(source.revision, None);
        assert_eq!(source.etag, None);
        assert_eq!(source.sha256, None);
    }

    #[test]
    fn full_pull_source_round_trips_for_model_and_projector() {
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_file(dir.path(), "vision-1b.gguf");
        let projector = gguf_file(dir.path(), "mmproj-vision-1b.gguf");
        let mut registry = ModelRegistry::new();
        registry.register_pair(&model, &projector).unwrap();
        let model_source = PullSource {
            repo: "owner/vision".to_string(),
            file: "vision-1b.gguf".to_string(),
            revision: Some("v2".to_string()),
            etag: Some("\"etag1\"".to_string()),
            sha256: Some("a".repeat(64)),
            size_bytes: Some(1234),
        };
        let projector_source = PullSource {
            repo: "owner/vision".to_string(),
            file: "mmproj-vision-1b.gguf".to_string(),
            revision: Some("v2".to_string()),
            etag: None,
            sha256: Some("b".repeat(64)),
            size_bytes: Some(56),
        };
        registry
            .set_pull_source("vision-1b", model_source.clone())
            .unwrap();
        registry
            .set_projector_pull_source("vision-1b", projector_source.clone())
            .unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        // Legacy strings ride along for older readers.
        assert!(
            text.contains(r#"source = "owner/vision/vision-1b.gguf""#),
            "{text}"
        );
        assert!(
            text.contains(r#"projector_source = "owner/vision/mmproj-vision-1b.gguf""#),
            "{text}"
        );
        assert!(text.contains(r#"source_revision = "v2""#), "{text}");
        let loaded = ModelRegistry::load(&file).unwrap();
        let record = loaded.get("vision-1b").unwrap();
        assert_eq!(record.origin.pull_source(), Some(&model_source));
        assert_eq!(
            record
                .projector_origin
                .as_ref()
                .and_then(|o| o.pull_source()),
            Some(&projector_source)
        );
        // Detach clears the projector origin with the pairing.
        let mut loaded = loaded;
        loaded.detach_projector("vision-1b");
        assert_eq!(loaded.get("vision-1b").unwrap().projector_origin, None);
        assert_eq!(loaded.get("vision-1b").unwrap().projector_source, None);
    }

    #[test]
    fn discovered_is_unknown_and_registered_is_local() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "found.gguf");
        let mut registry = ModelRegistry::new();
        registry.discover(dir.path()).unwrap();
        assert_eq!(registry.get("found").unwrap().origin, ModelOrigin::Unknown);
        let other = gguf_file(dir.path(), "picked.gguf");
        registry.register(&other).unwrap();
        assert_eq!(
            registry.get("picked").unwrap().origin,
            ModelOrigin::LocalImport
        );
    }

    #[test]
    fn set_source_on_an_unknown_model_is_an_error() {
        let mut registry = ModelRegistry::new();
        assert!(registry.set_source("nope", "owner/repo/nope.gguf").is_err());
    }

    #[test]
    fn load_missing_file_is_an_empty_registry() {
        let loaded = ModelRegistry::load(Path::new("/no/such/registry.toml")).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn stale_copies_merge_instead_of_overwriting() {
        // Two processes load the same file, then save in turn.
        // The second save must keep the first process's new
        // model, and must not bring back a model the first
        // process removed.
        let dir = tempfile::tempdir().unwrap();
        let one = gguf_file(dir.path(), "one.gguf");
        let two = gguf_file(dir.path(), "two.gguf");
        let three = gguf_file(dir.path(), "three.gguf");
        let file = dir.path().join("registry.toml");
        let mut seed = ModelRegistry::new();
        seed.register(&one).unwrap();
        seed.save(&file).unwrap();

        let mut first = ModelRegistry::load(&file).unwrap();
        let mut second = ModelRegistry::load(&file).unwrap();
        // First process: drop "one", add "two".
        first.unregister("one");
        first.register(&two).unwrap();
        first.save(&file).unwrap();
        // Second process, still holding the old copy: add
        // "three" only. Its save must not lose "two" or
        // resurrect "one".
        second.register(&three).unwrap();
        second.save(&file).unwrap();

        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.names(), vec!["three".to_string(), "two".to_string()]);
    }

    #[test]
    fn concurrent_updates_lose_nothing() {
        // Threads standing in for processes: each registers
        // its own models through the locked update path.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("registry.toml");
        let mut paths = Vec::new();
        for n in 0..4 {
            for i in 0..5 {
                paths.push(gguf_file(dir.path(), &format!("m{n}-{i}.gguf")));
            }
        }
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for n in 0..4 {
            let file = file.clone();
            let barrier = barrier.clone();
            let mine: Vec<PathBuf> = paths[n * 5..(n + 1) * 5].to_vec();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for path in &mine {
                    ModelRegistry::update(&file, |registry| registry.register(path)).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(ModelRegistry::load(&file).unwrap().len(), 20);
        // No temp or lock files are left behind.
        let leftovers: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-") || name.ends_with(".lock"))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    }

    #[test]
    fn save_refuses_to_overwrite_a_corrupt_registry() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(&file, "this is [not toml").unwrap();
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        assert!(registry.save(&file).is_err());
        // The corrupt file is untouched for manual recovery.
        assert_eq!(fs::read_to_string(&file).unwrap(), "this is [not toml");
    }

    #[test]
    fn load_skips_entries_whose_file_is_gone() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let mut registry = ModelRegistry::new();
        registry.register(&path).unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        fs::remove_file(&path).unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert!(loaded.is_empty());
    }

    fn sized_gguf(dir: &Path, name: &str, bytes: usize) -> PathBuf {
        let path = dir.join(name);
        let mut data = b"GGUF".to_vec();
        data.resize(bytes, 0);
        fs::write(&path, data).unwrap();
        path
    }

    #[test]
    fn pair_registers_as_one_record_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let model = sized_gguf(dir.path(), "vision-1b.gguf", 100);
        let projector = sized_gguf(dir.path(), "mmproj-vision-1b.gguf", 40);
        let mut registry = ModelRegistry::new();
        assert_eq!(
            registry.register_pair(&model, &projector).unwrap(),
            "vision-1b"
        );
        // One loadable record; the projector has none of its own.
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.names(), vec!["vision-1b".to_string()]);
        let record = registry.get("vision-1b").unwrap();
        assert!(record.is_vision_pair());
        assert!(record.projector_exists());
        assert_eq!(record.projector_size_bytes(), 40);
        assert_eq!(record.pair_size_bytes(), 140);
        assert_eq!(registry.vision_pairs().count(), 1);

        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains("projector_path"), "registry file:\n{text}");
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(
            loaded.get("vision-1b").unwrap().projector_path.as_deref(),
            Some(projector.as_path())
        );
        assert_eq!(loaded.get("vision-1b").unwrap().pair_size_bytes(), 140);
    }

    #[test]
    fn old_registry_without_projector_still_loads() {
        // The pre-pair format: name, path, format, source.
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), "one.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(
            &file,
            format!(
                "[[models]]\nname = \"one\"\npath = \"{}\"\nformat = \"gguf\"\n",
                path.display()
            ),
        )
        .unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.get("one").unwrap().projector_path, None);
        assert!(!loaded.get("one").unwrap().is_vision_pair());
        // Saving it back does not invent a projector field.
        loaded.save(&file).unwrap();
        assert!(!fs::read_to_string(&file).unwrap().contains("projector"));
    }

    #[test]
    fn projector_is_excluded_from_discover_and_register() {
        let dir = tempfile::tempdir().unwrap();
        gguf_file(dir.path(), "vision-1b.gguf");
        let projector = gguf_file(dir.path(), "mmproj-vision-1b.gguf");
        let mut registry = ModelRegistry::new();
        let added = registry.discover(dir.path()).unwrap();
        assert_eq!(added, vec!["vision-1b".to_string()]);
        assert_eq!(registry.len(), 1);
        let err = registry.register(&projector).unwrap_err();
        assert!(err.to_string().contains("vision projector"), "{err}");
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn clip_architecture_is_a_projector_even_without_mmproj_name() {
        use crate::gguf::synthetic_gguf;
        use gguf_rs_lib::format::metadata::MetadataValue;
        let dir = tempfile::tempdir().unwrap();
        let bytes =
            synthetic_gguf(&[("general.architecture", MetadataValue::String("clip".into()))]);
        let projector = dir.path().join("projector.gguf");
        fs::write(&projector, &bytes).unwrap();
        assert!(is_projector_file(&projector));
        let model = gguf_file(dir.path(), "vision-1b.gguf");
        let mut registry = ModelRegistry::new();
        assert!(registry.register(&projector).is_err());
        registry.register_pair(&model, &projector).unwrap();
        assert!(registry.get("vision-1b").unwrap().is_vision_pair());
    }

    #[test]
    fn pair_validation_refuses_bad_pairs() {
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_file(dir.path(), "vision-1b.gguf");
        let other = gguf_file(dir.path(), "other.gguf");
        let projector = gguf_file(dir.path(), "mmproj-a.gguf");
        let mut registry = ModelRegistry::new();
        // A language model is not a projector.
        let err = registry.register_pair(&model, &other).unwrap_err();
        assert!(err.to_string().contains("does not look like"), "{err}");
        // A projector is not a language model.
        let err = registry.register_pair(&projector, &projector).unwrap_err();
        assert!(
            err.to_string().contains("own vision projector")
                || err.to_string().contains("itself a vision projector"),
            "{err}"
        );
        // A missing projector file is refused, nothing recorded.
        let missing = dir.path().join("mmproj-missing.gguf");
        assert!(registry.register_pair(&model, &missing).is_err());
        assert!(registry.is_empty());
        // One projector, one owner.
        registry.register_pair(&model, &projector).unwrap();
        registry.register(&other).unwrap();
        let err = registry.attach_projector("other", &projector).unwrap_err();
        assert!(err.to_string().contains("already belongs"), "{err}");
        // Re-attaching to its own model is fine.
        registry.attach_projector("vision-1b", &projector).unwrap();
        // Detach leaves the file and the model.
        assert_eq!(
            registry.detach_projector("vision-1b").as_deref(),
            Some(projector.as_path())
        );
        assert!(projector.exists());
        assert!(!registry.get("vision-1b").unwrap().is_vision_pair());
        assert_eq!(registry.detach_projector("vision-1b"), None);
    }

    #[test]
    fn load_skips_a_projector_registered_as_a_model() {
        // Registry written before pairs existed, with the
        // projector registered as if it were a model.
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_file(dir.path(), "vision-1b.gguf");
        let projector = gguf_file(dir.path(), "mmproj-vision-1b.gguf");
        let file = dir.path().join("registry.toml");
        fs::write(
            &file,
            format!(
                "[[models]]\nname = \"vision-1b\"\npath = \"{}\"\nformat = \"gguf\"\n\n[[models]]\nname = \"mmproj-vision-1b\"\npath = \"{}\"\nformat = \"gguf\"\n",
                model.display(),
                projector.display()
            ),
        )
        .unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        assert_eq!(loaded.names(), vec!["vision-1b".to_string()]);
    }

    #[test]
    fn load_keeps_a_missing_projector_path() {
        // The projector file went away (unmounted drive, moved
        // folder). The model stays registered and paired on
        // paper; the missing half is visible, not silent.
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_file(dir.path(), "vision-1b.gguf");
        let projector = gguf_file(dir.path(), "mmproj-vision-1b.gguf");
        let mut registry = ModelRegistry::new();
        registry.register_pair(&model, &projector).unwrap();
        let file = dir.path().join("registry.toml");
        registry.save(&file).unwrap();
        fs::remove_file(&projector).unwrap();
        let loaded = ModelRegistry::load(&file).unwrap();
        let record = loaded.get("vision-1b").unwrap();
        assert!(record.is_vision_pair());
        assert!(!record.projector_exists());
        assert_eq!(record.projector_size_bytes(), 0);
    }
}
