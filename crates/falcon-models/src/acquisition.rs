//! Model acquisition: explicit pull jobs and local import.
//!
//! Nothing here downloads on its own. A pull starts only when
//! a caller hands `PullJobManager::start` a spec, which is
//! the GUI Download button or an equivalent explicit action;
//! there is no background polling, no auto-download of a
//! suggestion, and no update check in this module. Jobs run
//! on their own thread, report progress through snapshots a
//! GUI can poll, and can be cancelled and resumed: cancel
//! keeps the `.part` file and sidecar from `pull`, resume
//! continues from them with the same validators the CLI uses,
//! so a download cancelled in the GUI can be resumed by
//! `falcon pull` and the other way round.
//!
//! A vision pair is both-or-neither as far as files and the
//! registry can make it: both halves are size-checked before
//! either downloads, registration happens only after both
//! arrive and verify, and a failure parks any finished half
//! back as a resumable partial file instead of leaving a
//! lone model or projector registered. With `force`, files
//! being replaced are held as backups until the new pair is
//! registered, then removed; a failure restores them.
//!
//! Every finished pull records its source (repo, file,
//! revision, etag, SHA-256, size) on the registry entry, for
//! the model and for the projector. Local import records a
//! local origin. Entries from before recording existed stay
//! unknown; see `registry::ModelOrigin`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use falcon_core::{FalconError, Result};
use serde::{Deserialize, Serialize};

use crate::formats::identify;
use crate::pull::{
    DownloadOptions, DownloadOutcome, PullRequest, download_with_options, park_as_part,
    remote_file_info, validate_pull_target,
};
use crate::registry::{ModelOrigin, ModelRegistry, PullSource, is_projector_file};

/// One file to pull: a repo, a GGUF file in it, and an
/// optional revision (`main` when absent).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullFileSpec {
    pub repo: String,
    pub file: String,
    #[serde(default)]
    pub revision: Option<String>,
}

/// One explicit pull: a model, optionally its vision
/// projector from (usually) the same repo, and whether
/// existing files may be replaced. `force` discards partial
/// downloads on the first attempt; a resume never does.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullJobSpec {
    pub model: PullFileSpec,
    #[serde(default)]
    pub projector: Option<PullFileSpec>,
    #[serde(default)]
    pub force: bool,
}

/// Where a pull job is. Serialized camelCase for GUI
/// payloads: `queued`, `checkingDisk`, `downloading`,
/// `verifying`, `registering`, `completed`, `cancelled`,
/// `failed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PullJobState {
    Queued,
    CheckingDisk,
    Downloading,
    Verifying,
    Registering,
    Completed,
    Cancelled,
    Failed,
}

impl PullJobState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            PullJobState::Completed | PullJobState::Cancelled | PullJobState::Failed
        )
    }
}

/// Progress of one half of a pull.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileProgress {
    /// `model` or `projector`.
    pub role: String,
    pub repo: String,
    pub file: String,
    pub revision: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    /// `pending`, `downloading`, `verifying`, `done`,
    /// `cancelled` or `failed`.
    pub state: String,
}

/// Disk-space precheck result, shown to the user before and
/// during a pull. `enough` is `None` when either side is
/// unknown (the server sent no size, or free space could not
/// be read); the pull then proceeds and the size-known hook
/// rechecks once the server states a total. It is never
/// reported as enough on a guess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskPrecheck {
    pub model_dir: String,
    pub required_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub enough: Option<bool>,
    pub note: String,
}

/// Everything a GUI needs to render one pull job. Poll
/// `PullJobManager::get` or `list`; there is no callback
/// into the GUI from the job thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullJobSnapshot {
    pub id: String,
    pub state: PullJobState,
    pub model: PullFileSpec,
    pub projector: Option<PullFileSpec>,
    pub force: bool,
    pub files: Vec<FileProgress>,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: Option<f64>,
    /// Bytes already on disk when the current attempt
    /// started, across both halves.
    pub resumed_from_bytes: u64,
    pub cancel_requested: bool,
    /// True when starting the same spec again can continue
    /// from partial files or parked halves instead of from
    /// zero. Also true after a disk-space refusal, where
    /// freeing space and resuming is the fix.
    pub resumable: bool,
    pub disk: Option<DiskPrecheck>,
    pub model_name: Option<String>,
    pub path: Option<String>,
    pub projector_path: Option<String>,
    pub source: Option<PullSource>,
    pub projector_source: Option<PullSource>,
    pub error: Option<String>,
    pub created_unix: u64,
    pub updated_unix: u64,
}

/// Where pulls land and register, plus test seams. `token`
/// is a Hugging Face token for gated repos, sent as a header
/// and never stored or reported. `base_url` points downloads
/// at a fixture server in tests; production leaves it `None`
/// for Hugging Face. `available_bytes_override` replaces the
/// free-space reading in tests.
#[derive(Debug, Clone)]
pub struct AcquisitionConfig {
    pub model_dir: PathBuf,
    pub registry_path: PathBuf,
    pub base_url: Option<String>,
    pub token: Option<String>,
    pub available_bytes_override: Option<u64>,
}

impl AcquisitionConfig {
    pub fn new(model_dir: PathBuf, registry_path: PathBuf) -> Self {
        Self {
            model_dir,
            registry_path,
            base_url: None,
            token: None,
            available_bytes_override: None,
        }
    }
}

/// How a local GGUF import lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ImportMode {
    /// Register the file where it already is. Nothing is
    /// copied; deleting or moving it later breaks the entry
    /// the same way it would for any registered path.
    RegisterInPlace,
    /// Copy the file (and projector) into the model dir
    /// first, with a disk precheck, then register the copy.
    /// The original is left untouched.
    CopyIntoModelDir,
}

/// What an import registered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportOutcome {
    pub name: String,
    pub path: String,
    pub projector_path: Option<String>,
    pub origin: ModelOrigin,
    pub projector_origin: Option<ModelOrigin>,
    pub copied: bool,
    pub size_bytes: u64,
    pub projector_size_bytes: Option<u64>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// Free bytes on the filesystem holding `path` (or its
/// nearest existing ancestor, since the model dir may not
/// exist yet). `None` when no mounted filesystem matches or
/// the platform reports nothing usable.
pub fn available_bytes_for(path: &Path) -> Option<u64> {
    let mut ancestor = path;
    let existing = loop {
        if ancestor.exists() {
            break ancestor;
        }
        ancestor = ancestor.parent()?;
    };
    let canonical = existing
        .canonicalize()
        .unwrap_or_else(|_| existing.to_path_buf());
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|disk| canonical.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len())
        .map(|disk| disk.available_space())
}

/// Price `required_bytes` against free space in `model_dir`.
/// Pure apart from the free-space reading, which tests
/// replace through the override.
pub fn disk_precheck(
    model_dir: &Path,
    required_bytes: Option<u64>,
    available_override: Option<u64>,
) -> DiskPrecheck {
    let available = available_override.or_else(|| available_bytes_for(model_dir));
    let enough = match (required_bytes, available) {
        (Some(required), Some(available)) => Some(available >= required),
        _ => None,
    };
    let note = match (required_bytes, available, enough) {
        (Some(required), Some(available), Some(true)) => format!(
            "Needs {}, {} free in the model folder.",
            format_bytes(required),
            format_bytes(available)
        ),
        (Some(required), Some(available), Some(false)) => format!(
            "Needs {} but only {} is free in the model folder. \
             Free up space, then resume the pull.",
            format_bytes(required),
            format_bytes(available)
        ),
        (None, _, _) => "The server did not state a file size, so free space \
             is rechecked once the download size is known."
            .to_string(),
        (_, None, _) => "Free space in the model folder could not be read, \
             so the pull proceeds without a disk guarantee."
            .to_string(),
        _ => String::new(),
    };
    DiskPrecheck {
        model_dir: model_dir.display().to_string(),
        required_bytes,
        available_bytes: available,
        enough,
        note,
    }
}

struct JobEntry {
    snapshot: PullJobSnapshot,
    spec: PullJobSpec,
    cancel: Arc<AtomicBool>,
    running: bool,
}

/// Explicit pull jobs for one model dir and registry. Clone
/// shares the same job table, so a GUI can keep one manager
/// in app state and hand clones to command handlers.
#[derive(Clone)]
pub struct PullJobManager {
    config: AcquisitionConfig,
    jobs: Arc<Mutex<BTreeMap<String, JobEntry>>>,
    counter: Arc<AtomicU64>,
}

impl PullJobManager {
    pub fn new(config: AcquisitionConfig) -> Self {
        Self {
            config,
            jobs: Arc::new(Mutex::new(BTreeMap::new())),
            counter: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn config(&self) -> &AcquisitionConfig {
        &self.config
    }

    /// Start a pull. This is the explicit user action: the
    /// spec is validated synchronously (bad repo, SafeTensors
    /// file, a projector that is not an mmproj name, or the
    /// same file already downloading are refused before any
    /// thread or network), then the job runs in the
    /// background and the returned snapshot is its first
    /// state. Poll `get` for progress.
    pub fn start(&self, spec: PullJobSpec) -> Result<PullJobSnapshot> {
        let files = validate_spec(&spec)?;
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for entry in jobs.values() {
            if entry.running
                && (entry.spec.model.file == spec.model.file
                    || entry
                        .spec
                        .projector
                        .as_ref()
                        .is_some_and(|p| p.file == spec.model.file)
                    || spec.projector.as_ref().is_some_and(|p| {
                        p.file == entry.spec.model.file
                            || entry
                                .spec
                                .projector
                                .as_ref()
                                .is_some_and(|other| other.file == p.file)
                    }))
            {
                return Err(FalconError::InvalidRequest(format!(
                    "a pull for '{}' is already running (job {})",
                    spec.model.file, entry.snapshot.id
                )));
            }
        }
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        let id = format!("pull-{}-{n}", now_unix());
        let snapshot = PullJobSnapshot {
            id: id.clone(),
            state: PullJobState::Queued,
            model: spec.model.clone(),
            projector: spec.projector.clone(),
            force: spec.force,
            files,
            downloaded_bytes: 0,
            total_bytes: None,
            percent: None,
            resumed_from_bytes: 0,
            cancel_requested: false,
            resumable: false,
            disk: None,
            model_name: None,
            path: None,
            projector_path: None,
            source: None,
            projector_source: None,
            error: None,
            created_unix: now_unix(),
            updated_unix: now_unix(),
        };
        jobs.insert(
            id.clone(),
            JobEntry {
                snapshot: snapshot.clone(),
                spec,
                cancel: Arc::new(AtomicBool::new(false)),
                running: true,
            },
        );
        drop(jobs);
        self.spawn(id, true);
        Ok(snapshot)
    }

    pub fn get(&self, id: &str) -> Option<PullJobSnapshot> {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .map(|entry| entry.snapshot.clone())
    }

    /// Every job this manager knows, oldest first. Finished
    /// jobs stay listed so the GUI can show the outcome;
    /// they are process state only and do not survive a
    /// restart, while their partial files do.
    pub fn list(&self) -> Vec<PullJobSnapshot> {
        let mut out: Vec<PullJobSnapshot> = self
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|entry| entry.snapshot.clone())
            .collect();
        out.sort_by_key(|s| (s.created_unix, s.id.clone()));
        out
    }

    /// Ask a running job to stop. Cooperative: the download
    /// stops between chunks, the partial file and sidecar
    /// stay, and the snapshot lands in `cancelled` with
    /// `resumable` set when bytes are on disk. Cancelling a
    /// finished job is an error, not a silent no-op.
    pub fn cancel(&self, id: &str) -> Result<PullJobSnapshot> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = jobs
            .get_mut(id)
            .ok_or_else(|| FalconError::InvalidRequest(format!("unknown pull job '{id}'")))?;
        if entry.snapshot.state.is_terminal() || !entry.running {
            return Err(FalconError::InvalidRequest(format!(
                "pull job '{id}' is already {:?} and cannot be cancelled",
                entry.snapshot.state
            )));
        }
        entry.cancel.store(true, Ordering::SeqCst);
        entry.snapshot.cancel_requested = true;
        entry.snapshot.updated_unix = now_unix();
        Ok(entry.snapshot.clone())
    }

    /// Resume a cancelled or failed job under the same id.
    /// Partial files and parked halves are reused; a resume
    /// never discards them, even when the original spec had
    /// `force` set.
    pub fn resume(&self, id: &str) -> Result<PullJobSnapshot> {
        let snapshot = {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let entry = jobs
                .get_mut(id)
                .ok_or_else(|| FalconError::InvalidRequest(format!("unknown pull job '{id}'")))?;
            if entry.running
                || !matches!(
                    entry.snapshot.state,
                    PullJobState::Cancelled | PullJobState::Failed
                )
            {
                return Err(FalconError::InvalidRequest(format!(
                    "pull job '{id}' is {:?} and cannot be resumed",
                    entry.snapshot.state
                )));
            }
            entry.cancel = Arc::new(AtomicBool::new(false));
            entry.running = true;
            entry.snapshot.state = PullJobState::Queued;
            entry.snapshot.cancel_requested = false;
            entry.snapshot.error = None;
            entry.snapshot.resumable = false;
            entry.snapshot.updated_unix = now_unix();
            entry.snapshot.clone()
        };
        self.spawn(id.to_string(), false);
        Ok(snapshot)
    }

    fn spawn(&self, id: String, first_attempt: bool) {
        let config = self.config.clone();
        let jobs = Arc::clone(&self.jobs);
        std::thread::spawn(move || {
            let (spec, cancel) = {
                let table = jobs.lock().unwrap_or_else(|e| e.into_inner());
                match table.get(&id) {
                    Some(entry) => (entry.spec.clone(), Arc::clone(&entry.cancel)),
                    None => return,
                }
            };
            let discard_parts = first_attempt && spec.force;
            let progress_jobs = Arc::clone(&jobs);
            let progress_id = id.clone();
            let mut progress = move |snapshot: &mut PullJobSnapshot| {
                if let Ok(mut table) = progress_jobs.lock() {
                    if let Some(entry) = table.get_mut(&progress_id) {
                        let mut next = snapshot.clone();
                        next.id = entry.snapshot.id.clone();
                        next.created_unix = entry.snapshot.created_unix;
                        next.updated_unix = now_unix();
                        entry.snapshot = next;
                    }
                }
            };
            // The snapshot the execute step mutates starts as
            // the stored one, so progress fields carry over a
            // resume instead of resetting to zero.
            let mut snapshot = {
                let table = jobs.lock().unwrap_or_else(|e| e.into_inner());
                match table.get(&id) {
                    Some(entry) => entry.snapshot.clone(),
                    None => return,
                }
            };
            let result = execute_pull(
                &config,
                &spec,
                &id,
                discard_parts,
                &cancel,
                &mut snapshot,
                &mut progress,
            );
            match result {
                Ok(()) => {
                    snapshot.state = PullJobState::Completed;
                    snapshot.error = None;
                    snapshot.resumable = false;
                    snapshot.percent = Some(100.0);
                }
                Err(failure) => {
                    snapshot.state = if failure.cancelled {
                        PullJobState::Cancelled
                    } else {
                        PullJobState::Failed
                    };
                    snapshot.error = Some(failure.message);
                    snapshot.resumable = failure.resumable;
                    if failure.disk.is_some() {
                        snapshot.disk = failure.disk;
                    }
                    for file in &mut snapshot.files {
                        if file.state == "downloading" || file.state == "verifying" {
                            file.state = if failure.cancelled {
                                "cancelled".to_string()
                            } else {
                                "failed".to_string()
                            };
                        }
                    }
                }
            }
            snapshot.updated_unix = now_unix();
            if let Ok(mut table) = jobs.lock() {
                if let Some(entry) = table.get_mut(&id) {
                    entry.snapshot = snapshot;
                    entry.running = false;
                }
            }
        });
    }

    /// Import a local GGUF file, optionally with its mmproj
    /// projector, and register it as a local origin. Plain
    /// SafeTensors refusal, projector-alone refusal and
    /// name-clash refusal all happen before anything is
    /// copied or registered. Blocking: run it off the UI
    /// thread when copying.
    pub fn import_local(
        &self,
        model_path: &Path,
        projector_path: Option<&Path>,
        mode: ImportMode,
    ) -> Result<ImportOutcome> {
        import_local(&self.config, model_path, projector_path, mode)
    }
}

/// Validate a spec and build its initial per-file progress.
/// The projector file name must carry `mmproj`: that is the
/// naming every publisher uses, and refusing before the
/// download beats discovering a second language model after
/// gigabytes have landed. The downloaded header is still
/// checked at registration.
fn validate_spec(spec: &PullJobSpec) -> Result<Vec<FileProgress>> {
    let (repo, file, revision) = validate_pull_target(
        &spec.model.repo,
        &spec.model.file,
        spec.model.revision.as_deref(),
    )?;
    if file.to_ascii_lowercase().contains("mmproj") {
        return Err(FalconError::InvalidRequest(format!(
            "'{file}' looks like a vision projector (mmproj), not a language model; \
             pull it as the projector half of a pair"
        )));
    }
    let mut files = vec![FileProgress {
        role: "model".to_string(),
        repo,
        file,
        revision,
        downloaded_bytes: 0,
        total_bytes: None,
        state: "pending".to_string(),
    }];
    if let Some(projector) = &spec.projector {
        let (repo, file, revision) = validate_pull_target(
            &projector.repo,
            &projector.file,
            projector.revision.as_deref(),
        )?;
        if !file.to_ascii_lowercase().contains("mmproj") {
            return Err(FalconError::InvalidRequest(format!(
                "projector file '{file}' does not look like a vision projector: \
                 expected an mmproj GGUF file name"
            )));
        }
        if file == files[0].file {
            return Err(FalconError::InvalidRequest(
                "model and projector cannot be the same file".to_string(),
            ));
        }
        files.push(FileProgress {
            role: "projector".to_string(),
            repo,
            file,
            revision,
            downloaded_bytes: 0,
            total_bytes: None,
            state: "pending".to_string(),
        });
    }
    Ok(files)
}

struct PullFailure {
    message: String,
    cancelled: bool,
    resumable: bool,
    disk: Option<DiskPrecheck>,
}

impl PullFailure {
    fn failed(message: String, resumable: bool) -> Self {
        Self {
            message,
            cancelled: false,
            resumable,
            disk: None,
        }
    }
}

fn part_bytes(model_dir: &Path, file: &str) -> u64 {
    std::fs::metadata(model_dir.join(format!("{file}.part")))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// One pull attempt, start to registered. Mutates `snapshot`
/// and reports it through `progress` as it goes. On failure
/// the caller owns the final snapshot state; this function
/// owns file rollback: finished halves are parked as
/// resumable partials and force backups are restored, so a
/// failed or cancelled pair never leaves one half registered
/// or sitting at its final name.
#[allow(clippy::too_many_arguments)]
fn execute_pull(
    config: &AcquisitionConfig,
    spec: &PullJobSpec,
    job_id: &str,
    discard_parts: bool,
    cancel: &AtomicBool,
    snapshot: &mut PullJobSnapshot,
    progress: &mut dyn FnMut(&mut PullJobSnapshot),
) -> std::result::Result<(), PullFailure> {
    let targets = validate_spec(spec).map_err(|e| PullFailure::failed(e.to_string(), false))?;
    snapshot.files = targets.clone();
    snapshot.state = PullJobState::CheckingDisk;
    progress(snapshot);

    std::fs::create_dir_all(&config.model_dir).map_err(|e| {
        PullFailure::failed(
            format!(
                "cannot create model folder '{}': {e}",
                config.model_dir.display()
            ),
            false,
        )
    })?;
    let model_name = Path::new(&targets[0].file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();
    let dests: Vec<PathBuf> = targets
        .iter()
        .map(|t| config.model_dir.join(&t.file))
        .collect();

    // Refuse before any network: a name already registered
    // at a different path, or a destination file in the way
    // without force. Either half blocking blocks the pair.
    let registry = ModelRegistry::load(&config.registry_path)
        .map_err(|e| PullFailure::failed(e.to_string(), false))?;
    if let Some(existing) = registry.get(&model_name) {
        if existing.path != dests[0] {
            return Err(PullFailure::failed(
                format!(
                    "model '{model_name}' is already registered at '{}'; \
                     remove it first or pull under a different file name",
                    existing.path.display()
                ),
                false,
            ));
        }
    }
    if !spec.force {
        for dest in &dests {
            if dest.exists() {
                return Err(PullFailure::failed(
                    format!(
                        "model file '{}' already exists; enable force to re-download it",
                        dest.display()
                    ),
                    false,
                ));
            }
        }
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(PullFailure {
            message: "download cancelled before it started".to_string(),
            cancelled: true,
            resumable: targets
                .iter()
                .any(|t| part_bytes(&config.model_dir, &t.file) > 0),
            disk: None,
        });
    }

    // Size both halves before either downloads, so the disk
    // precheck prices the whole pair and a missing projector
    // fails before the model lands.
    let mut head_sizes: Vec<Option<u64>> = Vec::new();
    let mut head_etags: Vec<Option<String>> = Vec::new();
    for target in &targets {
        let info = remote_file_info(
            &target.repo,
            &target.file,
            Some(&target.revision),
            config.token.as_deref(),
            config.base_url.as_deref(),
        )
        .map_err(|message| PullFailure::failed(message, true))?;
        head_sizes.push(info.size_bytes);
        head_etags.push(info.etag);
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(PullFailure {
            message: "download cancelled before it started".to_string(),
            cancelled: true,
            resumable: targets
                .iter()
                .any(|t| part_bytes(&config.model_dir, &t.file) > 0),
            disk: None,
        });
    }
    for (file, size) in snapshot.files.iter_mut().zip(&head_sizes) {
        file.total_bytes = *size;
        file.downloaded_bytes =
            part_bytes(&config.model_dir, &file.file).min(size.unwrap_or(u64::MAX));
    }
    snapshot.resumed_from_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
    snapshot.total_bytes = if head_sizes.iter().all(|s| s.is_some()) {
        Some(head_sizes.iter().map(|s| s.unwrap_or(0)).sum())
    } else {
        None
    };
    snapshot.downloaded_bytes = snapshot.resumed_from_bytes;
    snapshot.percent = match snapshot.total_bytes {
        Some(total) if total > 0 => {
            Some((snapshot.downloaded_bytes as f64 / total as f64 * 100.0).min(100.0))
        }
        _ => None,
    };
    let required = snapshot.total_bytes.map(|total| {
        total.saturating_sub(if discard_parts {
            0
        } else {
            snapshot.resumed_from_bytes
        })
    });
    let disk = disk_precheck(&config.model_dir, required, config.available_bytes_override);
    snapshot.disk = Some(disk.clone());
    progress(snapshot);
    if disk.enough == Some(false) {
        return Err(PullFailure {
            message: disk.note.clone(),
            cancelled: false,
            resumable: true,
            disk: Some(disk),
        });
    }

    // Hold replaced files as backups until the new pair is
    // registered. Downloading then runs with force off, so
    // partial files survive a resume; only a first attempt
    // with force discards them, through the downloader.
    let mut backups: Vec<Option<PathBuf>> = Vec::new();
    for dest in &dests {
        if spec.force && dest.exists() {
            let backup = config.model_dir.join(format!(
                "{}.falcon-backup-{job_id}",
                dest.file_name().unwrap_or_default().to_string_lossy()
            ));
            std::fs::rename(dest, &backup).map_err(|e| {
                PullFailure::failed(
                    format!("cannot set aside '{}' for re-download: {e}", dest.display()),
                    true,
                )
            })?;
            backups.push(Some(backup));
        } else {
            backups.push(None);
        }
    }
    let rollback = |outcomes: &[Option<DownloadOutcome>], backups: &[Option<PathBuf>]| -> () {
        // Park finished halves first, then restore backups
        // onto the freed final names.
        for (index, outcome) in outcomes.iter().enumerate() {
            if let Some(outcome) = outcome {
                let target = &targets[index];
                let _ = park_as_part(
                    outcome,
                    &target.repo,
                    &target.file,
                    config.base_url.as_deref(),
                );
            }
        }
        for (dest, backup) in dests.iter().zip(backups) {
            if let Some(backup) = backup {
                let _ = std::fs::remove_file(dest);
                let _ = std::fs::rename(backup, dest);
            }
        }
    };

    let mut outcomes: Vec<Option<DownloadOutcome>> = vec![None, None];
    snapshot.state = PullJobState::Downloading;
    progress(snapshot);
    for index in 0..targets.len() {
        let target = targets[index].clone();
        snapshot.files[index].state = "downloading".to_string();
        progress(snapshot);
        // Remaining bytes of the other half, for the
        // size-known disk recheck inside this download.
        let other_remaining: u64 = targets
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != index && outcomes[*other].is_none())
            .map(|(other, t)| {
                head_sizes[other]
                    .map(|size| {
                        size.saturating_sub(if discard_parts {
                            0
                        } else {
                            part_bytes(&config.model_dir, &t.file)
                        })
                    })
                    .unwrap_or(0)
            })
            .sum();
        let disk_cell: Mutex<Option<DiskPrecheck>> = Mutex::new(None);
        let result = {
            let mut on_progress = |got: u64, total: Option<u64>| {
                snapshot.files[index].downloaded_bytes = got;
                if total.is_some() {
                    snapshot.files[index].total_bytes = total;
                }
                snapshot.downloaded_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
                if snapshot.files.iter().all(|f| f.total_bytes.is_some()) {
                    snapshot.total_bytes = Some(
                        snapshot
                            .files
                            .iter()
                            .map(|f| f.total_bytes.unwrap_or(0))
                            .sum(),
                    );
                }
                snapshot.percent = match snapshot.total_bytes {
                    Some(total) if total > 0 => {
                        Some((snapshot.downloaded_bytes as f64 / total as f64 * 100.0).min(100.0))
                    }
                    _ => None,
                };
                if total.is_some_and(|total| got >= total) {
                    snapshot.files[index].state = "verifying".to_string();
                    snapshot.state = PullJobState::Verifying;
                }
                progress(snapshot);
            };
            let mut on_total_known = |total: Option<u64>, have: u64| -> Result<()> {
                let required =
                    total.map(|total| total.saturating_sub(have).saturating_add(other_remaining));
                let check =
                    disk_precheck(&config.model_dir, required, config.available_bytes_override);
                let enough = check.enough;
                if let Ok(mut cell) = disk_cell.lock() {
                    *cell = Some(check.clone());
                }
                if enough == Some(false) {
                    return Err(FalconError::Internal(check.note.clone()));
                }
                Ok(())
            };
            download_with_options(
                PullRequest {
                    repo: &target.repo,
                    file: &target.file,
                    model_dir: &config.model_dir,
                    force: discard_parts,
                    token: config.token.as_deref(),
                    base_url: config.base_url.as_deref(),
                    on_progress: Some(&mut on_progress),
                },
                DownloadOptions {
                    revision: Some(&target.revision),
                    cancel: Some(cancel),
                    on_total_known: Some(&mut on_total_known),
                    compute_sha256: true,
                },
            )
        };
        match result {
            Ok(outcome) => {
                snapshot.files[index].downloaded_bytes = outcome.size_bytes;
                snapshot.files[index].total_bytes = Some(outcome.size_bytes);
                snapshot.files[index].state = "done".to_string();
                snapshot.downloaded_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
                snapshot.state = PullJobState::Downloading;
                outcomes[index] = Some(outcome);
                progress(snapshot);
            }
            Err(e) => {
                let disk = disk_cell.lock().ok().and_then(|cell| cell.clone());
                if disk.is_some() {
                    snapshot.disk = disk.clone();
                }
                rollback(&outcomes, &backups);
                let cancelled = cancel.load(Ordering::SeqCst);
                let resumable = targets
                    .iter()
                    .any(|t| part_bytes(&config.model_dir, &t.file) > 0);
                return Err(PullFailure {
                    message: e.to_string(),
                    cancelled,
                    resumable,
                    disk,
                });
            }
        }
    }

    // Both halves arrived and verified. Register as one
    // locked registry update, recording both pull sources.
    snapshot.state = PullJobState::Registering;
    progress(snapshot);
    let sources: Vec<PullSource> = targets
        .iter()
        .enumerate()
        .map(|(index, target)| {
            let outcome = outcomes[index].as_ref().expect("downloaded above");
            PullSource {
                repo: target.repo.clone(),
                file: target.file.clone(),
                revision: Some(outcome.revision.clone()),
                etag: outcome.etag.clone().or_else(|| head_etags[index].clone()),
                sha256: outcome.sha256.clone(),
                size_bytes: Some(outcome.size_bytes),
            }
        })
        .collect();
    let model_dest = dests[0].clone();
    let projector_dest = dests.get(1).cloned();
    let register_result = ModelRegistry::update(&config.registry_path, |registry| {
        let name = if registry.contains(&model_name) {
            let existing = registry.get(&model_name).expect("checked contains");
            if existing.path != model_dest {
                return Err(FalconError::Internal(format!(
                    "model '{model_name}' is already registered at '{}'",
                    existing.path.display()
                )));
            }
            if let Some(projector) = &projector_dest {
                registry.attach_projector(&model_name, projector)?;
            }
            model_name.clone()
        } else if let Some(projector) = &projector_dest {
            registry.register_pair(&model_dest, projector)?
        } else {
            registry.register(&model_dest)?
        };
        registry.set_pull_source(&name, sources[0].clone())?;
        if sources.len() > 1 {
            registry.set_projector_pull_source(&name, sources[1].clone())?;
        }
        Ok(name)
    });
    match register_result {
        Ok(name) => {
            for backup in backups.iter().flatten() {
                let _ = std::fs::remove_file(backup);
            }
            snapshot.model_name = Some(name);
            snapshot.path = Some(dests[0].display().to_string());
            snapshot.projector_path = dests.get(1).map(|p| p.display().to_string());
            snapshot.source = Some(sources[0].clone());
            snapshot.projector_source = sources.get(1).cloned();
            snapshot.downloaded_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
            snapshot.total_bytes = Some(snapshot.downloaded_bytes);
            progress(snapshot);
            Ok(())
        }
        Err(e) => {
            rollback(&outcomes, &backups);
            Err(PullFailure::failed(
                format!(
                    "downloaded but could not register: {e}. \
                     The files were kept as resumable partials; fix the cause and resume."
                ),
                true,
            ))
        }
    }
}

/// Import implementation behind `PullJobManager::import_local`.
pub fn import_local(
    config: &AcquisitionConfig,
    model_path: &Path,
    projector_path: Option<&Path>,
    mode: ImportMode,
) -> Result<ImportOutcome> {
    // Format first: SafeTensors gets its plain refusal from
    // identify, by name or by header, before anything else.
    identify(model_path)?;
    if is_projector_file(model_path) {
        return Err(FalconError::InvalidRequest(format!(
            "'{}' is a vision projector (mmproj), not a loadable model; \
             import it together with its language model as a pair",
            model_path.display()
        )));
    }
    if let Some(projector) = projector_path {
        identify(projector)?;
        if projector == model_path {
            return Err(FalconError::InvalidRequest(
                "a model cannot be its own vision projector".to_string(),
            ));
        }
        if !is_projector_file(projector) {
            return Err(FalconError::InvalidRequest(format!(
                "'{}' does not look like a vision projector: expected an \
                 mmproj GGUF (CLIP architecture), not a language model",
                projector.display()
            )));
        }
    }
    let name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            FalconError::InvalidRequest(format!(
                "file '{}' has no usable model name",
                model_path.display()
            ))
        })?
        .to_string();
    let size_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let projector_size_bytes =
        projector_path.map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0));

    let (final_model, final_projector, copied) = match mode {
        ImportMode::RegisterInPlace => (
            model_path.to_path_buf(),
            projector_path.map(|p| p.to_path_buf()),
            false,
        ),
        ImportMode::CopyIntoModelDir => {
            std::fs::create_dir_all(&config.model_dir).map_err(|e| FalconError::Io {
                path: Some(config.model_dir.clone()),
                source: e,
            })?;
            let dest_model = config.model_dir.join(model_path.file_name().ok_or_else(|| {
                FalconError::InvalidRequest(format!(
                    "file '{}' has no usable name",
                    model_path.display()
                ))
            })?);
            let dest_projector = match projector_path {
                Some(projector) => {
                    Some(config.model_dir.join(projector.file_name().ok_or_else(|| {
                        FalconError::InvalidRequest(format!(
                            "file '{}' has no usable name",
                            projector.display()
                        ))
                    })?))
                }
                None => None,
            };
            // Both destinations are checked before either
            // copy starts, so a pair never half-copies.
            for dest in std::iter::once(&dest_model).chain(dest_projector.iter()) {
                if dest.exists() {
                    return Err(FalconError::InvalidRequest(format!(
                        "'{}' already exists in the model folder; \
                         remove it first or import in place",
                        dest.display()
                    )));
                }
            }
            let required = size_bytes.saturating_add(projector_size_bytes.unwrap_or(0));
            let disk = disk_precheck(
                &config.model_dir,
                Some(required),
                config.available_bytes_override,
            );
            if disk.enough == Some(false) {
                return Err(FalconError::InvalidRequest(disk.note));
            }
            // Copy to temp names, then rename both. A failure
            // removes temps and any renamed half, leaving the
            // model folder as it was; originals never change.
            let stamp = format!("{}-{}", std::process::id(), now_unix());
            let pairs: Vec<(&Path, &PathBuf)> = std::iter::once((model_path, &dest_model))
                .chain(
                    projector_path
                        .into_iter()
                        .zip(dest_projector.iter())
                        .map(|(src, dest)| (src, dest)),
                )
                .collect();
            let mut temps: Vec<PathBuf> = Vec::new();
            let mut renamed: Vec<PathBuf> = Vec::new();
            let copy_result = (|| -> Result<()> {
                for (src, dest) in &pairs {
                    let temp = config.model_dir.join(format!(
                        "{}.importing-{stamp}",
                        dest.file_name().unwrap_or_default().to_string_lossy()
                    ));
                    std::fs::copy(src, &temp).map_err(|e| FalconError::Io {
                        path: Some(temp.clone()),
                        source: e,
                    })?;
                    identify(&temp)?;
                    temps.push(temp);
                }
                for (temp, (_, dest)) in temps.iter().zip(&pairs) {
                    std::fs::rename(temp, dest).map_err(|e| FalconError::Io {
                        path: Some((*dest).clone()),
                        source: e,
                    })?;
                    renamed.push((*dest).clone());
                }
                Ok(())
            })();
            if let Err(e) = copy_result {
                for temp in &temps {
                    let _ = std::fs::remove_file(temp);
                }
                for dest in &renamed {
                    let _ = std::fs::remove_file(dest);
                }
                return Err(e);
            }
            (dest_model, dest_projector, true)
        }
    };

    let register_result = ModelRegistry::update(&config.registry_path, |registry| {
        if let Some(existing) = registry.get(&name) {
            return Err(FalconError::InvalidRequest(format!(
                "model '{name}' is already registered at '{}'",
                existing.path.display()
            )));
        }
        let registered = match &final_projector {
            Some(projector) => registry.register_pair(&final_model, projector)?,
            None => registry.register(&final_model)?,
        };
        registry.mark_local_import(&registered)?;
        Ok(registered)
    });
    let registered = match register_result {
        Ok(name) => name,
        Err(e) => {
            // A failed registration must not leave copied
            // files behind as unregistered clutter. In-place
            // originals are the user's and stay.
            if copied {
                let _ = std::fs::remove_file(&final_model);
                if let Some(projector) = &final_projector {
                    let _ = std::fs::remove_file(projector);
                }
            }
            return Err(e);
        }
    };
    Ok(ImportOutcome {
        name: registered,
        path: final_model.display().to_string(),
        projector_path: final_projector.map(|p| p.display().to_string()),
        origin: ModelOrigin::LocalImport,
        projector_origin: projector_path.map(|_| ModelOrigin::LocalImport),
        copied,
        size_bytes,
        projector_size_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Local fixture server: HEAD and Range GET over a fixed
    /// route table, with a toggleable failure per file and an
    /// optional slow body for cancel tests. No test in this
    /// module touches the real network or a live registry:
    /// every config points at a temp dir.
    struct Fixture {
        base: String,
        failing: Arc<Mutex<HashMap<String, bool>>>,
    }

    fn fixture(routes: HashMap<String, Vec<u8>>, slow: bool) -> Fixture {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let failing: Arc<Mutex<HashMap<String, bool>>> = Arc::new(Mutex::new(HashMap::new()));
        let failing_thread = Arc::clone(&failing);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 4096];
                let mut request = Vec::new();
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            request.extend_from_slice(&buf[..n]);
                            if request.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let text = String::from_utf8_lossy(&request).to_string();
                let mut parts = text.split_whitespace();
                let method = parts.next().unwrap_or_default().to_string();
                let path = parts.next().unwrap_or_default().to_string();
                let file = path.rsplit('/').next().unwrap_or_default().to_string();
                let range_from: Option<u64> = text.lines().find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    if key.eq_ignore_ascii_case("range") {
                        value
                            .trim()
                            .strip_prefix("bytes=")
                            .and_then(|v| v.strip_suffix('-'))
                            .and_then(|v| v.parse().ok())
                    } else {
                        None
                    }
                });
                let is_failing = failing_thread
                    .lock()
                    .map(|map| map.get(&file).copied().unwrap_or(false))
                    .unwrap_or(false);
                let body = routes.get(&file);
                let (status, reason, headers, payload): (
                    u16,
                    &str,
                    Vec<(String, String)>,
                    Vec<u8>,
                ) = match body {
                    None => (404, "Not Found", vec![], Vec::new()),
                    Some(_body) if is_failing && method == "GET" => {
                        (500, "Server Error", vec![], Vec::new())
                    }
                    Some(body) if method == "HEAD" => (
                        200,
                        "OK",
                        vec![
                            ("Content-Length".to_string(), body.len().to_string()),
                            ("ETag".to_string(), format!("\"etag-{file}\"")),
                        ],
                        Vec::new(),
                    ),
                    Some(body) => match range_from {
                        Some(from) if from < body.len() as u64 => {
                            let start = from as usize;
                            (
                                206,
                                "Partial Content",
                                vec![
                                    (
                                        "Content-Range".to_string(),
                                        format!("bytes {from}-{}/{}", body.len() - 1, body.len()),
                                    ),
                                    (
                                        "Content-Length".to_string(),
                                        (body.len() - start).to_string(),
                                    ),
                                    ("ETag".to_string(), format!("\"etag-{file}\"")),
                                ],
                                body[start..].to_vec(),
                            )
                        }
                        Some(_) => (416, "Range Not Satisfiable", vec![], Vec::new()),
                        None => (
                            200,
                            "OK",
                            vec![
                                ("Content-Length".to_string(), body.len().to_string()),
                                ("ETag".to_string(), format!("\"etag-{file}\"")),
                            ],
                            body.clone(),
                        ),
                    },
                };
                let mut out = format!("HTTP/1.1 {status} {reason}\r\n");
                for (key, value) in &headers {
                    out.push_str(&format!("{key}: {value}\r\n"));
                }
                out.push_str("Connection: close\r\n\r\n");
                let _ = stream.write_all(out.as_bytes());
                if slow && payload.len() > 65_536 {
                    for chunk in payload.chunks(65_536) {
                        if stream.write_all(chunk).is_err() {
                            break;
                        }
                        let _ = stream.flush();
                        std::thread::sleep(std::time::Duration::from_millis(30));
                    }
                } else {
                    let _ = stream.write_all(&payload);
                }
                let _ = stream.flush();
            }
        });
        Fixture {
            base: format!("http://{addr}"),
            failing,
        }
    }

    fn gguf_body(fill: u8, extra: usize) -> Vec<u8> {
        let mut body = b"GGUF".to_vec();
        body.extend_from_slice(&vec![fill; extra]);
        body
    }

    fn test_config(dir: &Path, base: &str) -> AcquisitionConfig {
        AcquisitionConfig {
            model_dir: dir.join("models"),
            registry_path: dir.join("registry.toml"),
            base_url: Some(base.to_string()),
            token: None,
            available_bytes_override: None,
        }
    }

    fn wait_terminal(manager: &PullJobManager, id: &str) -> PullJobSnapshot {
        for _ in 0..600 {
            let snapshot = manager.get(id).expect("job exists");
            if snapshot.state.is_terminal() {
                return snapshot;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("job {id} did not finish");
    }

    fn spec(file: &str, projector: Option<&str>) -> PullJobSpec {
        PullJobSpec {
            model: PullFileSpec {
                repo: "owner/repo".to_string(),
                file: file.to_string(),
                revision: Some("v1".to_string()),
            },
            projector: projector.map(|file| PullFileSpec {
                repo: "owner/repo".to_string(),
                file: file.to_string(),
                revision: Some("v1".to_string()),
            }),
            force: false,
        }
    }

    #[test]
    fn pull_job_downloads_registers_and_records_source() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body(7, 4096);
        let server = fixture(
            HashMap::from([("model.gguf".to_string(), body.clone())]),
            false,
        );
        let manager = PullJobManager::new(test_config(dir.path(), &server.base));
        let started = manager.start(spec("model.gguf", None)).unwrap();
        let done = wait_terminal(&manager, &started.id);
        assert_eq!(done.state, PullJobState::Completed, "{done:?}");
        assert_eq!(done.model_name.as_deref(), Some("model"));
        assert_eq!(done.percent, Some(100.0));
        let source = done.source.expect("source recorded");
        assert_eq!(source.repo, "owner/repo");
        assert_eq!(source.file, "model.gguf");
        assert_eq!(source.revision.as_deref(), Some("v1"));
        assert_eq!(source.etag.as_deref(), Some("\"etag-model.gguf\""));
        assert_eq!(source.sha256.as_ref().map(|s| s.len()), Some(64));
        assert_eq!(source.size_bytes, Some(body.len() as u64));
        let registry = ModelRegistry::load(&dir.path().join("registry.toml")).unwrap();
        let record = registry.get("model").unwrap();
        assert_eq!(record.origin.pull_source(), Some(&source));
        assert_eq!(record.source.as_deref(), Some("owner/repo/model.gguf"));
        assert_eq!(
            std::fs::read(dir.path().join("models/model.gguf")).unwrap(),
            body
        );
        // A finished job cannot be cancelled or resumed.
        assert!(manager.cancel(&started.id).is_err());
        assert!(manager.resume(&started.id).is_err());
    }

    #[test]
    fn pair_pull_is_both_or_neither_and_resume_completes_it() {
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_body(1, 2048);
        let projector = gguf_body(2, 1024);
        let server = fixture(
            HashMap::from([
                ("vision.gguf".to_string(), model.clone()),
                ("mmproj-vision.gguf".to_string(), projector.clone()),
            ]),
            false,
        );
        server
            .failing
            .lock()
            .unwrap()
            .insert("mmproj-vision.gguf".to_string(), true);
        let manager = PullJobManager::new(test_config(dir.path(), &server.base));
        let started = manager
            .start(spec("vision.gguf", Some("mmproj-vision.gguf")))
            .unwrap();
        let failed = wait_terminal(&manager, &started.id);
        assert_eq!(failed.state, PullJobState::Failed, "{failed:?}");
        assert!(failed.resumable);
        // Neither half at its final name, nothing registered;
        // the finished model half is parked for resume.
        assert!(!dir.path().join("models/vision.gguf").exists());
        assert!(!dir.path().join("models/mmproj-vision.gguf").exists());
        assert!(dir.path().join("models/vision.gguf.part").exists());
        let registry = ModelRegistry::load(&dir.path().join("registry.toml")).unwrap();
        assert!(registry.is_empty());
        // Fix the server and resume the same job.
        server
            .failing
            .lock()
            .unwrap()
            .insert("mmproj-vision.gguf".to_string(), false);
        manager.resume(&started.id).unwrap();
        let done = wait_terminal(&manager, &started.id);
        assert_eq!(done.state, PullJobState::Completed, "{done:?}");
        assert!(done.resumed_from_bytes > 0);
        assert_eq!(
            std::fs::read(dir.path().join("models/vision.gguf")).unwrap(),
            model
        );
        assert_eq!(
            std::fs::read(dir.path().join("models/mmproj-vision.gguf")).unwrap(),
            projector
        );
        let registry = ModelRegistry::load(&dir.path().join("registry.toml")).unwrap();
        let record = registry.get("vision").unwrap();
        assert!(record.is_vision_pair());
        assert!(record.origin.pull_source().is_some());
        assert!(
            record
                .projector_origin
                .as_ref()
                .and_then(|o| o.pull_source())
                .is_some()
        );
    }

    #[test]
    fn cancel_keeps_resume_state_and_resume_finishes() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body(3, 2_000_000);
        let server = fixture(
            HashMap::from([("big.gguf".to_string(), body.clone())]),
            true,
        );
        let manager = PullJobManager::new(test_config(dir.path(), &server.base));
        let started = manager.start(spec("big.gguf", None)).unwrap();
        // Wait until bytes are actually landing, then cancel.
        for _ in 0..600 {
            let snapshot = manager.get(&started.id).unwrap();
            if snapshot.downloaded_bytes > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        manager.cancel(&started.id).unwrap();
        let cancelled = wait_terminal(&manager, &started.id);
        assert_eq!(cancelled.state, PullJobState::Cancelled, "{cancelled:?}");
        assert!(cancelled.resumable);
        assert!(dir.path().join("models/big.gguf.part").exists());
        assert!(!dir.path().join("models/big.gguf").exists());
        manager.resume(&started.id).unwrap();
        let done = wait_terminal(&manager, &started.id);
        assert_eq!(done.state, PullJobState::Completed, "{done:?}");
        assert!(done.resumed_from_bytes > 0);
        assert_eq!(
            std::fs::read(dir.path().join("models/big.gguf")).unwrap(),
            body
        );
    }

    #[test]
    fn disk_precheck_refuses_before_downloading() {
        let dir = tempfile::tempdir().unwrap();
        let server = fixture(
            HashMap::from([("model.gguf".to_string(), gguf_body(7, 4096))]),
            false,
        );
        let mut config = test_config(dir.path(), &server.base);
        config.available_bytes_override = Some(16);
        let manager = PullJobManager::new(config);
        let started = manager.start(spec("model.gguf", None)).unwrap();
        let failed = wait_terminal(&manager, &started.id);
        assert_eq!(failed.state, PullJobState::Failed, "{failed:?}");
        assert!(failed.resumable);
        let disk = failed.disk.expect("disk precheck reported");
        assert_eq!(disk.enough, Some(false));
        assert_eq!(disk.available_bytes, Some(16));
        assert!(disk.required_bytes.is_some_and(|r| r > 16));
        assert!(!dir.path().join("models/model.gguf").exists());
        assert!(!dir.path().join("models/model.gguf.part").exists());
    }

    #[test]
    fn bad_specs_are_refused_before_any_job_exists() {
        let dir = tempfile::tempdir().unwrap();
        let manager = PullJobManager::new(test_config(dir.path(), "http://127.0.0.1:9"));
        let err = manager.start(spec("model.safetensors", None)).unwrap_err();
        assert!(err.to_string().contains("SafeTensors"), "{err}");
        let err = manager.start(spec("mmproj-vision.gguf", None)).unwrap_err();
        assert!(err.to_string().contains("projector"), "{err}");
        let err = manager
            .start(spec("vision.gguf", Some("other.gguf")))
            .unwrap_err();
        assert!(err.to_string().contains("mmproj"), "{err}");
        assert!(manager.list().is_empty());
    }

    #[test]
    fn import_registers_local_and_refuses_safetensors_and_projector_alone() {
        let dir = tempfile::tempdir().unwrap();
        let manager = PullJobManager::new(test_config(dir.path(), "http://127.0.0.1:9"));
        let model = dir.path().join("picked.gguf");
        std::fs::write(&model, gguf_body(5, 128)).unwrap();
        let outcome = manager
            .import_local(&model, None, ImportMode::RegisterInPlace)
            .unwrap();
        assert_eq!(outcome.name, "picked");
        assert_eq!(outcome.origin, ModelOrigin::LocalImport);
        assert!(!outcome.copied);
        let registry = ModelRegistry::load(&dir.path().join("registry.toml")).unwrap();
        assert_eq!(
            registry.get("picked").unwrap().origin,
            ModelOrigin::LocalImport
        );
        // Duplicate import is a plain refusal.
        assert!(
            manager
                .import_local(&model, None, ImportMode::RegisterInPlace)
                .is_err()
        );
        // SafeTensors by name and by header.
        let st = dir.path().join("weights.safetensors");
        std::fs::write(&st, b"whatever").unwrap();
        let err = manager
            .import_local(&st, None, ImportMode::RegisterInPlace)
            .unwrap_err();
        assert!(err.to_string().contains("SafeTensors"), "{err}");
        // Projector alone.
        let projector = dir.path().join("mmproj-picked.gguf");
        std::fs::write(&projector, gguf_body(6, 64)).unwrap();
        let err = manager
            .import_local(&projector, None, ImportMode::RegisterInPlace)
            .unwrap_err();
        assert!(err.to_string().contains("projector"), "{err}");
    }

    #[test]
    fn import_copy_pair_is_both_or_neither() {
        let dir = tempfile::tempdir().unwrap();
        let manager = PullJobManager::new(test_config(dir.path(), "http://127.0.0.1:9"));
        let model = dir.path().join("vision.gguf");
        let projector = dir.path().join("mmproj-vision.gguf");
        std::fs::write(&model, gguf_body(1, 256)).unwrap();
        std::fs::write(&projector, gguf_body(2, 128)).unwrap();
        // Projector destination already taken: nothing copies.
        std::fs::create_dir_all(dir.path().join("models")).unwrap();
        std::fs::write(dir.path().join("models/mmproj-vision.gguf"), b"GGUF-old").unwrap();
        let err = manager
            .import_local(&model, Some(&projector), ImportMode::CopyIntoModelDir)
            .unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        assert!(!dir.path().join("models/vision.gguf").exists());
        // Clear it and the pair copies and registers together.
        std::fs::remove_file(dir.path().join("models/mmproj-vision.gguf")).unwrap();
        let outcome = manager
            .import_local(&model, Some(&projector), ImportMode::CopyIntoModelDir)
            .unwrap();
        assert!(outcome.copied);
        assert!(dir.path().join("models/vision.gguf").exists());
        assert!(dir.path().join("models/mmproj-vision.gguf").exists());
        assert!(model.exists() && projector.exists(), "originals untouched");
        let registry = ModelRegistry::load(&dir.path().join("registry.toml")).unwrap();
        let record = registry.get("vision").unwrap();
        assert!(record.is_vision_pair());
        assert_eq!(record.origin, ModelOrigin::LocalImport);
        assert_eq!(record.projector_origin, Some(ModelOrigin::LocalImport));
    }
}
