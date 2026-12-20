// Model acquisition for the GUI: explicit pull jobs, local
// GGUF import, and pull-source listing for the Updates tab.
//
// Nothing downloads on its own. A pull starts only from the
// falcon_model_pull_start command, which is the Download
// modal button; suggestions still never download, and there
// is no background update poll. Jobs run on their own
// thread, the frontend polls falcon_model_pull_get or
// falcon_model_pull_list for progress, and cancel/resume
// work through the same `.part` file and `.part.meta`
// sidecar format the CLI pull uses, so a download cancelled
// here can be resumed by `falcon pull` and the other way
// round. A vision pair is both-or-neither: both halves are
// size-checked first, registration happens only after both
// arrive and verify, and a failure parks any finished half
// as a resumable partial instead of registering one half.
//
// Why this duplicates the falcon-models acquisition engine
// instead of calling it: the GUI crate deliberately does not
// depend on the falcon workspace crates, because
// falcon-models pulls in the inference backends and their
// native build. The payload shapes below match
// falcon_models::acquisition field for field, and the
// on-disk formats (sidecar, registry.toml origin fields)
// are shared, so the two engines interoperate even though
// the code is separate. Registry writes here preserve entry
// lines this module does not understand, unlike the older
// render in api.rs, and take the same registry lock file
// the core registry uses.
//
// Integrator wiring (not done here): declare
// `mod model_acquisition;` in lib.rs, register the seven
// commands below in the invoke handler, and add their names
// to GUARDED_COMMANDS in session.rs. Every command already
// runs through the session guard and binds jobs to the
// signed-in account that started them.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_BASE_URL: &str = "https://huggingface.co";
const CHUNK_BYTES: usize = 256 * 1024;

// --- payloads (match falcon_models::acquisition) ---

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullFileSpec {
    pub repo: String,
    pub file: String,
    #[serde(default)]
    pub revision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullStartRequest {
    pub model: PullFileSpec,
    #[serde(default)]
    pub projector: Option<PullFileSpec>,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullSource {
    pub repo: String,
    pub file: String,
    pub revision: Option<String>,
    pub etag: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
}

impl PullSource {
    fn spec(&self) -> String {
        format!("{}/{}", self.repo, self.file)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModelOrigin {
    Unknown,
    LocalImport,
    Pull { source: PullSource },
}

impl ModelOrigin {
    fn kind_str(&self) -> &'static str {
        match self {
            ModelOrigin::Unknown => "unknown",
            ModelOrigin::LocalImport => "local",
            ModelOrigin::Pull { .. } => "pull",
        }
    }
    fn pull_source(&self) -> Option<&PullSource> {
        match self {
            ModelOrigin::Pull { source } => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileProgress {
    pub role: String,
    pub repo: String,
    pub file: String,
    pub revision: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskPrecheck {
    pub model_dir: String,
    pub required_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub enough: Option<bool>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullJobSnapshot {
    pub id: String,
    /// queued, checkingDisk, downloading, verifying,
    /// registering, completed, cancelled or failed.
    pub state: String,
    pub model: PullFileSpec,
    pub projector: Option<PullFileSpec>,
    pub force: bool,
    pub files: Vec<FileProgress>,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: Option<f64>,
    pub resumed_from_bytes: u64,
    pub cancel_requested: bool,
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

impl PullJobSnapshot {
    fn is_terminal(&self) -> bool {
        matches!(self.state.as_str(), "completed" | "cancelled" | "failed")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportRequest {
    pub path: String,
    #[serde(default)]
    pub projector_path: Option<String>,
    /// registerInPlace (default) or copyIntoModelDir.
    #[serde(default)]
    pub mode: Option<String>,
}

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

/// One registry entry's origin, for the Updates tab.
/// `source_known` is false for unknown and local origins:
/// the tab must say so plainly instead of offering a check
/// it cannot run. Checking itself stays user-triggered and
/// is not part of this module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSourceInfo {
    pub name: String,
    pub path: String,
    pub projector_path: Option<String>,
    pub origin: ModelOrigin,
    pub projector_origin: Option<ModelOrigin>,
    pub source_known: bool,
}

// --- paths and config ---

#[derive(Debug, Clone)]
struct AcquisitionPaths {
    model_dir: PathBuf,
    registry_path: PathBuf,
    base_url: Option<String>,
    token: Option<String>,
    available_bytes_override: Option<u64>,
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("~"))
}

fn expand_home(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        home_dir().join(rest)
    } else if path == "~" {
        home_dir()
    } else {
        PathBuf::from(path)
    }
}

/// Model dir from the top-level `model_dir` key of
/// ~/.config/falcon/config.toml, else `<data dir>/models`.
/// Registry next to the other GUI stores. The token and the
/// base URL override come from the environment the app was
/// launched with (HF_TOKEN, and the same FALCON_HF_BASE_URL
/// test seam the CLI has), never from IPC.
fn resolve_paths() -> AcquisitionPaths {
    let data_dir = crate::session::falcon_data_dir();
    let config_model_dir = std::fs::read_to_string(home_dir().join(".config/falcon/config.toml"))
        .ok()
        .and_then(|text| {
            let mut in_section = false;
            for line in text.lines() {
                let line = line.trim();
                if line.starts_with('[') {
                    in_section = true;
                    continue;
                }
                if !in_section && line.starts_with("model_dir") {
                    let value = line.split_once('=')?.1.trim();
                    let value = value.trim_matches('"').trim_matches('\'');
                    if !value.is_empty() {
                        return Some(value.to_string());
                    }
                }
            }
            None
        });
    AcquisitionPaths {
        model_dir: config_model_dir
            .map(|dir| expand_home(&dir))
            .unwrap_or_else(|| data_dir.join("models")),
        registry_path: data_dir.join("registry.toml"),
        base_url: std::env::var("FALCON_HF_BASE_URL")
            .ok()
            .filter(|v| !v.is_empty()),
        token: std::env::var("HF_TOKEN").ok().filter(|v| !v.is_empty()),
        available_bytes_override: None,
    }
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

// --- validation ---

fn check_repo(repo: &str) -> Result<String, String> {
    let repo = repo.trim();
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2
        || parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == "..")
        || repo.contains('\\')
    {
        return Err(format!("bad repo '{repo}': expected 'owner/repo'"));
    }
    Ok(repo.to_string())
}

fn check_file(file: &str) -> Result<String, String> {
    let file = file.trim();
    if file.to_ascii_lowercase().ends_with(".safetensors") {
        return Err(format!(
            "'{file}' is a SafeTensors model, which FALCON does not run yet. \
             FALCON runs GGUF models: pull the .gguf file from this repo instead."
        ));
    }
    if file.is_empty() || !file.ends_with(".gguf") || file.contains('/') || file.contains('\\') {
        return Err(format!(
            "bad file '{file}': expected a file name ending in '.gguf'"
        ));
    }
    Ok(file.to_string())
}

fn check_revision(revision: Option<&str>) -> Result<String, String> {
    match revision.map(|r| r.trim()).filter(|r| !r.is_empty()) {
        None => Ok("main".to_string()),
        Some(revision) => {
            if revision == "."
                || revision == ".."
                || revision.contains('/')
                || revision.contains('\\')
                || revision
                    .chars()
                    .any(|c| c.is_whitespace() || c.is_control())
            {
                Err(format!(
                    "bad revision '{revision}': expected a branch, tag or commit name without slashes or spaces"
                ))
            } else {
                Ok(revision.to_string())
            }
        }
    }
}

/// Validate a pull request and build per-file progress. The
/// projector name must carry `mmproj`, refused up front
/// rather than after gigabytes land.
fn validate_request(request: &PullStartRequest) -> Result<Vec<FileProgress>, String> {
    let repo = check_repo(&request.model.repo)?;
    let file = check_file(&request.model.file)?;
    let revision = check_revision(request.model.revision.as_deref())?;
    if file.to_ascii_lowercase().contains("mmproj") {
        return Err(format!(
            "'{file}' looks like a vision projector (mmproj), not a language model; \
             pull it as the projector half of a pair"
        ));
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
    if let Some(projector) = &request.projector {
        let repo = check_repo(&projector.repo)?;
        let file = check_file(&projector.file)?;
        let revision = check_revision(projector.revision.as_deref())?;
        if !file.to_ascii_lowercase().contains("mmproj") {
            return Err(format!(
                "projector file '{file}' does not look like a vision projector: \
                 expected an mmproj GGUF file name"
            ));
        }
        if file == files[0].file {
            return Err("model and projector cannot be the same file".to_string());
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

fn safetensors_refusal(path: &Path) -> String {
    format!(
        "'{}' is a SafeTensors model, which FALCON does not run yet. \
         FALCON runs GGUF models: download the GGUF version of this \
         model, or convert the SafeTensors file to GGUF first, then \
         import the .gguf file.",
        path.display()
    )
}

/// GGUF magic check with the plain SafeTensors refusal, by
/// name or by header shape (8-byte LE header length, then a
/// JSON object). Mirrors falcon-models formats::identify.
fn identify_gguf(path: &Path) -> Result<(), String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        return Err(safetensors_refusal(path));
    }
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut head = [0u8; 9];
    let mut read = 0usize;
    while read < head.len() {
        match file.read(&mut head[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) => return Err(format!("cannot read '{}': {e}", path.display())),
        }
    }
    if read < 4 {
        return Err(format!(
            "file '{}' is too small to be a model",
            path.display()
        ));
    }
    if &head[..4] == b"GGUF" {
        return Ok(());
    }
    if read >= 9 && head[8] == b'{' {
        let header_len = u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8]));
        let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if header_len > 0 && header_len <= 100 * 1024 * 1024 && file_len >= 8 + header_len {
            return Err(safetensors_refusal(path));
        }
    }
    Err(format!(
        "file '{}' has unknown format (magic bytes {:02x?}, expected GGUF)",
        path.display(),
        &head[..4]
    ))
}

fn is_projector_name(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.to_ascii_lowercase().contains("mmproj"))
}

// --- disk precheck ---

/// Free bytes for the filesystem holding `dir`, via df, the
/// same approach as api::storage_info. GNU df first, then
/// POSIX df -Pk. `None` where neither answers (Windows
/// today): the precheck then says unknown instead of
/// guessing, and the pull proceeds without a guarantee.
fn available_bytes_for(dir: &Path) -> Option<u64> {
    let mut ancestor = dir;
    let existing = loop {
        if ancestor.exists() {
            break ancestor;
        }
        ancestor = ancestor.parent()?;
    };
    if let Ok(out) = std::process::Command::new("df")
        .arg("-k")
        .arg("--output=avail")
        .arg(existing)
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(kb) = text
            .lines()
            .nth(1)
            .and_then(|row| row.trim().parse::<u64>().ok())
        {
            return Some(kb * 1024);
        }
    }
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(existing)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let row = text.lines().nth(1)?;
    // Filesystem 1024-blocks Used Available Capacity Mounted
    let kb: u64 = row.split_whitespace().nth(3)?.parse().ok()?;
    Some(kb * 1024)
}

fn disk_precheck(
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

// --- SHA-256 (FIPS 180-4), for source recording ---

struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        while !data.is_empty() {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.block_len != 56 {
            self.update(&[0]);
        }
        // Append the length without counting it in total_len:
        // feed it through the block buffer directly.
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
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
            self.state[0],
            self.state[1],
            self.state[2],
            self.state[3],
            self.state[4],
            self.state[5],
            self.state[6],
            self.state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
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
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// SHA-256 of a file, streaming, cancellable between chunks.
fn sha256_of_file(path: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(
                "download cancelled; the partial file was kept, resume to continue".to_string(),
            );
        }
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    Ok(to_hex(&sha.finish()))
}

// --- registry.toml, preserving what we do not understand ---

/// One `[[models]]` block as raw lines. Writes replace only
/// the keys this module owns and keep every other line, so
/// fields added by newer core versions survive a GUI pull.
/// This is deliberately not api::render_registry, which
/// rewrites entries down to name/path/format and would drop
/// pull sources and projector pairings.
#[derive(Debug, Clone, Default)]
struct RawEntry {
    lines: Vec<String>,
}

impl RawEntry {
    fn get(&self, key: &str) -> Option<String> {
        self.lines.iter().find_map(|line| {
            let (k, value) = line.trim().split_once('=')?;
            if k.trim() != key {
                return None;
            }
            Some(toml_unquote(value.trim()))
        })
    }

    fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.parse().ok())
    }

    fn name(&self) -> String {
        self.get("name").unwrap_or_default()
    }

    fn set(&mut self, key: &str, value: Option<String>) {
        self.lines.retain(|line| {
            line.trim()
                .split_once('=')
                .is_none_or(|(k, _)| k.trim() != key)
        });
        if let Some(value) = value {
            self.lines.push(format!("{key} = {}", toml_quote(&value)));
        }
    }

    fn set_u64(&mut self, key: &str, value: Option<u64>) {
        self.lines.retain(|line| {
            line.trim()
                .split_once('=')
                .is_none_or(|(k, _)| k.trim() != key)
        });
        if let Some(value) = value {
            self.lines.push(format!("{key} = {value}"));
        }
    }
}

fn toml_quote(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn toml_unquote(value: &str) -> String {
    let value = value.trim();
    if let Some(inner) = value.strip_prefix('"').and_then(|v| v.strip_suffix('"')) {
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => out.push(other),
                    None => {}
                }
            } else {
                out.push(ch);
            }
        }
        out
    } else {
        value.trim_matches('\'').to_string()
    }
}

struct RawRegistry {
    preamble: Vec<String>,
    entries: Vec<RawEntry>,
}

fn parse_registry(text: &str) -> RawRegistry {
    let mut registry = RawRegistry {
        preamble: Vec::new(),
        entries: Vec::new(),
    };
    let mut current: Option<RawEntry> = None;
    for line in text.lines() {
        if line.trim() == "[[models]]" {
            if let Some(entry) = current.take() {
                registry.entries.push(entry);
            }
            current = Some(RawEntry::default());
            continue;
        }
        match &mut current {
            Some(entry) => {
                if !line.trim().is_empty() {
                    entry.lines.push(line.to_string());
                }
            }
            None => registry.preamble.push(line.to_string()),
        }
    }
    if let Some(entry) = current.take() {
        registry.entries.push(entry);
    }
    registry
}

fn render_registry(registry: &RawRegistry) -> String {
    let mut out = String::new();
    for line in &registry.preamble {
        out.push_str(line);
        out.push('\n');
    }
    for entry in &registry.entries {
        out.push_str("[[models]]\n");
        for line in &entry.lines {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

/// The same advisory lock file the core registry takes
/// (`registry.toml.lock`, create-new, stale after 30 s), so
/// a GUI pull and a CLI registration cannot interleave.
struct RegistryLock {
    lock_path: PathBuf,
    token: String,
}

static LOCK_COUNTER: AtomicU64 = AtomicU64::new(0);

impl RegistryLock {
    fn acquire(registry_path: &Path) -> Result<Self, String> {
        if let Some(parent) = registry_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create registry folder: {e}"))?;
        }
        let mut lock_name = registry_path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default();
        lock_name.push(".lock");
        let lock_path = registry_path.with_file_name(lock_name);
        let token = format!(
            "{}-{}",
            std::process::id(),
            LOCK_COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match std::fs::OpenOptions::new()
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
                    let stale = std::fs::metadata(&lock_path)
                        .and_then(|m| m.modified())
                        .and_then(|modified| modified.elapsed().map_err(std::io::Error::other))
                        .is_ok_and(|age| age >= Duration::from_secs(30));
                    if stale {
                        let _ = std::fs::remove_file(&lock_path);
                        continue;
                    }
                    if std::time::Instant::now() >= deadline {
                        return Err(format!(
                            "timed out waiting for the lock on {}; \
                             another falcon process may be writing it",
                            registry_path.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => return Err(format!("cannot lock the registry: {e}")),
            }
        }
    }
}

impl Drop for RegistryLock {
    fn drop(&mut self) {
        if std::fs::read_to_string(&self.lock_path).is_ok_and(|text| text == self.token) {
            let _ = std::fs::remove_file(&self.lock_path);
        }
    }
}

/// Load, change and save the registry under its lock, with
/// an atomic rename. The closure sees the file as it is now.
fn update_registry<T>(
    registry_path: &Path,
    change: impl FnOnce(&mut RawRegistry) -> Result<T, String>,
) -> Result<T, String> {
    let _lock = RegistryLock::acquire(registry_path)?;
    let text = match std::fs::read_to_string(registry_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("cannot read the registry: {e}")),
    };
    let mut registry = parse_registry(&text);
    let out = change(&mut registry)?;
    let rendered = render_registry(&registry);
    let tmp = registry_path.with_extension(format!(
        "toml.tmp-{}-{}",
        std::process::id(),
        LOCK_COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::write(&tmp, rendered)
        .and_then(|_| std::fs::rename(&tmp, registry_path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("cannot save the registry: {e}")
        })?;
    Ok(out)
}

fn read_registry_entries(registry_path: &Path) -> Vec<RawEntry> {
    std::fs::read_to_string(registry_path)
        .map(|text| parse_registry(&text).entries)
        .unwrap_or_default()
}

/// Origin from stored flat fields, backfilling older
/// entries: a parseable legacy `source` is a pull with
/// unrecorded revision and checksum; no source at all is
/// unknown. Same rules as the core registry.
fn origin_from_entry(entry: &RawEntry, prefix: &str) -> ModelOrigin {
    let get = |suffix: &str| entry.get(&format!("{prefix}{suffix}"));
    match get("origin").as_deref() {
        Some("local") => return ModelOrigin::LocalImport,
        Some("unknown") => return ModelOrigin::Unknown,
        _ => {}
    }
    if let (Some(repo), Some(file)) = (get("source_repo"), get("source_file")) {
        return ModelOrigin::Pull {
            source: PullSource {
                repo,
                file,
                revision: get("source_revision"),
                etag: get("source_etag"),
                sha256: get("source_sha256"),
                size_bytes: entry.get_u64(&format!("{prefix}source_size_bytes")),
            },
        };
    }
    if let Some(spec) = get("source") {
        let parts: Vec<&str> = spec.split('/').collect();
        if parts.len() == 3 && parts[2].ends_with(".gguf") {
            return ModelOrigin::Pull {
                source: PullSource {
                    repo: format!("{}/{}", parts[0], parts[1]),
                    file: parts[2].to_string(),
                    revision: None,
                    etag: None,
                    sha256: None,
                    size_bytes: None,
                },
            };
        }
    }
    ModelOrigin::Unknown
}

/// Write origin fields onto an entry under `prefix`
/// ("" for the model, "projector_" for the projector).
/// `unknown` is written explicitly: recorded as unknown is
/// different from a file too old to say.
fn write_origin(entry: &mut RawEntry, prefix: &str, origin: &ModelOrigin) {
    let pull = origin.pull_source();
    entry.set(&format!("{prefix}source"), pull.map(|s| s.spec()));
    entry.set(
        &format!("{prefix}origin"),
        Some(origin.kind_str().to_string()),
    );
    entry.set(
        &format!("{prefix}source_repo"),
        pull.map(|s| s.repo.clone()),
    );
    entry.set(
        &format!("{prefix}source_file"),
        pull.map(|s| s.file.clone()),
    );
    entry.set(
        &format!("{prefix}source_revision"),
        pull.and_then(|s| s.revision.clone()),
    );
    entry.set(
        &format!("{prefix}source_etag"),
        pull.and_then(|s| s.etag.clone()),
    );
    entry.set(
        &format!("{prefix}source_sha256"),
        pull.and_then(|s| s.sha256.clone()),
    );
    entry.set_u64(
        &format!("{prefix}source_size_bytes"),
        pull.and_then(|s| s.size_bytes),
    );
}

fn clear_projector_fields(entry: &mut RawEntry) {
    entry.set("projector_path", None);
    entry.set("projector_source", None);
    entry.set("projector_origin", None);
    entry.set("projector_source_repo", None);
    entry.set("projector_source_file", None);
    entry.set("projector_source_revision", None);
    entry.set("projector_source_etag", None);
    entry.set("projector_source_sha256", None);
    entry.set_u64("projector_source_size_bytes", None);
}

/// Register or update one entry with its origins. An
/// existing entry of the same name must point at the same
/// model path; its unknown lines are preserved.
#[allow(clippy::too_many_arguments)]
fn register_entry(
    registry: &mut RawRegistry,
    name: &str,
    model_path: &Path,
    projector_path: Option<&Path>,
    origin: &ModelOrigin,
    projector_origin: Option<&ModelOrigin>,
    replace_projector: bool,
) -> Result<(), String> {
    let index = registry.entries.iter().position(|e| e.name() == name);
    let entry = match index {
        Some(index) => {
            let existing_path = registry.entries[index].get("path").unwrap_or_default();
            if Path::new(&existing_path) != model_path {
                return Err(format!(
                    "model '{name}' is already registered at '{existing_path}'"
                ));
            }
            &mut registry.entries[index]
        }
        None => {
            registry.entries.push(RawEntry::default());
            registry.entries.last_mut().expect("just pushed")
        }
    };
    entry.set("name", Some(name.to_string()));
    entry.set("path", Some(model_path.display().to_string()));
    entry.set("format", Some("gguf".to_string()));
    write_origin(entry, "", origin);
    match projector_path {
        Some(projector) => {
            entry.set("projector_path", Some(projector.display().to_string()));
            write_origin(
                entry,
                "projector_",
                projector_origin.unwrap_or(&ModelOrigin::Unknown),
            );
        }
        None => {
            if replace_projector {
                clear_projector_fields(entry);
            }
            // Otherwise an existing pairing stays: re-pulling
            // the model half alone does not unpair it.
        }
    }
    Ok(())
}

fn source_list(paths: &AcquisitionPaths) -> Vec<ModelSourceInfo> {
    read_registry_entries(&paths.registry_path)
        .iter()
        .filter(|entry| !entry.name().is_empty())
        .map(|entry| {
            let origin = origin_from_entry(entry, "");
            let projector_path = entry.get("projector_path");
            let projector_origin = projector_path
                .as_ref()
                .map(|_| origin_from_entry(entry, "projector_"));
            ModelSourceInfo {
                name: entry.name(),
                path: entry.get("path").unwrap_or_default(),
                projector_path,
                source_known: origin.pull_source().is_some(),
                origin,
                projector_origin,
            }
        })
        .collect()
}

// --- download engine (sidecar-compatible with the CLI) ---

#[derive(Debug, Clone, Default)]
struct PartMeta {
    url: String,
    total: Option<u64>,
    etag: Option<String>,
    last_modified: Option<String>,
    sha256: Option<String>,
}

fn store_sidecar(path: &Path, meta: &PartMeta) -> Result<(), String> {
    let mut text = String::from("v=1\n");
    let mut line = |key: &str, value: &str| {
        text.push_str(key);
        text.push('=');
        text.push_str(&value.replace(['\r', '\n'], " "));
        text.push('\n');
    };
    line("url", &meta.url);
    if let Some(total) = meta.total {
        line("total", &total.to_string());
    }
    if let Some(etag) = &meta.etag {
        line("etag", etag);
    }
    if let Some(modified) = &meta.last_modified {
        line("last_modified", modified);
    }
    if let Some(sha256) = &meta.sha256 {
        line("sha256", sha256);
    }
    std::fs::write(path, text).map_err(|e| format!("cannot write '{}': {e}", path.display()))
}

fn load_sidecar(path: &Path) -> Option<PartMeta> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut meta = PartMeta::default();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim().to_string();
        if value.is_empty() {
            continue;
        }
        match key {
            "url" => meta.url = value,
            "total" => meta.total = value.parse().ok(),
            "etag" => meta.etag = Some(value),
            "last_modified" => meta.last_modified = Some(value),
            "sha256" => meta.sha256 = Some(value),
            _ => {}
        }
    }
    if meta.url.is_empty() {
        None
    } else {
        Some(meta)
    }
}

// Same TLS setup as the CLI pull in falcon-models: trust the
// platform certificate store, not only Mozilla roots. Without
// this, Hugging Face fails certificate checks on machines
// whose network or system store differs from the bundled
// roots, and the pull never gets a first byte.
pub(crate) fn http_agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .tls_config(tls)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .http_status_as_error(false)
            .build(),
    )
}

fn header_str(response: &ureq::http::Response<ureq::Body>, name: &str) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn header_u64(response: &ureq::http::Response<ureq::Body>, name: &str) -> Option<u64> {
    header_str(response, name).and_then(|v| v.parse().ok())
}

fn sha256_header(response: &ureq::http::Response<ureq::Body>) -> Option<String> {
    let value = header_str(response, "x-checksum-sha256")?;
    let value = value.trim().trim_matches('"');
    if value.len() == 64 && value.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(value.to_ascii_lowercase())
    } else {
        None
    }
}

fn http_status_error(status: u16, repo: &str, file: &str) -> String {
    match status {
        404 => format!("model not found on Hugging Face: '{repo}/{file}' (HTTP 404)"),
        401 | 403 => format!(
            "Hugging Face refused access to '{repo}/{file}' (HTTP {status}): \
             the repo may not exist, or it may be gated, set HF_TOKEN"
        ),
        _ => format!("download of '{repo}/{file}' failed (HTTP {status})"),
    }
}

struct RemoteInfo {
    size_bytes: Option<u64>,
    etag: Option<String>,
}

fn remote_info(paths: &AcquisitionPaths, target: &FileProgress) -> Result<RemoteInfo, String> {
    let base = paths.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL);
    let url = format!(
        "{base}/{}/resolve/{}/{}",
        target.repo, target.revision, target.file
    );
    let mut request = http_agent()
        .head(&url)
        .header("User-Agent", "falcon-gui")
        .header("Accept-Encoding", "identity");
    if let Some(token) = paths.token.as_deref().filter(|t| !t.is_empty()) {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request.call().map_err(|e| {
        format!(
            "size check for '{}/{}' failed: {e}",
            target.repo, target.file
        )
    })?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(http_status_error(status, &target.repo, &target.file));
    }
    Ok(RemoteInfo {
        size_bytes: header_u64(&response, "x-linked-size")
            .or_else(|| header_u64(&response, "content-length")),
        etag: header_str(&response, "etag").or_else(|| header_str(&response, "x-linked-etag")),
    })
}

struct DownloadOutcome {
    path: PathBuf,
    size_bytes: u64,
    revision: String,
    etag: Option<String>,
    sha256: String,
    resumed_from_bytes: u64,
}

fn part_bytes(model_dir: &Path, file: &str) -> u64 {
    std::fs::metadata(model_dir.join(format!("{file}.part")))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Download one file with resume, cancel and verification.
/// `on_progress(got, total)` fires per chunk; the total is
/// reported through `on_total_known` before the body streams
/// so the caller can refuse on disk space. The finished
/// file is hashed before rename, so the outcome always
/// carries the SHA-256 to record.
#[allow(clippy::too_many_arguments)]
fn download_one(
    paths: &AcquisitionPaths,
    target: &FileProgress,
    discard_part: bool,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
    on_total_known: &mut dyn FnMut(Option<u64>, u64) -> Result<(), String>,
) -> Result<DownloadOutcome, String> {
    let dest = paths.model_dir.join(&target.file);
    let temp = paths.model_dir.join(format!("{}.part", target.file));
    let sidecar = paths.model_dir.join(format!("{}.part.meta", target.file));
    let base = paths.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL);
    let url = format!(
        "{base}/{}/resolve/{}/{}",
        target.repo, target.revision, target.file
    );
    if cancel.load(Ordering::SeqCst) {
        return Err("download cancelled; resume to continue".to_string());
    }
    if discard_part {
        let _ = std::fs::remove_file(&temp);
        let _ = std::fs::remove_file(&sidecar);
    }
    let mut resumed = part_bytes(&paths.model_dir, &target.file);
    let mut meta = if resumed > 0 {
        load_sidecar(&sidecar)
    } else {
        let _ = std::fs::remove_file(&sidecar);
        None
    };
    if resumed > 0 {
        let usable = match &meta {
            Some(m) => m.url == url && m.total.map(|total| resumed <= total).unwrap_or(true),
            None => false,
        };
        if !usable {
            let _ = std::fs::remove_file(&temp);
            let _ = std::fs::remove_file(&sidecar);
            resumed = 0;
            meta = None;
        }
    }
    let resumed_from_bytes = resumed;
    let complete = resumed > 0
        && meta
            .as_ref()
            .and_then(|m| m.total)
            .is_some_and(|total| total == resumed);
    let mut total: Option<u64> = if complete {
        meta.as_ref().and_then(|m| m.total)
    } else {
        None
    };

    if !complete {
        let mut attempt = 0;
        loop {
            attempt += 1;
            if cancel.load(Ordering::SeqCst) {
                return Err(
                    "download cancelled; the partial file was kept, resume to continue".to_string(),
                );
            }
            let mut request = http_agent()
                .get(&url)
                .header("User-Agent", "falcon-gui")
                .header("Accept-Encoding", "identity");
            if resumed > 0 {
                request = request.header("Range", format!("bytes={resumed}-"));
                if let Some(validator) = meta.as_ref().and_then(|m| match &m.etag {
                    Some(etag) if !etag.starts_with("W/") => Some(etag.clone()),
                    _ => m.last_modified.clone(),
                }) {
                    request = request.header("If-Range", validator);
                }
            }
            if let Some(token) = paths.token.as_deref().filter(|t| !t.is_empty()) {
                request = request.header("Authorization", format!("Bearer {token}"));
            }
            let mut response = request.call().map_err(|e| {
                format!(
                    "download of '{}/{}' failed: {e}; resume to continue",
                    target.repo, target.file
                )
            })?;
            let status = response.status().as_u16();
            if status == 416 && resumed > 0 && attempt < 2 {
                // Partial file longer than the remote file:
                // stale bytes, restart from zero once.
                let _ = std::fs::remove_file(&temp);
                let _ = std::fs::remove_file(&sidecar);
                resumed = 0;
                meta = None;
                continue;
            }
            if !(200..300).contains(&status) {
                return Err(http_status_error(status, &target.repo, &target.file));
            }
            if resumed > 0 && status == 206 {
                let range_ok = header_str(&response, "content-range")
                    .and_then(|value| {
                        let value = value.strip_prefix("bytes ")?.to_string();
                        let (range, total) = value.split_once('/')?;
                        let (start, _) = range.split_once('-')?;
                        Some((start.parse::<u64>().ok()?, total.parse::<u64>().ok()?))
                    })
                    .is_some_and(|(start, range_total)| start == resumed && range_total >= resumed);
                if !range_ok {
                    if attempt >= 2 {
                        return Err(
                            "server answered the resume request in an unexpected way".to_string()
                        );
                    }
                    let _ = std::fs::remove_file(&temp);
                    let _ = std::fs::remove_file(&sidecar);
                    resumed = 0;
                    meta = None;
                    continue;
                }
                total = header_str(&response, "content-range")
                    .and_then(|value| value.rsplit('/').next().and_then(|t| t.parse::<u64>().ok()));
                let known = meta.clone().unwrap_or_default();
                let merged = PartMeta {
                    url: url.clone(),
                    total,
                    etag: header_str(&response, "etag").or(known.etag),
                    last_modified: header_str(&response, "last-modified").or(known.last_modified),
                    sha256: sha256_header(&response).or(known.sha256),
                };
                store_sidecar(&sidecar, &merged)?;
                meta = Some(merged);
            } else {
                if resumed > 0 {
                    // 200 despite Range: whole file from the
                    // start, never splice onto the partial.
                    let _ = std::fs::remove_file(&temp);
                    resumed = 0;
                }
                total = header_u64(&response, "content-length")
                    .or_else(|| header_u64(&response, "x-linked-size"));
                let fresh = PartMeta {
                    url: url.clone(),
                    total,
                    etag: header_str(&response, "etag"),
                    last_modified: header_str(&response, "last-modified"),
                    sha256: sha256_header(&response),
                };
                store_sidecar(&sidecar, &fresh)?;
                meta = Some(fresh);
            }
            on_total_known(total, resumed)?;
            if cancel.load(Ordering::SeqCst) {
                return Err(
                    "download cancelled; the partial file was kept, resume to continue".to_string(),
                );
            }
            // Stream to the partial file.
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(resumed > 0)
                .truncate(resumed == 0)
                .open(&temp)
                .map_err(|e| format!("cannot write '{}': {e}", temp.display()))?;
            let mut reader = response.body_mut().as_reader();
            let mut buf = vec![0u8; CHUNK_BYTES];
            let mut downloaded = resumed;
            loop {
                if cancel.load(Ordering::SeqCst) {
                    let _ = file.flush();
                    return Err(
                        "download cancelled; the partial file was kept, resume to continue"
                            .to_string(),
                    );
                }
                let n = reader.read(&mut buf).map_err(|e| {
                    format!("download failed while reading the body: {e}; resume to continue")
                })?;
                if n == 0 {
                    break;
                }
                file.write_all(&buf[..n])
                    .map_err(|e| format!("cannot write '{}': {e}", temp.display()))?;
                downloaded += n as u64;
                on_progress(downloaded, total);
            }
            file.flush()
                .map_err(|e| format!("cannot write '{}': {e}", temp.display()))?;
            break;
        }
    }

    if let Some(total) = total {
        let got = part_bytes(&paths.model_dir, &target.file);
        if got != total {
            return Err(format!(
                "download incomplete: got {got} of {total} bytes; resume to continue"
            ));
        }
    }
    if let Err(e) = identify_gguf(&temp) {
        let _ = std::fs::remove_file(&temp);
        let _ = std::fs::remove_file(&sidecar);
        return Err(format!("downloaded file is not a GGUF model: {e}"));
    }
    let sha256 = sha256_of_file(&temp, cancel)?;
    if let Some(expected) = meta.as_ref().and_then(|m| m.sha256.clone()) {
        if expected != sha256 {
            let _ = std::fs::remove_file(&temp);
            let _ = std::fs::remove_file(&sidecar);
            return Err(
                "downloaded file failed its SHA-256 checksum; it was deleted, pull again"
                    .to_string(),
            );
        }
    }
    let size_bytes = part_bytes(&paths.model_dir, &target.file);
    let etag = meta.as_ref().and_then(|m| m.etag.clone());
    std::fs::rename(&temp, &dest)
        .map_err(|e| format!("cannot move the download into place: {e}"))?;
    let _ = std::fs::remove_file(&sidecar);
    Ok(DownloadOutcome {
        path: dest,
        size_bytes,
        revision: target.revision.clone(),
        etag,
        sha256,
        resumed_from_bytes,
    })
}

/// Park a finished half back as a resumable partial, the
/// pair rollback step. Same sidecar shape the CLI writes.
fn park_as_part(paths: &AcquisitionPaths, target: &FileProgress, outcome: &DownloadOutcome) {
    let temp = paths.model_dir.join(format!("{}.part", target.file));
    let sidecar = paths.model_dir.join(format!("{}.part.meta", target.file));
    if std::fs::rename(&outcome.path, &temp).is_ok() {
        let base = paths.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL);
        let _ = store_sidecar(
            &sidecar,
            &PartMeta {
                url: format!(
                    "{base}/{}/resolve/{}/{}",
                    target.repo, outcome.revision, target.file
                ),
                total: Some(outcome.size_bytes),
                etag: outcome.etag.clone(),
                last_modified: None,
                sha256: Some(outcome.sha256.clone()),
            },
        );
    }
}

// --- job store ---

struct JobEntry {
    snapshot: PullJobSnapshot,
    request: PullStartRequest,
    paths: AcquisitionPaths,
    owner: String,
    cancel: Arc<AtomicBool>,
    running: bool,
}

#[derive(Clone, Default)]
struct JobStore {
    jobs: Arc<Mutex<BTreeMap<String, JobEntry>>>,
    counter: Arc<AtomicU64>,
}

static GLOBAL_STORE: std::sync::OnceLock<JobStore> = std::sync::OnceLock::new();

fn global_store() -> JobStore {
    GLOBAL_STORE.get_or_init(JobStore::default).clone()
}

fn start_job(
    store: &JobStore,
    paths: AcquisitionPaths,
    owner: &str,
    request: PullStartRequest,
) -> Result<PullJobSnapshot, String> {
    let files = validate_request(&request)?;
    let mut jobs = store.jobs.lock().unwrap_or_else(|e| e.into_inner());
    for entry in jobs.values() {
        if entry.running
            && (entry.request.model.file == request.model.file
                || entry
                    .request
                    .projector
                    .as_ref()
                    .is_some_and(|p| p.file == request.model.file)
                || request.projector.as_ref().is_some_and(|p| {
                    p.file == entry.request.model.file
                        || entry
                            .request
                            .projector
                            .as_ref()
                            .is_some_and(|other| other.file == p.file)
                }))
        {
            return Err(format!(
                "a pull for '{}' is already running (job {})",
                request.model.file, entry.snapshot.id
            ));
        }
    }
    let n = store.counter.fetch_add(1, Ordering::SeqCst);
    let id = format!("pull-{}-{n}", now_unix());
    let snapshot = PullJobSnapshot {
        id: id.clone(),
        state: "queued".to_string(),
        model: request.model.clone(),
        projector: request.projector.clone(),
        force: request.force,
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
            request,
            paths,
            owner: owner.to_string(),
            cancel: Arc::new(AtomicBool::new(false)),
            running: true,
        },
    );
    drop(jobs);
    spawn_job(store, id, true);
    Ok(snapshot)
}

fn spawn_job(store: &JobStore, id: String, first_attempt: bool) {
    let store = store.clone();
    std::thread::spawn(move || {
        let (request, paths, cancel, mut snapshot) = {
            let jobs = store.jobs.lock().unwrap_or_else(|e| e.into_inner());
            match jobs.get(&id) {
                Some(entry) => (
                    entry.request.clone(),
                    entry.paths.clone(),
                    Arc::clone(&entry.cancel),
                    entry.snapshot.clone(),
                ),
                None => return,
            }
        };
        let discard_parts = first_attempt && request.force;
        let progress_store = store.clone();
        let progress_id = id.clone();
        let mut progress = move |snapshot: &mut PullJobSnapshot| {
            if let Ok(mut jobs) = progress_store.jobs.lock() {
                if let Some(entry) = jobs.get_mut(&progress_id) {
                    let mut next = snapshot.clone();
                    next.id = entry.snapshot.id.clone();
                    next.created_unix = entry.snapshot.created_unix;
                    next.updated_unix = now_unix();
                    entry.snapshot = next;
                }
            }
        };
        let result = execute_pull(
            &paths,
            &request,
            &id,
            discard_parts,
            &cancel,
            &mut snapshot,
            &mut progress,
        );
        match result {
            Ok(()) => {
                snapshot.state = "completed".to_string();
                snapshot.error = None;
                snapshot.resumable = false;
                snapshot.percent = Some(100.0);
            }
            Err(failure) => {
                snapshot.state = if failure.cancelled {
                    "cancelled".to_string()
                } else {
                    "failed".to_string()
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
        if let Ok(mut jobs) = store.jobs.lock() {
            if let Some(entry) = jobs.get_mut(&id) {
                entry.snapshot = snapshot;
                entry.running = false;
            }
        }
    });
}

fn get_job(store: &JobStore, owner: &str, id: &str) -> Result<PullJobSnapshot, String> {
    store
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(id)
        .filter(|entry| entry.owner == owner)
        .map(|entry| entry.snapshot.clone())
        .ok_or_else(|| format!("unknown pull job '{id}'"))
}

fn list_jobs(store: &JobStore, owner: &str) -> Vec<PullJobSnapshot> {
    let mut out: Vec<PullJobSnapshot> = store
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|entry| entry.owner == owner)
        .map(|entry| entry.snapshot.clone())
        .collect();
    out.sort_by_key(|s| (s.created_unix, s.id.clone()));
    out
}

fn cancel_job(store: &JobStore, owner: &str, id: &str) -> Result<PullJobSnapshot, String> {
    let mut jobs = store.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let entry = jobs
        .get_mut(id)
        .filter(|entry| entry.owner == owner)
        .ok_or_else(|| format!("unknown pull job '{id}'"))?;
    if entry.snapshot.is_terminal() || !entry.running {
        return Err(format!(
            "pull job '{id}' is already {} and cannot be cancelled",
            entry.snapshot.state
        ));
    }
    entry.cancel.store(true, Ordering::SeqCst);
    entry.snapshot.cancel_requested = true;
    entry.snapshot.updated_unix = now_unix();
    Ok(entry.snapshot.clone())
}

fn resume_job(store: &JobStore, owner: &str, id: &str) -> Result<PullJobSnapshot, String> {
    let snapshot = {
        let mut jobs = store.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = jobs
            .get_mut(id)
            .filter(|entry| entry.owner == owner)
            .ok_or_else(|| format!("unknown pull job '{id}'"))?;
        if entry.running || !matches!(entry.snapshot.state.as_str(), "cancelled" | "failed") {
            return Err(format!(
                "pull job '{id}' is {} and cannot be resumed",
                entry.snapshot.state
            ));
        }
        entry.cancel = Arc::new(AtomicBool::new(false));
        entry.running = true;
        entry.snapshot.state = "queued".to_string();
        entry.snapshot.cancel_requested = false;
        entry.snapshot.error = None;
        entry.snapshot.resumable = false;
        entry.snapshot.updated_unix = now_unix();
        entry.snapshot.clone()
    };
    spawn_job(store, id.to_string(), false);
    Ok(snapshot)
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

/// One pull attempt. Same contract as the core engine:
/// size-check both halves first, disk precheck, download
/// with progress and cancel, register only when both halves
/// verified, park finished halves and restore force backups
/// on any failure.
#[allow(clippy::too_many_arguments)]
fn execute_pull(
    paths: &AcquisitionPaths,
    request: &PullStartRequest,
    job_id: &str,
    discard_parts: bool,
    cancel: &AtomicBool,
    snapshot: &mut PullJobSnapshot,
    progress: &mut dyn FnMut(&mut PullJobSnapshot),
) -> Result<(), PullFailure> {
    let targets = validate_request(request).map_err(|e| PullFailure::failed(e, false))?;
    snapshot.files = targets.clone();
    snapshot.state = "checkingDisk".to_string();
    progress(snapshot);
    std::fs::create_dir_all(&paths.model_dir).map_err(|e| {
        PullFailure::failed(
            format!(
                "cannot create model folder '{}': {e}",
                paths.model_dir.display()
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
        .map(|t| paths.model_dir.join(&t.file))
        .collect();
    for entry in read_registry_entries(&paths.registry_path) {
        if entry.name() == model_name {
            let existing = entry.get("path").unwrap_or_default();
            if Path::new(&existing) != dests[0] {
                return Err(PullFailure::failed(
                    format!(
                        "model '{model_name}' is already registered at '{existing}'; \
                         remove it first or pull under a different file name"
                    ),
                    false,
                ));
            }
        }
    }
    if !request.force {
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
    let cancelled_early = |snapshot: &PullJobSnapshot| -> PullFailure {
        PullFailure {
            message: "download cancelled before it started".to_string(),
            cancelled: true,
            resumable: snapshot
                .files
                .iter()
                .any(|t| part_bytes(&paths.model_dir, &t.file) > 0),
            disk: None,
        }
    };
    if cancel.load(Ordering::SeqCst) {
        return Err(cancelled_early(snapshot));
    }
    let mut head_sizes: Vec<Option<u64>> = Vec::new();
    let mut head_etags: Vec<Option<String>> = Vec::new();
    for target in &targets {
        let info =
            remote_info(paths, target).map_err(|message| PullFailure::failed(message, true))?;
        head_sizes.push(info.size_bytes);
        head_etags.push(info.etag);
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(cancelled_early(snapshot));
    }
    for (file, size) in snapshot.files.iter_mut().zip(&head_sizes) {
        file.total_bytes = *size;
        file.downloaded_bytes =
            part_bytes(&paths.model_dir, &file.file).min(size.unwrap_or(u64::MAX));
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
    let disk = disk_precheck(&paths.model_dir, required, paths.available_bytes_override);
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

    let mut backups: Vec<Option<PathBuf>> = Vec::new();
    for dest in &dests {
        if request.force && dest.exists() {
            let backup = paths.model_dir.join(format!(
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
    let rollback = |outcomes: &[Option<DownloadOutcome>], backups: &[Option<PathBuf>]| {
        for (index, outcome) in outcomes.iter().enumerate() {
            if let Some(outcome) = outcome {
                park_as_part(paths, &targets[index], outcome);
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
    snapshot.state = "downloading".to_string();
    progress(snapshot);
    for index in 0..targets.len() {
        let target = targets[index].clone();
        snapshot.files[index].state = "downloading".to_string();
        progress(snapshot);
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
                            part_bytes(&paths.model_dir, &t.file)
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
                    snapshot.state = "verifying".to_string();
                }
                progress(snapshot);
            };
            let mut on_total_known = |total: Option<u64>, have: u64| -> Result<(), String> {
                let required =
                    total.map(|total| total.saturating_sub(have).saturating_add(other_remaining));
                let check =
                    disk_precheck(&paths.model_dir, required, paths.available_bytes_override);
                let enough = check.enough;
                if let Ok(mut cell) = disk_cell.lock() {
                    *cell = Some(check.clone());
                }
                if enough == Some(false) {
                    return Err(check.note.clone());
                }
                Ok(())
            };
            download_one(
                paths,
                &target,
                discard_parts,
                cancel,
                &mut on_progress,
                &mut on_total_known,
            )
        };
        match result {
            Ok(outcome) => {
                snapshot.files[index].downloaded_bytes = outcome.size_bytes;
                snapshot.files[index].total_bytes = Some(outcome.size_bytes);
                snapshot.files[index].state = "done".to_string();
                snapshot.downloaded_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
                snapshot.state = "downloading".to_string();
                outcomes[index] = Some(outcome);
                progress(snapshot);
            }
            Err(message) => {
                let disk = disk_cell.lock().ok().and_then(|cell| cell.clone());
                if disk.is_some() {
                    snapshot.disk = disk.clone();
                }
                rollback(&outcomes, &backups);
                return Err(PullFailure {
                    message,
                    cancelled: cancel.load(Ordering::SeqCst),
                    resumable: targets
                        .iter()
                        .any(|t| part_bytes(&paths.model_dir, &t.file) > 0),
                    disk,
                });
            }
        }
    }

    snapshot.state = "registering".to_string();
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
                sha256: Some(outcome.sha256.clone()),
                size_bytes: Some(outcome.size_bytes),
            }
        })
        .collect();
    let origin = ModelOrigin::Pull {
        source: sources[0].clone(),
    };
    let projector_origin = sources.get(1).map(|source| ModelOrigin::Pull {
        source: source.clone(),
    });
    let register_result = update_registry(&paths.registry_path, |registry| {
        register_entry(
            registry,
            &model_name,
            &dests[0],
            dests.get(1).map(|p| p.as_path()),
            &origin,
            projector_origin.as_ref(),
            false,
        )
    });
    match register_result {
        Ok(()) => {
            for backup in backups.iter().flatten() {
                let _ = std::fs::remove_file(backup);
            }
            snapshot.model_name = Some(model_name);
            snapshot.path = Some(dests[0].display().to_string());
            snapshot.projector_path = dests.get(1).map(|p| p.display().to_string());
            snapshot.source = Some(sources[0].clone());
            snapshot.projector_source = sources.get(1).cloned();
            snapshot.downloaded_bytes = snapshot.files.iter().map(|f| f.downloaded_bytes).sum();
            snapshot.total_bytes = Some(snapshot.downloaded_bytes);
            progress(snapshot);
            Ok(())
        }
        Err(message) => {
            rollback(&outcomes, &backups);
            Err(PullFailure::failed(
                format!(
                    "downloaded but could not register: {message}. \
                     The files were kept as resumable partials; fix the cause and resume."
                ),
                true,
            ))
        }
    }
}

// --- local import ---

fn import_local(
    paths: &AcquisitionPaths,
    request: &ImportRequest,
) -> Result<ImportOutcome, String> {
    let model_path = expand_home(request.path.trim());
    let projector_path = request
        .projector_path
        .as_deref()
        .map(|p| expand_home(p.trim()));
    let copy = match request.mode.as_deref() {
        None | Some("registerInPlace") => false,
        Some("copyIntoModelDir") => true,
        Some(other) => {
            return Err(format!(
                "unknown import mode '{other}': expected registerInPlace or copyIntoModelDir"
            ))
        }
    };
    identify_gguf(&model_path)?;
    if is_projector_name(&model_path) {
        return Err(format!(
            "'{}' is a vision projector (mmproj), not a loadable model; \
             import it together with its language model as a pair",
            model_path.display()
        ));
    }
    if let Some(projector) = &projector_path {
        identify_gguf(projector)?;
        if projector == &model_path {
            return Err("a model cannot be its own vision projector".to_string());
        }
        if !is_projector_name(projector) {
            return Err(format!(
                "'{}' does not look like a vision projector: expected an \
                 mmproj GGUF file name",
                projector.display()
            ));
        }
    }
    let name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("file '{}' has no usable model name", model_path.display()))?
        .to_string();
    for entry in read_registry_entries(&paths.registry_path) {
        if entry.name() == name {
            return Err(format!(
                "model '{name}' is already registered at '{}'",
                entry.get("path").unwrap_or_default()
            ));
        }
    }
    let size_bytes = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    let projector_size_bytes = projector_path
        .as_ref()
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0));

    let (final_model, final_projector) = if !copy {
        (model_path.clone(), projector_path.clone())
    } else {
        std::fs::create_dir_all(&paths.model_dir)
            .map_err(|e| format!("cannot create model folder: {e}"))?;
        let dest_model = paths.model_dir.join(
            model_path
                .file_name()
                .ok_or_else(|| "model file has no usable name".to_string())?,
        );
        let dest_projector = match &projector_path {
            Some(projector) => Some(
                paths.model_dir.join(
                    projector
                        .file_name()
                        .ok_or_else(|| "projector file has no usable name".to_string())?,
                ),
            ),
            None => None,
        };
        for dest in std::iter::once(&dest_model).chain(dest_projector.iter()) {
            if dest.exists() {
                return Err(format!(
                    "'{}' already exists in the model folder; \
                     remove it first or import in place",
                    dest.display()
                ));
            }
        }
        let required = size_bytes.saturating_add(projector_size_bytes.unwrap_or(0));
        let disk = disk_precheck(
            &paths.model_dir,
            Some(required),
            paths.available_bytes_override,
        );
        if disk.enough == Some(false) {
            return Err(disk.note);
        }
        let stamp = format!("{}-{}", std::process::id(), now_unix());
        let pairs: Vec<(&Path, &PathBuf)> = std::iter::once((model_path.as_path(), &dest_model))
            .chain(
                projector_path
                    .as_deref()
                    .into_iter()
                    .zip(dest_projector.iter()),
            )
            .collect();
        let mut temps: Vec<PathBuf> = Vec::new();
        let mut renamed: Vec<PathBuf> = Vec::new();
        let copy_result = (|| -> Result<(), String> {
            for (src, dest) in &pairs {
                let temp = paths.model_dir.join(format!(
                    "{}.importing-{stamp}",
                    dest.file_name().unwrap_or_default().to_string_lossy()
                ));
                std::fs::copy(src, &temp)
                    .map_err(|e| format!("cannot copy '{}': {e}", src.display()))?;
                identify_gguf(&temp)?;
                temps.push(temp);
            }
            for (temp, (_, dest)) in temps.iter().zip(&pairs) {
                std::fs::rename(temp, dest)
                    .map_err(|e| format!("cannot move the import into place: {e}"))?;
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
        (dest_model, dest_projector)
    };

    let origin = ModelOrigin::LocalImport;
    let projector_origin = final_projector.as_ref().map(|_| ModelOrigin::LocalImport);
    let register_result = update_registry(&paths.registry_path, |registry| {
        // Re-check under the lock: another process may have
        // registered the name since the check above.
        if registry.entries.iter().any(|e| e.name() == name) {
            return Err(format!("model '{name}' is already registered"));
        }
        register_entry(
            registry,
            &name,
            &final_model,
            final_projector.as_deref(),
            &origin,
            projector_origin.as_ref(),
            true,
        )
    });
    if let Err(e) = register_result {
        if copy {
            let _ = std::fs::remove_file(&final_model);
            if let Some(projector) = &final_projector {
                let _ = std::fs::remove_file(projector);
            }
        }
        return Err(e);
    }
    Ok(ImportOutcome {
        name,
        path: final_model.display().to_string(),
        projector_path: final_projector.map(|p| p.display().to_string()),
        origin,
        projector_origin,
        copied: copy,
        size_bytes,
        projector_size_bytes,
    })
}

// --- Tauri commands ---
//
// All guarded: signed out, each fails before reading or
// writing anything. Pull jobs belong to the account that
// started them; another account cannot see, cancel or
// resume them. The model registry itself is shared, the
// same as model delete today.

/// Start an explicit pull. Request:
/// `{ model: {repo, file, revision?}, projector?: {repo,
/// file, revision?}, force?: bool }`. Returns the first
/// job snapshot; poll falcon_model_pull_get for progress.
#[tauri::command]
pub async fn falcon_model_pull_start(request: PullStartRequest) -> Result<PullJobSnapshot, String> {
    crate::backend::run_guarded_blocking(move |account| {
        start_job(&global_store(), resolve_paths(), &account, request)
    })
    .await
}

#[tauri::command]
pub async fn falcon_model_pull_get(job_id: String) -> Result<PullJobSnapshot, String> {
    crate::backend::run_guarded_blocking(move |account| get_job(&global_store(), &account, &job_id))
        .await
}

#[tauri::command]
pub async fn falcon_model_pull_list() -> Result<Vec<PullJobSnapshot>, String> {
    crate::backend::run_guarded_blocking(move |account| Ok(list_jobs(&global_store(), &account)))
        .await
}

#[tauri::command]
pub async fn falcon_model_pull_cancel(job_id: String) -> Result<PullJobSnapshot, String> {
    crate::backend::run_guarded_blocking(move |account| {
        cancel_job(&global_store(), &account, &job_id)
    })
    .await
}

#[tauri::command]
pub async fn falcon_model_pull_resume(job_id: String) -> Result<PullJobSnapshot, String> {
    crate::backend::run_guarded_blocking(move |account| {
        resume_job(&global_store(), &account, &job_id)
    })
    .await
}

/// Import a local GGUF file, optionally with its mmproj
/// projector. Request: `{ path, projectorPath?, mode? }`
/// with mode registerInPlace (default) or copyIntoModelDir.
/// SafeTensors is refused plainly.
#[tauri::command]
pub async fn falcon_model_import(request: ImportRequest) -> Result<ImportOutcome, String> {
    crate::backend::run_guarded_blocking(move |_account| import_local(&resolve_paths(), &request))
        .await
}

/// Recorded pull sources for every registered model, for
/// the Updates tab. Unknown and local origins are reported
/// as such; nothing is checked over the network here.
#[tauri::command]
pub async fn falcon_model_source_list() -> Result<Vec<ModelSourceInfo>, String> {
    crate::backend::run_guarded_blocking(move |_account| Ok(source_list(&resolve_paths()))).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "falcon-acquisition-test-{tag}-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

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
                    Some(_) if is_failing && method == "GET" => {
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
                        std::thread::sleep(Duration::from_millis(30));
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

    fn test_paths(dir: &Path, base: &str) -> AcquisitionPaths {
        AcquisitionPaths {
            model_dir: dir.join("models"),
            registry_path: dir.join("registry.toml"),
            base_url: Some(base.to_string()),
            token: None,
            available_bytes_override: None,
        }
    }

    fn request(file: &str, projector: Option<&str>) -> PullStartRequest {
        PullStartRequest {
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

    fn wait_terminal(store: &JobStore, owner: &str, id: &str) -> PullJobSnapshot {
        for _ in 0..600 {
            let snapshot = get_job(store, owner, id).expect("job exists");
            if snapshot.is_terminal() {
                return snapshot;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("job {id} did not finish");
    }

    #[test]
    fn sha256_known_answer() {
        let mut sha = Sha256::new();
        sha.update(b"abc");
        assert_eq!(
            to_hex(&sha.finish()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut sha = Sha256::new();
        sha.update(&vec![7u8; 100_000]);
        let mut again = Sha256::new();
        for chunk in vec![7u8; 100_000].chunks(999) {
            again.update(chunk);
        }
        assert_eq!(to_hex(&sha.finish()), to_hex(&again.finish()));
    }

    #[test]
    fn pull_registers_records_source_and_preserves_registry_lines() {
        let dir = temp_dir("pull");
        // Seed a registry with an entry carrying lines this
        // module does not own; they must survive the write.
        std::fs::write(
            dir.join("registry.toml"),
            "[[models]]\nname = \"other\"\npath = \"/tmp/other.gguf\"\nformat = \"gguf\"\nfuture_field = \"keep me\"\n\n",
        )
        .unwrap();
        let body = gguf_body(7, 4096);
        let server = fixture(
            HashMap::from([("model.gguf".to_string(), body.clone())]),
            false,
        );
        let store = JobStore::default();
        let started = start_job(
            &store,
            test_paths(&dir, &server.base),
            "alice",
            request("model.gguf", None),
        )
        .unwrap();
        let done = wait_terminal(&store, "alice", &started.id);
        assert_eq!(done.state, "completed", "{done:?}");
        let source = done.source.expect("source recorded");
        assert_eq!(source.revision.as_deref(), Some("v1"));
        assert_eq!(source.etag.as_deref(), Some("\"etag-model.gguf\""));
        assert_eq!(source.sha256.as_ref().map(|s| s.len()), Some(64));
        let text = std::fs::read_to_string(dir.join("registry.toml")).unwrap();
        assert!(text.contains("future_field = \"keep me\""), "{text}");
        assert!(text.contains("source_repo = \"owner/repo\""), "{text}");
        assert!(text.contains("origin = \"pull\""), "{text}");
        assert_eq!(std::fs::read(dir.join("models/model.gguf")).unwrap(), body);
        // Jobs belong to their account.
        assert!(get_job(&store, "bob", &started.id).is_err());
        assert!(list_jobs(&store, "bob").is_empty());
        assert_eq!(list_jobs(&store, "alice").len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pair_failure_parks_model_and_resume_completes() {
        let dir = temp_dir("pair");
        let server = fixture(
            HashMap::from([
                ("vision.gguf".to_string(), gguf_body(1, 2048)),
                ("mmproj-vision.gguf".to_string(), gguf_body(2, 1024)),
            ]),
            false,
        );
        server
            .failing
            .lock()
            .unwrap()
            .insert("mmproj-vision.gguf".to_string(), true);
        let store = JobStore::default();
        let started = start_job(
            &store,
            test_paths(&dir, &server.base),
            "alice",
            request("vision.gguf", Some("mmproj-vision.gguf")),
        )
        .unwrap();
        let failed = wait_terminal(&store, "alice", &started.id);
        assert_eq!(failed.state, "failed", "{failed:?}");
        assert!(failed.resumable);
        assert!(!dir.join("models/vision.gguf").exists());
        assert!(dir.join("models/vision.gguf.part").exists());
        assert!(source_list(&test_paths(&dir, &server.base)).is_empty());
        server
            .failing
            .lock()
            .unwrap()
            .insert("mmproj-vision.gguf".to_string(), false);
        resume_job(&store, "alice", &started.id).unwrap();
        let done = wait_terminal(&store, "alice", &started.id);
        assert_eq!(done.state, "completed", "{done:?}");
        assert!(done.source.is_some() && done.projector_source.is_some());
        let sources = source_list(&test_paths(&dir, &server.base));
        assert_eq!(sources.len(), 1);
        assert!(sources[0].source_known);
        assert!(sources[0].projector_origin.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_then_resume_and_disk_refusal() {
        let dir = temp_dir("cancel");
        let body = gguf_body(3, 2_000_000);
        let server = fixture(
            HashMap::from([("big.gguf".to_string(), body.clone())]),
            true,
        );
        let store = JobStore::default();
        let started = start_job(
            &store,
            test_paths(&dir, &server.base),
            "alice",
            request("big.gguf", None),
        )
        .unwrap();
        for _ in 0..600 {
            if get_job(&store, "alice", &started.id)
                .unwrap()
                .downloaded_bytes
                > 0
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        cancel_job(&store, "alice", &started.id).unwrap();
        let cancelled = wait_terminal(&store, "alice", &started.id);
        assert_eq!(cancelled.state, "cancelled", "{cancelled:?}");
        assert!(cancelled.resumable);
        resume_job(&store, "alice", &started.id).unwrap();
        let done = wait_terminal(&store, "alice", &started.id);
        assert_eq!(done.state, "completed", "{done:?}");
        assert_eq!(std::fs::read(dir.join("models/big.gguf")).unwrap(), body);
        let _ = std::fs::remove_dir_all(&dir);

        // Disk refusal happens before any byte lands.
        let dir = temp_dir("disk");
        let server = fixture(
            HashMap::from([("model.gguf".to_string(), gguf_body(7, 4096))]),
            false,
        );
        let mut paths = test_paths(&dir, &server.base);
        paths.available_bytes_override = Some(16);
        let store = JobStore::default();
        let started = start_job(&store, paths, "alice", request("model.gguf", None)).unwrap();
        let failed = wait_terminal(&store, "alice", &started.id);
        assert_eq!(failed.state, "failed", "{failed:?}");
        assert_eq!(failed.disk.as_ref().and_then(|d| d.enough), Some(false));
        assert!(!dir.join("models/model.gguf.part").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_and_source_backfill() {
        let dir = temp_dir("import");
        let paths = test_paths(&dir, "http://127.0.0.1:9");
        // Old registry: one entry with a legacy source, one
        // with none. Backfill is pull-with-unknown-details
        // and unknown, never a guessed repo.
        std::fs::write(
            dir.join("registry.toml"),
            "[[models]]\nname = \"old-pull\"\npath = \"/tmp/old-pull.gguf\"\nformat = \"gguf\"\nsource = \"owner/repo/old-pull.gguf\"\n\n[[models]]\nname = \"hand-placed\"\npath = \"/tmp/hand-placed.gguf\"\nformat = \"gguf\"\n\n",
        )
        .unwrap();
        let sources = source_list(&paths);
        assert_eq!(sources.len(), 2);
        assert!(sources[0].source_known);
        assert_eq!(
            sources[0]
                .origin
                .pull_source()
                .and_then(|s| s.revision.clone()),
            None
        );
        assert!(!sources[1].source_known);
        assert_eq!(sources[1].origin, ModelOrigin::Unknown);

        // SafeTensors refusal, plain.
        let st = dir.join("weights.safetensors");
        std::fs::write(&st, b"whatever").unwrap();
        let err = import_local(
            &paths,
            &ImportRequest {
                path: st.display().to_string(),
                projector_path: None,
                mode: None,
            },
        )
        .unwrap_err();
        assert!(err.contains("SafeTensors"), "{err}");

        // Copy pair import registers both as local.
        let model = dir.join("vision.gguf");
        let projector = dir.join("mmproj-vision.gguf");
        std::fs::write(&model, gguf_body(1, 256)).unwrap();
        std::fs::write(&projector, gguf_body(2, 128)).unwrap();
        let outcome = import_local(
            &paths,
            &ImportRequest {
                path: model.display().to_string(),
                projector_path: Some(projector.display().to_string()),
                mode: Some("copyIntoModelDir".to_string()),
            },
        )
        .unwrap();
        assert!(outcome.copied);
        assert_eq!(outcome.origin, ModelOrigin::LocalImport);
        assert!(dir.join("models/vision.gguf").exists());
        assert!(dir.join("models/mmproj-vision.gguf").exists());
        let text = std::fs::read_to_string(dir.join("registry.toml")).unwrap();
        assert!(text.contains("projector_origin = \"local\""), "{text}");
        // Seeded entries survived the import write.
        assert!(text.contains("hand-placed"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Real Hugging Face pull through the GUI job path: partial
    // download, cancel, resume, cancel again. Ignored by
    // default because it needs the network. Run with:
    // cargo test real_hugging_face -- --ignored --nocapture
    #[test]
    #[ignore = "needs network access to huggingface.co"]
    fn real_hugging_face_pull_partial_cancel_resume() {
        let dir = temp_dir("real-hf");
        println!("test dir: {}", dir.display());
        let paths = AcquisitionPaths {
            model_dir: dir.join("models"),
            registry_path: dir.join("registry.toml"),
            base_url: None,
            token: None,
            available_bytes_override: None,
        };
        let store = JobStore::default();
        let request = PullStartRequest {
            model: PullFileSpec {
                repo: "bartowski/Qwen2.5-3B-Instruct-GGUF".to_string(),
                file: "Qwen2.5-3B-Instruct-Q4_K_M.gguf".to_string(),
                revision: None,
            },
            projector: None,
            force: false,
        };
        let wait_for = |store: &JobStore, id: &str, want: &dyn Fn(&PullJobSnapshot) -> bool| {
            let start = std::time::Instant::now();
            loop {
                let snap = get_job(store, "owner", id).unwrap();
                if want(&snap) {
                    return snap;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(120),
                    "timed out waiting, last state {} downloaded {} total {:?} error {:?}",
                    snap.state, snap.downloaded_bytes, snap.total_bytes, snap.error
                );
                std::thread::sleep(Duration::from_millis(250));
            }
        };
        let job = start_job(&store, paths, "owner", request).unwrap();
        let snap = wait_for(&store, &job.id, &|s| {
            s.downloaded_bytes > 4_000_000 || s.is_terminal()
        });
        println!(
            "first leg: state={} downloaded={} total={:?} error={:?}",
            snap.state, snap.downloaded_bytes, snap.total_bytes, snap.error
        );
        assert_eq!(snap.state, "downloading");
        assert!(snap.total_bytes.unwrap_or(0) > 1_000_000_000);
        let first_bytes = snap.downloaded_bytes;
        cancel_job(&store, "owner", &job.id).unwrap();
        let snap = wait_for(&store, &job.id, &|s| s.is_terminal());
        println!("cancelled: state={} downloaded={}", snap.state, snap.downloaded_bytes);
        assert_eq!(snap.state, "cancelled");
        resume_job(&store, "owner", &job.id).unwrap();
        let snap = wait_for(&store, &job.id, &|s| {
            s.downloaded_bytes > first_bytes + 2_000_000 || s.is_terminal()
        });
        println!(
            "resumed leg: state={} downloaded={} total={:?} resumed_from={}",
            snap.state, snap.downloaded_bytes, snap.total_bytes, snap.resumed_from_bytes
        );
        assert_eq!(snap.state, "downloading");
        assert!(snap.resumed_from_bytes > 0);
        cancel_job(&store, "owner", &job.id).unwrap();
        let snap = wait_for(&store, &job.id, &|s| s.is_terminal());
        assert_eq!(snap.state, "cancelled");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
