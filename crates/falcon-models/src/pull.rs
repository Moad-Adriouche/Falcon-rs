//! Download a GGUF model from Hugging Face and put it in the
//! model directory. One command, one file: `falcon pull
//! owner/repo/file.gguf`.
//!
//! The download streams to a temp file next to the destination,
//! the temp file is checked for the GGUF magic before it is
//! renamed into place, and a failed download leaves no registry
//! entry. An interrupted download keeps its temp file plus a
//! small sidecar recording where the bytes came from (URL,
//! total size, ETag / Last-Modified, and any checksum the
//! server sent): the next pull resumes with Range and If-Range,
//! and restarts from zero when the file on the server no longer
//! matches the sidecar, so two versions are never spliced
//! together. --force starts over instead. Registration is the
//! caller's job: the CLI downloads, then registers through the
//! manager, the same way `models load` does.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
use falcon_core::locking::LockRecover;
use falcon_core::{FalconError, Result};

use crate::formats::identify;

/// Where downloads come from: the Hugging Face resolve endpoint
/// for the main branch.
const DEFAULT_BASE_URL: &str = "https://huggingface.co";

/// Chunk size for the download stream.
const CHUNK_BYTES: usize = 256 * 1024;

/// How long connecting (DNS, TCP, TLS) may take before the pull
/// gives up. A model download itself has no total time cap: a
/// slow link pulling several gigabytes is fine, only a stalled
/// one is not, so the body is bounded per read instead.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long the server may take to start answering (response
/// headers) once connected.
const RESPONSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Longest gap allowed between body reads. Each read that
/// delivers bytes restarts this budget, so it only fires when
/// the connection has gone quiet, never on a slow but moving
/// download.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// What to download, and where it goes.
pub struct PullRequest<'a> {
    /// `owner/repo` on Hugging Face.
    pub repo: &'a str,
    /// File name inside the repo, ending in `.gguf`.
    pub file: &'a str,
    /// Directory the model lands in.
    pub model_dir: &'a Path,
    /// Re-download even when the file already exists.
    pub force: bool,
    /// Hugging Face token for gated repos. Sent as a Bearer
    /// header, never printed or stored.
    pub token: Option<&'a str>,
    /// Base URL for the download. `None` means Hugging Face.
    /// Tests point this at a local server.
    pub base_url: Option<&'a str>,
    /// Called after each chunk with (bytes so far, total when the
    /// server sent a Content-Length).
    pub on_progress: Option<&'a mut dyn FnMut(u64, Option<u64>)>,
}

/// Extra controls for `download_with_options`, kept separate
/// from `PullRequest` so existing callers (the CLI) compile and
/// behave exactly as before. All fields default to the old
/// behaviour: main revision, no cancellation, no size hook, no
/// extra hashing pass.
#[derive(Default)]
pub struct DownloadOptions<'a> {
    /// Repo revision (branch, tag or commit) to resolve.
    /// `None` means `main`. One path segment only: a revision
    /// with a slash in it is refused plainly rather than
    /// guessed at, because the resolve URL cannot carry it
    /// unencoded.
    pub revision: Option<&'a str>,
    /// Cooperative cancellation. Checked before each request,
    /// between body chunks and during the hashing pass. When
    /// set, the download stops, the `.part` file and sidecar
    /// stay for resume, and the error says it was cancelled.
    pub cancel: Option<&'a AtomicBool>,
    /// Called once the total size is known (or known to be
    /// unknown), before the body streams, with (total,
    /// already-on-disk bytes). Returning an error aborts the
    /// download before more bytes land; the partial file and
    /// sidecar stay. This is the disk-space precheck seam: the
    /// caller prices `total - already_on_disk` against free
    /// space. Not called when a complete partial file needs no
    /// request at all, because then nothing more will land.
    pub on_total_known: Option<&'a mut dyn FnMut(Option<u64>, u64) -> Result<()>>,
    /// Hash the finished file with SHA-256 before it is renamed
    /// into place, so the outcome always carries a checksum to
    /// record as the pull source. Costs one extra read of the
    /// whole file; the plain CLI pull leaves it off and records
    /// only what the server sent. A server-sent SHA-256 is
    /// still verified either way, and a mismatch between the
    /// computed and server-sent values deletes the download,
    /// same as the existing checksum check.
    pub compute_sha256: bool,
}

/// What a finished download produced, for pull-source
/// recording. `etag` and `sha256` are what the server sent or
/// what was computed, never invented: either may be `None`
/// when the server sent neither and hashing was not asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadOutcome {
    pub path: PathBuf,
    pub size_bytes: u64,
    /// Revision that was resolved (`main` when unspecified).
    pub revision: String,
    pub etag: Option<String>,
    pub sha256: Option<String>,
    /// Bytes already on disk when this attempt started, so a
    /// caller can tell a fresh download from a resumed one.
    pub resumed_from_bytes: u64,
}

/// Validate a revision as one URL path segment.
pub fn check_revision(revision: &str) -> Result<String> {
    let revision = revision.trim();
    if revision.is_empty()
        || revision == "."
        || revision == ".."
        || revision.contains('/')
        || revision.contains('\\')
        || revision
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(FalconError::InvalidRequest(format!(
            "bad revision '{revision}': expected a branch, tag or commit name without slashes or spaces"
        )));
    }
    Ok(revision.to_string())
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::SeqCst))
}

fn cancel_error() -> FalconError {
    FalconError::Internal(
        "download cancelled; the partial file was kept, run the pull again to resume".to_string(),
    )
}

/// Split a pull argument into repo and file. Two forms:
/// `owner/repo/file.gguf`, or `owner/repo` with `--file` giving
/// the file name. Anything else is an error naming what was
/// wrong, not a silent guess.
pub fn parse_pull_spec(spec: &str, file: Option<&str>) -> Result<(String, String)> {
    match file {
        Some(file) => {
            let repo = check_repo(spec)?;
            let file = check_file(file)?;
            Ok((repo, file))
        }
        None => {
            let parts: Vec<&str> = spec.split('/').collect();
            if parts.len() != 3 {
                return Err(FalconError::Internal(format!(
                    "bad model '{spec}': expected 'owner/repo/file.gguf', or 'owner/repo' with --file"
                )));
            }
            let repo = check_repo(&format!("{}/{}", parts[0], parts[1]))?;
            let file = check_file(parts[2])?;
            Ok((repo, file))
        }
    }
}

/// A repo is two non-empty segments, no dots or separators.
fn check_repo(repo: &str) -> Result<String> {
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2
        || parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == "..")
    {
        return Err(FalconError::Internal(format!(
            "bad repo '{repo}': expected 'owner/repo'"
        )));
    }
    if repo.contains('\\') {
        return Err(FalconError::Internal(format!(
            "bad repo '{repo}': expected 'owner/repo'"
        )));
    }
    Ok(repo.to_string())
}

/// A file is one segment ending in `.gguf`.
fn check_file(file: &str) -> Result<String> {
    if file.to_ascii_lowercase().ends_with(".safetensors") {
        return Err(FalconError::InvalidRequest(format!(
            "'{file}' is a SafeTensors model, which FALCON does not run yet. \
             FALCON runs GGUF models: pull the .gguf file from this repo instead."
        )));
    }
    if file.is_empty() || !file.ends_with(".gguf") || file.contains('/') || file.contains('\\') {
        return Err(FalconError::Internal(format!(
            "bad file '{file}': expected a file name ending in '.gguf'"
        )));
    }
    Ok(file.to_string())
}

/// Validate a repo, file and optional revision together, the
/// way a pull job spec arrives from a GUI form: separate
/// fields, not one spec string. Returns the cleaned
/// (repo, file, revision) with `main` filled in.
pub fn validate_pull_target(
    repo: &str,
    file: &str,
    revision: Option<&str>,
) -> Result<(String, String, String)> {
    Ok((
        check_repo(repo.trim())?,
        check_file(file.trim())?,
        match revision {
            Some(revision) if !revision.trim().is_empty() => check_revision(revision)?,
            _ => "main".to_string(),
        },
    ))
}

/// Download the requested file. Returns the final path. The
/// caller registers it; this function only fetches and verifies.
///
/// A cut connection or a Ctrl-C leaves the `.part` temp file and
/// its `.part.meta` sidecar in place, and the next pull resumes
/// from the temp file's length with Range and, when the sidecar
/// has a validator, If-Range. If the server's file no longer
/// matches the sidecar (different size, different ETag or
/// Last-Modified, or a validator the server will not confirm),
/// the partial file is discarded and the download restarts from
/// zero rather than splicing two versions together. A partial
/// file with no sidecar, or one from a different URL, is treated
/// the same way: its bytes cannot be trusted. Pass `force` to
/// discard any partial file and start over.
pub fn download(req: PullRequest<'_>) -> Result<PathBuf> {
    Ok(download_with_options(req, DownloadOptions::default())?.path)
}

/// `download` with revision, cancellation, a size-known hook
/// and optional SHA-256 computation. See `DownloadOptions`.
/// The outcome carries the etag and checksum for pull-source
/// recording; registration is still the caller's job.
pub fn download_with_options(
    mut req: PullRequest<'_>,
    mut options: DownloadOptions<'_>,
) -> Result<DownloadOutcome> {
    let revision = match options.revision {
        Some(revision) => check_revision(revision)?,
        None => "main".to_string(),
    };
    if cancelled(options.cancel) {
        return Err(cancel_error());
    }
    let dest = req.model_dir.join(req.file);
    if dest.exists() && !req.force {
        return Err(FalconError::Internal(format!(
            "model file '{}' already exists; use --force to re-download it",
            dest.display()
        )));
    }
    std::fs::create_dir_all(req.model_dir).map_err(|e| FalconError::Io {
        path: Some(req.model_dir.to_path_buf()),
        source: e,
    })?;

    let base = req.base_url.unwrap_or(DEFAULT_BASE_URL);
    let url = format!("{base}/{}/resolve/{revision}/{}", req.repo, req.file);
    let agent = http_client();

    // The temp file is the resume point: its length is how far
    // the last attempt got. The sidecar says which file those
    // bytes belong to. --force discards both and starts over.
    let temp = req.model_dir.join(format!("{}.part", req.file));
    let sidecar = req.model_dir.join(format!("{}.part.meta", req.file));
    if req.force {
        let _ = std::fs::remove_file(&temp);
        let _ = std::fs::remove_file(&sidecar);
    }
    let mut resumed = std::fs::metadata(&temp).map(|m| m.len()).unwrap_or(0);
    let mut meta = if resumed > 0 {
        load_sidecar(&sidecar)
    } else {
        // A sidecar with no partial file describes nothing.
        let _ = std::fs::remove_file(&sidecar);
        None
    };
    if resumed > 0 {
        let usable = match &meta {
            Some(m) => m.url == url && m.total.map(|total| resumed <= total).unwrap_or(true),
            None => false,
        };
        if !usable {
            eprintln!(
                "partial download cannot be verified against this file; restarting from zero"
            );
            let _ = std::fs::remove_file(&temp);
            let _ = std::fs::remove_file(&sidecar);
            resumed = 0;
            meta = None;
        }
    }

    let resumed_from_bytes = resumed;
    // A partial file that already holds the whole download (the
    // last run was cut between streaming and renaming) needs no
    // request at all: it goes straight to the checks below.
    let complete = resumed > 0
        && meta
            .as_ref()
            .and_then(|m| m.total)
            .map(|total| total == resumed)
            .unwrap_or(false);

    // At most two attempts: the first may be a resume, the
    // second a restart from zero when the server cannot resume
    // or the file changed. A restart reuses the response it
    // already has when the server answered 200 to the Range
    // request; a 416, a bad 206, or a changed validator needs a
    // fresh request, so the loop fetches again.
    let mut response = None;
    let mut total = if complete {
        meta.as_ref().and_then(|m| m.total)
    } else {
        None
    };
    if !complete {
        for _ in 0..2 {
            if cancelled(options.cancel) {
                return Err(cancel_error());
            }
            let range = if resumed > 0 { Some(resumed) } else { None };
            let if_range = if resumed > 0 {
                meta.as_ref().and_then(if_range_value)
            } else {
                None
            };
            let fetched = match fetch(&agent, &url, req.token, range, if_range.as_deref()) {
                Ok(r) => r,
                Err(ureq::Error::StatusCode(416)) if resumed > 0 => {
                    // The partial file is longer than the file on
                    // the server: the remote file shrank, or the
                    // part is stale. Discard it and start over.
                    eprintln!(
                        "partial download is larger than the file on the server; restarting from zero"
                    );
                    let _ = std::fs::remove_file(&temp);
                    let _ = std::fs::remove_file(&sidecar);
                    resumed = 0;
                    meta = None;
                    continue;
                }
                Err(e) => return Err(map_http_error(e, req.repo, req.file)),
            };
            if resumed > 0 && fetched.status().as_u16() == 206 {
                // resumed > 0 only survives the check above with
                // a sidecar for this URL.
                let known = meta.clone().unwrap_or_default();
                match content_range(&fetched) {
                    Some((start, range_total)) if start == resumed && range_total >= resumed => {
                        // Content-Length on a 206 is the bytes
                        // still to come; it must agree with the
                        // range total, or the remote file changed
                        // mid-download.
                        let length_agrees = content_length(&fetched)
                            .map(|remaining| remaining == range_total - resumed)
                            .unwrap_or(true);
                        let decision = if length_agrees {
                            resume_decision(
                                &known,
                                header_str(&fetched, "etag").as_deref(),
                                header_str(&fetched, "last-modified").as_deref(),
                                range_total,
                            )
                        } else {
                            ResumeDecision::Restart(
                                "the file on the server changed size since the partial download",
                            )
                        };
                        match decision {
                            ResumeDecision::Resume => {
                                total = Some(range_total);
                                // Keep the original validators and
                                // checksums when the 206 does not
                                // repeat them, and record the
                                // merged sidecar before streaming
                                // so a cut here still resumes.
                                let merged = merge_meta(&known, &fetched, range_total);
                                store_sidecar(&sidecar, &merged)?;
                                meta = Some(merged);
                                response = Some(fetched);
                                break;
                            }
                            ResumeDecision::Restart(why) => {
                                eprintln!("{why}; restarting from zero");
                                let _ = std::fs::remove_file(&temp);
                                let _ = std::fs::remove_file(&sidecar);
                                resumed = 0;
                                meta = None;
                                continue;
                            }
                        }
                    }
                    _ => {
                        eprintln!(
                            "server answered the resume request in an unexpected way; restarting from zero"
                        );
                        let _ = std::fs::remove_file(&temp);
                        let _ = std::fs::remove_file(&sidecar);
                        resumed = 0;
                        meta = None;
                        continue;
                    }
                }
            }
            if resumed > 0 {
                // 200 despite the Range header: the server
                // ignored the range, or the If-Range validator
                // no longer matches and it sent the whole new
                // file. Either way this body is the file from
                // the start, so use it and drop the partial.
                eprintln!("server sent the whole file instead of resuming; restarting from zero");
                let _ = std::fs::remove_file(&temp);
                resumed = 0;
            }
            total = content_length(&fetched).or_else(|| {
                header_str(&fetched, "x-linked-size").and_then(|v| v.parse::<u64>().ok())
            });
            // Record the sidecar before streaming: if this
            // attempt is cut, the next one can verify the
            // partial file against exactly this response.
            let fresh = meta_from_response(&url, total, &fetched);
            store_sidecar(&sidecar, &fresh)?;
            meta = Some(fresh);
            response = Some(fetched);
            break;
        }
    }

    if !complete {
        let mut response = match response {
            Some(r) => r,
            None => {
                return Err(FalconError::Internal(
                    "download failed: the server would not serve the file".to_string(),
                ));
            }
        };
        // The size is known now, before the body streams: let
        // the caller refuse on disk space while refusing is
        // still free. The sidecar is already stored, so a
        // refusal here keeps the partial file resumable.
        if let Some(hook) = options.on_total_known.as_mut() {
            hook(total, resumed)?;
        }
        if cancelled(options.cancel) {
            return Err(cancel_error());
        }
        // Stream to a temp file in the same directory, so the
        // final rename is atomic and a failed download never
        // leaves a half-written model where a real one should be.
        let mut reader = response.body_mut().as_reader();
        // On error the temp file and sidecar stay: the next
        // pull resumes from them.
        stream_to_file(
            &mut reader,
            &temp,
            total,
            resumed,
            req.on_progress.take(),
            options.cancel,
        )?;
    }
    // The server said how long the file is: check the download
    // really got that far before trusting it. A short file keeps
    // its sidecar so the next pull can resume it.
    if let Some(total) = total {
        let got = std::fs::metadata(&temp).map(|m| m.len()).unwrap_or(0);
        if got != total {
            return Err(FalconError::Internal(format!(
                "download incomplete: got {got} of {total} bytes; run the pull again to resume"
            )));
        }
    }
    // The magic check runs on the temp file: a bad download is
    // deleted here, before it can be renamed or registered.
    if let Err(e) = identify(&temp) {
        let _ = std::fs::remove_file(&temp);
        let _ = std::fs::remove_file(&sidecar);
        return Err(FalconError::Internal(format!(
            "downloaded file is not a GGUF model: {e}"
        )));
    }
    // When the server sent a checksum, the whole file must match
    // it. A mismatch means the bytes are wrong in a way resuming
    // cannot fix, so the partial file and sidecar go too.
    if let Some(meta) = &meta {
        if let Err(e) = verify_checksums(&temp, meta) {
            // A checksum mismatch deletes the download; a plain
            // read error while hashing keeps it for a retry.
            if matches!(e, FalconError::Internal(_)) {
                let _ = std::fs::remove_file(&temp);
                let _ = std::fs::remove_file(&sidecar);
            }
            return Err(e);
        }
    }
    // Optional hashing pass for pull-source recording. It runs
    // on the temp file, so a cancel here keeps the complete
    // partial file and sidecar and the next pull goes straight
    // back to the checks without re-downloading.
    let mut sha256 = meta.as_ref().and_then(|m| m.sha256.clone());
    if options.compute_sha256 {
        let (_, computed) = hash_file(&temp, false, true, options.cancel)?;
        if let (Some(expected), Some(actual)) = (&sha256, &computed) {
            if expected != actual {
                let _ = std::fs::remove_file(&temp);
                let _ = std::fs::remove_file(&sidecar);
                return Err(FalconError::Internal(
                    "downloaded file failed its SHA-256 checksum; it was deleted, run the pull again"
                        .to_string(),
                ));
            }
        }
        sha256 = computed.or(sha256);
    }
    let size_bytes = std::fs::metadata(&temp).map(|m| m.len()).unwrap_or(0);
    let etag = meta.as_ref().and_then(|m| m.etag.clone());
    std::fs::rename(&temp, &dest).map_err(|e| FalconError::Io {
        path: Some(dest.clone()),
        source: e,
    })?;
    let _ = std::fs::remove_file(&sidecar);
    Ok(DownloadOutcome {
        path: dest,
        size_bytes,
        revision,
        etag,
        sha256,
        resumed_from_bytes,
    })
}

/// Park a finished download back as a resumable partial file:
/// rename `path` to its `.part` name and rewrite the sidecar
/// from the outcome, so the next pull of the same target sees
/// a complete partial file and goes straight to the checks.
/// Pair acquisition uses this when one half finished and the
/// other did not, so both-or-neither does not throw away the
/// half that arrived. Best effort: a failure here leaves the
/// finished file where it is and says so in the error.
pub fn park_as_part(
    outcome: &DownloadOutcome,
    repo: &str,
    file: &str,
    base_url: Option<&str>,
) -> Result<PathBuf> {
    let base = base_url.unwrap_or(DEFAULT_BASE_URL);
    let temp = outcome.path.with_file_name(format!("{file}.part"));
    let sidecar = outcome.path.with_file_name(format!("{file}.part.meta"));
    std::fs::rename(&outcome.path, &temp).map_err(|e| FalconError::Io {
        path: Some(temp.clone()),
        source: e,
    })?;
    let meta = PartMeta {
        url: format!("{base}/{repo}/resolve/{}/{file}", outcome.revision),
        total: Some(outcome.size_bytes),
        etag: outcome.etag.clone(),
        last_modified: None,
        md5: None,
        sha256: outcome.sha256.clone(),
    };
    store_sidecar(&sidecar, &meta)?;
    Ok(temp)
}

/// Size of a file on Hugging Face, without downloading it: one
/// HEAD request to the resolve URL. `Ok(Some(bytes))` when the
/// server reports a size, `Ok(None)` when it does not, `Err`
/// with a short reason when the check itself fails. Used by
/// `falcon check-updates` to compare against the local file.
pub fn remote_file_size(
    repo: &str,
    file: &str,
    token: Option<&str>,
    base_url: Option<&str>,
) -> std::result::Result<Option<u64>, String> {
    Ok(remote_file_info(repo, file, None, token, base_url)?.size_bytes)
}

/// What one HEAD request learns about a remote file, for the
/// disk precheck and pull-source recording. Either field may
/// be missing; nothing is guessed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteFileInfo {
    pub size_bytes: Option<u64>,
    pub etag: Option<String>,
}

/// `remote_file_size` with a revision, also returning the
/// etag the server sent.
pub fn remote_file_info(
    repo: &str,
    file: &str,
    revision: Option<&str>,
    token: Option<&str>,
    base_url: Option<&str>,
) -> std::result::Result<RemoteFileInfo, String> {
    let revision = match revision {
        Some(revision) => check_revision(revision).map_err(|e| e.to_string())?,
        None => "main".to_string(),
    };
    let base = base_url.unwrap_or(DEFAULT_BASE_URL);
    let url = format!("{base}/{repo}/resolve/{revision}/{file}");
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_global(Some(std::time::Duration::from_secs(15)))
        .build()
        .into();
    let mut request = agent
        .head(&url)
        .header("User-Agent", "falcon/0.1.0")
        .header("Accept-Encoding", "identity");
    if let Some(token) = token.filter(|t| !t.is_empty()) {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request.call().map_err(|e| match e {
        ureq::Error::StatusCode(404) => {
            format!("not found on Hugging Face: '{repo}/{file}' (HTTP 404)")
        }
        ureq::Error::StatusCode(code @ (401 | 403)) => format!(
            "Hugging Face refused access to '{repo}/{file}' (HTTP {code}): the repo may be gated, set HF_TOKEN"
        ),
        ureq::Error::StatusCode(code) => format!("size check failed (HTTP {code})"),
        other => format!("size check failed: {other}"),
    })?;
    // Hugging Face reports the real file size in x-linked-size;
    // Content-Length is the fallback (it is the CDN size after
    // the redirect, which is the same file).
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
    };
    Ok(RemoteFileInfo {
        size_bytes: header("x-linked-size").or_else(|| header("content-length")),
        etag: header_str(&response, "etag").or_else(|| header_str(&response, "x-linked-etag")),
    })
}

/// The HTTP client for one pull.
/// Trust the platform's certificate store, not only Mozilla's
/// roots: on a normal machine that is the system store, and in
/// an intercepted environment (corporate proxy, this VM) it
/// trusts the configured CA, as curl does. Mozilla roots alone
/// reject those.
fn http_client() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    // Connect, response, and per-read timeouts, but deliberately
    // no global or whole-body timeout: those would cap the total
    // download time and kill a slow pull of a large model. The
    // per-read budget restarts on every read, so only a
    // connection that has stopped delivering bytes fails.
    ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_resolve(Some(CONNECT_TIMEOUT))
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_send_request(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(RESPONSE_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT))
        .build()
        .into()
}

/// One GET to the resolve URL, with a Range header when resuming
/// from `range_from` and an If-Range validator when the sidecar
/// has one, so a changed file comes back whole (200) instead of
/// as a tail that would splice onto the old bytes. The raw error
/// is returned so the caller can tell a 416 (stale partial file)
/// from a real failure.
fn fetch(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    range_from: Option<u64>,
    if_range: Option<&str>,
) -> std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let mut request = agent
        .get(url)
        .header("User-Agent", "falcon/0.1.0")
        // Ask for the raw bytes: a gzipped body would make the
        // Content-Length total wrong for the progress display.
        .header("Accept-Encoding", "identity");
    if let Some(from) = range_from {
        request = request.header("Range", format!("bytes={from}-"));
        if let Some(validator) = if_range {
            request = request.header("If-Range", validator);
        }
    }
    if let Some(token) = token.filter(|t| !t.is_empty()) {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    request.call()
}

/// Content-Length of a response, when the server sent a sane one.
fn content_length(response: &ureq::http::Response<ureq::Body>) -> Option<u64> {
    response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
}

/// Start offset and total size from a Content-Range header like
/// `bytes 1024-2047/4096`. None when the header is missing or
/// malformed, or the total is unknown (`*`).
fn content_range(response: &ureq::http::Response<ureq::Body>) -> Option<(u64, u64)> {
    let value = response
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())?;
    let value = value.strip_prefix("bytes ")?;
    let (range, total) = value.split_once('/')?;
    let (start, _) = range.split_once('-')?;
    Some((start.parse().ok()?, total.parse().ok()?))
}

/// Read the response body into the temp file, chunk by chunk,
/// reporting progress after each one. When `resumed` is nonzero
/// the bytes are appended to the partial file and progress
/// counts from there, so percent stays against the whole file.
fn stream_to_file(
    reader: &mut impl Read,
    temp: &Path,
    total: Option<u64>,
    resumed: u64,
    mut on_progress: Option<&mut dyn FnMut(u64, Option<u64>)>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed > 0)
        .truncate(resumed == 0)
        .open(temp)
        .map_err(|e| FalconError::Io {
            path: Some(temp.to_path_buf()),
            source: e,
        })?;
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut downloaded: u64 = resumed;
    loop {
        if cancelled(cancel) {
            // Flush what arrived so the partial file length is
            // the resume point the sidecar describes.
            let _ = file.flush();
            return Err(cancel_error());
        }
        let n = reader.read(&mut buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                FalconError::Internal(format!(
                    "download stalled: no data for {} seconds; run the pull again to resume",
                    READ_TIMEOUT.as_secs()
                ))
            } else {
                FalconError::Internal(format!("download failed while reading the body: {e}"))
            }
        })?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| FalconError::Io {
            path: Some(temp.to_path_buf()),
            source: e,
        })?;
        downloaded += n as u64;
        if let Some(cb) = on_progress.as_mut() {
            cb(downloaded, total);
        }
    }
    file.flush().map_err(|e| FalconError::Io {
        path: Some(temp.to_path_buf()),
        source: e,
    })?;
    Ok(())
}

/// Turn a ureq failure into a message that says what happened
/// and what to do about it. The token never appears here.
fn map_http_error(err: ureq::Error, repo: &str, file: &str) -> FalconError {
    let target = format!("'{repo}/{file}'");
    match err {
        ureq::Error::StatusCode(404) => FalconError::Internal(format!(
            "model not found on Hugging Face: {target} (HTTP 404)"
        )),
        ureq::Error::StatusCode(code @ (401 | 403)) => FalconError::Internal(format!(
            "Hugging Face refused access to {target} (HTTP {code}): the repo may not exist, or it may be gated, set HF_TOKEN"
        )),
        ureq::Error::StatusCode(416) => FalconError::Internal(format!(
            "server refused the requested range for {target} (HTTP 416)"
        )),
        ureq::Error::StatusCode(code) => {
            FalconError::Internal(format!("download of {target} failed (HTTP {code})"))
        }
        ureq::Error::Timeout(_) => FalconError::Internal(format!(
            "download of {target} timed out: the server stopped responding; run the pull again to resume"
        )),
        other => FalconError::Internal(format!("download of {target} failed: {other}")),
    }
}

/// What the sidecar remembers about a partial download: which
/// URL the bytes came from, how long the whole file is, the
/// validators the server sent, and any checksum it sent. All of
/// it is optional except the URL, because servers differ in what
/// they provide; the resume decision says what is enough.
#[derive(Clone, Default)]
struct PartMeta {
    url: String,
    total: Option<u64>,
    etag: Option<String>,
    last_modified: Option<String>,
    /// Expected MD5 of the whole file, lowercase hex.
    md5: Option<String>,
    /// Expected SHA-256 of the whole file, lowercase hex.
    sha256: Option<String>,
}

/// One header as a trimmed string, when present and non-empty.
fn header_str(response: &ureq::http::Response<ureq::Body>, name: &str) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// The sidecar for a fresh response.
fn meta_from_response(
    url: &str,
    total: Option<u64>,
    response: &ureq::http::Response<ureq::Body>,
) -> PartMeta {
    PartMeta {
        url: url.to_string(),
        total,
        etag: header_str(response, "etag"),
        last_modified: header_str(response, "last-modified"),
        md5: header_str(response, "content-md5").and_then(|v| parse_md5_header(&v)),
        sha256: sha256_from_headers(response),
    }
}

/// The sidecar after a resumed response: new values win, but a
/// 206 that omits a validator or checksum keeps the one from the
/// original response, which described the same file.
fn merge_meta(
    known: &PartMeta,
    response: &ureq::http::Response<ureq::Body>,
    total: u64,
) -> PartMeta {
    let fresh = meta_from_response(&known.url, Some(total), response);
    PartMeta {
        url: known.url.clone(),
        total: Some(total),
        etag: fresh.etag.or_else(|| known.etag.clone()),
        last_modified: fresh.last_modified.or_else(|| known.last_modified.clone()),
        md5: fresh.md5.or_else(|| known.md5.clone()),
        sha256: fresh.sha256.or_else(|| known.sha256.clone()),
    }
}

/// The validator to send as If-Range, when there is a usable
/// one. A weak ETag (W/ prefix) must not be used with If-Range,
/// so the date is preferred then; the weak ETag is still
/// compared on the response by the resume decision.
fn if_range_value(meta: &PartMeta) -> Option<String> {
    match &meta.etag {
        Some(etag) if !etag.starts_with("W/") => Some(etag.clone()),
        _ => meta.last_modified.clone(),
    }
}

/// Whether a 206 tail may be appended to the partial file, or
/// the download must restart from zero, and why.
enum ResumeDecision {
    Resume,
    Restart(&'static str),
}

/// Decide from the sidecar and the 206 response. A changed size
/// or a changed validator always restarts, even when the size
/// stayed the same. When the sidecar has a validator the server
/// must confirm it with a matching one of its own; silence is
/// not confirmation. When neither side ever sent a validator,
/// the matching URL and total size are the check, which is the
/// best a validator-free server allows. With nothing checkable
/// at all, restart.
fn resume_decision(
    meta: &PartMeta,
    etag: Option<&str>,
    last_modified: Option<&str>,
    total: u64,
) -> ResumeDecision {
    if let Some(known_total) = meta.total {
        if known_total != total {
            return ResumeDecision::Restart(
                "the file on the server changed size since the partial download",
            );
        }
    }
    let mut confirmed = false;
    if let (Some(known), Some(sent)) = (&meta.etag, etag) {
        if known != sent {
            return ResumeDecision::Restart(
                "the file on the server changed since the partial download",
            );
        }
        confirmed = true;
    }
    if let (Some(known), Some(sent)) = (&meta.last_modified, last_modified) {
        if known != sent {
            return ResumeDecision::Restart(
                "the file on the server changed since the partial download",
            );
        }
        confirmed = true;
    }
    let had_validator = meta.etag.is_some() || meta.last_modified.is_some();
    if had_validator && !confirmed {
        return ResumeDecision::Restart(
            "the server did not confirm the partial download is still current",
        );
    }
    if !confirmed && meta.total.is_none() {
        return ResumeDecision::Restart("the partial download has nothing to verify against");
    }
    ResumeDecision::Resume
}

/// Write the sidecar as plain key=value lines. Values come from
/// response headers, so they hold no newlines; any that somehow
/// do are flattened, which can only make a later comparison
/// fail safe into a restart.
fn store_sidecar(path: &Path, meta: &PartMeta) -> Result<()> {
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
    if let Some(md5) = &meta.md5 {
        line("md5", md5);
    }
    if let Some(sha256) = &meta.sha256 {
        line("sha256", sha256);
    }
    std::fs::write(path, text).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })
}

/// Read the sidecar back. Anything unreadable, or a sidecar
/// without a URL, counts as no sidecar: the caller restarts.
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
            "md5" => meta.md5 = Some(value),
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

/// Check the finished temp file against every checksum the
/// server sent. No checksum sent means nothing to check here;
/// the size and magic checks have already run.
fn verify_checksums(path: &Path, meta: &PartMeta) -> Result<()> {
    if meta.md5.is_none() && meta.sha256.is_none() {
        return Ok(());
    }
    let (md5, sha256) = hash_file(path, meta.md5.is_some(), meta.sha256.is_some(), None)?;
    if let Some(expected) = &meta.md5 {
        if md5.as_deref() != Some(expected.as_str()) {
            return Err(FalconError::Internal(
                "downloaded file failed its MD5 checksum; it was deleted, run the pull again"
                    .to_string(),
            ));
        }
    }
    if let Some(expected) = &meta.sha256 {
        if sha256.as_deref() != Some(expected.as_str()) {
            return Err(FalconError::Internal(
                "downloaded file failed its SHA-256 checksum; it was deleted, run the pull again"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Content-MD5 is base64 by the book; some servers send hex.
/// Accept either, return lowercase hex, reject the rest.
fn parse_md5_header(value: &str) -> Option<String> {
    let value = value.trim().trim_matches('"');
    if value.len() == 32 && value.chars().all(|c| c.is_ascii_hexdigit()) {
        return Some(value.to_ascii_lowercase());
    }
    let bytes = base64_decode(value)?;
    if bytes.len() == 16 {
        Some(to_hex(&bytes))
    } else {
        None
    }
}

/// A SHA-256 the server volunteered, as lowercase hex:
/// Content-Digest or Digest (`sha-256=:base64:`), or a plain hex
/// x-checksum-sha256. Anything unparseable is ignored rather
/// than guessed at.
fn sha256_from_headers(response: &ureq::http::Response<ureq::Body>) -> Option<String> {
    for name in ["content-digest", "digest"] {
        if let Some(value) = header_str(response, name) {
            if let Some(hex) = parse_sha256_digest(&value) {
                return Some(hex);
            }
        }
    }
    let value = header_str(response, "x-checksum-sha256")?;
    let value = value.trim().trim_matches('"');
    if value.len() == 64 && value.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(value.to_ascii_lowercase())
    } else {
        None
    }
}

/// The sha-256 entry of a Digest style header value, as hex.
fn parse_sha256_digest(value: &str) -> Option<String> {
    for entry in value.split(',') {
        let Some((algo, digest)) = entry.trim().split_once('=') else {
            continue;
        };
        if !algo.trim().eq_ignore_ascii_case("sha-256") {
            continue;
        }
        let digest = digest.trim().trim_matches(':').trim_matches('"');
        if digest.len() == 64 && digest.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(digest.to_ascii_lowercase());
        }
        let bytes = base64_decode(digest)?;
        if bytes.len() == 32 {
            return Some(to_hex(&bytes));
        }
        return None;
    }
    None
}

/// Standard base64, padding optional. None on any bad character
/// or impossible length.
fn base64_decode(value: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for ch in value.trim().trim_end_matches('=').chars() {
        let digit = match ch {
            'A'..='Z' => ch as u32 - 'A' as u32,
            'a'..='z' => ch as u32 - 'a' as u32 + 26,
            '0'..='9' => ch as u32 - '0' as u32 + 52,
            '+' => 62,
            '/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | digit;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    // Leftover bits must be a partial byte of padding, not data.
    if bits >= 6 {
        return None;
    }
    Some(out)
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Hash a file in one streaming pass, computing only the hashes
/// asked for. The hashes are implemented below instead of
/// pulling in a crate for two checksums a server may not even
/// send; both are pinned by known-answer tests.
fn hash_file(
    path: &Path,
    want_md5: bool,
    want_sha256: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(Option<String>, Option<String>)> {
    let mut file = std::fs::File::open(path).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })?;
    let mut md5 = Md5::new();
    let mut sha256 = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    loop {
        if cancelled(cancel) {
            return Err(cancel_error());
        }
        let n = file.read(&mut buf).map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?;
        if n == 0 {
            break;
        }
        if want_md5 {
            md5.update(&buf[..n]);
        }
        if want_sha256 {
            sha256.update(&buf[..n]);
        }
    }
    Ok((
        want_md5.then(|| to_hex(&md5.finish())),
        want_sha256.then(|| to_hex(&sha256.finish())),
    ))
}

/// SHA-256, straight from FIPS 180-4.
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
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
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
        // Append the length without counting it in total_len.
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(sum1)
                .wrapping_add(choose)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = sum0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
}

/// MD5, straight from RFC 1321. Only used to check a checksum
/// the server sent, never to protect anything.
struct Md5 {
    state: [u32; 4],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

const MD5_SHIFT: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

impl Md5 {
    fn new() -> Self {
        Md5 {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            block: [0u8; 64],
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

    fn finish(mut self) -> [u8; 16] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.block_len != 56 {
            self.update(&[0]);
        }
        self.block[56..64].copy_from_slice(&bit_len.to_le_bytes());
        let block = self.block;
        self.compress(&block);
        let mut out = [0u8; 16];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_le_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let sum = a
                .wrapping_add(f)
                .wrapping_add(MD5_K[i])
                .wrapping_add(words[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(sum.rotate_left(MD5_SHIFT[i]));
        }
        for (slot, value) in self.state.iter_mut().zip([a, b, c, d]) {
            *slot = slot.wrapping_add(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[test]
    fn spec_parsing_accepts_both_forms() {
        assert_eq!(
            parse_pull_spec(
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf",
                None
            )
            .unwrap(),
            (
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF".to_string(),
                "qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string()
            )
        );
        assert_eq!(
            parse_pull_spec(
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
                Some("qwen2.5-0.5b-instruct-q4_k_m.gguf")
            )
            .unwrap(),
            (
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF".to_string(),
                "qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string()
            )
        );
    }

    #[test]
    fn spec_parsing_rejects_bad_forms() {
        // Too few parts, no --file.
        assert!(parse_pull_spec("Qwen/Qwen2.5-0.5B-Instruct-GGUF", None).is_err());
        // Too many parts.
        assert!(parse_pull_spec("a/b/c/d.gguf", None).is_err());
        // File without the .gguf suffix.
        assert!(parse_pull_spec("a/b/c.bin", None).is_err());
        // Bare repo with --file still needs two segments.
        assert!(parse_pull_spec("Qwen", Some("x.gguf")).is_err());
        // --file with a path in it.
        assert!(parse_pull_spec("a/b", Some("sub/x.gguf")).is_err());
        // Empty segments.
        assert!(parse_pull_spec("a//c.gguf", None).is_err());
        assert!(parse_pull_spec("/b/c.gguf", None).is_err());
    }

    /// One mock HTTP server: serves the queued responses in
    /// order, one per connection, and records request headers.
    struct MockServer {
        addr: std::net::SocketAddr,
        seen_headers: Arc<Mutex<Vec<String>>>,
        handle: std::thread::JoinHandle<()>,
    }

    fn serve(responses: Vec<(u16, Vec<(String, String)>, Vec<u8>)>) -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_headers = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&seen_headers);
        let mut queue: std::collections::VecDeque<(u16, Vec<(String, String)>, Vec<u8>)> =
            responses.into();
        let handle = std::thread::spawn(move || {
            while let Some((status, headers, body)) = queue.pop_front() {
                let (mut stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => return,
                };
                // Read the request headers, up to the blank line.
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
                let text = String::from_utf8_lossy(&request);
                let mut seen = seen.lock_recover();
                for line in text.lines() {
                    if line.is_empty() {
                        break;
                    }
                    seen.push(line.to_string());
                }
                drop(seen);
                let reason = match status {
                    200 => "OK",
                    302 => "Found",
                    404 => "Not Found",
                    _ => "Status",
                };
                let mut out = format!("HTTP/1.1 {status} {reason}\r\n");
                for (k, v) in &headers {
                    out.push_str(&format!("{k}: {v}\r\n"));
                }
                out.push_str("Connection: close\r\n\r\n");
                let _ = stream.write_all(out.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
                drop(stream);
            }
        });
        MockServer {
            addr,
            seen_headers,
            handle,
        }
    }

    fn ok_body(body: Vec<u8>) -> (u16, Vec<(String, String)>, Vec<u8>) {
        (
            200,
            vec![("Content-Length".to_string(), body.len().to_string())],
            body,
        )
    }

    fn gguf_body() -> Vec<u8> {
        let mut body = b"GGUF".to_vec();
        body.extend_from_slice(&[0u8; 1024]);
        body
    }

    /// A mock server that serves one fixed body and honours Range
    /// requests, for a set number of connections. When
    /// `support_range` is false it answers every request with the
    /// whole body and a 200, ignoring Range. `cut_first` closes
    /// the first connection after that many body bytes, to
    /// simulate a cut connection.
    struct RangeServer {
        addr: std::net::SocketAddr,
        seen_headers: Arc<Mutex<Vec<String>>>,
        handle: std::thread::JoinHandle<()>,
    }

    fn serve_range(
        body: Vec<u8>,
        connections: usize,
        support_range: bool,
        cut_first: Option<usize>,
    ) -> RangeServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_headers = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&seen_headers);
        let handle = std::thread::spawn(move || {
            for index in 0..connections {
                let (mut stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => return,
                };
                // Read the request headers, up to the blank line.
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
                let text = String::from_utf8_lossy(&request);
                let mut range_from: Option<u64> = None;
                let mut seen = seen.lock_recover();
                for line in text.lines().skip(1) {
                    if line.is_empty() {
                        break;
                    }
                    seen.push(line.to_string());
                    if let Some(value) = line
                        .split_once(':')
                        .filter(|(k, _)| k.eq_ignore_ascii_case("range"))
                        .map(|(_, v)| v.trim())
                    {
                        range_from = value
                            .strip_prefix("bytes=")
                            .and_then(|v| v.strip_suffix('-'))
                            .and_then(|v| v.parse().ok());
                    }
                }
                drop(seen);
                let total = body.len() as u64;
                let (status, reason, headers, chunk): (u16, &str, Vec<(String, String)>, &[u8]) =
                    match (support_range, range_from) {
                        (true, Some(from)) if from >= total => (
                            416,
                            "Range Not Satisfiable",
                            vec![("Content-Range".to_string(), format!("bytes */{total}"))],
                            &[][..],
                        ),
                        (true, Some(from)) => {
                            let start = from as usize;
                            (
                                206,
                                "Partial Content",
                                vec![
                                    (
                                        "Content-Range".to_string(),
                                        format!("bytes {from}-{}/{}", total - 1, total),
                                    ),
                                    ("Content-Length".to_string(), (total - from).to_string()),
                                    ("Accept-Ranges".to_string(), "bytes".to_string()),
                                ],
                                &body[start..],
                            )
                        }
                        _ => {
                            let mut headers =
                                vec![("Content-Length".to_string(), total.to_string())];
                            if support_range {
                                headers.push(("Accept-Ranges".to_string(), "bytes".to_string()));
                            }
                            (200, "OK", headers, &body[..])
                        }
                    };
                let mut out = format!("HTTP/1.1 {status} {reason}\r\n");
                for (k, v) in &headers {
                    out.push_str(&format!("{k}: {v}\r\n"));
                }
                out.push_str("Connection: close\r\n\r\n");
                let _ = stream.write_all(out.as_bytes());
                let chunk = match (index, cut_first) {
                    (0, Some(cut)) => &chunk[..cut.min(chunk.len())],
                    _ => chunk,
                };
                let _ = stream.write_all(chunk);
                let _ = stream.flush();
                drop(stream);
            }
        });
        RangeServer {
            addr,
            seen_headers,
            handle,
        }
    }

    /// Seed a partial file the way an interrupted pull leaves
    /// it: the bytes plus a sidecar naming their source.
    fn seed_part(dir: &Path, base: &str, bytes: &[u8], total: u64, etag: Option<&str>) {
        std::fs::write(dir.join("model.gguf.part"), bytes).unwrap();
        let meta = PartMeta {
            url: format!("{base}/owner/repo/resolve/main/model.gguf"),
            total: Some(total),
            etag: etag.map(|e| e.to_string()),
            ..PartMeta::default()
        };
        store_sidecar(&dir.join("model.gguf.part.meta"), &meta).unwrap();
    }

    fn pull_req<'a>(dir: &'a Path, base: &'a str, force: bool) -> PullRequest<'a> {
        PullRequest {
            repo: "owner/repo",
            file: "model.gguf",
            model_dir: dir,
            force,
            token: None,
            base_url: Some(base),
            on_progress: None,
        }
    }

    #[test]
    fn download_writes_the_file_and_reports_progress() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        let mut calls = Vec::new();
        let mut req = pull_req(dir.path(), &base, false);
        let mut record = |got: u64, total: Option<u64>| {
            calls.push((got, total));
        };
        req.on_progress = Some(&mut record);
        let path = download(req).unwrap();
        assert_eq!(path, dir.path().join("model.gguf"));
        assert_eq!(std::fs::read(&path).unwrap(), body);
        // Progress fired with the real total, ending at the full size.
        assert!(!calls.is_empty());
        assert_eq!(
            calls.last().unwrap(),
            &(body.len() as u64, Some(body.len() as u64))
        );
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        // The request asked for raw bytes, not gzip.
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case("accept-encoding: identity")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_follows_a_redirect() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![
            (
                302,
                vec![("Location".to_string(), "/cdn/model.gguf".to_string())],
                Vec::new(),
            ),
            ok_body(body.clone()),
        ]);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        server.handle.join().unwrap();
    }

    #[test]
    fn download_sends_the_bearer_token_when_given() {
        let dir = tempfile::tempdir().unwrap();
        let server = serve(vec![ok_body(gguf_body())]);
        let base = format!("http://{}", server.addr);
        let mut req = pull_req(dir.path(), &base, false);
        req.token = Some("secret-token");
        download(req).unwrap();
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case("authorization: Bearer secret-token")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_404_is_a_clear_error_and_leaves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let server = serve(vec![(
            404,
            vec![("Content-Length".to_string(), "0".to_string())],
            Vec::new(),
        )]);
        let base = format!("http://{}", server.addr);
        let err = download(pull_req(dir.path(), &base, false)).unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");
        assert!(!dir.path().join("model.gguf").exists());
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        server.handle.join().unwrap();
    }

    #[test]
    fn download_rejects_a_non_gguf_body_and_deletes_the_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let server = serve(vec![ok_body(b"NOPE, not a model".to_vec())]);
        let base = format!("http://{}", server.addr);
        let err = download(pull_req(dir.path(), &base, false)).unwrap_err();
        assert!(err.to_string().contains("not a GGUF model"), "{err}");
        assert!(!dir.path().join("model.gguf").exists());
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        server.handle.join().unwrap();
    }

    #[test]
    fn download_refuses_to_overwrite_without_force() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"GGUF-old").unwrap();
        // No server: the refusal happens before any request, so
        // there is nothing to serve and no thread to join.
        let base = "http://127.0.0.1:9";
        let err = download(pull_req(dir.path(), base, false)).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        // The old file is untouched.
        assert_eq!(
            std::fs::read(dir.path().join("model.gguf")).unwrap(),
            b"GGUF-old"
        );
    }

    #[test]
    fn download_with_force_replaces_the_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"GGUF-old").unwrap();
        let body = gguf_body();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, true)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        server.handle.join().unwrap();
    }

    #[test]
    fn download_keeps_the_part_file_after_a_cut_connection() {
        let dir = tempfile::tempdir().unwrap();
        // Claims 1024 bytes, sends 10, then closes.
        let server = serve(vec![(
            200,
            vec![("Content-Length".to_string(), "1024".to_string())],
            b"GGUF012345".to_vec(),
        )]);
        let base = format!("http://{}", server.addr);
        let err = download(pull_req(dir.path(), &base, false)).unwrap_err();
        assert!(err.to_string().contains("download failed"), "{err}");
        assert!(!dir.path().join("model.gguf").exists());
        // The partial file stays, so the next pull can resume it,
        // and so does the sidecar that identifies its source.
        assert_eq!(
            std::fs::read(dir.path().join("model.gguf.part")).unwrap(),
            b"GGUF012345"
        );
        let meta = load_sidecar(&dir.path().join("model.gguf.part.meta")).unwrap();
        assert_eq!(meta.total, Some(1024));
        assert!(meta.url.ends_with("/owner/repo/resolve/main/model.gguf"));
        server.handle.join().unwrap();
    }

    #[test]
    fn download_resumes_after_a_cut_connection() {
        let dir = tempfile::tempdir().unwrap();
        let mut body = b"GGUF".to_vec();
        body.extend_from_slice(&[7u8; 8192]);
        // The first connection cuts after 1000 body bytes.
        let server = serve_range(body.clone(), 2, true, Some(1000));
        let base = format!("http://{}", server.addr);
        let err = download(pull_req(dir.path(), &base, false)).unwrap_err();
        assert!(err.to_string().contains("download failed"), "{err}");
        let part = std::fs::read(dir.path().join("model.gguf.part")).unwrap();
        assert!(
            part.len() > 0 && part.len() < body.len(),
            "part len: {}",
            part.len()
        );
        assert_eq!(&part[..4], b"GGUF");
        // The same pull again resumes and finishes byte-identical.
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case(&format!("range: bytes={}-", part.len()))),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_restarts_when_the_server_ignores_range() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        // A partial file with the correct prefix: appending the
        // whole body to it would make the file too long.
        let server = serve_range(body.clone(), 1, false, None);
        let base = format!("http://{}", server.addr);
        seed_part(dir.path(), &base, &body[..512], body.len() as u64, None);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case("range: bytes=512-")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_discards_an_oversized_part_file() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        // A partial file longer than the file on the server.
        let mut stale = body.clone();
        stale.extend_from_slice(&[9u8; 512]);
        let server = serve_range(body.clone(), 2, true, None);
        let base = format!("http://{}", server.addr);
        // The sidecar says the file was even longer, so the
        // resume is attempted and the server answers 416.
        seed_part(dir.path(), &base, &stale, stale.len() as u64 + 512, None);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case(&format!("range: bytes={}-", stale.len()))),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_with_force_discards_the_part_file() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve_range(body.clone(), 1, true, None);
        let base = format!("http://{}", server.addr);
        seed_part(dir.path(), &base, b"stale bytes", 9999, Some("\"old\""));
        let path = download(pull_req(dir.path(), &base, true)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        // No Range header: --force starts over, it never resumes.
        let seen = server.seen_headers.lock_recover();
        assert!(
            !seen
                .iter()
                .any(|h| h.to_ascii_lowercase().starts_with("range:")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn remote_file_size_reads_the_head_response() {
        // x-linked-size wins over Content-Length, as on HF.
        let server = serve(vec![(
            200,
            vec![
                ("Content-Length".to_string(), "12".to_string()),
                ("x-linked-size".to_string(), "491400032".to_string()),
            ],
            Vec::new(),
        )]);
        let base = format!("http://{}", server.addr);
        let size = remote_file_size("owner/repo", "model.gguf", None, Some(&base)).unwrap();
        assert_eq!(size, Some(491400032));
        server.handle.join().unwrap();
    }

    #[test]
    fn remote_file_size_404_is_an_error_not_a_size() {
        let server = serve(vec![(
            404,
            vec![("Content-Length".to_string(), "0".to_string())],
            Vec::new(),
        )]);
        let base = format!("http://{}", server.addr);
        let err = remote_file_size("owner/repo", "model.gguf", None, Some(&base)).unwrap_err();
        assert!(err.contains("not found"), "{err}");
        server.handle.join().unwrap();
    }

    fn meta_with(total: Option<u64>, etag: Option<&str>, modified: Option<&str>) -> PartMeta {
        PartMeta {
            url: "http://example.invalid/owner/repo/resolve/main/model.gguf".to_string(),
            total,
            etag: etag.map(|e| e.to_string()),
            last_modified: modified.map(|m| m.to_string()),
            ..PartMeta::default()
        }
    }

    fn resumes(decision: ResumeDecision) -> bool {
        matches!(decision, ResumeDecision::Resume)
    }

    #[test]
    fn resume_decision_matching_etag_resumes() {
        let meta = meta_with(Some(1028), Some("\"abc\""), None);
        assert!(resumes(resume_decision(&meta, Some("\"abc\""), None, 1028)));
    }

    #[test]
    fn resume_decision_changed_etag_same_size_restarts() {
        // Same total, different ETag: the classic splice trap.
        let meta = meta_with(Some(1028), Some("\"abc\""), None);
        assert!(!resumes(resume_decision(
            &meta,
            Some("\"xyz\""),
            None,
            1028
        )));
    }

    #[test]
    fn resume_decision_changed_size_restarts() {
        let meta = meta_with(Some(1028), Some("\"abc\""), None);
        assert!(!resumes(resume_decision(
            &meta,
            Some("\"abc\""),
            None,
            2048
        )));
    }

    #[test]
    fn resume_decision_missing_validator_falls_back_to_size() {
        // Neither side ever sent a validator: URL (checked by
        // the caller) plus matching total is the fallback.
        let meta = meta_with(Some(1028), None, None);
        assert!(resumes(resume_decision(&meta, None, None, 1028)));
        // A changed size still restarts on that path.
        assert!(!resumes(resume_decision(&meta, None, None, 512)));
    }

    #[test]
    fn resume_decision_unconfirmed_validator_restarts() {
        // The sidecar has an ETag but the 206 repeats no
        // validator at all: silence is not confirmation.
        let meta = meta_with(Some(1028), Some("\"abc\""), None);
        assert!(!resumes(resume_decision(&meta, None, None, 1028)));
    }

    #[test]
    fn resume_decision_last_modified_is_a_validator_too() {
        let date = "Wed, 01 Jan 2025 00:00:00 GMT";
        let meta = meta_with(Some(1028), None, Some(date));
        assert!(resumes(resume_decision(&meta, None, Some(date), 1028)));
        assert!(!resumes(resume_decision(
            &meta,
            None,
            Some("Thu, 02 Jan 2025 00:00:00 GMT"),
            1028
        )));
    }

    #[test]
    fn resume_decision_nothing_checkable_restarts() {
        let meta = meta_with(None, None, None);
        assert!(!resumes(resume_decision(&meta, None, None, 1028)));
    }

    #[test]
    fn if_range_prefers_strong_etag_and_skips_weak() {
        let strong = meta_with(
            Some(1),
            Some("\"abc\""),
            Some("Wed, 01 Jan 2025 00:00:00 GMT"),
        );
        assert_eq!(if_range_value(&strong).as_deref(), Some("\"abc\""));
        let weak = meta_with(
            Some(1),
            Some("W/\"abc\""),
            Some("Wed, 01 Jan 2025 00:00:00 GMT"),
        );
        assert_eq!(
            if_range_value(&weak).as_deref(),
            Some("Wed, 01 Jan 2025 00:00:00 GMT")
        );
        let none = meta_with(Some(1), None, None);
        assert_eq!(if_range_value(&none), None);
    }

    #[test]
    fn sidecar_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf.part.meta");
        let meta = PartMeta {
            url: "https://huggingface.co/owner/repo/resolve/main/model.gguf".to_string(),
            total: Some(491400032),
            etag: Some("\"abc123\"".to_string()),
            last_modified: Some("Wed, 01 Jan 2025 00:00:00 GMT".to_string()),
            md5: Some("900150983cd24fb0d6963f7d28e17f72".to_string()),
            sha256: Some(
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_string(),
            ),
        };
        store_sidecar(&path, &meta).unwrap();
        let loaded = load_sidecar(&path).unwrap();
        assert_eq!(loaded.url, meta.url);
        assert_eq!(loaded.total, meta.total);
        assert_eq!(loaded.etag, meta.etag);
        assert_eq!(loaded.last_modified, meta.last_modified);
        assert_eq!(loaded.md5, meta.md5);
        assert_eq!(loaded.sha256, meta.sha256);
        // Garbage and a missing file both count as no sidecar.
        std::fs::write(&path, "not a sidecar\n").unwrap();
        assert!(load_sidecar(&path).is_none());
        assert!(load_sidecar(&dir.path().join("missing.meta")).is_none());
    }

    #[test]
    fn hashes_match_known_answers() {
        let mut sha = Sha256::new();
        sha.update(b"abc");
        assert_eq!(
            to_hex(&sha.finish()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let sha = Sha256::new();
        assert_eq!(
            to_hex(&sha.finish()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // A long input crossing many blocks, fed in odd pieces.
        let mut sha = Sha256::new();
        for _ in 0..1000 {
            sha.update(b"a");
        }
        assert_eq!(
            to_hex(&sha.finish()),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
        let mut md5 = Md5::new();
        md5.update(b"abc");
        assert_eq!(to_hex(&md5.finish()), "900150983cd24fb0d6963f7d28e17f72");
        let md5 = Md5::new();
        assert_eq!(to_hex(&md5.finish()), "d41d8cd98f00b204e9800998ecf8427e");
        let mut md5 = Md5::new();
        for _ in 0..1000 {
            md5.update(b"a");
        }
        assert_eq!(to_hex(&md5.finish()), "cabe45dcc9ae5b66ba86600cca6b8ba8");
    }

    #[test]
    fn checksum_headers_parse() {
        // Content-MD5 of "abc", base64 and hex forms.
        assert_eq!(
            parse_md5_header("kAFQmDzST7DWlj99KOF/cg==").as_deref(),
            Some("900150983cd24fb0d6963f7d28e17f72")
        );
        assert_eq!(
            parse_md5_header("900150983CD24FB0D6963F7D28E17F72").as_deref(),
            Some("900150983cd24fb0d6963f7d28e17f72")
        );
        assert_eq!(parse_md5_header("not a checksum"), None);
        // Content-Digest of "abc".
        assert_eq!(
            parse_sha256_digest("sha-256=:ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0=:")
                .as_deref(),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(parse_sha256_digest("md5=:kAFQmDzST7DWlj99KOF/cg==:"), None);
        assert_eq!(parse_sha256_digest("sha-256=:aGVsbG8=:"), None);
    }

    #[test]
    fn http_client_times_out_stalls_not_slow_downloads() {
        let agent = http_client();
        let config = agent.config();
        assert_eq!(config.timeout_per_read(), Some(READ_TIMEOUT));
        let timeouts = config.timeouts();
        assert_eq!(timeouts.connect, Some(CONNECT_TIMEOUT));
        assert_eq!(timeouts.recv_response, Some(RESPONSE_TIMEOUT));
        // No total cap: a slow large pull must not be killed.
        assert_eq!(timeouts.global, None);
        assert_eq!(timeouts.per_call, None);
        assert_eq!(timeouts.recv_body, None);
    }

    /// A 206 response for resuming `body` from `from`, with the
    /// given ETag.
    fn partial_body(body: &[u8], from: usize, etag: &str) -> (u16, Vec<(String, String)>, Vec<u8>) {
        (
            206,
            vec![
                (
                    "Content-Range".to_string(),
                    format!("bytes {from}-{}/{}", body.len() - 1, body.len()),
                ),
                (
                    "Content-Length".to_string(),
                    (body.len() - from).to_string(),
                ),
                ("ETag".to_string(), etag.to_string()),
            ],
            body[from..].to_vec(),
        )
    }

    #[test]
    fn download_resumes_with_matching_etag_and_if_range() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![partial_body(&body, 512, "\"v1\"")]);
        let base = format!("http://{}", server.addr);
        seed_part(
            dir.path(),
            &base,
            &body[..512],
            body.len() as u64,
            Some("\"v1\""),
        );
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case("range: bytes=512-")),
            "headers seen: {seen:?}"
        );
        assert!(
            seen.iter()
                .any(|h| h.eq_ignore_ascii_case("if-range: \"v1\"")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_restarts_when_etag_changed_at_same_size() {
        let dir = tempfile::tempdir().unwrap();
        let old_body = gguf_body();
        // Same length, different bytes after the magic.
        let mut new_body = b"GGUF".to_vec();
        new_body.extend_from_slice(&[3u8; 1024]);
        assert_eq!(old_body.len(), new_body.len());
        // The server ignores If-Range and answers 206 with the
        // new file's tail and ETag; the client must spot the
        // changed validator and fetch the whole new file.
        let server = serve(vec![
            partial_body(&new_body, 512, "\"v2\""),
            (
                200,
                vec![
                    ("Content-Length".to_string(), new_body.len().to_string()),
                    ("ETag".to_string(), "\"v2\"".to_string()),
                ],
                new_body.clone(),
            ),
        ]);
        let base = format!("http://{}", server.addr);
        seed_part(
            dir.path(),
            &base,
            &old_body[..512],
            old_body.len() as u64,
            Some("\"v1\""),
        );
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        // Byte-identical to the new file, not a splice.
        assert_eq!(std::fs::read(&path).unwrap(), new_body);
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        server.handle.join().unwrap();
    }

    #[test]
    fn download_discards_a_part_without_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        // Bytes of unknown origin: no sidecar, so no resume even
        // though the prefix happens to be right.
        std::fs::write(dir.path().join("model.gguf.part"), &body[..512]).unwrap();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock_recover();
        assert!(
            !seen
                .iter()
                .any(|h| h.to_ascii_lowercase().starts_with("range:")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_discards_a_part_from_another_url() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        // Same file name, but the sidecar names another repo.
        seed_part(dir.path(), &base, &body[..512], body.len() as u64, None);
        let sidecar = dir.path().join("model.gguf.part.meta");
        let text = std::fs::read_to_string(&sidecar)
            .unwrap()
            .replace("owner/repo", "other/repo");
        std::fs::write(&sidecar, text).unwrap();
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock_recover();
        assert!(
            !seen
                .iter()
                .any(|h| h.to_ascii_lowercase().starts_with("range:")),
            "headers seen: {seen:?}"
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn download_finishes_a_complete_part_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        // The whole file is already in the .part; the base URL
        // points nowhere, so any request would fail.
        let base = "http://127.0.0.1:9";
        seed_part(dir.path(), base, &body, body.len() as u64, Some("\"v1\""));
        let path = download(pull_req(dir.path(), base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
    }

    #[test]
    fn download_verifies_a_sha256_checksum_header() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let mut sha = Sha256::new();
        sha.update(&body);
        let server = serve(vec![(
            200,
            vec![
                ("Content-Length".to_string(), body.len().to_string()),
                ("x-checksum-sha256".to_string(), to_hex(&sha.finish())),
            ],
            body.clone(),
        )]);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        server.handle.join().unwrap();
    }

    #[test]
    fn download_deletes_everything_on_checksum_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        // Content-MD5 of "abc", which this body is not.
        let server = serve(vec![(
            200,
            vec![
                ("Content-Length".to_string(), body.len().to_string()),
                (
                    "Content-MD5".to_string(),
                    "kAFQmDzST7DWlj99KOF/cg==".to_string(),
                ),
            ],
            body,
        )]);
        let base = format!("http://{}", server.addr);
        let err = download(pull_req(dir.path(), &base, false)).unwrap_err();
        assert!(err.to_string().contains("MD5 checksum"), "{err}");
        assert!(!dir.path().join("model.gguf").exists());
        assert!(!dir.path().join("model.gguf.part").exists());
        assert!(!dir.path().join("model.gguf.part.meta").exists());
        server.handle.join().unwrap();
    }

    #[test]
    fn downloaded_file_registers_through_the_manager() {
        let dir = tempfile::tempdir().unwrap();
        let server = serve(vec![ok_body(gguf_body())]);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        // Registration is the manager's job, not the downloader's:
        // the downloaded file registers like any other model file.
        let mut manager = crate::manager::ModelManager::with_default_backends(
            crate::registry::ModelRegistry::new(),
        );
        assert_eq!(manager.register(&path).unwrap(), "model");
        assert_eq!(
            manager.state("model"),
            Some(crate::manager::ModelState::Registered)
        );
        server.handle.join().unwrap();
    }

    #[test]
    fn safetensors_pull_spec_is_refused_plainly() {
        let err = parse_pull_spec("owner/repo/model.safetensors", None).unwrap_err();
        assert!(err.to_string().contains("SafeTensors"), "{err}");
        assert!(err.to_string().contains(".gguf"), "{err}");
        let err = validate_pull_target("owner/repo", "model.gguf", Some("feat/x")).unwrap_err();
        assert!(err.to_string().contains("revision"), "{err}");
        assert_eq!(
            validate_pull_target("owner/repo", "model.gguf", None).unwrap(),
            (
                "owner/repo".to_string(),
                "model.gguf".to_string(),
                "main".to_string()
            )
        );
    }

    #[test]
    fn download_with_options_records_revision_etag_and_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![(
            200,
            vec![
                ("Content-Length".to_string(), body.len().to_string()),
                ("ETag".to_string(), "\"abc123\"".to_string()),
            ],
            body.clone(),
        )]);
        let base = format!("http://{}", server.addr);
        let outcome = download_with_options(
            pull_req(dir.path(), &base, false),
            DownloadOptions {
                revision: Some("v1.2"),
                compute_sha256: true,
                ..DownloadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(outcome.revision, "v1.2");
        assert_eq!(outcome.etag.as_deref(), Some("\"abc123\""));
        assert_eq!(outcome.size_bytes, body.len() as u64);
        let mut sha = Sha256::new();
        sha.update(&body);
        assert_eq!(
            outcome.sha256.as_deref(),
            Some(to_hex(&sha.finish()).as_str())
        );
        let seen = server.seen_headers.lock_recover();
        assert!(
            seen.iter()
                .any(|h| h.contains("/owner/repo/resolve/v1.2/model.gguf")),
            "request lines seen: {seen:?}"
        );
        drop(seen);
        server.handle.join().unwrap();
    }

    #[test]
    fn cancel_keeps_a_resumable_part_and_resume_finishes() {
        let dir = tempfile::tempdir().unwrap();
        let mut body = b"GGUF".to_vec();
        body.extend_from_slice(&[9u8; 600_000]);
        let server = serve_range(body.clone(), 2, true, None);
        let base = format!("http://{}", server.addr);
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let mut progress = move |_got: u64, _total: Option<u64>| {
            flag.store(true, Ordering::SeqCst);
        };
        let mut req = pull_req(dir.path(), &base, false);
        req.on_progress = Some(&mut progress);
        let err = download_with_options(
            req,
            DownloadOptions {
                cancel: Some(&cancel),
                ..DownloadOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
        let part_len = std::fs::metadata(dir.path().join("model.gguf.part"))
            .unwrap()
            .len();
        assert!(
            part_len > 0 && (part_len as usize) < body.len(),
            "{part_len}"
        );
        assert!(dir.path().join("model.gguf.part.meta").exists());
        assert!(!dir.path().join("model.gguf").exists());
        // Resume with the flag cleared finishes byte-identical.
        cancel.store(false, Ordering::SeqCst);
        let outcome = download_with_options(
            pull_req(dir.path(), &base, false),
            DownloadOptions {
                cancel: Some(&cancel),
                compute_sha256: true,
                ..DownloadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(outcome.resumed_from_bytes, part_len);
        assert_eq!(std::fs::read(&outcome.path).unwrap(), body);
        server.handle.join().unwrap();
    }

    #[test]
    fn total_known_hook_can_refuse_before_streaming() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        let mut seen_total = None;
        let mut hook = |total: Option<u64>, _have: u64| -> Result<()> {
            seen_total = total;
            Err(FalconError::Internal(
                "not enough disk space for this model".to_string(),
            ))
        };
        let err = download_with_options(
            pull_req(dir.path(), &base, false),
            DownloadOptions {
                on_total_known: Some(&mut hook),
                ..DownloadOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("disk space"), "{err}");
        assert_eq!(seen_total, Some(body.len() as u64));
        assert!(!dir.path().join("model.gguf").exists());
        // The sidecar stays, so the refusal is resumable state,
        // not a deleted download.
        assert!(dir.path().join("model.gguf.part.meta").exists());
        server.handle.join().unwrap();
    }

    #[test]
    fn parked_download_resumes_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let body = gguf_body();
        let server = serve(vec![ok_body(body.clone())]);
        let base = format!("http://{}", server.addr);
        let outcome = download_with_options(
            pull_req(dir.path(), &base, false),
            DownloadOptions {
                compute_sha256: true,
                ..DownloadOptions::default()
            },
        )
        .unwrap();
        server.handle.join().unwrap();
        park_as_part(&outcome, "owner/repo", "model.gguf", Some(&base)).unwrap();
        assert!(!dir.path().join("model.gguf").exists());
        assert!(dir.path().join("model.gguf.part").exists());
        // Complete partial file: no request needed, so a dead
        // base URL still finishes from the parked bytes.
        let again = download_with_options(
            pull_req(dir.path(), &base, false),
            DownloadOptions {
                compute_sha256: true,
                ..DownloadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(again.sha256, outcome.sha256);
        assert_eq!(std::fs::read(&again.path).unwrap(), body);
    }
}
