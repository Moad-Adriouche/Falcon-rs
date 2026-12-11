//! Download a GGUF model from Hugging Face and put it in the
//! model directory. One command, one file: `falcon pull
//! owner/repo/file.gguf`.
//!
//! The download streams to a temp file next to the destination,
//! the temp file is checked for the GGUF magic before it is
//! renamed into place, and a failed download leaves no registry
//! entry. An interrupted download keeps its temp file: the next
//! pull resumes it with a Range request, and --force starts over
//! instead. Registration is the caller's job: the CLI downloads,
//! then registers through the manager, the same way `models
//! load` does.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use falcon_core::{FalconError, Result};

use crate::formats::identify;

/// Where downloads come from: the Hugging Face resolve endpoint
/// for the main branch.
const DEFAULT_BASE_URL: &str = "https://huggingface.co";

/// Chunk size for the download stream.
const CHUNK_BYTES: usize = 256 * 1024;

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
    if file.is_empty() || !file.ends_with(".gguf") || file.contains('/') || file.contains('\\') {
        return Err(FalconError::Internal(format!(
            "bad file '{file}': expected a file name ending in '.gguf'"
        )));
    }
    Ok(file.to_string())
}

/// Download the requested file. Returns the final path. The
/// caller registers it; this function only fetches and verifies.
///
/// A cut connection or a Ctrl-C leaves the `.part` temp file in
/// place, and the next pull resumes from its length with a Range
/// request. Pass `force` to discard any partial file and start
/// over.
pub fn download(req: PullRequest<'_>) -> Result<PathBuf> {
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
    let url = format!("{base}/{}/resolve/main/{}", req.repo, req.file);
    let agent = http_client();

    // The temp file is the resume point: its length is how far
    // the last attempt got. --force starts over instead.
    let temp = req.model_dir.join(format!("{}.part", req.file));
    if req.force {
        let _ = std::fs::remove_file(&temp);
    }
    let mut resumed = std::fs::metadata(&temp).map(|m| m.len()).unwrap_or(0);

    // At most two attempts: the first may be a resume, the
    // second a restart from zero when the server cannot resume.
    // A restart reuses the response it already has when the
    // server answered 200 to the Range request; a 416 or a bad
    // 206 needs a fresh request, so the loop fetches again.
    let mut response = None;
    let mut total = None;
    for _ in 0..2 {
        let range = if resumed > 0 { Some(resumed) } else { None };
        let fetched = match fetch(&agent, &url, req.token, range) {
            Ok(r) => r,
            Err(ureq::Error::StatusCode(416)) if resumed > 0 => {
                // The partial file is longer than the file on the
                // server: the remote file shrank, or the part is
                // stale. Discard it and start over.
                eprintln!(
                    "partial download is larger than the file on the server; restarting from zero"
                );
                let _ = std::fs::remove_file(&temp);
                resumed = 0;
                continue;
            }
            Err(e) => return Err(map_http_error(e, req.repo, req.file)),
        };
        if resumed > 0 && fetched.status().as_u16() == 206 {
            match content_range(&fetched) {
                Some((start, range_total)) if start == resumed && range_total >= resumed => {
                    // Content-Length on a 206 is the bytes still
                    // to come; it must agree with the range total,
                    // or the remote file changed mid-download.
                    if let Some(remaining) = content_length(&fetched) {
                        if remaining != range_total - resumed {
                            eprintln!(
                                "file on the server changed since the partial download; restarting from zero"
                            );
                            let _ = std::fs::remove_file(&temp);
                            resumed = 0;
                            continue;
                        }
                    }
                    total = Some(range_total);
                    response = Some(fetched);
                    break;
                }
                _ => {
                    eprintln!(
                        "server answered the resume request in an unexpected way; restarting from zero"
                    );
                    let _ = std::fs::remove_file(&temp);
                    resumed = 0;
                    continue;
                }
            }
        }
        if resumed > 0 {
            // 200 despite the Range header: the server ignored
            // the request, so this body is the whole file again.
            eprintln!("server does not support resuming this download; restarting from zero");
            let _ = std::fs::remove_file(&temp);
            resumed = 0;
        }
        total = content_length(&fetched);
        response = Some(fetched);
        break;
    }
    let mut response = match response {
        Some(r) => r,
        None => {
            return Err(FalconError::Internal(
                "download failed: the server would not serve the file".to_string(),
            ));
        }
    };

    // Stream to a temp file in the same directory, so the final
    // rename is atomic and a failed download never leaves a
    // half-written model where a real one should be.
    let mut reader = response.body_mut().as_reader();
    let result = stream_to_file(&mut reader, &temp, total, resumed, req.on_progress);
    if let Err(e) = result {
        // Keep the temp file: the next pull resumes from it.
        return Err(e);
    }
    // The server said how long the file is: check the download
    // really got that far before trusting it.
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
        return Err(FalconError::Internal(format!(
            "downloaded file is not a GGUF model: {e}"
        )));
    }
    std::fs::rename(&temp, &dest).map_err(|e| FalconError::Io {
        path: Some(dest.clone()),
        source: e,
    })?;
    Ok(dest)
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
    let base = base_url.unwrap_or(DEFAULT_BASE_URL);
    let url = format!("{base}/{repo}/resolve/main/{file}");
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
    Ok(header("x-linked-size").or_else(|| header("content-length")))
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
    ureq::Agent::config_builder().tls_config(tls).build().into()
}

/// One GET to the resolve URL, with a Range header when resuming
/// from `range_from`. The raw error is returned so the caller can
/// tell a 416 (stale partial file) from a real failure.
fn fetch(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    range_from: Option<u64>,
) -> std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let mut request = agent
        .get(url)
        .header("User-Agent", "falcon/0.1.0")
        // Ask for the raw bytes: a gzipped body would make the
        // Content-Length total wrong for the progress display.
        .header("Accept-Encoding", "identity");
    if let Some(from) = range_from {
        request = request.header("Range", format!("bytes={from}-"));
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
        let n = reader.read(&mut buf).map_err(|e| {
            FalconError::Internal(format!("download failed while reading the body: {e}"))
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
        other => FalconError::Internal(format!("download of {target} failed: {other}")),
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
                let mut seen = seen.lock().unwrap();
                for line in text.lines().skip(1) {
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
                let mut seen = seen.lock().unwrap();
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
        // The request asked for raw bytes, not gzip.
        let seen = server.seen_headers.lock().unwrap();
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
        let seen = server.seen_headers.lock().unwrap();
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
        // The partial file stays, so the next pull can resume it.
        assert_eq!(
            std::fs::read(dir.path().join("model.gguf.part")).unwrap(),
            b"GGUF012345"
        );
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
        let seen = server.seen_headers.lock().unwrap();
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
        std::fs::write(dir.path().join("model.gguf.part"), &body[..512]).unwrap();
        let server = serve_range(body.clone(), 1, false, None);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock().unwrap();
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
        std::fs::write(dir.path().join("model.gguf.part"), &stale).unwrap();
        let server = serve_range(body.clone(), 2, true, None);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, false)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let seen = server.seen_headers.lock().unwrap();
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
        std::fs::write(dir.path().join("model.gguf.part"), b"stale bytes").unwrap();
        let server = serve_range(body.clone(), 1, true, None);
        let base = format!("http://{}", server.addr);
        let path = download(pull_req(dir.path(), &base, true)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        // No Range header: --force starts over, it never resumes.
        let seen = server.seen_headers.lock().unwrap();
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
}
