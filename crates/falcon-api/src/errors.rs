//! API errors: every failure is an HTTP status plus a JSON error
//! body, never a bare status or a stack trace. Internal paths are
//! redacted from messages before they leave the server.

use std::path::{Path, PathBuf};

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use falcon_core::FalconError;
use serde_json::json;

/// One API failure, mapped to a status and a JSON body.
#[derive(Debug, Clone)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    message: String,
}

impl ApiError {
    pub fn new(
        status: StatusCode,
        kind: &'static str,
        code: &'static str,
        message: String,
    ) -> Self {
        Self {
            status,
            kind,
            code,
            message,
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "bad_request",
            message.into(),
        )
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            message.into(),
        )
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "not_found",
            message.into(),
        )
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::CONFLICT,
            "conflict_error",
            "conflict",
            message.into(),
        )
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            "service_unavailable",
            message.into(),
        )
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            message.into(),
        )
    }

    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn kind(&self) -> &'static str {
        self.kind
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    /// Map a [`FalconError`] to an API error. Messages that name a
    /// client-side problem (bad request, unknown model, busy model)
    /// get 4xx; memory pressure gets 503; the rest is a 500.
    /// Paths in `redact` are replaced before the message is sent.
    pub fn from_falcon(err: FalconError, redact: &[PathBuf]) -> Self {
        match &err {
            // The caller asked for something invalid (over-limit
            // embedding, too many inputs): a plain 400, decided
            // by the error type, not by reading the message.
            FalconError::InvalidRequest(text) => Self::bad_request(redact_paths(text, redact)),
            FalconError::Memory(_) => Self::unavailable(redact_paths(&err.to_string(), redact)),
            FalconError::Lifecycle(_) => Self::conflict(redact_paths(&err.to_string(), redact)),
            FalconError::NotImplemented(_) => Self::new(
                StatusCode::NOT_IMPLEMENTED,
                "server_error",
                "not_implemented",
                redact_paths(&err.to_string(), redact),
            ),
            // Internal errors carry the plain message, without the
            // "internal error: " prefix: a client mistake reported
            // as an Internal error (bad prompt, bad sampling) must
            // not look like a server failure.
            FalconError::Internal(text) => {
                let message = redact_paths(text, redact);
                classify_internal(text, message)
            }
            FalconError::Config(_) | FalconError::InvalidConfig { .. } => {
                Self::internal(redact_paths(&err.to_string(), redact))
            }
            FalconError::Io { .. } => Self::internal(redact_paths(&err.to_string(), redact)),
        }
    }
}

/// True when this failure is the server's fault (the status
/// `from_falcon` would give it is 5xx). `/metrics` counts only
/// these as errors: a 4xx refusal is the client being told no,
/// not a server failure, and counting it makes the error count
/// useless for alerting.
pub fn is_server_error(err: &FalconError) -> bool {
    match err {
        FalconError::InvalidRequest(_) | FalconError::Lifecycle(_) => false,
        FalconError::Internal(text) => classify_internal(text, String::new())
            .status()
            .is_server_error(),
        FalconError::Memory(_)
        | FalconError::NotImplemented(_)
        | FalconError::Config(_)
        | FalconError::InvalidConfig { .. }
        | FalconError::Io { .. } => true,
    }
}

/// Sort an internal-error message into a client error when the
/// text says what the client did wrong, else a 500.
fn classify_internal(text: &str, message: String) -> ApiError {
    if text.starts_with("unknown model") {
        return ApiError::not_found(message);
    }
    if text.starts_with("no model is loaded")
        || text.starts_with("cannot unload model")
        || text.starts_with("model '")
        || text.starts_with("cannot unregister model")
    {
        return ApiError::conflict(message);
    }
    if text.starts_with("prompt must not be empty")
        || text.starts_with("prompt (")
        || text.starts_with("chat messages must not be empty")
        || text.starts_with("chat message with role")
        || text.starts_with("prompt and chat messages cannot both be set")
        || text.starts_with("max_tokens")
        || text.starts_with("temperature")
        || text.starts_with("top_k")
        || text.starts_with("top_p")
        || text.starts_with("repeat_penalty")
        || text.starts_with("presence_penalty")
        || text.starts_with("frequency_penalty")
        || text.starts_with("min_p")
        || text.starts_with("timeout must be greater than zero")
        || text.starts_with("context overflow")
    {
        return ApiError::bad_request(message);
    }
    ApiError::internal(message)
}

/// Replace internal paths in a message with a placeholder, so an
/// error body never leaks where files live on disk. Only full
/// paths are replaced: bare words are left alone, so a message
/// that happens to contain a directory name stays readable.
/// Each path is also matched with the other separator style
/// (`C:\Users\...` in the environment, `C:/Users/...` in a
/// message, or the reverse) and without a trailing separator,
/// and matching is case-insensitive on Windows, whose file
/// system is. Callers pass longest paths first (see
/// `redaction_paths`) so a nested path is replaced before its
/// parent.
pub fn redact_paths(message: &str, redact: &[PathBuf]) -> String {
    redact_paths_matching(message, redact, cfg!(windows))
}

fn redact_paths_matching(message: &str, redact: &[PathBuf], case_insensitive: bool) -> String {
    let mut out = message.to_string();
    for path in redact {
        let text = path.display().to_string();
        // A one-character root (`/`, `C`) would mangle every
        // message instead of redacting anything.
        if text.len() < 2 {
            continue;
        }
        let mut variants = vec![text.clone()];
        let swapped = if text.contains('\\') {
            text.replace('\\', "/")
        } else {
            text.replace('/', "\\")
        };
        if swapped != text {
            variants.push(swapped);
        }
        let trimmed: Vec<String> = variants
            .iter()
            .map(|variant| variant.trim_end_matches(['/', '\\']).to_string())
            .filter(|variant| variant.len() >= 2)
            .collect();
        variants.extend(trimmed);
        variants.sort();
        variants.dedup();
        // Longest variant first within one path too.
        variants.sort_by(|a, b| b.len().cmp(&a.len()));
        for variant in variants {
            out = replace_path_text(&out, &variant, case_insensitive);
        }
    }
    out
}

/// Replace every occurrence of `needle` with `<path>`.
/// Case-insensitive matching folds ASCII only, which is safe
/// on UTF-8 bytes (ASCII letters never appear inside a
/// multi-byte sequence) and matches how Windows compares the
/// ASCII parts of a path.
fn replace_path_text(message: &str, needle: &str, case_insensitive: bool) -> String {
    if !case_insensitive {
        return message.replace(needle, "<path>");
    }
    let haystack = message.as_bytes();
    let needle_bytes = needle.as_bytes();
    if needle_bytes.is_empty() || needle_bytes.len() > haystack.len() {
        return message.to_string();
    }
    let mut out = String::with_capacity(message.len());
    let mut start = 0;
    let mut index = 0;
    while index + needle_bytes.len() <= haystack.len() {
        if haystack[index..index + needle_bytes.len()].eq_ignore_ascii_case(needle_bytes) {
            out.push_str(&message[start..index]);
            out.push_str("<path>");
            index += needle_bytes.len();
            start = index;
        } else {
            index += 1;
        }
    }
    out.push_str(&message[start..]);
    out
}

/// Paths that must never appear in an error body: the model
/// directory plus every per-user root for this OS from
/// `falcon_core::paths::redaction_candidates` (home, and on
/// Windows the profile, `APPDATA` and `LOCALAPPDATA` roots,
/// where there is usually no `HOME` to redact; on Linux the
/// XDG bases as well). Longest first, deduplicated.
pub fn redaction_paths(model_dir: &Path) -> Vec<PathBuf> {
    let mut paths = vec![model_dir.to_path_buf()];
    for candidate in falcon_core::paths::redaction_candidates() {
        if !paths.contains(&candidate) {
            paths.push(candidate);
        }
    }
    paths.sort_by(|a, b| {
        b.as_os_str()
            .len()
            .cmp(&a.as_os_str().len())
            .then_with(|| a.cmp(b))
    });
    paths
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "code": self.code,
            },
        }));
        (self.status, body).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_errors_are_503() {
        let err = ApiError::from_falcon(FalconError::memory("model needs 2 GiB"), &[]);
        assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn unknown_model_is_404() {
        let err = ApiError::from_falcon(
            FalconError::Internal("unknown model 'foo'".to_string()),
            &[],
        );
        assert_eq!(err.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn validation_messages_are_400() {
        let err = ApiError::from_falcon(
            FalconError::Internal("prompt must not be empty".to_string()),
            &[],
        );
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        let err = ApiError::from_falcon(
            FalconError::Internal(
                "prompt (5251 tokens) + max_tokens (16) exceeds the context window (4096 tokens)"
                    .to_string(),
            ),
            &[],
        );
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn busy_model_is_409() {
        let err =
            ApiError::from_falcon(FalconError::Internal("no model is loaded".to_string()), &[]);
        assert_eq!(err.status(), StatusCode::CONFLICT);
    }

    #[test]
    fn invalid_request_is_400() {
        let err = ApiError::from_falcon(
            FalconError::invalid_request(
                "text (4000 tokens) exceeds the embedding batch limit (2048 tokens)",
            ),
            &[],
        );
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        assert!(!is_server_error(&FalconError::invalid_request("nope")));
    }

    #[test]
    fn server_error_classification_matches_the_status() {
        assert!(is_server_error(&FalconError::Internal(
            "llama.cpp failed to decode a token: boom".to_string()
        )));
        assert!(is_server_error(&FalconError::memory("does not fit")));
        // Client errors and refusals are not server errors.
        assert!(!is_server_error(&FalconError::Internal(
            "prompt must not be empty".to_string()
        )));
        assert!(!is_server_error(&FalconError::Internal(
            "unknown model 'foo'".to_string()
        )));
        assert!(!is_server_error(&FalconError::lifecycle("busy")));
    }

    #[test]
    fn other_internal_errors_are_500() {
        let err = ApiError::from_falcon(
            FalconError::Internal("selected backend 'x' is not registered".to_string()),
            &[],
        );
        assert_eq!(err.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[test]
    fn paths_are_redacted_from_messages() {
        let dir = PathBuf::from("/home/test/.local/share/falcon/models");
        let out = redact_paths(
            "file '/home/test/.local/share/falcon/models/foo.gguf' is too small",
            &[dir],
        );
        assert!(!out.contains("/home/test"));
        assert!(out.contains("<path>/foo.gguf"));
    }

    #[test]
    fn redaction_matches_the_other_separator_style() {
        // Environment form with backslashes, message form
        // with forward slashes (and the reverse below): the
        // Windows profile root must not leak either way.
        let profile = PathBuf::from("C:\\Users\\test");
        let out = redact_paths(
            "cannot open C:/Users/test/AppData/Local/Falcon/api_keys.json",
            &[profile],
        );
        assert!(!out.contains("Users"), "{out}");
        assert!(out.contains("<path>/AppData/Local/Falcon"), "{out}");

        let profile = PathBuf::from("/win/Users/test");
        let out = redact_paths("cannot open \\win\\Users\\test\\secret.txt", &[profile]);
        assert!(!out.contains("Users"), "{out}");
    }

    #[test]
    fn redaction_is_case_insensitive_when_asked() {
        // The Windows matching mode, exercised from any host.
        let profile = PathBuf::from("C:\\Users\\Test");
        let out = redact_paths_matching(
            "cannot open c:\\users\\test\\AppData\\Local\\Falcon\\x.json",
            &[profile],
            true,
        );
        assert!(!out.to_lowercase().contains("users"), "{out}");
        assert!(out.contains("<path>\\AppData"), "{out}");
        // Case-sensitive mode leaves a differently cased path
        // alone, which is correct on Linux.
        let profile = PathBuf::from("/home/Test");
        let out = redact_paths_matching("cannot open /home/test/x", &[profile], false);
        assert_eq!(out, "cannot open /home/test/x");
    }

    #[test]
    fn redaction_never_replaces_a_root_or_empty_path() {
        let out = redact_paths("a/b/c", &[PathBuf::from("/"), PathBuf::new()]);
        assert_eq!(out, "a/b/c");
        // A trailing separator on the stored path still
        // redacts the bare form in a message.
        let out = redact_paths(
            "cannot open /home/test today",
            &[PathBuf::from("/home/test/")],
        );
        assert_eq!(out, "cannot open <path> today");
    }

    #[test]
    fn redaction_paths_include_the_model_dir_longest_first() {
        let model_dir = PathBuf::from("/srv/falcon/models");
        let paths = redaction_paths(&model_dir);
        assert!(paths.contains(&model_dir));
        let lengths: Vec<usize> = paths.iter().map(|p| p.as_os_str().len()).collect();
        assert!(lengths.windows(2).all(|pair| pair[0] >= pair[1]));
    }
}
