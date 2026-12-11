//! Blocking HTTP client for talking to a running `falcon serve`
//! server. Shared by `ps`, `remote` and `restart`, so the address
//! and token rules live in one place (D-NEW, Wave 1).
//!
//! Address: `http://<api.host>:<api.port>` from the loaded config
//! (defaults 127.0.0.1:8080). Token: `api.admin_token` from the
//! config; when it is unset the server generated one at startup
//! and printed it once to stderr, so the client cannot guess it
//! and says so instead of sending a request that must fail.

use std::time::Duration;

use falcon_core::config::FalconConfig;
use falcon_core::error::{FalconError, Result};
use serde_json::Value;

/// Connect timeout for every request.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Read timeout for model loads. A large model on a slow disk
/// can take minutes to load; giving up early only misleads,
/// because the server keeps loading after the client leaves.
/// Ten minutes is generous without hanging forever.
const LOAD_READ_TIMEOUT: Duration = Duration::from_secs(600);
/// Read timeout for the fast read endpoints.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Client for the running server.
pub struct ServerClient {
    base_url: String,
    token: Option<String>,
    agent: ureq::Agent,
}

impl ServerClient {
    /// Build from the loaded config: address from `api.host` /
    /// `api.port`, token from `api.admin_token` when set.
    pub fn from_config(config: &FalconConfig) -> Self {
        let base_url = format!("http://{}:{}", config.api.host, config.api.port);
        Self::new(base_url, config.api.admin_token.clone())
    }

    /// Build from an explicit base URL and token. Tests use this
    /// to point at a stub server.
    pub fn new(base_url: String, token: Option<String>) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_recv_response(Some(READ_TIMEOUT))
            .timeout_recv_body(Some(READ_TIMEOUT))
            .http_status_as_error(false)
            .build()
            .into();
        Self {
            base_url,
            token,
            agent,
        }
    }

    /// The base URL this client talks to, for error messages.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The admin token, or a clear error telling the user where
    /// to find one. Never prints the token itself.
    fn require_token(&self) -> Result<&str> {
        self.token
            .as_deref()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| {
                FalconError::Internal(
                    "no admin token configured: set api.admin_token in the config, \
                 or copy the token the server printed once to stderr at startup"
                        .to_string(),
                )
            })
    }

    fn get(&self, path: &str) -> Result<Value> {
        let url = format!("{}{path}", self.base_url);
        let mut response = self
            .agent
            .get(&url)
            .call()
            .map_err(|e| self.map_error(e, &url))?;
        self.read_json(&mut response, &url)
    }

    /// POST with a long read timeout. `action` names what the
    /// server is doing ("load", "unload") for the timeout
    /// message: the server keeps working after the client gives
    /// up, so the message must say that instead of looking like
    /// a failed load.
    fn post(&self, path: &str, body: &Value, timeout: Duration, action: &str) -> Result<Value> {
        let token = self.require_token()?.to_string();
        let url = format!("{}{path}", self.base_url);
        let body_text = serde_json::to_string(body)
            .map_err(|e| FalconError::Internal(format!("failed to render request JSON: {e}")))?;
        let mut response = self
            .agent
            .post(&url)
            .header("Authorization", format!("Bearer {token}"))
            .config()
            // The response headers only arrive once the load is
            // done, so both waits need the long timeout.
            .timeout_recv_response(Some(timeout))
            .timeout_recv_body(Some(timeout))
            .build()
            .content_type("application/json")
            .send(body_text)
            .map_err(|e| match e {
                ureq::Error::Timeout(ureq::Timeout::Connect | ureq::Timeout::Resolve) => {
                    self.map_error(e, &url)
                }
                ureq::Error::Timeout(_) => FalconError::Internal(format!(
                    "timed out after {}s waiting for the server to {action} the model; \
                     the server may still be working on it, check with `falcon ps`",
                    timeout.as_secs()
                )),
                other => self.map_error(other, &url),
            })?;
        self.read_json(&mut response, &url)
    }

    /// Read a JSON body, turning an error status into the server's
    /// own message when it sent one.
    fn read_json(
        &self,
        response: &mut ureq::http::Response<ureq::Body>,
        url: &str,
    ) -> Result<Value> {
        let status = response.status();
        let text = response.body_mut().read_to_string().unwrap_or_default();
        if !(200..300).contains(&status.as_u16()) {
            let message = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| {
                    if text.trim().is_empty() {
                        format!("server returned HTTP {}", status.as_u16())
                    } else {
                        text.trim().to_string()
                    }
                });
            return Err(FalconError::Internal(format!(
                "{url}: HTTP {}: {message}",
                status.as_u16()
            )));
        }
        serde_json::from_str(&text)
            .map_err(|e| FalconError::Internal(format!("{url}: server returned invalid JSON: {e}")))
    }

    /// A transport failure (including no server listening) becomes
    /// a message that names the address and the fix.
    fn map_error(&self, err: ureq::Error, url: &str) -> FalconError {
        match err {
            ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::HostNotFound => {
                FalconError::Internal(format!(
                    "no server running at {url} (start one with `falcon serve`)"
                ))
            }
            other => FalconError::Internal(format!("request to {url} failed: {other}")),
        }
    }

    /// `GET /health`.
    pub fn health(&self) -> Result<Value> {
        self.get("/health")
    }

    /// `GET /runtime`.
    pub fn runtime_json(&self) -> Result<Value> {
        self.get("/runtime")
    }

    /// `POST /models/load` with the model name or path.
    pub fn load_model(&self, name_or_path: &str) -> Result<Value> {
        self.post(
            "/models/load",
            &serde_json::json!({ "model": name_or_path }),
            LOAD_READ_TIMEOUT,
            "load",
        )
    }

    /// `POST /models/unload` for the named model.
    pub fn unload_model(&self, name: &str) -> Result<Value> {
        self.post(
            "/models/unload",
            &serde_json::json!({ "model": name }),
            LOAD_READ_TIMEOUT,
            "unload",
        )
    }
}

/// The loaded model from a `/runtime` response: name, backend and
/// context, or `None` when no model is loaded.
pub fn loaded_model_name(runtime: &Value) -> Option<String> {
    runtime
        .get("loaded_model")
        .and_then(|m| m.get("name"))
        .and_then(|n| n.as_str())
        .map(str::to_string)
}

/// True when the error means nothing listens at the configured
/// address: the message `map_error` builds for transport
/// failures (connection refused, timeout, unknown host).
fn is_no_server(err: &FalconError) -> bool {
    match err {
        FalconError::Internal(message) => message.starts_with("no server running at "),
        _ => false,
    }
}

/// True when the local server currently holds the named model
/// loaded. A server that is not running means `false`, so `falcon
/// rm` proceeds as it does today when nothing serves. Any other
/// failure (the server answers but `/runtime` fails) is an error,
/// so `rm` never deletes blind while a server might hold the
/// model. The refusal wording matches the GUI model delete
/// ("{name} is currently loaded. Unload it first, then delete
/// it."); the caller adds the `cannot remove` lead.
pub fn server_holds_model(client: &ServerClient, name: &str) -> Result<bool> {
    match client.runtime_json() {
        Ok(runtime) => Ok(loaded_model_name(&runtime).as_deref() == Some(name)),
        Err(e) if is_no_server(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Queue counts from a `/runtime` response: (queued, running).
pub fn queue_counts(runtime: &Value) -> (u64, u64) {
    let queued = runtime
        .get("scheduler")
        .and_then(|s| s.get("queued"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let running = runtime
        .get("scheduler")
        .and_then(|s| s.get("running"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    (queued, running)
}

/// Format uptime seconds as `1h2m3s` (or `45s` when short).
pub fn format_uptime(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}h{m}m{s}s")
    } else if m > 0 {
        format!("{m}m{s}s")
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;

    /// A one-shot stub server: answers one request with the canned
    /// body, then exits. Returns the base URL to call.
    fn stub_server(status: u16, body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(());
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        rx.recv().unwrap();
        format!("http://{addr}")
    }

    #[test]
    fn from_config_uses_host_port_and_token() {
        let mut config = FalconConfig::default();
        config.api.host = "127.0.0.1".to_string();
        config.api.port = 9090;
        config.api.admin_token = Some("secret".to_string());
        let client = ServerClient::from_config(&config);
        assert_eq!(client.base_url(), "http://127.0.0.1:9090");
        assert_eq!(client.require_token().unwrap(), "secret");
    }

    #[test]
    fn from_config_defaults_to_localhost_8080() {
        let config = FalconConfig::default();
        let client = ServerClient::from_config(&config);
        assert_eq!(client.base_url(), "http://127.0.0.1:8080");
    }

    #[test]
    fn missing_token_is_a_clear_error() {
        let client = ServerClient::new("http://127.0.0.1:8080".to_string(), None);
        let err = client.require_token().unwrap_err();
        assert!(err.to_string().contains("api.admin_token"));
        let err = client.load_model("x").unwrap_err();
        assert!(err.to_string().contains("api.admin_token"));
    }

    #[test]
    fn runtime_parses_loaded_model_and_queue() {
        let base = stub_server(
            200,
            r#"{"loaded_model":{"name":"qwen","backend":"llama-cpp","context_tokens":4096},"scheduler":{"queued":1,"running":2},"uptime_secs":65}"#,
        );
        let client = ServerClient::new(base, None);
        let runtime = client.runtime_json().unwrap();
        assert_eq!(loaded_model_name(&runtime).as_deref(), Some("qwen"));
        assert_eq!(queue_counts(&runtime), (1, 2));
        assert_eq!(format_uptime(65), "1m5s");
        assert_eq!(format_uptime(3661), "1h1m1s");
        assert_eq!(format_uptime(45), "45s");
    }

    #[test]
    fn no_server_is_a_clear_error() {
        let client = ServerClient::new("http://127.0.0.1:1".to_string(), None);
        let err = client.health().unwrap_err();
        assert!(err.to_string().contains("no server running"));
        assert!(err.to_string().contains("falcon serve"));
    }

    #[test]
    fn error_status_surfaces_the_server_message() {
        let base = stub_server(
            401,
            r#"{"error":{"message":"admin endpoints need a bearer token","type":"auth_error","code":"unauthorized"}}"#,
        );
        let client = ServerClient::new(base, Some("wrong".to_string()));
        let err = client.load_model("x").unwrap_err();
        assert!(err.to_string().contains("HTTP 401"));
        assert!(err.to_string().contains("bearer token"));
    }

    #[test]
    fn load_posts_the_model_name() {
        let base = stub_server(
            200,
            r#"{"model":"qwen","backend":"llama-cpp","state":"loaded","context_tokens":4096}"#,
        );
        let client = ServerClient::new(base, Some("secret".to_string()));
        let out = client.load_model("qwen").unwrap();
        assert_eq!(out["state"], "loaded");
    }

    #[test]
    fn load_timeout_is_long_enough_for_slow_disks() {
        // 30s gave up on loads that then succeeded (BUG-16).
        assert!(LOAD_READ_TIMEOUT >= Duration::from_secs(600));
    }

    #[test]
    fn load_timeout_says_the_server_may_still_be_loading() {
        // A stub that accepts, then waits before answering.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                std::thread::sleep(Duration::from_secs(2));
                let body = r#"{"state":"loaded"}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let client = ServerClient::new(format!("http://{addr}"), Some("secret".to_string()));
        let err = client
            .post(
                "/models/load",
                &serde_json::json!({ "model": "qwen" }),
                Duration::from_millis(200),
                "load",
            )
            .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("timed out"), "{text}");
        assert!(text.contains("may still be working"), "{text}");
        assert!(text.contains("falcon ps"), "{text}");
    }

    #[test]
    fn server_holds_model_matches_the_loaded_name() {
        let base = stub_server(
            200,
            r#"{"loaded_model":{"name":"qwen","backend":"llama-cpp","context_tokens":4096}}"#,
        );
        let client = ServerClient::new(base, None);
        assert!(server_holds_model(&client, "qwen").unwrap());
    }

    #[test]
    fn server_holds_model_is_false_for_another_model() {
        let base = stub_server(
            200,
            r#"{"loaded_model":{"name":"qwen","backend":"llama-cpp","context_tokens":4096}}"#,
        );
        let client = ServerClient::new(base, None);
        assert!(!server_holds_model(&client, "other").unwrap());
    }

    #[test]
    fn server_holds_model_is_false_when_nothing_is_loaded() {
        let base = stub_server(200, r#"{"loaded_model":null}"#);
        let client = ServerClient::new(base, None);
        assert!(!server_holds_model(&client, "qwen").unwrap());
    }

    #[test]
    fn server_holds_model_is_false_when_no_server_runs() {
        // Port 1 never listens: the check reports "no server",
        // so `rm` proceeds as it does today.
        let client = ServerClient::new("http://127.0.0.1:1".to_string(), None);
        assert!(!server_holds_model(&client, "qwen").unwrap());
    }

    #[test]
    fn server_holds_model_errors_when_runtime_fails() {
        // The server answers but /runtime fails: `rm` must not
        // delete blind while a server might hold the model.
        let base = stub_server(500, r#"{"error":{"message":"boom"}}"#);
        let client = ServerClient::new(base, None);
        assert!(server_holds_model(&client, "qwen").is_err());
    }
}
