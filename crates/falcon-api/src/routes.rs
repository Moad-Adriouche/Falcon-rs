//! Route table. Read endpoints are open; generation endpoints
//! are open; the admin endpoints check the bearer token
//! inside their handlers (D-06). API keys carry a scope (see
//! `apikeys`): admin keys pass the same admin check, chat
//! keys cover generation and read endpoints only.
//!
//! The key scope guard below enforces the presented
//! credential, with one deliberate exception for local trust:
//!
//! - No `Authorization` header: the request passes. The
//!   server binds loopback by default and the browser
//!   boundary guard keeps web pages out, so local clients
//!   (the GUI backend, the CLI, curl) keep working with no
//!   key configured. Admin handlers still demand the token,
//!   so this exception never opens an admin route. It does
//!   mean generation stays open to anything that can reach
//!   the port: binding a non-loopback address without a
//!   reverse proxy in front exposes generation, keys or not.
//! - An `Authorization` header is present: it must be a valid
//!   bearer (the D-06 token or a live stored key), on every
//!   route. An invalid one is a 401, even on open routes, so
//!   a revoked or mistyped key fails loudly instead of
//!   silently falling back to the open path. OpenAI clients
//!   that send a dummy key must send a real one or none.
//! - A valid chat-scoped key on an admin route
//!   (`/models/load`, `/models/unload`, `/v1/keys...`) is a
//!   403: the credential is real, the scope is not enough.
//!
//! Every route also sits behind the browser boundary guard.
//! The server is localhost-only, but a web page in the user's
//! browser can still POST to localhost (CSRF) or point a domain
//! at 127.0.0.1 (DNS rebinding), so the guard checks the
//! headers a browser cannot forge: Host, Origin, and the
//! Content-Type a form post is limited to. Non-browser clients
//! (the GUI backend, the CLI, curl, OpenAI-compatible clients)
//! send no Origin and already use JSON, so they pass unchanged.

use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};

use crate::apikeys::{self, KeyScope};
use crate::errors::ApiError;
use crate::handlers::{
    chat_completions, completions, create_key, embeddings, get_model, hardware, health, list_keys,
    list_models, load_model, metrics, revoke_key, runtime_info, unload_model,
};
use crate::state::Runtime;

/// Build the router for a runtime. The guard expects the
/// configured API port in the Host header; `serve_listener`
/// passes the port it actually bound instead (tests bind
/// port 0 there).
pub fn router(rt: Arc<Runtime>) -> Router {
    let port = rt.config.api.port;
    router_on_port(rt, port)
}

/// Build the router expecting `bound_port` in the Host header.
/// The key store path is resolved once here; the file itself
/// is re-read on every auth check, so keys created or revoked
/// while the server runs apply without a restart.
pub(crate) fn router_on_port(rt: Arc<Runtime>, bound_port: u16) -> Router {
    router_with_keys(rt, bound_port, apikeys::keys_path())
}

/// `router_on_port` with an explicit key store, so tests never
/// read or write the real one.
fn router_with_keys(rt: Arc<Runtime>, bound_port: u16, keys_path: PathBuf) -> Router {
    let guard = KeyGuard {
        rt: rt.clone(),
        keys_path: keys_path.clone(),
    };
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/models/load", post(load_model))
        .route("/models/unload", post(unload_model))
        .route("/v1/keys", get(list_keys).post(create_key))
        .route("/v1/keys/{id}/revoke", post(revoke_key))
        .route("/hardware", get(hardware))
        .route("/runtime", get(runtime_info))
        .route("/metrics", get(metrics))
        .fallback(not_found)
        // Layers run outside-in: the browser boundary is added
        // last so it runs first, then the key scope guard,
        // then the handler (whose own admin check still runs).
        .layer(axum::Extension(std::sync::Arc::new(keys_path)))
        .layer(from_fn_with_state(guard, key_scope_guard))
        .layer(from_fn_with_state(bound_port, browser_boundary))
        .with_state(rt)
}

/// State for the key scope guard: the runtime (for the D-06
/// token) and the key store to check presented keys against.
#[derive(Clone)]
struct KeyGuard {
    rt: Arc<Runtime>,
    keys_path: PathBuf,
}

/// True for the routes whose handlers demand admin rights:
/// model load/unload and key management. Matched on the path
/// alone, so a chat key gets the same 403 whatever method it
/// tries.
fn is_admin_path(path: &str) -> bool {
    matches!(path, "/models/load" | "/models/unload" | "/v1/keys") || path.starts_with("/v1/keys/")
}

/// The presented-credential rule from the module docs. Runs
/// after the browser boundary, before the handler. It never
/// grants admin rights by itself: admin handlers re-check
/// with `require_admin`, this guard only refuses early with
/// the right status (401 for a bad credential, 403 for a
/// chat key on an admin route).
async fn key_scope_guard(State(guard): State<KeyGuard>, req: Request, next: Next) -> Response {
    let mut values = req.headers().get_all(header::AUTHORIZATION).iter();
    let Some(value) = values.next() else {
        // No credential presented: local trust, see the
        // module docs. Admin handlers still check.
        return next.run(req).await;
    };
    let presented = match (values.next(), value.to_str()) {
        (None, Ok(text)) => text
            .get(..7)
            .filter(|scheme| scheme.eq_ignore_ascii_case("Bearer "))
            .map(|_| &text[7..])
            .unwrap_or(""),
        _ => "",
    };
    if presented.is_empty() {
        return unauthorized_key();
    }
    match apikeys::authenticate_at(&guard.keys_path, guard.rt.admin_token(), presented) {
        None => unauthorized_key(),
        Some(KeyScope::Chat) if is_admin_path(req.uri().path()) => ApiError::new(
            StatusCode::FORBIDDEN,
            "forbidden_error",
            "insufficient_scope",
            "this API key is chat-scoped: it covers generation and read \
             endpoints only, not model load/unload or key management"
                .to_string(),
        )
        .into_response(),
        Some(_) => next.run(req).await,
    }
}

fn unauthorized_key() -> Response {
    let mut resp = ApiError::new(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "invalid_api_key",
        "the presented Authorization credential is not a valid API key \
         or admin token; send a live key, or no Authorization header \
         for local access"
            .to_string(),
    )
    .into_response();
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
    resp
}

async fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "not_found_error",
        "not_found",
        "unknown route".to_string(),
    )
}

/// The browser boundary. Rejects, in order:
///
/// 1. A Host header (or absolute-form URI authority) that is
///    not a loopback name or address, or whose port is not the
///    bound port: 403. This is what stops DNS rebinding, where
///    the browser believes it is talking to the attacker's
///    domain and sends that domain as Host. A request with no
///    Host at all cannot come from a browser (browsers always
///    send one), so it passes; that keeps HTTP/1.0 clients and
///    in-process callers working.
/// 2. An Origin header that is not a loopback origin: 403.
///    Browsers always send Origin on cross-origin requests and
///    cannot forge it; no Origin means a non-browser client.
///    `Origin: null` (sandboxed frame, file page) is rejected.
/// 3. `Sec-Fetch-Site: cross-site`: 403. Covers browser GETs
///    that carry no Origin, such as an `<img>` pointed at the
///    API. The header is browser-set and cannot be forged by
///    page script; non-browser clients do not send it.
/// 4. A state-changing method (POST, PUT, DELETE, PATCH)
///    without `Content-Type: application/json`: 415. A form
///    post can only send form media types, and sending JSON
///    cross-origin forces a CORS preflight, which this server
///    never approves. Parameters such as `; charset=utf-8`
///    are fine.
async fn browser_boundary(State(bound_port): State<u16>, req: Request, next: Next) -> Response {
    let headers = req.headers();

    // Host, plus the URI authority for absolute-form requests.
    let mut hosts: Vec<&str> = Vec::new();
    for value in headers.get_all(header::HOST) {
        match value.to_str() {
            Ok(text) => hosts.push(text),
            Err(_) => return forbidden("forbidden_host", HOST_MESSAGE),
        }
    }
    if let Some(authority) = req.uri().authority() {
        hosts.push(authority.as_str());
    }
    if hosts.len() > 1 && hosts.iter().any(|host| *host != hosts[0]) {
        return forbidden("forbidden_host", HOST_MESSAGE);
    }
    if let Some(host) = hosts.first() {
        if !is_loopback_authority(host, Some(bound_port)) {
            return forbidden("forbidden_host", HOST_MESSAGE);
        }
    }

    // Origin: absent is a non-browser client; present must be
    // a single loopback origin (any port: a local dev server
    // is still local).
    let mut origins = headers.get_all(header::ORIGIN).iter();
    if let Some(origin) = origins.next() {
        let ok = origins.next().is_none() && origin.to_str().is_ok_and(is_loopback_origin);
        if !ok {
            return forbidden(
                "forbidden_origin",
                "cross-origin browser requests are not accepted; \
                 Origin must be a loopback origin",
            );
        }
    }

    if let Some(site) = headers.get("sec-fetch-site") {
        if site.to_str().is_ok_and(|text| text.trim() == "cross-site") {
            return forbidden(
                "forbidden_cross_site",
                "cross-site browser requests are not accepted",
            );
        }
    }

    if matches!(
        *req.method(),
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    ) {
        let mut types = headers.get_all(header::CONTENT_TYPE).iter();
        let ok = match types.next() {
            Some(value) => types.next().is_none() && value.to_str().is_ok_and(is_json_content_type),
            None => false,
        };
        if !ok {
            return ApiError::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                "unsupported_media_type",
                "state-changing requests must use Content-Type: application/json".to_string(),
            )
            .into_response();
        }
    }

    next.run(req).await
}

const HOST_MESSAGE: &str =
    "Host must be a loopback address (localhost, 127.0.0.1, or [::1]) on the API port";

fn forbidden(code: &'static str, message: &str) -> Response {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "forbidden_error",
        code,
        message.to_string(),
    )
    .into_response()
}

/// True when `authority` is `localhost`, a loopback IP (the
/// whole 127.0.0.0/8 range, or `::1`), optionally followed by
/// `:port`. When `bound_port` is set, a present port must
/// match it; a missing port is accepted, since a browser
/// talking to a non-default port always includes it, and a
/// non-browser client can write any Host it likes anyway.
fn is_loopback_authority(authority: &str, bound_port: Option<u16>) -> bool {
    let Some((host, port)) = split_authority(authority) else {
        return false;
    };
    if let (Some(port), Some(bound)) = (port, bound_port) {
        if port != bound {
            return false;
        }
    }
    let host = host.strip_suffix('.').unwrap_or(host);
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// Split `host`, `host:port`, `[::1]`, or `[::1]:port`.
/// Anything with userinfo, a path, whitespace, or a malformed
/// port is rejected outright.
fn split_authority(authority: &str) -> Option<(&str, Option<u16>)> {
    let authority = authority.trim();
    if authority.is_empty()
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || "@/?#\\".contains(c))
    {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, tail) = rest.split_once(']')?;
        // Brackets are only for IP literals, never names.
        host.parse::<IpAddr>().ok()?;
        return match tail {
            "" => Some((host, None)),
            _ => Some((host, Some(parse_port(tail.strip_prefix(':')?)?))),
        };
    }
    match authority.split_once(':') {
        None => Some((authority, None)),
        Some((host, port)) => {
            if host.is_empty() || port.contains(':') {
                return None;
            }
            Some((host, Some(parse_port(port)?)))
        }
    }
}

fn parse_port(text: &str) -> Option<u16> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// True when an Origin value is `http://` or `https://` plus
/// a loopback authority. Serialized origins have no path,
/// query, or userinfo, so any of those means a forged or
/// malformed value. `null` is not a loopback origin.
fn is_loopback_origin(origin: &str) -> bool {
    let origin = origin.trim();
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    if authority.contains(['/', '?', '#', '@']) {
        return false;
    }
    is_loopback_authority(authority, None)
}

/// True for `application/json`, with any parameters
/// (`; charset=utf-8` and friends) allowed.
fn is_json_content_type(value: &str) -> bool {
    let media_type = value.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::body::{Body, to_bytes};
    use axum::http::Request as HttpRequest;
    use falcon_backends::{BackendRegistry, MockBackend};
    use falcon_core::config::FalconConfig;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    fn test_router() -> (Router, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = FalconConfig::default();
        config.model_dir = dir.path().to_path_buf();
        config.data_dir = dir.path().to_path_buf();
        config.api.admin_token = Some("test-admin-token".to_string());
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let rt = Arc::new(Runtime::with_backends(config, registry).unwrap());
        (router(rt), dir)
    }

    async fn call(
        app: Router,
        method: Method,
        uri: &str,
        headers: &[(&str, &str)],
        body: &str,
    ) -> (StatusCode, Value) {
        let mut builder = HttpRequest::builder().method(method).uri(uri);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let req = builder.body(Body::from(body.to_string())).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    #[test]
    fn loopback_hosts_pass_and_others_fail() {
        for good in [
            "localhost",
            "localhost:8080",
            "LOCALHOST:8080",
            "localhost.:8080",
            "127.0.0.1",
            "127.0.0.1:8080",
            "127.0.0.2:8080",
            "[::1]",
            "[::1]:8080",
        ] {
            assert!(is_loopback_authority(good, Some(8080)), "{good}");
        }
        for bad in [
            "evil.example",
            "evil.example:8080",
            "localhost.evil.example:8080",
            "192.168.1.10:8080",
            "0.0.0.0:8080",
            "localhost:9999",
            "127.0.0.1:80",
            "[::1]:9999",
            "user@localhost:8080",
            "localhost:8080/path",
            "localhost:",
            "localhost:abc",
            ":8080",
            "::1",
            "[localhost]:8080",
            "",
        ] {
            assert!(!is_loopback_authority(bad, Some(8080)), "{bad}");
        }
    }

    #[test]
    fn loopback_origins_pass_and_others_fail() {
        for good in [
            "http://localhost:5173",
            "https://localhost",
            "http://127.0.0.1:8080",
            "http://[::1]:3000",
        ] {
            assert!(is_loopback_origin(good), "{good}");
        }
        for bad in [
            "https://evil.example",
            "http://evil.example:8080",
            "http://localhost.evil.example",
            "null",
            "file://",
            "http://user@localhost:8080",
            "http://localhost:8080/path",
            "localhost:8080",
        ] {
            assert!(!is_loopback_origin(bad), "{bad}");
        }
    }

    #[test]
    fn json_content_type_with_parameters_passes() {
        assert!(is_json_content_type("application/json"));
        assert!(is_json_content_type("application/json; charset=utf-8"));
        assert!(is_json_content_type("Application/JSON ; charset=UTF-8"));
        assert!(!is_json_content_type("application/x-www-form-urlencoded"));
        assert!(!is_json_content_type("multipart/form-data; boundary=x"));
        assert!(!is_json_content_type("text/plain"));
        assert!(!is_json_content_type("application/jsonx"));
    }

    #[tokio::test]
    async fn evil_host_is_rejected_even_for_get() {
        let (app, _dir) = test_router();
        let (status, body) = call(
            app,
            Method::GET,
            "/health",
            &[("host", "evil.example:8080")],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "forbidden_host");
    }

    #[tokio::test]
    async fn wrong_port_host_is_rejected() {
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::GET,
            "/health",
            &[("host", "localhost:9999")],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn loopback_and_missing_host_gets_pass() {
        for headers in [
            vec![("host", "127.0.0.1:8080")],
            vec![("host", "localhost:8080")],
            vec![("host", "[::1]:8080")],
            vec![],
        ] {
            let (app, _dir) = test_router();
            let (status, _) = call(app, Method::GET, "/health", &headers, "").await;
            assert_eq!(status, StatusCode::OK, "{headers:?}");
        }
    }

    #[tokio::test]
    async fn cross_site_origin_is_rejected() {
        let (app, _dir) = test_router();
        let (status, body) = call(
            app,
            Method::POST,
            "/v1/completions",
            &[
                ("host", "127.0.0.1:8080"),
                ("origin", "https://evil.example"),
                ("content-type", "application/json"),
            ],
            &json!({"prompt": "hi"}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "forbidden_origin");
    }

    #[tokio::test]
    async fn null_origin_is_rejected() {
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::POST,
            "/v1/completions",
            &[
                ("host", "127.0.0.1:8080"),
                ("origin", "null"),
                ("content-type", "application/json"),
            ],
            &json!({"prompt": "hi"}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn form_content_type_is_rejected() {
        // The classic CSRF form post: no Origin check to save
        // us in old browsers, but a form cannot send JSON.
        let (app, _dir) = test_router();
        let (status, body) = call(
            app,
            Method::POST,
            "/models/load",
            &[
                ("host", "127.0.0.1:8080"),
                ("content-type", "application/x-www-form-urlencoded"),
            ],
            "model=evil",
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], "unsupported_media_type");
    }

    #[tokio::test]
    async fn missing_content_type_on_post_is_rejected() {
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::POST,
            "/v1/keys/some-id/revoke",
            &[("host", "127.0.0.1:8080")],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[tokio::test]
    async fn cross_site_fetch_metadata_is_rejected() {
        let (app, _dir) = test_router();
        let (status, body) = call(
            app,
            Method::GET,
            "/health",
            &[("host", "127.0.0.1:8080"), ("sec-fetch-site", "cross-site")],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "forbidden_cross_site");
    }

    #[tokio::test]
    async fn legitimate_no_origin_json_request_still_works() {
        // GUI backend / curl shape: loopback Host, no Origin,
        // JSON body. The request reaches the handler, which
        // refuses it for the missing admin token (401), proving
        // the guard let it through.
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::POST,
            "/models/load",
            &[
                ("host", "127.0.0.1:8080"),
                ("content-type", "application/json; charset=utf-8"),
            ],
            &json!({"model": "whatever"}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn loopback_origin_json_request_still_works() {
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::POST,
            "/models/load",
            &[
                ("host", "localhost:8080"),
                ("origin", "http://localhost:5173"),
                ("content-type", "application/json"),
            ],
            &json!({"model": "whatever"}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    /// A router whose key guard reads `keys_path`, with the
    /// same admin token as `test_router`. Built fresh per
    /// call because `oneshot` consumes the router.
    fn app_with_keys(keys_path: &std::path::Path) -> Router {
        let dir = tempfile::tempdir().unwrap();
        let mut config = FalconConfig::default();
        config.model_dir = dir.path().to_path_buf();
        config.data_dir = dir.path().to_path_buf();
        config.api.admin_token = Some("test-admin-token".to_string());
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let rt = Arc::new(Runtime::with_backends(config, registry).unwrap());
        // The runtime only needs the directory to exist while
        // it is built; leak it like the apikeys tests do.
        let _ = Box::leak(Box::new(dir));
        router_with_keys(rt, 8080, keys_path.to_path_buf())
    }

    #[tokio::test]
    async fn chat_key_reads_and_generates_but_not_admin() {
        let dir = tempfile::tempdir().unwrap();
        let keys = dir.path().join("api_keys.json");
        let (_, chat_secret) = apikeys::create_scoped(&keys, "chat", None, KeyScope::Chat).unwrap();
        let bearer = format!("Bearer {chat_secret}");
        let host = ("host", "127.0.0.1:8080");
        let auth = ("authorization", bearer.as_str());

        // Read endpoint: allowed.
        let (status, _) = call(
            app_with_keys(&keys),
            Method::GET,
            "/v1/models",
            &[host, auth],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        // Generation endpoint: reaches the handler (which
        // refuses for its own reasons, no model loaded), so
        // anything but an auth refusal proves the guard passed.
        let (status, _) = call(
            app_with_keys(&keys),
            Method::POST,
            "/v1/chat/completions",
            &[host, auth, ("content-type", "application/json")],
            &json!({"model": "whatever", "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        )
        .await;
        assert_ne!(status, StatusCode::UNAUTHORIZED);
        assert_ne!(status, StatusCode::FORBIDDEN);
        // Admin routes: 403 with the scope code, every one.
        for (method, uri) in [
            (Method::POST, "/models/load"),
            (Method::POST, "/models/unload"),
            (Method::GET, "/v1/keys"),
            (Method::POST, "/v1/keys"),
            (Method::POST, "/v1/keys/key_x/revoke"),
        ] {
            let (status, body) = call(
                app_with_keys(&keys),
                method,
                uri,
                &[host, auth, ("content-type", "application/json")],
                "{}",
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
            assert_eq!(body["error"]["code"], "insufficient_scope", "{uri}");
        }
        // Successful use was recorded on the key.
        let store = apikeys::load(&keys).unwrap();
        assert!(store.keys[0].last_used_unix.is_some());
    }

    #[tokio::test]
    async fn presented_invalid_credential_is_401_even_on_open_routes() {
        let dir = tempfile::tempdir().unwrap();
        let keys = dir.path().join("api_keys.json");
        let (_, secret) = apikeys::create(&keys, "real", None).unwrap();
        let host = ("host", "127.0.0.1:8080");
        for presented in [
            "Bearer fk_live_00000000000000000000000000000000",
            "Bearer sk-dummy-openai-key",
            "Bearer ",
            "Basic abc",
        ] {
            let (status, body) = call(
                app_with_keys(&keys),
                Method::GET,
                "/v1/models",
                &[host, ("authorization", presented)],
                "",
            )
            .await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{presented}");
            assert_eq!(body["error"]["code"], "invalid_api_key", "{presented}");
        }
        // A revoked key is invalid too, not a silent fallback
        // to the open local path.
        let store = apikeys::load(&keys).unwrap();
        apikeys::revoke(&keys, &store.keys[0].id).unwrap();
        let bearer = format!("Bearer {secret}");
        let (status, _) = call(
            app_with_keys(&keys),
            Method::GET,
            "/v1/models",
            &[host, ("authorization", bearer.as_str())],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn no_credential_keeps_local_trust_but_not_admin() {
        let dir = tempfile::tempdir().unwrap();
        let keys = dir.path().join("api_keys.json");
        apikeys::create_scoped(&keys, "chat", None, KeyScope::Chat).unwrap();
        let host = ("host", "127.0.0.1:8080");
        // Keys exist, but no header presented: read and
        // generation stay open for local clients.
        let (status, _) = call(app_with_keys(&keys), Method::GET, "/v1/models", &[host], "").await;
        assert_eq!(status, StatusCode::OK);
        // Admin still demands the token in the handler.
        let (status, _) = call(
            app_with_keys(&keys),
            Method::POST,
            "/models/load",
            &[host, ("content-type", "application/json")],
            &json!({"model": "whatever"}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        // The D-06 token passes the guard on read routes and
        // reaches the admin handler (which accepts it; the
        // load then fails for the unknown model, not auth).
        let (status, _) = call(
            app_with_keys(&keys),
            Method::POST,
            "/models/load",
            &[
                host,
                ("authorization", "Bearer test-admin-token"),
                ("content-type", "application/json"),
            ],
            &json!({"model": "whatever"}).to_string(),
        )
        .await;
        assert_ne!(status, StatusCode::UNAUTHORIZED);
        assert_ne!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn unknown_route_is_still_guarded() {
        let (app, _dir) = test_router();
        let (status, _) = call(
            app,
            Method::GET,
            "/nope",
            &[("host", "evil.example:8080")],
            "",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        let (app, _dir) = test_router();
        let (status, _) = call(app, Method::GET, "/nope", &[("host", "127.0.0.1:8080")], "").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
