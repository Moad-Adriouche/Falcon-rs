//! HTTP-level tests for the API, against a mock backend. No real
//! model is needed here; the real-model gate lives in
//! `real_model.rs` (ignored, `FALCON_TEST_MODEL`) and in the
//! manual curl run recorded in `docs/PHASE_9_REPORT.md`.

use std::io::Write;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use falcon_api::Runtime;
use falcon_backends::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    BackendRegistry, ChatMessage, GenerationEvent, GenerationRequest, GenerationStream,
    InferenceBackend, MockBackend, ModelFormat, ModelHandle, ModelSpec,
};
use falcon_core::config::FalconConfig;
use falcon_core::{FalconError, Result};
use serde_json::{Value, json};
use tower::ServiceExt;

const TOKEN: &str = "test-admin-token-for-phase-9";

fn test_runtime() -> (Arc<Runtime>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    config.api.admin_token = Some(TOKEN.to_string());
    let mut registry = BackendRegistry::new();
    registry.register(Box::new(MockBackend::cpu())).unwrap();
    let runtime = Arc::new(Runtime::with_backends(config, registry).unwrap());
    (runtime, dir)
}

fn model_file(dir: &std::path::Path, name: &str) {
    let path = dir.join(format!("{name}.gguf"));
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(b"GGUF").unwrap();
}

fn router(rt: Arc<Runtime>) -> Router {
    falcon_api::router(rt)
}

async fn call(router: Router, method: Method, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

async fn call_raw(
    router: Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, value)
}

fn auth() -> [(&'static str, &'static str); 1] {
    [("authorization", "Bearer test-admin-token-for-phase-9")]
}

/// A backend that emits fixed tokens, so streaming behaviour can
/// be checked on the wire. The tokens depend on the prompt: "split"
/// puts the stop sequence "END" across two tokens, "almost" ends
/// a token with the first letter of it without completing it.
struct SplitStopBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
}

impl SplitStopBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for SplitStopBackend {
    fn id(&self) -> BackendId {
        BackendId::new("split-stop")
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            max_context_tokens: Some(8192),
            streaming: true,
            cancellation: true,
            gpu_offload: false,
            max_concurrent_generations: 1,
        }
    }

    fn health(&self) -> BackendHealth {
        BackendHealth::Healthy
    }

    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
        if !spec.path.exists() {
            return Err(FalconError::Io {
                path: Some(spec.path.clone()),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "model file not found"),
            });
        }
        let handle = ModelHandle(self.next_handle);
        self.next_handle += 1;
        self.loaded.insert(handle);
        Ok(handle)
    }

    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        if self.loaded.remove(&handle) {
            Ok(())
        } else {
            Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )))
        }
    }

    fn generate(
        &mut self,
        handle: ModelHandle,
        req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        let tokens: Vec<String> = match req.prompt.as_str() {
            "split" => vec!["abc E".into(), "ND xyz".into(), " more".into()],
            _ => vec!["abc E".into(), "F xyz".into()],
        };
        let count = tokens.len() as u32;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for token_text in tokens {
                if tx.send(GenerationEvent::Token(token_text)).is_err() {
                    return;
                }
            }
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: count,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        Ok(messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.loaded.clear();
        Ok(())
    }
}

/// A backend that loads fine but fails every generation before
/// its first token, for the SSE failure path.
struct FailingGenerateBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
}

impl FailingGenerateBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for FailingGenerateBackend {
    fn id(&self) -> BackendId {
        BackendId::new("failing-generate")
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            max_context_tokens: Some(8192),
            streaming: true,
            cancellation: true,
            gpu_offload: false,
            max_concurrent_generations: 1,
        }
    }

    fn health(&self) -> BackendHealth {
        BackendHealth::Healthy
    }

    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
        if !spec.path.exists() {
            return Err(FalconError::Io {
                path: Some(spec.path.clone()),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "model file not found"),
            });
        }
        let handle = ModelHandle(self.next_handle);
        self.next_handle += 1;
        self.loaded.insert(handle);
        Ok(handle)
    }

    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        if self.loaded.remove(&handle) {
            Ok(())
        } else {
            Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )))
        }
    }

    fn generate(
        &mut self,
        handle: ModelHandle,
        _req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        if !self.loaded.contains(&handle) {
            return Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )));
        }
        Err(FalconError::Internal(
            "backend failed before the first token".to_string(),
        ))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        _messages: &[ChatMessage],
    ) -> Result<String> {
        Ok(String::new())
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.loaded.clear();
        Ok(())
    }
}

fn runtime_with_backend(backend: Box<dyn InferenceBackend>) -> (Arc<Runtime>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    config.api.admin_token = Some(TOKEN.to_string());
    let mut registry = BackendRegistry::new();
    registry.register(backend).unwrap();
    let runtime = Arc::new(Runtime::with_backends(config, registry).unwrap());
    (runtime, dir)
}

async fn loaded_router_with(backend: Box<dyn InferenceBackend>) -> (Router, tempfile::TempDir) {
    let (rt, dir) = runtime_with_backend(backend);
    model_file(dir.path(), "alpha");
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    (router(rt), dir)
}

/// Raw SSE body for a streaming request, as text.
async fn call_stream(router: Router, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

/// Token chunk texts from an SSE body, in order. The final chunk
/// (empty text, finish reason set) is not a token chunk.
fn chunk_texts(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter(|v| v["choices"][0]["finish_reason"].is_null())
        .filter_map(|v| {
            v["choices"][0]["text"]
                .as_str()
                .map(|t| t.to_string())
                .or_else(|| {
                    v["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(|t| t.to_string())
                })
        })
        .collect()
}

#[tokio::test]
async fn health_reports_ok() {
    let (rt, _dir) = test_runtime();
    let (status, body) = call(router(rt), Method::GET, "/health", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["phase"], 9);
}

#[tokio::test]
async fn models_list_discovers_files() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let (status, body) = call(router(rt.clone()), Method::GET, "/v1/models", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "alpha");
    assert_eq!(body["data"][0]["state"], "registered");
}

#[tokio::test]
async fn load_needs_the_admin_token() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    // No token at all.
    let (status, body) = call(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        json!({"model": "alpha"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["code"], "unauthorized");
    // Wrong token.
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &[("authorization", "Bearer wrong-token")],
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Right token.
    let (status, body) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "loaded");
    assert_eq!(body["backend"], "cpu");
    // Loading an unknown model is a 404, not a 500.
    let (status, body) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"nope"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "not_found");
}

#[tokio::test]
async fn completions_need_a_loaded_model() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let (status, body) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("load one first")
    );
}

async fn loaded_router() -> (Router, tempfile::TempDir) {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    (router(rt), dir)
}

#[tokio::test]
async fn completions_return_mock_text() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "max_tokens": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "Hello from the mock");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens"], 4);
    // prompt_tokens is unknown without a tokenizer: null, not a
    // made-up number.
    assert!(body["usage"]["prompt_tokens"].is_null());
}

#[tokio::test]
async fn chat_completions_return_a_message() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello from");
}

#[tokio::test]
async fn invalid_requests_are_400_with_a_json_body() {
    let (router, _dir) = loaded_router().await;
    // Empty prompt.
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "   "}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "bad_request");
    // Temperature out of range.
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "temperature": 5.0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // Unknown chat role.
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "wizard", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown chat role")
    );
    // Malformed JSON.
    let (status, body) = call_raw(
        router.clone(),
        Method::POST,
        "/v1/completions",
        &[("content-type", "application/json")],
        r#"{"model": "alpha", "prompt": }"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "bad_request");
    // Unknown field.
    let (status, _) = call_raw(
        router,
        Method::POST,
        "/v1/completions",
        &[("content-type", "application/json")],
        r#"{"model": "alpha", "prompt": "hi", "temprature": 0.5}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn streaming_returns_sse_chunks_and_done() {
    let (router, _dir) = loaded_router().await;
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model": "alpha", "prompt": "hi", "max_tokens": 2, "stream": true}"#,
        ))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(content_type.contains("text/event-stream"));
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(text.contains("data: {"));
    assert!(text.contains("text_completion.chunk"));
    assert!(text.contains("Hello"));
    assert!(text.contains("data: [DONE]"));
}

#[tokio::test]
async fn streaming_does_not_emit_a_stop_split_across_tokens() {
    let (router, _dir) = loaded_router_with(Box::new(SplitStopBackend::new())).await;
    let (status, body) = call_stream(
        router,
        r#"{"model": "alpha", "prompt": "split", "max_tokens": 3, "stream": true, "stop": "END"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // The stop "END" arrives as "E" at the end of one token and
    // "ND" at the start of the next. No chunk may carry either
    // half: the client only ever sees the text before the stop.
    assert!(!body.contains("END"), "split stop leaked into SSE: {body}");
    assert_eq!(chunk_texts(&body), vec!["abc ".to_string()]);
    assert!(body.contains("data: [DONE]"));
}

#[tokio::test]
async fn streaming_sends_a_held_back_tail_when_the_stop_does_not_complete() {
    let (router, _dir) = loaded_router_with(Box::new(SplitStopBackend::new())).await;
    let (status, body) = call_stream(
        router,
        r#"{"model": "alpha", "prompt": "almost", "max_tokens": 2, "stream": true, "stop": "END"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // The first token ends with "E", which is held back until the
    // next token proves it is not the stop "END". Nothing is lost:
    // the chunks join to the full text.
    assert_eq!(
        chunk_texts(&body),
        vec!["abc ".to_string(), "EF xyz".to_string()]
    );
    assert!(body.contains("data: [DONE]"));
}

#[tokio::test]
async fn streaming_failure_before_the_first_token_ends_with_an_error_and_done() {
    let (router, _dir) = loaded_router_with(Box::new(FailingGenerateBackend::new())).await;
    let (status, body) = call_stream(
        router.clone(),
        r#"{"model": "alpha", "prompt": "hi", "max_tokens": 2, "stream": true}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // The stream carries an error event, not a silent truncation,
    // and still closes cleanly with [DONE].
    assert!(
        body.contains("event: error"),
        "no error event in SSE body: {body}"
    );
    assert!(
        body.contains("backend failed before the first token"),
        "SSE body: {body}"
    );
    assert!(body.contains("data: [DONE]"));
    // The lease was returned: the scheduler shows nothing running.
    let (status, metrics) = call(router, Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(metrics["scheduler"]["running"], 0);
}

#[tokio::test]
async fn unload_round_trip() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let router = router(rt.clone());
    let (status, _) = call_raw(
        router.clone(),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call_raw(
        router.clone(),
        Method::POST,
        "/models/unload",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "unloaded");
    // Unloading again is a conflict, not a silent success.
    let (status, _) = call_raw(
        router.clone(),
        Method::POST,
        "/models/unload",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    // Generations need a loaded model again.
    let (status, _) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
}

#[tokio::test]
async fn concurrent_clients_get_200_or_409_never_500() {
    let (router, _dir) = loaded_router().await;
    let mut tasks = Vec::new();
    for _ in 0..5 {
        let router = router.clone();
        tasks.push(tokio::spawn(async move {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model": "alpha", "prompt": "hi", "max_tokens": 2}"#,
                ))
                .unwrap();
            let resp = router.oneshot(req).await.unwrap();
            resp.status()
        }));
    }
    let mut saw_ok = false;
    for task in tasks {
        let status = task.await.unwrap();
        assert_ne!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(status == StatusCode::OK || status == StatusCode::CONFLICT);
        if status == StatusCode::OK {
            saw_ok = true;
        }
    }
    assert!(saw_ok);
}

#[tokio::test]
async fn runtime_hardware_and_metrics_endpoints() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(router.clone(), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["phase"], 9);
    assert_eq!(body["loaded_model"]["name"], "alpha");
    let (status, body) = call(router.clone(), Method::GET, "/hardware", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["cpu"].is_object());
    let (status, body) = call(router.clone(), Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["requests"].as_u64().unwrap() >= 1);
    assert_eq!(body["generations"], 0);
}

#[tokio::test]
async fn unknown_route_is_a_json_404() {
    let (rt, _dir) = test_runtime();
    let (status, body) = call(router(rt), Method::GET, "/nope", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "not_found");
}
