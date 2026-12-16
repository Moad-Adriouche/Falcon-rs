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
    BackendRegistry, ChatMessage, EmbeddingResult, GenerationEvent, GenerationRequest,
    GenerationStream, InferenceBackend, MockBackend, ModelFormat, ModelHandle, ModelSpec,
};
use falcon_core::config::FalconConfig;
use falcon_core::locking::LockRecover;
use falcon_core::{FalconError, Result};
use serde_json::{Value, json};
use tower::ServiceExt;

const TOKEN: &str = "test-admin-token-for-phase-9";

fn test_runtime() -> (Arc<Runtime>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    // Run history goes to the same temp dir, never to the
    // real data dir: mock generations must not append fake
    // runs to the user's runs.jsonl (BUG-04).
    config.data_dir = dir.path().to_path_buf();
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

fn auth() -> [(&'static str, &'static str); 2] {
    [
        ("authorization", "Bearer test-admin-token-for-phase-9"),
        ("content-type", "application/json"),
    ]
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
                reason: falcon_backends::FinishReason::Stop,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "split-stop backend cannot embed".to_string(),
        ))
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

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "failing-generate backend cannot embed".to_string(),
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
    // Same temp dir for run history, so mock generations
    // never touch the real runs.jsonl (BUG-04).
    config.data_dir = dir.path().to_path_buf();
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
    assert_eq!(body["phase"], 12);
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
        &[
            ("authorization", "Bearer wrong-token"),
            ("content-type", "application/json"),
        ],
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
    // max_tokens cut the mock's six tokens to four: length.
    assert_eq!(body["choices"][0]["finish_reason"], "length");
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
async fn embeddings_need_a_loaded_model() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let (status, body) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": "hi"}),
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

#[tokio::test]
async fn embeddings_return_one_vector_per_input() {
    let (router, _dir) = loaded_router().await;
    // A single string input.
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": "hello world"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "alpha");
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
    assert_eq!(body["data"][0]["object"], "embedding");
    assert_eq!(body["data"][0]["index"], 0);
    assert_eq!(body["data"][0]["embedding"].as_array().unwrap().len(), 8);
    // Mock prompt tokens are word counts.
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["total_tokens"], 2);
    // A list input gives one vector per text, in order.
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": ["one two", "three"]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["data"].as_array().unwrap().len(), 2);
    assert_eq!(body["data"][1]["index"], 1);
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    // A wrong model name is a 409, and empty input is a 400.
    let (router, _dir) = loaded_router().await;
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "beta", "input": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, _) = call(
        router,
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": []}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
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
async fn concurrent_plain_clients_queue_and_all_succeed() {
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
    // Plain work queues within its bound instead of taking
    // an immediate 409 for a busy model, so every client is
    // served in turn. None of them may fail with a 500.
    for task in tasks {
        let status = task.await.unwrap();
        assert_eq!(status, StatusCode::OK);
    }
}

#[tokio::test]
async fn runtime_hardware_and_metrics_endpoints() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(router.clone(), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["phase"], 12);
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

#[tokio::test]
async fn ten_load_generate_unload_cycles_leave_no_reservations() {
    // Repeated lifecycle operations over HTTP: every cycle loads,
    // generates, and unloads, and the server ends with no memory
    // reserved and no workload running.
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    let router = router(rt.clone());
    for cycle in 0..10 {
        let (status, _) = call_raw(
            router.clone(),
            Method::POST,
            "/models/load",
            &auth(),
            r#"{"model":"alpha"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "cycle {cycle}: load failed");
        let (status, body) = call(
            router.clone(),
            Method::POST,
            "/v1/completions",
            json!({"model": "alpha", "prompt": "hi", "max_tokens": 2}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "cycle {cycle}: completion failed");
        assert_eq!(body["choices"][0]["text"], "Hello from");
        let (status, _) = call_raw(
            router.clone(),
            Method::POST,
            "/models/unload",
            &auth(),
            r#"{"model":"alpha"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "cycle {cycle}: unload failed");
        assert_eq!(
            rt.memory_reserved_bytes(),
            0,
            "cycle {cycle}: reserved memory leaked"
        );
        assert_eq!(rt.scheduler_status().running, 0);
    }
    let (status, body) = call(router, Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["loads"], 10);
    assert_eq!(body["generations"], 10);
    assert_eq!(body["memory_reserved_bytes"], 0);
    assert_eq!(body["scheduler"]["running"], 0);
}

/// A backend that generates one token every 100 ms until its
/// cancellation token fires, so a shutdown mid-generation can be
/// tested: the server must stop promptly instead of waiting for
/// the generation to finish on its own.
struct SlowBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
}

impl SlowBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for SlowBackend {
    fn id(&self) -> BackendId {
        BackendId::new("slow")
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
        let token = req.cancellation.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for _ in 0..100 {
                if token.as_ref().is_some_and(|t| t.is_cancelled()) {
                    let _ = tx.send(GenerationEvent::Cancelled {
                        tokens_generated: 0,
                    });
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
                if token.as_ref().is_some_and(|t| t.is_cancelled()) {
                    let _ = tx.send(GenerationEvent::Cancelled {
                        tokens_generated: 0,
                    });
                    return;
                }
                if tx.send(GenerationEvent::Token("x".to_string())).is_err() {
                    return;
                }
            }
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: 100,
                reason: falcon_backends::FinishReason::Stop,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "slow backend cannot embed".to_string(),
        ))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        Ok(messages
            .iter()
            .map(|m| m.content.clone())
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

// Multi-thread: the server task must run while this test waits
// for the first token chunk. On the default current-thread
// runtime the test task would block the executor and the server
// would never answer.
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_mid_generation_cancels_it_and_stops_promptly() {
    // The client is plain std sockets on its own thread: this
    // crate's tokio build has no `io-util` feature, so tokio's
    // buffered IO is not available here. The server itself is
    // still the real axum server, on a real port.
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let (rt, dir) = runtime_with_backend(Box::new(SlowBackend::new()));
    model_file(dir.path(), "alpha");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(falcon_api::serve_listener(
        rt.clone(),
        listener,
        async move {
            let _ = shutdown_rx.await;
        },
    ));
    // Fired when the first token chunk arrives; the client thread
    // then keeps reading until the server closes the stream.
    let (token_tx, token_rx) = std::sync::mpsc::channel::<()>();
    let client = std::thread::spawn(move || {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let load_body = r#"{"model":"alpha"}"#;
        stream
            .write_all(
                format!(
                    "POST /models/load HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-type: application/json\r\nauthorization: Bearer {TOKEN}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{load_body}",
                    load_body.len()
                )
                .as_bytes(),
            )
            .unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.contains("200"), "load status line: {line}");
        // Read the body by Content-Length, not to EOF: the
        // server may keep the connection alive, and reading to
        // EOF would block until the read timeout (or a reset).
        let mut content_length = 0usize;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            if header == "\r\n" {
                break;
            }
            if let Some(value) = header
                .strip_prefix("content-length:")
                .or_else(|| header.strip_prefix("Content-Length:"))
            {
                content_length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body).unwrap();
        assert!(
            String::from_utf8_lossy(&body).contains("loaded"),
            "load body: {}",
            String::from_utf8_lossy(&body)
        );

        // Start a streaming generation that would run for 10
        // seconds on its own, and wait for the first token.
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let gen_body = r#"{"model":"alpha","prompt":"hi","max_tokens":100,"stream":true}"#;
        stream
            .write_all(
                format!(
                    "POST /v1/completions HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{gen_body}",
                    gen_body.len()
                )
                .as_bytes(),
            )
            .unwrap();
        let mut reader = BufReader::new(stream);
        for _ in 0..40 {
            let mut chunk = String::new();
            let n = reader.read_line(&mut chunk).unwrap();
            assert!(n > 0, "stream closed before the first token");
            if chunk.starts_with("data:") && !chunk.contains("[DONE]") {
                let _ = token_tx.send(());
                break;
            }
        }
        // Keep reading until the server closes the connection.
        let mut rest = String::new();
        let _ = reader.read_to_string(&mut rest);
    });

    token_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("no token chunk arrived before shutdown");
    assert_eq!(rt.scheduler_status().running, 1);
    // The loaded model's reservation stays: only the
    // generation's lease is returned, not the model itself.
    let reserved_before = rt.memory_reserved_bytes();
    assert!(reserved_before > 0);

    // Shut down now: the server must stop promptly, not after
    // the 10 second generation, and the lease must be returned.
    let _ = shutdown_tx.send(());
    let stopped = tokio::time::timeout(Duration::from_secs(10), server).await;
    assert!(stopped.is_ok(), "server did not stop within 10s");
    assert!(stopped.unwrap().is_ok());
    assert_eq!(rt.scheduler_status().running, 0);
    assert_eq!(rt.memory_reserved_bytes(), reserved_before);
    client.join().expect("client thread panicked");
}

/// A backend that emits a tool call when the request carries the
/// tool instruction, and plain text otherwise. The instruction is
/// in the chat messages (the real backend renders them into the
/// prompt first); this stand-in reads them directly.
struct ToolCallBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
}

impl ToolCallBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for ToolCallBackend {
    fn id(&self) -> BackendId {
        BackendId::new("tool-call")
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
        let has_tools = req
            .chat_messages
            .iter()
            .any(|m| m.content.contains("Available tools:"));
        let tokens: Vec<String> = if has_tools {
            vec![
                "<tool_call>{\"name\": \"get_weather\", ".into(),
                "\"arguments\": {\"city\": \"Paris\"}}</tool_call>".into(),
            ]
        } else {
            vec!["Hello".into(), " from".into()]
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
                reason: falcon_backends::FinishReason::Stop,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "tool-call backend cannot embed".to_string(),
        ))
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

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }
        }
    })
}

#[tokio::test]
async fn completions_json_mode_returns_valid_json() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "max_tokens": 2,
               "response_format": {"type": "json_object"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // The mock honours json_mode with JSON-shaped fixed tokens.
    let text = body["choices"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).expect("json mode output is not JSON");
    assert_eq!(parsed["hello"], "mock");
}

#[tokio::test]
async fn json_schema_response_format_is_rejected() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi",
               "response_format": {"type": "json_schema"}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("only 'json_object' is supported")
    );
}

#[tokio::test]
async fn chat_with_tools_returns_tool_calls() {
    let (router, _dir) = loaded_router_with(Box::new(ToolCallBackend::new())).await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "Weather in Paris?"}],
               "max_tokens": 8,
               "tools": [weather_tool()]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(body["choices"][0]["message"]["content"].is_null());
    let calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("no tool_calls in the message");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Paris");
}

#[tokio::test]
async fn chat_with_tools_but_no_call_returns_a_plain_message() {
    // The mock emits plain text, so no call is parsed out.
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 2,
               "tools": [weather_tool()]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello from");
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
}

#[tokio::test]
async fn chat_with_tool_choice_none_skips_the_tools() {
    let (router, _dir) = loaded_router_with(Box::new(ToolCallBackend::new())).await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "Weather in Paris?"}],
               "max_tokens": 2,
               "tools": [weather_tool()],
               "tool_choice": "none"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // No instruction was injected, so the backend answered plainly
    // and ended on its own: stop, not length.
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello from");
}

#[tokio::test]
async fn chat_with_tools_and_streaming_is_rejected() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "stream": true,
               "tools": [weather_tool()]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not supported with streaming")
    );
}

#[tokio::test]
async fn chat_with_unknown_named_tool_choice_is_rejected() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "tools": [weather_tool()],
               "tool_choice": {"type": "function",
                               "function": {"name": "no_such_tool"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown tool")
    );
}

/// A backend that emits one token, then fails mid-generation.
struct MidStreamFailBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
}

impl MidStreamFailBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for MidStreamFailBackend {
    fn id(&self) -> BackendId {
        BackendId::new("mid-stream-fail")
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
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(GenerationEvent::Token("half".to_string()));
            let _ = tx.send(GenerationEvent::Error {
                message: "llama.cpp failed to decode a token: boom".to_string(),
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "mid-stream-fail backend cannot embed".to_string(),
        ))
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

#[tokio::test]
async fn finish_reason_length_at_the_cap_and_stop_at_a_natural_end() {
    let (router, _dir) = loaded_router().await;
    // The mock has six tokens; a cap below that is "length".
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    // A cap the mock finishes inside is "stop".
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 16}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    // Streaming: the final chunk carries "length" too.
    let (status, body) = call_stream(
        router,
        r#"{"model": "alpha", "prompt": "hi", "max_tokens": 2, "stream": true}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains(r#""finish_reason":"length""#),
        "no length finish in SSE body: {body}"
    );
    assert!(body.contains("data: [DONE]"));
}

#[tokio::test]
async fn common_openai_fields_and_seed_min_p_are_accepted() {
    let (router, _dir) = loaded_router().await;
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi", "name": "bob"}],
               "max_tokens": 2, "seed": 42, "min_p": 0.05,
               "presence_penalty": 0.5, "frequency_penalty": -0.5,
               "n": 1,
               "user": "u-1", "parallel_tool_calls": false}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // logprobs are refused, not silently dropped: no logprob
    // data is returned, so asking for it is a plain 400.
    for extra in [
        json!({"logprobs": true}),
        json!({"top_logprobs": 3}),
        json!({"logit_bias": {"1": 2.0}}),
    ] {
        let mut req = json!({"model": "alpha",
               "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 2});
        req.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, body) = call(
            router.clone(),
            Method::POST,
            "/v1/chat/completions",
            req,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("not supported"),
            "{body}"
        );
    }
    // n above 1 is refused, not silently served as one choice.
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "n": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("only one choice")
    );
    // Penalties outside the OpenAI range are a 400.
    let (status, _) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "presence_penalty": 3.0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn mid_generation_failure_is_a_500_not_a_200() {
    let (router, _dir) = loaded_router_with(Box::new(MidStreamFailBackend::new())).await;
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "max_tokens": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("failed to decode a token")
    );
    // Counted once in /metrics, not twice.
    let (status, metrics) = call(router.clone(), Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(metrics["errors"], 1);
    assert_eq!(metrics["scheduler"]["running"], 0);
    // Streaming: partial token, then an error event and [DONE],
    // never a final chunk claiming a normal finish.
    let (status, body) = call_stream(
        router.clone(),
        r#"{"model": "alpha", "prompt": "hi", "max_tokens": 4, "stream": true}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("half"), "SSE body: {body}");
    assert!(body.contains("event: error"), "SSE body: {body}");
    assert!(
        body.contains("failed to decode a token"),
        "SSE body: {body}"
    );
    assert!(
        !body.contains(r#""finish_reason":"stop""#),
        "SSE body: {body}"
    );
    assert!(body.contains("data: [DONE]"));
    let (status, metrics) = call(router, Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(metrics["errors"], 2);
}

#[tokio::test]
async fn metrics_errors_ignore_4xx_refusals() {
    let (router, _dir) = loaded_router().await;
    // A 400 (bad sampling), a 401 (no admin token) and a 409
    // (wrong model): none of them is a server error.
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "temperature": 5.0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = call_raw(
        router.clone(),
        Method::POST,
        "/models/load",
        &[("content-type", "application/json")],
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "beta", "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, metrics) = call(router, Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(metrics["errors"], 0);
}

#[tokio::test]
async fn embeddings_are_bounded_and_release_their_reservation() {
    let (router, _dir) = loaded_router().await;
    let (status, before) = call(router.clone(), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let reserved_before = before["memory"]["reserved_bytes"].as_u64().unwrap();
    let count_before = before["memory"]["reservation_count"].as_u64().unwrap();

    // Too many inputs: 400, not an unbounded run.
    let many: Vec<String> = (0..65).map(|i| format!("text {i}")).collect();
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": many}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("too many input texts")
    );
    // One text over the per-text token limit: 400, not 500.
    // The mock tokenizes one token per word.
    let long = "word ".repeat(2049);
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": long}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("per text")
    );
    // encoding_format other than float, and a dimensions
    // mismatch, are 400s too.
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": "hi", "encoding_format": "base64"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": "hi", "dimensions": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/v1/embeddings",
        json!({"model": "alpha", "input": "hi", "dimensions": 8, "user": "u-1"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // The embed lease and its reservation are gone afterwards:
    // the budget is back to exactly the loaded model's.
    let (status, after) = call(router.clone(), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        after["memory"]["reserved_bytes"].as_u64().unwrap(),
        reserved_before
    );
    assert_eq!(
        after["memory"]["reservation_count"].as_u64().unwrap(),
        count_before
    );
    assert_eq!(after["scheduler"]["running"], 0);
    // None of the 400s above counted as a server error.
    let (status, metrics) = call(router, Method::GET, "/metrics", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(metrics["errors"], 0);
}

#[tokio::test]
async fn server_sampling_defaults_apply_and_requests_override_them() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    config.data_dir = dir.path().to_path_buf();
    config.api.admin_token = Some(TOKEN.to_string());
    config.api.sampling.max_tokens = Some(2);
    config.api.sampling.temperature = Some(0.0);
    let mut registry = BackendRegistry::new();
    registry.register(Box::new(MockBackend::cpu())).unwrap();
    let rt = Arc::new(Runtime::with_backends(config, registry).unwrap());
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
    let router = router(rt);
    // No max_tokens in the request: the server default (2)
    // applies, so the mock is cut at two tokens.
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["text"], "Hello from");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    // A request value wins over the server default.
    let (status, body) = call(
        router,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "max_tokens": 16}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

// ---- Orchestration: missions, delegation, info gating ----

/// Scripted backend for delegation tests. The primary emits
/// a delegate call for code requests, the specialist answers,
/// and the primary then writes the final answer from the tool
/// result. Deterministic, no real model.
struct ScriptBackend {
    loaded: std::collections::HashMap<ModelHandle, String>,
    next_handle: u64,
}

impl ScriptBackend {
    fn new() -> Self {
        Self {
            loaded: std::collections::HashMap::new(),
            next_handle: 1,
        }
    }
}

impl InferenceBackend for ScriptBackend {
    fn id(&self) -> BackendId {
        BackendId::new("cpu")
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
            return Err(FalconError::Internal("model file not found".to_string()));
        }
        let handle = ModelHandle(self.next_handle);
        self.next_handle += 1;
        self.loaded.insert(
            handle,
            spec.path
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        );
        Ok(handle)
    }
    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        self.loaded.remove(&handle);
        Ok(())
    }
    fn generate(
        &mut self,
        handle: ModelHandle,
        req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        if !self.loaded.contains_key(&handle) {
            return Err(FalconError::Internal("unknown handle".to_string()));
        }
        let text = req
            .chat_messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
        let answer = if text.contains("Tool result (delegate): error:") {
            "final answer after error".to_string()
        } else if text.contains("Tool result (delegate):") {
            "final answer with specialist help".to_string()
        } else if text.contains("You write code.") {
            "specialist code answer".to_string()
        } else if text.contains("delegate to nowhere") {
            "<tool_call>{\"name\": \"delegate\", \"arguments\": \
             {\"mission\": \"nope\", \"task\": \"x\"}}</tool_call>"
                .to_string()
        } else if text.contains("write code please") {
            "<tool_call>{\"name\": \"delegate\", \"arguments\": \
             {\"mission\": \"code\", \"task\": \"write a function\", \
             \"context_summary\": \"user wants code\"}}</tool_call>"
                .to_string()
        } else {
            "plain answer".to_string()
        };
        let tokens = answer.split_whitespace().count() as u32;
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = tx.send(GenerationEvent::Token(answer));
        let _ = tx.send(GenerationEvent::Finished {
            tokens_generated: tokens,
            reason: falcon_backends::FinishReason::Stop,
        });
        Ok(GenerationStream::new(rx))
    }
    fn embed(&mut self, _handle: ModelHandle, texts: &[String]) -> Result<EmbeddingResult> {
        Ok(EmbeddingResult {
            vectors: texts.iter().map(|_| vec![1.0, 0.0]).collect(),
            prompt_tokens: texts.len() as u32,
        })
    }
    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        Ok(messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n"))
    }
    fn tokenize(
        &mut self,
        _handle: ModelHandle,
        text: &str,
    ) -> Result<Vec<falcon_backends::Token>> {
        Ok(text
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| falcon_backends::Token::new(i as i32, w))
            .collect())
    }
    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
}

fn mission_runtime() -> (Arc<Runtime>, tempfile::TempDir) {
    use falcon_core::config::{MissionConfig, MissionPriority, MissionRole};
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    config.data_dir = dir.path().to_path_buf();
    config.api.admin_token = Some(TOKEN.to_string());
    let mission = |model: &str, role, system: Option<&str>, targets: Vec<String>| MissionConfig {
        model: model.to_string(),
        system: system.map(|s| s.to_string()),
        context: Some(2048),
        temperature: None,
        top_p: None,
        max_tokens: Some(64),
        role,
        can_delegate_to: targets,
        priority: MissionPriority::Normal,
    };
    config.missions.insert(
        "chat".to_string(),
        mission(
            "alpha",
            MissionRole::Chat,
            Some("You are helpful."),
            vec!["code".to_string()],
        ),
    );
    config.missions.insert(
        "code".to_string(),
        mission("beta", MissionRole::Coder, Some("You write code."), vec![]),
    );
    model_file(dir.path(), "alpha");
    model_file(dir.path(), "beta");
    let mut registry = BackendRegistry::new();
    registry.register(Box::new(ScriptBackend::new())).unwrap();
    let runtime = Arc::new(Runtime::with_backends(config, registry).unwrap());
    (runtime, dir)
}

async fn call_text(router: Router, uri: &str, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn mission_routing_loads_and_answers() {
    let (rt, _dir) = mission_runtime();
    let app = router(rt);
    // No model loaded beforehand: the mission loads its own.
    let (status, body) = call(
        app.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"mission": "chat", "messages": [{"role": "user", "content": "hello"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], "alpha");
    assert_eq!(body["mission"], "chat");
    assert_eq!(body["choices"][0]["message"]["content"], "plain answer");

    // Runtime view carries the orchestration fields.
    let (status, body) = call(app.clone(), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["loaded_models"], json!(["alpha"]));
    assert_eq!(body["queue_depth"], 0);
    assert!(body["ram"]["usable_bytes"].as_u64().unwrap() > 0);
    assert!(body["ram"]["reserved_bytes"].as_u64().unwrap() > 0);
    let missions = body["missions"].as_array().unwrap();
    assert_eq!(missions.len(), 2);
    let chat = missions.iter().find(|m| m["name"] == "chat").unwrap();
    assert_eq!(chat["model"], "alpha");
    assert_eq!(chat["role"], "chat");
    assert_eq!(chat["state"], "loaded");
    assert_eq!(chat["can_delegate_to"], json!(["code"]));
    let code = missions.iter().find(|m| m["name"] == "code").unwrap();
    assert_eq!(code["role"], "coder");
    assert_eq!(code["state"], "not_loaded");

    // Unknown mission and delegate without targets are 400s.
    let (status, body) = call(
        app.clone(),
        Method::POST,
        "/v1/chat/completions",
        json!({"mission": "nope", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, _body) = call(
        app,
        Method::POST,
        "/v1/chat/completions",
        json!({"mission": "code", "delegate": true,
               "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn delegation_runs_specialist_and_traces_child_run() {
    let (rt, dir) = mission_runtime();
    let app = router(rt);
    let (status, body) = call(
        app,
        Method::POST,
        "/v1/chat/completions",
        json!({"mission": "chat", "delegate": true,
               "messages": [{"role": "user", "content": "write code please"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "final answer with specialist help"
    );
    let delegations = body["delegations"].as_array().unwrap();
    assert_eq!(delegations.len(), 1);
    assert_eq!(delegations[0]["mission"], "code");
    assert_eq!(delegations[0]["model"], "beta");
    assert_eq!(delegations[0]["outcome"], "completed");

    // Run history: child record names its parent and mission.
    let runs = falcon_history::list_runs(dir.path(), 20).unwrap();
    let child = runs
        .iter()
        .find(|r| r.mission.as_deref() == Some("code"))
        .expect("child run recorded");
    let parent_id = child.parent_id.clone().expect("child has parent");
    let parent = runs.iter().find(|r| r.id == parent_id).expect("parent run");
    assert_eq!(parent.mission.as_deref(), Some("chat"));
    assert_eq!(parent.parent_id, None);
}

#[tokio::test]
async fn delegation_to_unknown_mission_is_a_tool_error_not_a_failure() {
    let (rt, _dir) = mission_runtime();
    let app = router(rt);
    let (status, body) = call(
        app,
        Method::POST,
        "/v1/chat/completions",
        json!({"mission": "chat", "delegate": true,
               "messages": [{"role": "user", "content": "delegate to nowhere"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "final answer after error"
    );
    assert_eq!(body["delegations"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn delegation_streaming_emits_status_then_answer() {
    let (rt, _dir) = mission_runtime();
    let app = router(rt);
    let (status, text) = call_text(
        app,
        "/v1/chat/completions",
        json!({"mission": "chat", "delegate": true, "stream": true,
               "messages": [{"role": "user", "content": "write code please"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(text.contains("event: status"), "{text}");
    assert!(text.contains("\"mission\":\"code\""), "{text}");
    assert!(text.contains("\"model\":\"beta\""), "{text}");
    assert!(text.contains("final answer with specialist help"), "{text}");
    assert!(text.contains("[DONE]"), "{text}");
    // The delegate markup itself never reaches the client.
    assert!(!text.contains("tool_call"), "{text}");
}

#[tokio::test]
async fn info_endpoints_need_auth_off_loopback() {
    let (rt, _dir) = mission_runtime();
    let app = router(rt);
    let call_peer = |app: Router, peer: &str, auth: bool| {
        let peer: std::net::SocketAddr = peer.parse().unwrap();
        async move {
            let mut builder = Request::builder().method(Method::GET).uri("/runtime");
            if auth {
                builder = builder.header("authorization", format!("Bearer {TOKEN}"));
            }
            let mut req = builder.body(Body::empty()).unwrap();
            req.extensions_mut()
                .insert(axum::extract::ConnectInfo(peer));
            let resp = app.oneshot(req).await.unwrap();
            resp.status()
        }
    };
    // Loopback without a credential: the GUI path.
    assert_eq!(
        call_peer(app.clone(), "127.0.0.1:5000", false).await,
        StatusCode::OK
    );
    // Non-loopback without a credential: refused.
    assert_eq!(
        call_peer(app.clone(), "192.168.1.20:5000", false).await,
        StatusCode::UNAUTHORIZED
    );
    // Non-loopback with the admin token: allowed.
    assert_eq!(
        call_peer(app, "192.168.1.20:5000", true).await,
        StatusCode::OK
    );
}

/// A backend that records what each generation request
/// carried: the flash attention flag and the flattened
/// prompt or chat text. Proves content parts reach the
/// backend as text and flash choices are threaded, not
/// just accepted.
struct CapturingBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
    seen: Arc<std::sync::Mutex<Vec<(bool, String)>>>,
}

impl InferenceBackend for CapturingBackend {
    fn id(&self) -> BackendId {
        BackendId::new("capturing")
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
            return Err(FalconError::Internal("model file not found".to_string()));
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
        let text = if req.chat_messages.is_empty() {
            req.prompt.clone()
        } else {
            req.chat_messages
                .iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
                .join("|")
        };
        self.seen.lock_recover().push((req.flash_attn, text));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(GenerationEvent::Token("ok".to_string()));
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: 1,
                reason: falcon_backends::FinishReason::Stop,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "capturing backend cannot embed".to_string(),
        ))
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

fn capturing_runtime() -> (
    Arc<Runtime>,
    tempfile::TempDir,
    Arc<std::sync::Mutex<Vec<(bool, String)>>>,
) {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = CapturingBackend {
        loaded: std::collections::HashSet::new(),
        next_handle: 1,
        seen: seen.clone(),
    };
    let (rt, dir) = runtime_with_backend(Box::new(backend));
    model_file(dir.path(), "alpha");
    (rt, dir, seen)
}

#[tokio::test]
async fn get_single_model_and_unknown_model_404() {
    let (rt, dir) = test_runtime();
    model_file(dir.path(), "alpha");
    // Registered but not loaded: same shape as a list entry.
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/alpha",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], "alpha");
    assert_eq!(body["object"], "model");
    assert_eq!(body["owned_by"], "falcon");
    assert_eq!(body["state"], "registered");
    // Unknown id: the same 404 shape as loading one.
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/nope",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["type"], "not_found_error");
    assert_eq!(body["error"]["code"], "not_found");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown model 'nope'"),
        "{body}"
    );
    // Loaded: state flips and load detail rides along.
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/alpha",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "loaded");
    assert_eq!(body["context_tokens"], 4096);
    assert!(body["cache_type_k"].is_null());
    assert_eq!(body["cache_type_applied"], true);
    assert!(body["flash_attn"].is_null());
}

#[tokio::test]
async fn chat_text_parts_are_served_and_image_parts_are_a_clear_400() {
    let (rt, _dir, seen) = capturing_runtime();
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Text parts flatten in order and reach the backend.
    let (status, body) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"}]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(seen.lock_recover().last().unwrap().1, "Hello world");
    // The plain string shape still works unchanged.
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "user", "content": "plain"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(seen.lock_recover().last().unwrap().1, "plain");
    // An image part is rejected clearly, never dropped:
    // no generation reaches the backend for it.
    let before = seen.lock_recover().len();
    let (status, body) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("messages[0].content part 1"), "{message}");
    assert!(
        message.contains("image input is not supported yet"),
        "{message}"
    );
    assert_eq!(seen.lock_recover().len(), before);
    // Malformed parts are 400s naming the problem too.
    for content in [
        json!([{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]),
        json!([{"type": "image_url", "image_url": {"url": "https://e/x.png", "detail": "ultra"}}]),
        json!([{"type": "text"}]),
        json!([{"type": "input_audio"}]),
        json!([]),
    ] {
        let (status, body) = call(
            router(rt.clone()),
            Method::POST,
            "/v1/chat/completions",
            json!({"model": "alpha", "messages": [{"role": "user", "content": content}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
}

#[tokio::test]
async fn prompt_parts_and_string_array_rules() {
    let (rt, _dir, seen) = capturing_runtime();
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(seen.lock_recover().last().unwrap().1, "ab");
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": ["only"]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(seen.lock_recover().last().unwrap().1, "only");
    // Several prompts and image parts are clear 400s.
    for (prompt, needle) in [
        (json!(["a", "b"]), "only one prompt"),
        (
            json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
            "image input is not supported yet",
        ),
    ] {
        let (status, body) = call(
            router(rt.clone()),
            Method::POST,
            "/v1/completions",
            json!({"model": "alpha", "prompt": prompt}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"].as_str().unwrap().contains(needle),
            "{body}"
        );
    }
}

#[tokio::test]
async fn load_cache_and_flash_options_validate_store_and_echo() {
    let (rt, _dir, seen) = capturing_runtime();
    // A bad cache type is a 400 naming the allowed set,
    // and loads nothing.
    let (status, body) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha","cache_type_k":"q3_k"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"].as_str().unwrap().contains("q8_0"),
        "{body}"
    );
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/alpha",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "registered");
    // Valid options: stored canonicalised and echoed, with
    // the honest not-applied flag for the cache types.
    let (status, body) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha","cache_type_k":"Q8_0","cache_type_v":"f16","flash_attn":true}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["cache_type_k"], "q8_0");
    assert_eq!(body["cache_type_v"], "f16");
    assert_eq!(body["cache_type_applied"], true);
    assert_eq!(body["flash_attn"], true);
    // Echoed in runtime status and on the single model.
    let (status, body) = call(router(rt.clone()), Method::GET, "/runtime", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["loaded_model"]["cache_type_k"], "q8_0");
    assert_eq!(body["loaded_model"]["cache_type_applied"], true);
    assert_eq!(body["loaded_model"]["flash_attn"], true);
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/alpha",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["cache_type_v"], "f16");
    assert_eq!(body["flash_attn"], true);
    // Load-time flash is the generation default, threaded
    // to the backend request.
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(seen.lock_recover().last().unwrap().0);
    // An explicit per-request false wins over the load default.
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/chat/completions",
        json!({"model": "alpha", "flash_attn": false,
               "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(!seen.lock_recover().last().unwrap().0);
    // Reloading with different options updates the stored
    // record instead of silently keeping the old values.
    let (status, body) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha","cache_type_k":"q4_0"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["cache_type_k"], "q4_0");
    assert!(body["flash_attn"].is_null());
    let (status, body) = call(
        router(rt.clone()),
        Method::GET,
        "/v1/models/alpha",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["cache_type_k"], "q4_0");
    assert!(body["cache_type_v"].is_null());
    // With no load default left, a per-request true threads.
    let (status, _) = call(
        router(rt.clone()),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hi", "flash_attn": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(seen.lock_recover().last().unwrap().0);
}

// ---- Bounded-wait queueing for plain API work ----

/// Like `call`, but also returns the response headers, for
/// the Retry-After hint on a busy 409.
async fn call_with_headers(
    router: Router,
    uri: &str,
    body: Value,
) -> (StatusCode, axum::http::HeaderMap, Value) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, value)
}

/// Wait until the scheduler shows exactly this running and
/// queued count, so a test can submit work in a known order
/// instead of racing the handlers.
async fn wait_for_scheduler(rt: &Arc<Runtime>, running: usize, queued: usize) {
    for _ in 0..500 {
        let status = rt.scheduler_status();
        if status.running == running && status.queued == queued {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let status = rt.scheduler_status();
    panic!(
        "scheduler never reached running={running} queued={queued}; \
         last seen running={} queued={}",
        status.running, status.queued
    );
}

/// Shared gate for `GatedBackend`: generations record the
/// order they started in, then wait for the gate to open
/// (or their cancellation token) before emitting one token
/// carrying their label.
struct GateState {
    open: std::sync::atomic::AtomicBool,
    started: std::sync::Mutex<Vec<String>>,
}

impl GateState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            open: std::sync::atomic::AtomicBool::new(false),
            started: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn open(&self) {
        self.open.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn close(&self) {
        self.open.store(false, std::sync::atomic::Ordering::SeqCst);
    }

    fn started(&self) -> Vec<String> {
        self.started.lock_recover().clone()
    }
}

/// A backend whose generations block on a shared gate. The
/// label is the prompt, or the last chat message, so a test
/// can hold the model busy, queue work behind it in a known
/// order, then release everything and read the start order.
struct GatedBackend {
    loaded: std::collections::HashSet<ModelHandle>,
    next_handle: u64,
    gate: Arc<GateState>,
}

impl InferenceBackend for GatedBackend {
    fn id(&self) -> BackendId {
        BackendId::new("gated")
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
        let label = if req.prompt.trim().is_empty() {
            req.chat_messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default()
        } else {
            req.prompt.clone()
        };
        self.gate.started.lock_recover().push(label.clone());
        let gate = self.gate.clone();
        let token = req.cancellation.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            while !gate.open.load(std::sync::atomic::Ordering::SeqCst) {
                if token.as_ref().is_some_and(|t| t.is_cancelled()) {
                    let _ = tx.send(GenerationEvent::Cancelled {
                        tokens_generated: 0,
                    });
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if tx.send(GenerationEvent::Token(label)).is_err() {
                return;
            }
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: 1,
                reason: falcon_backends::FinishReason::Stop,
            });
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "gated backend cannot embed".to_string(),
        ))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        Ok(messages
            .iter()
            .map(|m| m.content.clone())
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

/// A runtime with the gated backend and alpha loaded. Run
/// history stays in the temp dir, as in every test here.
async fn gated_router() -> (Arc<Runtime>, Router, tempfile::TempDir, Arc<GateState>) {
    let gate = GateState::new();
    let (rt, dir) = runtime_with_backend(Box::new(GatedBackend {
        loaded: std::collections::HashSet::new(),
        next_handle: 1,
        gate: gate.clone(),
    }));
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
    let app = router(rt.clone());
    (rt, app, dir, gate)
}

fn spawn_call(
    router: Router,
    uri: &'static str,
    body: Value,
) -> tokio::task::JoinHandle<(StatusCode, Value)> {
    tokio::spawn(async move { call(router, Method::POST, uri, body).await })
}

#[tokio::test]
async fn plain_work_waits_for_a_busy_model_then_succeeds() {
    let (rt, app, _dir, gate) = gated_router().await;
    // Hold the model with one plain completion.
    let holder = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hold", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 0).await;
    // A plain chat behind it queues instead of taking an
    // immediate 409, and is still waiting while held.
    let plain = spawn_call(
        app.clone(),
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "plain"}],
               "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 1).await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(!plain.is_finished(), "plain chat answered while queued");
    gate.open();
    let (status, body) = holder.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = plain.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "plain");
    wait_for_scheduler(&rt, 0, 0).await;

    // Streaming plain work queues the same way: the SSE
    // response only starts once the model frees, then the
    // chunks and [DONE] arrive as usual.
    gate.close();
    let holder = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hold", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 0).await;
    let stream_app = app.clone();
    let streamed = tokio::spawn(async move {
        call_stream(
            stream_app,
            r#"{"model": "alpha", "prompt": "plain-stream", "max_tokens": 1, "stream": true}"#,
        )
        .await
    });
    wait_for_scheduler(&rt, 1, 1).await;
    gate.open();
    let (status, _) = holder.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, text) = streamed.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(text.contains("plain-stream"), "SSE body: {text}");
    assert!(text.contains("data: [DONE]"), "SSE body: {text}");
    wait_for_scheduler(&rt, 0, 0).await;
}

#[tokio::test]
async fn queue_bound_expiry_opt_out_and_validation() {
    let (rt, app, _dir, gate) = gated_router().await;
    let holder = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hold", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 0).await;

    // A bound past the cap is a 400 naming the field, before
    // anything is admitted or queued.
    let (status, body) = call(
        app.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "plain", "queue_wait_secs": 301}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("queue_wait_secs"),
        "{body}"
    );
    wait_for_scheduler(&rt, 1, 0).await;

    // Opting out with 0 keeps the old behaviour: an immediate
    // busy 409, now with a Retry-After hint.
    let started = std::time::Instant::now();
    let (status, headers, body) = call_with_headers(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "plain", "queue_wait_secs": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "opt-out waited {:?}",
        started.elapsed()
    );
    assert_eq!(
        headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .unwrap_or(""),
        "5"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("model is busy"),
        "{body}"
    );

    // A short explicit bound expires while the model stays
    // busy: a clear 409 naming the bound and the queue depth
    // at expiry, with Retry-After, and no queue entry left.
    let started = std::time::Instant::now();
    let (status, headers, body) = call_with_headers(
        app.clone(),
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "plain"}],
               "queue_wait_secs": 1}),
    )
    .await;
    let elapsed = started.elapsed();
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        elapsed >= std::time::Duration::from_millis(900),
        "bound expired early after {elapsed:?}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "bound overshot badly after {elapsed:?}"
    );
    assert_eq!(
        headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .unwrap_or(""),
        "5"
    );
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("stayed busy for 1 seconds"), "{message}");
    assert!(message.contains("queue depth 1"), "{message}");
    wait_for_scheduler(&rt, 1, 0).await;

    gate.open();
    let (status, _) = holder.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    wait_for_scheduler(&rt, 0, 0).await;
}

#[tokio::test]
async fn disconnect_while_queued_cancels_the_workload() {
    let (rt, app, _dir, gate) = gated_router().await;
    let holder = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hold", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 0).await;
    let queued = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "plain", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 1).await;
    // Aborting the handler future is the in-process shape of
    // a client disconnect: the queued workload must be
    // cancelled, not left to win admission for nobody.
    queued.abort();
    assert!(queued.await.unwrap_err().is_cancelled());
    wait_for_scheduler(&rt, 1, 0).await;
    gate.open();
    let (status, _) = holder.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    // The cancelled entry blocks nothing behind it.
    let (status, body) = call(
        app,
        Method::POST,
        "/v1/completions",
        json!({"model": "alpha", "prompt": "after", "max_tokens": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["text"], "after");
    wait_for_scheduler(&rt, 0, 0).await;
}

#[tokio::test]
async fn plain_work_cannot_jump_a_queued_mission_and_keeps_fifo() {
    use falcon_core::config::{MissionConfig, MissionPriority, MissionRole};
    // The hardest fairness case: the mission is configured
    // Low, the lowest mission priority. Plain work queues at
    // Low too, so submission order decides and a plain
    // request submitted after the mission cannot jump it.
    let gate = GateState::new();
    let dir = tempfile::tempdir().unwrap();
    let mut config = FalconConfig::default();
    config.model_dir = dir.path().to_path_buf();
    config.data_dir = dir.path().to_path_buf();
    config.api.admin_token = Some(TOKEN.to_string());
    config.missions.insert(
        "chat".to_string(),
        MissionConfig {
            model: "alpha".to_string(),
            system: None,
            context: Some(2048),
            temperature: None,
            top_p: None,
            max_tokens: Some(64),
            role: MissionRole::Chat,
            can_delegate_to: vec![],
            priority: MissionPriority::Low,
        },
    );
    model_file(dir.path(), "alpha");
    let mut registry = BackendRegistry::new();
    registry
        .register(Box::new(GatedBackend {
            loaded: std::collections::HashSet::new(),
            next_handle: 1,
            gate: gate.clone(),
        }))
        .unwrap();
    let rt = Arc::new(Runtime::with_backends(config, registry).unwrap());
    // Load at the mission context, so the mission request
    // queues for admission instead of switching the model.
    let (status, _) = call_raw(
        router(rt.clone()),
        Method::POST,
        "/models/load",
        &auth(),
        r#"{"model":"alpha","context_tokens":2048}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let app = router(rt.clone());

    let holder = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "hold", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 0).await;
    let mission = spawn_call(
        app.clone(),
        "/v1/chat/completions",
        json!({"mission": "chat",
               "messages": [{"role": "user", "content": "mission"}]}),
    );
    wait_for_scheduler(&rt, 1, 1).await;
    let plain_one = spawn_call(
        app.clone(),
        "/v1/completions",
        json!({"model": "alpha", "prompt": "plain-one", "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 2).await;
    let plain_two = spawn_call(
        app.clone(),
        "/v1/chat/completions",
        json!({"model": "alpha",
               "messages": [{"role": "user", "content": "plain-two"}],
               "max_tokens": 1}),
    );
    wait_for_scheduler(&rt, 1, 3).await;
    gate.open();
    for task in [holder, mission, plain_one, plain_two] {
        let (status, body) = task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    // Admission order, read from generation starts: the
    // queued mission first, then plain work in submission
    // order. Plain work neither jumped the mission nor
    // reordered among itself.
    assert_eq!(
        gate.started(),
        vec![
            "hold".to_string(),
            "mission".to_string(),
            "plain-one".to_string(),
            "plain-two".to_string(),
        ]
    );
    wait_for_scheduler(&rt, 0, 0).await;
}
