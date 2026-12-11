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
               "logprobs": true, "top_logprobs": 3, "n": 1,
               "user": "u-1", "parallel_tool_calls": false}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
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
