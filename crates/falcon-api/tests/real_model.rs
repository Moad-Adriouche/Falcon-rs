//! Real-model end-to-end test for the API. Ignored by default:
//! run with the model path set, e.g.
//! `FALCON_TEST_MODEL=~/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
//! cargo test -p falcon-api --test real_model -- --ignored --nocapture`.
//! The same flow is also verified by hand with curl against
//! `falcon serve`; see `docs/PHASE_9_REPORT.md`.

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use falcon_api::Runtime;
use falcon_core::config::FalconConfig;
use serde_json::{Value, json};
use tower::ServiceExt;

async fn call(router: Router, method: Method, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .header("authorization", "Bearer test-token")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();
    let resp = router.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

#[tokio::test]
#[ignore]
async fn real_model_end_to_end_over_http() {
    let model_path = std::env::var("FALCON_TEST_MODEL")
        .expect("set FALCON_TEST_MODEL to a GGUF file to run this test");
    let model_path = std::path::PathBuf::from(model_path);
    let name = model_path
        .file_stem()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let mut config = FalconConfig::default();
    config.model_dir = model_path.parent().unwrap().to_path_buf();
    config.api.admin_token = Some("test-token".to_string());
    let runtime = Arc::new(Runtime::with_default_backends(config).unwrap());
    let router = falcon_api::router(runtime);

    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/models/load",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "load failed: {body}");
    assert_eq!(body["state"], "loaded");

    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": name, "prompt": "The capital of France is", "max_tokens": 32}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "completion failed: {body}");
    let text = body["choices"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("Paris"),
        "real model did not answer Paris: {text}"
    );
    // The prompt count comes from the backend's own tokenization:
    // a real number, not null and not a guess.
    assert!(
        body["usage"]["prompt_tokens"].as_u64().unwrap() > 0,
        "prompt_tokens missing: {body}"
    );
    assert_eq!(
        body["usage"]["total_tokens"].as_u64().unwrap(),
        body["usage"]["prompt_tokens"].as_u64().unwrap()
            + body["usage"]["completion_tokens"].as_u64().unwrap()
    );

    // Streaming: chunks arrive and the stream ends with [DONE].
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&json!({
                "model": name,
                "prompt": "The capital of France is",
                "max_tokens": 16,
                "stream": true,
            }))
            .unwrap(),
        ))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(text.contains("Paris"), "streamed text: {text}");
    assert!(text.contains("data: [DONE]"));

    let (status, _) = call(
        router,
        Method::POST,
        "/models/unload",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
#[ignore]
async fn repeated_completions_and_reload_on_the_real_model() {
    // A long session over HTTP: three completions on one load,
    // then unload, reload, and one more completion, each with
    // real text. The scheduler must end with nothing running
    // and only the loaded model's reservation held.
    let model_path = std::env::var("FALCON_TEST_MODEL")
        .expect("set FALCON_TEST_MODEL to a GGUF file to run this test");
    let model_path = std::path::PathBuf::from(model_path);
    let name = model_path
        .file_stem()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let mut config = FalconConfig::default();
    config.model_dir = model_path.parent().unwrap().to_path_buf();
    config.api.admin_token = Some("test-token".to_string());
    let runtime = Arc::new(Runtime::with_default_backends(config).unwrap());
    let router = falcon_api::router(runtime.clone());

    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/models/load",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "load failed: {body}");

    for cycle in 0..3 {
        let (status, body) = call(
            router.clone(),
            Method::POST,
            "/v1/completions",
            json!({"model": name, "prompt": "The capital of France is", "max_tokens": 16}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "cycle {cycle}: completion failed: {body}"
        );
        let text = body["choices"][0]["text"].as_str().unwrap();
        assert!(
            text.contains("Paris"),
            "cycle {cycle}: real model did not answer Paris: {text}"
        );
    }
    assert_eq!(runtime.scheduler_status().running, 0);

    let (status, _) = call(
        router.clone(),
        Method::POST,
        "/models/unload",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(runtime.memory_reserved_bytes(), 0);

    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/models/load",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "reload failed: {body}");
    let (status, body) = call(
        router.clone(),
        Method::POST,
        "/v1/completions",
        json!({"model": name, "prompt": "The capital of France is", "max_tokens": 16}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "post-reload completion failed: {body}"
    );
    assert!(
        body["choices"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Paris"),
        "post-reload text: {}",
        body["choices"][0]["text"]
    );
    let (status, _) = call(
        router,
        Method::POST,
        "/models/unload",
        json!({"model": name}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(runtime.scheduler_status().running, 0);
    assert_eq!(runtime.memory_reserved_bytes(), 0);
}
