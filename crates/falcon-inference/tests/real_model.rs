//! Real-model integration tests for Phase 6. Ignored by default:
//! they need a real GGUF file. Run with:
//!   FALCON_TEST_MODEL=/path/to/model.gguf cargo test -p falcon-inference -- --ignored

use std::time::Duration;

use falcon_backends::{CancellationToken, ChatMessage, GenerationRequest, ModelFormat, ModelSpec};
use falcon_hardware::detect;
use falcon_inference::InferenceEngine;

fn test_model() -> Option<std::path::PathBuf> {
    std::env::var("FALCON_TEST_MODEL")
        .ok()
        .map(std::path::PathBuf::from)
}

fn load_engine(path: std::path::PathBuf) -> InferenceEngine {
    let mut engine = InferenceEngine::with_default_backends();
    let hardware = detect().unwrap();
    engine
        .load(
            &ModelSpec {
                path,
                format: ModelFormat::Gguf,
                context_tokens: 4096,
                gpu_layers: None,
            },
            &hardware,
        )
        .unwrap();
    engine
}

#[test]
#[ignore]
fn two_sequential_requests_with_different_configs_real_model() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut engine = load_engine(path);
    let first = engine
        .generate(&GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 8,
            temperature: 0.0,
            top_k: 0,
            ..Default::default()
        })
        .unwrap();
    assert!(first.finished, "first request did not finish");
    assert!(!first.cancelled);
    assert!(
        !first.text.trim().is_empty(),
        "first request produced no text"
    );
    assert!(engine.is_loaded());
    let second = engine
        .generate(&GenerationRequest {
            prompt: "The capital of Germany is".to_string(),
            max_tokens: 16,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            ..Default::default()
        })
        .unwrap();
    assert!(second.finished, "second request did not finish");
    assert!(!second.cancelled);
    assert!(
        !second.text.trim().is_empty(),
        "second request produced no text"
    );
    assert!(engine.is_loaded());
    engine.unload().unwrap();
    assert!(engine.shutdown().is_ok());
}

#[test]
#[ignore]
fn chat_generation_uses_the_real_model_template() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut engine = load_engine(path);
    let out = engine
        .generate_chat(
            &[ChatMessage::user("What is the capital of France?")],
            &GenerationRequest {
                max_tokens: 32,
                temperature: 0.0,
                top_k: 0,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(out.finished, "chat generation did not finish");
    assert!(!out.cancelled);
    assert!(
        !out.text.trim().is_empty(),
        "chat generation produced no text"
    );
    engine.unload().unwrap();
    assert!(engine.shutdown().is_ok());
}

#[test]
#[ignore]
fn pre_cancelled_request_is_cancelled_on_the_real_backend() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut engine = load_engine(path);
    let out = engine
        .generate(&GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 32,
            cancellation: Some(CancellationToken::cancelled()),
            ..Default::default()
        })
        .unwrap();
    assert!(out.cancelled, "pre-cancelled request was not cancelled");
    assert!(!out.finished);
    assert_eq!(out.tokens_generated, 0);
    assert!(engine.is_loaded());
    // The model still works after a cancelled request.
    let again = engine
        .generate(&GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 8,
            temperature: 0.0,
            ..Default::default()
        })
        .unwrap();
    assert!(again.finished);
    engine.unload().unwrap();
    assert!(engine.shutdown().is_ok());
}

#[test]
#[ignore]
fn cancellation_mid_generation_stops_the_real_backend() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut engine = load_engine(path);
    let token = CancellationToken::new();
    let canceller = token.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        canceller.cancel();
    });
    let out = engine
        .generate(&GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 128,
            temperature: 0.0,
            cancellation: Some(token),
            ..Default::default()
        })
        .unwrap();
    assert!(
        out.cancelled,
        "mid-generation cancellation did not stop the run"
    );
    assert!(!out.finished);
    assert!(
        out.tokens_generated < 128,
        "generation ran to completion despite cancellation"
    );
    assert!(engine.is_loaded());
    engine.unload().unwrap();
    assert!(engine.shutdown().is_ok());
}

#[test]
#[ignore]
fn ten_repeated_generations_on_one_load() {
    // A long session on one load: ten generations in a row, each
    // finishing with real text, no reload, no state drift.
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut engine = load_engine(path);
    for cycle in 0..10 {
        let out = engine
            .generate(&GenerationRequest {
                prompt: "The capital of France is".to_string(),
                max_tokens: 8,
                temperature: 0.0,
                top_k: 0,
                ..Default::default()
            })
            .unwrap_or_else(|e| panic!("cycle {cycle}: generate failed: {e}"));
        assert!(out.finished, "cycle {cycle}: generation did not finish");
        assert!(!out.cancelled, "cycle {cycle}: generation was cancelled");
        assert!(
            !out.text.trim().is_empty(),
            "cycle {cycle}: generation produced no text"
        );
        assert!(engine.is_loaded(), "cycle {cycle}: model unloaded itself");
    }
    engine.unload().unwrap();
    assert!(engine.shutdown().is_ok());
}
