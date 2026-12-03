//! Real-model tests for the llama.cpp adapter. Ignored by default:
//! they need a real GGUF file, and none exists on this VM. Run with
//! FALCON_TEST_MODEL=/path/to/model.gguf and `cargo test -- --ignored`.

use falcon_backends::{
    GenerationEvent, GenerationRequest, InferenceBackend, LlamaCppBackend, ModelFormat, ModelSpec,
};

fn test_model() -> Option<std::path::PathBuf> {
    std::env::var("FALCON_TEST_MODEL")
        .ok()
        .map(std::path::PathBuf::from)
}

#[test]
#[ignore]
fn load_generate_unload_real_model() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut backend = LlamaCppBackend::new().unwrap();
    let handle = backend
        .load_model(&ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: None,
        })
        .unwrap();
    let req = GenerationRequest {
        prompt: "The capital of France is".to_string(),
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let mut stream = backend.generate(handle, &req).unwrap();
    let mut text = String::new();
    let mut finished = false;
    while let Some(event) = stream.next() {
        match event {
            GenerationEvent::Token(piece) => text.push_str(&piece),
            GenerationEvent::PromptTokens { count } => {
                assert!(count > 0, "prompt token count was zero")
            }
            GenerationEvent::Finished { .. } => finished = true,
            GenerationEvent::Cancelled { .. } => panic!("real-model generation was cancelled"),
        }
    }
    assert!(finished, "generation did not finish");
    assert!(!text.trim().is_empty(), "generation produced no text");
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}

/// A GPU layer request on a build without GPU offload falls back
/// to CPU instead of failing: the load succeeds, generation
/// produces text, and the model unloads cleanly. On a Vulkan
/// build with a real device this same test exercises the offload
/// path instead; on this VM there is no device, so it proves the
/// fallback. Run the same way as the test above.
#[test]
#[ignore]
fn gpu_layers_request_falls_back_to_cpu_without_a_gpu() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut backend = LlamaCppBackend::new().unwrap();
    // On a CPU-only build this proves the fallback: the request is
    // honoured on CPU with a warning, not refused. On a Vulkan
    // build with a real device it proves the offload path instead.
    // Either way the load must succeed and generate text.
    let handle = backend
        .load_model(&ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: Some(99),
        })
        .unwrap();
    let req = GenerationRequest {
        prompt: "The capital of France is".to_string(),
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let mut stream = backend.generate(handle, &req).unwrap();
    let mut text = String::new();
    let mut finished = false;
    while let Some(event) = stream.next() {
        match event {
            GenerationEvent::Token(piece) => text.push_str(&piece),
            GenerationEvent::Finished { .. } => finished = true,
            GenerationEvent::Cancelled { .. } => panic!("real-model generation was cancelled"),
            GenerationEvent::PromptTokens { .. } => {}
        }
    }
    assert!(finished, "generation did not finish");
    assert!(!text.trim().is_empty(), "generation produced no text");
    backend.unload_model(handle).unwrap();
}
