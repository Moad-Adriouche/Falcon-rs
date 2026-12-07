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

/// Drain a generation stream into text, asserting it finishes.
/// Returns the text and the backend timings when reported.
fn drain_text(stream: &mut falcon_backends::GenerationStream) -> (String, Option<(f64, u32)>) {
    let mut text = String::new();
    let mut finished = false;
    let mut timings = None;
    while let Some(event) = stream.next() {
        match event {
            GenerationEvent::Token(piece) => text.push_str(&piece),
            GenerationEvent::PromptTokens { count } => {
                assert!(count > 0, "prompt token count was zero")
            }
            GenerationEvent::Finished { .. } => finished = true,
            GenerationEvent::Cancelled { .. } => panic!("real-model generation was cancelled"),
            GenerationEvent::BackendTimings {
                prompt_eval_ms,
                prompt_tokens,
                ..
            } => timings = Some((prompt_eval_ms, prompt_tokens)),
        }
    }
    assert!(finished, "generation did not finish");
    assert!(!text.trim().is_empty(), "generation produced no text");
    (text, timings)
}

fn generate(
    backend: &mut LlamaCppBackend,
    handle: falcon_backends::ModelHandle,
    prompt: &str,
) -> (String, Option<(f64, u32)>) {
    let req = GenerationRequest {
        prompt: prompt.to_string(),
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let mut stream = backend.generate(handle, &req).unwrap();
    drain_text(&mut stream)
}

/// A second generation on the same loaded model reuses the
/// context, and must produce exactly the text a fresh load
/// produces for the same prompt: the KV cache from the first
/// generation must not leak into the second. The backend
/// timings are also reported per generation (counters reset),
/// not accumulated across them.
#[test]
#[ignore]
fn second_generation_reuses_context_and_matches_fresh_load() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut backend = LlamaCppBackend::new().unwrap();
    let handle = backend
        .load_model(&ModelSpec {
            path: path.clone(),
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: None,
        })
        .unwrap();
    // First generation warms the context; its output is not
    // compared, it only proves the first generation works.
    let _ = generate(&mut backend, handle, "The capital of France is");
    // Second generation, different prompt, on the reused context.
    let (reused_text, reused_timings) = generate(&mut backend, handle, "The capital of Italy is");
    // The backend timings cover this generation only: the prompt
    // count is the second prompt's, not the two prompts added.
    let (prompt_eval_ms, prompt_tokens) =
        reused_timings.expect("backend timings reported on the reused context");
    assert!(prompt_eval_ms > 0.0, "prompt eval time was zero");
    assert!(prompt_tokens > 0, "prompt token count was zero");
    backend.unload_model(handle).unwrap();

    // Same prompt on a fresh load must give the same text, and
    // the same prompt token count.
    let handle = backend
        .load_model(&ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: None,
        })
        .unwrap();
    let (fresh_text, fresh_timings) = generate(&mut backend, handle, "The capital of Italy is");
    assert_eq!(reused_text, fresh_text);
    let (_, fresh_prompt_tokens) =
        fresh_timings.expect("backend timings reported on the fresh load");
    assert_eq!(prompt_tokens, fresh_prompt_tokens);
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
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
            GenerationEvent::BackendTimings { .. } => {}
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
            GenerationEvent::BackendTimings { .. } => {}
        }
    }
    assert!(finished, "generation did not finish");
    assert!(!text.trim().is_empty(), "generation produced no text");
    backend.unload_model(handle).unwrap();
}

/// Five full load/generate/unload cycles on the real model: every
/// cycle must produce real text, and the backend must stay usable
/// across cycles with no handle or state left behind.
#[test]
#[ignore]
fn five_load_generate_unload_cycles_on_the_real_model() {
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    let mut backend = LlamaCppBackend::new().unwrap();
    let mut first_text = String::new();
    for cycle in 0..5 {
        let handle = backend
            .load_model(&ModelSpec {
                path: path.clone(),
                format: ModelFormat::Gguf,
                context_tokens: 4096,
                gpu_layers: None,
            })
            .unwrap_or_else(|e| panic!("cycle {cycle}: load failed: {e}"));
        let (text, _) = generate(&mut backend, handle, "The capital of France is");
        assert!(
            text.contains("Paris"),
            "cycle {cycle}: real model did not answer Paris: {text}"
        );
        if cycle == 0 {
            first_text = text.clone();
        } else {
            assert_eq!(
                text, first_text,
                "cycle {cycle}: greedy text changed across loads"
            );
        }
        backend
            .unload_model(handle)
            .unwrap_or_else(|e| panic!("cycle {cycle}: unload failed: {e}"));
    }
    assert!(backend.shutdown().is_ok());
}

/// Cosine similarity of two unit vectors: a plain dot product.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Embeddings on the real model: one vector per text, all the
/// same width and unit length, and similar sentences land closer
/// than unrelated ones. Mean pooling over a generative model, so
/// the bar is relative closeness, not an absolute score.
#[test]
#[ignore]
fn embed_real_model_vectors_are_unit_length_and_similar_texts_are_closer() {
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
    let out = backend
        .embed(
            handle,
            &[
                "The cat sat on the mat".to_string(),
                "A cat rests on a rug".to_string(),
                "Quantum chromodynamics describes quarks".to_string(),
            ],
        )
        .unwrap();
    assert_eq!(out.vectors.len(), 3);
    let dim = out.vectors[0].len();
    assert!(dim > 0, "embedding dimension was zero");
    for vector in &out.vectors {
        assert_eq!(vector.len(), dim, "vectors have different widths");
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "vector norm was {norm}");
    }
    assert!(out.prompt_tokens > 0, "prompt token count was zero");
    let similar = cosine(&out.vectors[0], &out.vectors[1]);
    let unrelated = cosine(&out.vectors[0], &out.vectors[2]);
    eprintln!(
        "dim={dim} prompt_tokens={} cosine(similar)={similar:.4} cosine(unrelated)={unrelated:.4}",
        out.prompt_tokens
    );
    assert!(
        similar > unrelated,
        "similar texts were not closer: similar={similar:.4} unrelated={unrelated:.4}"
    );
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}
