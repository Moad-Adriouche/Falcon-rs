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
            GenerationEvent::Error { message } => panic!("real-model generation failed: {message}"),
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                panic!("unexpected context mismatch: {mismatches:?}")
            }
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
/// not accumulated across them. With KV prefix reuse, the
/// reused prompt eval counts only the suffix past the shared
/// prefix, so its prompt token count is at most the fresh
/// load's, never more.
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

    // Same prompt on a fresh load must give the same text. The
    // prompt token count on the reused context is the suffix
    // past the shared prefix ("The capital of" is shared with
    // the first prompt), so it is smaller than the fresh count,
    // not equal to it.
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
    assert!(
        prompt_tokens < fresh_prompt_tokens,
        "reused prompt eval counted {prompt_tokens} tokens, fresh counted {fresh_prompt_tokens}: prefix reuse did not shrink the decode"
    );
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}

/// Greedy output with the repeat penalty on must match greedy
/// output with it off, for a short prompt where the penalty does
/// not move the argmax: the sampler reorder (penalty after top-k /
/// top-p) must not change output in that case. It legitimately
/// differs when the penalty would demote the argmax or move a
/// token across the top-k boundary, since top-k is now chosen
/// on unpenalised logits. This prompt proves the point both
/// ways: with 16 tokens the two runs diverge at token 11
/// ("one of the most important" with the penalty on, "the
/// second largest" with it off, because "the" was already
/// generated), so the comparison is capped at 8 tokens, where
/// the penalty has not moved anything yet.
#[test]
#[ignore]
fn sampler_reorder_greedy_penalty_matches_no_penalty() {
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
    let with_penalty = {
        let req = GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 8,
            temperature: 0.0,
            repeat_penalty: 1.1,
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        drain_text(&mut stream).0
    };
    let without_penalty = {
        let req = GenerationRequest {
            prompt: "The capital of France is".to_string(),
            max_tokens: 8,
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        drain_text(&mut stream).0
    };
    assert_eq!(with_penalty, without_penalty);
    assert!(
        with_penalty.contains("Paris"),
        "greedy text was {with_penalty}"
    );
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}

/// Multi-turn chat on one loaded model must give the same second
/// reply as the same full conversation on a fresh load: keeping
/// the KV cache across turns (decoding only the new suffix) must
/// not change the output versus decoding the whole history.
#[test]
#[ignore]
fn multi_turn_chat_matches_fresh_load_with_full_history() {
    use falcon_backends::ChatMessage;
    let Some(path) = test_model() else {
        eprintln!("FALCON_TEST_MODEL is not set, skipping");
        return;
    };
    fn chat(
        backend: &mut LlamaCppBackend,
        handle: falcon_backends::ModelHandle,
        messages: &[ChatMessage],
    ) -> String {
        let req = GenerationRequest {
            chat_messages: messages.to_vec(),
            max_tokens: 16,
            temperature: 0.0,
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        drain_text(&mut stream).0
    }
    let mut backend = LlamaCppBackend::new().unwrap();
    let handle = backend
        .load_model(&ModelSpec {
            path: path.clone(),
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: None,
        })
        .unwrap();
    let first = chat(
        &mut backend,
        handle,
        &[ChatMessage::user("What is the capital of France?")],
    );
    assert!(!first.trim().is_empty(), "first turn produced no text");
    let second = chat(
        &mut backend,
        handle,
        &[
            ChatMessage::user("What is the capital of France?"),
            ChatMessage::assistant(first.clone()),
            ChatMessage::user("And what is the capital of Italy?"),
        ],
    );
    backend.unload_model(handle).unwrap();

    let handle = backend
        .load_model(&ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            gpu_layers: None,
        })
        .unwrap();
    let fresh_second = chat(
        &mut backend,
        handle,
        &[
            ChatMessage::user("What is the capital of France?"),
            ChatMessage::assistant(first),
            ChatMessage::user("And what is the capital of Italy?"),
        ],
    );
    assert_eq!(second, fresh_second);
    assert!(
        fresh_second.contains("Rome"),
        "second turn did not answer Rome: {fresh_second}"
    );
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}

/// A prompt over the context window fails synchronously, before
/// the worker starts, with a clear error: the API maps this to
/// a 400, and the server stays alive. Prompts past the batch
/// limit but inside the window are chunked and generate (covered
/// by the in-crate real-model test).
#[test]
#[ignore]
fn over_context_prompt_fails_synchronously_with_a_clear_error() {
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
    let prompt = "The capital of France is Paris. ".repeat(700);
    let req = GenerationRequest {
        prompt,
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let err = match backend.generate(handle, &req) {
        Ok(_) => panic!("over-context prompt should fail before the worker starts"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("exceeds the context window"),
        "error did not name the context window: {err}"
    );
    // The model is still usable after the refused prompt.
    let (text, _) = generate(&mut backend, handle, "The capital of France is");
    assert!(text.contains("Paris"), "model did not recover: {text}");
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
            GenerationEvent::Error { message } => panic!("real-model generation failed: {message}"),
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                panic!("unexpected context mismatch: {mismatches:?}")
            }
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
            GenerationEvent::Error { message } => panic!("real-model generation failed: {message}"),
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                panic!("unexpected context mismatch: {mismatches:?}")
            }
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
    // A second embedding recreates the context the first call
    // dropped (P8), and must give the same vectors.
    let again = backend
        .embed(handle, &["The cat sat on the mat".to_string()])
        .unwrap();
    assert_eq!(again.vectors.len(), 1);
    assert_eq!(again.vectors[0], out.vectors[0]);
    backend.unload_model(handle).unwrap();
    assert!(backend.shutdown().is_ok());
}
