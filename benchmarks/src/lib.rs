//! Shared setup for the FALCON benches. Fixed model, prompt,
//! context and sampling, so runs are comparable with each other
//! and with the Phase 4 baseline. The model path comes from
//! `FALCON_BENCH_MODEL`, else the default model directory.

use std::path::PathBuf;

use falcon_backends::{GenerationRequest, ModelFormat, ModelSpec};
use falcon_hardware::HardwareProfile;
use falcon_inference::InferenceEngine;

/// The benchmark model: Qwen2.5-0.5B-Instruct, Q4_K_M, the same
/// file the Phase 4 baseline used.
pub const BENCH_MODEL_NAME: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
/// Fixed prompt, as in the Phase 4 baseline.
pub const BENCH_PROMPT: &str = "The capital of France is";
/// Fixed context window.
pub const BENCH_CONTEXT: u32 = 4096;
/// Fixed generation length for the generation bench.
pub const BENCH_MAX_TOKENS: u32 = 32;

/// Path to the benchmark model. Panics with a clear message when
/// the file is missing: a bench without the model measures
/// nothing, and must not silently pass.
pub fn bench_model_path() -> PathBuf {
    if let Some(path) = std::env::var_os("FALCON_BENCH_MODEL") {
        let path = PathBuf::from(path);
        assert!(
            path.exists(),
            "FALCON_BENCH_MODEL is set but the file does not exist: {}",
            path.display()
        );
        return path;
    }
    let path = falcon_core::config::default_data_dir()
        .join("models")
        .join(BENCH_MODEL_NAME);
    assert!(
        path.exists(),
        "benchmark model not found: {} (set FALCON_BENCH_MODEL to point at a GGUF file)",
        path.display()
    );
    path
}

pub fn bench_spec() -> ModelSpec {
    ModelSpec {
        path: bench_model_path(),
        format: ModelFormat::Gguf,
        context_tokens: BENCH_CONTEXT,
        gpu_layers: None,
    }
}

/// Fixed sampling: greedy, so the output is deterministic and
/// runs are comparable. No stop sequences, no timeout.
pub fn bench_request(max_tokens: u32) -> GenerationRequest {
    GenerationRequest {
        prompt: BENCH_PROMPT.to_string(),
        max_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        ..Default::default()
    }
}

/// An engine with the benchmark model loaded, plus the hardware
/// profile it was loaded against.
pub fn loaded_engine() -> (InferenceEngine, HardwareProfile) {
    let hardware = falcon_hardware::detect().expect("hardware detection works here");
    let mut engine = InferenceEngine::with_default_backends();
    engine.set_memory_manager(falcon_memory::MemoryManager::new(
        falcon_core::config::MemoryConfig::default(),
    ));
    engine
        .load(&bench_spec(), &hardware)
        .expect("benchmark model loads");
    (engine, hardware)
}
