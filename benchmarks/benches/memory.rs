//! Memory estimation and reservation, without a real model: the
//! Phase 7 estimator and the reservation book, over the live
//! hardware snapshot.

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_core::config::MemoryConfig;
use falcon_memory::{EstimateInputs, MemoryManager};

fn estimate_inputs() -> EstimateInputs {
    EstimateInputs {
        file_size_bytes: 491_400_032,
        architecture: Some("qwen2".to_string()),
        quantization: Some("Q4_K_M".to_string()),
        context_tokens: 4096,
        batch_tokens: 512,
        gpu_layers: None,
        gpu_offload_fraction: None,
        kv_bytes_per_token: None,
        cache_type_k: None,
        cache_type_v: None,
        compute_budget_bytes: None,
    }
}

fn estimate(c: &mut Criterion) {
    let inputs = estimate_inputs();
    c.bench_function("memory estimate", |b| {
        b.iter(|| MemoryManager::estimate(&inputs))
    });
}

fn reserve_release(c: &mut Criterion) {
    let hardware = falcon_hardware::detect().unwrap();
    let snapshot = MemoryManager::snapshot(&hardware);
    let manager = MemoryManager::new(MemoryConfig::default());
    let inputs = estimate_inputs();
    c.bench_function("memory reserve + release", |b| {
        b.iter(|| {
            let reservation = manager.reserve("bench", &inputs, &snapshot).unwrap();
            manager.release(reservation.id);
        })
    });
}

criterion_group!(benches, estimate, reserve_release);
criterion_main!(benches);
