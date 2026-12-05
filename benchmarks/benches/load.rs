//! Model load and unload, through the engine: backend selection,
//! memory reservation, llama.cpp model load, then unload. One
//! iteration is one full cycle. Slow (hundreds of ms), so few
//! samples.

use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_bench::{bench_spec, loaded_engine};
use falcon_inference::InferenceEngine;

fn load_unload(c: &mut Criterion) {
    let (mut engine, hardware) = loaded_engine();
    engine.unload().unwrap();
    let spec = bench_spec();
    c.bench_function("model load + unload", |b| {
        b.iter(|| {
            engine.load(&spec, &hardware).unwrap();
            engine.unload().unwrap();
        })
    });
}

fn fresh_engine_load(c: &mut Criterion) {
    let hardware = falcon_hardware::detect().unwrap();
    let spec = bench_spec();
    c.bench_function("model load (fresh engine)", |b| {
        b.iter(|| {
            let mut engine = InferenceEngine::with_default_backends();
            engine.load(&spec, &hardware).unwrap();
            engine.unload().unwrap();
        })
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .measurement_time(Duration::from_secs(30))
        .warm_up_time(Duration::from_secs(1));
    targets = load_unload, fresh_engine_load
}
criterion_main!(benches);
