//! Generation with the model already loaded: the steady state.
//! Fixed prompt, greedy sampling, fixed context, so runs are
//! comparable. The 1-token bench is the prompt-processing cost
//! (tokenize, context init, prompt decode, one sample); the
//! 32-token bench is the generation cost on top of it.

use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_bench::{BENCH_MAX_TOKENS, bench_request, loaded_engine};

fn generate_32(c: &mut Criterion) {
    let (mut engine, _) = loaded_engine();
    let req = bench_request(BENCH_MAX_TOKENS);
    c.bench_function("generate 32 tokens", |b| {
        b.iter(|| engine.generate(&req).unwrap())
    });
}

fn prompt_processing(c: &mut Criterion) {
    let (mut engine, _) = loaded_engine();
    let req = bench_request(1);
    c.bench_function("prompt processing (1 token)", |b| {
        b.iter(|| engine.generate(&req).unwrap())
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .measurement_time(Duration::from_secs(30))
        .warm_up_time(Duration::from_secs(3));
    targets = generate_32, prompt_processing
}
criterion_main!(benches);
