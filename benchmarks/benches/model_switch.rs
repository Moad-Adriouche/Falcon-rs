//! Model switching: load a model, then load it again. The engine
//! unloads the old model as part of the second load, so one
//! iteration is a full switch cycle. Slow, so few samples.

use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_bench::{bench_spec, loaded_engine};

fn switch(c: &mut Criterion) {
    let (mut engine, hardware) = loaded_engine();
    let spec = bench_spec();
    c.bench_function("model switch (load then load again)", |b| {
        b.iter(|| {
            engine.load(&spec, &hardware).unwrap();
            engine.load(&spec, &hardware).unwrap();
        })
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .measurement_time(Duration::from_secs(30))
        .warm_up_time(Duration::from_secs(1));
    targets = switch
}
criterion_main!(benches);
