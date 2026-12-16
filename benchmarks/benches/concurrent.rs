//! Concurrent workloads: four threads submitting workloads to one
//! scheduler at once, against the same-model sequential case.
//! Submission only; admission and completion happen outside the
//! timed region. The queue grows across iterations, which is fine
//! for a submission-throughput measure: each submit is one queue
//! insert behind one mutex.

use std::sync::{Arc, Mutex};

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_backends::BackendId;
use falcon_memory::{EstimateInputs, MemoryManager, MemorySnapshot};
use falcon_scheduler::{Priority, Scheduler, Workload};

fn small_inputs() -> EstimateInputs {
    EstimateInputs {
        file_size_bytes: 1024 * 1024,
        architecture: None,
        quantization: None,
        context_tokens: 512,
        batch_tokens: 512,
        gpu_layers: None,
        gpu_offload_fraction: None,
        kv_bytes_per_token: None,
        cache_type_k: None,
        cache_type_v: None,
        compute_budget_bytes: None,
    }
}

fn scheduler() -> Scheduler {
    let hardware = falcon_hardware::detect().unwrap();
    let snapshot = MemorySnapshot::from_profile(&hardware);
    Scheduler::new(
        MemoryManager::new(falcon_core::config::MemoryConfig::default()),
        snapshot,
    )
}

fn submit_workload(sched: &Mutex<Scheduler>, model: &str) {
    let workload = Workload::new(
        model,
        BackendId::new("cpu"),
        Priority::Normal,
        small_inputs(),
    );
    sched.lock().unwrap().submit(workload);
}

fn concurrent_submit(c: &mut Criterion) {
    let sched = Arc::new(Mutex::new(scheduler()));
    c.bench_function("concurrent submit (4 threads x 8)", |b| {
        b.iter(|| {
            let mut handles = Vec::with_capacity(4);
            for t in 0..4 {
                let sched = Arc::clone(&sched);
                handles.push(std::thread::spawn(move || {
                    for i in 0..8 {
                        submit_workload(&sched, &format!("bench-model-{t}-{i}"));
                    }
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }
        })
    });
}

fn sequential_submit(c: &mut Criterion) {
    let mut sched = scheduler();
    c.bench_function("sequential submit (32)", |b| {
        b.iter(|| {
            for i in 0..32 {
                let workload = Workload::new(
                    format!("bench-model-{i}"),
                    BackendId::new("cpu"),
                    Priority::Normal,
                    small_inputs(),
                );
                sched.submit(workload);
            }
        })
    });
}

criterion_group!(benches, concurrent_submit, sequential_submit);
criterion_main!(benches);
