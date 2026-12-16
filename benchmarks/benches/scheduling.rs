//! Scheduler admission, without a real model: submit, admit and
//! complete cycles over mock workloads, and the queue cost of
//! admitting several waiting workloads at once. The estimates are
//! small on purpose, so eight queued workloads fit the VM budget
//! together; a full-size model estimate would fail admission
//! (D-11 fail-fast), which is the memory bench's job, not this one.

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_backends::BackendId;
use falcon_memory::{EstimateInputs, MemoryManager, MemorySnapshot};
use falcon_scheduler::{Admission, Priority, Scheduler, Workload, WorkloadOutcome};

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
    let mut scheduler = Scheduler::new(
        MemoryManager::new(falcon_core::config::MemoryConfig::default()),
        snapshot,
    );
    // The default backend limit is 1 concurrent generation (an
    // unknown backend is assumed to run one at a time). The queue
    // bench admits eight at once, so raise it: the workloads are
    // tiny estimates, and this measures scheduler cost, not
    // backend capacity.
    scheduler.set_backend_limit(BackendId::new("cpu"), 8);
    scheduler
}

fn workload(model: &str) -> Workload {
    Workload::new(
        model,
        BackendId::new("cpu"),
        Priority::Normal,
        small_inputs(),
    )
}

fn admit_cycle(c: &mut Criterion) {
    let mut sched = scheduler();
    c.bench_function("scheduler submit + admit + complete", |b| {
        b.iter(|| {
            let id = sched.submit(workload("bench-model"));
            let lease = match sched.admit_next() {
                Admission::Admitted(lease) => lease,
                other => panic!("expected admission, got {other:?}"),
            };
            sched.complete(lease.id, WorkloadOutcome::Completed);
            let _ = id;
        })
    });
}

fn queue_of_eight(c: &mut Criterion) {
    let mut sched = scheduler();
    c.bench_function("scheduler admit 8 queued workloads", |b| {
        b.iter(|| {
            let mut leases = Vec::with_capacity(8);
            for i in 0..8 {
                sched.submit(workload(&format!("bench-model-{i}")));
            }
            for _ in 0..8 {
                match sched.admit_next() {
                    Admission::Admitted(lease) => leases.push(lease),
                    other => panic!("expected admission, got {other:?}"),
                }
            }
            for lease in leases {
                sched.complete(lease.id, WorkloadOutcome::Completed);
            }
        })
    });
}

fn status_read(c: &mut Criterion) {
    let sched = scheduler();
    c.bench_function("scheduler status read", |b| b.iter(|| sched.status()));
}

criterion_group!(benches, admit_cycle, queue_of_eight, status_read);
criterion_main!(benches);
