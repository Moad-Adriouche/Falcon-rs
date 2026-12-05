//! Backend initialisation and selection, without a real model:
//! registry creation, backend construction, health and capability
//! reads, and selector decisions over mock backends. The
//! process-wide llama.cpp init happens once (first construction);
//! these benches measure the steady-state cost after that.

use criterion::{Criterion, criterion_group, criterion_main};
use falcon_backends::{
    BackendRegistry, FailingBackend, InferenceBackend, LlamaCppBackend, MockBackend, ModelFormat,
    ModelRequirements, SelectionRequest, WorkloadKind, default_registry, select,
};

fn registry_creation(c: &mut Criterion) {
    c.bench_function("default registry creation", |b| b.iter(default_registry));
}

fn backend_construction(c: &mut Criterion) {
    c.bench_function("llama-cpp backend construction", |b| {
        b.iter(|| LlamaCppBackend::new().unwrap())
    });
}

fn backend_health_and_capabilities(c: &mut Criterion) {
    let backend = LlamaCppBackend::new().unwrap();
    c.bench_function("backend health + capabilities", |b| {
        b.iter(|| (backend.health(), backend.capabilities()))
    });
}

fn selection(c: &mut Criterion) {
    let mut registry = BackendRegistry::new();
    registry.register(Box::new(MockBackend::cpu())).unwrap();
    registry.register(Box::new(FailingBackend::new())).unwrap();
    let hardware = falcon_hardware::detect().unwrap();
    let req = SelectionRequest {
        model: ModelRequirements {
            format: ModelFormat::Gguf,
            context_tokens: 4096,
            estimated_size_bytes: Some(468 * 1024 * 1024),
            gpu_layers: None,
        },
        hardware: &hardware,
        workload: WorkloadKind::Interactive,
    };
    c.bench_function("backend selection (2 mocks)", |b| {
        b.iter(|| select(&registry, &req).unwrap())
    });
}

criterion_group!(
    benches,
    registry_creation,
    backend_construction,
    backend_health_and_capabilities,
    selection
);
criterion_main!(benches);
