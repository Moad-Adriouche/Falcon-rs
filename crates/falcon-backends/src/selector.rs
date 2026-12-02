//! Backend selection. Hard filters first (a backend either can run
//! the model or it cannot), then a score. A GPU backend is never
//! picked just because a GPU exists: it has to pass the same filters
//! and out-score the CPU path, and the model has to actually want
//! GPU layers.

use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;

use crate::registry::BackendRegistry;
use crate::traits::InferenceBackend;
use crate::types::{BackendHealth, BackendId, BackendKind, ModelRequirements, WorkloadKind};

/// Everything selection needs to decide.
pub struct SelectionRequest<'a> {
    pub model: ModelRequirements,
    pub hardware: &'a HardwareProfile,
    pub workload: WorkloadKind,
}

/// The outcome of a selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub backend_id: BackendId,
    /// Higher is better. Only meaningful to compare backends picked
    /// for the same request.
    pub score: i32,
    pub reason: SelectionReason,
}

/// Why this backend was picked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionReason {
    /// It was the best of several compatible backends.
    BestMatch,
    /// The only compatible backend.
    OnlyCompatible,
    /// A CPU backend, picked because no accelerated backend could
    /// run the model. The string says why, so the decision is visible
    /// in logs instead of silent.
    CpuFallback { reason: String },
}

/// Pick a backend for the request. Fails when nothing can run the
/// model; the error lists why each backend was rejected.
pub fn select(registry: &BackendRegistry, req: &SelectionRequest) -> Result<Selection> {
    let mut scored: Vec<(BackendId, i32, BackendKind)> = Vec::new();
    let mut rejections: Vec<String> = Vec::new();
    let mut gpu_rejections: Vec<String> = Vec::new();

    for backend in registry.backends() {
        match score(backend.as_ref(), req) {
            Some(score) => scored.push((backend.id(), score, backend.kind())),
            None => {
                let reason = rejection_reason(backend.as_ref(), req);
                if backend.kind() != BackendKind::Cpu {
                    gpu_rejections.push(format!("{}: {}", backend.id(), reason));
                }
                rejections.push(format!("{}: {}", backend.id(), reason));
            }
        }
    }

    if scored.is_empty() {
        return Err(FalconError::Internal(format!(
            "no backend can run this model ({}); rejected: {}",
            describe(&req.model),
            rejections.join("; ")
        )));
    }

    scored.sort_by(|a, b| b.1.cmp(&a.1));
    let (id, score, kind) = scored[0].clone();
    // A CPU win over rejected GPU backends is a fallback even when
    // it ends up the only compatible backend.
    let reason = if kind == BackendKind::Cpu && !gpu_rejections.is_empty() {
        SelectionReason::CpuFallback {
            reason: gpu_rejections.join("; "),
        }
    } else if scored.len() == 1 {
        SelectionReason::OnlyCompatible
    } else {
        SelectionReason::BestMatch
    };
    Ok(Selection {
        backend_id: id,
        score,
        reason,
    })
}

/// Score a backend for the request, or `None` if it cannot run the
/// model at all.
fn score(backend: &dyn InferenceBackend, req: &SelectionRequest) -> Option<i32> {
    let caps = backend.capabilities();
    let health = backend.health();

    if !health.is_usable() {
        return None;
    }
    if !caps.formats.contains(&req.model.format) {
        return None;
    }
    if let Some(max) = caps.max_context_tokens {
        if req.model.context_tokens > max {
            return None;
        }
    }
    if let Some(size) = req.model.estimated_size_bytes {
        if size > req.hardware.memory.available_bytes {
            return None;
        }
    }
    // gpu_layers is a preference, not a hard requirement: a CPU
    // backend runs a model that asked for GPU layers with 0 layers
    // offloaded (and scores lower for it). Only Some(0) is a hard
    // CPU-only constraint.
    if let Some(0) = req.model.gpu_layers {
        if backend.kind() != BackendKind::Cpu {
            return None;
        }
    }

    let mut points = 50;
    // The model asked for GPU layers: an accelerated backend earns
    // its keep. It asked for CPU-only: the CPU backend does. (A CPU
    // backend with gpu_layers > 0 was already rejected above, since
    // it has no GPU offload.)
    match (req.model.gpu_layers, backend.kind()) {
        (Some(_), kind) if kind != BackendKind::Cpu => points += 20,
        (Some(0), BackendKind::Cpu) => points += 20,
        _ => {}
    }
    if caps.streaming && req.workload == WorkloadKind::Interactive {
        points += 10;
    }
    if caps.max_concurrent_generations > 1 && req.workload == WorkloadKind::Batch {
        points += 10;
    }
    if let Some(size) = req.model.estimated_size_bytes {
        if size * 2 <= req.hardware.memory.available_bytes {
            points += 10;
        }
    }
    if matches!(health, BackendHealth::Degraded { .. }) {
        points -= 20;
    }
    Some(points)
}

/// One-line reason a backend was rejected, for the error message and
/// the CPU-fallback log line.
fn rejection_reason(backend: &dyn InferenceBackend, req: &SelectionRequest) -> String {
    let caps = backend.capabilities();
    match backend.health() {
        BackendHealth::Unavailable { reason } => format!("unavailable ({reason})"),
        health => {
            if !caps.formats.contains(&req.model.format) {
                return format!("does not support format {}", req.model.format);
            }
            if let Some(max) = caps.max_context_tokens {
                if req.model.context_tokens > max {
                    return format!("context {} exceeds max {max}", req.model.context_tokens);
                }
            }
            if let Some(size) = req.model.estimated_size_bytes {
                if size > req.hardware.memory.available_bytes {
                    return "model does not fit in available memory".to_string();
                }
            }
            if let Some(0) = req.model.gpu_layers {
                if backend.kind() != BackendKind::Cpu {
                    return "model is CPU-only".to_string();
                }
            }
            match health {
                BackendHealth::Degraded { reason } => format!("degraded ({reason})"),
                _ => "incompatible".to_string(),
            }
        }
    }
}

fn describe(model: &ModelRequirements) -> String {
    let base = format!("format {}, context {}", model.format, model.context_tokens);
    match model.estimated_size_bytes {
        Some(size) => format!("{base}, ~{size} bytes"),
        None => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{FailingBackend, MockBackend};
    use crate::types::ModelFormat;
    use falcon_hardware::detect;

    fn request(model: ModelRequirements) -> (BackendRegistry, SelectionRequest<'static>) {
        // Leak the profile: tests need a 'static hardware reference
        // and a short-lived one is not worth the lifetime plumbing.
        let hardware: &'static HardwareProfile = Box::leak(Box::new(detect().unwrap()));
        (
            BackendRegistry::new(),
            SelectionRequest {
                model,
                hardware,
                workload: WorkloadKind::Interactive,
            },
        )
    }

    fn small_model() -> ModelRequirements {
        ModelRequirements {
            format: ModelFormat::Gguf,
            context_tokens: 2048,
            estimated_size_bytes: Some(512 * 1024 * 1024),
            gpu_layers: None,
        }
    }

    #[test]
    fn cpu_is_selected_when_no_gpu_backend_is_registered() {
        let (mut registry, req) = request(small_model());
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let sel = select(&registry, &req).unwrap();
        assert_eq!(sel.backend_id, BackendId::new("cpu"));
        assert_eq!(sel.reason, SelectionReason::OnlyCompatible);
    }

    #[test]
    fn gpu_backend_wins_when_the_model_wants_gpu_layers() {
        let (mut registry, req) = request(ModelRequirements {
            gpu_layers: Some(20),
            ..small_model()
        });
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        registry.register(Box::new(MockBackend::gpu())).unwrap();
        let sel = select(&registry, &req).unwrap();
        assert_eq!(sel.backend_id, BackendId::new("gpu"));
        assert_eq!(sel.reason, SelectionReason::BestMatch);
    }

    #[test]
    fn cpu_only_model_never_picks_a_healthy_gpu_backend() {
        let (mut registry, req) = request(ModelRequirements {
            gpu_layers: Some(0),
            ..small_model()
        });
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        registry.register(Box::new(MockBackend::gpu())).unwrap();
        let sel = select(&registry, &req).unwrap();
        assert_eq!(sel.backend_id, BackendId::new("cpu"));
        assert!(matches!(sel.reason, SelectionReason::CpuFallback { .. }));
    }

    #[test]
    fn unhealthy_gpu_backend_falls_back_to_cpu_with_a_reason() {
        let (mut registry, req) = request(ModelRequirements {
            gpu_layers: Some(20),
            ..small_model()
        });
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        registry
            .register(Box::new(MockBackend::gpu().with_health(
                BackendHealth::Unavailable {
                    reason: "no GPU device".to_string(),
                },
            )))
            .unwrap();
        let sel = select(&registry, &req).unwrap();
        assert_eq!(sel.backend_id, BackendId::new("cpu"));
        match sel.reason {
            SelectionReason::CpuFallback { reason } => {
                assert!(reason.contains("gpu"));
                assert!(reason.contains("no GPU device"));
            }
            other => panic!("expected CPU fallback, got {other:?}"),
        }
    }

    #[test]
    fn failing_backend_is_never_selected() {
        let (mut registry, req) = request(small_model());
        registry.register(Box::new(FailingBackend::new())).unwrap();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let sel = select(&registry, &req).unwrap();
        assert_eq!(sel.backend_id, BackendId::new("cpu"));
    }

    #[test]
    fn no_compatible_backend_is_an_error_that_names_the_cause() {
        let (mut registry, req) = request(ModelRequirements {
            context_tokens: 1_000_000,
            ..small_model()
        });
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let err = select(&registry, &req).unwrap_err();
        assert!(err.to_string().contains("context 1000000 exceeds max"));
    }

    #[test]
    fn model_bigger_than_available_memory_is_rejected() {
        let (mut registry, req) = request(ModelRequirements {
            estimated_size_bytes: Some(u64::MAX),
            ..small_model()
        });
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        assert!(select(&registry, &req).is_err());
    }

    #[test]
    fn empty_registry_selects_nothing() {
        let (registry, req) = request(small_model());
        let err = select(&registry, &req).unwrap_err();
        assert!(err.to_string().contains("no backend can run this model"));
    }
}
