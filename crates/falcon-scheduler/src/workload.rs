//! A workload: one generation request waiting for, or running on,
//! one model. The scheduler owns the lifecycle; it never runs the
//! generation itself. That stays with the engine (Phase 9 wires
//! the two together).

use std::time::{Duration, Instant};

use falcon_backends::{BackendId, CancellationToken};
use falcon_memory::EstimateInputs;

/// An opaque workload id. Issued in submission order, never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkloadId(pub u64);

/// Where a workload is in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadState {
    /// Submitted, waiting for admission.
    Queued,
    /// Admitted: a lease is held and a generation may be running.
    Running,
    /// Finished cleanly.
    Completed,
    /// Finished with an error (including a lease that expired).
    Failed,
    /// Cancelled before or during the run.
    Cancelled,
}

/// How a running workload ended, for `Scheduler::complete`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkloadOutcome {
    Completed,
    Failed(String),
    Cancelled,
}

/// One unit of work for the scheduler.
#[derive(Debug, Clone)]
pub struct Workload {
    /// Assigned by the scheduler on submit; 0 until then.
    pub id: WorkloadId,
    /// Model the generation runs against, by name.
    pub model: String,
    /// Backend that serves the model. The caller knows it from
    /// selection; the scheduler uses it for the concurrency cap.
    pub backend: BackendId,
    pub priority: Priority,
    /// Memory the workload needs, as estimate inputs. The
    /// scheduler estimates with the Phase 7 estimator and reserves
    /// on admission.
    pub estimate: EstimateInputs,
    /// Cooperative cancellation, shared with the generation. The
    /// scheduler cancels this token when the caller cancels a
    /// running workload.
    pub cancellation: CancellationToken,
    /// Scheduler-level lease limit for this workload. `None` means
    /// no lease deadline; the Phase 6 request timeout still applies
    /// to the generation itself.
    pub lease_timeout: Option<Duration>,
    /// When the workload was submitted. Tests may move it back to
    /// simulate waiting; the scheduler never sets it.
    pub submitted_at: Instant,
    pub state: WorkloadState,
    /// The error that failed the workload, if any.
    pub last_error: Option<String>,
}

use crate::priority::Priority;

impl Workload {
    pub fn new(
        model: impl Into<String>,
        backend: BackendId,
        priority: Priority,
        estimate: EstimateInputs,
    ) -> Self {
        Self {
            id: WorkloadId(0),
            model: model.into(),
            backend,
            priority,
            estimate,
            cancellation: CancellationToken::new(),
            lease_timeout: None,
            submitted_at: Instant::now(),
            state: WorkloadState::Queued,
            last_error: None,
        }
    }

    /// Set a lease deadline for this workload.
    pub fn with_lease_timeout(mut self, timeout: Duration) -> Self {
        self.lease_timeout = Some(timeout);
        self
    }

    /// RAM the workload is estimated to need, in bytes. An
    /// estimate, not a measurement (Phase 7).
    pub fn estimated_ram_bytes(&self) -> u64 {
        falcon_memory::estimate(&self.estimate).ram_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(bytes: u64) -> EstimateInputs {
        EstimateInputs {
            file_size_bytes: bytes,
            architecture: None,
            quantization: None,
            context_tokens: 0,
            batch_tokens: 0,
            gpu_layers: None,
            gpu_offload_fraction: None,
            kv_bytes_per_token: None,
            cache_type_k: None,
            cache_type_v: None,
            compute_budget_bytes: None,
        }
    }

    #[test]
    fn new_workload_starts_queued_with_normal_priority() {
        let w = Workload::new("a", BackendId::new("cpu"), Priority::Normal, inputs(100));
        assert_eq!(w.id, WorkloadId(0));
        assert_eq!(w.state, WorkloadState::Queued);
        assert!(!w.cancellation.is_cancelled());
        assert!(w.lease_timeout.is_none());
    }

    #[test]
    fn estimated_ram_comes_from_the_phase_7_estimator() {
        let w = Workload::new("a", BackendId::new("cpu"), Priority::Normal, inputs(100));
        // Weights plus the fixed backend overhead.
        assert_eq!(w.estimated_ram_bytes(), 100 + 64 * 1024 * 1024);
    }
}
