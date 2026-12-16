//! Borrow and return: resource leases.
//!
//! A lease is the record that a workload borrowed a model and a
//! memory reservation. It is the only thing that may hold a
//! reservation for a running workload, and returning it (through
//! the scheduler) is the only way to free that reservation. A
//! lease has an optional deadline: past it, the scheduler reaps
//! the lease, frees the reservation, and fails the workload, so a
//! stuck generation cannot hold resources forever. The deadline is
//! a scheduler-level safety bound; the Phase 6 request timeout
//! still governs the generation itself.

use std::collections::BTreeMap;
use std::time::Instant;

use falcon_backends::BackendId;
use falcon_memory::Reservation;

use crate::workload::WorkloadId;

/// An opaque lease id. Issued in admission order, never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(pub u64);

/// One borrowed model + reservation, held by one workload.
#[derive(Debug, Clone)]
pub struct Lease {
    pub id: LeaseId,
    pub workload_id: WorkloadId,
    pub model: String,
    pub backend: BackendId,
    /// Memory reservation held for the workload. Released when the
    /// lease is returned.
    pub reservation: Reservation,
    pub admitted_at: Instant,
    /// Scheduler deadline for this lease, or `None` for no limit.
    pub deadline: Option<Instant>,
}

impl Lease {
    /// True when the lease has a deadline and `now` is past it.
    pub fn is_expired(&self, now: Instant) -> bool {
        self.deadline.is_some_and(|d| now >= d)
    }
}

/// The book of live leases.
#[derive(Debug, Default)]
pub struct LeaseBook {
    leases: BTreeMap<LeaseId, Lease>,
    next_id: u64,
}

impl LeaseBook {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a new lease for an admitted workload.
    pub fn acquire(
        &mut self,
        workload_id: WorkloadId,
        model: &str,
        backend: &BackendId,
        reservation: Reservation,
        admitted_at: Instant,
        lease_timeout: Option<std::time::Duration>,
    ) -> Lease {
        self.next_id += 1;
        let lease = Lease {
            id: LeaseId(self.next_id),
            workload_id,
            model: model.to_string(),
            backend: backend.clone(),
            reservation,
            admitted_at,
            deadline: lease_timeout.map(|t| admitted_at + t),
        };
        self.leases.insert(lease.id, lease.clone());
        lease
    }

    /// Return a lease, freeing its record. Returns it when it was
    /// live; returning an unknown id is a no-op returning `None`.
    pub fn release(&mut self, id: LeaseId) -> Option<Lease> {
        self.leases.remove(&id)
    }

    pub fn get(&self, id: LeaseId) -> Option<&Lease> {
        self.leases.get(&id)
    }

    /// Live leases for one model.
    pub fn count_for_model(&self, model: &str) -> usize {
        self.leases.values().filter(|l| l.model == model).count()
    }

    /// Live leases on one backend.
    pub fn count_for_backend(&self, backend: &BackendId) -> usize {
        self.leases
            .values()
            .filter(|l| &l.backend == backend)
            .count()
    }

    /// Ids of leases past their deadline at `now`.
    pub fn expired(&self, now: Instant) -> Vec<LeaseId> {
        self.leases
            .values()
            .filter(|l| l.is_expired(now))
            .map(|l| l.id)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_memory::{EstimateInputs, MemoryManager, MemorySnapshot};
    use std::time::Duration;

    fn reservation() -> Reservation {
        let manager = MemoryManager::new(falcon_core::config::MemoryConfig::default());
        let snapshot = MemorySnapshot {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_ram_bytes: 6 * 1024 * 1024 * 1024,
            total_vram_bytes: Some(0),
        };
        manager
            .reserve(
                "a",
                &EstimateInputs {
                    file_size_bytes: 1024,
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
                },
                &snapshot,
            )
            .unwrap()
    }

    #[test]
    fn acquire_release_round_trip() {
        let mut book = LeaseBook::new();
        let lease = book.acquire(
            WorkloadId(1),
            "a",
            &BackendId::new("cpu"),
            reservation(),
            Instant::now(),
            None,
        );
        assert_eq!(book.len(), 1);
        assert_eq!(book.count_for_model("a"), 1);
        assert_eq!(book.count_for_backend(&BackendId::new("cpu")), 1);
        assert_eq!(book.release(lease.id).unwrap().workload_id, WorkloadId(1));
        assert!(book.is_empty());
        assert!(book.release(lease.id).is_none());
    }

    #[test]
    fn only_leases_past_their_deadline_expire() {
        let mut book = LeaseBook::new();
        let now = Instant::now();
        let timed = book.acquire(
            WorkloadId(1),
            "a",
            &BackendId::new("cpu"),
            reservation(),
            now,
            Some(Duration::from_secs(1)),
        );
        let open = book.acquire(
            WorkloadId(2),
            "a",
            &BackendId::new("cpu"),
            reservation(),
            now,
            None,
        );
        assert!(book.expired(now).is_empty());
        assert_eq!(book.expired(now + Duration::from_secs(2)), vec![timed.id]);
        assert!(
            !book
                .expired(now + Duration::from_secs(2))
                .contains(&open.id)
        );
    }
}
