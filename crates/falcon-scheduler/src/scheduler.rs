//! The scheduler: which queued workload runs next, and what it
//! borrows while it runs.
//!
//! Admission order is effective priority (base priority plus
//! aging) with no head-of-line blocking across models: a workload
//! whose model is busy does not stop a workload for another model
//! from being admitted. One model runs one generation at a time
//! (policy, D-11), even when a backend claims more concurrency;
//! the per-backend cap is checked too, and an unknown backend is
//! treated as sequential until the caller reports its real limit.
//!
//! Admission reserves memory first (Phase 7). When the budget
//! does not fit, the scheduler does not unload anything itself:
//! it returns the names to evict, the caller unloads them and
//! tells the scheduler (`note_unloaded`), then retries admission.
//! A workload that cannot fit even after evicting
//! everything evictable fails with the memory reason instead of
//! queueing forever.
//!
//! Return procedure: `complete` releases the reservation, updates
//! accounting, and marks the model used again, so the next
//! `admit_next` can admit waiting work and the model is
//! available. Nothing here runs a generation; the engine does
//! that (Phase 9 wires the two together).
//!
//! Lease ownership: `admit_next` admits whichever queued workload
//! wins, so it is only for a dispatcher that owns every queued
//! workload. A caller asking for its own workload must use
//! `admit_specific` (or `submit_and_admit`): it gets its own
//! lease, an eviction request for its own workload, or `None`,
//! and another workload is never admitted, failed, or evicted
//! for on its behalf.
//!
//! Retention: finished workloads (Completed, Failed, Cancelled)
//! are kept only for the most recent 200 finishes, in finish
//! order, so a long-running scheduler does not grow without
//! bound. Queued and Running workloads are never evicted. An
//! evicted workload is forgotten entirely: `workload` and
//! `workload_state` return `None` for it, the same as an unknown
//! id, so callers that need a failure reason must read it soon
//! after the workload finishes. Status counts cover queued and
//! running work only and are unaffected.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use falcon_backends::BackendId;
use falcon_core::{FalconError, Result};
use falcon_memory::{
    EstimateInputs, EvictableModel, EvictionPolicy, EvictionState, MemoryManager, MemorySnapshot,
    ReservationId,
};

use crate::borrow_return::{Lease, LeaseBook, LeaseId};
use crate::priority::AgingConfig;
use crate::queue::WorkloadQueue;
use crate::workload::{Workload, WorkloadId, WorkloadOutcome, WorkloadState};

/// Scheduler policy. All fields are set at construction; the
/// defaults are the plan's policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Generations running at once per model. 1: sequential per
    /// model (the plan's initial policy).
    pub max_running_per_model: u32,
    /// Which loaded models to evict when memory is short.
    pub eviction_policy: EvictionPolicy,
    /// How waiting ages a workload's priority.
    pub aging: AgingConfig,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running_per_model: 1,
            eviction_policy: EvictionPolicy::Lru,
            aging: AgingConfig::default(),
        }
    }
}

/// What an admission call decided.
#[derive(Debug, Clone)]
pub enum Admission {
    /// A workload was admitted; the lease holds its reservation.
    /// With `admit_specific` the lease is always the caller's own
    /// workload; with `admit_next` it is whichever workload won.
    Admitted(Lease),
    /// Nothing could be admitted right now: the queue is empty,
    /// every queued workload is blocked, or one just failed
    /// allocation and was marked Failed. With `admit_specific`
    /// this also means another workload is ahead and could run
    /// first, or the caller's workload is unknown or not queued.
    None,
    /// Admit the head workload after evicting these loaded models.
    /// The caller unloads them, calls `note_unloaded` for each,
    /// then retries admission. A Running model is never in this
    /// list.
    Evict(Vec<String>),
}

/// A loaded model the scheduler knows about, for eviction.
#[derive(Debug, Clone)]
struct LoadedModel {
    ram_bytes: u64,
    vram_bytes: u64,
    reservation: Option<ReservationId>,
    last_used: Option<Instant>,
}

/// A point-in-time view of the scheduler, for status and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStatus {
    pub queued: usize,
    pub running: usize,
    pub reserved_ram_bytes: u64,
    pub reservation_count: usize,
    pub models_loaded: usize,
}

/// Finished workloads kept for state and failure-reason reads.
/// Older finishes are forgotten; queued and running workloads do
/// not count against this and are never evicted.
const MAX_TERMINAL_RETAINED: usize = 200;

/// Coordinates workloads against models, backends, and memory.
pub struct Scheduler {
    memory: MemoryManager,
    snapshot: MemorySnapshot,
    config: SchedulerConfig,
    queue: WorkloadQueue,
    leases: LeaseBook,
    /// Submitted workloads by id, with current state: every queued
    /// and running workload, plus the most recent finishes.
    workloads: BTreeMap<WorkloadId, Workload>,
    /// Finished workload ids in finish order, oldest first. The
    /// front is evicted once more than MAX_TERMINAL_RETAINED
    /// finishes are retained.
    terminal_order: VecDeque<WorkloadId>,
    /// Models the scheduler has reserved for, for eviction.
    loaded: BTreeMap<String, LoadedModel>,
    /// Reported concurrency per backend. Unset backends default
    /// to 1 (sequential) until the caller reports the real limit.
    backend_limits: BTreeMap<BackendId, u32>,
    next_workload_id: u64,
}

impl Scheduler {
    pub fn new(memory: MemoryManager, snapshot: MemorySnapshot) -> Self {
        Self::with_config(memory, snapshot, SchedulerConfig::default())
    }

    pub fn with_config(
        memory: MemoryManager,
        snapshot: MemorySnapshot,
        config: SchedulerConfig,
    ) -> Self {
        Self {
            memory,
            snapshot,
            config,
            queue: WorkloadQueue::new(),
            leases: LeaseBook::new(),
            workloads: BTreeMap::new(),
            terminal_order: VecDeque::new(),
            loaded: BTreeMap::new(),
            backend_limits: BTreeMap::new(),
            next_workload_id: 0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Refresh the memory snapshot admission checks against.
    pub fn set_snapshot(&mut self, snapshot: MemorySnapshot) {
        self.snapshot = snapshot;
    }

    /// Report a backend's real concurrency. 0 admits nothing on
    /// that backend.
    pub fn set_backend_limit(&mut self, backend: BackendId, max_concurrent: u32) {
        self.backend_limits.insert(backend, max_concurrent);
    }

    /// Concurrency cap for a backend: the reported limit, or 1
    /// when the backend has not reported one.
    pub fn backend_limit(&self, backend: &BackendId) -> u32 {
        self.backend_limits.get(backend).copied().unwrap_or(1)
    }

    /// Submit a workload. Returns its id; the workload is Queued.
    pub fn submit(&mut self, mut workload: Workload) -> WorkloadId {
        self.next_workload_id += 1;
        workload.id = WorkloadId(self.next_workload_id);
        workload.state = WorkloadState::Queued;
        let id = workload.id;
        self.queue.push(workload.clone());
        self.workloads.insert(id, workload);
        id
    }

    /// Current state, or `None` for an unknown id or a finished
    /// workload evicted past the retention bound.
    pub fn workload_state(&self, id: WorkloadId) -> Option<WorkloadState> {
        self.workloads.get(&id).map(|w| w.state)
    }

    /// The workload record, or `None` for an unknown id or a
    /// finished workload evicted past the retention bound.
    pub fn workload(&self, id: WorkloadId) -> Option<&Workload> {
        self.workloads.get(&id)
    }

    /// Cancel a workload. Queued work is removed and marked
    /// Cancelled. Running work has its cancellation token
    /// cancelled; it stays Running until `complete` is called with
    /// `Cancelled`. Returns false when the workload is already
    /// finished or unknown.
    pub fn cancel(&mut self, id: WorkloadId) -> bool {
        if self.queue.remove(id).is_some() {
            self.set_state(id, WorkloadState::Cancelled, None);
            return true;
        }
        match self.workloads.get(&id) {
            Some(w) if w.state == WorkloadState::Running => {
                w.cancellation.cancel();
                true
            }
            _ => false,
        }
    }

    /// Admit the next workload, if any can run now.
    ///
    /// Dispatcher only: the returned lease belongs to whichever
    /// queued workload wins admission, which may not be the
    /// caller's. A caller asking for its own workload must use
    /// `admit_specific` instead, so it can never be handed
    /// another request's lease.
    pub fn admit_next(&mut self) -> Admission {
        self.admit_next_at(Instant::now())
    }

    /// Admit the next workload, ordering by effective priority at
    /// `now`. Tests pass a fixed time to control aging. Same
    /// dispatcher-only warning as `admit_next`.
    pub fn admit_next_at(&mut self, now: Instant) -> Admission {
        self.admit_at(now, None)
    }

    /// Admit one specific workload, if it can run now.
    ///
    /// The caller gets its own lease, an eviction request for its
    /// own workload, or `None` (wait or refuse). Another queued
    /// workload is never admitted, failed, or evicted for by this
    /// call, so the lease can never belong to another request.
    ///
    /// Priority still decides: if another workload ranks ahead in
    /// effective priority and passes the model and backend caps,
    /// this returns `None` and touches nothing, even when that
    /// workload would then need an eviction or fail on memory.
    /// Its owner drives that outcome by calling `admit_specific`
    /// for itself. Workloads ahead that are blocked by a busy
    /// model or backend do not block this one. An unknown or
    /// no-longer-queued id also returns `None`.
    pub fn admit_specific(&mut self, id: WorkloadId) -> Admission {
        self.admit_specific_at(id, Instant::now())
    }

    /// Admit one specific workload, ordering by effective
    /// priority at `now`. Tests pass a fixed time to control
    /// aging. Same ownership rules as `admit_specific`.
    pub fn admit_specific_at(&mut self, id: WorkloadId, now: Instant) -> Admission {
        self.admit_at(now, Some(id))
    }

    /// Submit a workload and try to admit that same workload.
    /// Returns its id and the decision; an admitted lease always
    /// belongs to the returned id. This is the per-request entry
    /// point: submit and admission cannot be split by another
    /// caller's workload. Reaping expired leases first, when
    /// wanted, stays with the caller, as with `admit_next`.
    pub fn submit_and_admit(&mut self, workload: Workload) -> (WorkloadId, Admission) {
        let id = self.submit(workload);
        let decision = self.admit_specific(id);
        (id, decision)
    }

    /// Shared admission core. `only` restricts admission to one
    /// workload: the first queued workload that passes the model
    /// and backend caps decides the outcome, and when that is not
    /// `only`, the call refuses without touching anything.
    fn admit_at(&mut self, now: Instant, only: Option<WorkloadId>) -> Admission {
        let aging = self.config.aging;
        for id in self.queue.ordered_ids(now, &aging) {
            let Some(candidate) = self.queue.get(id).cloned() else {
                continue;
            };
            if self.running_for_model(&candidate.model) >= self.config.max_running_per_model {
                continue;
            }
            if self.running_for_backend(&candidate.backend)
                >= self.backend_limit(&candidate.backend)
            {
                continue;
            }
            if let Some(only) = only {
                if id != only {
                    // Another workload would win admission. Refuse
                    // rather than hand its lease (or its eviction
                    // or memory failure) to this caller.
                    return Admission::None;
                }
            }
            // A workload on a model that is already loaded reuses
            // the loaded reservation: only the estimate above what
            // is already held is reserved, so the weights are not
            // counted twice. A workload on an unloaded model
            // credits nothing and reserves the full estimate.
            let (credit_ram, credit_vram) = self
                .loaded
                .get(&candidate.model)
                .map(|m| (m.ram_bytes, m.vram_bytes))
                .unwrap_or((0, 0));
            let estimate = falcon_memory::estimate(&candidate.estimate);
            let needed = estimate.ram_bytes.saturating_sub(credit_ram);
            match self.memory.reserve_with_credit(
                &candidate.model,
                &candidate.estimate,
                &self.snapshot,
                credit_ram,
                credit_vram,
            ) {
                Ok(reservation) => {
                    let workload = self.queue.remove(id).unwrap();
                    let lease = self.leases.acquire(
                        workload.id,
                        &workload.model,
                        &workload.backend,
                        reservation,
                        now,
                        workload.lease_timeout,
                    );
                    self.set_state(id, WorkloadState::Running, None);
                    return Admission::Admitted(lease);
                }
                Err(e) => {
                    if !matches!(e, FalconError::Memory(_)) {
                        self.fail_queued(id, &e.to_string());
                        return Admission::None;
                    }
                    let free = self.free_ram_bytes();
                    let shortfall = needed.saturating_sub(free);
                    let names = self.eviction_for(shortfall);
                    if !names.is_empty() {
                        let freed: u64 = names
                            .iter()
                            .filter_map(|n| self.loaded.get(n).map(|m| m.ram_bytes))
                            .sum();
                        if freed + free >= needed {
                            return Admission::Evict(names);
                        }
                    }
                    // It cannot fit even after evicting everything
                    // evictable: fail it with the memory reason
                    // instead of queueing it forever.
                    self.fail_queued(id, &e.to_string());
                    return Admission::None;
                }
            }
        }
        Admission::None
    }

    /// Return a lease: release its reservation, update accounting,
    /// and mark the model used again. This is the return
    /// procedure; the caller then calls `admit_next` to admit
    /// waiting work. Returns the workload id, or `None` for an
    /// unknown lease.
    pub fn complete(&mut self, lease_id: LeaseId, outcome: WorkloadOutcome) -> Option<WorkloadId> {
        let lease = self.leases.release(lease_id)?;
        self.memory.release(lease.reservation.id);
        let workload_id = lease.workload_id;
        let (state, error) = match outcome {
            WorkloadOutcome::Completed => (WorkloadState::Completed, None),
            WorkloadOutcome::Failed(reason) => (WorkloadState::Failed, Some(reason)),
            WorkloadOutcome::Cancelled => (WorkloadState::Cancelled, None),
        };
        self.set_state(workload_id, state, error);
        self.mark_model_used(&lease.model, Instant::now());
        Some(workload_id)
    }

    /// Reap leases past their deadline: release the reservation
    /// and fail the workload with "lease expired". Returns the
    /// failed workload ids.
    pub fn reap_expired(&mut self, now: Instant) -> Vec<WorkloadId> {
        let expired = self.leases.expired(now);
        let mut failed = Vec::new();
        for id in expired {
            if let Some(workload_id) =
                self.complete(id, WorkloadOutcome::Failed("lease expired".to_string()))
            {
                failed.push(workload_id);
            }
        }
        failed
    }

    /// Cancel every running workload's token, so its generation
    /// stops at the next token check. The workloads stay Running
    /// until their leases are returned through `complete`, which
    /// releases the reservations; cancelling alone never frees
    /// anything. Used on server shutdown, so a stuck generation
    /// cannot hold the shutdown (and its lease) forever. Returns
    /// the cancelled workload ids.
    pub fn cancel_all_running(&mut self) -> Vec<WorkloadId> {
        let running: Vec<WorkloadId> = self
            .workloads
            .values()
            .filter(|w| w.state == WorkloadState::Running)
            .map(|w| w.id)
            .collect();
        for id in &running {
            self.cancel(*id);
        }
        running
    }

    /// Record a loaded model and reserve its memory in the
    /// scheduler's book, so admission accounts for it and eviction
    /// can free it. An already-noted model is an error.
    pub fn note_loaded(&mut self, model: &str, estimate: &EstimateInputs) -> Result<()> {
        if self.loaded.contains_key(model) {
            return Err(FalconError::Internal(format!(
                "model '{model}' is already noted as loaded"
            )));
        }
        let reservation = self.memory.reserve(model, estimate, &self.snapshot)?;
        let estimated = falcon_memory::estimate(estimate);
        self.loaded.insert(
            model.to_string(),
            LoadedModel {
                ram_bytes: estimated.ram_bytes,
                vram_bytes: estimated.vram_bytes.unwrap_or(0),
                reservation: Some(reservation.id),
                last_used: None,
            },
        );
        Ok(())
    }

    /// Forget a loaded model and release its reservation. Returns
    /// false when the model was not noted.
    pub fn note_unloaded(&mut self, model: &str) -> bool {
        match self.loaded.remove(model) {
            Some(info) => {
                if let Some(id) = info.reservation {
                    self.memory.release(id);
                }
                true
            }
            None => false,
        }
    }

    /// Mark a model as used at `now`, for LRU eviction order.
    pub fn mark_model_used(&mut self, model: &str, now: Instant) {
        if let Some(info) = self.loaded.get_mut(model) {
            info.last_used = Some(now);
        }
    }

    /// Models to evict to free `bytes_needed`, in eviction order.
    /// A Running model is never returned (Phase 7 policy).
    pub fn eviction_for(&self, bytes_needed: u64) -> Vec<String> {
        let candidates: Vec<EvictableModel> = self
            .loaded
            .iter()
            .map(|(name, info)| {
                let state = if self.running_for_model(name) > 0 {
                    EvictionState::Running
                } else if info.last_used.is_some() {
                    EvictionState::Idle
                } else {
                    EvictionState::Loaded
                };
                EvictableModel {
                    name: name.clone(),
                    state,
                    ram_bytes: info.ram_bytes,
                    last_used: info.last_used,
                }
            })
            .collect();
        falcon_memory::select_for_eviction(
            candidates,
            self.config.eviction_policy,
            bytes_needed,
            &[],
        )
    }

    pub fn status(&self) -> SchedulerStatus {
        SchedulerStatus {
            queued: self.queue.len(),
            running: self.leases.len(),
            reserved_ram_bytes: self.memory.reserved_ram(),
            reservation_count: self.memory.reservation_count(),
            models_loaded: self.loaded.len(),
        }
    }

    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    pub fn running_len(&self) -> usize {
        self.leases.len()
    }

    pub fn reserved_ram(&self) -> u64 {
        self.memory.reserved_ram()
    }

    fn running_for_model(&self, model: &str) -> u32 {
        self.leases.count_for_model(model) as u32
    }

    fn running_for_backend(&self, backend: &BackendId) -> u32 {
        self.leases.count_for_backend(backend) as u32
    }

    fn free_ram_bytes(&self) -> u64 {
        let usable = self.memory.ram_budget(&self.snapshot).usable_bytes;
        usable.saturating_sub(self.memory.reserved_ram())
    }

    fn set_state(&mut self, id: WorkloadId, state: WorkloadState, error: Option<String>) {
        let finished = matches!(
            state,
            WorkloadState::Completed | WorkloadState::Failed | WorkloadState::Cancelled
        );
        if let Some(workload) = self.workloads.get_mut(&id) {
            let was_finished = matches!(
                workload.state,
                WorkloadState::Completed | WorkloadState::Failed | WorkloadState::Cancelled
            );
            workload.state = state;
            workload.last_error = error;
            if finished && !was_finished {
                self.terminal_order.push_back(id);
            }
        }
        if finished {
            self.evict_old_terminal();
        }
    }

    /// Forget the oldest finishes beyond the retention bound.
    /// Only ids in `terminal_order` are removed, and an id enters
    /// that queue only by finishing, so queued and running
    /// workloads can never be evicted here.
    fn evict_old_terminal(&mut self) {
        while self.terminal_order.len() > MAX_TERMINAL_RETAINED {
            if let Some(oldest) = self.terminal_order.pop_front() {
                self.workloads.remove(&oldest);
            }
        }
    }

    fn fail_queued(&mut self, id: WorkloadId, reason: &str) {
        self.queue.remove(id);
        self.set_state(id, WorkloadState::Failed, Some(reason.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::priority::Priority;
    use falcon_core::config::MemoryConfig;
    use falcon_memory::MemorySnapshot;
    use std::time::Duration;

    fn snapshot() -> MemorySnapshot {
        MemorySnapshot {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_ram_bytes: 6 * 1024 * 1024 * 1024,
            total_vram_bytes: Some(0),
        }
    }

    fn scheduler() -> Scheduler {
        Scheduler::new(MemoryManager::new(MemoryConfig::default()), snapshot())
    }

    fn scheduler_with_cap(cap_bytes: u64) -> Scheduler {
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(cap_bytes);
        Scheduler::new(MemoryManager::new(config), snapshot())
    }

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

    fn workload(model: &str, priority: Priority, bytes: u64) -> Workload {
        Workload::new(model, BackendId::new("cpu"), priority, inputs(bytes))
    }

    fn workload_on(model: &str, backend: &str, priority: Priority, bytes: u64) -> Workload {
        Workload::new(model, BackendId::new(backend), priority, inputs(bytes))
    }

    fn now() -> Instant {
        Instant::now()
    }

    #[test]
    fn submit_and_admit_one_workload() {
        let mut s = scheduler();
        let id = s.submit(workload("a", Priority::Normal, 1024));
        assert_eq!(s.workload_state(id), Some(WorkloadState::Queued));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.model, "a");
        assert_eq!(s.workload_state(id), Some(WorkloadState::Running));
        assert_eq!(s.running_len(), 1);
        assert!(s.reserved_ram() > 0);
        let done = s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        assert_eq!(done, id);
        assert_eq!(s.workload_state(id), Some(WorkloadState::Completed));
        assert_eq!(s.running_len(), 0);
        assert_eq!(s.reserved_ram(), 0);
        assert!(matches!(s.admit_next_at(now()), Admission::None));
    }

    #[test]
    fn second_workload_for_the_same_model_waits() {
        let mut s = scheduler();
        let first = s.submit(workload("a", Priority::Normal, 1024));
        let second = s.submit(workload("a", Priority::Normal, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, first);
        // Sequential per model: the second workload cannot run yet.
        assert!(matches!(s.admit_next_at(now()), Admission::None));
        assert_eq!(s.workload_state(second), Some(WorkloadState::Queued));
        s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, second);
    }

    #[test]
    fn workloads_for_different_models_admit_together() {
        let mut s = scheduler();
        // Different backends, so the per-backend cap (1 by
        // default) does not block either one; the point is that a
        // busy model does not block a workload for another model.
        let a = s.submit(workload_on("a", "cpu", Priority::Normal, 1024));
        let b = s.submit(workload_on("b", "gpu", Priority::Normal, 1024));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        assert_eq!(s.workload_state(a), Some(WorkloadState::Running));
        assert_eq!(s.workload_state(b), Some(WorkloadState::Running));
    }

    #[test]
    fn backend_limit_is_respected_even_for_different_models() {
        let mut s = scheduler();
        s.set_backend_limit(BackendId::new("cpu"), 1);
        s.submit(workload("a", Priority::Normal, 1024));
        s.submit(workload("b", Priority::Normal, 1024));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        // One running on the backend: the second waits, even
        // though its model is free.
        assert!(matches!(s.admit_next_at(now()), Admission::None));
    }

    #[test]
    fn unknown_backend_defaults_to_sequential() {
        let mut s = scheduler();
        assert_eq!(s.backend_limit(&BackendId::new("gpu")), 1);
        s.set_backend_limit(BackendId::new("gpu"), 4);
        assert_eq!(s.backend_limit(&BackendId::new("gpu")), 4);
    }

    #[test]
    fn priority_beats_submission_order() {
        let mut s = scheduler();
        let low = s.submit(workload("a", Priority::Low, 1024));
        let high = s.submit(workload("b", Priority::High, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, high);
        assert_eq!(s.workload_state(low), Some(WorkloadState::Queued));
    }

    #[test]
    fn memory_contention_fails_a_workload_that_cannot_fit() {
        // 1 GiB cap; each workload estimates about 364 MiB. The
        // caller reports the backend can run 3 at once, so memory
        // is the binding constraint, not the backend cap.
        let mut s = scheduler_with_cap(1 * 1024 * 1024 * 1024);
        s.set_backend_limit(BackendId::new("cpu"), 3);
        let first = s.submit(workload("a", Priority::Normal, 300 * 1024 * 1024));
        let second = s.submit(workload("b", Priority::Normal, 300 * 1024 * 1024));
        let third = s.submit(workload("c", Priority::Normal, 300 * 1024 * 1024));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        // Two fit; the third does not, and nothing can be evicted.
        // It fails fast with the memory reason rather than
        // waiting for a lease to return.
        let _ = third;
        let _ = first;
        let _ = second;
        assert!(matches!(s.admit_next_at(now()), Admission::None));
        assert_eq!(s.workload_state(third), Some(WorkloadState::Failed));
        // The failed workload carries the memory reason.
        assert!(
            s.workload(third)
                .unwrap()
                .last_error
                .as_deref()
                .unwrap()
                .contains("insufficient memory")
        );
    }

    #[test]
    fn eviction_frees_room_for_a_waiting_workload() {
        // 1 GiB cap. A loaded model holds about 364 MiB; a new
        // workload needs about 750 MiB, which does not fit until
        // the loaded model is evicted.
        let mut s = scheduler_with_cap(1 * 1024 * 1024 * 1024);
        s.note_loaded("old", &inputs(300 * 1024 * 1024)).unwrap();
        let id = s.submit(workload("new", Priority::Normal, 600 * 1024 * 1024));
        let names = match s.admit_next_at(now()) {
            Admission::Evict(names) => names,
            other => panic!("expected Evict, got {other:?}"),
        };
        assert_eq!(names, vec!["old".to_string()]);
        assert_eq!(s.workload_state(id), Some(WorkloadState::Queued));
        // The caller unloads and tells the scheduler.
        assert!(s.note_unloaded("old"));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, id);
    }

    #[test]
    fn eviction_never_names_a_running_model() {
        let mut s = scheduler_with_cap(1 * 1024 * 1024 * 1024);
        s.note_loaded("busy", &inputs(300 * 1024 * 1024)).unwrap();
        s.note_loaded("idle", &inputs(300 * 1024 * 1024)).unwrap();
        // Start a generation on "busy": it is Running now.
        let busy_id = s.submit(workload("busy", Priority::Normal, 1024));
        assert!(matches!(s.admit_next_at(now()), Admission::Admitted(_)));
        let _ = busy_id;
        let names = s.eviction_for(100 * 1024 * 1024);
        assert_eq!(names, vec!["idle".to_string()]);
    }

    #[test]
    fn cancel_queued_workload_removes_it() {
        let mut s = scheduler();
        let id = s.submit(workload("a", Priority::Low, 1024));
        assert!(s.cancel(id));
        assert_eq!(s.workload_state(id), Some(WorkloadState::Cancelled));
        assert!(matches!(s.admit_next_at(now()), Admission::None));
        // Cancelling again, or an unknown id, is false.
        assert!(!s.cancel(id));
        assert!(!s.cancel(WorkloadId(99)));
    }

    #[test]
    fn cancel_running_workload_cancels_its_token() {
        let mut s = scheduler();
        let id = s.submit(workload("a", Priority::Normal, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert!(s.cancel(id));
        assert!(s.workload(id).unwrap().cancellation.is_cancelled());
        assert_eq!(s.workload_state(id), Some(WorkloadState::Running));
        // The generation ends cancelled; the lease is returned.
        s.complete(lease.id, WorkloadOutcome::Cancelled).unwrap();
        assert_eq!(s.workload_state(id), Some(WorkloadState::Cancelled));
        assert_eq!(s.reserved_ram(), 0);
    }

    #[test]
    fn expired_lease_is_reaped_and_frees_its_reservation() {
        let mut s = scheduler();
        let id = s.submit(
            workload("a", Priority::Normal, 1024).with_lease_timeout(Duration::from_secs(1)),
        );
        let start = now();
        assert!(matches!(s.admit_next_at(start), Admission::Admitted(_)));
        assert!(s.reap_expired(start).is_empty());
        let failed = s.reap_expired(start + Duration::from_secs(2));
        assert_eq!(failed, vec![id]);
        assert_eq!(s.workload_state(id), Some(WorkloadState::Failed));
        assert!(
            s.workload(id)
                .unwrap()
                .last_error
                .as_deref()
                .unwrap()
                .contains("lease expired")
        );
        assert_eq!(s.reserved_ram(), 0);
        assert_eq!(s.running_len(), 0);
    }

    #[test]
    fn cancel_all_running_cancels_tokens_but_keeps_leases_until_complete() {
        let mut s = scheduler();
        let first = s.submit(workload("a", Priority::Normal, 1024));
        let second = s.submit(workload("b", Priority::Normal, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, first);
        // The second workload is still queued: only the running
        // one is cancelled.
        let cancelled = s.cancel_all_running();
        assert_eq!(cancelled, vec![first]);
        assert!(s.workload(first).unwrap().cancellation.is_cancelled());
        assert!(!s.workload(second).unwrap().cancellation.is_cancelled());
        // Cancelling alone frees nothing: the lease is returned
        // only when the generation ends and `complete` runs.
        assert_eq!(s.running_len(), 1);
        assert!(s.reserved_ram() > 0);
        s.complete(lease.id, WorkloadOutcome::Cancelled).unwrap();
        assert_eq!(s.workload_state(first), Some(WorkloadState::Cancelled));
        assert_eq!(s.reserved_ram(), 0);
        assert_eq!(s.running_len(), 0);
        // Nothing running any more: a second call is a no-op.
        assert!(s.cancel_all_running().is_empty());
    }

    #[test]
    fn completing_with_failure_keeps_the_reason() {
        let mut s = scheduler();
        let id = s.submit(workload("a", Priority::Normal, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        s.complete(
            lease.id,
            WorkloadOutcome::Failed("backend died".to_string()),
        )
        .unwrap();
        assert_eq!(s.workload_state(id), Some(WorkloadState::Failed));
        assert_eq!(
            s.workload(id).unwrap().last_error.as_deref(),
            Some("backend died")
        );
    }

    #[test]
    fn aging_admits_a_starved_workload_before_new_high_priority_work() {
        let mut s = scheduler();
        // The low-priority workload has waited 70 seconds: past
        // the 60 second floor, so it is Critical now.
        let mut old = workload("old", Priority::Low, 1024);
        old.submitted_at = now() - Duration::from_secs(70);
        let old_id = s.submit(old);
        let _new_id = s.submit(workload("new", Priority::High, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, old_id);
    }

    #[test]
    fn unload_under_contention_does_not_touch_a_running_model() {
        let mut s = scheduler_with_cap(2 * 1024 * 1024 * 1024);
        s.note_loaded("idle", &inputs(300 * 1024 * 1024)).unwrap();
        let id = s.submit(workload("idle", Priority::Normal, 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        // "idle" is Running: eviction must not name it.
        assert!(s.eviction_for(100 * 1024 * 1024).is_empty());
        s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        assert_eq!(s.workload_state(id), Some(WorkloadState::Completed));
        // Now idle again, eviction may name it.
        assert_eq!(s.eviction_for(100 * 1024 * 1024), vec!["idle".to_string()]);
        assert!(s.note_unloaded("idle"));
    }

    #[test]
    fn loaded_model_plus_running_generation_reserves_once() {
        // 2 GiB cap. A loaded 300 MiB model estimates 364 MiB
        // (weights + overhead, context 0 in this test); a workload
        // on it with the same estimate used to reserve another
        // 364 MiB. Now the workload credits the loaded reservation,
        // so the total stays at 364 MiB.
        let mut s = scheduler_with_cap(2 * 1024 * 1024 * 1024);
        s.note_loaded("a", &inputs(300 * 1024 * 1024)).unwrap();
        assert_eq!(s.reserved_ram(), 364 * 1024 * 1024);
        let id = s.submit(workload("a", Priority::Normal, 300 * 1024 * 1024));
        let lease = match s.admit_next_at(now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, id);
        assert_eq!(s.reserved_ram(), 364 * 1024 * 1024);
        assert_eq!(s.status().reservation_count, 2);
        s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        // The workload reservation is gone; the loaded one remains.
        assert_eq!(s.reserved_ram(), 364 * 1024 * 1024);
        assert!(s.note_unloaded("a"));
        assert_eq!(s.reserved_ram(), 0);
    }

    #[test]
    fn workload_on_a_loaded_model_still_fails_when_it_truly_does_not_fit() {
        // 500 MiB cap, loaded 300 MiB model (364 MiB held). A
        // workload on the same model with a 900 MiB file estimates
        // 964 MiB, 600 MiB above what is held; only 136 MiB is
        // free, and evicting the loaded model itself cannot cover
        // the gap, so the workload fails with the memory reason.
        let mut s = scheduler_with_cap(500 * 1024 * 1024);
        s.note_loaded("a", &inputs(300 * 1024 * 1024)).unwrap();
        let id = s.submit(workload("a", Priority::Normal, 900 * 1024 * 1024));
        assert!(matches!(s.admit_next_at(now()), Admission::None));
        assert_eq!(s.workload_state(id), Some(WorkloadState::Failed));
        assert!(
            s.workload(id)
                .unwrap()
                .last_error
                .as_deref()
                .unwrap()
                .contains("insufficient memory")
        );
        // The loaded reservation is untouched by the failure.
        assert_eq!(s.reserved_ram(), 364 * 1024 * 1024);
    }

    #[test]
    fn note_loaded_twice_is_an_error_and_unload_releases() {
        let mut s = scheduler();
        s.note_loaded("a", &inputs(1024)).unwrap();
        assert!(s.note_loaded("a", &inputs(1024)).is_err());
        assert!(s.reserved_ram() > 0);
        assert!(s.note_unloaded("a"));
        assert_eq!(s.reserved_ram(), 0);
        assert!(!s.note_unloaded("a"));
    }

    #[test]
    fn admit_specific_never_hands_out_another_workloads_lease() {
        let mut s = scheduler();
        // Two requests for the same model. The first is still
        // queued, as it is while its caller evicts or cancels:
        // admit_next would hand its lease to the second caller.
        let first = s.submit(workload("a", Priority::Normal, 1024));
        let second = s.submit(workload("a", Priority::Normal, 1024));
        assert!(matches!(
            s.admit_specific_at(second, now()),
            Admission::None
        ));
        // Nothing was admitted or reserved on the second call.
        assert_eq!(s.workload_state(first), Some(WorkloadState::Queued));
        assert_eq!(s.workload_state(second), Some(WorkloadState::Queued));
        assert_eq!(s.running_len(), 0);
        assert_eq!(s.reserved_ram(), 0);
        // The owner gets its own lease.
        let lease = match s.admit_specific_at(first, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, first);
        // While the model is busy the second caller is refused,
        // then admitted with its own lease once the model frees.
        assert!(matches!(
            s.admit_specific_at(second, now()),
            Admission::None
        ));
        s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        let lease = match s.admit_specific_at(second, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, second);
    }

    #[test]
    fn admit_specific_keeps_priority_without_stealing() {
        let mut s = scheduler();
        let low = s.submit(workload("a", Priority::Low, 1024));
        let high = s.submit(workload("b", Priority::High, 1024));
        // Low submitted first, but high ranks ahead: low is
        // refused instead of jumping the queue, and high is not
        // admitted by low's call.
        assert!(matches!(s.admit_specific_at(low, now()), Admission::None));
        assert_eq!(s.workload_state(low), Some(WorkloadState::Queued));
        assert_eq!(s.workload_state(high), Some(WorkloadState::Queued));
        let lease = match s.admit_specific_at(high, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, high);
    }

    #[test]
    fn admit_specific_is_not_blocked_by_a_busy_model_ahead_of_it() {
        let mut s = scheduler();
        let running = s.submit(workload_on("a", "cpu", Priority::Normal, 1024));
        assert!(matches!(
            s.admit_specific_at(running, now()),
            Admission::Admitted(_)
        ));
        // Queued behind a busy model, then a workload for a free
        // model and backend: no head-of-line blocking, and the
        // blocked workload stays queued for its owner.
        let blocked = s.submit(workload_on("a", "cpu", Priority::Normal, 1024));
        let free = s.submit(workload_on("b", "gpu", Priority::Normal, 1024));
        let lease = match s.admit_specific_at(free, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, free);
        assert_eq!(s.workload_state(blocked), Some(WorkloadState::Queued));
    }

    #[test]
    fn admit_specific_never_evicts_or_fails_for_another_workload() {
        // 1 GiB cap, a loaded model holds about 364 MiB. The
        // first workload needs an eviction; the second caller
        // must not be handed that eviction decision.
        let mut s = scheduler_with_cap(1 * 1024 * 1024 * 1024);
        s.note_loaded("old", &inputs(300 * 1024 * 1024)).unwrap();
        let first = s.submit(workload("new", Priority::Normal, 600 * 1024 * 1024));
        let second = s.submit(workload("other", Priority::Normal, 1024));
        assert!(matches!(
            s.admit_specific_at(second, now()),
            Admission::None
        ));
        assert_eq!(s.workload_state(first), Some(WorkloadState::Queued));
        assert_eq!(s.workload_state(second), Some(WorkloadState::Queued));
        // The owner gets the eviction decision for its workload.
        let names = match s.admit_specific_at(first, now()) {
            Admission::Evict(names) => names,
            other => panic!("expected Evict, got {other:?}"),
        };
        assert_eq!(names, vec!["old".to_string()]);
    }

    #[test]
    fn admit_specific_memory_failure_only_fails_the_owner() {
        // 1 GiB cap. The first workload can never fit; the second
        // caller must not fail it or jump ahead of it. The owner
        // still fails fast, then the second workload runs.
        let mut s = scheduler_with_cap(1 * 1024 * 1024 * 1024);
        let first = s.submit(workload("huge", Priority::Normal, 2 * 1024 * 1024 * 1024));
        let second = s.submit(workload("small", Priority::Normal, 1024));
        assert!(matches!(
            s.admit_specific_at(second, now()),
            Admission::None
        ));
        assert_eq!(s.workload_state(first), Some(WorkloadState::Queued));
        assert!(s.workload(first).unwrap().last_error.is_none());
        assert!(matches!(s.admit_specific_at(first, now()), Admission::None));
        assert_eq!(s.workload_state(first), Some(WorkloadState::Failed));
        let lease = match s.admit_specific_at(second, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, second);
    }

    #[test]
    fn admit_specific_unknown_or_finished_id_admits_nothing() {
        let mut s = scheduler();
        let queued = s.submit(workload("a", Priority::Normal, 1024));
        assert!(matches!(
            s.admit_specific_at(WorkloadId(99), now()),
            Admission::None
        ));
        assert_eq!(s.workload_state(queued), Some(WorkloadState::Queued));
        assert_eq!(s.running_len(), 0);
        let lease = match s.admit_specific_at(queued, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        // Already finished: refused, not re-admitted.
        assert!(matches!(
            s.admit_specific_at(queued, now()),
            Admission::None
        ));
        assert_eq!(s.running_len(), 0);
    }

    #[test]
    fn submit_and_admit_only_admits_the_submitted_workload() {
        let mut s = scheduler();
        let first = s.submit(workload("a", Priority::Normal, 1024));
        // A competing request submitted while the first is queued
        // is refused, never handed the first workload's lease.
        let (second, decision) = s.submit_and_admit(workload("a", Priority::Normal, 1024));
        assert!(matches!(decision, Admission::None));
        assert_eq!(s.workload_state(first), Some(WorkloadState::Queued));
        assert_eq!(s.workload_state(second), Some(WorkloadState::Queued));
        assert_eq!(s.running_len(), 0);
        // On an empty queue the submitted workload is admitted
        // with a lease that names its own id.
        let mut s = scheduler();
        let (id, decision) = s.submit_and_admit(workload("a", Priority::Normal, 1024));
        let lease = match decision {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, id);
    }

    #[test]
    fn finished_workloads_are_evicted_past_the_retention_bound() {
        let mut s = scheduler();
        let total = MAX_TERMINAL_RETAINED + 50;
        let mut ids = Vec::new();
        for i in 0..total {
            // Mix the three terminal states: all count the same.
            if i % 3 == 2 {
                let id = s.submit(workload("a", Priority::Normal, 1024));
                assert!(s.cancel(id));
                ids.push(id);
                continue;
            }
            let (id, decision) = s.submit_and_admit(workload("a", Priority::Normal, 1024));
            let lease = match decision {
                Admission::Admitted(lease) => lease,
                other => panic!("expected Admitted, got {other:?}"),
            };
            let outcome = if i % 3 == 1 {
                WorkloadOutcome::Failed("boom".to_string())
            } else {
                WorkloadOutcome::Completed
            };
            s.complete(lease.id, outcome).unwrap();
            ids.push(id);
        }
        // The oldest 50 finishes are forgotten, the newest 200 stay.
        for id in &ids[..50] {
            assert_eq!(s.workload_state(*id), None);
            assert!(s.workload(*id).is_none());
        }
        for id in &ids[50..] {
            assert!(matches!(
                s.workload_state(*id),
                Some(WorkloadState::Completed | WorkloadState::Failed | WorkloadState::Cancelled)
            ));
        }
        assert_eq!(s.workloads.len(), MAX_TERMINAL_RETAINED);
        // Status never counted finishes and still works.
        assert_eq!(s.status().queued, 0);
        assert_eq!(s.status().running, 0);
        // A just-finished failure reason is still readable.
        let (id, decision) = s.submit_and_admit(workload("a", Priority::Normal, 1024));
        let lease = match decision {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        s.complete(lease.id, WorkloadOutcome::Failed("late".to_string()))
            .unwrap();
        assert_eq!(s.workload(id).unwrap().last_error.as_deref(), Some("late"));
        assert_eq!(s.workloads.len(), MAX_TERMINAL_RETAINED);
    }

    #[test]
    fn retention_never_evicts_queued_or_running_workloads() {
        let mut s = scheduler();
        s.set_backend_limit(BackendId::new("cpu"), 4);
        // One running and one queued behind its busy model. Both
        // are older than every finish below.
        let running = s.submit(workload("busy", Priority::Normal, 1024));
        let running_lease = match s.admit_specific_at(running, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        let queued = s.submit(workload("busy", Priority::Normal, 1024));
        for i in 0..MAX_TERMINAL_RETAINED + 25 {
            let model = format!("m{i}");
            let (id, decision) = s.submit_and_admit(workload(&model, Priority::Normal, 1024));
            let lease = match decision {
                Admission::Admitted(lease) => lease,
                other => panic!("expected Admitted for {id:?}, got {other:?}"),
            };
            s.complete(lease.id, WorkloadOutcome::Completed).unwrap();
        }
        assert_eq!(s.workload_state(running), Some(WorkloadState::Running));
        assert_eq!(s.workload_state(queued), Some(WorkloadState::Queued));
        assert_eq!(s.status().running, 1);
        assert_eq!(s.status().queued, 1);
        // Retained finishes plus the two active workloads.
        assert_eq!(s.workloads.len(), MAX_TERMINAL_RETAINED + 2);
        // The queued workload still runs once the model frees.
        s.complete(running_lease.id, WorkloadOutcome::Completed)
            .unwrap();
        let lease = match s.admit_specific_at(queued, now()) {
            Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(lease.workload_id, queued);
    }
}
