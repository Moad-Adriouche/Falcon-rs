//! The waiting queue. Plain FIFO would starve a low-priority
//! workload behind newer high-priority work, so admission order is
//! effective priority (base priority plus aging), with submission
//! order breaking ties. The queue holds Queued workloads only;
//! the scheduler keeps the full record elsewhere.

use std::time::Instant;

use crate::priority::AgingConfig;
use crate::workload::{Workload, WorkloadId};

/// Queued workloads, in submission order.
#[derive(Debug, Default)]
pub struct WorkloadQueue {
    workloads: Vec<Workload>,
}

impl WorkloadQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, workload: Workload) {
        self.workloads.push(workload);
    }

    pub fn len(&self) -> usize {
        self.workloads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workloads.is_empty()
    }

    /// Workload ids in admission order at `now`: highest effective
    /// priority first, earliest submitted first on ties.
    pub fn ordered_ids(&self, now: Instant, aging: &AgingConfig) -> Vec<WorkloadId> {
        let mut order: Vec<&Workload> = self.workloads.iter().collect();
        order.sort_by(|a, b| {
            let level = |w: &Workload| {
                crate::priority::effective_level(
                    w.priority,
                    now.duration_since(w.submitted_at),
                    aging,
                )
            };
            level(b)
                .cmp(&level(a))
                .then_with(|| a.submitted_at.cmp(&b.submitted_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        order.iter().map(|w| w.id).collect()
    }

    /// The next workload to admit, in admission order, without
    /// removing it.
    pub fn peek_next(&self, now: Instant, aging: &AgingConfig) -> Option<&Workload> {
        self.ordered_ids(now, aging)
            .first()
            .and_then(|id| self.get(*id))
    }

    /// Remove and return the next workload to admit.
    pub fn pop_next(&mut self, now: Instant, aging: &AgingConfig) -> Option<Workload> {
        let id = self.ordered_ids(now, aging).into_iter().next()?;
        self.remove(id)
    }

    pub fn get(&self, id: WorkloadId) -> Option<&Workload> {
        self.workloads.iter().find(|w| w.id == id)
    }

    pub fn get_mut(&mut self, id: WorkloadId) -> Option<&mut Workload> {
        self.workloads.iter_mut().find(|w| w.id == id)
    }

    /// Remove a workload by id, returning it when it was queued.
    pub fn remove(&mut self, id: WorkloadId) -> Option<Workload> {
        let pos = self.workloads.iter().position(|w| w.id == id)?;
        Some(self.workloads.remove(pos))
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Workload> {
        self.workloads.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::priority::Priority;
    use falcon_backends::BackendId;
    use falcon_memory::EstimateInputs;
    use std::time::Duration;

    fn workload(name: &str, priority: Priority, submitted_secs_ago: u64) -> Workload {
        let mut w = Workload::new(
            name,
            BackendId::new("cpu"),
            priority,
            EstimateInputs {
                file_size_bytes: 100,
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
        );
        w.id = WorkloadId(match name {
            "low" => 1,
            "high" => 2,
            "old" => 3,
            _ => 4,
        });
        w.submitted_at = Instant::now() - Duration::from_secs(submitted_secs_ago);
        w
    }

    #[test]
    fn higher_priority_pops_first() {
        let mut queue = WorkloadQueue::new();
        queue.push(workload("low", Priority::Low, 0));
        queue.push(workload("high", Priority::High, 0));
        let next = queue
            .pop_next(Instant::now(), &AgingConfig::default())
            .unwrap();
        assert_eq!(next.model, "high");
    }

    #[test]
    fn aging_lifts_an_old_low_priority_workload() {
        let mut queue = WorkloadQueue::new();
        queue.push(workload("high", Priority::High, 0));
        // 30 seconds of waiting lifts Low by 3 levels, to Critical.
        queue.push(workload("old", Priority::Low, 30));
        let next = queue
            .pop_next(Instant::now(), &AgingConfig::default())
            .unwrap();
        assert_eq!(next.model, "old");
    }

    #[test]
    fn ties_break_by_submission_order() {
        let mut queue = WorkloadQueue::new();
        queue.push(workload("low", Priority::Normal, 5));
        queue.push(workload("high", Priority::Normal, 0));
        let next = queue
            .pop_next(Instant::now(), &AgingConfig::default())
            .unwrap();
        assert_eq!(next.model, "low");
    }

    #[test]
    fn remove_returns_none_for_unknown_ids() {
        let mut queue = WorkloadQueue::new();
        assert!(queue.remove(WorkloadId(99)).is_none());
        queue.push(workload("low", Priority::Low, 0));
        assert_eq!(queue.remove(WorkloadId(1)).unwrap().model, "low");
        assert!(queue.is_empty());
    }
}
