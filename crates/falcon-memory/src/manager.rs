//! `MemoryManager`: the single place a load asks "does this fit?"
//! and records the answer. It owns the reservation book and the
//! configured budgets; the caller supplies a fresh snapshot per
//! load. Phase 8 will use the same manager for scheduling, so the
//! API is deliberately scheduler-shaped: `reserve` takes an owner
//! name and returns a reservation to release later.

use falcon_core::Result;
use falcon_core::config::MemoryConfig;
use falcon_hardware::HardwareProfile;

use crate::estimator::{EstimateInputs, MemoryEstimate, estimate};
use crate::ram::{MemorySnapshot, RamBudget};
use crate::reservations::{Reservation, ReservationBook, ReservationId};
use crate::vram::{VramBudget, VramCheck};

/// Owns the reservation book and the configured budgets.
#[derive(Debug, Default)]
pub struct MemoryManager {
    book: ReservationBook,
    config: MemoryConfig,
}

impl MemoryManager {
    pub fn new(config: MemoryConfig) -> Self {
        Self {
            book: ReservationBook::new(),
            config,
        }
    }

    pub fn config(&self) -> &MemoryConfig {
        &self.config
    }

    /// Take a snapshot of the host from a hardware profile.
    pub fn snapshot(profile: &HardwareProfile) -> MemorySnapshot {
        MemorySnapshot::from_profile(profile)
    }

    /// Estimate a load from its inputs. Pure: no state, no check.
    pub fn estimate(inputs: &EstimateInputs) -> MemoryEstimate {
        estimate(inputs)
    }

    /// The RAM budget for a snapshot.
    pub fn ram_budget(&self, snapshot: &MemorySnapshot) -> RamBudget {
        RamBudget::from_snapshot(snapshot, &self.config)
    }

    /// The VRAM budget for a snapshot, or `None` when the total
    /// VRAM is unknown.
    pub fn vram_budget(&self, snapshot: &MemorySnapshot) -> Option<VramBudget> {
        VramBudget::from_snapshot(snapshot, &self.config)
    }

    /// Estimate, check the budgets, and reserve. Fails with a
    /// named reason when the estimate does not fit; nothing is
    /// recorded on failure.
    pub fn reserve(
        &self,
        owner: &str,
        inputs: &EstimateInputs,
        snapshot: &MemorySnapshot,
    ) -> Result<Reservation> {
        let estimate = estimate(inputs);
        self.book.reserve(owner, &estimate, snapshot, &self.config)
    }

    /// Reserve the estimate minus memory the caller already holds
    /// for this model (a loaded model's weights a workload reuses).
    /// The credit is clamped at the estimate, so the net is never
    /// negative; a workload on an already-loaded model with the
    /// same estimate reserves nothing extra. The net is still
    /// checked against the budget, so a workload whose true need
    /// does not fit is refused.
    pub fn reserve_with_credit(
        &self,
        owner: &str,
        inputs: &EstimateInputs,
        snapshot: &MemorySnapshot,
        credit_ram_bytes: u64,
        credit_vram_bytes: u64,
    ) -> Result<Reservation> {
        let estimate = estimate(inputs);
        let ram_bytes = estimate.ram_bytes.saturating_sub(credit_ram_bytes);
        let vram_bytes = estimate
            .vram_bytes
            .map(|v| v.saturating_sub(credit_vram_bytes));
        self.book
            .reserve_bytes(owner, ram_bytes, vram_bytes, snapshot, &self.config)
    }

    /// Whether the VRAM part of an estimate was actually checked.
    pub fn vram_check(&self, estimate: &MemoryEstimate, snapshot: &MemorySnapshot) -> VramCheck {
        self.book.vram_check(estimate, snapshot)
    }

    /// Release a reservation. A no-op when the id is unknown.
    pub fn release(&self, id: ReservationId) -> Option<Reservation> {
        self.book.release(id)
    }

    pub fn reserved_ram(&self) -> u64 {
        self.book.reserved_ram()
    }

    pub fn reserved_vram(&self) -> u64 {
        self.book.reserved_vram()
    }

    pub fn reservation_count(&self) -> usize {
        self.book.count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_hardware::{CpuCapabilities, HardwareProfile, MemoryCapabilities};

    fn profile() -> HardwareProfile {
        HardwareProfile {
            cpu: CpuCapabilities {
                vendor: "x".to_string(),
                brand: "y".to_string(),
                logical_cores: 1,
                physical_cores: None,
                features: Default::default(),
                cache_size_bytes: None,
            },
            memory: MemoryCapabilities {
                total_bytes: 8 * 1024 * 1024 * 1024,
                available_bytes: 6 * 1024 * 1024 * 1024,
                used_bytes: 2 * 1024 * 1024 * 1024,
                free_bytes: 6 * 1024 * 1024 * 1024,
                swap_total_bytes: 0,
                swap_used_bytes: 0,
            },
            gpus: vec![],
            vulkan_loader_present: false,
        }
    }

    fn inputs(size: u64) -> EstimateInputs {
        EstimateInputs {
            file_size_bytes: size,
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
    fn reserve_release_round_trip() {
        let manager = MemoryManager::new(MemoryConfig::default());
        let snap = MemoryManager::snapshot(&profile());
        let res = manager.reserve("a", &inputs(1024), &snap).unwrap();
        assert_eq!(manager.reservation_count(), 1);
        assert!(manager.reserved_ram() > 0);
        assert_eq!(manager.release(res.id).unwrap().owner, "a");
        assert_eq!(manager.reservation_count(), 0);
    }

    #[test]
    fn tiny_budget_refuses_a_load_with_a_reason() {
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(100 * 1024 * 1024);
        let manager = MemoryManager::new(config);
        let snap = MemoryManager::snapshot(&profile());
        let err = manager
            .reserve("a", &inputs(500 * 1024 * 1024), &snap)
            .unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert_eq!(manager.reservation_count(), 0);
    }

    #[test]
    fn reserve_with_credit_counts_only_the_net_bytes() {
        let manager = MemoryManager::new(MemoryConfig::default());
        let snap = MemoryManager::snapshot(&profile());
        // A 300 MiB model estimates 364 MiB (weights + overhead).
        // Crediting the 364 MiB already held for it reserves nothing.
        let res = manager
            .reserve_with_credit("a", &inputs(300 * 1024 * 1024), &snap, 364 * 1024 * 1024, 0)
            .unwrap();
        assert_eq!(res.ram_bytes, 0);
        assert_eq!(manager.reserved_ram(), 0);
        // A smaller credit leaves only the difference.
        let res = manager
            .reserve_with_credit("b", &inputs(300 * 1024 * 1024), &snap, 100 * 1024 * 1024, 0)
            .unwrap();
        assert_eq!(res.ram_bytes, 264 * 1024 * 1024);
        assert_eq!(manager.reserved_ram(), 264 * 1024 * 1024);
    }

    #[test]
    fn reserve_with_credit_still_refuses_what_does_not_fit() {
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(100 * 1024 * 1024);
        let manager = MemoryManager::new(config);
        let snap = MemoryManager::snapshot(&profile());
        // 500 MiB model, 364 MiB credited: 200 MiB net still does
        // not fit in a 100 MiB budget.
        let err = manager
            .reserve_with_credit("a", &inputs(500 * 1024 * 1024), &snap, 364 * 1024 * 1024, 0)
            .unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert_eq!(manager.reservation_count(), 0);
    }

    #[test]
    fn vram_is_not_checked_when_there_is_no_gpu() {
        let manager = MemoryManager::new(MemoryConfig::default());
        let snap = MemoryManager::snapshot(&profile());
        assert_eq!(snap.total_vram_bytes, Some(0));
        assert!(manager.vram_budget(&snap).is_some());
    }
}
