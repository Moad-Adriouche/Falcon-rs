//! RAM budgets: what FALCON may reserve, and what is left.
//!
//! The budget is a configured cap, not a live measurement: usable
//! RAM is total RAM minus the OS headroom (the larger of the
//! configured headroom and 10% of total), capped by
//! `max_ram_bytes` when set. The live `available` figure from the
//! snapshot is recorded for diagnostics, not used as the budget,
//! because it moves with other processes and the estimate is
//! already conservative.

use falcon_core::config::MemoryConfig;
use falcon_core::{FalconError, Result};
use falcon_hardware::format_bytes;

/// A point-in-time view of host memory, taken from a
/// `HardwareProfile` at reservation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    /// Total dedicated VRAM across GPUs, when every GPU reports
    /// it. `Some(0)` means no GPU. `None` means at least one GPU
    /// has unknown VRAM (an integrated GPU), so VRAM cannot be
    /// budgeted as a number.
    pub total_vram_bytes: Option<u64>,
}

impl MemorySnapshot {
    pub fn from_profile(profile: &falcon_hardware::HardwareProfile) -> Self {
        let total_vram_bytes = if profile.gpus.is_empty() {
            Some(0)
        } else if profile
            .gpus
            .iter()
            .all(|g| g.dedicated_memory_bytes.is_some())
        {
            Some(
                profile
                    .gpus
                    .iter()
                    .map(|g| g.dedicated_memory_bytes.unwrap_or(0))
                    .sum(),
            )
        } else {
            None
        };
        Self {
            total_ram_bytes: profile.memory.total_bytes,
            available_ram_bytes: profile.memory.available_bytes,
            total_vram_bytes,
        }
    }
}

/// The RAM budget for one snapshot: total minus headroom, capped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamBudget {
    pub total_bytes: u64,
    pub os_headroom_bytes: u64,
    /// Largest amount FALCON may have reserved at once.
    pub usable_bytes: u64,
    pub available_bytes: u64,
}

impl RamBudget {
    pub fn from_snapshot(snapshot: &MemorySnapshot, config: &MemoryConfig) -> Self {
        let os_headroom_bytes = config.os_headroom_for(snapshot.total_ram_bytes);
        let usable = snapshot.total_ram_bytes.saturating_sub(os_headroom_bytes);
        let usable = match config.max_ram_bytes {
            Some(cap) => usable.min(cap),
            None => usable,
        };
        Self {
            total_bytes: snapshot.total_ram_bytes,
            os_headroom_bytes,
            usable_bytes: usable,
            available_bytes: snapshot.available_ram_bytes,
        }
    }

    /// Refuse when `needed` does not fit in what is left of the
    /// budget. The error names the numbers, so the caller can tell
    /// a too-small budget from a too-large model.
    pub fn check(&self, needed_bytes: u64, already_reserved_bytes: u64) -> Result<()> {
        let left = self.usable_bytes.saturating_sub(already_reserved_bytes);
        if needed_bytes > left {
            return Err(FalconError::memory(format!(
                "model needs {} RAM, but only {} is left of the {} budget ({} total, {} OS headroom, {} already reserved; {} currently available)",
                format_bytes(needed_bytes),
                format_bytes(left),
                format_bytes(self.usable_bytes),
                format_bytes(self.total_bytes),
                format_bytes(self.os_headroom_bytes),
                format_bytes(already_reserved_bytes),
                format_bytes(self.available_bytes),
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(total: u64, available: u64) -> MemorySnapshot {
        MemorySnapshot {
            total_ram_bytes: total,
            available_ram_bytes: available,
            total_vram_bytes: Some(0),
        }
    }

    fn config() -> MemoryConfig {
        MemoryConfig::default()
    }

    #[test]
    fn usable_is_total_minus_headroom() {
        // 16 GiB total: headroom is 10% (1.6 GiB), above the 1 GiB default.
        let budget = RamBudget::from_snapshot(
            &snapshot(16 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024),
            &config(),
        );
        assert_eq!(budget.os_headroom_bytes, 1_717_986_918);
        assert_eq!(budget.usable_bytes, 16 * 1024 * 1024 * 1024 - 1_717_986_918);
    }

    #[test]
    fn explicit_cap_limits_the_budget() {
        let mut cfg = config();
        cfg.max_ram_bytes = Some(2 * 1024 * 1024 * 1024);
        let budget = RamBudget::from_snapshot(
            &snapshot(16 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024),
            &cfg,
        );
        assert_eq!(budget.usable_bytes, 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn check_refuses_with_the_numbers() {
        let budget = RamBudget::from_snapshot(
            &snapshot(8 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
            &config(),
        );
        budget.check(1024, 0).unwrap();
        let err = budget.check(u64::MAX, 0).unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert!(err.to_string().contains("RAM"));
        // Already-reserved bytes shrink what is left.
        let err = budget
            .check(budget.usable_bytes, budget.usable_bytes - 1024)
            .unwrap_err();
        assert!(err.to_string().contains("already reserved"));
    }

    #[test]
    fn snapshot_vram_is_none_when_a_gpu_is_unknown() {
        let profile = falcon_hardware::HardwareProfile {
            cpu: falcon_hardware::CpuCapabilities {
                vendor: "x".to_string(),
                brand: "y".to_string(),
                logical_cores: 1,
                physical_cores: None,
                features: Default::default(),
                cache_size_bytes: None,
            },
            memory: falcon_hardware::MemoryCapabilities {
                total_bytes: 1024,
                available_bytes: 512,
                used_bytes: 512,
                free_bytes: 512,
                swap_total_bytes: 0,
                swap_used_bytes: 0,
            },
            gpus: vec![falcon_hardware::GpuCapabilities {
                vendor: falcon_hardware::GpuVendor::Intel,
                name: "UHD".to_string(),
                pci_address: None,
                driver: None,
                dedicated_memory_bytes: None,
                shared_memory_bytes: None,
                apis: vec![],
            }],
            vulkan_loader_present: false,
        };
        let snap = MemorySnapshot::from_profile(&profile);
        assert_eq!(snap.total_vram_bytes, None);
    }
}
