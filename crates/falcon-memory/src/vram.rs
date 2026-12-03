//! VRAM budgets. The rule from Phase 2 still holds: shared system
//! memory is never reported as VRAM, and an integrated GPU with
//! unknown dedicated VRAM is `None`, not a guessed number. A VRAM
//! check can only refuse a load when the total VRAM is known; when
//! it is unknown, the check passes and says so in the result, so
//! no one mistakes "not checked" for "checked and fine".

use falcon_core::config::MemoryConfig;
use falcon_core::{FalconError, Result};
use falcon_hardware::format_bytes;

use crate::ram::MemorySnapshot;

/// The VRAM budget for one snapshot, when the total is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudget {
    pub total_bytes: u64,
    /// Largest amount FALCON may have reserved at once.
    pub usable_bytes: u64,
}

impl VramBudget {
    /// `None` when the snapshot total is unknown (or there is no
    /// GPU to budget against): no VRAM budget exists to check.
    pub fn from_snapshot(snapshot: &MemorySnapshot, config: &MemoryConfig) -> Option<Self> {
        let total = snapshot.total_vram_bytes?;
        let usable = match config.max_vram_bytes {
            Some(cap) => total.min(cap),
            None => total,
        };
        Some(Self {
            total_bytes: total,
            usable_bytes: usable,
        })
    }

    /// Refuse when `needed` does not fit in what is left of the
    /// budget. The error names the numbers.
    pub fn check(&self, needed_bytes: u64, already_reserved_bytes: u64) -> Result<()> {
        let left = self.usable_bytes.saturating_sub(already_reserved_bytes);
        if needed_bytes > left {
            return Err(FalconError::memory(format!(
                "model needs {} VRAM, but only {} is left of the {} budget ({} total, {} already reserved)",
                format_bytes(needed_bytes),
                format_bytes(left),
                format_bytes(self.usable_bytes),
                format_bytes(self.total_bytes),
                format_bytes(already_reserved_bytes),
            )));
        }
        Ok(())
    }
}

/// The outcome of a VRAM check: enforced, or skipped because the
/// total is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramCheck {
    /// The estimate fit the known budget.
    WithinBudget,
    /// No budget exists (unknown total VRAM); nothing was checked.
    UnknownTotal,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ram::MemorySnapshot;

    fn snapshot(vram: Option<u64>) -> MemorySnapshot {
        MemorySnapshot {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_ram_bytes: 6 * 1024 * 1024 * 1024,
            total_vram_bytes: vram,
        }
    }

    #[test]
    fn unknown_total_means_no_budget() {
        assert!(VramBudget::from_snapshot(&snapshot(None), &MemoryConfig::default()).is_none());
    }

    #[test]
    fn no_gpu_means_zero_budget() {
        let budget =
            VramBudget::from_snapshot(&snapshot(Some(0)), &MemoryConfig::default()).unwrap();
        assert_eq!(budget.usable_bytes, 0);
        assert!(budget.check(1, 0).is_err());
        budget.check(0, 0).unwrap();
    }

    #[test]
    fn explicit_cap_limits_vram() {
        let mut cfg = MemoryConfig::default();
        cfg.max_vram_bytes = Some(1024);
        let budget =
            VramBudget::from_snapshot(&snapshot(Some(8 * 1024 * 1024 * 1024)), &cfg).unwrap();
        assert_eq!(budget.usable_bytes, 1024);
    }

    #[test]
    fn check_refuses_with_the_numbers() {
        let budget = VramBudget::from_snapshot(
            &snapshot(Some(4 * 1024 * 1024 * 1024)),
            &MemoryConfig::default(),
        )
        .unwrap();
        budget.check(1024, 0).unwrap();
        let err = budget.check(u64::MAX, 0).unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert!(err.to_string().contains("VRAM"));
    }
}
