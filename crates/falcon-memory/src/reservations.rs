//! Reservations: accounting records, not pinned memory. A
//! reservation says "this many bytes are spoken for"; it does not
//! pin memory in the OS or in llama.cpp. The book holds one lock
//! across the check-and-insert, so concurrent reservations cannot
//! over-commit even when two callers ask at the same time.
//!
//! Flow: snapshot -> estimate -> budget + headroom check -> reserve
//! -> execute -> release on completion, failure, or cancellation.
//! A reservation that is never released leaks budget, never RAM,
//! and the manager releases it on unload and on load failure.

use std::collections::BTreeMap;
use std::sync::Mutex;

use falcon_core::Result;
use falcon_core::locking::LockRecover;

use crate::estimator::MemoryEstimate;
use crate::ram::{MemorySnapshot, RamBudget};
use crate::vram::{VramBudget, VramCheck};

/// An opaque reservation id. Issued in order, never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReservationId(pub u64);

/// One reservation: who owns it and how much it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reservation {
    pub id: ReservationId,
    /// Owner, usually the model name.
    pub owner: String,
    pub ram_bytes: u64,
    /// VRAM held, or 0 when the load needs no VRAM.
    pub vram_bytes: u64,
}

/// The book of live reservations. Thread-safe; `reserve` and
/// `release` take the lock, and `reserved_ram` / `reserved_vram`
/// read it.
#[derive(Debug, Default)]
pub struct ReservationBook {
    next_id: Mutex<u64>,
    reservations: Mutex<BTreeMap<ReservationId, Reservation>>,
}

impl ReservationBook {
    pub fn new() -> Self {
        Self::default()
    }

    /// Check an estimate against the budgets for this snapshot,
    /// then record the reservation. Fails with a named reason when
    /// the estimate does not fit; nothing is recorded on failure.
    pub fn reserve(
        &self,
        owner: &str,
        estimate: &MemoryEstimate,
        snapshot: &MemorySnapshot,
        config: &falcon_core::config::MemoryConfig,
    ) -> Result<Reservation> {
        self.reserve_bytes(
            owner,
            estimate.ram_bytes,
            estimate.vram_bytes,
            snapshot,
            config,
        )
    }

    /// Check explicit byte counts against the budgets, then record
    /// the reservation. This is what `reserve` does after reading
    /// the numbers off an estimate; callers that already hold part
    /// of the memory (a loaded model a workload reuses) reserve
    /// only the net bytes here, so the held part is not counted
    /// twice.
    pub fn reserve_bytes(
        &self,
        owner: &str,
        ram_bytes: u64,
        vram_bytes: Option<u64>,
        snapshot: &MemorySnapshot,
        config: &falcon_core::config::MemoryConfig,
    ) -> Result<Reservation> {
        let ram_budget = RamBudget::from_snapshot(snapshot, config);
        let vram_budget = VramBudget::from_snapshot(snapshot, config);
        let mut reservations = self.reservations.lock_recover();
        let reserved_ram: u64 = reservations.values().map(|r| r.ram_bytes).sum();
        let reserved_vram: u64 = reservations.values().map(|r| r.vram_bytes).sum();
        ram_budget.check(ram_bytes, reserved_ram)?;
        if let Some(vram) = vram_bytes {
            if let Some(budget) = vram_budget {
                budget.check(vram, reserved_vram)?;
            }
        }
        let mut next = self.next_id.lock_recover();
        *next += 1;
        let reservation = Reservation {
            id: ReservationId(*next),
            owner: owner.to_string(),
            ram_bytes,
            vram_bytes: vram_bytes.unwrap_or(0),
        };
        reservations.insert(reservation.id, reservation.clone());
        Ok(reservation)
    }

    /// Release a reservation. Returns it when it was live;
    /// releasing an unknown id is a no-op returning `None`, not an
    /// error, so unload paths stay simple.
    pub fn release(&self, id: ReservationId) -> Option<Reservation> {
        self.reservations.lock_recover().remove(&id)
    }

    pub fn reserved_ram(&self) -> u64 {
        self.reservations
            .lock()
            .unwrap()
            .values()
            .map(|r| r.ram_bytes)
            .sum()
    }

    pub fn reserved_vram(&self) -> u64 {
        self.reservations
            .lock()
            .unwrap()
            .values()
            .map(|r| r.vram_bytes)
            .sum()
    }

    pub fn count(&self) -> usize {
        self.reservations.lock_recover().len()
    }

    /// Whether the VRAM part of `estimate` was actually checked.
    /// `UnknownTotal` means the host VRAM total is unknown, so the
    /// estimate was accepted without a VRAM check.
    pub fn vram_check(&self, estimate: &MemoryEstimate, snapshot: &MemorySnapshot) -> VramCheck {
        match (estimate.vram_bytes, snapshot.total_vram_bytes) {
            (Some(_), Some(_)) => VramCheck::WithinBudget,
            _ => VramCheck::UnknownTotal,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimator::{EstimateInputs, estimate};
    use falcon_core::config::MemoryConfig;
    use std::sync::Arc;

    fn snapshot() -> MemorySnapshot {
        MemorySnapshot {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_ram_bytes: 6 * 1024 * 1024 * 1024,
            total_vram_bytes: Some(0),
        }
    }

    fn estimate_ram(bytes: u64) -> MemoryEstimate {
        estimate(&EstimateInputs {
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
        })
    }

    #[test]
    fn reserve_and_release_accounting() {
        let book = ReservationBook::new();
        let config = MemoryConfig::default();
        let est = estimate_ram(1024);
        let res = book.reserve("a", &est, &snapshot(), &config).unwrap();
        // RAM held is the full estimate, not just the file size.
        assert_eq!(book.reserved_ram(), est.ram_bytes);
        assert_eq!(book.count(), 1);
        assert_eq!(book.release(res.id).unwrap().owner, "a");
        assert_eq!(book.reserved_ram(), 0);
        assert_eq!(book.count(), 0);
        // Releasing twice is a no-op.
        assert!(book.release(res.id).is_none());
    }

    #[test]
    fn second_reservation_that_does_not_fit_fails() {
        let book = ReservationBook::new();
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(2 * 1024 * 1024 * 1024);
        let snap = snapshot();
        let big = estimate_ram(1024 * 1024 * 1024);
        book.reserve("a", &big, &snap, &config).unwrap();
        // A second load of the same size no longer fits.
        let err = book.reserve("b", &big, &snap, &config).unwrap_err();
        assert!(err.to_string().contains("insufficient memory"));
        assert_eq!(book.count(), 1);
    }

    #[test]
    fn concurrent_reservations_never_over_commit() {
        let book = Arc::new(ReservationBook::new());
        let mut config = MemoryConfig::default();
        config.max_ram_bytes = Some(1 * 1024 * 1024 * 1024);
        let config = Arc::new(config);
        let snap = snapshot();
        let est = estimate_ram(300 * 1024 * 1024);
        let mut handles = Vec::new();
        for i in 0..8 {
            let book = Arc::clone(&book);
            let config = Arc::clone(&config);
            let est = est.clone();
            handles.push(std::thread::spawn(move || {
                book.reserve(&format!("model-{i}"), &est, &snap, &config)
            }));
        }
        let mut ok = 0;
        for h in handles {
            if h.join().unwrap().is_ok() {
                ok += 1;
            }
        }
        // Each reservation holds ~364 MiB; at most 2 fit in 1 GiB.
        assert!(ok <= 2, "over-committed: {ok} reservations fit");
        assert!(book.reserved_ram() <= 1 * 1024 * 1024 * 1024);
    }

    #[test]
    fn vram_check_reports_unknown_total() {
        let book = ReservationBook::new();
        let snap = MemorySnapshot {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_ram_bytes: 6 * 1024 * 1024 * 1024,
            total_vram_bytes: None,
        };
        let mut in_ = EstimateInputs {
            file_size_bytes: 1_000_000,
            architecture: None,
            quantization: None,
            context_tokens: 0,
            batch_tokens: 0,
            gpu_layers: Some(12),
            gpu_offload_fraction: Some(0.5),
            kv_bytes_per_token: None,
            cache_type_k: None,
            cache_type_v: None,
            compute_budget_bytes: None,
        };
        let est = estimate(&in_);
        assert_eq!(book.vram_check(&est, &snap), VramCheck::UnknownTotal);
        in_.gpu_layers = None;
        in_.gpu_offload_fraction = None;
        let est = estimate(&in_);
        assert_eq!(book.vram_check(&est, &snap), VramCheck::UnknownTotal);
    }
}
