//! `falcon-memory`: estimation, reservations, budgets, eviction.
//!
//! The manager owns the reservation book; the estimator is pure;
//! eviction is pure policy. Reservations are accounting records,
//! not pinned memory. Nothing here measures inside a backend or
//! invents a VRAM number for an integrated GPU.

pub mod estimator;
pub mod eviction;
pub mod manager;
pub mod ram;
pub mod reservations;
pub mod vram;

pub use estimator::{
    DEFAULT_BACKEND_OVERHEAD_BYTES, DEFAULT_COMPUTE_BYTES_PER_TOKEN, DEFAULT_KV_BYTES_PER_TOKEN,
    EstimateComponent, EstimateInputs, MemoryEstimate, estimate, offload_fraction,
};
pub use eviction::{EvictableModel, EvictionPolicy, EvictionState, select_for_eviction};
pub use manager::MemoryManager;
pub use ram::{MemorySnapshot, RamBudget};
pub use reservations::{Reservation, ReservationBook, ReservationId};
pub use vram::{VramBudget, VramCheck};
