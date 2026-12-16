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
pub mod rss;
pub mod vram;

pub use estimator::{
    DEFAULT_BACKEND_OVERHEAD_BYTES, DEFAULT_COMPUTE_BYTES_PER_TOKEN, DEFAULT_KV_BYTES_PER_TOKEN,
    EstimateComponent, EstimateInputs, FLOOR_COMPUTE_BUDGET_BYTES, FLOOR_TIER_MAX_TOTAL_RAM_BYTES,
    KV_CACHE_TYPE_PRICES, KvCacheTypePrice, MAX_UBATCH, MEASURED_COMPUTE_BUFFER_BYTES,
    MEASURED_COMPUTE_UBATCH, MemoryEstimate, compute_budget_for_total_ram, compute_reserve_bytes,
    effective_ubatch, estimate, kv_bytes_per_token_for_cache_types,
    kv_bytes_per_token_for_geometry, kv_cache_type_price, max_ubatch_for_compute_budget,
    offload_fraction,
};
pub use eviction::{EvictableModel, EvictionPolicy, EvictionState, select_for_eviction};
pub use manager::MemoryManager;
pub use ram::{MemorySnapshot, RamBudget};
pub use reservations::{Reservation, ReservationBook, ReservationId};
pub use rss::{PeakRssMeasurement, measure_peak_rss, parse_peak_rss_bytes, peak_rss_bytes};
pub use vram::{VramBudget, VramCheck};
