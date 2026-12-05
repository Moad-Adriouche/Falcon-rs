//! `falcon-telemetry`: lightweight metrics, per-generation timing
//! splits, and process diagnostics.
//!
//! Everything here is off the generation hot path: counters are
//! atomics, timing stats update once per generation or load, and
//! the per-token loop never touches this crate. Nothing is
//! estimated: durations are measured wall time, backend numbers
//! come from the backend's own perf counters, and anything unknown
//! stays `None` instead of being guessed.

pub mod diagnostics;
pub mod metrics;
pub mod performance;

pub use diagnostics::{
    Diagnostics, DiagnosticsSnapshot, ErrorRecord, SelectionRecord, open_fds, rss_bytes,
};
pub use metrics::{Metrics, MetricsSnapshot, TimingStats};
pub use performance::{BackendTimings, GenerationTiming, WaitTimer};
