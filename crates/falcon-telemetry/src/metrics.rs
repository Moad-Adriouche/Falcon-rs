//! Counters and timing stats for the process. Cheap to record:
//! atomics for counts, one short mutex per timing update, once per
//! generation or load, never per token. Nothing here sits on the
//! generation hot path: the per-token loop never touches it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::Serialize;

use crate::performance::GenerationTiming;

/// Running stats for one kind of duration: count, total, min, max.
/// The mean is derived. No percentiles: that would need a bounded
/// sample list, and this crate stays allocation-light.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TimingStats {
    pub count: u64,
    pub total_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

impl TimingStats {
    pub fn record(&mut self, duration: Duration) {
        let ms = duration.as_secs_f64() * 1000.0;
        self.count += 1;
        self.total_ms += ms;
        if self.count == 1 || ms < self.min_ms {
            self.min_ms = ms;
        }
        if ms > self.max_ms {
            self.max_ms = ms;
        }
    }

    /// Mean duration in milliseconds. `None` when nothing was
    /// recorded.
    pub fn mean_ms(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.total_ms / self.count as f64)
        }
    }
}

/// Plain snapshot of the counters and stats, for `GET /metrics`
/// and for tests. All numbers are process totals since start.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct MetricsSnapshot {
    pub requests: u64,
    pub generations: u64,
    pub tokens_generated: u64,
    pub errors: u64,
    pub loads: u64,
    pub load_errors: u64,
    pub load_ms: TimingStats,
    pub generation_ms: TimingStats,
    pub time_to_first_token_ms: TimingStats,
    pub falcon_work_ms: TimingStats,
    pub backend_eval_ms: TimingStats,
    pub prompt_eval_ms: TimingStats,
    pub admission_ms: TimingStats,
}

/// Process metrics. `Clone` shares the same counters, so the API
/// runtime, the CLI and tests can all hold one handle.
#[derive(Debug, Default)]
pub struct Metrics {
    requests: AtomicU64,
    generations: AtomicU64,
    tokens_generated: AtomicU64,
    errors: AtomicU64,
    loads: AtomicU64,
    load_errors: AtomicU64,
    load_ms: Mutex<TimingStats>,
    generation_ms: Mutex<TimingStats>,
    time_to_first_token_ms: Mutex<TimingStats>,
    falcon_work_ms: Mutex<TimingStats>,
    backend_eval_ms: Mutex<TimingStats>,
    prompt_eval_ms: Mutex<TimingStats>,
    admission_ms: Mutex<TimingStats>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_request(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_load(&self, duration: Duration) {
        self.loads.fetch_add(1, Ordering::Relaxed);
        self.load_ms.lock().unwrap().record(duration);
    }

    pub fn record_load_error(&self) {
        self.load_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one finished generation: counts plus every timing
    /// in the split. Backend numbers are recorded only when the
    /// backend reported them.
    pub fn record_generation(&self, timing: &GenerationTiming) {
        self.generations.fetch_add(1, Ordering::Relaxed);
        self.tokens_generated
            .fetch_add(u64::from(timing.tokens_generated), Ordering::Relaxed);
        self.generation_ms.lock().unwrap().record(timing.total);
        self.time_to_first_token_ms
            .lock()
            .unwrap()
            .record(timing.time_to_first_token);
        self.falcon_work_ms
            .lock()
            .unwrap()
            .record(timing.falcon_work);
        if let Some(backend) = timing.backend {
            self.backend_eval_ms
                .lock()
                .unwrap()
                .record(Duration::from_secs_f64(backend.eval_ms / 1000.0));
            self.prompt_eval_ms
                .lock()
                .unwrap()
                .record(Duration::from_secs_f64(backend.prompt_eval_ms / 1000.0));
        }
    }

    /// Scheduler admission latency: submit to lease. Near zero in
    /// the API path (admission is immediate or refused); the
    /// scheduler benches measure real queue time.
    pub fn record_admission(&self, duration: Duration) {
        self.admission_ms.lock().unwrap().record(duration);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            requests: self.requests.load(Ordering::Relaxed),
            generations: self.generations.load(Ordering::Relaxed),
            tokens_generated: self.tokens_generated.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            loads: self.loads.load(Ordering::Relaxed),
            load_errors: self.load_errors.load(Ordering::Relaxed),
            load_ms: *self.load_ms.lock().unwrap(),
            generation_ms: *self.generation_ms.lock().unwrap(),
            time_to_first_token_ms: *self.time_to_first_token_ms.lock().unwrap(),
            falcon_work_ms: *self.falcon_work_ms.lock().unwrap(),
            backend_eval_ms: *self.backend_eval_ms.lock().unwrap(),
            prompt_eval_ms: *self.prompt_eval_ms.lock().unwrap(),
            admission_ms: *self.admission_ms.lock().unwrap(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::performance::BackendTimings;

    #[test]
    fn timing_stats_track_count_total_min_max() {
        let mut stats = TimingStats::default();
        assert_eq!(stats.mean_ms(), None);
        stats.record(Duration::from_millis(100));
        stats.record(Duration::from_millis(50));
        stats.record(Duration::from_millis(200));
        assert_eq!(stats.count, 3);
        assert_eq!(stats.min_ms, 50.0);
        assert_eq!(stats.max_ms, 200.0);
        assert!((stats.mean_ms().unwrap() - 350.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn generation_recording_counts_tokens_and_times() {
        let metrics = Metrics::new();
        metrics.record_request();
        metrics.record_generation(&GenerationTiming {
            total: Duration::from_millis(1000),
            time_to_first_token: Duration::from_millis(100),
            falcon_work: Duration::from_millis(5),
            backend_wait: Duration::from_millis(995),
            tokens_generated: 10,
            prompt_tokens: Some(5),
            backend: Some(BackendTimings {
                prompt_eval_ms: 80.0,
                prompt_tokens: 5,
                eval_ms: 900.0,
                eval_tokens: 10,
                sample_ms: 0.0,
            }),
            ..Default::default()
        });
        let snap = metrics.snapshot();
        assert_eq!(snap.requests, 1);
        assert_eq!(snap.generations, 1);
        assert_eq!(snap.tokens_generated, 10);
        assert_eq!(snap.generation_ms.count, 1);
        assert_eq!(snap.backend_eval_ms.mean_ms(), Some(900.0));
        assert_eq!(snap.prompt_eval_ms.mean_ms(), Some(80.0));
        assert_eq!(snap.falcon_work_ms.mean_ms(), Some(5.0));
    }

    #[test]
    fn generation_without_backend_timings_skips_backend_stats() {
        let metrics = Metrics::new();
        metrics.record_generation(&GenerationTiming {
            total: Duration::from_millis(100),
            tokens_generated: 2,
            ..Default::default()
        });
        let snap = metrics.snapshot();
        assert_eq!(snap.generations, 1);
        assert_eq!(snap.backend_eval_ms.count, 0);
        assert_eq!(snap.prompt_eval_ms.count, 0);
    }

    #[test]
    fn snapshot_serialises_to_json() {
        let metrics = Metrics::new();
        metrics.record_load(Duration::from_millis(620));
        let snap = metrics.snapshot();
        let text = serde_json::to_string(&snap).unwrap();
        assert!(text.contains("\"loads\":1"));
        assert!(text.contains("\"load_ms\""));
    }
}
