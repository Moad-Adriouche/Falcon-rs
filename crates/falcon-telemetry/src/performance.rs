//! The timing split for one generation: what FALCON spent versus
//! what the backend spent. Every duration is wall time measured
//! with `Instant`; nothing here is estimated or guessed.
//!
//! The split is measured where the work happens. The drain loop
//! times each blocking wait on the backend's channel: while it
//! waits, the backend is working. The rest of the drain (string
//! appends, stop checks, channel handling) is FALCON's own work.
//! The backend's own numbers come from llama.cpp's perf counters
//! (`BackendTimings`), reported through the generation stream.

use std::time::{Duration, Instant};

/// What the backend measured about its own work, from its own perf
/// counters. `None` (on `GenerationTiming::backend`) when the
/// backend reports nothing: unknown, never guessed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BackendTimings {
    /// Time the backend spent evaluating the prompt, milliseconds.
    pub prompt_eval_ms: f64,
    /// Prompt tokens the backend evaluated. With KV prefix
    /// reuse this is only the suffix past the shared prefix,
    /// not the full prompt; the full count is
    /// `GenerationTiming::prompt_tokens`, and the difference
    /// is the reuse (see `GenerationTiming::kv_reused_tokens`).
    pub prompt_tokens: u32,
    /// Time the backend spent evaluating generated tokens,
    /// milliseconds.
    pub eval_ms: f64,
    /// Generated tokens the backend evaluated.
    pub eval_tokens: u32,
    /// Total sampler time for this generation, milliseconds,
    /// measured in FALCON around each sample call. See the
    /// `BackendTimings` event in `falcon-backends` for why this
    /// is a wall-clock sum, not llama.cpp's own counter.
    pub sample_ms: f64,
}

impl BackendTimings {
    /// Prompt processing speed, tokens per second. `None` when the
    /// backend evaluated no prompt tokens or the time is zero.
    pub fn prompt_tokens_per_second(&self) -> Option<f64> {
        if self.prompt_tokens == 0 || self.prompt_eval_ms <= 0.0 {
            return None;
        }
        Some(f64::from(self.prompt_tokens) / self.prompt_eval_ms * 1000.0)
    }

    /// Generation speed inside the backend, tokens per second.
    /// `None` when the backend evaluated no tokens or the time is
    /// zero.
    pub fn eval_tokens_per_second(&self) -> Option<f64> {
        if self.eval_tokens == 0 || self.eval_ms <= 0.0 {
            return None;
        }
        Some(f64::from(self.eval_tokens) / self.eval_ms * 1000.0)
    }
}

/// The measured split for one drained generation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenerationTiming {
    /// Validation plus the `backend.generate()` call, before the
    /// drain starts.
    pub setup: Duration,
    /// Drain start to the first token event: tokenize, context
    /// init, prompt decode, first sample.
    pub time_to_first_token: Duration,
    /// Total time blocked waiting on the backend's channel. While
    /// the drain waits, the backend is working.
    pub backend_wait: Duration,
    /// Drain time not spent waiting: FALCON's own work.
    pub falcon_work: Duration,
    /// Whole drain, start to finish.
    pub total: Duration,
    pub tokens_generated: u32,
    /// Tokens the backend counted in the prompt, when it reports
    /// one. `None` means unknown, never guessed.
    pub prompt_tokens: Option<u32>,
    /// The backend's own perf counters, when it reports them.
    pub backend: Option<BackendTimings>,
}

impl GenerationTiming {
    /// End-to-end generation speed, tokens per second, from the
    /// first token to the end of the drain. `None` when no tokens
    /// were generated.
    pub fn tokens_per_second(&self) -> Option<f64> {
        if self.tokens_generated == 0 {
            return None;
        }
        let gen_time = self.total.saturating_sub(self.time_to_first_token);
        if gen_time.is_zero() {
            return None;
        }
        Some(f64::from(self.tokens_generated) / gen_time.as_secs_f64())
    }

    /// Prompt tokens served from the KV prefix cache instead of
    /// being decoded again, when both counts needed to know it
    /// were reported. `None` means unknown, never guessed.
    ///
    /// The derivation: `prompt_tokens` is the full prompt the
    /// backend tokenized, and `backend.prompt_tokens` is how
    /// many prompt tokens it actually evaluated (llama.cpp's
    /// `n_p_eval`). With KV prefix reuse the backend decodes
    /// only the suffix past the shared prefix, so the
    /// difference is exactly the reused prefix. Two guards
    /// keep the number honest. An evaluated count of zero is
    /// unknown, not "everything was reused": a backend that
    /// reports no prompt evaluation has told us nothing. An
    /// evaluated count above the full prompt is inconsistent
    /// (a counter leak across generations would look like
    /// that), so it is unknown too, never a negative reuse
    /// clamped to zero. A backend with no prefix cache
    /// evaluates the whole prompt and reports a reuse of
    /// zero, which is a measured zero, not an unknown.
    ///
    /// One llama.cpp detail makes the suffix case exact: a
    /// one-token suffix (the prompt matched the cache except
    /// for the last token, which is always re-decoded) is
    /// counted as token eval, not prompt eval, and
    /// `n_p_eval` is then reported as its floor of 1, which
    /// is the suffix length. So the difference still equals
    /// the reused prefix.
    pub fn kv_reused_tokens(&self) -> Option<u32> {
        let prompt = self.prompt_tokens?;
        let evaluated = self.backend?.prompt_tokens;
        if evaluated == 0 || evaluated > prompt {
            return None;
        }
        Some(prompt - evaluated)
    }

    /// Reused share of the prompt, 0.0 to 1.0. `None` when
    /// the reuse is unknown or the prompt was empty.
    pub fn kv_reuse_fraction(&self) -> Option<f64> {
        let prompt = self.prompt_tokens?;
        if prompt == 0 {
            return None;
        }
        self.kv_reused_tokens()
            .map(|reused| f64::from(reused) / f64::from(prompt))
    }

    /// Prompt processing speed, tokens per second, from the prompt
    /// count and the time to the first token. `None` when the
    /// prompt count is unknown or no time passed.
    pub fn prompt_tokens_per_second(&self) -> Option<f64> {
        match self.prompt_tokens {
            Some(n) if n > 0 && !self.time_to_first_token.is_zero() => {
                Some(f64::from(n) / self.time_to_first_token.as_secs_f64())
            }
            _ => None,
        }
    }

    /// FALCON's share of the drain time, 0.0 to 1.0. The rest is
    /// backend wait.
    pub fn falcon_overhead_fraction(&self) -> f64 {
        if self.total.is_zero() {
            return 0.0;
        }
        self.falcon_work.as_secs_f64() / self.total.as_secs_f64()
    }
}

/// Accumulates time spent blocked waiting on the backend, across
/// many polls in one drain. Call `begin` before a blocking
/// receive and `end` right after it returns.
#[derive(Debug, Default)]
pub struct WaitTimer {
    total: Duration,
    start: Option<Instant>,
}

impl WaitTimer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin(&mut self) {
        self.start = Some(Instant::now());
    }

    pub fn end(&mut self) {
        if let Some(start) = self.start.take() {
            self.total += start.elapsed();
        }
    }

    pub fn total(&self) -> Duration {
        self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_prompt_speed_is_tokens_over_time() {
        let timings = BackendTimings {
            prompt_eval_ms: 100.0,
            prompt_tokens: 50,
            eval_ms: 1000.0,
            eval_tokens: 20,
            sample_ms: 5.0,
        };
        assert_eq!(timings.prompt_tokens_per_second(), Some(500.0));
        assert_eq!(timings.eval_tokens_per_second(), Some(20.0));
    }

    #[test]
    fn backend_speed_is_none_without_tokens_or_time() {
        let timings = BackendTimings::default();
        assert_eq!(timings.prompt_tokens_per_second(), None);
        assert_eq!(timings.eval_tokens_per_second(), None);
    }

    #[test]
    fn tokens_per_second_uses_time_after_the_first_token() {
        let timing = GenerationTiming {
            total: Duration::from_millis(1100),
            time_to_first_token: Duration::from_millis(100),
            tokens_generated: 10,
            ..Default::default()
        };
        assert_eq!(timing.tokens_per_second(), Some(10.0));
    }

    #[test]
    fn tokens_per_second_is_none_without_tokens() {
        let timing = GenerationTiming {
            total: Duration::from_millis(100),
            ..Default::default()
        };
        assert_eq!(timing.tokens_per_second(), None);
    }

    #[test]
    fn overhead_fraction_is_falcon_work_over_total() {
        let timing = GenerationTiming {
            total: Duration::from_millis(1000),
            falcon_work: Duration::from_millis(5),
            backend_wait: Duration::from_millis(995),
            ..Default::default()
        };
        assert!((timing.falcon_overhead_fraction() - 0.005).abs() < 1e-9);
    }

    fn timing_with(prompt: Option<u32>, evaluated: Option<u32>) -> GenerationTiming {
        GenerationTiming {
            prompt_tokens: prompt,
            backend: evaluated.map(|prompt_tokens| BackendTimings {
                prompt_tokens,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn kv_reuse_is_the_prompt_minus_the_evaluated_suffix() {
        // Full prompt 100, only the 25-token suffix decoded:
        // 75 tokens came from the prefix cache.
        let timing = timing_with(Some(100), Some(25));
        assert_eq!(timing.kv_reused_tokens(), Some(75));
        assert_eq!(timing.kv_reuse_fraction(), Some(0.75));
        // No reuse: the whole prompt was evaluated. That is a
        // measured zero, not an unknown.
        let timing = timing_with(Some(100), Some(100));
        assert_eq!(timing.kv_reused_tokens(), Some(0));
        assert_eq!(timing.kv_reuse_fraction(), Some(0.0));
        // The one-token suffix case: the prompt matched the
        // cache except for the re-decoded last token, and
        // llama.cpp reports n_p_eval at its floor of 1.
        let timing = timing_with(Some(100), Some(1));
        assert_eq!(timing.kv_reused_tokens(), Some(99));
    }

    #[test]
    fn kv_reuse_is_unknown_without_both_counts() {
        // No backend timings at all.
        assert_eq!(timing_with(Some(100), None).kv_reused_tokens(), None);
        // No full prompt count.
        assert_eq!(timing_with(None, Some(25)).kv_reused_tokens(), None);
        // An evaluated count of zero says nothing; it must not
        // read as full reuse.
        assert_eq!(timing_with(Some(100), Some(0)).kv_reused_tokens(), None);
        // Evaluated above the full prompt is inconsistent
        // data, unknown rather than clamped.
        assert_eq!(timing_with(Some(100), Some(101)).kv_reused_tokens(), None);
        assert_eq!(timing_with(Some(0), Some(0)).kv_reuse_fraction(), None);
    }

    #[test]
    fn wait_timer_accumulates_waits() {
        let mut timer = WaitTimer::new();
        timer.begin();
        std::thread::sleep(Duration::from_millis(10));
        timer.end();
        assert!(timer.total() >= Duration::from_millis(10));
        assert!(timer.total() < Duration::from_millis(500));
    }
}
