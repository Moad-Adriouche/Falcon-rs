//! Sampling parameters, plain data. The adapter converts these to
//! a sampler chain; no llama types live here.

use falcon_backends::GenerationRequest;
use falcon_core::{FalconError, Result};

/// Sampling parameters for one generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// 0.0 means greedy (no sampling).
    pub temperature: f32,
    /// 0 disables top-k filtering.
    pub top_k: i32,
    pub top_p: f32,
    /// 1.0 disables the repeat penalty.
    pub repeat_penalty: f32,
    /// 0.0 disables min-p filtering.
    pub min_p: f32,
    /// `None` means the backend picks a seed per run.
    pub seed: Option<u64>,
}

impl SamplingParams {
    pub fn from_request(req: &GenerationRequest) -> Self {
        Self {
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            repeat_penalty: req.repeat_penalty,
            min_p: req.min_p,
            seed: req.seed,
        }
    }

    /// Greedy decoding: temperature 0, no other filtering.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            min_p: 0.0,
            seed: None,
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    pub fn validate(&self) -> Result<()> {
        if !(0.0..=2.0).contains(&self.temperature) {
            return Err(FalconError::Internal(format!(
                "temperature {} is out of range (0.0-2.0)",
                self.temperature
            )));
        }
        if !(0..=100).contains(&self.top_k) {
            return Err(FalconError::Internal(format!(
                "top_k {} is out of range (0-100)",
                self.top_k
            )));
        }
        if !(0.0 < self.top_p && self.top_p <= 1.0) {
            return Err(FalconError::Internal(format!(
                "top_p {} is out of range (0.0-1.0]",
                self.top_p
            )));
        }
        if !(self.repeat_penalty > 0.0) {
            return Err(FalconError::Internal(format!(
                "repeat_penalty {} must be greater than 0.0",
                self.repeat_penalty
            )));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(FalconError::Internal(format!(
                "min_p {} is out of range (0.0-1.0)",
                self.min_p
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_greedy() {
        assert!(SamplingParams::greedy().is_greedy());
        assert!(SamplingParams::greedy().validate().is_ok());
    }

    #[test]
    fn from_request_round_trips() {
        let req = GenerationRequest::default();
        let params = SamplingParams::from_request(&req);
        assert_eq!(params.temperature, req.temperature);
        assert_eq!(params.top_k, req.top_k);
        assert_eq!(params.top_p, req.top_p);
        assert_eq!(params.repeat_penalty, req.repeat_penalty);
        assert_eq!(params.min_p, req.min_p);
        assert_eq!(params.seed, req.seed);
        assert!(params.validate().is_ok());
    }

    #[test]
    fn min_p_out_of_range_fails_validation() {
        let mut params = SamplingParams::greedy();
        params.min_p = 1.5;
        assert!(params.validate().is_err());
        let mut params = SamplingParams::greedy();
        params.min_p = 0.05;
        assert!(params.validate().is_ok());
    }

    #[test]
    fn bad_values_fail_validation() {
        let mut params = SamplingParams::greedy();
        params.temperature = 3.0;
        assert!(params.validate().is_err());
        let mut params = SamplingParams::greedy();
        params.top_p = 0.0;
        assert!(params.validate().is_err());
    }
}
