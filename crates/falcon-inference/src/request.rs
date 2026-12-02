//! Generation request validation. Runs in `falcon-inference` before
//! the backend sees the request, so every backend gets the same
//! guarantees.

use falcon_backends::GenerationRequest;
use falcon_core::{FalconError, Result};

/// Validate a generation request against a context window of
/// `context_tokens` tokens.
pub fn validate_request(req: &GenerationRequest, context_tokens: u32) -> Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(FalconError::Internal(
            "prompt must not be empty".to_string(),
        ));
    }
    if req.max_tokens == 0 {
        return Err(FalconError::Internal(
            "max_tokens must be at least 1".to_string(),
        ));
    }
    if !(0.0..=2.0).contains(&req.temperature) {
        return Err(FalconError::Internal(format!(
            "temperature {} is out of range (0.0-2.0)",
            req.temperature
        )));
    }
    if !(0..=100).contains(&req.top_k) {
        return Err(FalconError::Internal(format!(
            "top_k {} is out of range (0-100)",
            req.top_k
        )));
    }
    if !(0.0 < req.top_p && req.top_p <= 1.0) {
        return Err(FalconError::Internal(format!(
            "top_p {} is out of range (0.0-1.0]",
            req.top_p
        )));
    }
    if !(req.repeat_penalty > 0.0) {
        return Err(FalconError::Internal(format!(
            "repeat_penalty {} must be greater than 0.0",
            req.repeat_penalty
        )));
    }
    if let Some(limit) = req.context_limit {
        if limit == 0 || limit > context_tokens {
            return Err(FalconError::Internal(format!(
                "context_limit {limit} is out of range (1-{context_tokens})"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> GenerationRequest {
        GenerationRequest {
            prompt: "hello".to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn defaults_are_valid() {
        assert!(validate_request(&request(), 4096).is_ok());
    }

    #[test]
    fn empty_prompt_is_rejected() {
        let mut req = request();
        req.prompt = "   ".to_string();
        assert!(validate_request(&req, 4096).is_err());
    }

    #[test]
    fn zero_max_tokens_is_rejected() {
        let mut req = request();
        req.max_tokens = 0;
        assert!(validate_request(&req, 4096).is_err());
    }

    #[test]
    fn out_of_range_sampling_is_rejected() {
        let mut req = request();
        req.temperature = 2.5;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.top_k = -1;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.top_k = 101;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.top_p = 0.0;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.top_p = 1.5;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.repeat_penalty = 0.0;
        assert!(validate_request(&req, 4096).is_err());
    }

    #[test]
    fn context_limit_beyond_the_window_is_rejected() {
        let mut req = request();
        req.context_limit = Some(8192);
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.context_limit = Some(2048);
        assert!(validate_request(&req, 4096).is_ok());
    }
}
