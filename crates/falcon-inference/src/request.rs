//! Generation request validation. Runs in `falcon-inference` before
//! the backend sees the request, so every backend gets the same
//! guarantees.

use std::time::Duration;

use falcon_backends::{ChatMessage, GenerationRequest};
use falcon_core::{FalconError, Result};

/// Validate a conversation: at least one turn, every turn with
/// non-empty content.
pub fn validate_chat_messages(messages: &[ChatMessage]) -> Result<()> {
    if messages.is_empty() {
        return Err(FalconError::Internal(
            "chat messages must not be empty".to_string(),
        ));
    }
    for message in messages {
        if message.content.trim().is_empty() {
            return Err(FalconError::Internal(format!(
                "chat message with role '{}' must not be empty",
                message.role
            )));
        }
    }
    Ok(())
}

/// Validate a generation request. `context_tokens` is the loaded
/// window; the backend enforces prompt fit against it, since it
/// owns the tokenizer, so validation here does not use it.
pub fn validate_request(req: &GenerationRequest, _context_tokens: u32) -> Result<()> {
    if !req.chat_messages.is_empty() {
        if !req.prompt.trim().is_empty() {
            return Err(FalconError::Internal(
                "prompt and chat messages cannot both be set".to_string(),
            ));
        }
        validate_chat_messages(&req.chat_messages)?;
    } else if req.prompt.trim().is_empty() {
        return Err(FalconError::Internal(
            "prompt must not be empty".to_string(),
        ));
    }
    if req.max_tokens == 0 || req.max_tokens > 1_048_576 {
        return Err(FalconError::Internal(format!(
            "max_tokens {} is out of range (1-1048576)",
            req.max_tokens
        )));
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
    if !(req.repeat_penalty > 0.0 && req.repeat_penalty <= 10.0) {
        return Err(FalconError::Internal(format!(
            "repeat_penalty {} is out of range (0.0-10.0]",
            req.repeat_penalty
        )));
    }
    if !(-2.0..=2.0).contains(&req.presence_penalty) {
        return Err(FalconError::Internal(format!(
            "presence_penalty {} is out of range (-2.0-2.0)",
            req.presence_penalty
        )));
    }
    if !(-2.0..=2.0).contains(&req.frequency_penalty) {
        return Err(FalconError::Internal(format!(
            "frequency_penalty {} is out of range (-2.0-2.0)",
            req.frequency_penalty
        )));
    }
    if !(0.0..=1.0).contains(&req.min_p) {
        return Err(FalconError::Internal(format!(
            "min_p {} is out of range (0.0-1.0)",
            req.min_p
        )));
    }
    if req.threads == Some(0) {
        return Err(FalconError::Internal(
            "threads must be at least 1".to_string(),
        ));
    }
    if req.threads_batch == Some(0) {
        return Err(FalconError::Internal(
            "threads_batch must be at least 1".to_string(),
        ));
    }
    if let Some(timeout) = req.timeout {
        if timeout == Duration::ZERO || timeout > Duration::from_secs(3600) {
            return Err(FalconError::Internal(
                "timeout is out of range (1 to 3600 seconds)".to_string(),
            ));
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
        let mut req = request();
        req.min_p = -0.1;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.min_p = 1.5;
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.min_p = 0.05;
        assert!(validate_request(&req, 4096).is_ok());
        let mut req = request();
        req.threads = Some(0);
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.threads_batch = Some(0);
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.threads_batch = Some(2);
        assert!(validate_request(&req, 4096).is_ok());
    }

    #[test]
    fn zero_timeout_is_rejected() {
        let mut req = request();
        req.timeout = Some(Duration::ZERO);
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.timeout = Some(Duration::from_secs(30));
        assert!(validate_request(&req, 4096).is_ok());
    }

    #[test]
    fn prompt_and_chat_messages_cannot_both_be_set() {
        let mut req = request();
        req.chat_messages = vec![ChatMessage::user("hi")];
        assert!(validate_request(&req, 4096).is_err());
        let mut req = request();
        req.prompt = String::new();
        req.chat_messages = vec![ChatMessage::user("hi")];
        assert!(validate_request(&req, 4096).is_ok());
    }

    #[test]
    fn chat_messages_must_not_be_empty() {
        assert!(validate_chat_messages(&[]).is_err());
        assert!(validate_chat_messages(&[ChatMessage::user("  ")]).is_err());
        assert!(validate_chat_messages(&[ChatMessage::user("hi")]).is_ok());
    }
}
