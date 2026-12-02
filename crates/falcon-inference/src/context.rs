//! Context window bookkeeping: how much of the loaded model's
//! context is spoken for. Prompt fit is enforced by the backend,
//! which owns the tokenizer; this tracks the generation budget the
//! engine hands out.

use falcon_core::{FalconError, Result};

/// A loaded model's context window, in tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextWindow {
    total_tokens: u32,
    used_tokens: u32,
}

impl ContextWindow {
    pub fn new(total_tokens: u32) -> Self {
        Self {
            total_tokens,
            used_tokens: 0,
        }
    }

    pub fn total_tokens(&self) -> u32 {
        self.total_tokens
    }

    pub fn used_tokens(&self) -> u32 {
        self.used_tokens
    }

    pub fn remaining(&self) -> u32 {
        self.total_tokens.saturating_sub(self.used_tokens)
    }

    /// Reserve room for a prompt plus up to `max_new_tokens` of
    /// generation. Errors when the reservation would overflow the
    /// window; nothing is reserved on error.
    pub fn try_reserve(&self, prompt_tokens: u32, max_new_tokens: u32) -> Result<()> {
        let wanted = self
            .used_tokens
            .saturating_add(prompt_tokens)
            .saturating_add(max_new_tokens);
        if wanted > self.total_tokens {
            return Err(FalconError::Internal(format!(
                "context overflow: {wanted} tokens wanted, window is {}",
                self.total_tokens
            )));
        }
        Ok(())
    }

    /// Record tokens actually generated.
    pub fn record_generated(&mut self, tokens: u32) {
        self.used_tokens = self.used_tokens.saturating_add(tokens);
    }

    /// Forget usage, e.g. after the conversation is cleared.
    pub fn reset(&mut self) {
        self.used_tokens = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservation_fits_and_overflow_fails() {
        let window = ContextWindow::new(100);
        assert!(window.try_reserve(60, 40).is_ok());
        assert!(window.try_reserve(60, 41).is_err());
        assert_eq!(window.remaining(), 100);
    }

    #[test]
    fn generated_tokens_eat_the_window() {
        let mut window = ContextWindow::new(100);
        window.record_generated(30);
        assert_eq!(window.used_tokens(), 30);
        assert_eq!(window.remaining(), 70);
        assert!(window.try_reserve(0, 71).is_err());
        assert!(window.try_reserve(0, 70).is_ok());
        window.reset();
        assert_eq!(window.used_tokens(), 0);
    }
}
