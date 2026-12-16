//! Draining a generation stream into text.

use falcon_backends::{ContextSettingsMismatch, GenerationStream};
use falcon_core::Result;
use falcon_telemetry::GenerationTiming;

use crate::streaming::drain_controlled;

/// The result of draining a stream.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedText {
    pub text: String,
    pub tokens_generated: u32,
    /// Tokens the backend counted in the prompt, from its own
    /// tokenization. `None` when the backend reports none: the
    /// count is unknown, never guessed.
    pub prompt_tokens: Option<u32>,
    /// Context settings the request asked for that the reused
    /// context did not have. Empty means it ran as asked.
    pub context_settings_mismatches: Vec<ContextSettingsMismatch>,
    /// False when the stream ended without a `Finished` event, e.g.
    /// the backend failed mid-generation. The text is still whatever
    /// arrived before that.
    pub finished: bool,
    /// True when the generation stopped because the cancellation
    /// token was cancelled or the timeout ran out. The text is still
    /// whatever arrived before the stop.
    pub cancelled: bool,
    /// The measured timing split for this generation: what FALCON
    /// spent versus what the backend spent.
    pub timing: GenerationTiming,
}

/// Drain a stream to completion. Stops at the first stop sequence and
/// drops it (and anything after it) from the text. No timeout and no
/// cancellation token: use `streaming::drain_controlled` for those.
pub fn drain(stream: &mut GenerationStream, stop_sequences: &[String]) -> Result<GeneratedText> {
    drain_controlled(stream, stop_sequences, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::GenerationEvent;
    use std::sync::mpsc;

    fn stream_with(events: Vec<GenerationEvent>) -> GenerationStream {
        let (tx, rx) = mpsc::channel();
        for event in events {
            tx.send(event).unwrap();
        }
        drop(tx);
        GenerationStream::new(rx)
    }

    #[test]
    fn drain_joins_tokens_and_reports_finished() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Token(" world".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let out = drain(&mut stream, &[]).unwrap();
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.tokens_generated, 2);
        assert!(out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn drain_truncates_at_a_stop_sequence() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Paris".to_string()),
            GenerationEvent::Token(" is great".to_string()),
            GenerationEvent::Token("\n".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 3,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let out = drain(&mut stream, &["\n".to_string()]).unwrap();
        assert_eq!(out.text, "Paris is great");
        assert!(out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn stream_ending_early_is_unfinished_but_keeps_text() {
        let mut stream = stream_with(vec![GenerationEvent::Token("half".to_string())]);
        let out = drain(&mut stream, &[]).unwrap();
        assert_eq!(out.text, "half");
        assert!(!out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn cancelled_event_is_reported_not_finished() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("half".to_string()),
            GenerationEvent::Cancelled {
                tokens_generated: 1,
            },
        ]);
        let out = drain(&mut stream, &[]).unwrap();
        assert_eq!(out.text, "half");
        assert_eq!(out.tokens_generated, 1);
        assert!(!out.finished);
        assert!(out.cancelled);
    }
}
