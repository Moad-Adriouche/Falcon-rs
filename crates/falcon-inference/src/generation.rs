//! Draining a generation stream into text.

use falcon_backends::{GenerationEvent, GenerationStream};
use falcon_core::Result;

/// The result of draining a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedText {
    pub text: String,
    pub tokens_generated: u32,
    /// False when the stream ended without a `Finished` event, e.g.
    /// the backend failed mid-generation. The text is still whatever
    /// arrived before that.
    pub finished: bool,
}

/// Drain a stream to completion. Stops at the first stop sequence and
/// drops it (and anything after it) from the text.
pub fn drain(stream: &mut GenerationStream, stop_sequences: &[String]) -> Result<GeneratedText> {
    let mut text = String::new();
    let mut tokens_generated = 0;
    let mut finished = false;
    while let Some(event) = stream.next() {
        match event {
            GenerationEvent::Token(piece) => {
                text.push_str(&piece);
                tokens_generated += 1;
            }
            GenerationEvent::Finished { .. } => {
                finished = true;
                break;
            }
        }
    }
    let mut cut = text.len();
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop.as_str()) {
                cut = cut.min(pos);
            }
        }
    }
    text.truncate(cut);
    Ok(GeneratedText {
        text,
        tokens_generated,
        finished,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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
            },
        ]);
        let out = drain(&mut stream, &[]).unwrap();
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.tokens_generated, 2);
        assert!(out.finished);
    }

    #[test]
    fn drain_truncates_at_a_stop_sequence() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Paris".to_string()),
            GenerationEvent::Token(" is great".to_string()),
            GenerationEvent::Token("\n".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 3,
            },
        ]);
        let out = drain(&mut stream, &["\n".to_string()]).unwrap();
        assert_eq!(out.text, "Paris is great");
        assert!(out.finished);
    }

    #[test]
    fn stream_ending_early_is_unfinished_but_keeps_text() {
        let mut stream = stream_with(vec![GenerationEvent::Token("half".to_string())]);
        let out = drain(&mut stream, &[]).unwrap();
        assert_eq!(out.text, "half");
        assert!(!out.finished);
    }
}
