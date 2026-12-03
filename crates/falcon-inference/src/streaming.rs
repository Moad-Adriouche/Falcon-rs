//! Draining a generation stream with a timeout and a cancellation
//! token. This is the streaming path the engine uses: it waits on
//! the channel instead of blocking forever, so a timeout or a
//! cancelled token ends the drain even if the backend is slow to
//! notice. Backends still enforce the same limits themselves; this
//! is the backstop, not the only check.

use std::time::{Duration, Instant};

use falcon_backends::{CancellationToken, GenerationEvent, GenerationStream, StreamPoll};
use falcon_core::Result;

use crate::generation::GeneratedText;

/// Drain a stream to completion, honouring a timeout and a
/// cancellation token. Returns the text received so far, with
/// `cancelled` set when the stop came from the token or the timeout
/// rather than from the backend finishing.
pub fn drain_controlled(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: Option<&CancellationToken>,
) -> Result<GeneratedText> {
    let deadline = timeout.map(|t| Instant::now() + t);
    let mut text = String::new();
    let mut tokens_generated = 0;
    let mut prompt_tokens = None;
    let mut finished = false;
    let mut cancelled = false;

    loop {
        if token.is_some_and(|t| t.is_cancelled()) {
            cancelled = true;
            break;
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                cancelled = true;
                break;
            }
        }
        // Wait briefly when a token is present, so cancellation is
        // noticed even if the backend never sends again. With a
        // deadline, wait only until it runs out.
        let event = match (deadline, token) {
            (Some(d), _) => {
                let remaining = d.saturating_duration_since(Instant::now());
                match stream.poll_timeout(remaining) {
                    StreamPoll::Event(event) => Some(event),
                    StreamPoll::Timeout => {
                        cancelled = true;
                        break;
                    }
                    StreamPoll::Closed => None,
                }
            }
            (None, Some(_)) => match stream.poll_timeout(Duration::from_millis(100)) {
                StreamPoll::Event(event) => Some(event),
                StreamPoll::Timeout => continue,
                StreamPoll::Closed => None,
            },
            (None, None) => stream.next(),
        };
        let Some(event) = event else {
            break;
        };
        match event {
            GenerationEvent::Token(piece) => {
                text.push_str(&piece);
                tokens_generated += 1;
            }
            GenerationEvent::PromptTokens { count } => {
                prompt_tokens = Some(count);
            }
            GenerationEvent::Finished { .. } => {
                finished = true;
                break;
            }
            GenerationEvent::Cancelled { .. } => {
                cancelled = true;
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
        prompt_tokens,
        finished,
        cancelled,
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
    fn prompt_token_count_from_the_backend_is_kept() {
        let mut stream = stream_with(vec![
            GenerationEvent::PromptTokens { count: 7 },
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 1,
            },
        ]);
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.prompt_tokens, Some(7));
        assert_eq!(out.tokens_generated, 1);
        assert!(out.finished);
    }

    #[test]
    fn drain_without_limits_behaves_like_plain_drain() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Token(" world".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
            },
        ]);
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.tokens_generated, 2);
        assert!(out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn cancelled_event_marks_the_result_cancelled() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("half".to_string()),
            GenerationEvent::Cancelled {
                tokens_generated: 1,
            },
        ]);
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.text, "half");
        assert_eq!(out.tokens_generated, 1);
        assert!(!out.finished);
        assert!(out.cancelled);
    }

    #[test]
    fn timeout_on_a_silent_stream_is_cancellation() {
        let (_tx, rx) = mpsc::channel::<GenerationEvent>();
        let mut stream = GenerationStream::new(rx);
        let out =
            drain_controlled(&mut stream, &[], Some(Duration::from_millis(50)), None).unwrap();
        assert_eq!(out.text, "");
        assert_eq!(out.tokens_generated, 0);
        assert!(!out.finished);
        assert!(out.cancelled);
    }

    #[test]
    fn pre_cancelled_token_ends_the_drain_at_once() {
        let (_tx, rx) = mpsc::channel::<GenerationEvent>();
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::cancelled();
        let out = drain_controlled(&mut stream, &[], None, Some(&token)).unwrap();
        assert!(!out.finished);
        assert!(out.cancelled);
    }

    #[test]
    fn token_cancelled_mid_stream_ends_the_drain() {
        let (tx, rx) = mpsc::channel::<GenerationEvent>();
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::new();
        let canceller = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            canceller.cancel();
        });
        // The sender stays alive with no events, so the drain can
        // only end when it notices the token.
        let out = drain_controlled(&mut stream, &[], None, Some(&token)).unwrap();
        assert!(!out.finished);
        assert!(out.cancelled);
        drop(tx);
    }
}
