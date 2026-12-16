//! Draining a generation stream with a timeout and a cancellation
//! token. This is the streaming path the engine uses: it waits on
//! the channel instead of blocking forever, so a timeout or a
//! cancelled token ends the drain even if the backend is slow to
//! notice. Backends still enforce the same limits themselves; this
//! is the backstop, not the only check.

use std::time::{Duration, Instant};

use falcon_backends::{CancellationToken, GenerationEvent, GenerationStream, StreamPoll};
use falcon_core::Result;
use falcon_telemetry::{BackendTimings, GenerationTiming, WaitTimer};

use crate::generation::GeneratedText;

/// Drain a stream to completion, honouring a timeout and a
/// cancellation token. Returns the text received so far, with
/// `cancelled` set when the stop came from the token or the timeout
/// rather than from the backend finishing. The returned timing
/// splits the drain into backend wait (blocked on the channel,
/// while the backend works) and FALCON work (everything else in
/// the loop), and carries the backend's own perf counters when it
/// reports them.
pub fn drain_controlled(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: Option<&CancellationToken>,
) -> Result<GeneratedText> {
    let started = Instant::now();
    let deadline = timeout.and_then(|t| Instant::now().checked_add(t));
    let mut wait = WaitTimer::new();
    let mut text = String::new();
    let mut tokens_generated = 0;
    let mut prompt_tokens = None;
    let mut context_settings_mismatches = Vec::new();
    let mut backend = None;
    let mut finished = false;
    let mut cancelled = false;
    let mut first_token_at: Option<Instant> = None;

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
        wait.begin();
        let event = match (deadline, token) {
            (Some(d), _) => {
                let remaining = d.saturating_duration_since(Instant::now());
                match stream.poll_timeout(remaining) {
                    StreamPoll::Event(event) => Some(event),
                    StreamPoll::Timeout => {
                        cancelled = true;
                        wait.end();
                        break;
                    }
                    StreamPoll::Closed => None,
                }
            }
            (None, Some(_)) => match stream.poll_timeout(Duration::from_millis(100)) {
                StreamPoll::Event(event) => Some(event),
                StreamPoll::Timeout => {
                    wait.end();
                    continue;
                }
                StreamPoll::Closed => None,
            },
            (None, None) => stream.next(),
        };
        wait.end();
        let Some(event) = event else {
            break;
        };
        match event {
            GenerationEvent::Token(piece) => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                text.push_str(&piece);
                tokens_generated += 1;
            }
            GenerationEvent::PromptTokens { count } => {
                prompt_tokens = Some(count);
            }
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                context_settings_mismatches = mismatches;
            }
            GenerationEvent::BackendTimings {
                prompt_eval_ms,
                prompt_tokens: backend_prompt_tokens,
                eval_ms,
                eval_tokens,
                sample_ms,
            } => {
                backend = Some(BackendTimings {
                    prompt_eval_ms,
                    prompt_tokens: backend_prompt_tokens,
                    eval_ms,
                    eval_tokens,
                    sample_ms,
                });
            }
            GenerationEvent::Finished { .. } => {
                finished = true;
                break;
            }
            GenerationEvent::Cancelled { .. } => {
                cancelled = true;
                break;
            }
            // A backend failure mid-generation is an error, not
            // a short reply: the partial text is dropped here so
            // no caller presents it as a finished generation.
            GenerationEvent::Error { message } => {
                return Err(falcon_core::FalconError::Internal(message));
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
    let total = started.elapsed();
    let backend_wait = wait.total();
    let time_to_first_token = first_token_at
        .map(|t| t.duration_since(started))
        .unwrap_or(total);
    Ok(GeneratedText {
        text,
        tokens_generated,
        prompt_tokens,
        context_settings_mismatches,
        finished,
        cancelled,
        timing: GenerationTiming {
            setup: Duration::ZERO,
            time_to_first_token,
            backend_wait,
            falcon_work: total.saturating_sub(backend_wait),
            total,
            tokens_generated,
            prompt_tokens,
            backend,
        },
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
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.prompt_tokens, Some(7));
        assert_eq!(out.tokens_generated, 1);
        assert!(out.finished);
    }

    #[test]
    fn drain_timing_splits_backend_wait_from_falcon_work() {
        let mut stream = stream_with(vec![
            GenerationEvent::PromptTokens { count: 5 },
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Token(" world".to_string()),
            GenerationEvent::BackendTimings {
                prompt_eval_ms: 80.0,
                prompt_tokens: 5,
                eval_ms: 90.0,
                eval_tokens: 2,
                sample_ms: 1.0,
            },
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let out = drain_controlled(&mut stream, &[], None, None).unwrap();
        assert_eq!(out.timing.tokens_generated, 2);
        assert_eq!(out.timing.prompt_tokens, Some(5));
        let backend = out.timing.backend.expect("backend timings recorded");
        assert_eq!(backend.prompt_eval_ms, 80.0);
        assert_eq!(backend.eval_tokens, 2);
        // The mock stream delivers instantly, so the wait is most
        // of the drain and FALCON's own work is the small rest.
        assert!(out.timing.backend_wait <= out.timing.total);
        assert_eq!(
            out.timing.falcon_work,
            out.timing.total.saturating_sub(out.timing.backend_wait)
        );
        assert!(out.timing.time_to_first_token <= out.timing.total);
    }

    #[test]
    fn drain_without_limits_behaves_like_plain_drain() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Token(" world".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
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

    #[test]
    fn backend_error_mid_stream_is_an_error_not_a_short_reply() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("half".to_string()),
            GenerationEvent::Error {
                message: "llama.cpp failed to decode a token: boom".to_string(),
            },
        ]);
        let err = drain_controlled(&mut stream, &[], None, None).unwrap_err();
        assert!(err.to_string().contains("failed to decode a token"));
    }
}
