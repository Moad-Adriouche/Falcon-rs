//! Draining a generation stream into SSE events. This is the
//! streaming path the API uses: tokens are forwarded to the
//! client as they arrive, and a dropped client cancels the
//! generation through the Phase 6 token instead of leaving it
//! running with nobody listening.
//!
//! A stop sequence that spans a token boundary is never split
//! across chunks: the tail of the streamed text that could still
//! grow into a stop is held back until the next token proves it
//! is not one, or the stream ends. Single-character stops cannot
//! split, so they are sent at once.

use std::convert::Infallible;
use std::time::{Duration, Instant};

use axum::response::sse::Event;
use falcon_backends::{
    CancellationToken, ContextSettingsMismatch, FinishReason, GenerationEvent, GenerationStream,
    StreamPoll,
};
use falcon_telemetry::{BackendTimings, GenerationTiming, WaitTimer};
use serde_json::json;
use tokio::sync::mpsc::Sender;

/// How long the drain may go without sending anything before
/// it sends an SSE comment (`: keepalive`) instead. A long
/// prompt decode produces no tokens for a while, and proxies
/// and clients drop connections that look dead; a comment
/// keeps the connection visibly alive and is ignored by SSE
/// parsers, so it never reaches the client's chunk stream.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Longest single wait for the next backend event. The drain
/// wakes at least this often to re-check the cancellation
/// token, the deadline and the client channel, so a client
/// disconnect or a cancel is noticed promptly even while the
/// backend is silent (prompt decode) and even when a long
/// generation timeout is set.
const POLL_SLICE: Duration = Duration::from_millis(100);

/// Completion chunks carry `text`; chat chunks carry `delta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    Completion,
    Chat,
}

/// What the drain produced, for the response and the metrics.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub tokens_generated: u32,
    /// Tokens the backend counted in the prompt, when it reports
    /// one. `None` means unknown, never guessed.
    pub prompt_tokens: Option<u32>,
    /// Context settings the request asked for that the reused
    /// context did not have. Empty means it ran as asked.
    pub context_settings_mismatches: Vec<ContextSettingsMismatch>,
    pub finished: bool,
    pub cancelled: bool,
    /// Why the generation finished, when it did: a natural stop
    /// or the max_tokens cap. `None` when it did not finish.
    pub finish_reason: Option<FinishReason>,
    /// The backend failed mid-generation (or the stream closed
    /// without finishing). The text is partial; the caller must
    /// surface this instead of answering 200. When this is set
    /// and the client is streaming, the drain sends no final
    /// chunk and no [DONE]: the caller sends the error event
    /// (redacted) and [DONE] itself.
    pub error: Option<String>,
    /// The measured timing split for this generation, as in the
    /// engine drain: backend wait versus FALCON work.
    pub timing: GenerationTiming,
}

pub(crate) fn token_chunk(
    kind: StreamKind,
    model: &str,
    id: &str,
    created: u64,
    text: &str,
) -> Event {
    let choices = match kind {
        StreamKind::Completion => json!([{
            "text": text,
            "index": 0,
            "finish_reason": null,
        }]),
        StreamKind::Chat => json!([{
            "delta": { "content": text },
            "index": 0,
            "finish_reason": null,
        }]),
    };
    let object = match kind {
        StreamKind::Completion => "text_completion.chunk",
        StreamKind::Chat => "chat.completion.chunk",
    };
    Event::default().data(
        json!({
            "id": id,
            "object": object,
            "created": created,
            "model": model,
            "choices": choices,
        })
        .to_string(),
    )
}

pub(crate) fn final_chunk(
    kind: StreamKind,
    model: &str,
    id: &str,
    created: u64,
    finish_reason: Option<&str>,
    prompt_tokens: Option<u32>,
    tokens_generated: u32,
    context_settings_mismatches: &[ContextSettingsMismatch],
) -> Event {
    let choices = match kind {
        StreamKind::Completion => json!([{
            "text": "",
            "index": 0,
            "finish_reason": finish_reason,
        }]),
        StreamKind::Chat => json!([{
            "delta": {},
            "index": 0,
            "finish_reason": finish_reason,
        }]),
    };
    let object = match kind {
        StreamKind::Completion => "text_completion.chunk",
        StreamKind::Chat => "chat.completion.chunk",
    };
    // Usage rides on the final chunk, so a streaming client learns
    // the prompt count too. The total is the completion count when
    // the prompt count is unknown, matching the non-streaming body.
    let total_tokens = prompt_tokens
        .map(|p| p + tokens_generated)
        .unwrap_or(tokens_generated);
    Event::default().data(
        json!({
            "id": id,
            "object": object,
            "created": created,
            "model": model,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": tokens_generated,
                "total_tokens": total_tokens,
            },
            "context_settings_mismatches": context_settings_mismatches
                .iter()
                .map(|m| json!({
                    "field": m.field,
                    "requested": m.requested,
                    "applied": m.applied,
                }))
                .collect::<Vec<_>>(),
        })
        .to_string(),
    )
}

/// A delegation status event: sent while a specialist runs,
/// so a streaming client sees who is working instead of a
/// silent stall. Named event type `status`; token chunks are
/// unnamed, so existing clients ignore it.
pub(crate) fn status_event(mission: &str, model: &str, state: &str) -> Event {
    Event::default().event("status").data(
        json!({
            "type": "delegation",
            "mission": mission,
            "model": model,
            "state": state,
        })
        .to_string(),
    )
}

/// Send one event. `false` means the client is gone: the caller
/// cancels the generation and stops draining.
fn send_event(tx: Option<&Sender<Result<Event, Infallible>>>, event: Event) -> bool {
    match tx {
        Some(tx) => tx.blocking_send(Ok(event)).is_ok(),
        None => true,
    }
}

/// Byte offset of the first stop sequence in `text`, if any.
fn first_stop_pos(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Length in bytes of the longest suffix of `text` that is a proper
/// prefix of some stop sequence: text that could still grow into a
/// stop with the next token, so it must not be sent yet. A
/// single-character stop has no proper prefix, so nothing is held
/// back for it.
fn held_suffix_len(text: &str, stops: &[String]) -> usize {
    let mut held = 0;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        for (i, _) in text.char_indices() {
            let suffix = &text[i..];
            if suffix.len() < stop.len() && stop.starts_with(suffix) {
                held = held.max(suffix.len());
            }
        }
    }
    held
}

/// Drain a live generation stream. When `tx` is `Some`, each
/// token is sent as an SSE chunk as it arrives; when it is
/// `None`, the stream is drained silently (the non-streaming
/// path). Either way a closed channel or a cancelled token ends
/// the drain, and the token is cancelled when the client goes
/// away, so the backend stops generating.
#[allow(clippy::too_many_arguments)]
pub fn drain_to_sse(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: &CancellationToken,
    tx: Option<&Sender<Result<Event, Infallible>>>,
    kind: StreamKind,
    model: &str,
    id: &str,
    created: u64,
) -> StreamOutcome {
    drain_to_sse_with_keepalive(
        stream,
        stop_sequences,
        timeout,
        token,
        tx,
        kind,
        model,
        id,
        created,
        KEEPALIVE_INTERVAL,
    )
}

/// The drain itself, with the keepalive interval as a
/// parameter so tests can use a short one instead of waiting
/// out the production interval.
#[allow(clippy::too_many_arguments)]
fn drain_to_sse_with_keepalive(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: &CancellationToken,
    tx: Option<&Sender<Result<Event, Infallible>>>,
    kind: StreamKind,
    model: &str,
    id: &str,
    created: u64,
    keepalive: Duration,
) -> StreamOutcome {
    let started = Instant::now();
    let deadline = timeout.and_then(|t| Instant::now().checked_add(t));
    let mut wait = WaitTimer::new();
    let mut text = String::new();
    // Text received but not sent yet. Its tail is held back while
    // it could still grow into a stop sequence with the next token.
    let mut pending = String::new();
    let mut tokens_generated = 0;
    let mut prompt_tokens = None;
    let mut context_settings_mismatches = Vec::new();
    let mut backend = None;
    let mut finished = false;
    let mut cancelled = false;
    let mut finish_reason = None;
    let mut error = None;
    let mut client_gone = false;
    let mut first_token_at: Option<Instant> = None;
    // When the client last heard from us (a chunk, or a
    // keepalive comment). Drives the keepalive below.
    let mut last_sent = Instant::now();

    loop {
        if token.is_cancelled() {
            cancelled = true;
            break;
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                cancelled = true;
                break;
            }
        }
        if let Some(tx) = tx {
            if tx.is_closed() {
                token.cancel();
                cancelled = true;
                break;
            }
        }
        // Wait one short slice, never the whole remaining
        // timeout: the loop head re-checks the token, the
        // deadline and the client channel between slices, so
        // a disconnect cancels promptly even while the backend
        // is silent. A slice that runs out is not the
        // generation timing out; the deadline check above
        // decides that.
        let slice = match deadline {
            Some(d) => d.saturating_duration_since(Instant::now()).min(POLL_SLICE),
            None => POLL_SLICE,
        };
        wait.begin();
        let polled = stream.poll_timeout(slice);
        wait.end();
        let event = match polled {
            StreamPoll::Event(event) => Some(event),
            StreamPoll::Timeout => {
                if tx.is_some() && last_sent.elapsed() >= keepalive {
                    if !send_event(tx, Event::default().comment("keepalive")) {
                        token.cancel();
                        cancelled = true;
                        client_gone = true;
                        break;
                    }
                    last_sent = Instant::now();
                }
                continue;
            }
            StreamPoll::Closed => None,
        };
        let Some(event) = event else {
            break;
        };
        match event {
            GenerationEvent::Token(piece) => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                tokens_generated += 1;
                text.push_str(&piece);
                pending.push_str(&piece);
                // A stop in the pending text ends the stream, and
                // only the text before it is sent. Anything after
                // the stop is dropped, here and in the returned text.
                if let Some(pos) = first_stop_pos(&pending, stop_sequences) {
                    let safe = pending[..pos].to_string();
                    pending.clear();
                    if !safe.is_empty()
                        && !send_event(tx, token_chunk(kind, model, id, created, &safe))
                    {
                        token.cancel();
                        cancelled = true;
                        client_gone = true;
                        break;
                    }
                    finished = true;
                    finish_reason = Some(FinishReason::Stop);
                    break;
                }
                // Hold back the tail that could still become a stop
                // with the next token; send the rest now.
                let held = held_suffix_len(&pending, stop_sequences);
                let send_len = pending.len() - held;
                if send_len > 0 {
                    let safe = pending[..send_len].to_string();
                    pending.drain(..send_len);
                    if !send_event(tx, token_chunk(kind, model, id, created, &safe)) {
                        token.cancel();
                        cancelled = true;
                        client_gone = true;
                        break;
                    }
                    last_sent = Instant::now();
                }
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
            GenerationEvent::Finished {
                tokens_generated: n,
                reason,
            } => {
                tokens_generated = n;
                finished = true;
                finish_reason = Some(reason);
                break;
            }
            GenerationEvent::Error { message } => {
                error = Some(message);
                break;
            }
            GenerationEvent::Cancelled {
                tokens_generated: n,
            } => {
                tokens_generated = n;
                cancelled = true;
                break;
            }
        }
    }
    if !finished && !cancelled && error.is_none() {
        // The stream closed with no final event: the backend
        // died mid-generation. That is a failure, not a short
        // reply, however much text arrived.
        error = Some("generation ended without finishing".to_string());
    }
    // The returned text is cut at the first stop sequence in the
    // whole text, as the non-streaming drain does, so a stop split
    // across pieces still does not leak into the recorded text.
    let mut cut = text.len();
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop.as_str()) {
                cut = cut.min(pos);
            }
        }
    }
    text.truncate(cut);
    if tx.is_some() {
        // The stream is over, so no held-back tail can still become
        // a stop: flush it before the final chunk, unless the
        // client is gone or a stop already ended the stream.
        if !client_gone && !pending.is_empty() {
            let tail = std::mem::take(&mut pending);
            let _ = send_event(tx, token_chunk(kind, model, id, created, &tail));
        }
        if error.is_none() {
            let reason = if finished {
                finish_reason.map(|r| r.as_str())
            } else if cancelled {
                Some("cancelled")
            } else {
                None
            };
            let _ = send_event(
                tx,
                final_chunk(
                    kind,
                    model,
                    id,
                    created,
                    reason,
                    prompt_tokens,
                    tokens_generated,
                    &context_settings_mismatches,
                ),
            );
            let _ = send_event(tx, Event::default().data("[DONE]"));
        }
        // On error the caller sends the error event and [DONE]:
        // it owns redaction, and a final chunk here would claim
        // the generation finished normally.
    }
    let total = started.elapsed();
    let backend_wait = wait.total();
    let time_to_first_token = first_token_at
        .map(|t| t.duration_since(started))
        .unwrap_or(total);
    StreamOutcome {
        text,
        tokens_generated,
        prompt_tokens,
        context_settings_mismatches,
        finished,
        cancelled,
        finish_reason,
        error,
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::GenerationEvent;
    use std::sync::mpsc;
    use std::time::Duration;

    fn stream_with(events: Vec<GenerationEvent>) -> GenerationStream {
        let (tx, rx) = mpsc::channel();
        for event in events {
            tx.send(event).unwrap();
        }
        drop(tx);
        GenerationStream::new(rx)
    }

    fn now_unix() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    #[test]
    fn drain_without_a_channel_returns_the_text() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Token(" world".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &[],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert_eq!(out.text, "Hello world");
        assert_eq!(out.tokens_generated, 2);
        assert!(out.finished);
        assert!(!out.cancelled);
    }

    #[test]
    fn stop_sequence_cuts_the_text() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Paris".to_string()),
            GenerationEvent::Token(" is great\nbye".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &["\n".to_string()],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert_eq!(out.text, "Paris is great");
        assert!(out.finished);
    }

    #[test]
    fn stop_split_across_tokens_is_cut_from_the_text() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("abc E".to_string()),
            GenerationEvent::Token("ND xyz".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 2,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &["END".to_string()],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert_eq!(out.text, "abc ");
        assert!(out.finished);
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
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &[],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert_eq!(out.prompt_tokens, Some(7));
        assert_eq!(out.text, "Hello");
        assert!(out.finished);
    }

    #[test]
    fn backend_timings_are_kept_on_the_outcome() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::BackendTimings {
                prompt_eval_ms: 80.0,
                prompt_tokens: 5,
                eval_ms: 90.0,
                eval_tokens: 1,
                sample_ms: 1.0,
            },
            GenerationEvent::Finished {
                tokens_generated: 1,
                reason: falcon_backends::FinishReason::Stop,
            },
        ]);
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &[],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        let backend = out.timing.backend.expect("backend timings recorded");
        assert_eq!(backend.prompt_eval_ms, 80.0);
        assert_eq!(backend.eval_tokens, 1);
        assert_eq!(out.timing.tokens_generated, 1);
        assert!(out.timing.backend_wait <= out.timing.total);
    }

    #[tokio::test]
    async fn length_finish_reaches_the_final_chunk() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("Hello".to_string()),
            GenerationEvent::Finished {
                tokens_generated: 1,
                reason: FinishReason::Length,
            },
        ]);
        let token = CancellationToken::new();
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(8);
        // The drain uses blocking_send, like production: it runs
        // on a blocking thread, never on the runtime.
        let out = tokio::task::spawn_blocking(move || {
            let out = drain_to_sse(
                &mut stream,
                &[],
                None,
                &token,
                Some(&sse_tx),
                StreamKind::Chat,
                "m",
                "chatcmpl-1",
                now_unix(),
            );
            drop(sse_tx);
            out
        })
        .await
        .unwrap();
        assert_eq!(out.finish_reason, Some(FinishReason::Length));
        assert!(out.error.is_none());
        let mut wire = String::new();
        while let Some(event) = sse_rx.recv().await {
            wire.push_str(&format!("{:?}", event.unwrap()));
        }
        assert!(wire.contains("length"), "{wire}");
        assert!(wire.contains("[DONE]"), "{wire}");
    }

    #[tokio::test]
    async fn backend_error_is_on_the_outcome_without_a_final_chunk() {
        let mut stream = stream_with(vec![
            GenerationEvent::Token("half".to_string()),
            GenerationEvent::Error {
                message: "llama.cpp failed to decode a token: boom".to_string(),
            },
        ]);
        let token = CancellationToken::new();
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(8);
        let out = tokio::task::spawn_blocking(move || {
            let out = drain_to_sse(
                &mut stream,
                &[],
                None,
                &token,
                Some(&sse_tx),
                StreamKind::Chat,
                "m",
                "chatcmpl-1",
                now_unix(),
            );
            drop(sse_tx);
            out
        })
        .await
        .unwrap();
        assert!(!out.finished);
        assert_eq!(
            out.error.as_deref(),
            Some("llama.cpp failed to decode a token: boom")
        );
        // No final chunk and no [DONE] from the drain: the
        // handler sends the error event and [DONE] itself.
        let mut wire = String::new();
        while let Some(event) = sse_rx.recv().await {
            wire.push_str(&format!("{:?}", event.unwrap()));
        }
        assert!(!wire.contains("[DONE]"), "{wire}");
        assert!(!wire.contains("finish_reason\":\"stop"), "{wire}");
    }

    #[test]
    fn stream_closing_without_finishing_is_an_error() {
        let mut stream = stream_with(vec![GenerationEvent::Token("half".to_string())]);
        let token = CancellationToken::new();
        let out = drain_to_sse(
            &mut stream,
            &[],
            None,
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert!(!out.finished);
        assert!(out.error.is_some());
    }

    #[tokio::test]
    async fn keepalive_comments_flow_while_the_backend_is_silent() {
        // A slow prompt decode: nothing for 350 ms, then the
        // generation finishes. With a 50 ms keepalive the
        // client should hear comments during the silence, not
        // stare at a dead connection.
        let (tx, rx) = mpsc::channel::<GenerationEvent>();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(350));
            let _ = tx.send(GenerationEvent::Token("hi".to_string()));
            let _ = tx.send(GenerationEvent::Finished {
                tokens_generated: 1,
                reason: FinishReason::Stop,
            });
        });
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::new();
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let out = tokio::task::spawn_blocking(move || {
            let out = drain_to_sse_with_keepalive(
                &mut stream,
                &[],
                None,
                &token,
                Some(&sse_tx),
                StreamKind::Chat,
                "m",
                "chatcmpl-1",
                now_unix(),
                Duration::from_millis(50),
            );
            drop(sse_tx);
            out
        })
        .await
        .unwrap();
        assert!(out.finished);
        assert_eq!(out.text, "hi");
        let mut wire = String::new();
        while let Some(event) = sse_rx.recv().await {
            wire.push_str(&format!("{:?}", event.unwrap()));
        }
        assert!(wire.contains("keepalive"), "{wire}");
        assert!(wire.contains("[DONE]"), "{wire}");
    }

    #[test]
    fn cancel_is_noticed_while_the_backend_is_silent() {
        // The disconnect case: a long timeout is set and the
        // backend sends nothing (prompt decode), then the
        // token is cancelled from elsewhere. The drain must
        // stop at the next poll slice, not wait out the
        // timeout.
        let (_tx, rx) = mpsc::channel::<GenerationEvent>();
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::new();
        let canceller = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            canceller.cancel();
        });
        let started = Instant::now();
        let out = drain_to_sse(
            &mut stream,
            &[],
            Some(Duration::from_secs(60)),
            &token,
            None,
            StreamKind::Completion,
            "m",
            "cmpl-1",
            now_unix(),
        );
        assert!(out.cancelled);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "drain took {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn dropped_receiver_cancels_the_generation() {
        // A slow stream: one token every 100 ms, forever.
        let (tx, rx) = mpsc::channel::<GenerationEvent>();
        std::thread::spawn(move || {
            loop {
                if tx.send(GenerationEvent::Token("tok".to_string())).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        let mut stream = GenerationStream::new(rx);
        let token = CancellationToken::new();
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(8);
        let token_for_drain = token.clone();
        let handle = tokio::task::spawn_blocking(move || {
            drain_to_sse(
                &mut stream,
                &[],
                None,
                &token_for_drain,
                Some(&sse_tx),
                StreamKind::Completion,
                "m",
                "cmpl-1",
                now_unix(),
            )
        });
        // Read one chunk, then drop the receiver: the client
        // went away.
        let first = sse_rx.recv().await;
        assert!(first.is_some());
        drop(sse_rx);
        let out = handle.await.unwrap();
        assert!(out.cancelled);
        assert!(token.is_cancelled());
        // It stopped quickly, not after the whole stream.
        assert!(out.tokens_generated < 10);
    }
}
