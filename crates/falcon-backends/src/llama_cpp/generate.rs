//! One generation on a worker thread: tokenize the prompt, decode
//! it, then sample tokens until EOS, a stop sequence, or max_tokens.

use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use falcon_core::{FalconError, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use super::utf8_stream::Utf8StreamDecoder;
use crate::types::{ChatMessage, FinishReason, GenerationEvent, GenerationRequest};

/// JSON grammar for JSON mode, copied from llama.cpp's
/// `json.gbnf` (llama-cpp-2 0.1.161 ships the same file under
/// `src/grammar/`). Root rule `root`: any JSON value. A grammar
/// only constrains the shape, never the fields: the model can
/// still emit any keys.
const JSON_GBNF: &str = r#"root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null")

object ::=
  "{" (
            string ":" value
    ("," string ":" value)*
  )? "}"

array  ::=
  "[" (
            value
    ("," value)*
  )? "]"

string ::=
  "\"" (
    [^"\\] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
  )* "\""

number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
"#;

/// Render a conversation through the model's own chat template.
/// Fails when the model has no template; FALCON never invents one.
pub fn render_chat_template(model: &LlamaModel, messages: &[ChatMessage]) -> Result<String> {
    let template = model
        .chat_template(None)
        .map_err(|e| FalconError::Internal(format!("model has no chat template: {e}")))?;
    let chat: Vec<LlamaChatMessage> = messages
        .iter()
        .map(|m| LlamaChatMessage::new(m.role.as_str().to_string(), m.content.clone()))
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| {
            FalconError::Internal(format!(
                "chat message could not be passed to llama.cpp: {e}"
            ))
        })?;
    model
        .apply_chat_template(&template, &chat, true)
        .map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to apply the chat template: {e}"))
        })
}

/// True when the request was cancelled or its timeout ran out.
fn stopped(req: &GenerationRequest, deadline: Option<Instant>) -> bool {
    req.cancellation.as_ref().is_some_and(|t| t.is_cancelled())
        || deadline.is_some_and(|d| Instant::now() >= d)
}

/// Send the backend's own perf counters for this context, when it
/// has any. The context is fresh per generation, so the counters
/// cover exactly this generation: prompt eval and token eval, as
/// llama.cpp measured them. Best effort: a closed channel means
/// nobody is listening, and the numbers are dropped, not retried.
/// Tokens currently held in the generation context's KV cache,
/// in order: the last generation's prompt tokens, then every
/// generated token that was decoded back in. Empty means nothing
/// reusable is cached. The cache is only reused when the next
/// prompt starts with these exact tokens, at the same positions,
/// so a match is a prefix hit, never a guess.
#[derive(Debug, Default, Clone)]
pub struct KvPrefix {
    tokens: Vec<LlamaToken>,
}

impl KvPrefix {
    fn common_prefix(&self, prompt: &[LlamaToken]) -> usize {
        self.tokens
            .iter()
            .zip(prompt.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}

fn send_timings(ctx: &mut LlamaContext<'_>, tx: &Sender<GenerationEvent>, sample_ms: f64) {
    let timings = ctx.timings();
    let _ = tx.send(GenerationEvent::BackendTimings {
        prompt_eval_ms: timings.t_p_eval_ms(),
        prompt_tokens: timings.n_p_eval().max(0) as u32,
        eval_ms: timings.t_eval_ms(),
        eval_tokens: timings.n_eval().max(0) as u32,
        sample_ms,
    });
}

/// Run a full generation, sending token events as they are sampled.
/// Returns the number of tokens generated. The context is the
/// loaded model's reused one: it starts each generation with the
/// KV cache from the last generation still in place, and only the
/// prompt suffix past the shared prefix is decoded (see below).
/// `kv` tracks exactly which tokens that cache holds, so a prompt
/// that shares no prefix falls back to a full clear and a full
/// decode, exactly like the old behaviour. `context_init` is how
/// long the context took to create, or `None` when this generation
/// reused the existing one.
pub fn run(
    model: &mut LlamaModel,
    ctx: &mut LlamaContext<'_>,
    req: &GenerationRequest,
    tx: &Sender<GenerationEvent>,
    context_init: Option<Duration>,
    kv: &mut KvPrefix,
) -> Result<u32> {
    // A reused context starts each generation with the counters
    // reset. The synchronize first matters: llama.cpp only moves
    // a decode into the counters when the context is synchronized,
    // and the last decode of the previous generation is still
    // pending at that point. Without the flush, its token would
    // be added to this generation's prompt count (the Phase 11
    // reuse test caught exactly that: 6 prompt tokens for a
    // 5-token prompt). Resetting the counters without flushing
    // would hide the token instead; flushing first counts it
    // where it belongs. The KV cache is NOT cleared here: the
    // prefix check below decides what survives.
    ctx.synchronize();
    ctx.reset_timings();

    let vocab = model.vocab();
    let tokenize_started = Instant::now();
    let prompt_tokens = vocab.tokenize(req.prompt.as_bytes(), true, true);
    let tokenize = tokenize_started.elapsed();
    if prompt_tokens.is_empty() {
        // Nothing to decode: the sampler would read stale
        // logits from an earlier generation.
        return Err(FalconError::Internal(
            "prompt must not be empty".to_string(),
        ));
    }
    let window = ctx.n_ctx() as usize;
    if prompt_tokens.len() + req.max_tokens as usize > window {
        return Err(FalconError::Internal(format!(
            "prompt ({} tokens) + max_tokens ({}) exceeds the context window ({} tokens)",
            prompt_tokens.len(),
            req.max_tokens,
            window
        )));
    }
    // Chunk limit for prompt decode: llama.cpp asserts on every
    // decode that the batch holds at most n_batch tokens, and
    // aborts the whole process (SIGABRT) when it does not. A
    // prompt past that limit is not an error any more: it is
    // decoded in chunks of at most this many tokens (see
    // below), so any prompt that fits the context window works.
    // The smaller of n_batch and n_ubatch is used, so each chunk
    // is also one physical batch. Both are read off the live
    // context, because llama.cpp clamps them to n_ctx at
    // creation, and pads n_ctx up afterwards.
    let chunk_limit = (ctx.n_batch().min(ctx.n_ubatch())) as usize;
    if chunk_limit == 0 {
        return Err(FalconError::Internal(
            "llama.cpp reported a zero batch limit".to_string(),
        ));
    }
    // Report the count the backend itself tokenized, so callers can
    // show real prompt usage instead of leaving it blank. This is
    // the prompt the backend decoded, including the rendered chat
    // template for chat requests.
    let _ = tx.send(GenerationEvent::PromptTokens {
        count: prompt_tokens.len() as u32,
    });
    let deadline = req.timeout.and_then(|t| Instant::now().checked_add(t));
    if stopped(req, deadline) {
        let _ = tx.send(GenerationEvent::Cancelled {
            tokens_generated: 0,
        });
        return Ok(0);
    }

    // KV prefix reuse: how much of this prompt is already in the
    // cache, token for token, from the last generation. The last
    // prompt token is always re-decoded, even on a full match, so
    // its logits are the ones the sampler reads: the logits buffer
    // holds the last token decoded, which on a full match would be
    // a later generated token, not this prompt's last token.
    // `add_sequence` positions tokens from 0, so the suffix is
    // added one token at a time with explicit positions instead.
    // A truncation that fails falls back to a full clear and a
    // full decode, never to a half-truncated cache.
    let reuse = kv
        .common_prefix(&prompt_tokens)
        .min(prompt_tokens.len().saturating_sub(1));
    let mut suffix_start = 0usize;
    if reuse > 0 {
        match ctx.clear_kv_cache_seq(None, Some(reuse as u32), None) {
            Ok(true) => suffix_start = reuse,
            _ => ctx.clear_kv_cache(),
        }
    } else {
        ctx.clear_kv_cache();
    }
    let suffix = &prompt_tokens[suffix_start..];
    // Decode the suffix in chunks of at most chunk_limit
    // tokens. Only the uncached suffix is decoded, so prefix
    // reuse keeps its meaning: a long prompt whose shared
    // prefix leaves a short suffix still decodes just that
    // suffix, and a suffix past the limit chunks on its own.
    // Positions stay absolute (suffix_start plus the offset in
    // the suffix), and only the very last token of the suffix
    // asks for logits, because that is the one the sampler
    // reads. A suffix that fits in one chunk takes exactly the
    // old single-batch path, so prompts that already worked
    // decode bit for bit as before. Cancellation is checked
    // between chunks: one chunk can take seconds on a long
    // prompt, and the caller should not wait for all of them.
    let decode_suffix = |ctx: &mut LlamaContext<'_>| -> Result<bool> {
        for range in chunk_ranges(suffix.len(), chunk_limit) {
            if range.start > 0 && stopped(req, deadline) {
                return Ok(false);
            }
            let chunk = &suffix[range.clone()];
            let mut batch = LlamaBatch::new(chunk.len(), 1);
            if suffix_start == 0 && range.start == 0 && range.end == suffix.len() {
                batch.add_sequence(chunk, 0, false).map_err(|e| {
                    FalconError::Internal(format!(
                        "llama.cpp failed to build the prompt batch: {e}"
                    ))
                })?;
            } else {
                for (i, token) in chunk.iter().enumerate() {
                    let pos = (suffix_start + range.start + i) as i32;
                    let last = range.start + i + 1 == suffix.len();
                    batch.add(*token, pos, &[0], last).map_err(|e| {
                        FalconError::Internal(format!(
                            "llama.cpp failed to build the prompt batch: {e}"
                        ))
                    })?;
                }
            }
            ctx.decode(&mut batch).map_err(|e| {
                FalconError::Internal(format!("llama.cpp failed to decode the prompt: {e}"))
            })?;
        }
        Ok(true)
    };
    match decode_suffix(ctx) {
        Ok(true) => {}
        Ok(false) => {
            // Cancelled part way through the prompt: the cache
            // holds a partial prompt, so the next generation
            // must start clean, not reuse it.
            ctx.clear_kv_cache();
            kv.tokens.clear();
            let _ = tx.send(GenerationEvent::Cancelled {
                tokens_generated: 0,
            });
            return Ok(0);
        }
        Err(e) => {
            // A failed decode leaves unknown KV state behind, so
            // the next generation must start clean, not reuse
            // this cache.
            ctx.clear_kv_cache();
            kv.tokens.clear();
            return Err(e);
        }
    }
    // The cache now holds exactly this prompt.
    kv.tokens = prompt_tokens.clone();

    let mut sampler = sampler_chain(model, model.n_vocab(), req)?;
    let mut generated: u32 = 0;
    // Length until proven otherwise: only EOS or a stop sequence
    // makes this a natural stop. Leaving the loop because
    // generated reached max_tokens is the cap.
    let mut reason = FinishReason::Length;
    let mut text = String::new();
    // Token pieces are bytes, and a character can be split across
    // tokens. The decoder holds an unfinished character until the
    // next token completes it, so the streamed text and `text`
    // stay the same string instead of collecting replacement
    // characters at every split.
    let mut decoder = Utf8StreamDecoder::new();
    let mut sample_total = Duration::ZERO;
    while generated < req.max_tokens {
        if stopped(req, deadline) {
            flush_decoder(&mut decoder, &mut text, tx);
            // Flush the last decode into the counters before
            // reporting them, as on the finished path below.
            ctx.synchronize();
            send_timings(&mut *ctx, tx, sample_total.as_secs_f64() * 1000.0);
            let _ = tx.send(GenerationEvent::Cancelled {
                tokens_generated: generated,
            });
            return Ok(generated);
        }
        let sample_started = Instant::now();
        let token = sampler.sample(&ctx, -1);
        sample_total += sample_started.elapsed();
        if vocab.is_eog(token) {
            reason = FinishReason::Stop;
            break;
        }
        let piece = vocab.token_to_piece(token, true, None);
        let piece = decoder.push(&piece);
        text.push_str(&piece);
        // Sent even when empty: an empty chunk means this token
        // only started a character, and callers count chunks as
        // tokens generated. Skipping it would undercount every
        // split character; the completed character arrives whole
        // in a later chunk.
        if tx.send(GenerationEvent::Token(piece)).is_err() {
            // The reader went away; stop generating.
            return Ok(generated);
        }
        generated += 1;
        if stop_hit(&text, &req.stop_sequences) {
            reason = FinishReason::Stop;
            break;
        }
        // Feed the sampled token back in for the next step.
        let one = [token];
        let mut next = LlamaBatch::get_one(&one).map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to build a batch: {e}"))
        })?;
        if let Err(e) = ctx.decode(&mut next) {
            // Same rule as a failed prompt decode: unknown KV
            // state, so the next generation starts clean.
            ctx.clear_kv_cache();
            kv.tokens.clear();
            return Err(FalconError::Internal(format!(
                "llama.cpp failed to decode a token: {e}"
            )));
        }
        // Only a decoded token joins the cache: a token that was
        // sampled but never decoded (EOS, stop, dropped reader)
        // is not in the KV, so it must not be in `kv` either.
        kv.tokens.push(token);
    }
    // EOS, a stop sequence, and the token cap all land here with
    // the same rule: a character left unfinished by the last
    // token is flushed before the finished event, never dropped.
    flush_decoder(&mut decoder, &mut text, tx);
    // Flush the last decode into the counters before reading
    // them: without this, the final token's decode is still
    // pending and the reported token count is one short (the
    // pre-reuse code reported 31 eval tokens for 32 generated).
    ctx.synchronize();
    send_timings(&mut *ctx, tx, sample_total.as_secs_f64() * 1000.0);
    let timings = ctx.timings();
    let context_note = match context_init {
        Some(d) => format!("created in {d:?}"),
        None => "reused".to_string(),
    };
    tracing::debug!(
        "generation done: tokenize {:?}, context {}, prompt eval {:.2} ms for {} tokens, token eval {:.2} ms for {} tokens, sampling {:.2} ms, kv reuse {} of {} prompt tokens",
        tokenize,
        context_note,
        timings.t_p_eval_ms(),
        prompt_tokens.len(),
        timings.t_eval_ms(),
        timings.n_eval(),
        sample_total.as_secs_f64() * 1000.0,
        suffix_start,
        prompt_tokens.len()
    );
    let _ = tx.send(GenerationEvent::Finished {
        tokens_generated: generated,
        reason,
    });
    Ok(generated)
}

/// Sampler chain for the request: the JSON grammar first when
/// JSON mode is on (it filters the candidates before the other
/// samplers shape them), then temperature (or greedy at 0),
/// top-k, top-p, min-p, then the repeat penalty, then the
/// distribution sampler (or greedy) that picks the token.
///
/// The penalty runs AFTER the shaping samplers on purpose: it
/// then scans only the surviving candidates (at most top_k, 40
/// by default) instead of the full 151,664-token vocab on every
/// token. The trade is a small semantics shift: top-k is chosen
/// on unpenalised logits, so a token the penalty would have
/// pushed out of the top 40 can stay in, and one it would have
/// pushed in can stay out. Greedy output is unchanged when the
/// penalty does not move the argmax; see the real-model
/// comparison test for the case that proves it.
fn sampler_chain(
    model: &LlamaModel,
    n_vocab: i32,
    req: &GenerationRequest,
) -> Result<LlamaSampler> {
    let mut chain: Vec<LlamaSampler> = Vec::new();
    if req.json_mode {
        chain.push(
            LlamaSampler::grammar(model, JSON_GBNF, "root")
                .map_err(|e| FalconError::Internal(format!("JSON grammar failed to build: {e}")))?,
        );
    }
    if req.temperature <= 0.0 {
        // No shaping samplers on the greedy path; the penalty
        // still runs before the greedy pick below.
    } else {
        chain.push(LlamaSampler::temp(req.temperature));
        if req.top_k > 0 {
            chain.push(LlamaSampler::top_k(req.top_k));
        }
        if req.top_p < 1.0 {
            chain.push(LlamaSampler::top_p(req.top_p, 1));
        }
        if req.min_p > 0.0 {
            chain.push(LlamaSampler::min_p(req.min_p, 1));
        }
    }
    if req.repeat_penalty != 1.0 || req.frequency_penalty != 0.0 || req.presence_penalty != 0.0 {
        chain.push(LlamaSampler::penalties(
            n_vocab,
            64,
            req.repeat_penalty,
            req.frequency_penalty,
            req.presence_penalty,
        ));
    }
    if req.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        chain.push(LlamaSampler::dist(seed_for(req)));
    }
    Ok(LlamaSampler::chain_simple(chain))
}

/// Seed for the distribution sampler: the request seed when set,
/// truncated to the u32 llama.cpp takes, else the wall clock as
/// before. Greedy decoding builds no distribution sampler, so a
/// seed is ignored there.
fn seed_for(req: &GenerationRequest) -> u32 {
    req.seed.map(|s| s as u32).unwrap_or_else(seed)
}

fn seed() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(42)
}

/// Split `len` tokens into consecutive ranges of at most
/// `limit` tokens each, in order, covering every token exactly
/// once. An empty suffix needs no ranges; a limit of zero is
/// treated as one so this can never loop forever (the caller
/// rejects a zero limit before decoding anyway).
fn chunk_ranges(len: usize, limit: usize) -> Vec<std::ops::Range<usize>> {
    let limit = limit.max(1);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < len {
        let end = (start + limit).min(len);
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// Emit whatever the decoder still holds at the end of a
/// generation: a character the last token left unfinished becomes
/// one replacement character, so the streamed chunks concatenated
/// equal the final text. Nothing is sent when no bytes are held,
/// which is the usual case. The extra chunk is not a token, so a
/// caller counting chunks instead of reading the finished count
/// overcounts by one on exactly this truncated-character ending.
fn flush_decoder(decoder: &mut Utf8StreamDecoder, text: &mut String, tx: &Sender<GenerationEvent>) {
    let tail = decoder.flush();
    if !tail.is_empty() {
        text.push_str(&tail);
        let _ = tx.send(GenerationEvent::Token(tail));
    }
}

fn stop_hit(text: &str, stop_sequences: &[String]) -> bool {
    stop_sequences
        .iter()
        .any(|stop| !stop.is_empty() && text.ends_with(stop.as_str()))
}

#[cfg(test)]
mod tests {
    use super::chunk_ranges;
    use crate::llama_cpp::LlamaCppBackend;

    #[test]
    fn chunk_ranges_cover_every_token_once_within_the_limit() {
        // At and under the limit: one chunk, the old path.
        assert_eq!(chunk_ranges(0, 2048), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunk_ranges(1, 2048), vec![0..1]);
        assert_eq!(chunk_ranges(2048, 2048), vec![0..2048]);
        // Past the limit: full chunks, then the remainder.
        assert_eq!(chunk_ranges(2049, 2048), vec![0..2048, 2048..2049]);
        assert_eq!(chunk_ranges(4096, 2048), vec![0..2048, 2048..4096]);
        assert_eq!(
            chunk_ranges(4097, 2048),
            vec![0..2048, 2048..4096, 4096..4097]
        );
        // A small limit, as on a small context.
        assert_eq!(chunk_ranges(5, 2), vec![0..2, 2..4, 4..5]);
        assert_eq!(chunk_ranges(3, 1), vec![0..1, 1..2, 2..3]);
        // A zero limit must not loop forever.
        assert_eq!(chunk_ranges(2, 0), vec![0..1, 1..2]);
    }
    use crate::traits::InferenceBackend;
    use crate::types::{GenerationEvent, GenerationRequest, ModelFormat, ModelHandle, ModelSpec};

    /// Drain one greedy generation. Returns the text, the prompt
    /// token count the backend reported, and its prompt eval
    /// timings (ms, tokens) when reported.
    fn greedy(
        backend: &mut LlamaCppBackend,
        handle: ModelHandle,
        prompt: &str,
        max_tokens: u32,
    ) -> (String, u32, Option<(f64, u32)>) {
        let req = GenerationRequest {
            prompt: prompt.to_string(),
            max_tokens,
            temperature: 0.0,
            seed: Some(42),
            ..Default::default()
        };
        let mut stream = backend.generate(handle, &req).unwrap();
        let mut text = String::new();
        let mut prompt_tokens = 0;
        let mut timings = None;
        let mut finished = false;
        while let Some(event) = stream.next() {
            match event {
                GenerationEvent::Token(piece) => text.push_str(&piece),
                GenerationEvent::PromptTokens { count } => prompt_tokens = count,
                GenerationEvent::BackendTimings {
                    prompt_eval_ms,
                    prompt_tokens: eval_tokens,
                    ..
                } => timings = Some((prompt_eval_ms, eval_tokens)),
                GenerationEvent::Finished { .. } => finished = true,
                GenerationEvent::Cancelled { .. } => panic!("generation was cancelled"),
                GenerationEvent::Error { message } => panic!("generation failed: {message}"),
                GenerationEvent::ContextSettingsMismatch { mismatches } => {
                    panic!("unexpected context mismatch: {mismatches:?}")
                }
            }
        }
        assert!(finished, "generation did not finish");
        (text, prompt_tokens, timings)
    }

    /// A prompt past the 2048 batch limit but inside the 4096
    /// context must generate: the prompt is decoded in chunks,
    /// not refused and not truncated. The same long prompt again
    /// reuses the cached prefix, a long prompt that shares only
    /// part of the prefix still chunks its suffix, and a prompt
    /// past the context window still fails synchronously with
    /// the context window error. Short greedy output must be
    /// identical before and after the long prompts.
    #[test]
    #[ignore]
    fn prompt_past_batch_limit_generates_at_default_context() {
        let Some(path) = std::env::var("FALCON_TEST_MODEL").ok() else {
            eprintln!("FALCON_TEST_MODEL is not set, skipping");
            return;
        };
        let mut backend = LlamaCppBackend::new().unwrap();
        let handle = backend
            .load_model(&ModelSpec {
                path: std::path::PathBuf::from(path),
                format: ModelFormat::Gguf,
                context_tokens: 4096,
                gpu_layers: None,
            })
            .unwrap();

        // Short greedy baseline, printed so a before/after run
        // can be compared byte for byte.
        let (short_before, short_tokens, _) =
            greedy(&mut backend, handle, "The capital of France is", 16);
        eprintln!("short prompt tokens={short_tokens} text={short_before:?}");
        assert!(
            short_before.contains("Paris"),
            "short text was {short_before}"
        );

        // Build a prompt of about 3000 tokens: past the 2048
        // batch limit, inside the 4096 window with room for the
        // 16 generated tokens. Calibrate the repeat count off
        // the model's own tokenizer instead of guessing.
        let sentence = "The capital of France is Paris. ";
        let per_repeat = backend.tokenize(handle, sentence).unwrap().len();
        let repeats = 3000 / per_repeat;
        let long_prompt = format!("{}The capital of Italy is", sentence.repeat(repeats));
        let (long_text, long_tokens, long_timings) = greedy(&mut backend, handle, &long_prompt, 16);
        eprintln!(
            "long prompt tokens={long_tokens} repeats={repeats} timings={long_timings:?} text={long_text:?}"
        );
        assert!(
            (2049..=4096 - 16).contains(&(long_tokens as usize)),
            "long prompt was {long_tokens} tokens, outside the chunked range"
        );
        assert!(!long_text.trim().is_empty(), "long prompt produced no text");

        // Same long prompt again: the cached prefix covers all
        // but the last token, and the output must not change.
        let (again_text, again_tokens, again_timings) =
            greedy(&mut backend, handle, &long_prompt, 16);
        eprintln!("long again tokens={again_tokens} timings={again_timings:?} text={again_text:?}");
        assert_eq!(again_text, long_text);

        // A long prompt sharing only the first part of the
        // cached prefix: the uncached suffix alone is past the
        // batch limit, so it must chunk too.
        let shared = sentence.repeat(repeats / 3);
        let other = "The capital of Italy is Rome. ";
        let other_per = backend.tokenize(handle, other).unwrap().len();
        let other_repeats = 2600 / other_per;
        let mixed_prompt = format!(
            "{}{}The capital of France is",
            shared,
            other.repeat(other_repeats)
        );
        let (mixed_text, mixed_tokens, mixed_timings) =
            greedy(&mut backend, handle, &mixed_prompt, 16);
        eprintln!(
            "mixed prompt tokens={mixed_tokens} timings={mixed_timings:?} text={mixed_text:?}"
        );
        assert!(
            (2049..=4096 - 16).contains(&(mixed_tokens as usize)),
            "mixed prompt was {mixed_tokens} tokens, outside the chunked range"
        );
        assert!(
            !mixed_text.trim().is_empty(),
            "mixed prompt produced no text"
        );

        // Past the context window: refused synchronously with
        // the context window error, never truncated or crashed.
        let over_prompt = sentence.repeat(6000 / per_repeat);
        let over_tokens = backend.tokenize(handle, &over_prompt).unwrap().len();
        let req = GenerationRequest {
            prompt: over_prompt,
            max_tokens: 16,
            temperature: 0.0,
            ..Default::default()
        };
        let err = match backend.generate(handle, &req) {
            Ok(_) => panic!("over-context prompt should fail before the worker starts"),
            Err(e) => e,
        };
        eprintln!("over-context prompt tokens={over_tokens} error={err}");
        assert!(
            over_tokens > 4096,
            "over prompt was only {over_tokens} tokens"
        );
        assert!(
            err.to_string().contains("exceeds the context window"),
            "error did not name the context window: {err}"
        );

        // The model still works, and short greedy output is
        // byte-identical to the baseline.
        let (short_after, _, _) = greedy(&mut backend, handle, "The capital of France is", 16);
        eprintln!("short after text={short_after:?}");
        assert_eq!(short_after, short_before);
        backend.unload_model(handle).unwrap();
        assert!(backend.shutdown().is_ok());
    }
}
