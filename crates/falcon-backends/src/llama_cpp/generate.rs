//! One generation on a worker thread: tokenize the prompt, decode
//! it, then sample tokens until EOS, a stop sequence, or max_tokens.

use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use falcon_core::{FalconError, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;

use crate::types::{ChatMessage, GenerationEvent, GenerationRequest};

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
fn send_timings(ctx: &mut LlamaContext<'_>, tx: &Sender<GenerationEvent>) {
    let timings = ctx.timings();
    let _ = tx.send(GenerationEvent::BackendTimings {
        prompt_eval_ms: timings.t_p_eval_ms(),
        prompt_tokens: timings.n_p_eval().max(0) as u32,
        eval_ms: timings.t_eval_ms(),
        eval_tokens: timings.n_eval().max(0) as u32,
    });
}

/// Run a full generation, sending token events as they are sampled.
/// Returns the number of tokens generated. The context is the
/// loaded model's reused one: it starts each generation clean
/// (KV cache cleared, perf counters reset), so it behaves like a
/// fresh context without the per-generation allocation.
/// `context_init` is how long the context took to create, or
/// `None` when this generation reused the existing one.
pub fn run(
    model: &mut LlamaModel,
    ctx: &mut LlamaContext<'_>,
    req: &GenerationRequest,
    tx: &Sender<GenerationEvent>,
    context_init: Option<Duration>,
) -> Result<u32> {
    // A reused context starts each generation clean: the KV cache
    // from the last generation is dropped, and the perf counters
    // restart, so the timings cover exactly this generation. The
    // synchronize first matters: llama.cpp only moves a decode
    // into the counters when the context is synchronized, and the
    // last decode of the previous generation is still pending at
    // that point. Without the flush, its token would be added to
    // this generation's prompt count (the Phase 11 reuse test
    // caught exactly that: 6 prompt tokens for a 5-token prompt).
    // Resetting the counters without flushing would hide the
    // token instead; flushing first counts it where it belongs.
    ctx.synchronize();
    ctx.reset_timings();
    ctx.clear_kv_cache();

    let vocab = model.vocab();
    let tokenize_started = Instant::now();
    let prompt_tokens = vocab.tokenize(req.prompt.as_bytes(), true, true);
    let tokenize = tokenize_started.elapsed();
    let window = ctx.n_ctx() as usize;
    if prompt_tokens.len() + req.max_tokens as usize > window {
        return Err(FalconError::Internal(format!(
            "prompt ({} tokens) + max_tokens ({}) exceeds the context window ({} tokens)",
            prompt_tokens.len(),
            req.max_tokens,
            window
        )));
    }
    // Report the count the backend itself tokenized, so callers can
    // show real prompt usage instead of leaving it blank. This is
    // the prompt the backend decoded, including the rendered chat
    // template for chat requests.
    let _ = tx.send(GenerationEvent::PromptTokens {
        count: prompt_tokens.len() as u32,
    });
    let deadline = req.timeout.map(|t| Instant::now() + t);
    if stopped(req, deadline) {
        let _ = tx.send(GenerationEvent::Cancelled {
            tokens_generated: 0,
        });
        return Ok(0);
    }

    // Decode the whole prompt; only the last token needs logits.
    let mut batch = LlamaBatch::new(prompt_tokens.len(), 1);
    batch.add_sequence(&prompt_tokens, 0, false).map_err(|e| {
        FalconError::Internal(format!("llama.cpp failed to build the prompt batch: {e}"))
    })?;
    ctx.decode(&mut batch).map_err(|e| {
        FalconError::Internal(format!("llama.cpp failed to decode the prompt: {e}"))
    })?;

    let mut sampler = sampler_chain(model, model.n_vocab(), req)?;
    let mut generated: u32 = 0;
    let mut text = String::new();
    while generated < req.max_tokens {
        if stopped(req, deadline) {
            // Flush the last decode into the counters before
            // reporting them, as on the finished path below.
            ctx.synchronize();
            send_timings(&mut *ctx, tx);
            let _ = tx.send(GenerationEvent::Cancelled {
                tokens_generated: generated,
            });
            return Ok(generated);
        }
        let token = sampler.sample(&ctx, -1);
        if vocab.is_eog(token) {
            break;
        }
        let piece = vocab.token_to_piece(token, true, None);
        let piece = String::from_utf8_lossy(&piece).into_owned();
        text.push_str(&piece);
        if tx.send(GenerationEvent::Token(piece)).is_err() {
            // The reader went away; stop generating.
            return Ok(generated);
        }
        generated += 1;
        if stop_hit(&text, &req.stop_sequences) {
            break;
        }
        // Feed the sampled token back in for the next step.
        let one = [token];
        let mut next = LlamaBatch::get_one(&one).map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to build a batch: {e}"))
        })?;
        ctx.decode(&mut next).map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to decode a token: {e}"))
        })?;
    }
    // Flush the last decode into the counters before reading
    // them: without this, the final token's decode is still
    // pending and the reported token count is one short (the
    // pre-reuse code reported 31 eval tokens for 32 generated).
    ctx.synchronize();
    send_timings(&mut *ctx, tx);
    let timings = ctx.timings();
    let context_note = match context_init {
        Some(d) => format!("created in {d:?}"),
        None => "reused".to_string(),
    };
    tracing::debug!(
        "generation done: tokenize {:?}, context {}, prompt eval {:.2} ms for {} tokens, token eval {:.2} ms for {} tokens",
        tokenize,
        context_note,
        timings.t_p_eval_ms(),
        prompt_tokens.len(),
        timings.t_eval_ms(),
        timings.n_eval()
    );
    let _ = tx.send(GenerationEvent::Finished {
        tokens_generated: generated,
    });
    Ok(generated)
}

/// Sampler chain for the request: the JSON grammar first when
/// JSON mode is on (it filters the candidates before the other
/// samplers shape them), then repeat penalty, temperature (or
/// greedy at 0), top-k, top-p, min-p, then the distribution sampler.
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
    if req.repeat_penalty != 1.0 {
        chain.push(LlamaSampler::penalties(
            n_vocab,
            64,
            req.repeat_penalty,
            0.0,
            0.0,
        ));
    }
    if req.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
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

fn stop_hit(text: &str, stop_sequences: &[String]) -> bool {
    stop_sequences
        .iter()
        .any(|stop| !stop.is_empty() && text.ends_with(stop.as_str()))
}
