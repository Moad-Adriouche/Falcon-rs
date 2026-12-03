//! One generation on a worker thread: tokenize the prompt, decode
//! it, then sample tokens until EOS, a stop sequence, or max_tokens.

use std::num::NonZeroU32;
use std::sync::mpsc::Sender;
use std::time::Instant;

use falcon_core::{FalconError, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;

use super::llama_backend;
use crate::types::{ChatMessage, GenerationEvent, GenerationRequest, ModelSpec};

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

/// Run a full generation, sending token events as they are sampled.
/// Returns the number of tokens generated. The model is borrowed
/// from the caller, which puts it back when this returns.
pub fn run(
    model: &mut LlamaModel,
    spec: &ModelSpec,
    req: &GenerationRequest,
    tx: &Sender<GenerationEvent>,
) -> Result<u32> {
    let backend = llama_backend()?;
    let n_ctx = NonZeroU32::new(spec.context_tokens)
        .ok_or_else(|| FalconError::Internal("context_tokens must be at least 1".to_string()))?;
    let params = LlamaContextParams::default().with_n_ctx(Some(n_ctx));
    let mut ctx = model
        .new_context(backend, params)
        .map_err(|e| FalconError::Internal(format!("llama.cpp failed to create a context: {e}")))?;

    let vocab = model.vocab();
    let prompt_tokens = vocab.tokenize(req.prompt.as_bytes(), true, true);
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

    let mut sampler = sampler_chain(model.n_vocab(), req);
    let mut generated: u32 = 0;
    let mut text = String::new();
    while generated < req.max_tokens {
        if stopped(req, deadline) {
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
    let _ = tx.send(GenerationEvent::Finished {
        tokens_generated: generated,
    });
    Ok(generated)
}

/// Sampler chain for the request: repeat penalty, temperature (or
/// greedy at 0), top-k, top-p, then the distribution sampler.
fn sampler_chain(n_vocab: i32, req: &GenerationRequest) -> LlamaSampler {
    let mut chain: Vec<LlamaSampler> = Vec::new();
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
        chain.push(LlamaSampler::dist(seed()));
    }
    LlamaSampler::chain_simple(chain)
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
