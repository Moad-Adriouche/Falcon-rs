//! One embedding run on a loaded model: tokenize each text,
//! decode it on the embedding context, read the pooled vector.
//! Texts run one at a time, sequence 0, with the KV cache
//! cleared between them, so each vector covers exactly its text.
//!
//! The context is sized to the longest text in the call, not to
//! the model's full spec context: a short text should not pay
//! for a full-size KV cache and compute buffer. Tokenizing
//! first is what makes that possible, and it also means an
//! invalid text is refused before any context is allocated.
//!
//! Long texts are not chunked across decode calls. Mean
//! pooling in llama.cpp pools the tokens of one physical batch
//! (one ubatch): the pooled vector a decode returns covers
//! only that ubatch, so a text split over several decodes, or
//! one decode whose batch llama.cpp splits into ubatches,
//! would silently pool only the last piece. Upstream states
//! the same rule where it forces `n_batch = n_ubatch` for
//! embeddings. So the whole text goes in one physical batch:
//! `n_batch` and `n_ubatch` are both the longest text, and a
//! text past the stated cap below is refused with that reason
//! instead of being pooled wrong. Chunking and recombining
//! per-chunk means would only be sound for causal models; for
//! non-causal (encoder) embedding models each chunk would
//! lose attention to the rest of the text, and the binding
//! exposes no way to ask which kind a model is, so chunking
//! is not attempted.

use falcon_core::{FalconError, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;

use crate::types::EmbeddingResult;

/// Longest text one embedding call accepts, in tokens. Mean
/// pooling needs the whole text in one physical batch (see
/// the module note), so this cap is also the largest
/// `n_ubatch` an embedding context is created with, which
/// bounds its compute buffer. 2048 matches the generation
/// context's batch size and the per-text limit the inference
/// layer already enforces, so no caller that worked before
/// is refused now; a direct backend caller past it gets the
/// stated reason instead of a vector pooled over only the
/// tail of the text.
pub(super) const MAX_EMBED_TEXT_TOKENS: u32 = 2048;

/// How one embedding context is sized: exactly the longest
/// text in the call. llama.cpp pads `n_ctx` up to a multiple
/// of 256 internally, so the KV cache is that padded size,
/// still far below a full spec context for short texts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EmbedContextPlan {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
}

/// Size an embedding context for a call whose longest text is
/// `longest_tokens`, on a model loaded with `spec_context`
/// tokens of context. The window check itself happens per
/// text in `prepare`, with the text's own count in the
/// message; this only refuses what cannot be pooled in one
/// physical batch.
pub(super) fn plan_context(longest_tokens: u32, spec_context: u32) -> Result<EmbedContextPlan> {
    if spec_context == 0 {
        return Err(FalconError::Internal(
            "context_tokens must be at least 1".to_string(),
        ));
    }
    if longest_tokens == 0 {
        return Err(FalconError::invalid_request("text tokenized to nothing"));
    }
    if longest_tokens > MAX_EMBED_TEXT_TOKENS {
        return Err(FalconError::invalid_request(format!(
            "text ({longest_tokens} tokens) exceeds the embedding limit \
             ({MAX_EMBED_TEXT_TOKENS} tokens per text): mean pooling needs \
             the whole text in one batch, so long texts are refused \
             rather than pooled over part of the text"
        )));
    }
    // The longest text fits the spec window (checked in
    // `prepare`), so sizing to it never exceeds the spec.
    let n = longest_tokens.min(spec_context);
    Ok(EmbedContextPlan {
        n_ctx: n,
        n_batch: n,
        n_ubatch: n,
    })
}

/// Tokenize and validate every text before a context exists,
/// and plan the context size from the longest one. Error
/// order matches the old decode-as-you-go loop: texts are
/// checked in order, first failure wins, but now no context
/// is allocated and no text is decoded for a call that a
/// later text would have failed anyway.
pub(super) fn prepare(
    model: &LlamaModel,
    texts: &[String],
    spec_context: u32,
) -> Result<(Vec<Vec<LlamaToken>>, EmbedContextPlan)> {
    if texts.is_empty() {
        return Err(FalconError::invalid_request(
            "at least one text is required",
        ));
    }
    let vocab = model.vocab();
    let mut tokenized = Vec::with_capacity(texts.len());
    let mut longest = 0u32;
    for text in texts {
        if text.trim().is_empty() {
            return Err(FalconError::invalid_request("text must not be empty"));
        }
        let tokens = vocab.tokenize(text.as_bytes(), true, true);
        if tokens.is_empty() {
            return Err(FalconError::invalid_request("text tokenized to nothing"));
        }
        if tokens.len() > spec_context as usize {
            return Err(FalconError::invalid_request(format!(
                "text ({} tokens) exceeds the context window ({} tokens)",
                tokens.len(),
                spec_context
            )));
        }
        longest = longest.max(tokens.len() as u32);
        tokenized.push(tokens);
    }
    let plan = plan_context(longest, spec_context)?;
    Ok((tokenized, plan))
}

/// Embed every prepared text on the embedding context. The
/// context must have embeddings enabled with mean pooling
/// (see `ensure_embed_context` in `mod.rs`) and be sized by
/// `plan_context`, so each text is one physical batch and
/// the pooled vector covers the whole text; a generation
/// context fails here, because its pooling is none. Vectors
/// are L2-normalised in FALCON: llama.cpp returns the raw
/// pooled vector, and the binding exposes no normalise
/// helper (normalisation lives in llama.cpp's example-side
/// `common` library, default euclidean). A zero vector stays
/// zero rather than dividing by zero. One vector per text,
/// in input order, at the model's embedding dimension.
pub(super) fn run(
    ctx: &mut LlamaContext<'_>,
    tokenized: &[Vec<LlamaToken>],
) -> Result<EmbeddingResult> {
    // Defence in depth against a context sized by anything
    // other than `plan_context`: a text wider than the
    // physical batch would pool only its last ubatch, so
    // refuse it here too rather than return a wrong vector.
    let batch_limit = (ctx.n_batch().min(ctx.n_ubatch())) as usize;
    if batch_limit == 0 {
        return Err(FalconError::Internal(
            "llama.cpp reported a zero batch limit".to_string(),
        ));
    }
    let mut vectors = Vec::with_capacity(tokenized.len());
    let mut prompt_tokens = 0u32;
    for tokens in tokenized {
        if tokens.len() > batch_limit {
            return Err(FalconError::invalid_request(format!(
                "text ({} tokens) exceeds the embedding batch limit ({} tokens): \
                 mean pooling needs the whole text in one batch",
                tokens.len(),
                batch_limit
            )));
        }
        ctx.clear_kv_cache();
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(tokens, 0, false).map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to build the embed batch: {e}"))
        })?;
        ctx.decode(&mut batch).map_err(|e| {
            FalconError::Internal(format!("llama.cpp failed to decode the text: {e}"))
        })?;
        // Mean pooling over the text's tokens, sequence 0. Fails
        // when the model cannot pool (pooling type none), which
        // is why the context forces mean pooling at creation.
        let pooled = ctx.embeddings_seq_ith(0).map_err(|_| {
            FalconError::Internal(
                "llama.cpp returned no embedding for the text; the model may not support mean pooling"
                    .to_string(),
            )
        })?;
        let mut vector = pooled.to_vec();
        normalize(&mut vector);
        prompt_tokens += tokens.len() as u32;
        vectors.push(vector);
    }
    Ok(EmbeddingResult {
        vectors,
        prompt_tokens,
    })
}

/// Scale a vector to unit length, in place.
fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in vector.iter_mut() {
            *v /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_sizes_the_context_to_the_text_not_the_spec() {
        // A 12-token text on a 4096 spec: context, batch and
        // ubatch are all 12, so neither the KV cache nor the
        // compute buffer is priced at the full spec.
        let plan = plan_context(12, 4096).unwrap();
        assert_eq!(
            plan,
            EmbedContextPlan {
                n_ctx: 12,
                n_batch: 12,
                n_ubatch: 12,
            }
        );
    }

    #[test]
    fn batch_and_ubatch_always_cover_the_longest_text() {
        // The pooling invariant: one physical batch per text,
        // at every size up to the cap. A plan with ubatch
        // below the longest text would pool only the tail.
        for longest in [1, 17, 256, 512, 513, 1024, 2048] {
            let plan = plan_context(longest, 8192).unwrap();
            assert_eq!(plan.n_ctx, longest);
            assert_eq!(plan.n_batch, longest);
            assert_eq!(plan.n_ubatch, longest);
        }
    }

    #[test]
    fn text_at_the_cap_is_accepted_and_past_it_refused_with_the_reason() {
        assert!(plan_context(MAX_EMBED_TEXT_TOKENS, 32768).is_ok());
        let err = plan_context(MAX_EMBED_TEXT_TOKENS + 1, 32768).unwrap_err();
        assert!(
            matches!(err, FalconError::InvalidRequest(_)),
            "expected an invalid request, got {err}"
        );
        let message = err.to_string();
        assert!(message.contains("2049 tokens"), "{message}");
        assert!(message.contains("2048 tokens per text"), "{message}");
        assert!(message.contains("one batch"), "{message}");
    }

    #[test]
    fn small_spec_context_caps_the_plan_at_the_spec() {
        // Longest text equals the whole window: the plan is
        // the spec, never above it.
        let plan = plan_context(256, 256).unwrap();
        assert_eq!(plan.n_ctx, 256);
        assert_eq!(plan.n_ubatch, 256);
    }

    #[test]
    fn empty_and_zero_spec_are_refused() {
        assert!(matches!(
            plan_context(0, 4096).unwrap_err(),
            FalconError::InvalidRequest(_)
        ));
        assert!(matches!(
            plan_context(8, 0).unwrap_err(),
            FalconError::Internal(_)
        ));
    }

    #[test]
    fn normalize_makes_unit_length_and_keeps_zero_zero() {
        let mut vector = vec![3.0, 4.0];
        normalize(&mut vector);
        assert!((vector[0] - 0.6).abs() < 1e-6);
        assert!((vector[1] - 0.8).abs() < 1e-6);
        let mut zero = vec![0.0, 0.0];
        normalize(&mut zero);
        assert_eq!(zero, vec![0.0, 0.0]);
    }
}
