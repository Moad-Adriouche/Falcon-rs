//! One embedding run on a loaded model: tokenize each text,
//! decode it on the embedding context, read the pooled vector.
//! Texts run one at a time, sequence 0, with the KV cache
//! cleared between them, so each vector covers exactly its text.

use falcon_core::{FalconError, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;

use crate::types::EmbeddingResult;

/// Embed every text on the embedding context. The context must
/// have embeddings enabled with mean pooling (see
/// `ensure_embed_context` in `mod.rs`); a generation context
/// fails here, because its pooling is none. Vectors are
/// L2-normalised in FALCON: llama.cpp returns the raw pooled
/// vector, and the binding exposes no normalise helper
/// (normalisation lives in llama.cpp's example-side `common`
/// library, default euclidean). A zero vector stays zero rather
/// than dividing by zero.
pub fn run(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    texts: &[String],
) -> Result<EmbeddingResult> {
    if texts.is_empty() {
        return Err(FalconError::Internal(
            "at least one text is required".to_string(),
        ));
    }
    let vocab = model.vocab();
    let window = ctx.n_ctx() as usize;
    let batch_limit = ctx.n_batch() as usize;
    let mut vectors = Vec::with_capacity(texts.len());
    let mut prompt_tokens = 0u32;
    for text in texts {
        if text.trim().is_empty() {
            return Err(FalconError::Internal("text must not be empty".to_string()));
        }
        let tokens = vocab.tokenize(text.as_bytes(), true, true);
        if tokens.is_empty() {
            return Err(FalconError::Internal(
                "text tokenized to nothing".to_string(),
            ));
        }
        if tokens.len() > window {
            return Err(FalconError::Internal(format!(
                "text ({} tokens) exceeds the context window ({} tokens)",
                tokens.len(),
                window
            )));
        }
        if tokens.len() > batch_limit {
            return Err(FalconError::Internal(format!(
                "text ({} tokens) exceeds the embedding batch limit ({} tokens)",
                tokens.len(),
                batch_limit
            )));
        }
        ctx.clear_kv_cache();
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, false).map_err(|e| {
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
