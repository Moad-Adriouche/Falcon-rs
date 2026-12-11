//! The llama.cpp adapter. The only module allowed to name
//! `llama-cpp-2` types; everything above it speaks `ModelSpec`,
//! `GenerationRequest`, `GenerationStream`.

mod embed;
mod generate;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use falcon_core::{FalconError, Result};
use llama_cpp_2::LlamaCppError;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::params::LlamaPoolingType;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;

use crate::traits::InferenceBackend;
use crate::types::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport, ChatMessage,
    EmbeddingResult, GenerationEvent, GenerationRequest, GenerationStream, ModelFormat,
    ModelHandle, ModelSpec, Token,
};

/// The process-wide llama.cpp backend. `LlamaBackend::init` succeeds
/// exactly once per process, so every adapter shares this one static
/// instead of each trying to initialise.
static LLAMA_BACKEND: OnceLock<std::result::Result<LlamaBackend, LlamaCppError>> = OnceLock::new();

fn llama_backend() -> Result<&'static LlamaBackend> {
    let result = LLAMA_BACKEND.get_or_init(LlamaBackend::init);
    match result {
        Ok(backend) => Ok(backend),
        Err(e) => Err(FalconError::Internal(format!(
            "llama.cpp backend failed to initialise: {e}"
        ))),
    }
}

/// The ggml CPU info as llama.cpp reports it at runtime, for
/// example which SIMD sets the running kernels use. Read off the
/// static string `llama_print_system_info` returns, copied at
/// once. `llama-cpp-2` 0.1.161 exposes no wrapper for it, so this
/// calls the sys crate directly, like the flash-attention enum
/// constant below.
pub fn system_info() -> String {
    let ptr = unsafe { llama_cpp_sys_2::llama_print_system_info() };
    if ptr.is_null() {
        return "unknown".to_string();
    }
    // SAFETY: the pointer names a static C string, valid for the
    // process lifetime, and it is copied before this returns.
    unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Create the loaded model's context on first use, and report how
/// long creation took. Later generations reuse it (`None`): the
/// KV cache is cleared and the perf counters reset at the start
/// of each generation, so a reused context behaves like a fresh
/// one. Creating a context per generation cost 44-53 ms on the
/// Phase 11 baseline (about a fifth of prompt processing), all of
/// it allocation; reusing it removes that cost.
///
/// Threads and flash attention are context settings, so they apply
/// at creation only. A later request asking for different values
/// gets a warning, not a silent pretence that they took effect.
fn ensure_context(loaded: &mut LoadedModel, req: &GenerationRequest) -> Result<Option<Duration>> {
    if loaded.context.is_some() {
        if loaded.context_threads != req.threads {
            tracing::warn!(
                "threads {:?} requested but the context was created with {:?}; ignoring",
                req.threads,
                loaded.context_threads
            );
        }
        if loaded.context_threads_batch != req.threads_batch {
            tracing::warn!(
                "batch threads {:?} requested but the context was created with {:?}; ignoring",
                req.threads_batch,
                loaded.context_threads_batch
            );
        }
        if loaded.context_flash_attn != req.flash_attn {
            tracing::warn!(
                "flash attention {} requested but the context was created with {}; ignoring",
                req.flash_attn,
                loaded.context_flash_attn
            );
        }
        return Ok(None);
    }
    let backend = llama_backend()?;
    let n_ctx = NonZeroU32::new(loaded.spec.context_tokens)
        .ok_or_else(|| FalconError::Internal("context_tokens must be at least 1".to_string()))?;
    // See the `no_perf` note in D-13: llama.cpp's own default
    // disables perf timings, which would leave the backend timing
    // counters at zero.
    // n_ubatch is set explicitly to match n_batch (2048), capped
    // at n_ctx so a small context never asks for a ubatch above
    // its batch: the upstream default is 512, so a long prompt
    // paid one graph launch per 512 tokens. A bigger ubatch grows
    // the compute buffer (309.52 MiB at ubatch 512 for this
    // model), so watch peak RSS when this changes.
    let n_ubatch = loaded.spec.context_tokens.min(2048);
    let mut params = LlamaContextParams::default()
        .with_n_ctx(Some(n_ctx))
        .with_n_ubatch(n_ubatch)
        .with_no_perf(false);
    // Generation threads and batch threads are separate settings:
    // prompt processing is parallel-friendly, single-token
    // generation is not. A batch request without its own value
    // falls back to the generation count, which is the old
    // behaviour; with neither set, llama.cpp defaults apply.
    if let Some(threads) = req.threads {
        params = params.with_n_threads(threads as i32);
    }
    if let Some(batch_threads) = req.threads_batch.or(req.threads) {
        params = params.with_n_threads_batch(batch_threads as i32);
    }
    if req.flash_attn {
        // Forced on, not auto: llama.cpp skips its support probe
        // for an explicit request, so the CPU kernels run when the
        // architecture has them. The context log reports
        // `flash_attn = enabled` when it took effect.
        params = params.with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED);
    }
    let started = Instant::now();
    let ctx = loaded
        .model
        .new_context(backend, params)
        .map_err(|e| FalconError::Internal(format!("llama.cpp failed to create a context: {e}")))?;
    let elapsed = started.elapsed();
    // SAFETY: the context holds a raw pointer to the model
    // (llama.cpp keeps the model alive through the context), so
    // its lifetime is the model's lifetime, not the borrow this
    // call took. That holds here because the model and the
    // context live in the same `LoadedModel`, which is only ever
    // dropped as a whole, with the context field declared first
    // so it is dropped before the model; the model is never
    // moved out on its own, and `unload_model` waits for the
    // worker handoff before dropping the entry. The binding
    // marks the lifetime with `PhantomData` only, so extending
    // it to `'static` changes no data, only the check.
    let ctx: LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };
    loaded.context = Some(ctx);
    loaded.context_threads = req.threads;
    loaded.context_threads_batch = req.threads_batch;
    loaded.context_flash_attn = req.flash_attn;
    Ok(Some(elapsed))
}

/// Create the embedding context on first use: a second context on
/// the same model, with embeddings enabled and mean pooling forced.
/// The generation context cannot serve here: it is built without
/// embeddings, and a generative model reports pooling none, so
/// `embeddings_seq_ith` would fail on it. Mean pooling is the
/// standard choice for sentence vectors from a generative model.
/// The context is dropped after each `embed` call (see `embed`),
/// so this creates a fresh one per call. Same lifetime rule as
/// `ensure_context`: the context and the model live in one
/// `LoadedModel`, dropped as a whole.
fn ensure_embed_context(loaded: &mut LoadedModel) -> Result<()> {
    if loaded.embed_context.is_some() {
        return Ok(());
    }
    let backend = llama_backend()?;
    let n_ctx = NonZeroU32::new(loaded.spec.context_tokens)
        .ok_or_else(|| FalconError::Internal("context_tokens must be at least 1".to_string()))?;
    let params = LlamaContextParams::default()
        .with_n_ctx(Some(n_ctx))
        .with_no_perf(false)
        .with_embeddings(true)
        .with_pooling_type(LlamaPoolingType::Mean);
    let ctx = loaded.model.new_context(backend, params).map_err(|e| {
        FalconError::Internal(format!(
            "llama.cpp failed to create an embedding context: {e}"
        ))
    })?;
    // SAFETY: same invariant as `ensure_context`.
    let ctx: LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };
    loaded.embed_context = Some(ctx);
    Ok(())
}

/// Tokenize with a model's own vocab, decoding each token's
/// piece. Same flags as generation: special tokens added when the
/// model adds them, special tokens in the text parsed.
fn tokenize_with(model: &LlamaModel, text: &str) -> Vec<Token> {
    let vocab = model.vocab();
    vocab
        .tokenize(text.as_bytes(), true, true)
        .iter()
        .map(|token| {
            let piece = vocab.token_to_piece(*token, true, None);
            Token::new(token.0, String::from_utf8_lossy(&piece))
        })
        .collect()
}

/// Prompt fit against the context window and the batch limit,
/// checked synchronously before a generation worker starts.
/// Same limits `generate::run` enforces inside the worker: the
/// prompt plus `max_tokens` must fit the window, and the prompt
/// alone must fit one batch, because llama.cpp decodes it in a
/// single batch and aborts the process past `n_batch`. The batch
/// limit is `min(context_tokens, 2048)`: FALCON never sets
/// `n_batch`, so llama.cpp's default 2048 applies, clamped to
/// the context at creation.
fn check_prompt_fit(
    model: &LlamaModel,
    req: &GenerationRequest,
    context_tokens: u32,
) -> Result<()> {
    let prompt_tokens = model.vocab().tokenize(req.prompt.as_bytes(), true, true);
    let window = context_tokens as usize;
    if prompt_tokens.len() + req.max_tokens as usize > window {
        return Err(FalconError::Internal(format!(
            "prompt ({} tokens) + max_tokens ({}) exceeds the context window ({} tokens)",
            prompt_tokens.len(),
            req.max_tokens,
            window
        )));
    }
    let batch_limit = window.min(2048);
    if prompt_tokens.len() > batch_limit {
        return Err(FalconError::Internal(format!(
            "prompt ({} tokens) exceeds the batch limit ({} tokens); shorten the prompt or load the model with a larger batch limit",
            prompt_tokens.len(),
            batch_limit
        )));
    }
    Ok(())
}

/// Run one generation on a loaded model, creating its context on
/// first use and reusing it after that. Returns the tokens
/// generated.
fn generate_with_context(
    loaded: &mut LoadedModel,
    req: &GenerationRequest,
    tx: &Sender<GenerationEvent>,
) -> Result<u32> {
    let context_init = ensure_context(loaded, req)?;
    let ctx = loaded.context.as_mut().unwrap();
    generate::run(
        &mut loaded.model,
        ctx,
        req,
        tx,
        context_init,
        &mut loaded.kv_prefix,
    )
}

/// A loaded model, kept in the shared map so a generation worker can
/// take it out while it runs and put it back when it finishes.
struct LoadedModel {
    /// The llama.cpp context, created on first generation and
    /// reused after that. Declared first so it drops before the
    /// model: the context points at the model and must never
    /// outlive it. See `ensure_context` for the full invariant.
    context: Option<LlamaContext<'static>>,
    /// The embedding context, created on first `embed` and reused
    /// after that. Declared next to `context` so it also drops
    /// before the model. Never used for generation.
    embed_context: Option<LlamaContext<'static>>,
    /// Threads and flash attention the generation context was
    /// created with, for the reuse warning in `ensure_context`.
    context_threads: Option<u32>,
    context_threads_batch: Option<u32>,
    context_flash_attn: bool,
    /// Tokens the generation context's KV cache holds, for
    /// prefix reuse across generations (see `generate::KvPrefix`).
    kv_prefix: generate::KvPrefix,
    model: LlamaModel,
    spec: ModelSpec,
    file_size_bytes: u64,
}

/// `InferenceBackend` over llama.cpp. CPU by default; with the
/// `vulkan` feature the same adapter offloads layers when asked
/// (see `crate::gpu`). `kind()` stays `Cpu`: one adapter serves
/// both paths, and offload is a capability (`gpu_offload`), not a
/// second backend. A `Some(0)` request must still select this
/// backend, which a `Vulkan` kind would forbid.
pub struct LlamaCppBackend {
    loaded: Arc<Mutex<HashMap<ModelHandle, LoadedModel>>>,
    next_handle: AtomicU64,
    // Handles whose model is out on a generation worker. The drain
    // returns as soon as it sees `Finished`, which is before the
    // worker puts the model back, so a second `generate` (or an
    // `unload`) must wait for the handoff instead of reporting the
    // model missing.
    busy: Arc<(Mutex<HashSet<ModelHandle>>, Condvar)>,
}

impl LlamaCppBackend {
    /// Build the adapter. Initialises the process-wide llama.cpp
    /// backend on first call; later calls reuse it.
    pub fn new() -> Result<Self> {
        llama_backend()?;
        // Log which ggml CPU kernels actually run, so a run can
        // prove AVX2 is in use instead of resting on the CMake
        // cache. Logged once, at backend init, at debug level:
        // the log writer is stdout, so an info line here would
        // land in `falcon run` output and break seed-repeat
        // comparisons. `falcon doctor` prints the same line on
        // stdout without a timestamp.
        tracing::debug!("ggml CPU: {}", system_info());
        Ok(Self {
            loaded: Arc::new(Mutex::new(HashMap::new())),
            next_handle: AtomicU64::new(1),
            busy: Arc::new((Mutex::new(HashSet::new()), Condvar::new())),
        })
    }

    fn lock_models(&self) -> MutexGuard<'_, HashMap<ModelHandle, LoadedModel>> {
        self.loaded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Wait until the worker holding `handle` has put the model back
    /// (or the handle was never busy). The worker returns the model
    /// within one token step of the stream ending, so a 30 second
    /// wait is generous; expiry means the worker is stuck, not that
    /// the model is gone.
    fn wait_for_model(&self, handle: ModelHandle) -> Result<()> {
        let (lock, cvar) = &*self.busy;
        let mut busy = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let deadline = Instant::now() + Duration::from_secs(30);
        while busy.contains(&handle) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(FalconError::Internal(format!(
                    "model handle {} is still busy",
                    handle.0
                )));
            }
            let (guard, _) = cvar
                .wait_timeout(busy, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            busy = guard;
        }
        Ok(())
    }
}

impl InferenceBackend for LlamaCppBackend {
    fn id(&self) -> BackendId {
        BackendId::new("llama-cpp")
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            formats: vec![ModelFormat::Gguf],
            // No fixed limit: the cap is per model (its training
            // context), so selection does not filter on it here.
            max_context_tokens: None,
            streaming: true,
            // Cooperative: the worker checks the token and the
            // timeout between tokens, and ends with a Cancelled
            // event. Dropping the stream still stops it as well.
            cancellation: true,
            gpu_offload: llama_backend()
                .map(|b| b.supports_gpu_offload())
                .unwrap_or(false),
            max_concurrent_generations: 1,
        }
    }

    fn health(&self) -> BackendHealth {
        match llama_backend() {
            Ok(_) => BackendHealth::Healthy,
            Err(e) => BackendHealth::Unavailable {
                reason: e.to_string(),
            },
        }
    }

    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
        if spec.format != ModelFormat::Gguf {
            return Err(FalconError::Internal(format!(
                "llama.cpp backend only loads GGUF models, got {}",
                spec.format
            )));
        }
        // Guard: `load_from_file` debug-asserts on the path in debug
        // builds, so a missing file would panic instead of erroring.
        // Check first and never call into the crate with a bad path.
        if !spec.path.exists() {
            return Err(FalconError::Io {
                path: Some(spec.path.clone()),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "model file not found"),
            });
        }
        let backend = llama_backend()?;
        // Resolve the layer request against the devices present.
        // `supports_gpu_offload` is a runtime fact: true only when
        // llama.cpp found a GPU or integrated GPU device. A request
        // the machine cannot honour falls back to CPU with a
        // warning, never an error: CPU is always a valid fallback,
        // and a refused load would strand the model.
        let support = crate::gpu::GpuSupport::from_device(backend.supports_gpu_offload());
        let (offload_layers, requested) = match crate::gpu::resolve_layers(spec.gpu_layers, support)
        {
            crate::gpu::OffloadDecision::Offload { layers } => (layers, layers),
            crate::gpu::OffloadDecision::Cpu { reason } => {
                if let Some(requested) = spec.gpu_layers.filter(|n| *n > 0) {
                    tracing::warn!(
                        "GPU offload requested ({requested} layers) but {reason}; loading '{}' on CPU",
                        spec.path.display()
                    );
                }
                (0, 0)
            }
        };
        let params = LlamaModelParams::default().with_n_gpu_layers(offload_layers);
        let model = LlamaModel::load_from_file(backend, &spec.path, &params).map_err(|e| {
            FalconError::Internal(format!(
                "llama.cpp failed to load model '{}': {e}",
                spec.path.display()
            ))
        })?;
        if requested > 0 {
            // llama.cpp itself offloads zero layers when no GPU
            // device exists, so this line only says what FALCON
            // asked for; the real count is in the llama.cpp log.
            tracing::info!(
                "loaded model '{}' with {requested} GPU layers requested",
                spec.path.display()
            );
        }
        let file_size_bytes = std::fs::metadata(&spec.path).map(|m| m.len()).unwrap_or(0);
        let handle = ModelHandle(self.next_handle.fetch_add(1, Ordering::SeqCst));
        self.lock_models().insert(
            handle,
            LoadedModel {
                context: None,
                embed_context: None,
                context_threads: None,
                context_threads_batch: None,
                context_flash_attn: false,
                kv_prefix: generate::KvPrefix::default(),
                model,
                spec: spec.clone(),
                file_size_bytes,
            },
        );
        Ok(handle)
    }

    fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
        // Bind the removal first so the map lock is released
        // before waiting below (see `generate`).
        let removed = self.lock_models().remove(&handle).is_some();
        if removed {
            return Ok(());
        }
        // The model may be out on a worker that has finished but
        // not yet put it back. Wait for the handoff, then retry.
        self.wait_for_model(handle)?;
        if self.lock_models().remove(&handle).is_some() {
            Ok(())
        } else {
            Err(FalconError::Internal(format!(
                "unknown model handle {}",
                handle.0
            )))
        }
    }

    fn generate(
        &mut self,
        handle: ModelHandle,
        req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        if req.prompt.trim().is_empty() && req.chat_messages.is_empty() {
            return Err(FalconError::Internal(
                "prompt must not be empty".to_string(),
            ));
        }
        if req.max_tokens == 0 {
            return Err(FalconError::Internal(
                "max_tokens must be at least 1".to_string(),
            ));
        }
        // Bind the removal to a variable first: the map lock must
        // be released before waiting below, or the worker could
        // never put the model back while this thread waits for it.
        let loaded = self.lock_models().remove(&handle);
        let loaded = match loaded {
            Some(loaded) => loaded,
            None => {
                // The model may be out on a worker that has finished
                // but not yet put it back. Wait for the handoff,
                // then retry once.
                self.wait_for_model(handle)?;
                match self.lock_models().remove(&handle) {
                    Some(loaded) => loaded,
                    None => {
                        return Err(FalconError::Internal(format!(
                            "unknown model handle {}",
                            handle.0
                        )));
                    }
                }
            }
        };
        // A conversation renders through the model's own chat
        // template before the worker starts. On failure the model
        // goes back in the map, so a bad template does not lose it.
        let mut req = req.clone();
        if !req.chat_messages.is_empty() {
            match generate::render_chat_template(&loaded.model, &req.chat_messages) {
                Ok(prompt) => {
                    req.prompt = prompt;
                    req.chat_messages = Vec::new();
                }
                Err(e) => {
                    self.lock_models().insert(handle, loaded);
                    return Err(e);
                }
            }
        }
        // Prompt fit is checked here, before the worker starts,
        // not only inside it: an error raised on the worker
        // thread is only logged, and the stream then just closes,
        // so the API would answer 200 with an empty completion
        // instead of the 400 the client needs. The worker keeps
        // its own check as well (see `generate::run`), for
        // callers that reach it directly.
        if let Err(e) = check_prompt_fit(&loaded.model, &req, loaded.spec.context_tokens) {
            self.lock_models().insert(handle, loaded);
            return Err(e);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = Arc::clone(&self.loaded);
        let busy = Arc::clone(&self.busy);
        if let Ok(mut set) = busy.0.lock() {
            set.insert(handle);
        }
        // The model runs on a worker thread so the caller can drain
        // the stream lazily. The model goes back in the map when the
        // thread finishes, whatever the outcome, and the handle
        // leaves the busy set only after it is back in the map.
        std::thread::spawn(move || {
            let mut loaded = loaded;
            let result = generate_with_context(&mut loaded, &req, &tx);
            if let Err(e) = &result {
                // The stream already started, so this failure has
                // to travel on it: without an error event the
                // caller sees a stream that just closed and can
                // mistake partial text for a finished reply.
                let message = match e {
                    FalconError::Internal(text) | FalconError::InvalidRequest(text) => text.clone(),
                    other => other.to_string(),
                };
                let _ = tx.send(GenerationEvent::Error { message });
                tracing::warn!("llama.cpp generation failed: {e}");
            }
            if let Ok(mut map) = shared.lock() {
                map.insert(handle, loaded);
            }
            if let Ok(mut set) = busy.0.lock() {
                set.remove(&handle);
            }
            busy.1.notify_all();
        });
        Ok(GenerationStream::new(rx))
    }

    fn embed(&mut self, handle: ModelHandle, texts: &[String]) -> Result<EmbeddingResult> {
        if texts.is_empty() {
            return Err(FalconError::invalid_request(
                "at least one text is required",
            ));
        }
        // Same handoff as `generate`: take the model out of the
        // map, run synchronously on this thread, put it back on
        // every path out, so a failed embed never loses the model.
        // A generation worker holding the model is waited for
        // first, up to 30 seconds.
        let loaded = self.lock_models().remove(&handle);
        let mut loaded = match loaded {
            Some(loaded) => loaded,
            None => {
                self.wait_for_model(handle)?;
                match self.lock_models().remove(&handle) {
                    Some(loaded) => loaded,
                    None => {
                        return Err(FalconError::Internal(format!(
                            "unknown model handle {}",
                            handle.0
                        )));
                    }
                }
            }
        };
        let result = (|| {
            ensure_embed_context(&mut loaded)?;
            let ctx = loaded.embed_context.as_mut().unwrap();
            embed::run(&loaded.model, ctx, texts)
        })();
        // The embedding context is dropped between calls, not held
        // for the loaded model's lifetime: a second full-n_ctx
        // context costs about 310 MiB of compute buffer at 4096,
        // and holding it after one embedding leaves that memory
        // committed until unload. Creating it again costs one
        // context allocation on the next embedding call.
        loaded.embed_context = None;
        self.lock_models().insert(handle, loaded);
        result
    }

    fn apply_chat_template(
        &mut self,
        handle: ModelHandle,
        messages: &[ChatMessage],
    ) -> Result<String> {
        {
            let models = self.lock_models();
            if let Some(loaded) = models.get(&handle) {
                return generate::render_chat_template(&loaded.model, messages);
            }
        }
        // As in `generate`: the model may be out on a worker that
        // has finished but not yet put it back.
        self.wait_for_model(handle)?;
        let models = self.lock_models();
        let loaded = models
            .get(&handle)
            .ok_or_else(|| FalconError::Internal(format!("unknown model handle {}", handle.0)))?;
        generate::render_chat_template(&loaded.model, messages)
    }

    fn tokenize(&mut self, handle: ModelHandle, text: &str) -> Result<Vec<Token>> {
        // Tokenizing needs the model, not a context: the vocab
        // lives on the model, so no context is created here.
        let models = self.lock_models();
        match models.get(&handle) {
            Some(loaded) => Ok(tokenize_with(&loaded.model, text)),
            None => {
                drop(models);
                // As in `generate`: the model may be out on a
                // worker that has finished but not yet put it
                // back.
                self.wait_for_model(handle)?;
                let models = self.lock_models();
                let loaded = models.get(&handle).ok_or_else(|| {
                    FalconError::Internal(format!("unknown model handle {}", handle.0))
                })?;
                Ok(tokenize_with(&loaded.model, text))
            }
        }
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        // The one number this backend knows for sure: the size of the
        // model files it has loaded. llama.cpp's own usage (KV cache,
        // compute buffers) is not reported as a guess.
        let used_bytes = self.lock_models().values().map(|m| m.file_size_bytes).sum();
        BackendMemoryReport {
            used_bytes,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.lock_models().clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ModelFormat;

    fn spec(path: std::path::PathBuf) -> ModelSpec {
        ModelSpec {
            path,
            format: ModelFormat::Gguf,
            context_tokens: 2048,
            gpu_layers: None,
        }
    }

    #[test]
    fn missing_model_returns_io_error_not_panic() {
        let mut backend = LlamaCppBackend::new().unwrap();
        let err = backend
            .load_model(&spec(std::path::PathBuf::from("/no/such/model.gguf")))
            .unwrap_err();
        assert!(
            matches!(err, FalconError::Io { .. }),
            "expected an I/O error, got {err}"
        );
        // The backend is still usable after the failed load.
        assert!(backend.unload_model(ModelHandle(99)).is_err());
        assert!(
            backend
                .generate(ModelHandle(99), &GenerationRequest::default())
                .is_err()
        );
        assert!(backend.shutdown().is_ok());
        assert!(backend.shutdown().is_ok());
    }

    #[test]
    fn second_backend_shares_the_one_process_backend() {
        // init is once per process; constructing a second adapter
        // must still work.
        assert!(LlamaCppBackend::new().is_ok());
        assert!(LlamaCppBackend::new().is_ok());
    }

    #[test]
    fn capabilities_report_gguf_streaming_and_cancellation() {
        let backend = LlamaCppBackend::new().unwrap();
        assert!(backend.capabilities().formats.contains(&ModelFormat::Gguf));
        assert!(backend.capabilities().streaming);
        assert!(backend.capabilities().cancellation);
        assert!(backend.health().is_usable());
        assert_eq!(backend.id(), BackendId::new("llama-cpp"));
        assert_eq!(backend.kind(), BackendKind::Cpu);
    }
}
