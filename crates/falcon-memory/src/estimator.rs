//! Load-time memory estimation. Every number here is an
//! *estimate*: the inputs it came from are recorded on the result,
//! and the assumptions are written down next to the code that uses
//! them, so a wrong estimate can be traced and corrected.
//!
//! What is exact: the model file size, read from the filesystem.
//! What is assumed: KV cache per token, backend overhead, and the
//! compute scratch buffer. The compute reserve is anchored to
//! the one measured buffer size on record and scaled by the
//! micro-batch the backend will really create (see
//! `compute_reserve_bytes`); it is still an estimate, and a
//! bigger model will have a bigger buffer than the anchor.
//! Callers that know a model better can override
//! `kv_bytes_per_token` in the inputs. That override is the
//! f16 price (both K and V at 2 bytes per element, the
//! backend default); `cache_type_k` / `cache_type_v` in the
//! inputs reprice it from the ggml block table below, so a
//! quantized KV cache is admitted at its real size instead
//! of the f16 size.

/// KV cache bytes per context token, used when the caller does not
/// supply one. 128 KiB covers roughly a 24-32 layer model with a
/// 1024-2048 hidden size in fp16 KV (2 * layers * hidden * 2
/// bytes). It is a conservative fallback, not a measured figure:
/// callers that read the GGUF header pass the computed value
/// instead (layers x KV heads x head dim x 2 bytes x 2 for K and
/// V). The real Qwen2.5-0.5B needs 12,288 bytes per token from its
/// header (24 layers x 2 KV heads x 64 dim), about a tenth of this
/// default, so the default overestimates it by about 10x;
/// overestimating is the safe direction for a budget check.
pub const DEFAULT_KV_BYTES_PER_TOKEN: u64 = 128 * 1024;
/// Fixed backend overhead per loaded model: context structures,
/// sampler state, and bookkeeping. A round number, labelled as an
/// estimate; the real llama.cpp overhead is in this range for small
/// models and well below it for the weights themselves.
pub const DEFAULT_BACKEND_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;
/// Measured llama.cpp compute buffer at micro-batch 512:
/// 309.52 MiB, recorded next to the `n_ubatch` setting in the
/// llama.cpp backend (`crates/falcon-backends/src/llama_cpp/mod.rs`,
/// `ensure_context`). This is the only measured anchor on
/// record; the reserve below scales it, it does not invent a
/// second measurement. The old flat 4 KiB per batch token
/// reserved about 2 MiB at batch 512, roughly 150x under the
/// measured buffer, so admission could promise RAM the load
/// then took anyway.
pub const MEASURED_COMPUTE_BUFFER_BYTES: u64 = 324_555_244;
/// Micro-batch the measured buffer above was recorded at.
pub const MEASURED_COMPUTE_UBATCH: u32 = 512;
/// Largest micro-batch the backend creates: `n_ubatch` is
/// `min(context_tokens, 2048)` in `ensure_context`, matching
/// the llama.cpp `n_batch` default of 2048. Mirrored here so
/// the estimator prices the context that will really exist,
/// even when a caller passes a smaller `batch_tokens`.
pub const MAX_UBATCH: u32 = 2048;
/// Compute reserve per micro-batch token: the measured buffer
/// divided by its micro-batch, rounded up so the reserve at
/// 512 never falls below the measurement. Scaling is linear
/// in the micro-batch, which is the defensible reading of a
/// single anchor: activation and attention scratch grow with
/// the tokens in flight. It does not model the context-size
/// part of attention scratch separately, because one anchor
/// cannot separate the two; treat the result as a floor for
/// larger models and contexts, not an exact figure.
pub const DEFAULT_COMPUTE_BYTES_PER_TOKEN: u64 =
    MEASURED_COMPUTE_BUFFER_BYTES.div_ceil(MEASURED_COMPUTE_UBATCH as u64);

/// The micro-batch a load will really run, for pricing its
/// compute buffer. `batch_tokens` 0 means no batch work and
/// prices no buffer (the dummy inputs in reservation tests
/// rely on that). Otherwise the backend creates the context
/// with `n_ubatch = min(context_tokens, MAX_UBATCH)`
/// whatever smaller batch a caller estimated with, so the
/// effective value is the larger of the caller's batch and
/// that backend micro-batch. A caller that states a batch
/// above the cap (an embedding estimate pricing two contexts
/// at once, or `falcon estimate --batch`) keeps its larger
/// number.
pub fn effective_ubatch(context_tokens: u32, batch_tokens: u32) -> u32 {
    if batch_tokens == 0 {
        return 0;
    }
    batch_tokens.max(context_tokens.min(MAX_UBATCH))
}

/// Compute-buffer reserve for one context at `ubatch`
/// micro-batch tokens: the measured anchor scaled linearly.
/// At 512 this is the measured 309.52 MiB (within rounding);
/// at the 2048 cap it is about 1238 MiB, where the old flat
/// rate reserved 8 MiB.
pub fn compute_reserve_bytes(ubatch: u32) -> u64 {
    DEFAULT_COMPUTE_BYTES_PER_TOKEN.saturating_mul(ubatch as u64)
}

/// Largest micro-batch whose compute reserve fits
/// `compute_budget_bytes`, for a context of
/// `context_tokens`: the adaptive cap a planner applies when
/// RAM is tight, trading prompt-processing width for a load
/// that fits instead of a refusal. Never above the backend
/// cap for the context; 0 means even a one-token micro-batch
/// does not fit the budget, so the planner should refuse or
/// shrink the context. The backend applies this cap when
/// it creates the context (from the request's compute
/// budget, or the floor-tier budget below), and the
/// estimator prices the same capped width when the inputs
/// carry the budget, so admission and creation agree.
pub fn max_ubatch_for_compute_budget(context_tokens: u32, compute_budget_bytes: u64) -> u32 {
    let cap = context_tokens.min(MAX_UBATCH);
    let affordable = compute_budget_bytes / DEFAULT_COMPUTE_BYTES_PER_TOKEN;
    cap.min(affordable.min(u32::MAX as u64) as u32)
}

/// One KV cache element type and its ggml block layout:
/// `block_bytes` stored per `block_elements` elements. The
/// quantized types carry a scale (and for the _1 types a
/// minimum) per 32-element block, which is why q8_0 is
/// 34/32 bytes per element and not 1: pricing it as 1 byte
/// would under-reserve by about 6 percent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheTypePrice {
    /// ggml type name, as `cache_type_k` / `cache_type_v`
    /// carry it (the API validates against this set).
    pub name: &'static str,
    /// Elements per stored block.
    pub block_elements: u32,
    /// Bytes stored per block, scales included.
    pub block_bytes: u64,
}

/// Prices for every KV cache type the backend accepts, in
/// the API's allowed-set order. f32/f16/bf16 are unquantized
/// (block of one element); the rest are ggml block formats:
/// q8_0 is an f16 scale plus 32 int8, q4_0/iq4_nl an f16
/// scale plus 16 packed nibbles, q4_1 adds an f16 minimum,
/// q5_0/q5_1 add 4 bytes of high bits (q5_1 also the
/// minimum).
pub const KV_CACHE_TYPE_PRICES: [KvCacheTypePrice; 9] = [
    KvCacheTypePrice {
        name: "f32",
        block_elements: 1,
        block_bytes: 4,
    },
    KvCacheTypePrice {
        name: "f16",
        block_elements: 1,
        block_bytes: 2,
    },
    KvCacheTypePrice {
        name: "bf16",
        block_elements: 1,
        block_bytes: 2,
    },
    KvCacheTypePrice {
        name: "q8_0",
        block_elements: 32,
        block_bytes: 34,
    },
    KvCacheTypePrice {
        name: "q4_0",
        block_elements: 32,
        block_bytes: 18,
    },
    KvCacheTypePrice {
        name: "q4_1",
        block_elements: 32,
        block_bytes: 20,
    },
    KvCacheTypePrice {
        name: "iq4_nl",
        block_elements: 32,
        block_bytes: 18,
    },
    KvCacheTypePrice {
        name: "q5_0",
        block_elements: 32,
        block_bytes: 22,
    },
    KvCacheTypePrice {
        name: "q5_1",
        block_elements: 32,
        block_bytes: 24,
    },
];

/// Price for one cache type name. `None` (unset) and any
/// name the backend does not know price as f16, because
/// that is what the backend then creates: its type map
/// returns `None` for an unknown name and leaves the f16
/// default. Pricing an unknown name as anything smaller
/// would under-reserve against the context that really
/// gets built. Matching is exact, like the backend map;
/// the API normalises case before the value gets here.
pub fn kv_cache_type_price(name: Option<&str>) -> KvCacheTypePrice {
    let f16 = KV_CACHE_TYPE_PRICES[1];
    match name {
        Some(name) => KV_CACHE_TYPE_PRICES
            .iter()
            .copied()
            .find(|price| price.name == name)
            .unwrap_or(f16),
        None => f16,
    }
}

/// Bytes for one side (K or V) of `elements` KV elements
/// per token at `price`, rounded up to whole blocks.
fn kv_side_bytes(elements: u64, price: KvCacheTypePrice) -> u64 {
    elements
        .div_ceil(price.block_elements as u64)
        .saturating_mul(price.block_bytes)
}

/// KV bytes per token when K and V use `cache_type_k` /
/// `cache_type_v`, derived from the f16 price
/// `f16_bytes_per_token` (K and V at 2 bytes per element,
/// which is what the GGUF-header figure and
/// `DEFAULT_KV_BYTES_PER_TOKEN` both are). Each side holds
/// a quarter of the f16 bytes in elements (half the bytes
/// for one side, 2 bytes per element), repriced at its
/// block rate and rounded up.
///
/// Exact when the head dimension is a multiple of the
/// 32-element block (64 and 128, the common cases), so
/// every stored row is whole blocks. For a head dimension
/// that is not, llama.cpp pads each row to whole blocks
/// and this scaled price sits slightly under the real
/// cache; `kv_bytes_per_token_for_geometry` prices that
/// case exactly for callers that know the geometry.
pub fn kv_bytes_per_token_for_cache_types(
    f16_bytes_per_token: u64,
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
) -> u64 {
    let elements_per_side = f16_bytes_per_token.div_ceil(4);
    kv_side_bytes(elements_per_side, kv_cache_type_price(cache_type_k)).saturating_add(
        kv_side_bytes(elements_per_side, kv_cache_type_price(cache_type_v)),
    )
}

/// Exact KV bytes per token from model geometry: each of
/// the `layers * kv_heads` rows per token holds `head_dim`
/// elements, stored in whole ggml blocks, for K and for V.
/// At f16/f16 this is `layers * kv_heads * head_dim * 4`,
/// the GGUF-header figure.
pub fn kv_bytes_per_token_for_geometry(
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
) -> u64 {
    let rows = (layers as u64).saturating_mul(kv_heads as u64);
    let side = |price: KvCacheTypePrice| rows.saturating_mul(kv_side_bytes(head_dim as u64, price));
    side(kv_cache_type_price(cache_type_k)).saturating_add(side(kv_cache_type_price(cache_type_v)))
}

/// Total RAM below which a machine is floor tier for
/// compute-buffer purposes: under 6 GiB reported, the same
/// boundary the hardware suggestion uses for its floor
/// tier (a nominal 4 GB machine reports about 3.7 GiB, a
/// nominal 8 GB one about 7.8 GiB, so 6 GiB separates the
/// classes without touching either).
pub const FLOOR_TIER_MAX_TOTAL_RAM_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Compute-buffer budget on a floor-tier machine: the
/// measured anchor itself, so the adaptive cap holds the
/// micro-batch at 512 (the upstream llama.cpp default)
/// instead of 2048. At the estimator's linear rate that
/// reserves about 310 MiB of compute buffer instead of
/// about 1238 MiB, trading prompt-processing width (more,
/// narrower prompt chunks; single-token generation is
/// unaffected) for a load that fits beside the OS on
/// 4 GB. It is a budget for the reserve, not a measured
/// RSS saving: the real buffer depends on the model.
pub const FLOOR_COMPUTE_BUDGET_BYTES: u64 =
    DEFAULT_COMPUTE_BYTES_PER_TOKEN * MEASURED_COMPUTE_UBATCH as u64;

/// The compute budget a machine with `total_ram_bytes`
/// gets by default: `Some(FLOOR_COMPUTE_BUDGET_BYTES)` on
/// floor tier, `None` above it, where the backend keeps
/// its full `min(context, MAX_UBATCH)` micro-batch and
/// nothing about the load changes.
pub fn compute_budget_for_total_ram(total_ram_bytes: u64) -> Option<u64> {
    if total_ram_bytes > 0 && total_ram_bytes < FLOOR_TIER_MAX_TOTAL_RAM_BYTES {
        Some(FLOOR_COMPUTE_BUDGET_BYTES)
    } else {
        None
    }
}

/// Everything an estimate is built from. All fields are recorded on
/// the result, so two estimates for the same inputs are comparable.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateInputs {
    /// Model file size in bytes. Exact, from the filesystem.
    pub file_size_bytes: u64,
    /// Model architecture from the GGUF header, when known.
    pub architecture: Option<String>,
    /// Quantization label from the GGUF header, when known.
    pub quantization: Option<String>,
    /// Context window the load asks for, in tokens.
    pub context_tokens: u32,
    /// Tokens processed in one batch, as the caller states
    /// it. 0 means "no batch work". The compute reserve
    /// prices `effective_ubatch(context_tokens, batch_tokens)`,
    /// capped by `compute_budget_bytes` when set, so stating
    /// a batch below the backend micro-batch does not
    /// under-reserve the buffer.
    pub batch_tokens: u32,
    /// GPU layers requested. `None` or `Some(0)` means CPU-only.
    pub gpu_layers: Option<u32>,
    /// Fraction of the weights offloaded to the GPU, 0.0-1.0.
    /// `None` means unknown: VRAM is then not estimated at all and
    /// RAM keeps the full weights, the conservative answer.
    pub gpu_offload_fraction: Option<f32>,
    /// KV cache bytes per token at f16 (K and V, 2 bytes
    /// per element). `None` uses the default above. When
    /// `cache_type_k` / `cache_type_v` name a different
    /// element type, this f16 figure is repriced from the
    /// block table; it is never already-quantized bytes.
    pub kv_bytes_per_token: Option<u64>,
    /// KV cache element type for K, as the load requests
    /// it (ggml type name). `None` is the backend default,
    /// f16. An unknown name also prices as f16, matching
    /// the context the backend then creates.
    pub cache_type_k: Option<String>,
    /// KV cache element type for V, as `cache_type_k`.
    pub cache_type_v: Option<String>,
    /// Budget for the compute-buffer reserve, in bytes.
    /// `None` prices the full backend micro-batch
    /// (`min(context, MAX_UBATCH)`), the historical
    /// behaviour. `Some(budget)` caps the priced
    /// micro-batch at `max_ubatch_for_compute_budget`, the
    /// same cap the backend applies at context creation,
    /// so a floor-tier load is admitted at the width it
    /// will really run. Inputs that describe more than one
    /// context at once (the doubled embedding estimate)
    /// need the budget multiplied to match.
    pub compute_budget_bytes: Option<u64>,
}

/// One named part of an estimate, with its byte count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EstimateComponent {
    pub name: &'static str,
    pub bytes: u64,
}

/// A load-time memory estimate. `ram_bytes` is the sum of the
/// components; `vram_bytes` is `None` when VRAM cannot be estimated
/// (offload requested but the fraction is unknown), never a guess.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEstimate {
    /// Always true: this is an estimate, not a measurement.
    pub is_estimate: bool,
    /// RAM the load is expected to need, in bytes.
    pub ram_bytes: u64,
    /// VRAM the load is expected to need, or `None` when unknown.
    pub vram_bytes: Option<u64>,
    /// The inputs this estimate came from.
    pub inputs: EstimateInputs,
    /// Breakdown, in the order the parts were added.
    pub components: Vec<EstimateComponent>,
    /// KV bytes per token actually priced, after the cache
    /// types repriced the f16 input. Recorded so a caller
    /// can show the quantized figure, not just the total.
    pub kv_bytes_per_token: u64,
    /// Micro-batch width actually priced for the compute
    /// reserve, after any compute budget capped it. 0 with
    /// batch work requested means the budget fits no
    /// micro-batch at all: the planner should refuse the
    /// load instead of admitting it with no compute buffer
    /// reserved.
    pub ubatch: u32,
}

/// Fraction of the weights a layer offload moves off RAM.
///
/// Only meaningful when the GPU has known dedicated VRAM: on a
/// shared-memory GPU the weights stay in system RAM, so the
/// fraction is `None` and the estimate keeps the full weights in
/// RAM. `None` also when the layer count is unknown or zero, or
/// when no layers are offloaded. Never a guess: the caller must
/// know the total layer count and that dedicated VRAM exists.
pub fn offload_fraction(layers: u32, total_layers: u32, dedicated_vram_known: bool) -> Option<f32> {
    if !dedicated_vram_known || total_layers == 0 || layers == 0 {
        return None;
    }
    Some((layers.min(total_layers) as f32) / (total_layers as f32))
}

/// Estimate the memory a model load needs.
///
/// RAM = weights + KV cache + compute scratch + backend overhead.
/// Weights move to VRAM only when the caller supplies an offload
/// fraction; without it, RAM keeps the full weights and VRAM is
/// `None`. A `gpu_layers` of `Some(0)` or `None` is CPU-only.
pub fn estimate(inputs: &EstimateInputs) -> MemoryEstimate {
    let kv_f16_per_token = inputs
        .kv_bytes_per_token
        .unwrap_or(DEFAULT_KV_BYTES_PER_TOKEN);
    let kv_per_token = kv_bytes_per_token_for_cache_types(
        kv_f16_per_token,
        inputs.cache_type_k.as_deref(),
        inputs.cache_type_v.as_deref(),
    );
    let kv_bytes = kv_per_token.saturating_mul(inputs.context_tokens as u64);
    let mut ubatch = effective_ubatch(inputs.context_tokens, inputs.batch_tokens);
    if let Some(budget) = inputs.compute_budget_bytes {
        if ubatch > 0 {
            ubatch = ubatch.min(max_ubatch_for_compute_budget(inputs.context_tokens, budget));
        }
    }
    let compute_bytes = compute_reserve_bytes(ubatch);
    let overhead = DEFAULT_BACKEND_OVERHEAD_BYTES;

    let offloaded = inputs.gpu_layers.unwrap_or(0) > 0;
    let (weights_ram, weights_vram) = match (offloaded, inputs.gpu_offload_fraction) {
        (true, Some(fraction)) => {
            let fraction = fraction.clamp(0.0, 1.0);
            let vram = (inputs.file_size_bytes as f64 * fraction as f64) as u64;
            (inputs.file_size_bytes.saturating_sub(vram), Some(vram))
        }
        _ => (inputs.file_size_bytes, None),
    };

    let mut components = vec![
        EstimateComponent {
            name: "weights",
            bytes: weights_ram,
        },
        EstimateComponent {
            name: "kv_cache",
            bytes: kv_bytes,
        },
        EstimateComponent {
            name: "compute",
            bytes: compute_bytes,
        },
        EstimateComponent {
            name: "backend_overhead",
            bytes: overhead,
        },
    ];
    // A CPU-only load has no VRAM component; an offloaded load
    // keeps the VRAM part visible in the breakdown too.
    if let Some(vram) = weights_vram {
        components.push(EstimateComponent {
            name: "weights_vram",
            bytes: vram,
        });
    }
    let ram_bytes = components
        .iter()
        .filter(|c| c.name != "weights_vram")
        .map(|c| c.bytes)
        .fold(0u64, |acc, b| acc.saturating_add(b));
    MemoryEstimate {
        is_estimate: true,
        ram_bytes,
        vram_bytes: weights_vram,
        inputs: inputs.clone(),
        components,
        kv_bytes_per_token: kv_per_token,
        ubatch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(file_size_bytes: u64, context_tokens: u32) -> EstimateInputs {
        EstimateInputs {
            file_size_bytes,
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_K_M".to_string()),
            context_tokens,
            batch_tokens: 512,
            gpu_layers: None,
            gpu_offload_fraction: None,
            kv_bytes_per_token: None,
            cache_type_k: None,
            cache_type_v: None,
            compute_budget_bytes: None,
        }
    }

    #[test]
    fn weights_are_exact_and_kv_scales_with_context() {
        let small = estimate(&inputs(100, 1024));
        let large = estimate(&inputs(100, 4096));
        assert_eq!(small.components[0].bytes, 100);
        assert!(large.ram_bytes > small.ram_bytes);
        // KV grows 4x with context; the rest is unchanged.
        assert_eq!(large.components[1].bytes, small.components[1].bytes * 4);
        assert!(small.is_estimate);
        assert_eq!(small.vram_bytes, None);
        assert_eq!(small.inputs, inputs(100, 1024));
    }

    #[test]
    fn cpu_only_load_has_no_vram_estimate() {
        let est = estimate(&inputs(1_000_000, 2048));
        assert_eq!(est.vram_bytes, None);
        assert!(est.components.iter().all(|c| c.name != "weights_vram"));
    }

    #[test]
    fn offload_without_a_fraction_keeps_weights_in_ram() {
        let mut in_ = inputs(1_000_000, 2048);
        in_.gpu_layers = Some(12);
        let est = estimate(&in_);
        assert_eq!(est.vram_bytes, None);
        assert_eq!(est.components[0].bytes, 1_000_000);
    }

    #[test]
    fn offload_with_a_fraction_splits_weights() {
        let mut in_ = inputs(1_000_000, 2048);
        in_.gpu_layers = Some(12);
        in_.gpu_offload_fraction = Some(0.5);
        let est = estimate(&in_);
        assert_eq!(est.vram_bytes, Some(500_000));
        assert_eq!(est.components[0].bytes, 500_000);
        // RAM is weights kept + kv + compute + overhead. The
        // context is 2048, so the backend micro-batch is
        // 2048 even though the stated batch is 512.
        assert_eq!(
            est.ram_bytes,
            500_000
                + 2048 * DEFAULT_KV_BYTES_PER_TOKEN
                + compute_reserve_bytes(2048)
                + 64 * 1024 * 1024
        );
    }

    #[test]
    fn offload_fraction_needs_dedicated_vram_and_a_layer_count() {
        assert_eq!(offload_fraction(12, 24, true), Some(0.5));
        assert_eq!(offload_fraction(24, 24, true), Some(1.0));
        // More layers than exist means all of them.
        assert_eq!(offload_fraction(99, 24, true), Some(1.0));
        // Shared-memory GPU: weights stay in RAM, no VRAM split.
        assert_eq!(offload_fraction(12, 24, false), None);
        assert_eq!(offload_fraction(0, 24, true), None);
        assert_eq!(offload_fraction(12, 0, true), None);
    }

    #[test]
    fn compute_reserve_matches_the_measured_anchor_at_512() {
        // 309.52 MiB measured at micro-batch 512. The reserve
        // must cover it, and stay within a KiB of it: this is
        // an anchor, not a padded guess.
        let reserve = compute_reserve_bytes(512);
        assert!(reserve >= MEASURED_COMPUTE_BUFFER_BYTES, "{reserve}");
        assert!(reserve - MEASURED_COMPUTE_BUFFER_BYTES < 1024, "{reserve}");
        // The old flat rate reserved 2 MiB here.
        assert!(reserve > 100 * 512 * 4096);
    }

    #[test]
    fn compute_reserve_scales_with_the_micro_batch() {
        assert_eq!(compute_reserve_bytes(0), 0);
        assert_eq!(compute_reserve_bytes(256) * 2, compute_reserve_bytes(512));
        assert_eq!(compute_reserve_bytes(1024), compute_reserve_bytes(512) * 2);
        // At the 2048 cap: about 1238 MiB, four anchors.
        assert_eq!(compute_reserve_bytes(2048), compute_reserve_bytes(512) * 4);
        let mib = compute_reserve_bytes(2048) as f64 / (1024.0 * 1024.0);
        assert!((mib - 1238.08).abs() < 0.01, "{mib}");
    }

    #[test]
    fn effective_ubatch_mirrors_the_backend_context() {
        // Backend: n_ubatch = min(context, 2048). A caller
        // stating batch 512 at context 4096 still gets a
        // 2048 micro-batch context, so that is what is priced.
        assert_eq!(effective_ubatch(4096, 512), 2048);
        assert_eq!(effective_ubatch(2048, 512), 2048);
        assert_eq!(effective_ubatch(1024, 512), 1024);
        assert_eq!(effective_ubatch(512, 512), 512);
        assert_eq!(effective_ubatch(256, 512), 512);
        // No batch work prices no buffer, whatever the context.
        assert_eq!(effective_ubatch(4096, 0), 0);
        assert_eq!(effective_ubatch(0, 0), 0);
        // A stated batch above the cap is kept: an embedding
        // estimate prices two contexts in one set of inputs.
        assert_eq!(effective_ubatch(8192, 2560), 2560);
    }

    #[test]
    fn estimate_prices_the_real_micro_batch_not_the_stated_batch() {
        // The load paths state batch 512 at context 4096.
        // Before, that reserved 2 MiB of compute; the context
        // really created runs micro-batch 2048.
        let est = estimate(&inputs(100, 4096));
        assert_eq!(est.components[2].name, "compute");
        assert_eq!(est.components[2].bytes, compute_reserve_bytes(2048));
        // A small context keeps the smaller buffer.
        let small = estimate(&inputs(100, 512));
        assert_eq!(small.components[2].bytes, compute_reserve_bytes(512));
        // No batch work, no buffer.
        let mut idle = inputs(100, 4096);
        idle.batch_tokens = 0;
        assert_eq!(estimate(&idle).components[2].bytes, 0);
    }

    #[test]
    fn ubatch_cap_fits_the_compute_budget() {
        // Budget for exactly the measured buffer: cap 512
        // even at a 4096 context.
        assert_eq!(
            max_ubatch_for_compute_budget(4096, compute_reserve_bytes(512)),
            512
        );
        // Half that budget, half the width.
        assert_eq!(
            max_ubatch_for_compute_budget(4096, compute_reserve_bytes(256)),
            256
        );
        // A generous budget keeps the backend cap for the
        // context, never above it.
        assert_eq!(max_ubatch_for_compute_budget(4096, u64::MAX), 2048);
        assert_eq!(max_ubatch_for_compute_budget(1024, u64::MAX), 1024);
        assert_eq!(max_ubatch_for_compute_budget(256, u64::MAX), 256);
        // A budget under one token of reserve fits nothing:
        // the planner refuses instead of loading.
        assert_eq!(max_ubatch_for_compute_budget(4096, 1024), 0);
        assert_eq!(max_ubatch_for_compute_budget(0, u64::MAX), 0);
        // The capped width always prices inside its budget.
        for budget_mib in [64u64, 128, 310, 512, 1024] {
            let budget = budget_mib * 1024 * 1024;
            let cap = max_ubatch_for_compute_budget(4096, budget);
            assert!(compute_reserve_bytes(cap) <= budget, "{budget_mib} MiB");
        }
    }

    #[test]
    fn kv_price_table_covers_the_allowed_set() {
        // The nine names the API validates, each with its
        // ggml block layout. Scales are in the block bytes:
        // q8_0 is 34 bytes per 32 elements, not 32.
        let names: Vec<&str> = KV_CACHE_TYPE_PRICES.iter().map(|p| p.name).collect();
        assert_eq!(
            names,
            [
                "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"
            ]
        );
        assert_eq!(kv_cache_type_price(Some("q8_0")).block_bytes, 34);
        assert_eq!(kv_cache_type_price(Some("q4_0")).block_bytes, 18);
        assert_eq!(kv_cache_type_price(None).name, "f16");
        // Unknown names price as f16: the backend leaves its
        // f16 default for them, so that is the real cache.
        assert_eq!(kv_cache_type_price(Some("q3_k")).name, "f16");
        assert_eq!(kv_cache_type_price(Some("Q8_0")).name, "f16");
    }

    #[test]
    fn quantized_kv_prices_from_the_f16_figure() {
        // Qwen2.5-0.5B f16 figure: 12,288 B/token (24 layers
        // x 2 KV heads x 64 head dim x 4). 3,072 elements per
        // side per token.
        let base = 12_288;
        let price = |k, v| kv_bytes_per_token_for_cache_types(base, k, v);
        assert_eq!(price(None, None), 12_288);
        assert_eq!(price(Some("f16"), Some("bf16")), 12_288);
        assert_eq!(price(Some("f32"), Some("f32")), 24_576);
        // q8_0 both sides: 2 x 3072 x 34/32.
        assert_eq!(price(Some("q8_0"), Some("q8_0")), 6_528);
        // Mixed: q8_0 K plus f16 V.
        assert_eq!(price(Some("q8_0"), None), 3_264 + 6_144);
        assert_eq!(price(Some("q4_0"), Some("q4_0")), 3_456);
        assert_eq!(price(Some("iq4_nl"), Some("iq4_nl")), 3_456);
        assert_eq!(price(Some("q4_1"), Some("q4_1")), 3_840);
        assert_eq!(price(Some("q5_0"), Some("q5_0")), 4_224);
        assert_eq!(price(Some("q5_1"), Some("q5_1")), 4_608);
        // Every quantized type is cheaper than f16, and the
        // ordering follows the block sizes.
        assert!(price(Some("q4_0"), Some("q4_0")) < price(Some("q5_1"), Some("q5_1")));
        assert!(price(Some("q5_1"), Some("q5_1")) < price(Some("q8_0"), Some("q8_0")));
        assert!(price(Some("q8_0"), Some("q8_0")) < base);
    }

    #[test]
    fn geometry_price_matches_scaled_price_and_pads_rows() {
        // Qwen2.5-0.5B geometry: head dim 64 is whole
        // blocks, so exact and scaled agree at every type.
        for name in ["f32", "f16", "q8_0", "q4_0", "q5_1"] {
            assert_eq!(
                kv_bytes_per_token_for_geometry(24, 2, 64, Some(name), Some(name)),
                kv_bytes_per_token_for_cache_types(12_288, Some(name), Some(name)),
                "{name}"
            );
        }
        assert_eq!(
            kv_bytes_per_token_for_geometry(24, 2, 64, None, None),
            12_288
        );
        // Head dim 80 pads to 3 blocks of 32 per row: exact
        // q8_0 is 2 sides x 48 rows x 3 x 34, above the
        // scaled price from the f16 figure (15,360).
        assert_eq!(
            kv_bytes_per_token_for_geometry(24, 2, 80, Some("q8_0"), Some("q8_0")),
            2 * 48 * 3 * 34
        );
        assert!(
            kv_bytes_per_token_for_geometry(24, 2, 80, Some("q8_0"), Some("q8_0"))
                > kv_bytes_per_token_for_cache_types(15_360, Some("q8_0"), Some("q8_0"))
        );
    }

    #[test]
    fn estimate_reprices_kv_for_cache_types() {
        // Context 4096, Qwen f16 figure, q8_0 both sides:
        // KV drops from 48 MiB to 25.5 MiB and the priced
        // per-token figure is recorded on the estimate.
        let mut in_ = inputs(100, 4096);
        in_.kv_bytes_per_token = Some(12_288);
        let f16 = estimate(&in_);
        assert_eq!(f16.kv_bytes_per_token, 12_288);
        assert_eq!(f16.components[1].bytes, 50_331_648);
        in_.cache_type_k = Some("q8_0".to_string());
        in_.cache_type_v = Some("q8_0".to_string());
        let q8 = estimate(&in_);
        assert_eq!(q8.kv_bytes_per_token, 6_528);
        assert_eq!(q8.components[1].bytes, 26_738_688);
        assert_eq!(f16.ram_bytes - q8.ram_bytes, 23_592_960);
        // The flat default reprices too: 128 KiB f16 is
        // 69,632 B/token at q8_0, 36,864 at q4_0.
        let mut flat = inputs(100, 1024);
        flat.cache_type_k = Some("q8_0".to_string());
        flat.cache_type_v = Some("q8_0".to_string());
        assert_eq!(estimate(&flat).kv_bytes_per_token, 69_632);
        flat.cache_type_k = Some("q4_0".to_string());
        flat.cache_type_v = Some("q4_0".to_string());
        assert_eq!(estimate(&flat).kv_bytes_per_token, 36_864);
        // No cache types: byte-identical to the old price.
        assert_eq!(
            estimate(&inputs(100, 1024)).kv_bytes_per_token,
            DEFAULT_KV_BYTES_PER_TOKEN
        );
    }

    #[test]
    fn floor_budget_caps_the_priced_ubatch() {
        // Floor tier is under 6 GiB reported; above it there
        // is no budget and nothing changes.
        assert_eq!(
            compute_budget_for_total_ram(4 * 1024 * 1024 * 1024),
            Some(FLOOR_COMPUTE_BUDGET_BYTES)
        );
        assert_eq!(
            compute_budget_for_total_ram(FLOOR_TIER_MAX_TOTAL_RAM_BYTES - 1),
            Some(FLOOR_COMPUTE_BUDGET_BYTES)
        );
        assert_eq!(
            compute_budget_for_total_ram(FLOOR_TIER_MAX_TOTAL_RAM_BYTES),
            None
        );
        assert_eq!(compute_budget_for_total_ram(16 * 1024 * 1024 * 1024), None);
        assert_eq!(compute_budget_for_total_ram(0), None);
        // The floor budget is the measured anchor, so the
        // cap it buys is exactly micro-batch 512.
        assert_eq!(
            max_ubatch_for_compute_budget(4096, FLOOR_COMPUTE_BUDGET_BYTES),
            MEASURED_COMPUTE_UBATCH
        );
        // Priced at context 4096: full width without a
        // budget, 512 with the floor budget, and the
        // compute component follows the capped width.
        let full = estimate(&inputs(100, 4096));
        assert_eq!(full.ubatch, 2048);
        assert_eq!(full.components[2].bytes, compute_reserve_bytes(2048));
        let mut floored = inputs(100, 4096);
        floored.compute_budget_bytes = Some(FLOOR_COMPUTE_BUDGET_BYTES);
        let capped = estimate(&floored);
        assert_eq!(capped.ubatch, 512);
        assert_eq!(capped.components[2].bytes, compute_reserve_bytes(512));
        assert_eq!(
            full.ram_bytes - capped.ram_bytes,
            compute_reserve_bytes(2048) - compute_reserve_bytes(512)
        );
        // A budget under one token prices ubatch 0, the
        // planner-refusal signal, not a silent full width.
        floored.compute_budget_bytes = Some(1024);
        let refused = estimate(&floored);
        assert_eq!(refused.ubatch, 0);
        assert_eq!(refused.components[2].bytes, 0);
        // No batch work stays no buffer, budget or not.
        floored.batch_tokens = 0;
        floored.compute_budget_bytes = Some(FLOOR_COMPUTE_BUDGET_BYTES);
        assert_eq!(estimate(&floored).ubatch, 0);
    }

    #[test]
    fn kv_override_is_recorded_and_used() {
        // 12,288 B/token is the Qwen2.5-0.5B figure computed from
        // its GGUF header (24 layers x 2 KV heads x 64 head dim
        // x 2 bytes x 2 for K and V).
        let mut in_ = inputs(100, 4096);
        in_.kv_bytes_per_token = Some(12_288);
        let est = estimate(&in_);
        assert_eq!(est.components[1].bytes, 4096 * 12_288);
        assert_eq!(est.inputs.kv_bytes_per_token, Some(12_288));
    }
}
