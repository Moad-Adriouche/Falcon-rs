//! Load-time memory estimation. Every number here is an
//! *estimate*: the inputs it came from are recorded on the result,
//! and the assumptions are written down next to the code that uses
//! them, so a wrong estimate can be traced and corrected.
//!
//! What is exact: the model file size, read from the filesystem.
//! What is assumed: KV cache per token, backend overhead, and the
//! compute scratch buffer. The defaults are conservative for small
//! models on CPU; callers that know a model better can override
//! `kv_bytes_per_token` in the inputs.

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
/// Scratch buffer per batch token during prompt processing.
/// Labelled as an estimate.
pub const DEFAULT_COMPUTE_BYTES_PER_TOKEN: u64 = 4 * 1024;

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
    /// Tokens processed in one batch. 0 means "no batch work".
    pub batch_tokens: u32,
    /// GPU layers requested. `None` or `Some(0)` means CPU-only.
    pub gpu_layers: Option<u32>,
    /// Fraction of the weights offloaded to the GPU, 0.0-1.0.
    /// `None` means unknown: VRAM is then not estimated at all and
    /// RAM keeps the full weights, the conservative answer.
    pub gpu_offload_fraction: Option<f32>,
    /// KV cache bytes per token. `None` uses the default above.
    pub kv_bytes_per_token: Option<u64>,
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
    let kv_per_token = inputs
        .kv_bytes_per_token
        .unwrap_or(DEFAULT_KV_BYTES_PER_TOKEN);
    let kv_bytes = kv_per_token.saturating_mul(inputs.context_tokens as u64);
    let compute_bytes = DEFAULT_COMPUTE_BYTES_PER_TOKEN.saturating_mul(inputs.batch_tokens as u64);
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
        .sum();
    MemoryEstimate {
        is_estimate: true,
        ram_bytes,
        vram_bytes: weights_vram,
        inputs: inputs.clone(),
        components,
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
        // RAM is weights kept + kv + compute + overhead.
        assert_eq!(
            est.ram_bytes,
            500_000 + 2048 * DEFAULT_KV_BYTES_PER_TOKEN + 512 * 4096 + 64 * 1024 * 1024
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
