//! GPU offload policy: pure decisions about layer counts.
//!
//! No hardware access here; the caller supplies what it knows
//! (whether the backend found a usable GPU device, the requested
//! layers, the model's layer count) and gets a decision that names
//! its reason. A load that lands on CPU when the user asked for
//! GPU says why, in the log, instead of failing silently.
//!
//! What this module does not decide: whether a GPU device exists
//! at runtime (that is `falcon-hardware`), or how much VRAM a load
//! needs (that is `falcon-memory`).

/// Whether a GPU device is usable right now. This is a runtime
/// fact, not a build flag: llama.cpp reports offload support only
/// when it found a GPU or integrated GPU device. A Vulkan build
/// on a machine with no GPU device reports `CpuOnly`, and that is
/// correct: there is nothing to offload to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSupport {
    /// A GPU device is usable: the build has a GPU backend and
    /// llama.cpp found a GPU or integrated GPU device.
    Vulkan,
    /// No usable GPU device: either the build has no GPU backend,
    /// or no device is present.
    CpuOnly,
}

impl GpuSupport {
    /// From what the backend reports about devices present.
    pub fn from_device(supports_offload: bool) -> Self {
        if supports_offload {
            Self::Vulkan
        } else {
            Self::CpuOnly
        }
    }
}

/// What the adapter does with a layer request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadDecision {
    /// Load on CPU. The reason is for the log line, not an error:
    /// CPU is always a valid fallback.
    Cpu { reason: &'static str },
    /// Offload this many layers. llama.cpp clamps to the model's
    /// real layer count, so a request above it means "all layers".
    Offload { layers: u32 },
}

/// Resolve a `gpu_layers` request against the devices present.
/// `None` and `Some(0)` both mean CPU; only a positive request
/// with a usable GPU device offloads.
pub fn resolve_layers(requested: Option<u32>, support: GpuSupport) -> OffloadDecision {
    match (requested, support) {
        (Some(0), _) => OffloadDecision::Cpu {
            reason: "CPU-only was requested (gpu_layers 0)",
        },
        (None, _) => OffloadDecision::Cpu {
            reason: "no GPU layers requested",
        },
        (Some(_), GpuSupport::CpuOnly) => OffloadDecision::Cpu {
            reason: "no usable GPU device was found",
        },
        (Some(layers), GpuSupport::Vulkan) => OffloadDecision::Offload { layers },
    }
}

/// Conservative default offload for a machine with a GPU, when the
/// user asked for GPU execution without naming a layer count.
///
/// A GPU with known dedicated VRAM takes all layers: the weights
/// fit in memory the CPU never touches. An integrated GPU shares
/// system RAM, so offloading everything buys little and leaves the
/// CPU path idle; half the layers is the starting point, to be
/// measured on the target machine, not a tuned value. Callers must
/// pass `false` when the VRAM total is unknown: unknown is not
/// dedicated, and guessing would over-commit a shared-memory GPU.
pub fn default_offload_layers(total_layers: u32, dedicated_vram_known: bool) -> u32 {
    if total_layers == 0 {
        return 0;
    }
    if dedicated_vram_known {
        total_layers
    } else {
        total_layers / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_only_request_stays_cpu_on_any_build() {
        assert_eq!(
            resolve_layers(Some(0), GpuSupport::Vulkan),
            OffloadDecision::Cpu {
                reason: "CPU-only was requested (gpu_layers 0)"
            }
        );
        assert_eq!(
            resolve_layers(Some(0), GpuSupport::CpuOnly),
            OffloadDecision::Cpu {
                reason: "CPU-only was requested (gpu_layers 0)"
            }
        );
    }

    #[test]
    fn no_request_stays_cpu() {
        assert!(matches!(
            resolve_layers(None, GpuSupport::Vulkan),
            OffloadDecision::Cpu { .. }
        ));
    }

    #[test]
    fn layers_on_a_cpu_only_build_fall_back_to_cpu() {
        assert_eq!(
            resolve_layers(Some(20), GpuSupport::CpuOnly),
            OffloadDecision::Cpu {
                reason: "no usable GPU device was found"
            }
        );
    }

    #[test]
    fn layers_on_a_vulkan_build_offload() {
        assert_eq!(
            resolve_layers(Some(20), GpuSupport::Vulkan),
            OffloadDecision::Offload { layers: 20 }
        );
    }

    #[test]
    fn support_from_device_present() {
        assert_eq!(GpuSupport::from_device(true), GpuSupport::Vulkan);
        assert_eq!(GpuSupport::from_device(false), GpuSupport::CpuOnly);
    }

    #[test]
    fn default_offload_is_all_layers_with_dedicated_vram() {
        assert_eq!(default_offload_layers(24, true), 24);
        assert_eq!(default_offload_layers(1, true), 1);
    }

    #[test]
    fn default_offload_is_half_on_shared_memory() {
        assert_eq!(default_offload_layers(24, false), 12);
        assert_eq!(default_offload_layers(25, false), 12);
        assert_eq!(default_offload_layers(1, false), 0);
    }

    #[test]
    fn default_offload_of_zero_layers_is_zero() {
        assert_eq!(default_offload_layers(0, true), 0);
        assert_eq!(default_offload_layers(0, false), 0);
    }
}
