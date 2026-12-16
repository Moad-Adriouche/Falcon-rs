//! Hardware capability types. Plain data, no detection logic.
//! Anything that can be unknown is `Option`: detection reports
//! `None` instead of inventing a number.

use serde::{Deserialize, Serialize};

use crate::cpu::ArmFeatures;

/// CPU instruction-set features. All `false` by default; the x86
/// fields stay `false` off x86_64 and `arm` stays `false` off
/// aarch64.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuFeatures {
    pub sse: bool,
    pub sse2: bool,
    pub sse3: bool,
    pub ssse3: bool,
    pub sse4_1: bool,
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vl: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub aes: bool,
    pub popcnt: bool,
    /// aarch64 features (NEON and friends). All false off aarch64;
    /// old JSON without the field parses as all false.
    #[serde(default)]
    pub arm: ArmFeatures,
}

impl CpuFeatures {
    /// The features the plan requires us to report explicitly.
    pub fn has_avx2(&self) -> bool {
        self.avx2
    }

    pub fn has_fma(&self) -> bool {
        self.fma
    }
}

/// What we know about the CPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuCapabilities {
    /// CPU vendor, e.g. `GenuineIntel` / `AuthenticAMD`, or `unknown`.
    pub vendor: String,
    /// Processor brand string, e.g. `Intel(R) Core(TM) i5-8350U CPU @ 1.70GHz`.
    pub brand: String,
    /// Logical cores visible to the OS.
    pub logical_cores: usize,
    /// Physical cores, when the OS reports them.
    pub physical_cores: Option<usize>,
    /// Instruction-set features detected at runtime.
    pub features: CpuFeatures,
    /// Cache size as reported by the OS (`/proc/cpuinfo`), in bytes.
    /// A single reported number, not an L1/L2/L3 breakdown.
    pub cache_size_bytes: Option<u64>,
}

/// What we know about system memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCapabilities {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_used_bytes: u64,
}

/// A GPU vendor, identified from its PCI vendor ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendor {
    Intel,
    Nvidia,
    Amd,
    /// Any other vendor, with its PCI vendor ID (e.g. `0x1234`).
    Other(String),
    Unknown,
}

/// Acceleration APIs proven available. Empty until Phase 10, when
/// a backend validates real GPU execution. Empty means "not proven".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccelApi {
    Vulkan,
    Cuda,
    Metal,
}

/// What we know about one GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    pub vendor: GpuVendor,
    /// Human-readable name when known, otherwise a PCI-ID-based
    /// identifier such as `Intel (8086:5917)`.
    pub name: String,
    /// PCI address, e.g. `0000:00:02.0`, when it could be determined.
    pub pci_address: Option<String>,
    /// Kernel driver bound to the device (e.g. `i915`), when sysfs
    /// reports one. `None` means unknown, not "no driver".
    pub driver: Option<String>,
    /// Dedicated VRAM in bytes. `None` for integrated/shared-memory
    /// GPUs and whenever the OS does not report it. Shared system
    /// memory is **never** reported here.
    pub dedicated_memory_bytes: Option<u64>,
    /// Shared system memory usable by the GPU in bytes, when the OS
    /// reports a concrete number (e.g. AMD GTT total). `None` means
    /// unknown, not zero.
    pub shared_memory_bytes: Option<u64>,
    /// Acceleration APIs proven available. Empty in Phase 2.
    pub apis: Vec<AccelApi>,
}

/// Everything FALCON knows about this machine, gathered without
/// initialising any inference backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub cpu: CpuCapabilities,
    pub memory: MemoryCapabilities,
    /// Zero or more GPUs. Empty means "no GPU found or enumeration
    /// failed", not an error by itself.
    pub gpus: Vec<GpuCapabilities>,
    /// The Vulkan loader (`libvulkan.so.1`) was found in a standard
    /// library path. Presence of the loader is not proof of a usable
    /// GPU: a machine can have the loader and no device, and a
    /// device with no loader cannot run Vulkan at all.
    pub vulkan_loader_present: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_default_to_false() {
        let f = CpuFeatures::default();
        assert!(!f.has_avx2());
        assert!(!f.has_fma());
    }

    #[test]
    fn profile_serializes_to_json() {
        let profile = HardwareProfile {
            cpu: CpuCapabilities {
                vendor: "GenuineIntel".to_string(),
                brand: "Intel(R) Core(TM) i5-8350U".to_string(),
                logical_cores: 8,
                physical_cores: Some(4),
                features: CpuFeatures {
                    avx2: true,
                    fma: true,
                    ..CpuFeatures::default()
                },
                cache_size_bytes: Some(6 * 1024 * 1024),
            },
            memory: MemoryCapabilities {
                total_bytes: 16 * 1024 * 1024 * 1024,
                available_bytes: 12 * 1024 * 1024 * 1024,
                used_bytes: 4 * 1024 * 1024 * 1024,
                free_bytes: 12 * 1024 * 1024 * 1024,
                swap_total_bytes: 0,
                swap_used_bytes: 0,
            },
            gpus: vec![],
            vulkan_loader_present: false,
        };
        let json = serde_json::to_string(&profile).unwrap();
        assert!(json.contains("i5-8350U"));
        let back: HardwareProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(back, profile);
    }
}
