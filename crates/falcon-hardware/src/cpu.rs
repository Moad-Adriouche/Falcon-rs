//! CPU detection. Features come from the `std` runtime detectors
//! (`std::is_x86_feature_detected!` on x86_64,
//! `std::arch::is_aarch64_feature_detected!` on aarch64);
//! `raw-cpuid` is only used for the vendor/brand string, with
//! `/proc/cpuinfo` as fallback.

use serde::{Deserialize, Serialize};

use crate::capabilities::{CpuCapabilities, CpuFeatures};

/// Detect CPU capabilities. Never fails on a supported host: when a
/// source is unavailable the affected field is `unknown` / `None` /
/// `false`, and the failure is logged, not returned as an error.
pub fn detect_cpu() -> CpuCapabilities {
    let (vendor, brand) = vendor_and_brand();
    CpuCapabilities {
        vendor,
        brand,
        logical_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        physical_cores: sysinfo::System::physical_core_count(),
        features: detect_features(),
        cache_size_bytes: cache_size_from_cpuinfo(),
    }
}

/// Runtime feature detection. `std::is_x86_feature_detected!` is the
/// authority here; `raw-cpuid` is not consulted for features, so a
/// disagreement between the two can never produce a false positive.
#[cfg(target_arch = "x86_64")]
fn detect_features() -> CpuFeatures {
    CpuFeatures {
        sse: std::is_x86_feature_detected!("sse"),
        sse2: std::is_x86_feature_detected!("sse2"),
        sse3: std::is_x86_feature_detected!("sse3"),
        ssse3: std::is_x86_feature_detected!("ssse3"),
        sse4_1: std::is_x86_feature_detected!("sse4.1"),
        sse4_2: std::is_x86_feature_detected!("sse4.2"),
        avx: std::is_x86_feature_detected!("avx"),
        avx2: std::is_x86_feature_detected!("avx2"),
        fma: std::is_x86_feature_detected!("fma"),
        f16c: std::is_x86_feature_detected!("f16c"),
        avx512f: std::is_x86_feature_detected!("avx512f"),
        avx512bw: std::is_x86_feature_detected!("avx512bw"),
        avx512dq: std::is_x86_feature_detected!("avx512dq"),
        avx512vl: std::is_x86_feature_detected!("avx512vl"),
        bmi1: std::is_x86_feature_detected!("bmi1"),
        bmi2: std::is_x86_feature_detected!("bmi2"),
        aes: std::is_x86_feature_detected!("aes"),
        popcnt: std::is_x86_feature_detected!("popcnt"),
        arm: ArmFeatures::default(),
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_features() -> CpuFeatures {
    // The x86 fields stay all false off x86_64; aarch64 features
    // ride in the `arm` field.
    CpuFeatures {
        arm: detect_arm_features(),
        ..CpuFeatures::default()
    }
}

/// aarch64 instruction-set features worth reporting for local
/// inference. All `false` by default, and all `false` on every
/// non-aarch64 host: `false` off aarch64 means "not applicable",
/// not "probed and missing".
///
/// The set is the one ggml's CPU backend can use on ARM: NEON is
/// the baseline (mandatory in ARMv8-A, so a normal aarch64 host
/// reports it), FP16 and dot-product are the armv8.2-a additions
/// quantized kernels benefit from, I8MM and BF16 are the armv8.6-a
/// matrix extensions, and SVE/SVE2 cover the server parts. This is
/// reporting only; nothing here selects kernels or implies a
/// measured speedup on any specific chip.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmFeatures {
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub bf16: bool,
    pub sve: bool,
    pub sve2: bool,
}

impl ArmFeatures {
    pub fn has_neon(&self) -> bool {
        self.neon
    }

    /// The reporting shape: stable `(name, present)` pairs in a
    /// fixed order, so CLI/GUI/API consumers can render the list
    /// without knowing the struct layout. Names match the `std`
    /// feature names used for detection.
    pub fn reported(&self) -> [(&'static str, bool); 7] {
        [
            ("neon", self.neon),
            ("fp16", self.fp16),
            ("dotprod", self.dotprod),
            ("i8mm", self.i8mm),
            ("bf16", self.bf16),
            ("sve", self.sve),
            ("sve2", self.sve2),
        ]
    }
}

/// Runtime aarch64 feature detection.
/// `std::arch::is_aarch64_feature_detected!` is the authority,
/// mirroring the x86_64 rule above: `/proc/cpuinfo` flags are not
/// consulted, so the two can never disagree into a false positive.
/// On non-aarch64 hosts every field is `false`.
#[cfg(target_arch = "aarch64")]
pub fn detect_arm_features() -> ArmFeatures {
    ArmFeatures {
        neon: std::arch::is_aarch64_feature_detected!("neon"),
        fp16: std::arch::is_aarch64_feature_detected!("fp16"),
        dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
        bf16: std::arch::is_aarch64_feature_detected!("bf16"),
        sve: std::arch::is_aarch64_feature_detected!("sve"),
        sve2: std::arch::is_aarch64_feature_detected!("sve2"),
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn detect_arm_features() -> ArmFeatures {
    ArmFeatures::default()
}

/// One SIMD reporting shape for every architecture: the detected
/// features of the host arch as stable `(name, present)` pairs.
/// x86_64 reports the `CpuFeatures` fields, aarch64 reports
/// `ArmFeatures`, anything else reports an empty list (unknown
/// arch, nothing claimed). Consumers that only display features
/// should use this instead of branching on the architecture.
pub fn simd_feature_report() -> Vec<(&'static str, bool)> {
    #[cfg(target_arch = "x86_64")]
    {
        let f = detect_features();
        vec![
            ("sse", f.sse),
            ("sse2", f.sse2),
            ("sse3", f.sse3),
            ("ssse3", f.ssse3),
            ("sse4_1", f.sse4_1),
            ("sse4_2", f.sse4_2),
            ("avx", f.avx),
            ("avx2", f.avx2),
            ("fma", f.fma),
            ("f16c", f.f16c),
            ("avx512f", f.avx512f),
            ("avx512bw", f.avx512bw),
            ("avx512dq", f.avx512dq),
            ("avx512vl", f.avx512vl),
            ("bmi1", f.bmi1),
            ("bmi2", f.bmi2),
            ("aes", f.aes),
            ("popcnt", f.popcnt),
        ]
    }
    #[cfg(target_arch = "aarch64")]
    {
        detect_arm_features().reported().to_vec()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Vec::new()
    }
}

/// Vendor + brand from `raw-cpuid`, falling back to `/proc/cpuinfo`,
/// falling back to `unknown`.
fn vendor_and_brand() -> (String, String) {
    let mut vendor = String::from("unknown");
    let mut brand = String::from("unknown");

    #[cfg(target_arch = "x86_64")]
    {
        let cpuid = raw_cpuid::CpuId::new();
        if let Some(info) = cpuid.get_vendor_info() {
            vendor = info.as_str().to_string();
        }
        if let Some(info) = cpuid.get_processor_brand_string() {
            let s = info.as_str().trim().to_string();
            if !s.is_empty() {
                brand = s;
            }
        }
    }

    if vendor == "unknown" || brand == "unknown" {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if vendor == "unknown" {
                    if let Some(v) = line.strip_prefix("vendor_id") {
                        if let Some(v) = v.split(':').nth(1) {
                            let v = v.trim().to_string();
                            if !v.is_empty() {
                                vendor = v;
                            }
                        }
                    }
                }
                if brand == "unknown" {
                    if let Some(v) = line.strip_prefix("model name") {
                        if let Some(v) = v.split(':').nth(1) {
                            let v = v.trim().to_string();
                            if !v.is_empty() {
                                brand = v;
                            }
                        }
                    }
                }
            }
        }
    }

    (vendor, brand)
}

/// Reported cache size from `/proc/cpuinfo` (`cache size : 1024 KB`),
/// in bytes. Linux-only; `None` elsewhere or when the field is absent.
fn cache_size_from_cpuinfo() -> Option<u64> {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in cpuinfo.lines() {
        if let Some(rest) = line.strip_prefix("cache size") {
            let value = rest.split(':').nth(1)?.trim();
            let kb: u64 = value.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_returns_sane_values_on_this_host() {
        let cpu = detect_cpu();
        assert!(!cpu.vendor.is_empty());
        assert!(!cpu.brand.is_empty());
        assert!(cpu.logical_cores >= 1);
    }

    #[test]
    fn feature_detection_matches_std_on_x86_64() {
        // The test host is x86_64 (this VM). If the platform changes,
        // this test is skipped by the cfg, not faked.
        #[cfg(target_arch = "x86_64")]
        {
            let f = detect_features();
            assert_eq!(f.avx2, std::is_x86_feature_detected!("avx2"));
            assert_eq!(f.fma, std::is_x86_feature_detected!("fma"));
            assert_eq!(f.sse2, std::is_x86_feature_detected!("sse2"));
        }
    }

    #[test]
    fn arm_features_default_to_false_with_stable_report_shape() {
        let f = ArmFeatures::default();
        assert!(!f.has_neon());
        let names: Vec<&str> = f.reported().iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            ["neon", "fp16", "dotprod", "i8mm", "bf16", "sve", "sve2"]
        );
        assert!(f.reported().iter().all(|(_, present)| !present));
    }

    #[test]
    fn arm_features_report_reflects_fields_and_serializes() {
        let f = ArmFeatures {
            neon: true,
            dotprod: true,
            ..ArmFeatures::default()
        };
        assert!(f.has_neon());
        let reported = f.reported();
        assert_eq!(reported[0], ("neon", true));
        assert_eq!(reported[1], ("fp16", false));
        assert_eq!(reported[2], ("dotprod", true));
        let json = serde_json::to_string(&f).unwrap();
        assert!(json.contains("\"neon\":true"), "{json}");
        assert!(json.contains("\"sve2\":false"), "{json}");
        let back: ArmFeatures = serde_json::from_str(&json).unwrap();
        assert_eq!(back, f);
    }

    #[test]
    fn arm_detection_matches_std_on_aarch64_and_is_off_elsewhere() {
        #[cfg(target_arch = "aarch64")]
        {
            let f = detect_arm_features();
            assert_eq!(f.neon, std::arch::is_aarch64_feature_detected!("neon"));
            assert_eq!(
                f.dotprod,
                std::arch::is_aarch64_feature_detected!("dotprod")
            );
            assert_eq!(f.sve, std::arch::is_aarch64_feature_detected!("sve"));
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // Off aarch64 nothing is probed and nothing is claimed.
            assert_eq!(detect_arm_features(), ArmFeatures::default());
        }
    }

    #[test]
    fn simd_report_shape_is_stable_and_matches_host_detection() {
        let report = simd_feature_report();
        let mut names: Vec<&str> = report.iter().map(|(name, _)| *name).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "feature names must be unique");
        #[cfg(target_arch = "x86_64")]
        {
            let f = detect_features();
            let lookup = |name: &str| {
                report
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, present)| *present)
            };
            assert_eq!(report.len(), 18);
            assert_eq!(lookup("avx2"), Some(f.avx2));
            assert_eq!(lookup("fma"), Some(f.fma));
            assert_eq!(lookup("neon"), None);
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(report, detect_arm_features().reported().to_vec());
            assert_eq!(report[0].0, "neon");
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            assert!(report.is_empty());
        }
    }

    #[test]
    fn this_vm_has_avx2_and_fma() {
        // Host assertion for this VM (AMD EPYC, flags checked in
        // Phase 0). The ThinkPad needs its own check.
        #[cfg(target_arch = "x86_64")]
        {
            let f = detect_features();
            assert!(f.avx2, "this VM's CPUID flags include avx2");
            assert!(f.fma, "this VM's CPUID flags include fma");
        }
    }
}
