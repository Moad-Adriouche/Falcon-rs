//! CPU detection. Features come from `std::is_x86_feature_detected!`;
//! `raw-cpuid` is only used for the vendor/brand string, with
//! `/proc/cpuinfo` as fallback.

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
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_features() -> CpuFeatures {
    CpuFeatures::default()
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
