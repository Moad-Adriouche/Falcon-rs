//! `falcon-hardware`: CPU, memory and GPU discovery.
//!
//! Detection only, no inference backend is initialised here.
//! Unknown values come back as `None`/`false`/empty instead of
//! made-up numbers.

pub mod capabilities;
pub mod cpu;
pub mod detection;
pub mod gpu;
pub mod memory;
pub mod suggest;

pub use capabilities::{
    AccelApi, CpuCapabilities, CpuFeatures, GpuCapabilities, GpuVendor, HardwareProfile,
    MemoryCapabilities,
};
pub use detection::detect;
pub use suggest::{ModelRecommendation, ModelSuggestion, SuggestionInput, Tier, suggest};

/// Format a byte count for humans, e.g. `16.00 GiB`.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_uses_binary_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.00 KiB");
        assert_eq!(format_bytes(16 * 1024 * 1024 * 1024), "16.00 GiB");
    }
}
