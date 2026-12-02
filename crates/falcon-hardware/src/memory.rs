//! System memory detection via `sysinfo`.
//!
//! One `System`, one `refresh_memory()` call, then read. Code that
//! polls memory repeatedly should keep a single long-lived instance
//! instead of creating one per call.

use sysinfo::System;

use crate::capabilities::MemoryCapabilities;

/// Current system memory snapshot.
pub fn detect_memory() -> MemoryCapabilities {
    let mut sys = System::new();
    sys.refresh_memory();
    MemoryCapabilities {
        total_bytes: sys.total_memory(),
        available_bytes: sys.available_memory(),
        used_bytes: sys.used_memory(),
        free_bytes: sys.free_memory(),
        swap_total_bytes: sys.total_swap(),
        swap_used_bytes: sys.used_swap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_values_are_sane() {
        let mem = detect_memory();
        assert!(mem.total_bytes > 0, "total RAM must be > 0");
        assert!(
            mem.available_bytes <= mem.total_bytes,
            "available ({}) must not exceed total ({})",
            mem.available_bytes,
            mem.total_bytes
        );
        assert!(
            mem.used_bytes <= mem.total_bytes,
            "used ({}) must not exceed total ({})",
            mem.used_bytes,
            mem.total_bytes
        );
        assert!(mem.swap_used_bytes <= mem.swap_total_bytes);
    }
}
