//! The single entry point for hardware detection.
//!
//! Gathers CPU, memory and GPU info without initialising any
//! inference backend. A machine with no GPU still gets a complete
//! profile, just with an empty `gpus` list.

use falcon_core::Result;

use crate::capabilities::HardwareProfile;
use crate::{cpu, gpu, memory};

/// Detect the hardware profile of this machine.
pub fn detect() -> Result<HardwareProfile> {
    Ok(HardwareProfile {
        cpu: cpu::detect_cpu(),
        memory: memory::detect_memory(),
        gpus: gpu::detect_gpus(),
        vulkan_loader_present: gpu::vulkan_loader_present(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_succeeds_on_a_cpu_only_machine() {
        let profile = detect().unwrap();
        assert!(profile.cpu.logical_cores >= 1);
        assert!(profile.memory.total_bytes > 0);
        // This VM has no GPU; the profile must still be complete.
        assert!(profile.gpus.is_empty());
    }
}
