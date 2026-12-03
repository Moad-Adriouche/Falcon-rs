//! GPU discovery on Linux, from `/sys/class/drm/card*` and the PCI
//! device dir behind each one. No external command, no inference
//! backend initialised here.
//!
//! Shared memory is never reported as dedicated VRAM (integrated
//! GPUs get `dedicated_memory_bytes: None`), and `apis` stays empty
//! until a backend proves real GPU execution in Phase 10. A missing
//! or unreadable DRM tree gives an empty list plus a warning, never
//! a startup error.

use std::fs;
use std::path::Path;

use crate::capabilities::{GpuCapabilities, GpuVendor};

/// Discover GPUs. Returns an empty vec when no GPU is found or when
/// enumeration fails - the caller must treat that as "no GPU proven",
/// not as an error.
pub fn detect_gpus() -> Vec<GpuCapabilities> {
    detect_gpus_from(Path::new("/sys/class/drm"))
}

/// Testable core: enumerate DRM card devices under `drm_dir`.
/// `drm_dir` is a parameter (rather than a hardcoded path) so tests
/// can point it at a fake sysfs tree.
pub fn detect_gpus_from(drm_dir: &Path) -> Vec<GpuCapabilities> {
    let entries = match fs::read_dir(drm_dir) {
        Ok(entries) => entries,
        Err(e) => {
            tracing::warn!("GPU discovery: cannot read {}: {e}", drm_dir.display());
            return Vec::new();
        }
    };

    let mut gpus = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") {
            continue;
        }
        // card0, card1, ... - skip card0-VGA-1 style sub-entries,
        // which are connectors, not devices.
        let suffix = &name["card".len()..];
        if suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let card_path = entry.path();
        match describe_card(&card_path) {
            Some(gpu) => gpus.push(gpu),
            None => {
                tracing::warn!(
                    "GPU discovery: skipping unreadable DRM device {}",
                    card_path.display()
                );
            }
        }
    }
    gpus
}

/// Whether the Vulkan loader (`libvulkan.so.1`) exists in a
/// standard library path. Loader presence is not proof of a usable
/// GPU, and its absence is not proof of no GPU; it only says
/// whether a Vulkan build could link and run here.
pub fn vulkan_loader_present() -> bool {
    vulkan_loader_present_in(&[
        Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
        Path::new("/usr/lib/libvulkan.so.1"),
        Path::new("/lib/x86_64-linux-gnu/libvulkan.so.1"),
    ])
}

/// Testable core: the loader counts as present when any of the
/// given paths exists.
fn vulkan_loader_present_in(paths: &[&Path]) -> bool {
    paths.iter().any(|p| p.exists())
}

/// Describe one DRM card device. Returns `None` when the PCI
/// identity cannot be read at all.
fn describe_card(card_path: &Path) -> Option<GpuCapabilities> {
    // /sys/class/drm/card0/device is a symlink to the PCI device dir.
    let device_dir = card_path.join("device");
    let pci_dir = fs::canonicalize(&device_dir).ok()?;
    let pci_address = pci_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());

    let vendor_id = read_hex(&pci_dir.join("vendor"))?;
    let device_id = read_hex(&pci_dir.join("device"))?;
    let vendor = vendor_from_id(vendor_id);
    let name = format!(
        "{} ({:04x}:{:04x})",
        vendor_name(&vendor),
        vendor_id,
        device_id
    );

    // The `driver` entry is a symlink to the bound kernel driver
    // (e.g. .../bus/pci/drivers/i915); its last component is the
    // driver name. A device with no driver bound has no entry.
    let driver = fs::read_link(pci_dir.join("driver"))
        .ok()
        .and_then(|target| target.file_name().map(|n| n.to_string_lossy().into_owned()));

    // AMD: mem_info_vram_total (dedicated) and mem_info_gtt_total
    // (shared GTT) are real, kernel-reported byte counts. Intel /
    // NVIDIA sysfs does not expose an equivalent, so both stay None.
    let dedicated_memory_bytes = read_u64(&pci_dir.join("mem_info_vram_total"));
    let shared_memory_bytes = read_u64(&pci_dir.join("mem_info_gtt_total"));

    Some(GpuCapabilities {
        vendor,
        name,
        pci_address,
        driver,
        dedicated_memory_bytes,
        shared_memory_bytes,
        apis: Vec::new(),
    })
}

fn vendor_from_id(vendor_id: u32) -> GpuVendor {
    match vendor_id {
        0x8086 => GpuVendor::Intel,
        0x10de => GpuVendor::Nvidia,
        0x1002 => GpuVendor::Amd,
        other => GpuVendor::Other(format!("0x{other:04x}")),
    }
}

fn vendor_name(vendor: &GpuVendor) -> &'static str {
    match vendor {
        GpuVendor::Intel => "Intel",
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Other(_) => "Unknown vendor",
        GpuVendor::Unknown => "Unknown",
    }
}

/// Read a sysfs hex value such as `0x8086\n`. Returns `None` on any
/// failure (missing file, bad parse).
fn read_hex(path: &Path) -> Option<u32> {
    let text = fs::read_to_string(path).ok()?;
    u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
}

/// Read a sysfs decimal byte count. Returns `None` on any failure.
fn read_u64(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    text.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// Fake sysfs tree: drm/card0/device -> pci/0000:00:02.0.
    fn fake_sysfs(
        vendor: &str,
        device: &str,
        extra: &[(&str, &str)],
    ) -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::TempDir::new().unwrap();
        let pci = tmp.path().join("pci").join("0000:00:02.0");
        fs::create_dir_all(&pci).unwrap();
        fs::write(pci.join("vendor"), vendor).unwrap();
        fs::write(pci.join("device"), device).unwrap();
        for (name, contents) in extra {
            fs::write(pci.join(name), contents).unwrap();
        }
        let drm = tmp.path().join("drm");
        fs::create_dir_all(&drm).unwrap();
        // Real layout: card0 is a dir with a `device` symlink to the PCI dir.
        fs::create_dir(drm.join("card0")).unwrap();
        std::os::unix::fs::symlink(
            tmp.path().join("pci").join("0000:00:02.0"),
            drm.join("card0").join("device"),
        )
        .unwrap();
        (tmp, drm)
    }

    #[test]
    fn intel_igpu_has_no_dedicated_vram() {
        let (_tmp, drm) = fake_sysfs("0x8086\n", "0x5917\n", &[]);
        let gpus = detect_gpus_from(&drm);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, GpuVendor::Intel);
        assert_eq!(gpus[0].name, "Intel (8086:5917)");
        assert_eq!(gpus[0].pci_address.as_deref(), Some("0000:00:02.0"));
        // Integrated GPU: shared memory is NOT reported as VRAM.
        assert_eq!(gpus[0].dedicated_memory_bytes, None);
        assert_eq!(gpus[0].shared_memory_bytes, None);
    }

    #[test]
    fn amd_vram_and_gtt_are_read_when_present() {
        let (_tmp, drm) = fake_sysfs(
            "0x1002\n",
            "0x73ff\n",
            &[
                ("mem_info_vram_total", "8589934592\n"),
                ("mem_info_gtt_total", "4294967296\n"),
            ],
        );
        let gpus = detect_gpus_from(&drm);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, GpuVendor::Amd);
        assert_eq!(gpus[0].dedicated_memory_bytes, Some(8_589_934_592));
        assert_eq!(gpus[0].shared_memory_bytes, Some(4_294_967_296));
    }

    #[test]
    fn driver_name_is_read_from_the_sysfs_symlink() {
        let (tmp, drm) = fake_sysfs("0x8086\n", "0x5917\n", &[]);
        let driver_dir = tmp.path().join("drivers").join("i915");
        fs::create_dir_all(&driver_dir).unwrap();
        std::os::unix::fs::symlink(
            &driver_dir,
            tmp.path().join("pci").join("0000:00:02.0").join("driver"),
        )
        .unwrap();
        let gpus = detect_gpus_from(&drm);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].driver.as_deref(), Some("i915"));
    }

    #[test]
    fn no_driver_symlink_means_unknown_driver() {
        let (_tmp, drm) = fake_sysfs("0x8086\n", "0x5917\n", &[]);
        let gpus = detect_gpus_from(&drm);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].driver, None);
    }

    #[test]
    fn vulkan_loader_check_reads_the_given_paths() {
        let tmp = tempfile::TempDir::new().unwrap();
        let loader = tmp.path().join("libvulkan.so.1");
        let missing = tmp.path().join("nope.so.1");
        assert!(!vulkan_loader_present_in(&[missing.as_path()]));
        fs::write(&loader, b"").unwrap();
        assert!(vulkan_loader_present_in(&[
            missing.as_path(),
            loader.as_path()
        ]));
    }

    #[test]
    fn missing_drm_dir_gives_empty_list_not_an_error() {
        let gpus = detect_gpus_from(Path::new("/nonexistent/sys/class/drm"));
        assert!(gpus.is_empty());
    }

    #[test]
    fn connector_entries_are_ignored() {
        let tmp = tempfile::TempDir::new().unwrap();
        let drm = tmp.path().join("drm");
        fs::create_dir_all(drm.join("card0-VGA-1")).unwrap();
        let gpus = detect_gpus_from(&drm);
        assert!(gpus.is_empty());
    }
}
