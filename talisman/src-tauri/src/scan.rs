//! Hardware scan for the wizard.
//!
//! The profile and the model suggestion come from falcon-hardware,
//! the same code the CLI uses, so Astrolabe can never disagree with
//! `falcon suggest` about a machine. Astrolabe only adds free disk
//! space, which falcon-hardware does not report.
//!
//! Honesty rules, same as the rest of FALCON: unknown values stay
//! `None`, an empty GPU list means "none found or enumeration
//! failed", and the Vulkan loader being present is never presented
//! as proof that GPU inference works.

use std::path::{Path, PathBuf};

use falcon_hardware::{detect, suggest, ModelSuggestion, SuggestionInput, Tier};
use serde::Serialize;

/// One GPU, flattened for the frontend. Vendor is a plain string so
/// the frontend never has to know the Rust enum shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub driver: Option<String>,
    pub dedicated_memory_bytes: Option<u64>,
    pub shared_memory_bytes: Option<u64>,
    /// Acceleration APIs proven available. Empty means not proven.
    pub proven_apis: Vec<String>,
}

/// Free space on the disk that holds the default install folder.
/// `None` in the report means the OS did not tell us, not zero.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiskInfo {
    pub mount_point: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
}

/// Everything the scan step and the later steps need, in one
/// serializable report. Tier and suggestion are computed here, in
/// Rust, by the shared logic; the frontend only translates labels.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScanReport {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_vendor: String,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub vulkan_loader_present: bool,
    pub disk: Option<DiskInfo>,
    /// Stable tier key: floor, standard8, standard16 or large32.
    /// The frontend maps this to a localized plain-language label.
    pub tier_key: String,
    pub suggestion: ModelSuggestion,
    /// Engine the "auto" choice resolves to on this machine:
    /// "cpu" or "vulkan". See `resolve_auto_engine`.
    pub auto_engine: String,
}

pub fn tier_key(tier: Tier) -> &'static str {
    match tier {
        Tier::Floor => "floor",
        Tier::Standard8 => "standard8",
        Tier::Standard16 => "standard16",
        Tier::Large32 => "large32",
    }
}

/// What "auto" means, decided from the scan alone.
///
/// CPU is the proven path, so auto stays on CPU unless the machine
/// has a GPU with real dedicated VRAM and the Vulkan loader is
/// present. Integrated GPUs share system RAM and never trigger the
/// Vulkan pick. Even then the wizard labels Vulkan unverified and
/// the user can switch back to CPU in one click; auto is a default,
/// not a claim that GPU inference was tested on this machine.
pub fn resolve_auto_engine(
    vulkan_loader_present: bool,
    dedicated_vram_bytes: Option<u64>,
) -> &'static str {
    const MIN_DEDICATED_VRAM: u64 = 4 * 1024 * 1024 * 1024;
    match dedicated_vram_bytes {
        Some(bytes) if vulkan_loader_present && bytes >= MIN_DEDICATED_VRAM => "vulkan",
        _ => "cpu",
    }
}

/// Pick the disk whose mount point is the longest prefix of the
/// target path, so /home/user matches /home before /. Pure, so the
/// rule is unit tested without touching real disks.
pub fn pick_disk<'a>(
    disks: &'a [(PathBuf, u64, u64)],
    target: &Path,
) -> Option<&'a (PathBuf, u64, u64)> {
    disks
        .iter()
        .filter(|(mount, _, _)| target.starts_with(mount))
        .max_by_key(|(mount, _, _)| mount.as_os_str().len())
}

fn disk_for(target: &Path) -> Option<DiskInfo> {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let rows: Vec<(PathBuf, u64, u64)> = disks
        .list()
        .iter()
        .map(|d| {
            (
                d.mount_point().to_path_buf(),
                d.total_space(),
                d.available_space(),
            )
        })
        .collect();
    pick_disk(&rows, target).map(|(mount, total, available)| DiskInfo {
        mount_point: mount.display().to_string(),
        total_bytes: *total,
        available_bytes: *available,
    })
}

/// Home directory without a new dependency. Returns None when the
/// OS does not tell us, and callers must say so instead of guessing.
pub fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

/// Run the real scan. Called on a blocking thread from the command
/// in lib.rs; detection reads sysfs and CPUID, it loads no model
/// and touches no network.
pub fn scan() -> Result<ScanReport, String> {
    let profile = detect().map_err(|e| e.to_string())?;
    let suggestion = suggest(SuggestionInput::from_profile(&profile));
    let dedicated = profile
        .gpus
        .iter()
        .filter_map(|g| g.dedicated_memory_bytes)
        .max();
    let auto_engine = resolve_auto_engine(profile.vulkan_loader_present, dedicated);
    let disk_target = home_dir().unwrap_or_else(|| PathBuf::from("/"));
    Ok(ScanReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: profile.cpu.brand.clone(),
        cpu_vendor: profile.cpu.vendor.clone(),
        logical_cores: profile.cpu.logical_cores,
        physical_cores: profile.cpu.physical_cores,
        avx2: profile.cpu.features.avx2,
        fma: profile.cpu.features.fma,
        avx512f: profile.cpu.features.avx512f,
        ram_total_bytes: profile.memory.total_bytes,
        ram_available_bytes: profile.memory.available_bytes,
        gpus: profile
            .gpus
            .iter()
            .map(|g| GpuInfo {
                name: g.name.clone(),
                vendor: format!("{:?}", g.vendor),
                driver: g.driver.clone(),
                dedicated_memory_bytes: g.dedicated_memory_bytes,
                shared_memory_bytes: g.shared_memory_bytes,
                proven_apis: g.apis.iter().map(|a| format!("{a:?}")).collect(),
            })
            .collect(),
        vulkan_loader_present: profile.vulkan_loader_present,
        disk: disk_for(&disk_target),
        tier_key: tier_key(suggestion.tier).to_string(),
        suggestion,
        auto_engine: auto_engine.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_hardware::suggest as suggest_model;

    fn input(ram_gb: f64, logical: usize) -> SuggestionInput {
        SuggestionInput {
            ram_gb,
            physical_cores: None,
            logical_cores: logical,
            arch: "x86_64".to_string(),
            gpu_present: false,
            gpu_name: None,
            gpu_dedicated_vram_gb: None,
        }
    }

    #[test]
    fn tier_keys_are_stable() {
        assert_eq!(tier_key(Tier::Floor), "floor");
        assert_eq!(tier_key(Tier::Standard8), "standard8");
        assert_eq!(tier_key(Tier::Standard16), "standard16");
        assert_eq!(tier_key(Tier::Large32), "large32");
    }

    #[test]
    fn shared_suggestion_logic_drives_the_tier() {
        // Floor machine: 4 GB class, dual-core, no GPU.
        let floor = suggest_model(input(3.8, 2));
        assert_eq!(tier_key(floor.tier), "floor");
        assert_eq!(floor.recommendation.name, "Qwen2.5-0.5B-Instruct");
        // 16 GB class laptop.
        let laptop = suggest_model(input(15.5, 8));
        assert_eq!(tier_key(laptop.tier), "standard16");
        assert_eq!(laptop.recommendation.name, "Qwen2.5-3B-Instruct");
    }

    #[test]
    fn auto_engine_stays_on_cpu_without_proof() {
        let gib = 1024 * 1024 * 1024;
        // No GPU at all.
        assert_eq!(resolve_auto_engine(false, None), "cpu");
        // Integrated GPU: no dedicated VRAM reported.
        assert_eq!(resolve_auto_engine(true, None), "cpu");
        // Dedicated VRAM but no Vulkan loader.
        assert_eq!(resolve_auto_engine(false, Some(8 * gib)), "cpu");
        // Small dedicated card: not worth the unverified path.
        assert_eq!(resolve_auto_engine(true, Some(2 * gib)), "cpu");
        // Real card plus loader: Vulkan, still labelled unverified
        // in the wizard.
        assert_eq!(resolve_auto_engine(true, Some(8 * gib)), "vulkan");
    }

    #[test]
    fn disk_pick_uses_longest_mount_prefix() {
        let disks = vec![
            (PathBuf::from("/"), 100, 40),
            (PathBuf::from("/home"), 200, 90),
        ];
        let picked = pick_disk(&disks, Path::new("/home/user")).unwrap();
        assert_eq!(picked.0, PathBuf::from("/home"));
        assert_eq!(picked.2, 90);
        let root = pick_disk(&disks, Path::new("/opt/falcon")).unwrap();
        assert_eq!(root.0, PathBuf::from("/"));
        assert!(pick_disk(&[], Path::new("/home/user")).is_none());
    }
}
