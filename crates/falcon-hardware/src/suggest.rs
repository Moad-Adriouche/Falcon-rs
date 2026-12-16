//! Model suggestion from PC specs.
//!
//! Pure logic: a hardware summary goes in, a tier plus one primary
//! recommendation and a few alternatives come out. Nothing is
//! downloaded here, and no speed figure is promised. Sizes are the
//! published GGUF file sizes for the named quant; RAM figures at an
//! 8K context are estimates (weights plus KV cache plus runtime
//! overhead), labelled as estimates in every output.
//!
//! The tier table is deliberately conservative and CPU-first. A GPU
//! never raises the tier: integrated GPUs share system RAM, and a
//! dedicated card only helps if a backend proves it can offload, so
//! the suggestion must stay runnable on CPU alone.

use serde::{Deserialize, Serialize};

use crate::capabilities::HardwareProfile;

/// Hardware summary the suggestion is based on. Plain data so the
/// tier logic can be unit tested without touching real hardware.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestionInput {
    /// Total system RAM in GiB, as reported by the OS. A nominal
    /// 8 GB machine usually reports about 7.8 here.
    pub ram_gb: f64,
    /// Physical cores, when the OS reports them.
    pub physical_cores: Option<usize>,
    /// Logical cores / threads visible to the OS.
    pub logical_cores: usize,
    /// CPU architecture, e.g. `x86_64` or `aarch64`.
    pub arch: String,
    /// A GPU was detected. Presence alone does not raise the tier.
    pub gpu_present: bool,
    /// GPU name when known, e.g. `Intel (8086:5917)`.
    pub gpu_name: Option<String>,
    /// Dedicated VRAM in GiB when the OS reports a real number.
    /// Shared system memory is never counted here.
    pub gpu_dedicated_vram_gb: Option<f64>,
}

impl SuggestionInput {
    /// Build the input from a detected profile. `arch` is the
    /// architecture this binary was built for.
    pub fn from_profile(profile: &HardwareProfile) -> Self {
        let gpu = profile.gpus.first();
        Self {
            ram_gb: profile.memory.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            physical_cores: profile.cpu.physical_cores,
            logical_cores: profile.cpu.logical_cores,
            arch: std::env::consts::ARCH.to_string(),
            gpu_present: gpu.is_some(),
            gpu_name: gpu.map(|g| g.name.clone()),
            gpu_dedicated_vram_gb: gpu
                .and_then(|g| g.dedicated_memory_bytes)
                .map(|bytes| bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        }
    }
}

/// Hardware tier. Ordered from weakest to strongest so a CPU cap
/// can take the minimum of the RAM tier and the CPU tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Tier {
    /// About 4 GB RAM, dual-core, no GPU. The guaranteed floor.
    Floor,
    /// About 8 GB RAM.
    Standard8,
    /// About 16 GB RAM, e.g. a 4-core / 8-thread laptop.
    Standard16,
    /// 32 GB RAM or more.
    Large32,
}

impl Tier {
    pub fn label(&self) -> &'static str {
        match self {
            Tier::Floor => "floor (about 4 GB RAM, dual-core, no GPU needed)",
            Tier::Standard8 => "8 GB class",
            Tier::Standard16 => "16 GB class",
            Tier::Large32 => "32 GB+ class",
        }
    }
}

/// One suggested model. `size_gb` is the published file size for
/// the quant; `estimated_ram_gb_at_8k` is an estimate, not a
/// measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRecommendation {
    pub name: String,
    /// Hugging Face repo, `owner/name`.
    pub repo: String,
    /// GGUF file name inside the repo.
    pub file: String,
    pub size_gb: f64,
    pub quant: String,
    /// Estimated RAM use at an 8K context, in GB. Estimate only.
    pub estimated_ram_gb_at_8k: f64,
    pub reason: String,
    /// Ready to run, but only when the user chooses to. Suggesting
    /// a model never downloads it.
    pub pull_command: String,
}

/// The full suggestion: tier, primary pick, alternatives, and the
/// honest caveats that go with them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSuggestion {
    pub input: SuggestionInput,
    pub tier: Tier,
    pub tier_label: String,
    pub recommendation: ModelRecommendation,
    pub alternatives: Vec<ModelRecommendation>,
    /// What the floor tier guarantees, stated on every suggestion
    /// so weaker machines are never an afterthought.
    pub floor_behavior: String,
    pub notes: Vec<String>,
}

const FLOOR_BEHAVIOR: &str = "Floor tier: on about 4 GB RAM with a dual-core CPU and no GPU, \
FALCON still runs CPU-only with Qwen2.5-0.5B-Instruct Q4_K_M (about 0.49 GB on disk, \
an estimated 0.9 GB RAM at 8K context). No GPU and no download are required to get an \
answer; if memory is tight, use a shorter context and close other heavy apps. The 1.5B \
model is only suggested there when RAM headroom allows it.";

/// RAM thresholds in GiB as reported by the OS. Nominal sizes
/// report lower (8 GB shows as about 7.8 GiB, 16 GB as about
/// 15.5 GiB), so each boundary sits below the nominal size.
fn tier_for_ram(ram_gb: f64) -> Tier {
    if ram_gb < 6.0 {
        Tier::Floor
    } else if ram_gb < 12.0 {
        Tier::Standard8
    } else if ram_gb < 28.0 {
        Tier::Standard16
    } else {
        Tier::Large32
    }
}

/// A very small CPU caps the tier even when RAM is plentiful: the
/// model would fit, but generation on 1-2 threads with a large
/// model is slow enough that a smaller primary pick serves the
/// user better. The larger model stays listed as an alternative
/// through the RAM tier notes where relevant.
fn tier_cap_for_cpu(logical_cores: usize) -> Tier {
    match logical_cores {
        0..=2 => Tier::Standard8,
        3..=4 => Tier::Standard16,
        _ => Tier::Large32,
    }
}

fn model(
    name: &str,
    repo: &str,
    file: &str,
    size_gb: f64,
    estimated_ram_gb_at_8k: f64,
    reason: &str,
) -> ModelRecommendation {
    ModelRecommendation {
        name: name.to_string(),
        repo: repo.to_string(),
        file: file.to_string(),
        size_gb,
        quant: "Q4_K_M".to_string(),
        estimated_ram_gb_at_8k,
        reason: reason.to_string(),
        pull_command: format!("falcon pull {repo}/{file}"),
    }
}

fn qwen_0_5b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        0.49,
        0.9,
        reason,
    )
}

fn qwen_1_5b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-1.5B-Instruct",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        0.99,
        1.8,
        reason,
    )
}

fn qwen_3b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-3B-Instruct",
        "bartowski/Qwen2.5-3B-Instruct-GGUF",
        "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        1.93,
        3.3,
        reason,
    )
}

fn qwen_coder_3b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-Coder-3B-Instruct",
        "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
        "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        1.93,
        3.3,
        reason,
    )
}

fn qwen_7b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-7B-Instruct",
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        4.68,
        5.5,
        reason,
    )
}

fn qwen_coder_7b(reason: &str) -> ModelRecommendation {
    model(
        "Qwen2.5-Coder-7B-Instruct",
        "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
        "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        4.68,
        5.5,
        reason,
    )
}

/// Suggest a model for the given hardware summary. Pure: no I/O,
/// no detection, no download.
pub fn suggest(input: SuggestionInput) -> ModelSuggestion {
    let ram_tier = tier_for_ram(input.ram_gb);
    let cpu_cap = tier_cap_for_cpu(input.logical_cores);
    let tier = ram_tier.min(cpu_cap);

    let (recommendation, alternatives) = match tier {
        Tier::Floor => (
            qwen_0_5b(
                "Smallest proven pick: fits the floor tier with room for the OS, \
                 runs CPU-only, no GPU needed.",
            ),
            vec![qwen_1_5b(
                "Better answers if RAM allows: only try this on a floor machine \
                 when you can close other heavy apps, and expect it to be slower. \
                 If the system starts swapping, go back to the 0.5B.",
            )],
        ),
        Tier::Standard8 => (
            qwen_1_5b(
                "Best balance at 8 GB: clearly better than the 0.5B while leaving \
                 headroom for the OS and the GUI.",
            ),
            vec![
                qwen_3b(
                    "Higher quality and still fits 8 GB, but leaves less headroom \
                     and generates more slowly on CPU.",
                ),
                qwen_0_5b(
                    "Lightest and fastest option if you want quick short answers \
                     or need RAM for other work.",
                ),
            ],
        ),
        Tier::Standard16 => (
            qwen_3b(
                "Best speed and quality balance at 16 GB: an estimated 3.3 GB RAM \
                 at 8K context leaves plenty of headroom on a 4-core laptop CPU.",
            ),
            vec![
                qwen_coder_3b(
                    "Same size, tuned for code. Pick this instead of the plain 3B \
                     if coding help is the main use.",
                ),
                qwen_7b(
                    "Stretch option: best quality here and it fits 16 GB, but it \
                     is labelled slower on purpose. On a 4-core CPU expect long \
                     replies to feel slow compared with the 3B.",
                ),
            ],
        ),
        Tier::Large32 => (
            qwen_7b(
                "With 32 GB or more the 7B becomes the primary option: quality \
                 first, with RAM to spare for longer context or a second model.",
            ),
            vec![
                qwen_coder_7b(
                    "Same size, tuned for code. Pick this instead of the plain 7B \
                     if coding help is the main use.",
                ),
                qwen_3b(
                    "Faster and lighter if you prefer quick replies, or want to run \
                     it alongside another model.",
                ),
            ],
        ),
    };

    let mut notes = vec![
        "RAM figures at 8K context are estimates (weights plus KV cache plus \
         runtime overhead), not measurements. No tokens-per-second figure is \
         promised: measure on this machine with `falcon run --timing` after \
         pulling a model."
            .to_string(),
        "Nothing was downloaded. Run the pull command yourself when you are \
         ready; the suggestion only names a model."
            .to_string(),
    ];

    if cpu_cap < ram_tier {
        notes.push(format!(
            "CPU cap applied: {} logical core(s) keep the primary pick at the {} \
             tier even though RAM alone would allow {}. A larger model would fit \
             in RAM but generate slowly on this CPU.",
            input.logical_cores,
            tier.label(),
            ram_tier.label()
        ));
    }

    if input.gpu_present {
        match (&input.gpu_name, input.gpu_dedicated_vram_gb) {
            (Some(name), Some(vram)) => notes.push(format!(
                "GPU detected ({name}, {vram:.1} GiB dedicated VRAM reported). \
                 The tier is still chosen for CPU-only running; GPU offload, \
                 when a backend proves it on this machine, is a bonus, not a \
                 requirement."
            )),
            (Some(name), None) => notes.push(format!(
                "GPU detected ({name}) with no dedicated VRAM reported, so it \
                 is treated as integrated/shared-memory. The tier is chosen \
                 for CPU-only running and does not depend on this GPU."
            )),
            _ => notes.push(
                "A GPU was detected. The tier is still chosen for CPU-only \
                 running; GPU offload is a bonus, not a requirement."
                    .to_string(),
            ),
        }
    } else {
        notes.push(
            "No GPU detected. That is fine: every tier here, including the \
             floor, is chosen to run CPU-only."
                .to_string(),
        );
    }

    match input.arch.as_str() {
        "x86_64" | "aarch64" => {}
        other => notes.push(format!(
            "Architecture {other} is not one of the usual x86_64/aarch64 \
             targets. GGUF files themselves are architecture independent, \
             but check that a FALCON backend build exists for this machine \
             before pulling a large model."
        )),
    }

    ModelSuggestion {
        tier_label: tier.label().to_string(),
        input,
        tier,
        recommendation,
        alternatives,
        floor_behavior: FLOOR_BEHAVIOR.to_string(),
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(ram_gb: f64, physical: Option<usize>, logical: usize) -> SuggestionInput {
        SuggestionInput {
            ram_gb,
            physical_cores: physical,
            logical_cores: logical,
            arch: "x86_64".to_string(),
            gpu_present: false,
            gpu_name: None,
            gpu_dedicated_vram_gb: None,
        }
    }

    #[test]
    fn floor_profile_gets_the_half_billion_model() {
        // The guaranteed floor: 4 GB, dual-core, no GPU.
        let s = suggest(input(3.8, Some(2), 2));
        assert_eq!(s.tier, Tier::Floor);
        assert_eq!(s.recommendation.name, "Qwen2.5-0.5B-Instruct");
        assert_eq!(s.recommendation.quant, "Q4_K_M");
        // The 1.5B is present but conditional on RAM headroom.
        assert_eq!(s.alternatives.len(), 1);
        assert_eq!(s.alternatives[0].name, "Qwen2.5-1.5B-Instruct");
        assert!(s.alternatives[0].reason.contains("if RAM allows"));
        assert!(s.floor_behavior.contains("CPU-only"));
        assert!(s.floor_behavior.contains("4 GB"));
    }

    #[test]
    fn tier_boundaries_use_reported_gib_not_nominal_gb() {
        // Just under each boundary stays in the lower tier; a
        // nominal machine size reported by the OS lands in its tier.
        assert_eq!(suggest(input(5.9, Some(4), 8)).tier, Tier::Floor);
        assert_eq!(suggest(input(6.0, Some(4), 8)).tier, Tier::Standard8);
        // Nominal 8 GB reports about 7.8 GiB.
        assert_eq!(suggest(input(7.8, Some(4), 4)).tier, Tier::Standard8);
        assert_eq!(suggest(input(11.9, Some(4), 8)).tier, Tier::Standard8);
        assert_eq!(suggest(input(12.0, Some(4), 8)).tier, Tier::Standard16);
        // Nominal 16 GB reports about 15.5 GiB.
        assert_eq!(suggest(input(15.5, Some(4), 8)).tier, Tier::Standard16);
        assert_eq!(suggest(input(27.9, Some(8), 16)).tier, Tier::Standard16);
        assert_eq!(suggest(input(28.0, Some(8), 16)).tier, Tier::Large32);
        // Nominal 32 GB reports about 31 GiB.
        assert_eq!(suggest(input(31.0, Some(8), 16)).tier, Tier::Large32);
    }

    #[test]
    fn eight_gb_primary_is_1_5b_with_3b_alternative() {
        let s = suggest(input(7.8, Some(4), 4));
        assert_eq!(s.recommendation.name, "Qwen2.5-1.5B-Instruct");
        assert!(
            s.alternatives
                .iter()
                .any(|a| a.name == "Qwen2.5-3B-Instruct")
        );
    }

    #[test]
    fn thinkpad_class_16gb_gets_3b_primary() {
        // 16 GB, 4 cores / 8 threads, integrated GPU with no
        // dedicated VRAM: the reference laptop class.
        let mut profile = input(15.5, Some(4), 8);
        profile.gpu_present = true;
        profile.gpu_name = Some("Intel (8086:5917)".to_string());
        let s = suggest(profile);
        assert_eq!(s.tier, Tier::Standard16);
        assert_eq!(s.recommendation.name, "Qwen2.5-3B-Instruct");
        assert_eq!(s.recommendation.repo, "bartowski/Qwen2.5-3B-Instruct-GGUF");
        assert_eq!(s.recommendation.file, "Qwen2.5-3B-Instruct-Q4_K_M.gguf");
        assert_eq!(s.recommendation.size_gb, 1.93);
        assert_eq!(s.recommendation.estimated_ram_gb_at_8k, 3.3);
        assert_eq!(
            s.recommendation.pull_command,
            "falcon pull bartowski/Qwen2.5-3B-Instruct-GGUF/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
        );
        // Coder variant at the same size, 7B stretch labelled slower.
        assert_eq!(s.alternatives[0].name, "Qwen2.5-Coder-3B-Instruct");
        assert_eq!(s.alternatives[1].name, "Qwen2.5-7B-Instruct");
        assert!(s.alternatives[1].reason.contains("slower"));
        // Integrated GPU does not raise the tier and is called out.
        assert!(s.notes.iter().any(|n| n.contains("integrated")));
    }

    #[test]
    fn large_32gb_primary_is_7b() {
        let s = suggest(input(31.0, Some(8), 16));
        assert_eq!(s.tier, Tier::Large32);
        assert_eq!(s.recommendation.name, "Qwen2.5-7B-Instruct");
        assert!(
            s.alternatives
                .iter()
                .any(|a| a.name == "Qwen2.5-Coder-7B-Instruct")
        );
    }

    #[test]
    fn tiny_cpu_caps_the_tier_despite_plenty_of_ram() {
        // 32 GB but only 2 threads: primary pick stays small and
        // the cap is explained, not silent.
        let s = suggest(input(31.0, Some(2), 2));
        assert_eq!(s.tier, Tier::Standard8);
        assert_eq!(s.recommendation.name, "Qwen2.5-1.5B-Instruct");
        assert!(s.notes.iter().any(|n| n.contains("CPU cap")));
    }

    #[test]
    fn gpu_presence_never_raises_the_tier() {
        let mut profile = input(7.8, Some(4), 8);
        profile.gpu_present = true;
        profile.gpu_name = Some("NVIDIA (10de:2484)".to_string());
        profile.gpu_dedicated_vram_gb = Some(12.0);
        let s = suggest(profile);
        assert_eq!(s.tier, Tier::Standard8);
        assert!(s.notes.iter().any(|n| n.contains("CPU-only")));
    }

    #[test]
    fn every_suggestion_is_honest_about_estimates() {
        for ram in [3.8, 7.8, 15.5, 31.0] {
            let s = suggest(input(ram, Some(4), 8));
            assert!(s.notes.iter().any(|n| n.contains("estimates")));
            assert!(s.notes.iter().any(|n| n.contains("Nothing was downloaded")));
            assert!(!s.floor_behavior.is_empty());
            for m in std::iter::once(&s.recommendation).chain(s.alternatives.iter()) {
                assert!(m.pull_command.starts_with("falcon pull "));
                assert!(m.pull_command.contains(&m.repo));
                assert!(m.pull_command.ends_with(&m.file));
                assert!(m.estimated_ram_gb_at_8k > m.size_gb);
                assert!(!m.reason.contains("tok/s"));
            }
        }
    }

    #[test]
    fn suggestion_serializes_to_json() {
        let s = suggest(input(15.5, Some(4), 8));
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("Qwen2.5-3B-Instruct"));
        assert!(json.contains("floor_behavior"));
        let back: ModelSuggestion = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
    }
}
