//! `falcon` - the FALCON.rs command-line interface.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};
use falcon_core::error::{FalconError, Result};
use falcon_core::{Runtime, init_logging, load_config};

/// FALCON.rs - a local AI inference engine (CPU-first, GPU optional).
#[derive(Debug, Parser)]
#[command(name = "falcon", version, about, long_about = None)]
struct Cli {
    /// Path to a config file. Without it, ~/.config/falcon/config.toml
    /// is used when it exists, otherwise built-in defaults.
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Check the installation: load and validate the config,
    /// initialise logging and the runtime, then shut it down cleanly.
    Doctor,

    /// Report detected hardware (CPU, memory, GPUs). Detection only,
    /// no inference backend is initialised.
    Hardware {
        /// Print the hardware profile as JSON instead of text.
        #[arg(long)]
        json: bool,
    },

    /// List registered inference backends, or pick one for a model.
    /// No model is loaded here; `select` only runs the selector.
    Backends {
        #[command(subcommand)]
        action: Option<BackendCommands>,
    },
}

#[derive(Debug, Subcommand)]
enum BackendCommands {
    /// Pick a backend for a model with these requirements.
    Select {
        /// Context window the model needs, in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Estimated model size, in MiB.
        #[arg(long)]
        size_mib: Option<u64>,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Some(Commands::Doctor) => doctor(cli.config.as_deref()),
        Some(Commands::Hardware { json }) => hardware(json),
        Some(Commands::Backends { action }) => backends(action),
        None => {
            // No subcommand: show help, as `falcon --help` does.
            Cli::command()
                .print_help()
                .map_err(|e| FalconError::Internal(format!("failed to print help: {e}")))?;
            println!();
            Ok(())
        }
    }
}

fn doctor(config_path: Option<&std::path::Path>) -> Result<()> {
    println!("FALCON.rs doctor");
    println!("  version: {}", env!("CARGO_PKG_VERSION"));
    println!("  status:  Phase 3 - backend abstraction + selection");
    println!();

    // 1. Configuration.
    let config = load_config(config_path)?;
    match config_path {
        Some(path) => println!("  config:  {} (explicit, valid)", path.display()),
        None => match falcon_core::config::default_config_path() {
            Some(default) if default.exists() => {
                println!("  config:  {} (valid)", default.display())
            }
            _ => println!("  config:  (none found, using built-in defaults)"),
        },
    }
    println!("  model_dir: {}", config.model_dir.display());
    println!("  api:       {}:{}", config.api.host, config.api.port);
    println!("  os headroom: {} bytes", config.memory.os_headroom_bytes);
    println!("  log level: {}", config.logging.level);
    println!();

    // 2. Logging.
    init_logging(&config.logging.level)?;
    tracing::info!("logging initialised");

    // 3. Runtime lifecycle smoke test.
    let mut runtime = Runtime::new(config);
    runtime.initialize()?;
    println!("  runtime: initialised (state: {:?})", runtime.state());
    runtime.shutdown()?;
    println!(
        "  runtime: shut down cleanly (state: {:?})",
        runtime.state()
    );
    println!();
    println!("doctor: OK - no problems found.");
    println!("note: models, inference and the API are not implemented yet (Phases 4-9).");
    Ok(())
}

fn hardware(json: bool) -> Result<()> {
    let profile = falcon_hardware::detect()?;
    if json {
        let text = serde_json::to_string_pretty(&profile)
            .map_err(|e| FalconError::Internal(format!("failed to render hardware JSON: {e}")))?;
        println!("{text}");
        return Ok(());
    }

    let cpu = &profile.cpu;
    println!("FALCON.rs hardware");
    println!();
    println!("CPU");
    println!("  vendor:         {}", cpu.vendor);
    println!("  brand:          {}", cpu.brand);
    println!("  logical cores:  {}", cpu.logical_cores);
    match cpu.physical_cores {
        Some(n) => println!("  physical cores: {n}"),
        None => println!("  physical cores: unknown"),
    }
    match cpu.cache_size_bytes {
        Some(bytes) => println!("  cache size:     {}", falcon_hardware::format_bytes(bytes)),
        None => println!("  cache size:     unknown"),
    }
    let f = &cpu.features;
    println!("  features:");
    println!(
        "    SSE SSE2 SSE3 SSSE3: {} {} {} {}",
        yes_no(f.sse),
        yes_no(f.sse2),
        yes_no(f.sse3),
        yes_no(f.ssse3)
    );
    println!(
        "    SSE4.1 SSE4.2 AVX AVX2: {} {} {} {}",
        yes_no(f.sse4_1),
        yes_no(f.sse4_2),
        yes_no(f.avx),
        yes_no(f.avx2)
    );
    println!(
        "    FMA F16C AES POPCNT: {} {} {} {}",
        yes_no(f.fma),
        yes_no(f.f16c),
        yes_no(f.aes),
        yes_no(f.popcnt)
    );
    println!(
        "    AVX-512F/BW/DQ/VL: {} {} {} {}",
        yes_no(f.avx512f),
        yes_no(f.avx512bw),
        yes_no(f.avx512dq),
        yes_no(f.avx512vl)
    );
    println!("    BMI1 BMI2: {} {}", yes_no(f.bmi1), yes_no(f.bmi2));
    println!();

    let mem = &profile.memory;
    println!("Memory");
    println!(
        "  total:     {}",
        falcon_hardware::format_bytes(mem.total_bytes)
    );
    println!(
        "  available: {}",
        falcon_hardware::format_bytes(mem.available_bytes)
    );
    println!(
        "  used:      {}",
        falcon_hardware::format_bytes(mem.used_bytes)
    );
    println!(
        "  free:      {}",
        falcon_hardware::format_bytes(mem.free_bytes)
    );
    println!(
        "  swap:      {} total, {} used",
        falcon_hardware::format_bytes(mem.swap_total_bytes),
        falcon_hardware::format_bytes(mem.swap_used_bytes)
    );
    println!();

    println!("GPUs");
    if profile.gpus.is_empty() {
        println!("  none detected (no GPU, or GPU enumeration found nothing).");
        println!("  FALCON runs CPU-only on this machine.");
    } else {
        for (i, gpu) in profile.gpus.iter().enumerate() {
            println!("  [{}] {}", i, gpu.name);
            if let Some(pci) = &gpu.pci_address {
                println!("      PCI: {pci}");
            }
            match gpu.dedicated_memory_bytes {
                Some(bytes) => println!(
                    "      dedicated VRAM: {}",
                    falcon_hardware::format_bytes(bytes)
                ),
                None => println!("      dedicated VRAM: unknown (shared memory is not VRAM)"),
            }
            match gpu.shared_memory_bytes {
                Some(bytes) => println!(
                    "      shared memory:  {}",
                    falcon_hardware::format_bytes(bytes)
                ),
                None => println!("      shared memory:  unknown"),
            }
        }
    }
    Ok(())
}

fn backends(action: Option<BackendCommands>) -> Result<()> {
    use falcon_backends::{
        ModelFormat, ModelRequirements, SelectionRequest, WorkloadKind, default_registry, select,
    };

    let registry = default_registry();
    match action {
        None => {
            println!("FALCON.rs backends");
            println!();
            for backend in registry.backends() {
                let caps = backend.capabilities();
                println!("  {}", backend.id());
                println!("    kind:       {}", backend.kind());
                println!("    health:     {:?}", backend.health());
                println!(
                    "    formats:    {}",
                    caps.formats
                        .iter()
                        .map(|f| f.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                match caps.max_context_tokens {
                    Some(n) => println!("    max ctx:    {n} tokens"),
                    None => println!("    max ctx:    unlimited"),
                }
                println!(
                    "    streaming:  {}, cancellation: {}, gpu offload: {}",
                    yes_no(caps.streaming),
                    yes_no(caps.cancellation),
                    yes_no(caps.gpu_offload)
                );
            }
            println!();
            println!(
                "note: Phase 3 - the CPU path is a stand-in until the llama.cpp adapter lands in Phase 4."
            );
            Ok(())
        }
        Some(BackendCommands::Select {
            context,
            size_mib,
            gpu_layers,
        }) => {
            let hardware = falcon_hardware::detect()?;
            let req = SelectionRequest {
                model: ModelRequirements {
                    format: ModelFormat::Gguf,
                    context_tokens: context,
                    estimated_size_bytes: size_mib.map(|m| m * 1024 * 1024),
                    gpu_layers,
                },
                hardware: &hardware,
                workload: WorkloadKind::Interactive,
            };
            let selection = select(&registry, &req)?;
            println!("selected backend: {}", selection.backend_id);
            println!("score:            {}", selection.score);
            println!("reason:           {:?}", selection.reason);
            Ok(())
        }
    }
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
