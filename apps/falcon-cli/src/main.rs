//! `falcon` - the FALCON.rs command-line interface.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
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

    /// Generate text from a GGUF model, one shot. Loads the model,
    /// generates, prints the text, unloads.
    Run {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Prompt text.
        #[arg(long)]
        prompt: String,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the measured timing split after generating:
        /// load time, time to first token, backend wait versus
        /// FALCON work, tokens/s, and the backend's own timings.
        #[arg(long)]
        timing: bool,
        #[command(flatten)]
        sampling: SamplingArgs,
    },

    /// Chat with a GGUF model, one shot. The conversation is
    /// rendered through the model's own chat template; FALCON never
    /// invents a template. Loads the model, generates, unloads.
    Chat {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// System prompt, sent as the first turn when given.
        #[arg(long)]
        system: Option<String>,
        /// User message.
        #[arg(long)]
        user: String,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the measured timing split after generating.
        #[arg(long)]
        timing: bool,
        #[command(flatten)]
        sampling: SamplingArgs,
    },

    /// Manage local GGUF models: list, inspect, load, unload.
    Models {
        #[command(subcommand)]
        action: ModelCommands,
    },

    /// Memory budgets and estimates: what a load would need, and
    /// what this machine allows. Estimates only, never measurements.
    Memory {
        #[command(subcommand)]
        action: MemoryCommands,
    },

    /// Scheduler policy and status: how queued workloads are
    /// admitted, and what a fresh scheduler holds. A one-shot CLI
    /// process holds no workloads, so this reports policy and
    /// budgets, not live queue state.
    Scheduler {
        #[command(subcommand)]
        action: SchedulerCommands,
    },

    /// Start the local HTTP API (Phase 9). Binds localhost by
    /// default; admin endpoints need the bearer token printed at
    /// startup or set in the config. Runs until Ctrl-C.
    Serve {
        /// Bind address. Overrides the config file.
        #[arg(long, value_name = "HOST")]
        host: Option<String>,
        /// Bind port. Overrides the config file.
        #[arg(long, value_name = "PORT")]
        port: Option<u16>,
    },

    // Short top-level aliases for the most-used nested commands
    // (D-15). Each one calls the same handler as its long form,
    // with the same flags and output. The long forms still work.
    /// Short for `models load`.
    Load {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
    },

    /// Short for `models unload`.
    Unload {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },

    /// Short for `models list`.
    #[command(visible_alias = "ls")]
    List,

    /// Short for `models inspect`.
    #[command(visible_alias = "info")]
    Inspect {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },

    /// Short for `memory estimate`.
    Estimate {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Tokens processed in one batch.
        #[arg(long, default_value_t = 512)]
        batch: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
    },

    /// Short for `memory status`.
    Mem,

    /// Short for `scheduler status`.
    Sched,

    /// Download a GGUF model from Hugging Face by name, into the
    /// model directory, and register it.
    Pull {
        /// Hugging Face model: `owner/repo/file.gguf`, or
        /// `owner/repo` with `--file`.
        model: String,
        /// File name inside the repo, used with a bare `owner/repo`.
        #[arg(long, value_name = "FILE")]
        file: Option<String>,
        /// Directory to download into. Defaults to the configured
        /// model directory.
        #[arg(long, value_name = "PATH")]
        model_dir: Option<PathBuf>,
        /// Re-download even when the file already exists.
        #[arg(long)]
        force: bool,
    },
}

#[derive(Debug, Args)]
struct SamplingArgs {
    /// Max tokens to generate.
    #[arg(long, default_value_t = 128)]
    max_tokens: u32,
    /// Sampling temperature (0 = greedy).
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// Top-k filtering (0 disables it).
    #[arg(long, default_value_t = 40)]
    top_k: i32,
    /// Top-p (nucleus) filtering, (0.0, 1.0].
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    /// Repeat penalty (1.0 disables it).
    #[arg(long, default_value_t = 1.1)]
    repeat_penalty: f32,
    /// Stop sequence; repeat the flag for more than one.
    #[arg(long)]
    stop: Vec<String>,
    /// Wall-clock limit for the generation, in seconds.
    #[arg(long)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Subcommand)]
enum MemoryCommands {
    /// Estimate the memory a model load would need, from its file
    /// size and GGUF header. An estimate, not a measurement.
    Estimate {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Tokens processed in one batch.
        #[arg(long, default_value_t = 512)]
        batch: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
    },
    /// Show this machine's memory snapshot and FALCON's budgets.
    Status,
}

#[derive(Debug, Subcommand)]
enum SchedulerCommands {
    /// Show the scheduler policy and budgets. A one-shot process
    /// holds no workloads, so the queue is always empty here.
    Status,
}

#[derive(Debug, Subcommand)]
enum ModelCommands {
    /// List models found in the model directory, with state.
    List,
    /// Show metadata for one model, from its GGUF header.
    Inspect {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },
    /// Load a model through the manager. One-shot CLI: the model
    /// is unloaded again before exit.
    Load {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
    },
    /// Unload a loaded model.
    Unload {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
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
        Some(Commands::Run {
            model,
            prompt,
            context,
            gpu_layers,
            timing,
            sampling,
        }) => run_model(
            cli.config.as_deref(),
            model,
            &prompt,
            sampling,
            context,
            gpu_layers,
            timing,
        ),
        Some(Commands::Chat {
            model,
            system,
            user,
            context,
            gpu_layers,
            timing,
            sampling,
        }) => chat_model(
            cli.config.as_deref(),
            model,
            system,
            &user,
            sampling,
            context,
            gpu_layers,
            timing,
        ),
        Some(Commands::Models { action }) => models(cli.config.as_deref(), action),
        Some(Commands::Memory { action }) => memory(cli.config.as_deref(), action),
        Some(Commands::Scheduler { action }) => scheduler(cli.config.as_deref(), action),
        Some(Commands::Serve { host, port }) => serve(cli.config.as_deref(), host, port),
        // Alias dispatch (D-15): same handlers as the long forms.
        Some(Commands::Load {
            model,
            context,
            gpu_layers,
        }) => models(
            cli.config.as_deref(),
            ModelCommands::Load {
                model,
                context,
                gpu_layers,
            },
        ),
        Some(Commands::Unload { model }) => {
            models(cli.config.as_deref(), ModelCommands::Unload { model })
        }
        Some(Commands::List) => models(cli.config.as_deref(), ModelCommands::List),
        Some(Commands::Inspect { model }) => {
            models(cli.config.as_deref(), ModelCommands::Inspect { model })
        }
        Some(Commands::Estimate {
            model,
            context,
            batch,
            gpu_layers,
        }) => memory(
            cli.config.as_deref(),
            MemoryCommands::Estimate {
                model,
                context,
                batch,
                gpu_layers,
            },
        ),
        Some(Commands::Mem) => memory(cli.config.as_deref(), MemoryCommands::Status),
        Some(Commands::Sched) => scheduler(cli.config.as_deref(), SchedulerCommands::Status),
        Some(Commands::Pull {
            model,
            file,
            model_dir,
            force,
        }) => pull(
            cli.config.as_deref(),
            &model,
            file.as_deref(),
            model_dir.as_deref(),
            force,
        ),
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
    println!("  status:  Phase 12 - Stability, reliability, distribution");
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
    // Memory budget from the live snapshot: total minus the
    // effective OS headroom, capped by max_ram_bytes when set.
    let profile = falcon_hardware::detect()?;
    let snapshot = falcon_memory::MemorySnapshot::from_profile(&profile);
    let budget = falcon_memory::RamBudget::from_snapshot(&snapshot, &config.memory);
    println!(
        "  memory:    {} usable of {} total ({} OS headroom)",
        falcon_hardware::format_bytes(budget.usable_bytes),
        falcon_hardware::format_bytes(budget.total_bytes),
        falcon_hardware::format_bytes(budget.os_headroom_bytes),
    );
    println!("  log level: {}", config.logging.level);
    // Live process diagnostics: RSS and open file descriptors
    // right now, so a leak shows up here before it shows up as
    // an OOM. Both are best effort on Linux; unknown stays
    // unknown instead of a guessed number.
    match falcon_telemetry::rss_bytes() {
        Some(bytes) => println!("  rss:       {}", falcon_hardware::format_bytes(bytes)),
        None => println!("  rss:       unknown"),
    }
    match falcon_telemetry::open_fds() {
        Some(n) => println!("  open fds:  {n}"),
        None => println!("  open fds:  unknown"),
    }
    println!(
        "  gpu:       {} detected, Vulkan loader {}",
        profile.gpus.len(),
        if profile.vulkan_loader_present {
            "present"
        } else {
            "absent"
        }
    );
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
    println!("note: the API runs with `falcon serve` (Phase 9).");
    println!(
        "note: GPU offload needs a Vulkan build (`--features vulkan`) and a GPU device (Phase 10)."
    );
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
            match &gpu.driver {
                Some(driver) => println!("      driver: {driver}"),
                None => println!("      driver: unknown"),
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
    println!(
        "  Vulkan loader:  {}",
        if profile.vulkan_loader_present {
            "present (libvulkan.so.1 found)"
        } else {
            "absent (no Vulkan runtime here)"
        }
    );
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

/// Layer count for a load: the `--gpu-layers` flag wins, then the
/// `[gpu] default_layers` from the config. `None` stays CPU-only.
fn resolve_gpu_layers(
    flag: Option<u32>,
    config: &falcon_core::config::FalconConfig,
) -> Option<u32> {
    flag.or(config.gpu.default_layers)
}

fn run_model(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    prompt: &str,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    timing: bool,
) -> Result<()> {
    use falcon_backends::{GenerationRequest, ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

    let config = load_config(config_path)?;
    // Logging must be up before the backend loads, or the GPU
    // fallback warning (and any other backend log) is dropped.
    init_logging(&config.logging.level)?;
    let hardware = falcon_hardware::detect()?;
    let mut engine = InferenceEngine::with_default_backends();
    // Loads reserve memory first, as `models load` does; a load
    // that does not fit the budget is refused before the backend
    // sees the model.
    engine.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
    let spec = ModelSpec {
        path: model,
        format: ModelFormat::Gguf,
        context_tokens: context,
        gpu_layers: resolve_gpu_layers(gpu_layers, &config),
    };
    let load_started = std::time::Instant::now();
    let backend_id = engine.load(&spec, &hardware)?;
    let load_time = load_started.elapsed();
    eprintln!("loaded model on backend '{backend_id}'");
    let req = GenerationRequest {
        prompt: prompt.to_string(),
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repeat_penalty: sampling.repeat_penalty,
        stop_sequences: sampling.stop,
        context_limit: None,
        timeout: sampling.timeout_secs.map(std::time::Duration::from_secs),
        cancellation: None,
        ..Default::default()
    };
    let out = engine.generate(&req)?;
    print!("{}", out.text);
    println!();
    if out.cancelled {
        eprintln!(
            "note: generation was cancelled after {} tokens",
            out.tokens_generated
        );
    } else if !out.finished {
        eprintln!("note: generation ended before finishing");
    }
    if timing {
        print_timing(&out.timing, load_time);
    }
    engine.shutdown()?;
    Ok(())
}

/// Print the measured timing split to stderr: load time, time to
/// the first token, the drain split (backend wait versus FALCON
/// work), and the backend's own prompt and token speeds when it
/// reported them. All numbers are measured on this run.
fn print_timing(timing: &falcon_telemetry::GenerationTiming, load_time: std::time::Duration) {
    eprintln!("timing:");
    eprintln!("  load:               {:?}", load_time);
    eprintln!("  setup:              {:?}", timing.setup);
    eprintln!("  time to first token: {:?}", timing.time_to_first_token);
    eprintln!("  backend wait:       {:?}", timing.backend_wait);
    eprintln!("  falcon work:        {:?}", timing.falcon_work);
    eprintln!("  total:              {:?}", timing.total);
    match timing.tokens_per_second() {
        Some(tok_s) => eprintln!("  tokens/s:           {tok_s:.1}"),
        None => eprintln!("  tokens/s:           n/a"),
    }
    eprintln!(
        "  falcon overhead:    {:.2}%",
        timing.falcon_overhead_fraction() * 100.0
    );
    match timing.backend {
        Some(backend) => {
            eprintln!(
                "  backend prompt eval: {:.2} ms for {} tokens ({:.1} tok/s)",
                backend.prompt_eval_ms,
                backend.prompt_tokens,
                backend.prompt_tokens_per_second().unwrap_or(0.0)
            );
            eprintln!(
                "  backend token eval:  {:.2} ms for {} tokens ({:.1} tok/s)",
                backend.eval_ms,
                backend.eval_tokens,
                backend.eval_tokens_per_second().unwrap_or(0.0)
            );
        }
        None => eprintln!("  backend timings:    not reported"),
    }
}

fn chat_model(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    system: Option<String>,
    user: &str,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    timing: bool,
) -> Result<()> {
    use falcon_backends::{ChatMessage, GenerationRequest, ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

    let config = load_config(config_path)?;
    // Logging must be up before the backend loads, or the GPU
    // fallback warning (and any other backend log) is dropped.
    init_logging(&config.logging.level)?;
    let hardware = falcon_hardware::detect()?;
    let mut engine = InferenceEngine::with_default_backends();
    // Loads reserve memory first, as `models load` does.
    engine.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
    let spec = ModelSpec {
        path: model,
        format: ModelFormat::Gguf,
        context_tokens: context,
        gpu_layers: resolve_gpu_layers(gpu_layers, &config),
    };
    let load_started = std::time::Instant::now();
    let backend_id = engine.load(&spec, &hardware)?;
    let load_time = load_started.elapsed();
    eprintln!("loaded model on backend '{backend_id}'");
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(ChatMessage::system(system));
    }
    messages.push(ChatMessage::user(user));
    let base = GenerationRequest {
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repeat_penalty: sampling.repeat_penalty,
        stop_sequences: sampling.stop,
        context_limit: None,
        timeout: sampling.timeout_secs.map(std::time::Duration::from_secs),
        cancellation: None,
        ..Default::default()
    };
    let out = engine.generate_chat(&messages, &base)?;
    print!("{}", out.text);
    println!();
    if out.cancelled {
        eprintln!(
            "note: generation was cancelled after {} tokens",
            out.tokens_generated
        );
    } else if !out.finished {
        eprintln!("note: generation ended before finishing");
    }
    if timing {
        print_timing(&out.timing, load_time);
    }
    engine.shutdown()?;
    Ok(())
}

fn models(config_path: Option<&std::path::Path>, action: ModelCommands) -> Result<()> {
    use falcon_models::{ModelManager, ModelRegistry, default_registry_path};

    let config = load_config(config_path)?;
    // Logging must be up before a model loads, or the GPU
    // fallback warning (and any other backend log) is dropped.
    init_logging(&config.logging.level)?;
    let registry_path = default_registry_path();
    let registry = ModelRegistry::load(&registry_path)?;
    let mut manager = ModelManager::with_default_backends(registry);
    // Discover every run so files added to the model dir show up.
    manager.discover(&config.model_dir)?;

    match action {
        ModelCommands::List => {
            println!("FALCON.rs models (dir: {})", config.model_dir.display());
            println!();
            if manager.records().is_empty() {
                println!("  no models found.");
            }
            for record in manager.records().values() {
                println!(
                    "  {} [{}]",
                    record.name,
                    format!("{:?}", record.state).to_lowercase()
                );
                println!("    {}", record.path.display());
                if let Some(err) = &record.last_error {
                    println!("    last error: {err}");
                }
            }
            Ok(())
        }
        ModelCommands::Inspect { model } => {
            let path = resolve_model_path(&manager, &config.model_dir, &model)?;
            let meta = manager.inspect(&path)?;
            println!("  name:         {}", meta.name);
            println!("  path:         {}", meta.path.display());
            println!("  format:       {}", meta.format);
            println!(
                "  size:         {}",
                falcon_hardware::format_bytes(meta.size_bytes)
            );
            println!(
                "  architecture: {}",
                meta.architecture.as_deref().unwrap_or("unknown")
            );
            println!(
                "  quantization: {}",
                meta.quantization.as_deref().unwrap_or("unknown")
            );
            match meta.context_length {
                Some(n) => println!("  context:      {n} tokens"),
                None => println!("  context:      unknown"),
            }
            match meta.layer_count {
                Some(n) => println!("  layers:       {n}"),
                None => println!("  layers:       unknown"),
            }
            Ok(())
        }
        ModelCommands::Load {
            model,
            context,
            gpu_layers,
        } => {
            let path = resolve_model_path(&manager, &config.model_dir, &model)?;
            let name = manager.register(&path)?;
            let hardware = falcon_hardware::detect()?;
            // Loads reserve memory first; a load that does not fit
            // the budget is refused before the backend sees it.
            manager.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
            let backend = manager.load(
                &name,
                context,
                resolve_gpu_layers(gpu_layers, &config),
                &hardware,
            )?;
            println!("loaded '{name}' via backend '{backend}'");
            println!(
                "note: one-shot CLI, unloading on exit; persistent serving comes with the API in Phase 9."
            );
            manager.unload(&name)?;
            println!("unloaded '{name}'.");
            manager.registry().save(&registry_path)?;
            Ok(())
        }
        ModelCommands::Unload { model } => {
            let name = resolve_model_name(&manager, &config.model_dir, &model)?;
            manager.unload(&name)?;
            println!("unloaded '{name}'.");
            Ok(())
        }
    }
}

fn pull(
    config_path: Option<&std::path::Path>,
    spec: &str,
    file: Option<&str>,
    model_dir: Option<&std::path::Path>,
    force: bool,
) -> Result<()> {
    use falcon_models::pull::{PullRequest, download, parse_pull_spec};
    use falcon_models::{ModelManager, ModelRegistry, default_registry_path};
    use std::io::Write;

    let config = load_config(config_path)?;
    init_logging(&config.logging.level)?;
    let registry_path = default_registry_path();
    let registry = ModelRegistry::load(&registry_path)?;
    let mut manager = ModelManager::with_default_backends(registry);
    manager.discover(&config.model_dir)?;

    let (repo, file_name) = parse_pull_spec(spec, file)?;
    let model_dir = model_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| config.model_dir.clone());
    // Gated repos need a token; public repos work without one.
    // The token is only ever sent as a header, never printed.
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    // Test seam: point downloads at a local server instead of
    // Hugging Face. Only read in tests, never a user option.
    let base_url = std::env::var("FALCON_HF_BASE_URL").ok();
    let mut progress = |downloaded: u64, total: Option<u64>| {
        match total {
            Some(total) if total > 0 => {
                let percent = (downloaded as f64 / total as f64 * 100.0).min(100.0);
                eprint!(
                    "\rdownloaded {} / {} ({percent:.0}%)",
                    falcon_hardware::format_bytes(downloaded),
                    falcon_hardware::format_bytes(total),
                );
            }
            _ => eprint!(
                "\rdownloaded {} (total unknown)",
                falcon_hardware::format_bytes(downloaded)
            ),
        }
        let _ = std::io::stderr().flush();
    };
    let path = download(PullRequest {
        repo: &repo,
        file: &file_name,
        model_dir: &model_dir,
        force,
        token: token.as_deref(),
        base_url: base_url.as_deref(),
        on_progress: Some(&mut progress),
    })?;
    eprintln!();
    let name = manager.register(&path)?;
    manager.registry().save(&registry_path)?;
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    println!("pulled '{name}' ({})", falcon_hardware::format_bytes(size));
    println!("  path: {}", path.display());
    println!("registered '{name}'; see it with `falcon list`.");
    Ok(())
}

fn memory(config_path: Option<&std::path::Path>, action: MemoryCommands) -> Result<()> {
    use falcon_memory::{EstimateInputs, MemoryManager};

    let config = load_config(config_path)?;
    match action {
        MemoryCommands::Estimate {
            model,
            context,
            batch,
            gpu_layers,
        } => {
            // Metadata is best effort: a header that cannot be read
            // still gets an estimate from file size and context.
            let (architecture, quantization, layer_count, size) =
                match falcon_models::read_metadata(&model) {
                    Ok(meta) => (
                        meta.architecture,
                        meta.quantization,
                        meta.layer_count,
                        meta.size_bytes,
                    ),
                    Err(_) => (
                        None,
                        None,
                        None,
                        std::fs::metadata(&model).map(|m| m.len()).map_err(|e| {
                            FalconError::Io {
                                path: Some(model.clone()),
                                source: e,
                            }
                        })?,
                    ),
                };
            // The VRAM split applies only with dedicated VRAM; a
            // shared-memory GPU keeps the weights in RAM.
            let gpu_layers = resolve_gpu_layers(gpu_layers, &config);
            let gpu_offload_fraction = match (gpu_layers, layer_count) {
                (Some(layers), Some(total)) => {
                    let hardware = falcon_hardware::detect()?;
                    let dedicated = hardware
                        .gpus
                        .iter()
                        .any(|g| g.dedicated_memory_bytes.is_some());
                    falcon_memory::offload_fraction(layers, total, dedicated)
                }
                _ => None,
            };
            let inputs = EstimateInputs {
                file_size_bytes: size,
                architecture,
                quantization,
                context_tokens: context,
                batch_tokens: batch,
                gpu_layers,
                gpu_offload_fraction,
                kv_bytes_per_token: None,
            };
            let estimate = MemoryManager::estimate(&inputs);
            println!("estimate for {}", model.display());
            println!("  (an estimate, not a measurement)");
            for component in &estimate.components {
                println!(
                    "  {:<17} {}",
                    component.name,
                    falcon_hardware::format_bytes(component.bytes)
                );
            }
            println!(
                "  {:<17} {}",
                "total RAM",
                falcon_hardware::format_bytes(estimate.ram_bytes)
            );
            match estimate.vram_bytes {
                Some(bytes) => println!(
                    "  {:<17} {}",
                    "total VRAM",
                    falcon_hardware::format_bytes(bytes)
                ),
                None => println!("  total VRAM:     none (CPU-only load)"),
            }
            Ok(())
        }
        MemoryCommands::Status => {
            let profile = falcon_hardware::detect()?;
            let snapshot = MemoryManager::snapshot(&profile);
            let manager = MemoryManager::new(config.memory.clone());
            let ram = manager.ram_budget(&snapshot);
            println!("FALCON.rs memory");
            println!();
            println!("Host");
            println!(
                "  total RAM:      {}",
                falcon_hardware::format_bytes(snapshot.total_ram_bytes)
            );
            println!(
                "  available RAM:  {}",
                falcon_hardware::format_bytes(snapshot.available_ram_bytes)
            );
            match snapshot.total_vram_bytes {
                Some(bytes) => {
                    println!("  total VRAM:     {}", falcon_hardware::format_bytes(bytes))
                }
                None => println!("  total VRAM:     unknown (integrated GPU, not guessed)"),
            }
            println!();
            println!("Budget");
            println!(
                "  OS headroom:    {}",
                falcon_hardware::format_bytes(ram.os_headroom_bytes)
            );
            println!(
                "  usable RAM:     {}",
                falcon_hardware::format_bytes(ram.usable_bytes)
            );
            match manager.vram_budget(&snapshot) {
                Some(vram) => println!(
                    "  usable VRAM:    {}",
                    falcon_hardware::format_bytes(vram.usable_bytes)
                ),
                None => println!("  usable VRAM:    unknown total, no VRAM budget"),
            }
            println!(
                "  reserved now:   {} RAM, {} VRAM (this process holds no reservations)",
                falcon_hardware::format_bytes(manager.reserved_ram()),
                falcon_hardware::format_bytes(manager.reserved_vram()),
            );
            Ok(())
        }
    }
}

/// Resolve a model argument to a file path: an existing path wins,
/// then a registered name, then `<model_dir>/<name>[.gguf]`.
fn resolve_model_path(
    manager: &falcon_models::ModelManager,
    model_dir: &PathBuf,
    arg: &str,
) -> Result<PathBuf> {
    let as_path = PathBuf::from(arg);
    if as_path.exists() {
        return Ok(as_path);
    }
    if let Some(record) = manager.records().get(arg) {
        return Ok(record.path.clone());
    }
    for candidate in [model_dir.join(arg), model_dir.join(format!("{arg}.gguf"))] {
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(FalconError::Internal(format!(
        "unknown model '{arg}' (no such file or registered name)"
    )))
}

fn resolve_model_name(
    manager: &falcon_models::ModelManager,
    model_dir: &PathBuf,
    arg: &str,
) -> Result<String> {
    let path = resolve_model_path(manager, model_dir, arg)?;
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .ok_or_else(|| {
            FalconError::Internal(format!("file '{}' has no usable name", path.display()))
        })
}

fn scheduler(config_path: Option<&std::path::Path>, action: SchedulerCommands) -> Result<()> {
    use falcon_memory::MemoryManager;
    use falcon_scheduler::Scheduler;

    let config = load_config(config_path)?;
    match action {
        SchedulerCommands::Status => {
            let profile = falcon_hardware::detect()?;
            let snapshot = MemoryManager::snapshot(&profile);
            let scheduler = Scheduler::new(MemoryManager::new(config.memory.clone()), snapshot);
            let policy = scheduler.config();
            let status = scheduler.status();
            println!("FALCON.rs scheduler");
            println!();
            println!("Policy");
            println!(
                "  sequential per model: {} generation at a time",
                policy.max_running_per_model
            );
            println!("  eviction policy:    {:?}", policy.eviction_policy);
            println!(
                "  aging:              +1 level per {}s waiting, priority floor after {}s",
                policy.aging.aging_interval.as_secs(),
                policy.aging.floor.as_secs()
            );
            println!();
            println!("This process");
            println!("  queued:             {}", status.queued);
            println!("  running:            {}", status.running);
            println!(
                "  reserved:           {}",
                falcon_hardware::format_bytes(status.reserved_ram_bytes)
            );
            println!("  models loaded:      {}", status.models_loaded);
            println!(
                "note: a one-shot CLI process holds no workloads; the scheduler runs live in the API (`falcon serve`)."
            );
            Ok(())
        }
    }
}

fn serve(
    config_path: Option<&std::path::Path>,
    host: Option<String>,
    port: Option<u16>,
) -> Result<()> {
    let mut config = load_config(config_path)?;
    if let Some(host) = host {
        config.api.host = host;
    }
    if let Some(port) = port {
        config.api.port = port;
    }
    config.validate(None)?;
    init_logging(&config.logging.level)?;
    falcon_api::run_server(config)
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
