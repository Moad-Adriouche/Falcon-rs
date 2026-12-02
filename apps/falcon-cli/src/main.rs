//! `falcon` — the FALCON.rs command-line interface.
//!
//! Phase 1 commands only: `--version`, `--help`, `doctor`.
//! No command may pretend to perform functionality that has not
//! been implemented yet (no `hardware`, `models`, `run`, `serve`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};
use falcon_core::error::{FalconError, Result};
use falcon_core::{Runtime, init_logging, load_config};

/// FALCON.rs — a local AI inference engine (CPU-first, GPU optional).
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
    /// initialise logging and the runtime, then shut down cleanly.
    /// Reports toolchain and runtime status. Does not touch hardware
    /// detection or inference — those do not exist yet.
    Doctor,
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
    println!("  status:  Phase 1 — core foundation only");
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
    println!("doctor: OK — no problems found.");
    println!(
        "note: hardware detection, backends, models, inference and the API are not implemented yet (Phases 2-9)."
    );
    Ok(())
}
