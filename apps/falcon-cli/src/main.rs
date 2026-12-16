//! `falcon` - the FALCON.rs command-line interface.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
use falcon_core::error::{FalconError, Result};
use falcon_core::{Runtime, init_logging, load_config};

mod bench;

mod mcp;

mod repl;

mod server;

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

    /// Suggest a model for this PC from its detected specs (RAM,
    /// cores, architecture, GPU). Prints the tier, a primary
    /// recommendation, alternatives and the pull command for each.
    /// Nothing is downloaded; run `falcon pull` yourself when ready.
    Suggest {
        /// Print the suggestion as JSON instead of text.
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
        /// Prompt text. Conflicts with `--prompt-file`.
        #[arg(long, conflicts_with = "prompt_file")]
        prompt: Option<String>,
        /// Read the prompt from a file; `-` reads stdin to EOF.
        /// Conflicts with `--prompt`.
        #[arg(long, value_name = "PATH", conflicts_with = "prompt")]
        prompt_file: Option<PathBuf>,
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

    /// Embed texts with a GGUF model, one shot. Loads the model,
    /// embeds each text (mean pooling, L2-normalised vectors),
    /// prints the dimension and first values, unloads.
    Embed {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Text to embed. Repeat for more texts.
        #[arg(long)]
        text: Vec<String>,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the full vectors as JSON instead of a summary.
        #[arg(long)]
        json: bool,
    },

    /// Chat with a GGUF model, one shot. The conversation is
    /// rendered through the model's own chat template; FALCON never
    /// invents a template. Loads the model, generates, unloads.
    Chat {
        /// Path to a GGUF model file. Required unless --mission
        /// is given; conflicts with --mission.
        #[arg(long, value_name = "PATH")]
        model: Option<PathBuf>,
        /// Named mission from [missions] in the config. Resolves
        /// the model and system prompt from the mission; conflicts
        /// with --model and --system.
        #[arg(long, value_name = "NAME")]
        mission: Option<String>,
        /// System prompt, sent as the first turn when given.
        #[arg(long)]
        system: Option<String>,
        /// User message. Conflicts with `--user-file`.
        #[arg(long, conflicts_with = "user_file")]
        user: Option<String>,
        /// Read the user message from a file; `-` reads stdin to
        /// EOF. Conflicts with `--user`.
        #[arg(long, value_name = "PATH", conflicts_with = "user")]
        user_file: Option<PathBuf>,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the measured timing split after generating.
        #[arg(long)]
        timing: bool,
        /// Save the exchange as a conversation. The value is the
        /// title; without one, the first 40 chars of the user
        /// message are used.
        #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "")]
        save: Option<String>,
        /// Save the exchange under this project. The project must
        /// exist (see `falcon project create`); `--project` implies
        /// saving, so `--save` is only needed to pick the title.
        #[arg(long, value_name = "NAME")]
        project: Option<String>,
        /// Tools the model may call, as a JSON file holding an
        /// array of OpenAI-shaped function tools. The tools are
        /// described to the model in the prompt and any calls it
        /// emits are printed after the reply; nothing is executed.
        #[arg(long, value_name = "PATH")]
        tools: Option<PathBuf>,
        #[command(flatten)]
        sampling: SamplingArgs,
    },

    /// Chat with a GGUF model, interactively. Loads the model
    /// once, then reads turns from stdin until /quit or EOF; the
    /// full conversation is sent through the model's chat template
    /// each turn. /help lists the in-session commands.
    Repl {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// System prompt, sent as the first turn when given.
        #[arg(long)]
        system: Option<String>,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Save the session as a conversation when it ends. The
        /// value is the title; without one, the first 40 chars of
        /// the first user message are used.
        #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "")]
        save: Option<String>,
        /// Save the session under this project. The project must
        /// exist (see `falcon project create`); `--project` implies
        /// saving, so `--save` is only needed to pick the title.
        #[arg(long, value_name = "NAME")]
        project: Option<String>,
        #[command(flatten)]
        sampling: SamplingArgs,
    },

    /// Saved conversations: list, show, delete, star, export.
    Conversations {
        #[command(subcommand)]
        action: ConversationCommands,
    },

    /// Named projects: scope conversations and files under one
    /// name. A project is a directory with a `project.json`, not
    /// a new engine concept.
    Project {
        #[command(subcommand)]
        action: ProjectCommands,
    },

    /// Recent generation runs: time, kind, model, tokens,
    /// tokens/s, outcome. Newest first.
    Activity {
        /// How many runs to show.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },

    /// Tokenize text with a GGUF model's own tokenizer. Loads the
    /// model, tokenizes, unloads. Prints the token count, each
    /// token id and its decoded piece.
    Tokenize {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Text to tokenize. Conflicts with `--text-file`.
        #[arg(long, conflicts_with = "text_file")]
        text: Option<String>,
        /// File to read the text from; `-` reads stdin. Conflicts
        /// with `--text`.
        #[arg(long, value_name = "PATH")]
        text_file: Option<PathBuf>,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print machine-readable JSON instead of text.
        #[arg(long)]
        json: bool,
    },

    /// Benchmark a GGUF model: load it once, run the same prompt
    /// N times, and report prompt-processing and generation speed
    /// per repetition. Fixed greedy sampling, one warmup rep.
    Bench {
        /// Path to a GGUF model file.
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
        /// Prompt text. Fixed default so runs are comparable.
        #[arg(long, default_value = bench::DEFAULT_PROMPT, conflicts_with = "prompt_file")]
        prompt: String,
        /// Read the prompt from a file; "-" reads stdin.
        #[arg(long, value_name = "PATH")]
        prompt_file: Option<String>,
        /// Context window in tokens.
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Max tokens to generate per repetition.
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..))]
        max_tokens: u32,
        /// Measured repetitions (plus one warmup rep by default).
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
        repetitions: u32,
        /// Run one unmeasured warmup repetition first. On by
        /// default; accepted for explicitness.
        #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "no_warmup")]
        warmup: bool,
        /// Skip the warmup repetition.
        #[arg(long, action = clap::ArgAction::SetTrue)]
        no_warmup: bool,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the full report as JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// Write the JSON report to this file (needs --json).
        #[arg(long, value_name = "PATH", requires = "json")]
        output: Option<PathBuf>,
    },

    /// Manage local GGUF models: list, inspect, load, unload, remove.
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
        /// Server-wide sampling defaults for requests that do
        /// not set their own. Each flag overrides the matching
        /// `[api.sampling]` config value for this run.
        #[command(flatten)]
        sampling: ServeSamplingArgs,
    },

    /// Show what a running server holds: loaded model, queue,
    /// memory, uptime. Needs a server (`falcon serve`).
    Ps {
        /// Print the server status as JSON instead of text.
        #[arg(long)]
        json: bool,
    },

    /// Load or unload a model on a running server, through the
    /// API. Needs `api.admin_token` in the config.
    Remote {
        #[command(subcommand)]
        action: RemoteCommands,
    },

    /// Restart the model on a running server: unload it, then
    /// load it again. With `--model`, load that model instead.
    /// `--all` means the same thing for now: the server loads
    /// one model at a time.
    Restart {
        /// Model to load after the unload, instead of the one
        /// that was loaded.
        #[arg(long, value_name = "NAME")]
        model: Option<String>,
        /// Restart every loaded model. Same as plain `restart`
        /// today: the server holds one model at a time.
        #[arg(long)]
        all: bool,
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
    List {
        /// Only show models in this lifecycle state.
        #[arg(long, value_name = "STATE")]
        state: Option<String>,
        /// Only show models with this quantization, e.g. Q4_K_M.
        #[arg(long, value_name = "QUANT")]
        quant: Option<String>,
        /// Only show models with this architecture, e.g. llama.
        #[arg(long, value_name = "ARCH")]
        arch: Option<String>,
    },

    /// Short for `models inspect`.
    #[command(visible_alias = "info")]
    Inspect {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },

    /// Short for `models remove`.
    Rm {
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

    /// Named missions from [missions] in the config: a model plus
    /// a system prompt and sampling defaults, run by name.
    Mission {
        #[command(subcommand)]
        action: MissionCommands,
    },

    /// Print shell completion scripts for `falcon` to stdout.
    /// Pipe the output into your shell's completion directory.
    Completions {
        /// Shell to generate completions for.
        shell: clap_complete::Shell,
    },

    /// View and change the runtime configuration. `set` writes
    /// the config file; `reset` deletes it, restoring defaults.
    Config {
        #[command(subcommand)]
        action: ConfigCommands,
    },

    /// Check for a newer FALCON release and for model updates.
    /// Reports only what can actually be determined; a check
    /// that cannot reach the release list or Hugging Face says
    /// so instead of claiming "up to date".
    CheckUpdates,

    /// Manage API keys for the server's admin endpoints. Keys
    /// are accepted wherever the D-06 admin token is accepted.
    /// The full secret is printed once at creation, never again.
    Apikeys {
        #[command(subcommand)]
        action: ApiKeyCommands,
    },

    /// Manage MCP servers: registry, lifecycle and inspection.
    /// Registry + stdio only; MCP tools are not bridged into
    /// chat or generation.
    Mcp {
        #[command(subcommand)]
        action: McpCommands,
    },
}

#[derive(Debug, Subcommand)]
enum ApiKeyCommands {
    /// Create a key and print its secret once. Copy the secret
    /// now: it is stored as a hash only and never shown again.
    Generate {
        /// Human-readable name for the key.
        #[arg(long)]
        name: String,
        /// Days until the key expires. Omitted means no expiry.
        #[arg(long, value_name = "N")]
        expires_days: Option<i64>,
    },
    /// List keys: id, name, prefix, created, expiry, status.
    /// No secrets are shown.
    List,
    /// Revoke a key by id or prefix. The record stays, marked
    /// revoked, and the key stops working at once.
    Revoke {
        /// Key id or prefix.
        id: String,
    },
    /// Delete a key by id or prefix. The record is removed.
    Delete {
        /// Key id or prefix.
        id: String,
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
    /// Sampler seed for repeatable runs. Without it the backend
    /// picks a seed per run. Repeats only for the same model,
    /// prompt and flags; greedy decoding ignores it.
    #[arg(long)]
    seed: Option<u64>,
    /// Min-p filtering, 0.0-1.0. 0.0 disables it.
    #[arg(long, default_value_t = 0.0, value_parser = parse_min_p)]
    min_p: f32,
    /// Inference threads for the backend context. Without it the
    /// backend default applies (llama.cpp: 4).
    #[arg(long, value_parser = parse_threads)]
    threads: Option<u32>,
    /// Threads for prompt processing (batch decode). Without it
    /// the hardware thread count applies (8 on the 4-core /
    /// 8-thread ThinkPad). Generation keeps `--threads`.
    #[arg(long, value_parser = parse_threads)]
    batch_threads: Option<u32>,
    /// Ask the backend for flash attention. On this CPU build it
    /// is honoured when the model architecture has CPU flash
    /// attention kernels; the context log reports whether it took
    /// effect, and generation continues without it otherwise.
    #[arg(long)]
    flash_attn: bool,
}

/// Default batch threads (prompt processing): the hardware
/// thread count, else 8 when that cannot be read. Prompt
/// processing is parallel-friendly, single-token generation is
/// not, so batch gets every thread while generation keeps the
/// backend default. Shared by `run`/`chat`/`repl` and `serve`,
/// so every path defaults the same way.
fn default_batch_threads() -> u32 {
    std::thread::available_parallelism()
        .ok()
        .map(|n| n.get() as u32)
        .unwrap_or(8)
}

impl SamplingArgs {
    /// Batch threads for the request: the flag when given, else
    /// `default_batch_threads`. Always `Some`, so prompt
    /// processing never silently falls back to the generation
    /// thread count.
    fn resolved_batch_threads(&self) -> Option<u32> {
        Some(self.batch_threads.unwrap_or_else(default_batch_threads))
    }
}

/// Sampling defaults for `falcon serve`, same flags as
/// `run`/`chat`. Every field is optional: a flag wins, then
/// `[api.sampling]` in the config, then the built-in default.
/// A request that sets its own sampling still wins over both.
#[derive(Debug, Args)]
struct ServeSamplingArgs {
    /// Default max tokens to generate.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Default sampling temperature (0 = greedy).
    #[arg(long)]
    temperature: Option<f32>,
    /// Default top-k filtering (0 disables it).
    #[arg(long)]
    top_k: Option<i32>,
    /// Default top-p (nucleus) filtering, (0.0, 1.0].
    #[arg(long)]
    top_p: Option<f32>,
    /// Default repeat penalty (1.0 disables it).
    #[arg(long)]
    repeat_penalty: Option<f32>,
    /// Default sampler seed for repeatable runs.
    #[arg(long)]
    seed: Option<u64>,
    /// Default min-p filtering, 0.0-1.0. 0.0 disables it.
    #[arg(long, value_parser = parse_min_p)]
    min_p: Option<f32>,
    /// Threads for prompt processing (batch decode). Without it
    /// the `[api.sampling] batch_threads` config value applies,
    /// else the hardware thread count, the same default as
    /// `run`/`chat`. Generation keeps the backend default.
    #[arg(long, value_parser = parse_threads)]
    batch_threads: Option<u32>,
}

#[derive(Debug, Subcommand)]
enum MissionCommands {
    /// List configured missions: name, model, system present.
    List,
    /// Show one mission's full definition.
    Show {
        /// Mission name from [missions] in the config.
        name: String,
    },
    /// Run one mission: one-shot chat through the mission's
    /// model and system prompt.
    Run {
        /// Mission name from [missions] in the config.
        name: String,
        /// User message.
        #[arg(long)]
        user: String,
        /// Context window in tokens. Overrides the mission's.
        #[arg(long)]
        context: Option<u32>,
        /// Layers to offload to the GPU. 0 forces CPU-only.
        #[arg(long)]
        gpu_layers: Option<u32>,
        /// Print the measured timing split after generating.
        #[arg(long)]
        timing: bool,
        #[command(flatten)]
        sampling: MissionSamplingArgs,
    },
}

/// Sampling overrides for `falcon mission run`. Every field is
/// optional: a flag wins, then the mission's value, then the
/// built-in default (128 tokens, 0.7, 0.9).
#[derive(Debug, Args)]
struct MissionSamplingArgs {
    /// Max tokens to generate.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Sampling temperature (0 = greedy).
    #[arg(long)]
    temperature: Option<f32>,
    /// Top-p (nucleus) filtering, (0.0, 1.0].
    #[arg(long)]
    top_p: Option<f32>,
}

#[derive(Debug, Subcommand)]
enum ConfigCommands {
    /// Print the effective configuration, one `key = value` line
    /// per setting, and where it came from.
    List,
    /// Print the value of one configuration key.
    Get {
        /// Dotted key, e.g. `api.port`, `memory.max_ram_bytes`.
        key: String,
    },
    /// Set one configuration key, writing the config file.
    /// The key must exist and the value must parse for its type;
    /// an invalid set writes nothing.
    Set {
        /// Dotted key, e.g. `api.port`, `memory.max_ram_bytes`.
        key: String,
        /// New value. `unset` clears an optional key.
        value: String,
    },
    /// Restore defaults by deleting the config file.
    Reset,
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
    /// Filters narrow the list; the active filter is printed
    /// in the header.
    List {
        /// Only show models in this lifecycle state:
        /// discovered, registered, loading, loaded, running,
        /// unloading, unloaded, failed.
        #[arg(long, value_name = "STATE")]
        state: Option<String>,
        /// Only show models with this quantization, e.g. Q4_K_M.
        /// Read from the GGUF header; a file whose header cannot
        /// be read is skipped while this filter is on.
        #[arg(long, value_name = "QUANT")]
        quant: Option<String>,
        /// Only show models with this architecture, e.g. llama.
        /// Read from the GGUF header, same rule as `--quant`.
        #[arg(long, value_name = "ARCH")]
        arch: Option<String>,
    },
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
    /// Delete a model file and drop its registry entry. A loaded
    /// model must be unloaded first.
    Remove {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },
}

#[derive(Debug, Subcommand)]
enum ConversationCommands {
    /// List saved conversations, newest first.
    List {
        /// Only conversations for this model.
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
        /// Only conversations in this project.
        #[arg(long, value_name = "PROJECT")]
        project: Option<String>,
        /// Case-insensitive substring over title and content.
        #[arg(long, value_name = "QUERY")]
        search: Option<String>,
        /// Order: newest or oldest first.
        #[arg(long, value_enum, default_value_t = ConversationSort::Newest)]
        sort: ConversationSort,
    },
    /// Print the full transcript of one conversation.
    Show {
        /// Conversation id (from `conversations list`).
        id: String,
    },
    /// Delete one conversation.
    Delete {
        /// Conversation id.
        id: String,
    },
    /// Star a conversation.
    Star {
        /// Conversation id.
        id: String,
    },
    /// Unstar a conversation.
    Unstar {
        /// Conversation id.
        id: String,
    },
    /// Print a conversation to stdout as JSON or Markdown.
    Export {
        /// Conversation id.
        id: String,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ExportFormat::Json)]
        format: ExportFormat,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum ConversationSort {
    Newest,
    Oldest,
}

#[derive(Debug, Subcommand)]
enum ProjectCommands {
    /// Create a project: a directory under the data dir with a
    /// `project.json`. Refuses a duplicate name.
    Create {
        /// Project name: lowercase letters, digits, '-' and '_'.
        name: String,
        /// Default model for the project: a GGUF path or a
        /// registered model name. Stored as given, not checked.
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
    },
    /// List projects: name, model, conversation count, created.
    List,
    /// Show one project's definition and its conversations.
    Show {
        /// Project name.
        name: String,
    },
    /// Delete a project and every conversation stored under it.
    Delete {
        /// Project name.
        name: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum ExportFormat {
    Json,
    Markdown,
}

#[derive(Debug, Subcommand)]
enum RemoteCommands {
    /// Load a model on the running server.
    Load {
        /// Model name (file stem) or path to a GGUF file.
        model: String,
    },
    /// Unload the model loaded on the running server.
    Unload,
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

#[derive(Debug, Subcommand)]
enum McpCommands {
    /// List registered MCP servers.
    List,
    /// Register a new MCP server (stdio transport).
    Add {
        /// Server name: lowercase letters, digits, '-' and '_'.
        name: String,
        /// Command to spawn the server.
        #[arg(long, value_name = "CMD")]
        command: String,
        /// Arguments for the command; repeat the flag or pass
        /// several values after one flag. Values starting with
        /// '-' are accepted, so flags like '-y' work. Put this
        /// flag last: it consumes the rest of the command line.
        #[arg(long, num_args = 1.., allow_hyphen_values = true)]
        args: Vec<String>,
        /// Environment variable as KEY=VALUE; repeat the flag.
        #[arg(long, value_name = "K=V")]
        env: Vec<String>,
    },
    /// Remove a registered MCP server.
    Remove {
        /// Server name.
        name: String,
    },
    /// Enable a registered MCP server.
    Enable {
        /// Server name.
        name: String,
    },
    /// Disable a registered MCP server.
    Disable {
        /// Server name.
        name: String,
    },
    /// Spawn the server, send `initialize`, report ok/fail.
    Ping {
        /// Server name.
        name: String,
    },
    /// Spawn the server, list its tools.
    Tools {
        /// Server name.
        name: String,
        /// Print the raw tool list as JSON.
        #[arg(long)]
        json: bool,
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
        Some(Commands::Suggest { json }) => suggest(json),
        Some(Commands::Backends { action }) => backends(action),
        Some(Commands::Run {
            model,
            prompt,
            prompt_file,
            context,
            gpu_layers,
            timing,
            sampling,
        }) => run_model(
            cli.config.as_deref(),
            model,
            prompt.as_deref(),
            prompt_file.as_deref(),
            sampling,
            context,
            gpu_layers,
            timing,
        ),
        Some(Commands::Embed {
            model,
            text,
            context,
            gpu_layers,
            json,
        }) => embed_model(
            cli.config.as_deref(),
            model,
            &text,
            context,
            gpu_layers,
            json,
        ),
        Some(Commands::Chat {
            model,
            mission,
            system,
            user,
            user_file,
            context,
            gpu_layers,
            timing,
            save,
            project,
            tools,
            sampling,
        }) => chat_model(
            cli.config.as_deref(),
            model,
            mission,
            system,
            user.as_deref(),
            user_file.as_deref(),
            sampling,
            context,
            gpu_layers,
            timing,
            save,
            project,
            tools,
        ),
        Some(Commands::Repl {
            model,
            system,
            context,
            gpu_layers,
            save,
            project,
            sampling,
        }) => repl::run_repl(
            cli.config.as_deref(),
            model,
            system,
            sampling,
            context,
            gpu_layers,
            save,
            project,
        ),
        Some(Commands::Conversations { action }) => conversations(action),
        Some(Commands::Project { action }) => projects(action),
        Some(Commands::Activity { limit }) => activity(limit),
        Some(Commands::Tokenize {
            model,
            text,
            text_file,
            context,
            gpu_layers,
            json,
        }) => tokenize_model(
            cli.config.as_deref(),
            model,
            text,
            text_file,
            context,
            gpu_layers,
            json,
        ),
        Some(Commands::Mission { action }) => missions(cli.config.as_deref(), action),
        Some(Commands::Models { action }) => models(cli.config.as_deref(), action),
        Some(Commands::Memory { action }) => memory(cli.config.as_deref(), action),
        Some(Commands::Scheduler { action }) => scheduler(cli.config.as_deref(), action),
        Some(Commands::Serve {
            host,
            port,
            sampling,
        }) => serve(cli.config.as_deref(), host, port, sampling),
        Some(Commands::Ps { json }) => ps(cli.config.as_deref(), json),
        Some(Commands::Remote { action }) => remote(cli.config.as_deref(), action),
        Some(Commands::Restart { model, all }) => {
            restart(cli.config.as_deref(), model.as_deref(), all)
        }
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
        Some(Commands::List { state, quant, arch }) => models(
            cli.config.as_deref(),
            ModelCommands::List { state, quant, arch },
        ),
        Some(Commands::Inspect { model }) => {
            models(cli.config.as_deref(), ModelCommands::Inspect { model })
        }
        Some(Commands::Rm { model }) => {
            models(cli.config.as_deref(), ModelCommands::Remove { model })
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
        Some(Commands::Bench {
            model,
            prompt,
            prompt_file,
            context,
            max_tokens,
            repetitions,
            warmup,
            no_warmup,
            gpu_layers,
            json,
            output,
        }) => bench_cmd(
            cli.config.as_deref(),
            model,
            prompt,
            prompt_file,
            context,
            max_tokens,
            repetitions,
            // Warmup is on by default; --warmup states it, and
            // --no-warmup is the only way to turn it off.
            warmup || !no_warmup,
            gpu_layers,
            json,
            output,
        ),
        Some(Commands::Mcp { action }) => mcp(action),
        Some(Commands::Completions { shell }) => completions(shell),
        Some(Commands::Config { action }) => config_cmd(cli.config.as_deref(), action),
        Some(Commands::CheckUpdates) => check_updates(cli.config.as_deref()),
        Some(Commands::Apikeys { action }) => apikeys(action),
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
    // Which ggml CPU kernels actually run (AVX2 and friends),
    // as llama.cpp reports them at runtime, so a ThinkPad run
    // can prove AVX2 is in use instead of resting on the CMake
    // cache.
    println!("  ggml:      {}", falcon_backends::llama_cpp::system_info());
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

fn suggest(json: bool) -> Result<()> {
    let profile = falcon_hardware::detect()?;
    let input = falcon_hardware::SuggestionInput::from_profile(&profile);
    let suggestion = falcon_hardware::suggest(input);
    if json {
        let text = serde_json::to_string_pretty(&suggestion)
            .map_err(|e| FalconError::Internal(format!("failed to render suggestion JSON: {e}")))?;
        println!("{text}");
        return Ok(());
    }

    println!("FALCON.rs model suggestion");
    println!();
    println!("Detected specs");
    println!("  CPU:      {}", profile.cpu.brand);
    match profile.cpu.physical_cores {
        Some(n) => println!(
            "  cores:    {n} physical / {} logical",
            profile.cpu.logical_cores
        ),
        None => println!(
            "  cores:    physical unknown / {} logical",
            profile.cpu.logical_cores
        ),
    }
    println!("  arch:     {}", suggestion.input.arch);
    println!(
        "  RAM:      {} total, {} available",
        falcon_hardware::format_bytes(profile.memory.total_bytes),
        falcon_hardware::format_bytes(profile.memory.available_bytes)
    );
    if profile.gpus.is_empty() {
        println!("  GPU:      none detected (CPU-only is fine)");
    } else {
        for gpu in &profile.gpus {
            println!("  GPU:      {}", gpu.name);
        }
    }
    println!();
    println!("Tier: {}", suggestion.tier_label);
    println!();

    let print_model = |title: &str, m: &falcon_hardware::ModelRecommendation| {
        println!("{title}: {} {}", m.name, m.quant);
        println!("  repo/file: {}/{}", m.repo, m.file);
        println!(
            "  size: {:.2} GB, estimated RAM at 8K context: about {:.1} GB (estimate)",
            m.size_gb, m.estimated_ram_gb_at_8k
        );
        println!("  why: {}", m.reason);
        println!("  get it with: {}", m.pull_command);
    };

    print_model("Recommendation", &suggestion.recommendation);
    if !suggestion.alternatives.is_empty() {
        println!();
        println!("Alternatives");
        for (i, alt) in suggestion.alternatives.iter().enumerate() {
            print_model(&format!("  [{}]", i + 1), alt);
        }
    }
    println!();
    println!("{}", suggestion.floor_behavior);
    println!();
    for note in &suggestion.notes {
        println!("Note: {note}");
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

/// Embed texts with a GGUF model, one shot: load, embed, print,
/// unload. Mirrors `run_model`: the same memory-manager load, the
/// same GPU-layer resolution. Text output prints the dimension
/// and the first values per text; `--json` prints the full
/// vectors (L2-normalised) with the prompt token count.
fn embed_model(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    texts: &[String],
    context: u32,
    gpu_layers: Option<u32>,
    json: bool,
) -> Result<()> {
    use falcon_backends::{ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

    if texts.is_empty() {
        return Err(FalconError::Internal(
            "at least one --text is required".to_string(),
        ));
    }
    let config = load_config(config_path)?;
    init_logging(&config.logging.level)?;
    let hardware = falcon_hardware::detect()?;
    let mut engine = InferenceEngine::with_default_backends();
    engine.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
    let spec = ModelSpec {
        path: model,
        format: ModelFormat::Gguf,
        context_tokens: context,
        gpu_layers: resolve_gpu_layers(gpu_layers, &config),
    };
    let backend_id = engine.load(&spec, &hardware)?;
    eprintln!("loaded model on backend '{backend_id}'");
    let out = engine.embed(texts)?;
    if json {
        let data: Vec<serde_json::Value> = out
            .vectors
            .iter()
            .enumerate()
            .map(|(index, vector)| {
                serde_json::json!({
                    "index": index,
                    "text": texts[index],
                    "embedding": vector,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "object": "list",
                "data": data,
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "total_tokens": out.prompt_tokens,
                },
            })
        );
    } else {
        for (index, vector) in out.vectors.iter().enumerate() {
            let first: Vec<String> = vector.iter().take(5).map(|v| format!("{v:.4}")).collect();
            println!(
                "[{index}] dim={} first=[{}] text={:?}",
                vector.len(),
                first.join(", "),
                texts[index]
            );
        }
        println!("prompt_tokens={}", out.prompt_tokens);
    }
    engine.shutdown()?;
    Ok(())
}

fn run_model(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    prompt: Option<&str>,
    prompt_file: Option<&std::path::Path>,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    timing: bool,
) -> Result<()> {
    use falcon_backends::{GenerationRequest, ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

    // Read errors fail here, before any model is loaded.
    let prompt = read_text_source(prompt, prompt_file, "--prompt", "--prompt-file")?;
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
        prompt,
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repeat_penalty: sampling.repeat_penalty,
        min_p: sampling.min_p,
        seed: sampling.seed,
        threads: sampling.threads,
        threads_batch: sampling.resolved_batch_threads(),
        flash_attn: sampling.flash_attn,
        stop_sequences: sampling.stop,
        timeout: sampling.timeout_secs.map(std::time::Duration::from_secs),
        cancellation: None,
        ..Default::default()
    };
    let model_name = model_label(&spec.path);
    let gen_started = std::time::Instant::now();
    let out = match engine.generate(&req) {
        Ok(out) => {
            record_run_quiet(&generation_record("run", &model_name, &out));
            out
        }
        Err(e) => {
            record_generation_error("run", &model_name, gen_started.elapsed(), &e);
            return Err(e);
        }
    };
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

/// File-stem model name for run records and saved chats.
fn model_label(path: &std::path::Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

/// Outcome string for a finished generation.
fn generation_outcome(out: &falcon_inference::GeneratedText) -> &'static str {
    if out.finished {
        "completed"
    } else if out.cancelled {
        "cancelled"
    } else {
        "unfinished"
    }
}

/// A run record from a finished generation. Duration is the
/// measured generation time, not load time.
fn generation_record(
    kind: &str,
    model: &str,
    out: &falcon_inference::GeneratedText,
) -> falcon_history::RunRecord {
    let mut record = falcon_history::RunRecord::new(kind, model);
    record.prompt_tokens = out.prompt_tokens;
    record.generated_tokens = out.tokens_generated;
    record.tokens_per_sec = out.timing.tokens_per_second().map(|t| t as f32);
    record.duration_ms = out.timing.total.as_millis() as u64;
    record.outcome = generation_outcome(out).to_string();
    record
}

/// Record a run. Never fails the request: a recording error is
/// logged and the generation result stands.
fn record_run_quiet(record: &falcon_history::RunRecord) {
    let data_dir = falcon_core::config::resolved_data_dir();
    if let Err(e) = falcon_history::record_run(&data_dir, record) {
        tracing::warn!("failed to record run: {e}");
    }
}

/// Record a generation that failed before producing a result.
fn record_generation_error(
    kind: &str,
    model: &str,
    duration: std::time::Duration,
    err: &FalconError,
) {
    let mut record = falcon_history::RunRecord::new(kind, model);
    record.duration_ms = duration.as_millis() as u64;
    record.outcome = "error".to_string();
    record.error = Some(err.to_string());
    record_run_quiet(&record);
}

/// Save a one-shot chat as a conversation: system (when given),
/// user, assistant. The title is the `--save` value, or the
/// first 40 chars of the user message when it is empty. `project`
/// files the conversation under that project; the caller checks
/// the project exists.
fn save_chat(
    model: &str,
    title: Option<&str>,
    system: Option<&str>,
    user: &str,
    reply: &str,
    project: Option<&str>,
) -> Result<()> {
    let data_dir = falcon_core::config::resolved_data_dir();
    let store = falcon_history::ConversationStore::open(&data_dir)?;
    let title = match title {
        Some(t) if !t.is_empty() => t.to_string(),
        _ => user.chars().take(40).collect(),
    };
    let conv = store.create_with_project(model, &title, project)?;
    if let Some(system) = system {
        store.append(&conv.id, falcon_history::Message::new("system", system))?;
    }
    store.append(&conv.id, falcon_history::Message::new("user", user))?;
    store.append(&conv.id, falcon_history::Message::new("assistant", reply))?;
    println!("saved conversation '{}' ({})", conv.title, conv.id);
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
            eprintln!(
                "  backend sampling:    {:.2} ms total in the sampler",
                backend.sample_ms
            );
        }
        None => eprintln!("  backend timings:    not reported"),
    }
}

/// `falcon bench`: run the bench on the default backends, then
/// print the table (or the JSON report, and write it to a file
/// when `--output` is given).
#[allow(clippy::too_many_arguments)]
fn bench_cmd(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    prompt: String,
    prompt_file: Option<String>,
    context: u32,
    max_tokens: u32,
    repetitions: u32,
    warmup: bool,
    gpu_layers: Option<u32>,
    json: bool,
    output: Option<PathBuf>,
) -> Result<()> {
    use falcon_inference::InferenceEngine;

    let prompt = match prompt_file {
        Some(path) => bench::read_prompt_file(&path)?,
        None => prompt,
    };
    let config = load_config(config_path)?;
    init_logging(&config.logging.level)?;
    let hardware = falcon_hardware::detect()?;
    let mut engine = InferenceEngine::with_default_backends();
    // Loads reserve memory first, as `falcon run` does.
    engine.set_memory_manager(falcon_memory::MemoryManager::new(config.memory.clone()));
    let report = bench::run_bench(
        &mut engine,
        &bench::BenchConfig {
            model,
            prompt,
            context,
            max_tokens,
            repetitions,
            warmup,
            gpu_layers: resolve_gpu_layers(gpu_layers, &config),
        },
        &hardware,
    )?;
    engine.shutdown()?;
    if json {
        let text = serde_json::to_string_pretty(&report.to_json())
            .map_err(|e| FalconError::Internal(format!("failed to render bench JSON: {e}")))?;
        match output {
            Some(path) => {
                std::fs::write(&path, format!("{text}\n")).map_err(|e| FalconError::Io {
                    path: Some(path.clone()),
                    source: e,
                })?;
                eprintln!("bench report written to {}", path.display());
            }
            None => println!("{text}"),
        }
    } else {
        print!("{}", report.render_table());
        println!("{}", report.summary_line());
    }
    Ok(())
}

fn chat_model(
    config_path: Option<&std::path::Path>,
    model: Option<PathBuf>,
    mission: Option<String>,
    system: Option<String>,
    user: Option<&str>,
    user_file: Option<&std::path::Path>,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    timing: bool,
    save: Option<String>,
    project: Option<String>,
    tools: Option<PathBuf>,
) -> Result<()> {
    // Read errors fail here, before any model is loaded.
    let user = read_text_source(user, user_file, "--user", "--user-file")?;
    let config = load_config(config_path)?;
    // `--project` names a project that must exist, and it
    // implies saving the exchange under it. Check before the
    // model loads, so a typo fails fast instead of after a
    // generation.
    if let Some(name) = &project {
        let data_dir = falcon_core::config::resolved_data_dir();
        let store = falcon_history::ProjectStore::open(&data_dir)?;
        if store.get(name)?.is_none() {
            let known = store.names()?;
            let list = if known.is_empty() {
                "no projects exist yet; create one with `falcon project create <name>`".to_string()
            } else {
                format!("projects: {}", known.join(", "))
            };
            return Err(FalconError::Internal(format!(
                "unknown project '{name}' ({list})"
            )));
        }
    }
    // A mission and an explicit model/system cannot mix: the
    // mission already names both, so mixing them is ambiguous.
    if let Some(name) = &mission {
        if model.is_some() || system.is_some() {
            return Err(FalconError::Internal(
                "cannot combine --mission with --model or --system: the mission already sets the model and system prompt".to_string(),
            ));
        }
        let mission_cfg = config.mission(name)?;
        let path = resolve_mission_model(&config, &mission_cfg.model)?;
        // Mission values are the base; a CLI flag that differs
        // from its built-in default wins over the mission. The
        // defaults (128 / 0.7 / 0.9 / 4096) are the same values
        // the mission falls back to, so a flag left at its
        // default is indistinguishable from unset and the
        // mission value applies.
        let context = if context == falcon_core::config::DEFAULT_MISSION_CONTEXT {
            mission_cfg.effective_context()
        } else {
            context
        };
        let sampling = SamplingArgs {
            max_tokens: if sampling.max_tokens == falcon_core::config::DEFAULT_MISSION_MAX_TOKENS {
                mission_cfg.effective_max_tokens()
            } else {
                sampling.max_tokens
            },
            temperature: if sampling.temperature == falcon_core::config::DEFAULT_MISSION_TEMPERATURE
            {
                mission_cfg.effective_temperature()
            } else {
                sampling.temperature
            },
            top_p: if sampling.top_p == falcon_core::config::DEFAULT_MISSION_TOP_P {
                mission_cfg.effective_top_p()
            } else {
                sampling.top_p
            },
            ..sampling
        };
        return chat_model_loaded(
            &config,
            path,
            mission_cfg.system.clone(),
            &user,
            sampling,
            context,
            gpu_layers,
            timing,
            save,
            project,
            tools,
        );
    }
    let model = match model {
        Some(model) => model,
        None => {
            return Err(FalconError::Internal(
                "chat needs --model <path> or --mission <name>".to_string(),
            ));
        }
    };
    chat_model_loaded(
        &config, model, system, &user, sampling, context, gpu_layers, timing, save, project, tools,
    )
}

/// The engine half of `chat_model`, after the model path and
/// system prompt are resolved (directly or via a mission).
#[allow(clippy::too_many_arguments)]
fn chat_model_loaded(
    config: &falcon_core::config::FalconConfig,
    model: PathBuf,
    system: Option<String>,
    user: &str,
    sampling: SamplingArgs,
    context: u32,
    gpu_layers: Option<u32>,
    timing: bool,
    save: Option<String>,
    project: Option<String>,
    tools: Option<PathBuf>,
) -> Result<()> {
    use falcon_backends::{ChatMessage, GenerationRequest, ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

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
        gpu_layers: resolve_gpu_layers(gpu_layers, config),
    };
    let load_started = std::time::Instant::now();
    let backend_id = engine.load(&spec, &hardware)?;
    let load_time = load_started.elapsed();
    eprintln!("loaded model on backend '{backend_id}'");
    let system_for_save = system.clone();
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(ChatMessage::system(system));
    }
    messages.push(ChatMessage::user(user));
    // Tools are prompt-based, as on the API: the model is told
    // about them and its reply is parsed back into calls below.
    // Nothing is executed; the calls are only printed.
    let tools = match tools {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|e| FalconError::Io {
                path: Some(path.clone()),
                source: e,
            })?;
            let parsed: Vec<falcon_inference::ToolDefinition> = serde_json::from_str(&text)
                .map_err(|e| {
                    FalconError::Internal(format!(
                        "tools file '{}' is not a JSON array of function tools: {e}",
                        path.display()
                    ))
                })?;
            if parsed.is_empty() {
                return Err(FalconError::Internal(
                    "tools file holds no tools".to_string(),
                ));
            }
            for tool in &parsed {
                if tool.kind != "function" {
                    return Err(FalconError::Internal(format!(
                        "unsupported tool type '{}': only 'function' tools are supported",
                        tool.kind
                    )));
                }
            }
            Some(parsed)
        }
        None => None,
    };
    if let Some(tools) = &tools {
        falcon_inference::inject_tools(
            &mut messages,
            tools,
            &falcon_inference::ToolChoice::Simple("auto".to_string()),
        );
    }
    let base = GenerationRequest {
        max_tokens: sampling.max_tokens,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repeat_penalty: sampling.repeat_penalty,
        min_p: sampling.min_p,
        seed: sampling.seed,
        threads: sampling.threads,
        threads_batch: sampling.resolved_batch_threads(),
        flash_attn: sampling.flash_attn,
        stop_sequences: sampling.stop,
        timeout: sampling.timeout_secs.map(std::time::Duration::from_secs),
        cancellation: None,
        ..Default::default()
    };
    let model_name = model_label(&spec.path);
    let gen_started = std::time::Instant::now();
    let out = match engine.generate_chat(&messages, &base) {
        Ok(out) => {
            record_run_quiet(&generation_record("chat", &model_name, &out));
            out
        }
        Err(e) => {
            record_generation_error("chat", &model_name, gen_started.elapsed(), &e);
            return Err(e);
        }
    };
    print!("{}", out.text);
    println!();
    if tools.is_some() {
        let (calls, _) = falcon_inference::parse_tool_calls(&out.text);
        for call in calls {
            println!("tool call: {} {}", call.name, call.arguments_json());
        }
    }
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
    // `--project` implies saving: the exchange is filed under
    // the project, titled by `--save` when given, else by the
    // first 40 chars of the user message (see `save_chat`).
    if save.is_some() || project.is_some() {
        save_chat(
            &model_name,
            save.as_deref(),
            system_for_save.as_deref(),
            user,
            &out.text,
            project.as_deref(),
        )?;
    }
    engine.shutdown()?;
    Ok(())
}

/// Resolve the text to tokenize: `--text` directly, or `--text-file`
/// (a file path, or `-` for stdin). Exactly one of the two must be
/// given; clap already rejects both together.
fn resolve_tokenize_text(text: Option<String>, text_file: Option<PathBuf>) -> Result<String> {
    match (text, text_file) {
        (Some(_), Some(_)) => Err(FalconError::Internal(
            "--text and --text-file cannot both be given".to_string(),
        )),
        (Some(text), None) => Ok(text),
        (None, Some(path)) if path.as_os_str() == "-" => {
            use std::io::Read;
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| FalconError::Io {
                    path: None,
                    source: e,
                })?;
            Ok(buf)
        }
        (None, Some(path)) => std::fs::read_to_string(&path).map_err(|e| FalconError::Io {
            path: Some(path),
            source: e,
        }),
        (None, None) => Err(FalconError::Internal(
            "one of --text or --text-file is required".to_string(),
        )),
    }
}

/// Resolve a prompt or user message: `--prompt` / `--user`
/// directly, or `--prompt-file` / `--user-file` (a file path, or
/// `-` for stdin to EOF). Exactly one of the two must be given;
/// clap already rejects both together. The file content is used
/// verbatim. Read errors fail here, before any model is loaded.
fn read_text_source(
    inline: Option<&str>,
    file: Option<&std::path::Path>,
    flag: &str,
    file_flag: &str,
) -> Result<String> {
    match (inline, file) {
        (Some(_), Some(_)) => Err(FalconError::Internal(format!(
            "{flag} and {file_flag} cannot both be given"
        ))),
        (Some(text), None) => Ok(text.to_string()),
        (None, Some(path)) if path.as_os_str() == "-" => {
            use std::io::Read;
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text).map_err(|e| {
                FalconError::Internal(format!("failed to read prompt from stdin: {e}"))
            })?;
            Ok(text)
        }
        (None, Some(path)) => std::fs::read_to_string(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => FalconError::Internal(format!(
                "prompt file '{}' not found ({file_flag})",
                path.display()
            )),
            std::io::ErrorKind::InvalidData => FalconError::Internal(format!(
                "prompt file '{}' is not valid UTF-8 ({file_flag})",
                path.display()
            )),
            _ => FalconError::Io {
                path: Some(path.to_path_buf()),
                source: e,
            },
        }),
        (None, None) => Err(FalconError::Internal(format!(
            "provide {flag} or {file_flag}"
        ))),
    }
}

/// min-p must be a probability in [0.0, 1.0]; 0.0 disables it.
fn parse_min_p(s: &str) -> std::result::Result<f32, String> {
    let value: f32 = s.parse().map_err(|e| format!("invalid min-p '{s}': {e}"))?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(format!("min-p {value} is out of range (0.0-1.0)"))
    }
}

/// Thread count must be at least 1. 0 means the backend default,
/// so it is not a valid explicit value.
fn parse_threads(s: &str) -> std::result::Result<u32, String> {
    let value: u32 = s
        .parse()
        .map_err(|e| format!("invalid threads '{s}': {e}"))?;
    if value > 0 {
        Ok(value)
    } else {
        Err("threads must be at least 1".to_string())
    }
}

/// Tokenize text with a model's own tokenizer, one shot. Loads the
/// model, tokenizes, unloads. The count matches the prompt-token
/// count `falcon run` reports for the same text: same tokenizer,
/// same flags.
fn tokenize_model(
    config_path: Option<&std::path::Path>,
    model: PathBuf,
    text: Option<String>,
    text_file: Option<PathBuf>,
    context: u32,
    gpu_layers: Option<u32>,
    json: bool,
) -> Result<()> {
    use falcon_backends::{ModelFormat, ModelSpec};
    use falcon_inference::InferenceEngine;

    let text = resolve_tokenize_text(text, text_file)?;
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
    let backend_id = engine.load(&spec, &hardware)?;
    eprintln!("loaded model on backend '{backend_id}'");
    let tokens = engine.tokenize(&text)?;
    if json {
        let out = serde_json::json!({
            "text": text,
            "tokens": tokens.iter().map(|t| serde_json::json!({
                "id": t.id,
                "piece": t.piece,
            })).collect::<Vec<_>>(),
            "count": tokens.len(),
        });
        let rendered = serde_json::to_string_pretty(&out)
            .map_err(|e| FalconError::Internal(format!("failed to render tokenize JSON: {e}")))?;
        println!("{rendered}");
    } else {
        println!("tokens: {}", tokens.len());
        for token in &tokens {
            println!("  {:>6}  {:?}", token.id, token.piece);
        }
    }
    engine.shutdown()?;
    Ok(())
}

/// Resolve a mission's `model` value to a file path: an existing
/// path wins, then a registered model name, then
/// `<model_dir>/<name>[.gguf]` (same rules as `falcon inspect`).
fn resolve_mission_model(
    config: &falcon_core::config::FalconConfig,
    model: &str,
) -> Result<PathBuf> {
    use falcon_models::{ModelManager, ModelRegistry, default_registry_path};

    let registry = ModelRegistry::load(&default_registry_path())?;
    let mut manager = ModelManager::with_default_backends(registry);
    manager.discover(&config.model_dir)?;
    resolve_model_path(&manager, &config.model_dir, model)
}

fn missions(config_path: Option<&std::path::Path>, action: MissionCommands) -> Result<()> {
    let config = load_config(config_path)?;
    match action {
        MissionCommands::List => {
            println!("FALCON.rs missions");
            println!();
            if config.missions.is_empty() {
                println!("  no missions configured.");
                println!("  add [missions.<name>] tables to the config file.");
                return Ok(());
            }
            for (name, mission) in &config.missions {
                println!(
                    "  {}  model: {}  system: {}",
                    name,
                    mission.model,
                    if mission.system.is_some() {
                        "yes"
                    } else {
                        "no"
                    }
                );
            }
            Ok(())
        }
        MissionCommands::Show { name } => {
            let mission = config.mission(&name)?;
            println!("mission '{name}'");
            println!("  model:       {}", mission.model);
            match &mission.system {
                Some(system) => println!("  system:      {system}"),
                None => println!("  system:      (none)"),
            }
            println!("  context:     {}", mission.effective_context());
            println!("  temperature: {}", mission.effective_temperature());
            println!("  top-p:       {}", mission.effective_top_p());
            println!("  max-tokens:  {}", mission.effective_max_tokens());
            Ok(())
        }
        MissionCommands::Run {
            name,
            user,
            context,
            gpu_layers,
            timing,
            sampling,
        } => {
            let mission = config.mission(&name)?.clone();
            let path = resolve_mission_model(&config, &mission.model)?;
            // Flag wins, then the mission value, then the default.
            let sampling = SamplingArgs {
                max_tokens: sampling
                    .max_tokens
                    .unwrap_or_else(|| mission.effective_max_tokens()),
                temperature: sampling
                    .temperature
                    .unwrap_or_else(|| mission.effective_temperature()),
                top_k: 40,
                top_p: sampling.top_p.unwrap_or_else(|| mission.effective_top_p()),
                repeat_penalty: 1.1,
                stop: Vec::new(),
                timeout_secs: None,
                seed: None,
                min_p: 0.0,
                threads: None,
                batch_threads: None,
                flash_attn: false,
            };
            let context = context.unwrap_or_else(|| mission.effective_context());
            chat_model_loaded(
                &config,
                path,
                mission.system.clone(),
                &user,
                sampling,
                context,
                gpu_layers,
                timing,
                None,
                None,
                None,
            )
        }
    }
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
        ModelCommands::List { state, quant, arch } => {
            let state_filter = match &state {
                Some(name) => Some(parse_model_state(name)?),
                None => None,
            };
            println!("FALCON.rs models (dir: {})", config.model_dir.display());
            if state.is_some() || quant.is_some() || arch.is_some() {
                let mut parts = Vec::new();
                if let Some(s) = &state {
                    parts.push(format!("state={s}"));
                }
                if let Some(q) = &quant {
                    parts.push(format!("quant={q}"));
                }
                if let Some(a) = &arch {
                    parts.push(format!("arch={a}"));
                }
                println!("  filters: {}", parts.join(" "));
            }
            println!();
            let mut shown = 0;
            let mut unreadable = 0;
            for record in manager.records().values() {
                if let Some(want) = state_filter {
                    if record.state != want {
                        continue;
                    }
                }
                // Quant and arch come from the GGUF header, read
                // per file. A file whose header cannot be read is
                // skipped while such a filter is on, and counted.
                let meta = if quant.is_some() || arch.is_some() {
                    match falcon_models::read_metadata(&record.path) {
                        Ok(meta) => Some(meta),
                        Err(_) => {
                            unreadable += 1;
                            continue;
                        }
                    }
                } else {
                    None
                };
                if let (Some(want), Some(meta)) = (&quant, &meta) {
                    if !meta
                        .quantization
                        .as_deref()
                        .is_some_and(|q| q.eq_ignore_ascii_case(want))
                    {
                        continue;
                    }
                }
                if let (Some(want), Some(meta)) = (&arch, &meta) {
                    if !meta
                        .architecture
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(want))
                    {
                        continue;
                    }
                }
                shown += 1;
                println!(
                    "  {} [{}]",
                    record.name,
                    format!("{:?}", record.state).to_lowercase()
                );
                println!("    {}", record.path.display());
                if let Some(source) = &record.source {
                    println!("    source: {source}");
                }
                if let Some(meta) = &meta {
                    println!(
                        "    quant: {}, arch: {}",
                        meta.quantization.as_deref().unwrap_or("unknown"),
                        meta.architecture.as_deref().unwrap_or("unknown")
                    );
                }
                if let Some(err) = &record.last_error {
                    println!("    last error: {err}");
                }
            }
            if shown == 0 {
                println!("  no models found.");
            }
            if unreadable > 0 {
                println!(
                    "  note: {unreadable} model(s) skipped: header unreadable, could not check the quant/arch filter."
                );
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
            let source = manager
                .records()
                .get(&meta.name)
                .and_then(|r| r.source.as_deref());
            println!("  source:       {}", source.unwrap_or("not recorded"));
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
            // Loaded in this process: unload it here. A one-shot
            // CLI normally holds nothing, so this is the rare path.
            if manager.state(&name) == Some(falcon_models::ModelState::Loaded) {
                manager.unload(&name)?;
                println!("unloaded '{name}'.");
                return Ok(());
            }
            // The usual case: a running server holds the model
            // and this process never loaded it. Say that plainly
            // instead of leaking the state machine (BUG-15), and
            // name the command that actually unloads it.
            let client = server::ServerClient::from_config(&config);
            if server::server_holds_model(&client, &name)? {
                return Err(FalconError::InvalidRequest(format!(
                    "cannot unload model '{name}' from here: a running server holds it loaded. \
                     Unload it on the server with `falcon remote unload`, or stop the server."
                )));
            }
            Err(FalconError::InvalidRequest(format!(
                "model '{name}' is not loaded: nothing to unload in this process, \
                 and no running server holds it. Load it with `falcon load {name}`, \
                 or on a server with `falcon remote load {name}`."
            )))
        }
        ModelCommands::Remove { model } => {
            let name = resolve_model_name(&manager, &config.model_dir, &model)?;
            // The registry stores no loaded state, so a model a
            // running server holds looks registered here. Ask the
            // server first: deleting the file out from under it
            // would leave it serving from a deleted file. No
            // server running means the check passes and `rm`
            // proceeds as before. The wording matches the GUI
            // model delete refusal.
            let client = server::ServerClient::from_config(&config);
            if server::server_holds_model(&client, &name)? {
                return Err(FalconError::Lifecycle(format!(
                    "cannot remove model '{name}': it is currently loaded by a running server. Unload it first, then delete it."
                )));
            }
            let removed = manager.remove(&name)?;
            manager.registry().save(&registry_path)?;
            if removed.file_was_missing {
                println!(
                    "removed '{name}' (the file was already gone; registry entry cleaned up)."
                );
            } else {
                println!(
                    "removed '{}' ({} freed)",
                    removed.name,
                    falcon_hardware::format_bytes(removed.bytes_freed)
                );
                println!("  path: {}", removed.path.display());
            }
            Ok(())
        }
    }
}

/// Seconds as `42s` or `3m 07s`, for the download ETA.
fn format_eta(seconds: f64) -> String {
    let seconds = seconds.round() as u64;
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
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
    // Rate and ETA come from this run only: the first callback
    // sets the baseline, so bytes already on disk from a resumed
    // download are not counted as downloaded now.
    let mut progress_started: Option<std::time::Instant> = None;
    let mut progress_first: Option<u64> = None;
    let mut progress = |downloaded: u64, total: Option<u64>| {
        let now = std::time::Instant::now();
        if progress_started.is_none() {
            progress_started = Some(now);
            progress_first = Some(downloaded);
        }
        let elapsed = now.duration_since(progress_started.unwrap()).as_secs_f64();
        let fresh = downloaded.saturating_sub(progress_first.unwrap_or(0));
        let rate = if elapsed > 0.5 {
            fresh as f64 / elapsed
        } else {
            0.0
        };
        match total {
            Some(total) if total > 0 => {
                let percent = (downloaded as f64 / total as f64 * 100.0).min(100.0);
                let mut line = format!(
                    "\rdownloaded {} / {} ({percent:.0}%)",
                    falcon_hardware::format_bytes(downloaded),
                    falcon_hardware::format_bytes(total),
                );
                if rate > 0.0 {
                    line.push_str(&format!(
                        ", {}/s",
                        falcon_hardware::format_bytes(rate as u64)
                    ));
                    let eta = total.saturating_sub(downloaded) as f64 / rate;
                    line.push_str(&format!(", ETA {}", format_eta(eta)));
                }
                eprint!("{line}");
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
    // Record where it came from, so `check-updates` can compare
    // against Hugging Face later. The stored form is the pull
    // spec itself, ready to re-run.
    let source = format!("{repo}/{file_name}");
    manager.set_source(&name, &source)?;
    manager.registry().save(&registry_path)?;
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    println!("pulled '{name}' ({})", falcon_hardware::format_bytes(size));
    println!("  path:   {}", path.display());
    println!("  source: {source}");
    println!("registered '{name}'; see it with `falcon list`.");
    Ok(())
}

/// Saved conversations: list, show, delete, star, export.
/// Reads and writes `<data dir>/conversations/` only; no model
/// is loaded and the registry is untouched.
fn conversations(action: ConversationCommands) -> Result<()> {
    let data_dir = falcon_core::config::resolved_data_dir();
    let store = falcon_history::ConversationStore::open(&data_dir)?;
    match action {
        ConversationCommands::List {
            model,
            project,
            search,
            sort,
        } => {
            let mut convs = match (model.as_deref(), project.as_deref(), search.as_deref()) {
                (Some(model), _, _) => store.list_by_model(model)?,
                (_, Some(project), _) => store.list_by_project(project)?,
                (_, _, Some(query)) => store.search(query)?,
                _ => store.list()?,
            };
            if sort == ConversationSort::Oldest {
                convs.reverse();
            }
            println!("FALCON.rs conversations");
            println!();
            if convs.is_empty() {
                println!("  no conversations saved yet.");
                println!("  save one with `falcon chat --save [name]`.");
            }
            for conv in &convs {
                let star = if conv.starred { " *" } else { "" };
                println!(
                    "  {}  {}{}  [{}]  {} message{}",
                    conv.id,
                    conv.title,
                    star,
                    conv.model,
                    conv.messages.len(),
                    if conv.messages.len() == 1 { "" } else { "s" },
                );
            }
            Ok(())
        }
        ConversationCommands::Show { id } => {
            let conv = store
                .get(&id)?
                .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
            println!("{} [{}]", conv.title, conv.model);
            if let Some(project) = &conv.project {
                println!("project: {project}");
            }
            println!();
            for message in &conv.messages {
                println!("{}:", message.role);
                println!("{}", message.content);
                println!();
            }
            Ok(())
        }
        ConversationCommands::Delete { id } => {
            let conv = store
                .get(&id)?
                .ok_or_else(|| FalconError::Internal(format!("no conversation with id '{id}'")))?;
            store.delete(&id)?;
            println!("deleted conversation '{}' ({})", conv.title, conv.id);
            Ok(())
        }
        ConversationCommands::Star { id } => {
            let conv = store.set_starred(&id, true)?;
            println!("starred conversation '{}' ({})", conv.title, conv.id);
            Ok(())
        }
        ConversationCommands::Unstar { id } => {
            let conv = store.set_starred(&id, false)?;
            println!("unstarred conversation '{}' ({})", conv.title, conv.id);
            Ok(())
        }
        ConversationCommands::Export { id, format } => {
            let text = match format {
                ExportFormat::Json => store.export_json(&id)?,
                ExportFormat::Markdown => store.export_markdown(&id)?,
            };
            println!("{text}");
            Ok(())
        }
    }
}

/// Project commands: create, list, show, delete. Projects live
/// under `<data dir>/projects/<name>/project.json`; deleting a
/// project deletes its conversations too.
fn projects(action: ProjectCommands) -> Result<()> {
    let data_dir = falcon_core::config::resolved_data_dir();
    let store = falcon_history::ProjectStore::open(&data_dir)?;
    match action {
        ProjectCommands::Create { name, model } => {
            let project = store.create(&name, model.as_deref())?;
            println!("created project '{}'", project.name);
            match &project.model {
                Some(model) => println!("  model:   {model}"),
                None => println!("  model:   -"),
            }
            println!("  created: {}", format_unix(project.created_unix));
            Ok(())
        }
        ProjectCommands::List => {
            let projects = store.list()?;
            let convs = falcon_history::ConversationStore::open(&data_dir)?;
            println!("FALCON.rs projects");
            println!();
            if projects.is_empty() {
                println!("  no projects yet.");
                println!("  create one with `falcon project create <name>`.");
                return Ok(());
            }
            for project in &projects {
                let count = convs.list_by_project(&project.name)?.len();
                let model = project.model.as_deref().unwrap_or("-");
                println!(
                    "  {:<20} {:<28} {} conversation{}  {}",
                    project.name,
                    model,
                    count,
                    if count == 1 { "" } else { "s" },
                    format_unix(project.created_unix),
                );
            }
            Ok(())
        }
        ProjectCommands::Show { name } => {
            let project = store
                .get(&name)?
                .ok_or_else(|| FalconError::Internal(format!("unknown project '{name}'")))?;
            println!("project '{}'", project.name);
            match &project.model {
                Some(model) => println!("  model:   {model}"),
                None => println!("  model:   -"),
            }
            println!("  created: {}", format_unix(project.created_unix));
            let convs = falcon_history::ConversationStore::open(&data_dir)?;
            let in_project = convs.list_by_project(&name)?;
            println!();
            if in_project.is_empty() {
                println!("  no conversations in this project yet.");
            } else {
                for conv in &in_project {
                    println!(
                        "  {}  {}  {}",
                        conv.id,
                        conv.title,
                        format_unix(conv.updated_unix),
                    );
                }
            }
            Ok(())
        }
        ProjectCommands::Delete { name } => {
            let convs = falcon_history::ConversationStore::open(&data_dir)?;
            let (existed, removed) = store.delete_cascade(&name, &convs)?;
            if !existed {
                return Err(FalconError::Internal(format!("unknown project '{name}'")));
            }
            println!(
                "deleted project '{name}' ({} conversation{} removed)",
                removed,
                if removed == 1 { "" } else { "s" },
            );
            Ok(())
        }
    }
}

/// Recent generation runs, newest first. Reads
/// `<data dir>/runs.jsonl` only.
fn activity(limit: usize) -> Result<()> {
    let data_dir = falcon_core::config::resolved_data_dir();
    let runs = falcon_history::list_runs(&data_dir, limit)?;
    println!("FALCON.rs activity");
    println!();
    if runs.is_empty() {
        println!("  no runs recorded yet.");
        return Ok(());
    }
    for run in &runs {
        let time = format_unix(run.started_unix);
        let prompt = match run.prompt_tokens {
            Some(n) => n.to_string(),
            None => "-".to_string(),
        };
        let speed = match run.tokens_per_sec {
            Some(t) => format!("{t:.1} tok/s"),
            None => "-".to_string(),
        };
        let mut line = format!(
            "  {time}  {:<5} {:<28} {prompt:>5}/{:<5} {speed:>12}  {}",
            run.kind, run.model, run.generated_tokens, run.outcome,
        );
        if let Some(err) = &run.error {
            line.push_str(&format!("  ({err})"));
        }
        println!("{line}");
    }
    Ok(())
}

/// `YYYY-MM-DD HH:MM:SS` in local time, from a Unix timestamp.
/// No timezone database: UTC plus the local offset from the
/// `TZ` environment via libc is out of scope, so UTC it is.
fn format_unix(unix: i64) -> String {
    let secs = unix.max(0) as u64;
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (hour, min, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // Civil date from days since epoch (Howard Hinnant's
    // algorithm): no calendar crate for one formatted column.
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}Z")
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
            // The KV figure comes from the header when it carries
            // the fields; otherwise the estimator default applies.
            let (architecture, quantization, layer_count, kv_bytes_per_token, size) =
                match falcon_models::read_metadata(&model) {
                    Ok(meta) => {
                        let kv = meta.kv_bytes_per_token();
                        (
                            meta.architecture,
                            meta.quantization,
                            meta.layer_count,
                            kv,
                            meta.size_bytes,
                        )
                    }
                    Err(_) => (
                        None,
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
                kv_bytes_per_token,
                cache_type_k: None,
                cache_type_v: None,
                compute_budget_bytes: None,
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

/// Client for the running server, from the loaded config.
fn server_client(config_path: Option<&std::path::Path>) -> Result<server::ServerClient> {
    let config = load_config(config_path)?;
    Ok(server::ServerClient::from_config(&config))
}

fn ps(config_path: Option<&std::path::Path>, json: bool) -> Result<()> {
    let client = server_client(config_path)?;
    let health = client.health()?;
    let runtime = client.runtime_json()?;
    if json {
        let out = serde_json::json!({
            "server": client.base_url(),
            "health": health,
            "runtime": runtime,
        });
        let text = serde_json::to_string_pretty(&out)
            .map_err(|e| FalconError::Internal(format!("failed to render ps JSON: {e}")))?;
        println!("{text}");
        return Ok(());
    }
    let status = health
        .get("status")
        .and_then(|s| s.as_str())
        .unwrap_or("unknown");
    println!("FALCON.rs server {}", client.base_url());
    println!();
    println!("  status:   {status}");
    if let Some(uptime) = runtime.get("uptime_secs").and_then(|v| v.as_u64()) {
        println!("  uptime:   {}", server::format_uptime(uptime));
    }
    match server::loaded_model_name(&runtime) {
        Some(name) => {
            let backend = runtime
                .get("loaded_model")
                .and_then(|m| m.get("backend"))
                .and_then(|b| b.as_str())
                .unwrap_or("unknown");
            let context = runtime
                .get("loaded_model")
                .and_then(|m| m.get("context_tokens"))
                .and_then(|c| c.as_u64())
                .map(|c| format!("{c} tokens"))
                .unwrap_or_else(|| "unknown".to_string());
            println!("  model:    {name} [loaded, {backend}, context {context}]");
        }
        None => println!("  model:    none loaded"),
    }
    let (queued, running) = server::queue_counts(&runtime);
    println!("  queue:    {queued} waiting, {running} running");
    let usable = runtime
        .get("memory")
        .and_then(|m| m.get("usable_bytes"))
        .and_then(|v| v.as_u64());
    let reserved = runtime
        .get("memory")
        .and_then(|m| m.get("reserved_bytes"))
        .and_then(|v| v.as_u64());
    match (reserved, usable) {
        (Some(reserved), Some(usable)) => println!(
            "  memory:   {} reserved of {} usable",
            falcon_hardware::format_bytes(reserved),
            falcon_hardware::format_bytes(usable)
        ),
        _ => println!("  memory:   unknown"),
    }
    Ok(())
}

fn remote(config_path: Option<&std::path::Path>, action: RemoteCommands) -> Result<()> {
    let client = server_client(config_path)?;
    match action {
        RemoteCommands::Load { model } => {
            let out = client.load_model(&model)?;
            let backend = out
                .get("backend")
                .and_then(|b| b.as_str())
                .unwrap_or("unknown");
            println!("loaded '{model}' on the server via backend '{backend}'");
            Ok(())
        }
        RemoteCommands::Unload => {
            let runtime = client.runtime_json()?;
            let name = server::loaded_model_name(&runtime).ok_or_else(|| {
                FalconError::Internal("no model is loaded on the server".to_string())
            })?;
            client.unload_model(&name)?;
            println!("unloaded '{name}' on the server.");
            Ok(())
        }
    }
}

fn restart(config_path: Option<&std::path::Path>, model: Option<&str>, all: bool) -> Result<()> {
    // The server holds one model at a time, so --all restarts
    // the same single model as a plain restart.
    let _ = all;
    let client = server_client(config_path)?;
    let runtime = client.runtime_json()?;
    let current = server::loaded_model_name(&runtime);
    let target = match (model, &current) {
        (Some(name), _) => name.to_string(),
        (None, Some(name)) => name.clone(),
        (None, None) => {
            return Err(FalconError::Internal(
                "no model is loaded on the server; pass --model <name> to load one".to_string(),
            ));
        }
    };
    if let Some(name) = &current {
        client.unload_model(name)?;
        println!("unloaded '{name}' on the server.");
    }
    let out = client.load_model(&target)?;
    let backend = out
        .get("backend")
        .and_then(|b| b.as_str())
        .unwrap_or("unknown");
    println!("loaded '{target}' on the server via backend '{backend}'");
    println!("restarted '{target}'.");
    Ok(())
}

fn apikeys(action: ApiKeyCommands) -> Result<()> {
    use falcon_api::apikeys;

    let path = apikeys::keys_path();
    match action {
        ApiKeyCommands::Generate { name, expires_days } => {
            let (entry, secret) = apikeys::create(&path, &name, expires_days)?;
            println!("API key created. Copy the secret now: it is stored");
            println!("as a hash only and will never be shown again.");
            println!();
            println!("  secret:  {secret}");
            println!("  id:      {}", entry.id);
            println!("  name:    {}", entry.name);
            println!("  prefix:  {}", entry.prefix);
            match entry.expires_unix {
                Some(expires) => println!("  expires: {expires} (unix seconds)"),
                None => println!("  expires: never"),
            }
            println!("  store:   {}", path.display());
            Ok(())
        }
        ApiKeyCommands::List => {
            let store = apikeys::load(&path)?;
            if store.keys.is_empty() {
                println!("no API keys (store: {}).", path.display());
                return Ok(());
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            for entry in &store.keys {
                let expires = match entry.expires_unix {
                    Some(e) => e.to_string(),
                    None => "never".to_string(),
                };
                println!(
                    "  {}  {}  {}  created {}  expires {}  {}",
                    entry.id,
                    entry.name,
                    entry.prefix,
                    entry.created_unix,
                    expires,
                    entry.status(now),
                );
            }
            Ok(())
        }
        ApiKeyCommands::Revoke { id } => {
            let entry = apikeys::revoke(&path, &id)?;
            println!("revoked '{}' ({}).", entry.name, entry.id);
            Ok(())
        }
        ApiKeyCommands::Delete { id } => {
            let entry = apikeys::delete(&path, &id)?;
            println!("deleted '{}' ({}).", entry.name, entry.id);
            Ok(())
        }
    }
}

/// Batch threads for `serve`: the `--batch-threads` flag wins,
/// then the `[api.sampling] batch_threads` config value, then
/// the hardware thread count, the same default `run`/`chat` use.
fn resolve_serve_batch_threads(flag: Option<u32>, config_value: Option<u32>) -> u32 {
    flag.or(config_value).unwrap_or_else(default_batch_threads)
}

fn serve(
    config_path: Option<&std::path::Path>,
    host: Option<String>,
    port: Option<u16>,
    sampling: ServeSamplingArgs,
) -> Result<()> {
    let mut config = load_config(config_path)?;
    if let Some(host) = host {
        config.api.host = host;
    }
    if let Some(port) = port {
        config.api.port = port;
    }
    // Sampling flags override [api.sampling] field by field;
    // unset flags keep the config value.
    if sampling.temperature.is_some() {
        config.api.sampling.temperature = sampling.temperature;
    }
    if sampling.top_k.is_some() {
        config.api.sampling.top_k = sampling.top_k;
    }
    if sampling.top_p.is_some() {
        config.api.sampling.top_p = sampling.top_p;
    }
    if sampling.min_p.is_some() {
        config.api.sampling.min_p = sampling.min_p;
    }
    if sampling.repeat_penalty.is_some() {
        config.api.sampling.repeat_penalty = sampling.repeat_penalty;
    }
    if sampling.seed.is_some() {
        config.api.sampling.seed = sampling.seed;
    }
    if sampling.max_tokens.is_some() {
        config.api.sampling.max_tokens = sampling.max_tokens;
    }
    // Resolved here so the GUI-spawned server (plain `serve`, no
    // flag) gets the improved default too, and so the value is
    // never left to the backend's generation-thread default.
    config.api.sampling.batch_threads = Some(resolve_serve_batch_threads(
        sampling.batch_threads,
        config.api.sampling.batch_threads,
    ));
    config.validate(None)?;
    init_logging(&config.logging.level)?;
    tracing::info!(
        "batch threads (prompt processing): {}",
        config.api.sampling.batch_threads.unwrap_or_default()
    );
    falcon_api::run_server(config)
}

/// MCP server management: registry, lifecycle and inspection.
/// Disabled servers are skipped by `ping` and `tools`.
fn mcp(action: McpCommands) -> Result<()> {
    use mcp::{McpRegistry, McpServer, default_mcp_registry_path};
    use std::collections::BTreeMap;

    let path = default_mcp_registry_path();
    let mut registry = McpRegistry::load(&path)?;
    match action {
        McpCommands::List => {
            if registry.is_empty() {
                println!("no MCP servers registered.");
                println!("add one with `falcon mcp add <name> --command <cmd>`.");
                return Ok(());
            }
            println!("FALCON.rs MCP servers ({})", path.display());
            println!();
            for server in registry.list() {
                println!(
                    "  {} [{}]",
                    server.name,
                    if server.enabled {
                        "enabled"
                    } else {
                        "disabled"
                    }
                );
                println!("    command:   {}", server.command);
                if !server.args.is_empty() {
                    println!("    args:      {}", server.args.join(" "));
                }
                println!("    transport: {}", server.transport);
            }
            Ok(())
        }
        McpCommands::Add {
            name,
            command,
            args,
            env,
        } => {
            let mut env_map = BTreeMap::new();
            for pair in &env {
                let (key, value) = pair.split_once('=').ok_or_else(|| {
                    FalconError::Internal(format!("--env '{pair}' is not KEY=VALUE (no '=' found)"))
                })?;
                if key.is_empty() {
                    return Err(FalconError::Internal(format!(
                        "--env '{pair}' has an empty key"
                    )));
                }
                env_map.insert(key.to_string(), value.to_string());
            }
            let server = McpServer::new(&name, command, args, env_map)?;
            registry.add(server)?;
            registry.save(&path)?;
            println!("added MCP server '{name}'.");
            Ok(())
        }
        McpCommands::Remove { name } => match registry.remove(&name) {
            Some(_) => {
                registry.save(&path)?;
                println!("removed MCP server '{name}'.");
                Ok(())
            }
            None => Err(FalconError::Internal(format!(
                "unknown MCP server '{name}'"
            ))),
        },
        McpCommands::Enable { name } => {
            registry.set_enabled(&name, true)?;
            registry.save(&path)?;
            println!("enabled MCP server '{name}'.");
            Ok(())
        }
        McpCommands::Disable { name } => {
            registry.set_enabled(&name, false)?;
            registry.save(&path)?;
            println!("disabled MCP server '{name}'.");
            Ok(())
        }
        McpCommands::Ping { name } => {
            let server = registry
                .get(&name)
                .ok_or_else(|| FalconError::Internal(format!("unknown MCP server '{name}'")))?;
            if !server.enabled {
                return Err(FalconError::Internal(format!(
                    "MCP server '{name}' is disabled (enable it first)"
                )));
            }
            match mcp::ping(server) {
                Ok(info) => {
                    let label = info.name.as_deref().unwrap_or(&server.name);
                    match info.version.as_deref() {
                        Some(version) => println!("ok: {label} (version {version})"),
                        None => println!("ok: {label}"),
                    }
                    Ok(())
                }
                Err(e) => Err(FalconError::Internal(format!("ping '{name}' failed: {e}"))),
            }
        }
        McpCommands::Tools { name, json } => {
            let server = registry
                .get(&name)
                .ok_or_else(|| FalconError::Internal(format!("unknown MCP server '{name}'")))?;
            if !server.enabled {
                return Err(FalconError::Internal(format!(
                    "MCP server '{name}' is disabled (enable it first)"
                )));
            }
            let (tools, raw) = mcp::list_tools(server)
                .map_err(|e| FalconError::Internal(format!("tools '{name}' failed: {e}")))?;
            if json {
                let text = serde_json::to_string_pretty(&raw).map_err(|e| {
                    FalconError::Internal(format!("failed to render tool list JSON: {e}"))
                })?;
                println!("{text}");
                return Ok(());
            }
            if tools.is_empty() {
                println!("server '{name}' reports no tools.");
                return Ok(());
            }
            for tool in &tools {
                match tool.description.as_deref() {
                    Some(desc) => println!("{} - {desc}", tool.name),
                    None => println!("{}", tool.name),
                }
            }
            Ok(())
        }
    }
}

/// Print the completion script for one shell to stdout.
fn completions(shell: clap_complete::Shell) -> Result<()> {
    let mut cmd = Cli::command();
    clap_complete::generate(shell, &mut cmd, "falcon", &mut std::io::stdout());
    Ok(())
}

/// The config keys `falcon config get/set` accept, dotted like
/// the TOML file. `admin_token` is never printed in full.
const CONFIG_KEYS: &[&str] = &[
    "model_dir",
    "api.host",
    "api.port",
    "api.admin_token",
    "memory.max_ram_bytes",
    "memory.max_vram_bytes",
    "memory.os_headroom_bytes",
    "gpu.default_layers",
    "logging.level",
    "telemetry.enabled",
];

/// The effective config as `key = value` lines, in file order.
fn config_entries(config: &falcon_core::config::FalconConfig) -> Vec<(String, String)> {
    let opt_bytes = |v: Option<u64>| match v {
        Some(n) => n.to_string(),
        None => "unset".to_string(),
    };
    vec![
        (
            "model_dir".to_string(),
            config.model_dir.display().to_string(),
        ),
        ("api.host".to_string(), config.api.host.clone()),
        ("api.port".to_string(), config.api.port.to_string()),
        (
            "api.admin_token".to_string(),
            match &config.api.admin_token {
                Some(_) => "<set>".to_string(),
                None => "unset".to_string(),
            },
        ),
        (
            "memory.max_ram_bytes".to_string(),
            opt_bytes(config.memory.max_ram_bytes),
        ),
        (
            "memory.max_vram_bytes".to_string(),
            opt_bytes(config.memory.max_vram_bytes),
        ),
        (
            "memory.os_headroom_bytes".to_string(),
            config.memory.os_headroom_bytes.to_string(),
        ),
        (
            "gpu.default_layers".to_string(),
            match config.gpu.default_layers {
                Some(n) => n.to_string(),
                None => "unset (CPU-only)".to_string(),
            },
        ),
        ("logging.level".to_string(), config.logging.level.clone()),
        (
            "telemetry.enabled".to_string(),
            config.telemetry.enabled.to_string(),
        ),
    ]
}

/// Value of one key, or an error naming the valid keys.
fn config_value(config: &falcon_core::config::FalconConfig, key: &str) -> Result<String> {
    config_entries(config)
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .ok_or_else(|| unknown_config_key(key))
}

fn unknown_config_key(key: &str) -> FalconError {
    FalconError::Internal(format!(
        "unknown config key '{key}': expected one of {}",
        CONFIG_KEYS.join(", ")
    ))
}

/// Apply one `key = value` change to a config in memory.
/// Parses the value for the key's type; `unset` clears an
/// optional key. The caller validates and writes the file, so a
/// bad value never reaches disk.
fn config_set_value(
    config: &mut falcon_core::config::FalconConfig,
    key: &str,
    value: &str,
) -> Result<()> {
    let unset = value == "unset";
    match key {
        "model_dir" => {
            if value.is_empty() || unset {
                return Err(FalconError::Internal(
                    "model_dir must not be empty".to_string(),
                ));
            }
            config.model_dir = PathBuf::from(value);
        }
        "api.host" => {
            if value.trim().is_empty() || unset {
                return Err(FalconError::Internal(
                    "api.host must not be empty".to_string(),
                ));
            }
            config.api.host = value.to_string();
        }
        "api.port" => {
            config.api.port = value.parse::<u16>().map_err(|_| {
                FalconError::Internal(format!("api.port: '{value}' is not a port (1..=65535)"))
            })?;
        }
        "api.admin_token" => {
            config.api.admin_token = if unset { None } else { Some(value.to_string()) };
        }
        "memory.max_ram_bytes" => {
            config.memory.max_ram_bytes = parse_optional_bytes("memory.max_ram_bytes", value)?;
        }
        "memory.max_vram_bytes" => {
            config.memory.max_vram_bytes = parse_optional_bytes("memory.max_vram_bytes", value)?;
        }
        "memory.os_headroom_bytes" => {
            config.memory.os_headroom_bytes = value.parse::<u64>().map_err(|_| {
                FalconError::Internal(format!(
                    "memory.os_headroom_bytes: '{value}' is not a byte count"
                ))
            })?;
        }
        "gpu.default_layers" => {
            config.gpu.default_layers = if unset {
                None
            } else {
                Some(value.parse::<u32>().map_err(|_| {
                    FalconError::Internal(format!(
                        "gpu.default_layers: '{value}' is not a layer count"
                    ))
                })?)
            };
        }
        "logging.level" => {
            if unset {
                return Err(FalconError::Internal(
                    "logging.level has no unset value; use one of trace, debug, info, warn, error"
                        .to_string(),
                ));
            }
            config.logging.level = value.to_string();
        }
        "telemetry.enabled" => {
            config.telemetry.enabled = value.parse::<bool>().map_err(|_| {
                FalconError::Internal(format!("telemetry.enabled: '{value}' is not true or false"))
            })?;
        }
        _ => return Err(unknown_config_key(key)),
    }
    Ok(())
}

fn parse_optional_bytes(key: &str, value: &str) -> Result<Option<u64>> {
    if value == "unset" {
        return Ok(None);
    }
    value.parse::<u64>().map(Some).map_err(|_| {
        FalconError::Internal(format!("{key}: '{value}' is not a byte count or 'unset'"))
    })
}

/// Write the whole config as TOML, creating the parent dir. A
/// set rewrites every key explicitly, so hand-written comments
/// in the old file do not survive a set.
fn write_config_file(
    path: &std::path::Path,
    config: &falcon_core::config::FalconConfig,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| FalconError::Io {
            path: Some(parent.to_path_buf()),
            source: e,
        })?;
    }
    let text = toml::to_string_pretty(config)
        .map_err(|e| FalconError::Internal(format!("failed to render config TOML: {e}")))?;
    std::fs::write(path, text).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })?;
    Ok(())
}

fn config_cmd(config_path: Option<&std::path::Path>, action: ConfigCommands) -> Result<()> {
    match action {
        ConfigCommands::List => {
            let config = load_config(config_path)?;
            match config_path {
                Some(path) => println!("config: {} (explicit file)", path.display()),
                None => match falcon_core::config::default_config_path() {
                    Some(default) if default.exists() => {
                        println!("config: {}", default.display())
                    }
                    _ => println!("config: defaults (no config file found)"),
                },
            }
            for (key, value) in config_entries(&config) {
                println!("{key} = {value}");
            }
            Ok(())
        }
        ConfigCommands::Get { key } => {
            let config = load_config(config_path)?;
            println!("{}", config_value(&config, &key)?);
            Ok(())
        }
        ConfigCommands::Set { key, value } => {
            // A missing explicit file starts from defaults and is
            // created by the write; a present file keeps its values.
            let mut config = match config_path {
                Some(path) if !path.exists() => falcon_core::config::FalconConfig::default(),
                _ => load_config(config_path)?,
            };
            config_set_value(&mut config, &key, &value)?;
            let target = match config_path {
                Some(path) => path.to_path_buf(),
                None => falcon_core::config::default_config_path().ok_or_else(|| {
                    FalconError::Internal("no config path: HOME is not set".to_string())
                })?,
            };
            // Validate before writing: a bad value never reaches disk.
            config.validate(Some(&target))?;
            write_config_file(&target, &config)?;
            println!(
                "set {key} = {} (wrote {})",
                config_value(&config, &key)?,
                target.display()
            );
            Ok(())
        }
        ConfigCommands::Reset => {
            let target = match config_path {
                Some(path) => path.to_path_buf(),
                None => falcon_core::config::default_config_path().ok_or_else(|| {
                    FalconError::Internal("no config path: HOME is not set".to_string())
                })?,
            };
            // Reset deletes the file: with no file, the defaults
            // apply, and no stale values survive.
            if target.exists() {
                std::fs::remove_file(&target).map_err(|e| FalconError::Io {
                    path: Some(target.clone()),
                    source: e,
                })?;
                println!("deleted {}; defaults now apply.", target.display());
            } else {
                println!(
                    "no config file at {}; already using defaults.",
                    target.display()
                );
            }
            Ok(())
        }
    }
}

/// Parse a `--state` filter value. The names are the lowercase
/// `ModelState` variants.
fn parse_model_state(name: &str) -> Result<falcon_models::ModelState> {
    use falcon_models::ModelState;
    match name.to_ascii_lowercase().as_str() {
        "discovered" => Ok(ModelState::Discovered),
        "registered" => Ok(ModelState::Registered),
        "loading" => Ok(ModelState::Loading),
        "loaded" => Ok(ModelState::Loaded),
        "running" => Ok(ModelState::Running),
        "unloading" => Ok(ModelState::Unloading),
        "unloaded" => Ok(ModelState::Unloaded),
        "failed" => Ok(ModelState::Failed),
        _ => Err(FalconError::Internal(format!(
            "unknown model state '{name}': expected one of discovered, registered, loading, loaded, running, unloading, unloaded, failed"
        ))),
    }
}

/// The GitHub releases endpoint for this repo. The repo is
/// private, so an unauthenticated request is expected to fail;
/// that is reported, not hidden.
const GITHUB_RELEASES_URL: &str =
    "https://api.github.com/repos/Moad-Adriouche/Falcon-rs/releases/latest";

fn check_updates(config_path: Option<&std::path::Path>) -> Result<()> {
    let installed = env!("CARGO_PKG_VERSION");
    println!("falcon {installed} (installed)");
    println!();
    match latest_github_release() {
        Ok(Some(tag)) => {
            let latest = tag.trim_start_matches('v');
            match version_cmp(latest, installed) {
                std::cmp::Ordering::Greater => {
                    println!("latest release: {tag} (newer than installed {installed})");
                }
                std::cmp::Ordering::Equal => {
                    println!("latest release: {tag} (installed version is the latest release)");
                }
                std::cmp::Ordering::Less => {
                    println!("latest release: {tag} (installed {installed} is newer)");
                }
            }
        }
        Ok(None) => {
            println!("latest release: cannot determine (no release tag in the response)");
        }
        Err(why) => {
            println!("latest release: cannot determine ({why})");
        }
    }
    println!();
    check_model_updates(config_path)
}

/// Per-model update check. Models pulled since v0.0.3 carry
/// their source in the registry, so the remote file size can
/// be compared with the local one (one HEAD request, no
/// download). Size is the only signal checked: same size is
/// reported as same size, never as proof the bytes are
/// identical. Models without a recorded source say so and how
/// to record one. Nothing is guessed.
fn check_model_updates(config_path: Option<&std::path::Path>) -> Result<()> {
    use falcon_models::pull::{parse_pull_spec, remote_file_size};
    use falcon_models::{ModelRegistry, default_registry_path};

    let config = load_config(config_path)?;
    let mut registry = ModelRegistry::load(&default_registry_path())?;
    // Files in the model dir that were never registered still
    // get a line: they have no recorded source by definition.
    registry.discover(&config.model_dir)?;
    if registry.is_empty() {
        println!(
            "model updates: no models registered; get one with `falcon pull owner/repo/file.gguf`"
        );
        return Ok(());
    }
    // Same seams as `falcon pull`: HF_TOKEN for gated repos,
    // FALCON_HF_BASE_URL for tests.
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let base_url = std::env::var("FALCON_HF_BASE_URL").ok();
    println!("model updates:");
    for record in registry.all() {
        let Some(source) = &record.source else {
            println!(
                "  {}: no recorded source (pulled before v0.0.3, or added as a local file); \
                 re-pull with `falcon pull owner/repo/file.gguf` to record one",
                record.name
            );
            continue;
        };
        println!("  {}: source {source}", record.name);
        let local_size = std::fs::metadata(&record.path).map(|m| m.len()).ok();
        let checked = parse_pull_spec(source, None)
            .map_err(|e| e.to_string())
            .and_then(|(repo, file)| {
                remote_file_size(&repo, &file, token.as_deref(), base_url.as_deref())
            });
        match (checked, local_size) {
            (Ok(Some(remote)), Some(local)) if remote == local => {
                println!(
                    "    remote size {} matches the local file (size check only, bytes not compared)",
                    falcon_hardware::format_bytes(remote)
                );
            }
            (Ok(Some(remote)), Some(local)) => {
                println!(
                    "    remote size {} differs from the local {}: update with `falcon pull {source} --force`",
                    falcon_hardware::format_bytes(remote),
                    falcon_hardware::format_bytes(local)
                );
            }
            (Ok(Some(remote)), None) => {
                println!(
                    "    remote size {}; local file size unknown, update with `falcon pull {source} --force`",
                    falcon_hardware::format_bytes(remote)
                );
            }
            (Ok(None), _) => {
                println!(
                    "    network check done, but the server reported no size; \
                     to update anyway: `falcon pull {source} --force`"
                );
            }
            (Err(why), _) => {
                println!(
                    "    network check failed ({why}); not verified. \
                     To update anyway: `falcon pull {source} --force`"
                );
            }
        }
    }
    Ok(())
}

/// Query the GitHub releases API for the latest tag. `Ok(None)`
/// means the request worked but carried no tag; `Err` carries a
/// short reason (HTTP status, network failure). Test seam:
/// FALCON_GITHUB_API_BASE_URL points the request elsewhere.
fn latest_github_release() -> std::result::Result<Option<String>, String> {
    let base = std::env::var("FALCON_GITHUB_API_BASE_URL")
        .ok()
        .filter(|v| !v.is_empty());
    let url = match &base {
        Some(base) => format!("{base}/releases/latest"),
        None => GITHUB_RELEASES_URL.to_string(),
    };
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_global(Some(std::time::Duration::from_secs(10)))
        .build()
        .into();
    let mut response = agent
        .get(&url)
        .header("User-Agent", concat!("falcon/", env!("CARGO_PKG_VERSION")))
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| match e {
            ureq::Error::StatusCode(code) => format!(
                "GitHub releases API returned HTTP {code} (the repo is private; unauthenticated requests cannot see its releases)"
            ),
            other => format!("request failed: {other}"),
        })?;
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("could not read the response: {e}"))?;
    Ok(parse_latest_tag(&body))
}

/// Pull `tag_name` out of a GitHub release JSON body.
fn parse_latest_tag(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("tag_name")?
        .as_str()
        .map(str::to_string)
}

/// Compare dotted numeric versions (`1.2.3`). Non-numeric parts
/// count as 0; a missing part is shorter, hence older.
/// Pre-release suffixes are ignored.
fn version_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let nums = |v: &str| {
        v.split('-')
            .next()
            .unwrap_or("")
            .split('.')
            .map(|p| p.parse::<u64>().unwrap_or(0))
            .collect::<Vec<_>>()
    };
    let (a, b) = (nums(a), nums(b));
    for i in 0..a.len().max(b.len()) {
        let (x, y) = (
            a.get(i).copied().unwrap_or(0),
            b.get(i).copied().unwrap_or(0),
        );
        match x.cmp(&y) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod wave1_tests {
    use super::*;
    use falcon_core::config::FalconConfig;

    #[test]
    fn config_get_covers_every_key() {
        let config = FalconConfig::default();
        for key in CONFIG_KEYS {
            let value = config_value(&config, key).unwrap();
            assert!(!value.is_empty(), "key {key} has an empty value");
        }
        assert!(config_value(&config, "nope").is_err());
        assert!(config_value(&config, "api.port").unwrap() == "8080");
    }

    #[test]
    fn config_set_parses_each_type() {
        let mut config = FalconConfig::default();
        config_set_value(&mut config, "api.port", "9090").unwrap();
        assert_eq!(config.api.port, 9090);
        config_set_value(&mut config, "memory.max_ram_bytes", "8589934592").unwrap();
        assert_eq!(config.memory.max_ram_bytes, Some(8589934592));
        config_set_value(&mut config, "memory.max_ram_bytes", "unset").unwrap();
        assert_eq!(config.memory.max_ram_bytes, None);
        config_set_value(&mut config, "gpu.default_layers", "12").unwrap();
        assert_eq!(config.gpu.default_layers, Some(12));
        config_set_value(&mut config, "gpu.default_layers", "unset").unwrap();
        assert_eq!(config.gpu.default_layers, None);
        config_set_value(&mut config, "telemetry.enabled", "false").unwrap();
        assert!(!config.telemetry.enabled);
        config_set_value(&mut config, "logging.level", "debug").unwrap();
        assert_eq!(config.logging.level, "debug");
        config_set_value(&mut config, "api.admin_token", "tok").unwrap();
        assert_eq!(config.api.admin_token.as_deref(), Some("tok"));
        config_set_value(&mut config, "api.admin_token", "unset").unwrap();
        assert_eq!(config.api.admin_token, None);
        // The token value is never shown by get.
        config_set_value(&mut config, "api.admin_token", "secret-value").unwrap();
        assert_eq!(config_value(&config, "api.admin_token").unwrap(), "<set>");
    }

    #[test]
    fn config_set_rejects_bad_keys_and_values() {
        let mut config = FalconConfig::default();
        assert!(config_set_value(&mut config, "nope", "1").is_err());
        assert!(config_set_value(&mut config, "api.port", "abc").is_err());
        assert!(config_set_value(&mut config, "api.port", "70000").is_err());
        assert!(config_set_value(&mut config, "memory.max_ram_bytes", "abc").is_err());
        assert!(config_set_value(&mut config, "telemetry.enabled", "yes").is_err());
        assert!(config_set_value(&mut config, "logging.level", "unset").is_err());
        assert!(config_set_value(&mut config, "model_dir", "").is_err());
        // Nothing changed after the failures.
        assert_eq!(config, FalconConfig::default());
    }

    #[test]
    fn config_set_then_validate_catches_out_of_range_values() {
        let mut config = FalconConfig::default();
        // Port 0 parses as u16 but fails validation.
        config_set_value(&mut config, "api.port", "0").unwrap();
        assert!(config.validate(None).is_err());
        // A bad log level parses as a string but fails validation.
        let mut config = FalconConfig::default();
        config_set_value(&mut config, "logging.level", "loud").unwrap();
        assert!(config.validate(None).is_err());
    }

    #[test]
    fn model_state_parses_all_variants() {
        use falcon_models::ModelState;
        assert_eq!(
            parse_model_state("registered").unwrap(),
            ModelState::Registered
        );
        assert_eq!(parse_model_state("FAILED").unwrap(), ModelState::Failed);
        assert_eq!(
            parse_model_state("discovered").unwrap(),
            ModelState::Discovered
        );
        assert!(parse_model_state("nope").is_err());
    }

    #[test]
    fn latest_tag_parses_github_json() {
        let body = r#"{"tag_name": "v0.2.0", "name": "v0.2.0"}"#;
        assert_eq!(parse_latest_tag(body).as_deref(), Some("v0.2.0"));
        assert_eq!(parse_latest_tag("{}"), None);
        assert_eq!(parse_latest_tag("not json"), None);
    }

    #[test]
    fn version_cmp_orders_dotted_numbers() {
        use std::cmp::Ordering;
        assert_eq!(version_cmp("0.2.0", "0.1.0"), Ordering::Greater);
        assert_eq!(version_cmp("0.1.0", "0.1.0"), Ordering::Equal);
        assert_eq!(version_cmp("0.1.0", "0.2.0"), Ordering::Less);
        assert_eq!(version_cmp("0.1", "0.1.0"), Ordering::Equal);
        assert_eq!(version_cmp("1.0.0-rc1", "1.0.0"), Ordering::Equal);
    }
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_parses_text_and_json_flags() {
        let cli = Cli::try_parse_from([
            "falcon",
            "tokenize",
            "--model",
            "qwen.gguf",
            "--text",
            "hello",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Some(Commands::Tokenize {
                model,
                text,
                text_file,
                context,
                gpu_layers,
                json,
            }) => {
                assert_eq!(model, PathBuf::from("qwen.gguf"));
                assert_eq!(text.as_deref(), Some("hello"));
                assert!(text_file.is_none());
                assert_eq!(context, 4096);
                assert!(gpu_layers.is_none());
                assert!(json);
            }
            other => panic!("expected Tokenize, got {other:?}"),
        }
    }

    #[test]
    fn tokenize_text_and_text_file_conflict() {
        let err = Cli::try_parse_from([
            "falcon",
            "tokenize",
            "--model",
            "qwen.gguf",
            "--text",
            "hello",
            "--text-file",
            "in.txt",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn resolve_tokenize_text_needs_one_source() {
        let err = resolve_tokenize_text(None, None).unwrap_err();
        assert!(err.to_string().contains("one of --text or --text-file"));
        let err =
            resolve_tokenize_text(Some("a".to_string()), Some(PathBuf::from("b"))).unwrap_err();
        assert!(err.to_string().contains("cannot both be given"));
        assert_eq!(
            resolve_tokenize_text(Some("hello".to_string()), None).unwrap(),
            "hello"
        );
    }

    #[test]
    fn resolve_tokenize_text_reads_a_file() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write;
        file.write_all(b"file text").unwrap();
        let text = resolve_tokenize_text(None, Some(file.path().to_path_buf())).unwrap();
        assert_eq!(text, "file text");
        assert!(resolve_tokenize_text(None, Some(PathBuf::from("/no/such/file.txt"))).is_err());
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn run_parses_sampling_flags() {
        let cli = Cli::try_parse_from([
            "falcon",
            "run",
            "--model",
            "qwen.gguf",
            "--prompt",
            "hi",
            "--seed",
            "42",
            "--min-p",
            "0.05",
            "--threads",
            "2",
            "--batch-threads",
            "8",
            "--flash-attn",
        ])
        .unwrap();
        match cli.command {
            Some(Commands::Run {
                sampling, prompt, ..
            }) => {
                assert_eq!(sampling.seed, Some(42));
                assert_eq!(sampling.min_p, 0.05);
                assert_eq!(sampling.threads, Some(2));
                assert_eq!(sampling.batch_threads, Some(8));
                assert_eq!(sampling.resolved_batch_threads(), Some(8));
                assert!(sampling.flash_attn);
                assert_eq!(prompt.as_deref(), Some("hi"));
            }
            _ => panic!("expected Run"),
        }
    }

    #[test]
    fn serve_parses_sampling_flags() {
        let cli = Cli::try_parse_from([
            "falcon",
            "serve",
            "--port",
            "9090",
            "--temperature",
            "0.2",
            "--top-k",
            "20",
            "--top-p",
            "0.95",
            "--min-p",
            "0.05",
            "--repeat-penalty",
            "1.05",
            "--seed",
            "7",
            "--max-tokens",
            "256",
            "--batch-threads",
            "6",
        ])
        .unwrap();
        match cli.command {
            Some(Commands::Serve { port, sampling, .. }) => {
                assert_eq!(port, Some(9090));
                assert_eq!(sampling.temperature, Some(0.2));
                assert_eq!(sampling.top_k, Some(20));
                assert_eq!(sampling.top_p, Some(0.95));
                assert_eq!(sampling.min_p, Some(0.05));
                assert_eq!(sampling.repeat_penalty, Some(1.05));
                assert_eq!(sampling.seed, Some(7));
                assert_eq!(sampling.max_tokens, Some(256));
                assert_eq!(sampling.batch_threads, Some(6));
            }
            _ => panic!("expected Serve"),
        }
        // No flags: every field stays unset, config decides.
        let cli = Cli::try_parse_from(["falcon", "serve"]).unwrap();
        match cli.command {
            Some(Commands::Serve { sampling, .. }) => {
                assert_eq!(sampling.temperature, None);
                assert_eq!(sampling.max_tokens, None);
                assert_eq!(sampling.batch_threads, None);
            }
            _ => panic!("expected Serve"),
        }
        // Out-of-range min-p is rejected at parse time.
        assert!(Cli::try_parse_from(["falcon", "serve", "--min-p", "1.5"]).is_err());
        // Zero batch threads is rejected at parse time.
        assert!(Cli::try_parse_from(["falcon", "serve", "--batch-threads", "0"]).is_err());
    }

    #[test]
    fn serve_batch_threads_flag_then_config_then_hardware() {
        // Flag wins over the config value.
        assert_eq!(resolve_serve_batch_threads(Some(6), Some(2)), 6);
        // Config value wins over the hardware default.
        assert_eq!(resolve_serve_batch_threads(None, Some(2)), 2);
        // Neither set: same hardware default as `run`/`chat`.
        assert_eq!(
            resolve_serve_batch_threads(None, None),
            default_batch_threads()
        );
    }

    #[test]
    fn batch_threads_default_is_the_hardware_thread_count() {
        let cli = Cli::try_parse_from(["falcon", "run", "--model", "qwen.gguf", "--prompt", "hi"])
            .unwrap();
        match cli.command {
            Some(Commands::Run { sampling, .. }) => {
                assert_eq!(sampling.batch_threads, None);
                let expected = std::thread::available_parallelism()
                    .ok()
                    .map(|n| n.get() as u32)
                    .unwrap_or(8);
                assert_eq!(sampling.resolved_batch_threads(), Some(expected));
            }
            _ => panic!("expected Run"),
        }
    }

    #[test]
    fn run_parses_prompt_file() {
        let cli = Cli::try_parse_from([
            "falcon",
            "run",
            "--model",
            "qwen.gguf",
            "--prompt-file",
            "p.txt",
        ])
        .unwrap();
        match cli.command {
            Some(Commands::Run {
                prompt,
                prompt_file,
                ..
            }) => {
                assert_eq!(prompt, None);
                assert_eq!(prompt_file, Some(PathBuf::from("p.txt")));
            }
            _ => panic!("expected Run"),
        }
    }

    #[test]
    fn chat_parses_user_file() {
        let cli =
            Cli::try_parse_from(["falcon", "chat", "--model", "qwen.gguf", "--user-file", "-"])
                .unwrap();
        match cli.command {
            Some(Commands::Chat {
                user, user_file, ..
            }) => {
                assert_eq!(user, None);
                assert_eq!(user_file, Some(PathBuf::from("-")));
            }
            _ => panic!("expected Chat"),
        }
    }

    #[test]
    fn min_p_parser_accepts_range_only() {
        assert_eq!(parse_min_p("0").unwrap(), 0.0);
        assert_eq!(parse_min_p("1").unwrap(), 1.0);
        assert_eq!(parse_min_p("0.05").unwrap(), 0.05);
        assert!(parse_min_p("1.5").is_err());
        assert!(parse_min_p("-0.1").is_err());
        assert!(parse_min_p("abc").is_err());
    }

    #[test]
    fn threads_parser_rejects_zero() {
        assert_eq!(parse_threads("1").unwrap(), 1);
        assert_eq!(parse_threads("8").unwrap(), 8);
        assert!(parse_threads("0").is_err());
        assert!(parse_threads("abc").is_err());
    }

    #[test]
    fn read_text_source_reads_a_file() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write;
        file.write_all(b"file prompt").unwrap();
        let text = read_text_source(None, Some(file.path()), "--prompt", "--prompt-file").unwrap();
        assert_eq!(text, "file prompt");
    }

    #[test]
    fn read_text_source_reports_a_missing_file() {
        let err = read_text_source(
            None,
            Some(std::path::Path::new("/no/such/prompt.txt")),
            "--prompt",
            "--prompt-file",
        )
        .unwrap_err();
        assert!(err.to_string().contains("not found"));
        assert!(err.to_string().contains("/no/such/prompt.txt"));
    }

    #[test]
    fn read_text_source_reports_invalid_utf8() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write;
        file.write_all(&[0xff, 0xfe, 0x41]).unwrap();
        let err =
            read_text_source(None, Some(file.path()), "--prompt", "--prompt-file").unwrap_err();
        assert!(err.to_string().contains("not valid UTF-8"));
    }

    #[test]
    fn read_text_source_needs_one_source() {
        let err = read_text_source(None, None, "--prompt", "--prompt-file").unwrap_err();
        assert!(err.to_string().contains("provide --prompt"));
        let err = read_text_source(
            Some("a"),
            Some(std::path::Path::new("b")),
            "--prompt",
            "--prompt-file",
        )
        .unwrap_err();
        assert!(err.to_string().contains("cannot both be given"));
    }
}
