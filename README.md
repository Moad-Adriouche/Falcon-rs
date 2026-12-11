# FALCON.rs

**FALCON.rs is a local, modular AI inference engine and model runtime, written in Rust.**

Principles: **SPEED, EFFICIENCY, RELIABILITY.**

FALCON is an inference *orchestrator*, not a new transformer kernel library and not a GUI for llama.cpp or Ollama. It owns hardware discovery, backend selection, model lifecycle, inference orchestration, memory accounting, workload scheduling, API exposure, and performance monitoring. The mathematics of inference live in a backend (first candidate: llama.cpp via `llama-cpp-2`, Phase 4), behind a stable trait, so a backend can be swapped without a rewrite.

> **Status: Phase 12 - Stability, reliability, distribution.**
> Phases 0-11 are complete; see `docs/PHASE_0_REPORT.md` through `docs/PHASE_11_REPORT.md`.
> What works now: workspace, core runtime, hardware detection, backend trait + registry + selector, the llama.cpp adapter (`llama-cpp` backend), the inference engine, model lifecycle + registry + GGUF metadata, inference control (cancellation, timeout, chat templates, streaming), memory budgets + reservations + eviction, workload scheduling (queues, priorities, leases, borrow and return), and the local HTTP API (`falcon serve`: `GET /health /v1/models /hardware /runtime /metrics`, `POST /v1/completions /v1/chat/completions /models/load /models/unload`, SSE streaming, admin endpoints behind a bearer token), and the CLI (`--version`, `--help`, `doctor`, `hardware`, `backends`, `run`, `chat`, `models`, `memory`, `scheduler`, `serve`), plus telemetry (in-memory metrics and diagnostics on `GET /metrics`, per-generation timing split via `falcon run/chat --timing`) and criterion benchmarks under `benchmarks/` with measured debug and release numbers in `docs/PERFORMANCE.md`.
> End-to-end generation (real model, real prompt, real text) is verified on this VM with Qwen2.5-0.5B-Instruct Q4_K_M, over HTTP as well as the CLI, in debug and release builds. See `docs/PHASE_4_REPORT.md` and `docs/PHASE_9_REPORT.md`.
> What does **not** work yet: GPU acceleration is implemented (Vulkan feature, offload policy, CPU fallback) but **not verified on a real GPU**: this VM has no GPU, so no GPU inference has run. The ThinkPad runbook is `docs/GPU_VERIFICATION.md`. Also not done: the FALCON GUI and the own inference engine (both post-Phase 12 plans). No command pretends to do things it cannot.

## Target

- Linux x86_64, CPU-first, GPU optional (CUDA / Vulkan as optional features, Phase 10).
- Initial model format: GGUF. Initial execution target: CPU inference.
- Reference hardware: Intel Core i5-8350U / Intel UHD 620 / 16 GB DDR4 - FALCON must work on modest hardware, with no dedicated GPU required.

## Installation

One command (recommended): clone the repo, then run the installer.
It installs the system dependencies, builds the release binary,
and installs it to `~/.local/bin`:

```bash
git clone https://github.com/Moad-Adriouche/Falcon-rs.git
cd Falcon-rs
bash scripts/install.sh
```

For a Vulkan build: `bash scripts/install.sh --with-vulkan`.
The manual steps are below if you prefer to run them yourself.

Prerequisites: Linux x86_64, Rust stable 1.85 or newer
(verified with 1.100.1), a C/C++ toolchain, CMake, git, and
libclang (the llama.cpp bindings generate FFI code with bindgen
at build time). On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libclang-dev pkg-config git
```

If the build fails on libclang (on this VM the system libclang
was missing), set it up before building:

```bash
source ~/workspace/falcon-build-env.sh
```

That script points `LIBCLANG_PATH` at a libclang 18 extracted
from the Ubuntu packages. It is a VM workaround, not part of
the repo.

Clone and build:

```bash
git clone https://github.com/Moad-Adriouche/Falcon-rs.git
cd Falcon-rs
cargo build --release -p falcon-cli
```

The first build compiles llama.cpp, so it takes a while
(several minutes on a 4-core machine); later builds are
incremental. On a constrained machine use one job at a time:
`CARGO_BUILD_JOBS=1 cargo build --release -p falcon-cli`.

Install the binary (the verified path):

```bash
mkdir -p ~/.local/bin
cp target/release/falcon ~/.local/bin/
falcon --version
falcon doctor
```

`falcon doctor` is the install check: it loads and validates
the config, reports the memory budget and detected hardware,
and prints `doctor: OK - no problems found.` when everything
works.

GPU build (optional): it needs a Vulkan SDK at build time
(`sudo apt-get install libvulkan-dev spirv-headers
glslang-tools`), then:

```bash
cargo build --release -p falcon-cli --features falcon-backends/vulkan
```

The Vulkan C++ library takes much longer to build than the CPU
one (about 45 minutes on this VM), and GPU inference is not
verified yet. The CPU-only build never needs a GPU SDK. See
`docs/GPU_VERIFICATION.md`.

Full install instructions are in `docs/INSTALL.md`.

## Quickstart

Get a model with `falcon pull`, or put a GGUF file in the model
directory by hand (default `~/.local/share/falcon/models`):

```bash
mkdir -p ~/.local/share/falcon/models
cp /path/to/model.gguf ~/.local/share/falcon/models/
falcon models list
falcon models inspect qwen2.5-0.5b-instruct-q4_k_m
```

Check the install and run the first generation:

```bash
falcon doctor
falcon run --model ~/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --prompt "The capital of France is" --max-tokens 32
```

Start the local API server (binds `127.0.0.1:8080` by default):

```bash
falcon serve
```

In another terminal:

```bash
curl http://127.0.0.1:8080/health
```

The server prints an admin token once at startup; admin
endpoints (`/models/load`, `/models/unload`) need it as a
bearer token. Stop the server with Ctrl-C. See
`docs/CONFIGURATION.md` for the config file and
`docs/TROUBLESHOOTING.md` when a step fails.

## Usage

```bash
cargo run -p falcon-cli -- --version
cargo run -p falcon-cli -- --help
cargo run -p falcon-cli -- doctor
cargo run -p falcon-cli -- --config /path/to/config.toml doctor
cargo run -p falcon-cli -- hardware
cargo run -p falcon-cli -- hardware --json
cargo run -p falcon-cli -- backends
cargo run -p falcon-cli -- backends select --context 4096 --size-mib 512
cargo run -p falcon-cli -- run --model /path/to/model.gguf --prompt "The capital of France is"
cargo run -p falcon-cli -- models list
cargo run -p falcon-cli -- models inspect <name>
cargo run -p falcon-cli -- models load <name>
cargo run -p falcon-cli -- models unload <name>
cargo run -p falcon-cli -- pull Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
cargo run -p falcon-cli -- memory estimate --model /path/to/model.gguf
cargo run -p falcon-cli -- memory status
cargo run -p falcon-cli -- serve
cargo run -p falcon-cli -- serve --port 8080
cargo run -p falcon-cli -- ps
cargo run -p falcon-cli -- remote load <name>
cargo run -p falcon-cli -- remote unload
cargo run -p falcon-cli -- restart [--model <name>]
cargo run -p falcon-cli -- repl --model /path/to/model.gguf
cargo run -p falcon-cli -- bench --model /path/to/model.gguf
cargo run -p falcon-cli -- tokenize --model /path/to/model.gguf --text "hello"
cargo run -p falcon-cli -- embed --model /path/to/model.gguf --text "hello"
cargo run -p falcon-cli -- rm <name>
cargo run -p falcon-cli -- conversations list
cargo run -p falcon-cli -- activity
cargo run -p falcon-cli -- mission list
cargo run -p falcon-cli -- mcp list
cargo run -p falcon-cli -- apikeys list
cargo run -p falcon-cli -- project list
cargo run -p falcon-cli -- completions bash
cargo run -p falcon-cli -- config list
cargo run -p falcon-cli -- check-updates
```

`doctor` loads and validates the config, initialises logging and the runtime, then shuts it down cleanly, and reports the result. It does not claim hardware or inference capability.

`pull` downloads a GGUF model from Hugging Face into the model directory and registers it, so `falcon list` shows it. The registry entry records the pull source, which is what `check-updates` compares against. Use `owner/repo` with `--file <name.gguf>` when the file name is long, and `--force` to re-download a file that is already there. Gated repos need `HF_TOKEN` set in the environment; public repos need no token. An interrupted download keeps its `<file>.gguf.part` file; running the same pull again resumes it where it left off (Ctrl-C is the pause).

`ps` shows what a running server holds: loaded model, queue, memory, uptime. It needs a server; start one with `falcon serve`. `remote load` / `remote unload` load and unload a model on that server through the API, and `restart` unloads the loaded model and loads it again (or loads `--model` instead). These need `api.admin_token` in the config, the same token the server prints once at startup when the config has none.

`repl` is interactive chat: it loads the model once and chats until `/quit` or Ctrl-D. Replies stream as they arrive. In-session commands are `/help`, `/quit` (or `/exit`), `/save [name]`, `/clear`, `/model`. Ctrl-C cancels the current reply and returns to the prompt. `chat --save [name]` saves a one-shot chat instead; `conversations list/show/export` reads saved chats, `conversations star` marks one, and `activity` shows recent runs with tokens and tokens/s. History is plain JSON under `~/.local/share/falcon/`: one file per conversation in `conversations/`, and one JSON object per line in `runs.jsonl` (kept to the newest 2000 runs). No database.

`bench --model <path>` loads the model once and runs the fixed prompt "The capital of France is" N times (default 3, plus one unmeasured warmup rep), with fixed greedy sampling and context 4096. It prints a per-rep table (prompt tok/s, generation tok/s, time to first token, total, tokens) plus averages and a one-line summary; `--json` prints the full report and `--output <path>` writes it to a file. Every report states whether the binary is a debug or release build: never compare a debug number with a release number. See `docs/PERFORMANCE.md`.

`run` and `chat` take `--seed`, `--min-p`, `--threads`, and `--flash-attn`. `--seed` makes a run repeatable (same model, prompt, and flags); `--prompt-file` / `--user-file` read the prompt from a file, `-` reads stdin. `tokenize --model <path> --text <text>` prints the token count, each token id, and its decoded piece, from the model's own tokenizer. `embed --model <path> --text <text>` prints one L2-normalised vector per text (mean-pooled, unit length, so cosine similarity is a plain dot product); the API equivalent is `POST /v1/embeddings`.

`mission` routes a task to a model: a mission is a named entry in the config file (`[missions.<name>]`) with a model, an optional system prompt, and sampling defaults. `mission list/show/run` and `chat --mission <name>` use it. `mcp` keeps a registry of MCP servers (`~/.local/share/falcon/mcp_servers.json`) and can ping one or list its tools over stdio; MCP tools are not bridged into chat or generation. `project` groups conversations under a named project; `chat --project <name>` saves the exchange under that project, and deleting a project deletes its conversations too.

`apikeys generate --name <name> [--expires-days <n>]` creates a named API key and prints its secret once; only the SHA-256 hash is stored, in `~/.local/share/falcon/api_keys.json` (0600). Keys work as bearer tokens on every admin endpoint, exactly like the D-06 admin token, and take effect without restarting the server. `apikeys list/revoke/delete` manage them; the API offers the same operations at `GET /v1/keys`, `POST /v1/keys`, `POST /v1/keys/{id}/revoke`.

`completions <bash|zsh|fish|powershell|elvish>` prints a shell completion script generated from the CLI definition, so it cannot drift from the real commands. `config list/get/set/reset` reads and writes the config file (`set` validates the key and the value before writing; `reset` deletes the file and restores defaults). `list --state/--quant/--arch` filters the model list; quant and arch come from each file's GGUF header. `check-updates` prints the installed version and the latest GitHub release when it can be determined; the repo is private, so an unauthenticated check normally reports "cannot determine" instead of claiming the install is up to date. For models, `falcon pull` records the source (`owner/repo/file.gguf`) in the registry, and `check-updates` compares the remote file size with the local one (one HEAD request, no download) and prints the re-pull command when they differ. Models pulled before the source was recorded, and local files, are reported as having no recorded source.

The API also accepts `tools` and `response_format: {"type": "json_object"}` on `POST /v1/chat/completions`. Tool calling is prompt-based parsing with no execution: the tools are described to the model in the prompt, and when the model calls one the reply carries `tool_calls` and `finish_reason` is `"tool_calls"`. JSON mode is grammar-constrained sampling, so the output always parses as JSON. `falcon chat --tools <tools.json>` does the same from the CLI.

Short aliases for the most-used nested commands. Each alias runs the same command with the same flags and output; the long forms above still work.

| Alias | Same as |
|---|---|
| `falcon load <name>` | `falcon models load <name>` |
| `falcon unload <name>` | `falcon models unload <name>` |
| `falcon list` / `falcon ls` | `falcon models list` |
| `falcon inspect <name>` / `falcon info <name>` | `falcon models inspect <name>` |
| `falcon estimate --model <path>` | `falcon memory estimate --model <path>` |
| `falcon mem` | `falcon memory status` |
| `falcon sched` | `falcon scheduler status` |
| `falcon rm <name>` | `falcon models remove <name>` |

Configuration is optional. With no config file, FALCON uses built-in defaults (CPU backend, API on `127.0.0.1:8080`, conservative memory headroom). An example is in `docs/EXAMPLE_CONFIG.toml` - copy it to `~/.config/falcon/config.toml` to use it. Every key is documented in `docs/CONFIGURATION.md`; common failures are in `docs/TROUBLESHOOTING.md`.

## Layout

```text
falcon/
├── Cargo.toml                  # workspace, workspace-level dependencies
├── crates/
│   ├── falcon-core/            # errors, config, lifecycle, events, logging
│   ├── falcon-hardware/        # CPU / memory / GPU discovery
│   ├── falcon-backends/        # backend trait, registry, selector, llama.cpp adapter
│   ├── falcon-inference/       # engine, request validation, generation
│   ├── falcon-models/          # lifecycle, registry, GGUF metadata
│   ├── falcon-memory/          # estimation, reservations, budgets, eviction
│   ├── falcon-scheduler/       # queues, priorities, leases, borrow and return
│   ├── falcon-telemetry/       # metrics, timing splits, diagnostics
│   ├── falcon-history/         # conversation and run history (plain JSON)
│   └── falcon-api/             # axum server, routes, SSE streaming
├── apps/
│   └── falcon-cli/             # falcon CLI
└── docs/                       # architecture, plan, phase reports
```

More crates get added when their phase starts - not before. See `docs/ARCHITECTURE.md`. Install, configuration, and troubleshooting docs are `docs/INSTALL.md`, `docs/CONFIGURATION.md`, and `docs/TROUBLESHOOTING.md`.

## License

FALCON is free for personal use and for new open source projects, under the FALCON Community License (based on PolyForm Noncommercial 1.0.0, with an added share-alike clause). Anything you build on FALCON must also stay open source and noncommercial. Commercial use requires a separate paid license; contact Moad Adriouche through this repository.
