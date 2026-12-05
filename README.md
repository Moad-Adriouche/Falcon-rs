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

## Build

Prerequisites: Rust stable (1.85+; verified with 1.100.1), a C/C++ toolchain, CMake, and libclang (the llama.cpp bindings generate FFI code with bindgen at build time; on Ubuntu: `libclang-dev`).

Full install instructions, including the release build, are in
`docs/INSTALL.md`. The short form:

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # if cargo is not on PATH yet
cargo build --release -p falcon-cli
cp target/release/falcon ~/.local/bin/
falcon doctor
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
```

GPU builds need a Vulkan SDK as well (headers, SPIRV-Headers,
`glslc`): `cargo build --release -p falcon-cli --features falcon-backends/vulkan`.
The CPU-only build never requires it. See `docs/PHASE_10_REPORT.md`
and the ThinkPad runbook `docs/GPU_VERIFICATION.md`.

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
cargo run -p falcon-cli -- memory estimate --model /path/to/model.gguf
cargo run -p falcon-cli -- memory status
cargo run -p falcon-cli -- serve
cargo run -p falcon-cli -- serve --port 8080
```

`doctor` loads and validates the config, initialises logging and the runtime, then shuts it down cleanly, and reports the result. It does not claim hardware or inference capability.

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
│   └── falcon-api/             # axum server, routes, SSE streaming
├── apps/
│   └── falcon-cli/             # falcon CLI
└── docs/                       # architecture, plan, phase reports
```

More crates get added when their phase starts - not before. See `docs/ARCHITECTURE.md`. Install, configuration, and troubleshooting docs are `docs/INSTALL.md`, `docs/CONFIGURATION.md`, and `docs/TROUBLESHOOTING.md`.

## Licence

MIT OR Apache-2.0. See `LICENSE-MIT` and `LICENSE-APACHE`.
