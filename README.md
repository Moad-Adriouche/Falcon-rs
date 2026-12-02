# FALCON.rs

**FALCON.rs is a local, modular AI inference engine and model runtime, written in Rust.**

Principles: **SPEED, EFFICIENCY, RELIABILITY.**

FALCON is an inference *orchestrator*, not a new transformer kernel library and not a GUI for llama.cpp or Ollama. It owns hardware discovery, backend selection, model lifecycle, inference orchestration, memory accounting, workload scheduling, API exposure, and performance monitoring. The mathematics of inference live in a backend (first candidate: llama.cpp via `llama-cpp-2`, Phase 4), behind a stable trait, so a backend can be swapped without a rewrite.

> **Status: Phase 1 — Workspace and Core Foundation.**
> Phase 0 (audit + plan) is complete; see `docs/PHASE_0_REPORT.md`.
> What works now: workspace, core runtime (config, lifecycle, errors, logging), and the CLI (`--version`, `--help`, `doctor`).
> What does **not** work yet: hardware detection, backends, model loading, inference, API. No command pretends to do those things.

## Target

- Linux x86_64, CPU-first, GPU optional (CUDA / Vulkan as optional features, Phase 10).
- Initial model format: GGUF. Initial execution target: CPU inference.
- Reference hardware: Intel Core i5-8350U / Intel UHD 620 / 16 GB DDR4 — FALCON must work on modest hardware, with no dedicated GPU required.

## Build

Prerequisites: Rust stable (1.85+; verified with 1.100.1), a C/C++ toolchain, CMake (needed later, for the native backend in Phase 4 — not for Phase 1).

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # if cargo is not on PATH yet
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
```

## Usage (Phase 1)

```bash
cargo run -p falcon-cli -- --version
cargo run -p falcon-cli -- --help
cargo run -p falcon-cli -- doctor
cargo run -p falcon-cli -- --config /path/to/config.toml doctor
```

`doctor` loads and validates the config, initialises logging and the runtime, then shuts it down cleanly, and reports the result. It does not claim hardware or inference capability.

Configuration is optional. With no config file, FALCON uses built-in defaults (CPU backend, API on `127.0.0.1:8080`, conservative memory headroom). An example is in `docs/EXAMPLE_CONFIG.toml` — copy it to `~/.config/falcon/config.toml` to use it.

## Layout

```text
falcon/
├── Cargo.toml                  # workspace, workspace-level dependencies
├── crates/
│   └── falcon-core/            # errors, config, lifecycle, events, logging
├── apps/
│   └── falcon-cli/             # falcon CLI
├── docs/
│   ├── PHASE_0_REPORT.md
│   ├── ARCHITECTURE.md
│   ├── DEPENDENCIES.md
│   ├── TECHNICAL_DECISIONS.md
│   └── DEVELOPMENT_PLAN.md     # task breakdown for Phases 1–12
└── tests/                      # integration tests (from Phase 2 onward)
```

Further crates (`falcon-hardware`, `falcon-backends`, `falcon-inference`, `falcon-models`, `falcon-memory`, `falcon-scheduler`, `falcon-api`, `falcon-telemetry`) are added when their phase starts — not before. See `docs/ARCHITECTURE.md`.

## Licence

MIT OR Apache-2.0. See `LICENSE-MIT` and `LICENSE-APACHE`.
