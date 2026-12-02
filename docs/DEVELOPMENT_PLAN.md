# FALCON.rs — DEVELOPMENT PLAN

**Status:** Phase 0 — concrete task breakdown for Phases 1–12.
**Date:** 2026-12-02
**Precondition:** Phase 0 report reviewed and approved. No phase starts before the previous phase's acceptance criteria pass.

Conventions: each phase lists tasks in dependency order, the files it creates, its tests, and its gate. A phase is complete only when its gate passes — files existing is not completion.

---

## Phase 1 — Rust Workspace and Core Foundation

**Goal:** a clean, compilable, maintainable foundation. Nothing else.

**Tasks (in order):**
1. Create workspace root `Cargo.toml`: `[workspace]`, `resolver = "2"`, edition 2024, `[workspace.dependencies]` (clap, serde, serde_json, thiserror, toml, tracing, tracing-subscriber). Create `Cargo.lock` via a first build. Choose licence (proposal: MIT OR Apache-2.0) and write `README.md` (what FALCON is, build instructions, current status: Phase 1).
2. Create `crates/falcon-core`: `lib.rs`, `error.rs` (`FalconError` via `thiserror`, with variants for Config / Io / Backend / Model / Memory / Scheduler / Api), `config.rs` (TOML load, defaults, `--config` override, validation with file/key/reason errors), `lifecycle.rs` (Runtime state: Init → Running → ShuttingDown → Stopped; graceful shutdown on signal), `events.rs` (minimal internal event enum for later phases — keep tiny), logging initialisation (`tracing`).
3. Create `apps/falcon-cli`: `main.rs` with `clap` derive. Commands: `--version`, `--help`, `doctor` (reports: toolchain version, config file found/valid, workspace status; must **not** claim hardware or inference capability).
4. Verify `cargo` works in a normal shell (PATH note from Phase 0: `~/.cargo/bin`).
5. Establish connectivity check: `cargo fetch` on the workspace — surfaces R-07 early.

**Files:** `Cargo.toml`, `Cargo.lock`, `README.md`, `LICENSE`, `crates/falcon-core/src/{lib,error,config,lifecycle,events}.rs`, `apps/falcon-cli/src/main.rs`.

**Tests:** config parsing (valid / missing file / invalid TOML / invalid values); error display; lifecycle init → shutdown; CLI arg parsing (`--version`, `--help`, `doctor`, unknown command).

**Gate:**
```bash
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
```
All pass. No other crate exists yet; do not add hardware/backend/API dependencies in this phase.

---

## Phase 2 — Hardware Detection Engine

**Goal:** accurate `HardwareProfile` without initialising inference.

**Tasks:**
1. `crates/falcon-hardware`: `lib.rs`, `detection.rs` (orchestrator: `detect() -> HardwareProfile`), `cpu.rs` (`std::is_x86_feature_detected!` primary; `raw-cpuid` for brand/cache), `memory.rs` (`sysinfo`, single long-lived `System`, `refresh_memory` before read; total/available/used/swap), `gpu.rs` (Linux `/sys/class/drm` + PCI enumeration; dedicated vs shared memory, `None` when unknown; failure = empty list + diagnostic), `capabilities.rs` (the `HardwareProfile`/`CpuCapabilities`/`MemoryCapabilities`/`GpuCapabilities` types from `ARCHITECTURE.md` §5.1).
2. CLI: `falcon hardware` — prints the profile as human-readable text and `--json`.
3. Handle: no GPU, GPU enumeration failure, missing `/proc` data, non-x86_64 (report honestly, don't crash).

**Tests:** feature detection on this host (AVX2/FMA present on the VM — assert what the host actually has, not the target's); memory values sane (total > 0, available ≤ total); GPU-absent case; enumeration failure does not fail startup.

**Gate:** `falcon hardware` runs on a CPU-only machine and prints an accurate report. Target-ThinkPad verification is explicitly deferred — mark it "not tested here" until run on that machine.

## Phase 3 — Backend Abstraction and Selection

**Goal:** a backend the engine can depend on without knowing llama.cpp exists.

**Tasks:**
1. Finalise the `InferenceBackend` trait (D-02): object-safe, `Send + Sync`, streaming `generate`, explicit lifecycle. Write it in `crates/falcon-backends/src/traits.rs`.
2. `registry.rs` (register/unregister backends), `selector.rs` (score by model compat → hardware compat → availability → memory → workload → capabilities; never "GPU exists ⇒ GPU backend"), `capabilities.rs` (what a backend reports: formats, max context, streaming, cancellation, GPU offload), health reporting.
3. CPU fallback: if no accelerated backend is available/compatible, the CPU path is selected and that decision is logged with its reason.
4. Mock backends (`MockBackend`, `FailingBackend`) in the crate's test support — used by all later phases.
5. Optional features: `cuda`, `vulkan` features exist as Cargo features on the adapter crate from the start, off by default, even though their implementations land in Phase 10.

**Tests:** registration, duplicate registration, selection with mocks, rejection of incompatible backends, failure recovery, CPU fallback with zero GPU backends registered.

**Gate:** engine initialises and selects a CPU path on a machine with no GPU backend. No real model is loaded in this phase.

## Phase 4 — First Real GGUF Inference

**Goal:** load a real GGUF model, generate real output, unload. Mock backends do not satisfy this phase.

**Tasks (spike first):**
1. **Spike (≤ 1 day of effort, timeboxed):** add `llama-cpp-2` (pinned exact version) to a scratch binary or the adapter crate; CPU-only features; build; check RAM/time. If it fails, stop and report — do not push through by adding unrelated work.
2. Check host memory before the build (this VM: 7.7 GiB — build with limited parallelism if needed).
3. `crates/falcon-backends/src/llama_cpp/`: adapter implementing `InferenceBackend` over `llama-cpp-2`; llama types never escape this module. Model load, context init, prompt, token generation, basic sampling, unload.
4. `crates/falcon-inference`: `engine.rs` (owns backend + loaded model handle), `request.rs` (GenerationRequest + validation), `generation.rs`, `sampling.rs` (parameter mapping to llama.cpp sampler), `context.rs`.
5. CLI (only now): `falcon run --model <path> --prompt <text>` (one-shot generation; add streaming/cancellation in Phase 6).
6. Capture baseline metrics: load time, prompt-processing speed, tokens/s, RAM, CPU — write them to `benchmarks/phase4-baseline.md` (measured, not estimated).

**Model:** user-supplied local GGUF path. Small model for the first run (proposal: ~1B Q4_K_M). No automatic downloads.

**Tests:** valid load, invalid file, missing file, bad context config, prompt execution, token generation, unload, backend failure propagation (each as an integration test with a real small model, plus unit tests with mocks).

**Gate:** real model → real prompt → real generated text → clean unload, on a CPU-only machine.

## Phase 5 — Model Management System

**Goal:** reliable model lifecycle + registry.

**Tasks:**
1. `crates/falcon-models`: `manager.rs` (state machine — see `ARCHITECTURE.md` §5.4), `loader.rs` (delegates to backend), `registry.rs` (discover + register local models; storage format decided here — proposal: a TOML/JSON registry file under the FALCON data dir; **do not** store model weights in the registry), `metadata.rs` (from GGUF header via `gguf-rs-lib`: path, name, format, size, architecture, quantization, context length — only what the file reliably provides), `formats.rs` (format identification: GGUF now, extension point later), `gguf.rs` (metadata parsing wrapper).
2. CLI: `falcon models list`, `falcon models inspect <model>`, `falcon models load <model>`, `falcon models unload <model>`.
3. Decide model-directory default (D-05 open item).

**Tests:** lifecycle transitions (incl. all invalid transitions rejected), duplicate registration, invalid file, load failure leaves registry consistent, unload of Running model refused.

**Gate:** discover, inspect, load, and unload a real local GGUF model through FALCON.

## Phase 6 — Inference Control and Token Generation

**Goal:** one loaded model, many differently-configured requests, no reloads.

**Tasks:**
1. Full `GenerationRequest`: temperature, top-k, top-p, repetition penalty, stop sequences, max tokens, context limit, timeout, cancellation token.
2. `streaming.rs` (token channel), `cancellation.rs` (cooperative token, checked between tokens).
3. Sampling validation in `falcon-inference` (ranges, contradictions) before the backend sees the request.
4. Chat-completion preparation: conversation input + model chat template via the backend (llama.cpp applies the template — FALCON does not invent templates).
5. Context-overflow handling: defined behaviour (error, not silent truncation — unless the backend's truncation is explicitly requested).

**Tests:** parameter validation, stop sequences, max-token limit, cancellation mid-generation, streaming order/completeness, context overflow, two sequential requests with different configs on one loaded model.

**Gate:** same loaded model serves multiple requests with different configs without reload.

## Phase 7 — Intelligent Memory Management

**Goal:** resource-aware loading; never destabilise the host.

**Tasks:**
1. `crates/falcon-memory`: `manager.rs`, `estimator.rs` (file size + arch + quantization + context + KV cache + batch + offload + backend overhead; every estimate labelled as an estimate, with its inputs recorded), `reservations.rs` (snapshot → estimate → budget + headroom check → reserve → release), `ram.rs`, `vram.rs`, `eviction.rs` (policies: manual, inactive, LRU, memory-pressure; never evict a Running model).
2. Configurable RAM/VRAM budgets + OS headroom (proposal: max(1 GiB, 10% total RAM), configurable).
3. Wire reservations into model load (Phase 5) and scheduling (Phase 8).

**Tests:** estimation sanity, reserve/release, budget enforcement, insufficient memory refuses/defer load, concurrent reservations don't over-commit, pressure eviction spares Running models.

**Gate:** a load that cannot fit the configured budget is rejected or deferred — with a clear reason — instead of OOMing the machine.

## Phase 8 — Scheduler and Borrow & Return

**Goal:** coordinate multiple workloads without violating resource ownership.

**Tasks:**
1. `crates/falcon-scheduler`: `scheduler.rs`, `queue.rs` (FIFO + priority), `priority.rs`, `workload.rs` (states: Queued → Running → Completed / Failed / Cancelled), `borrow_return.rs` (resource leases: owner, resources, lifecycle, expiry/completion, safe release).
2. Policy: sequential per model initially; respect each backend's real concurrency; no parallel inference until a backend proves it safe.
3. Return procedure: release reservations → update accounting → notify scheduler → admit waiting workloads → restore model availability.
4. Starvation prevention (aging / priority floor — simplest mechanism that works, documented).

**Tests (simulated workloads + mock backends):** multiple requests, memory contention, priority handling, lease acquire/release, cancellation, failed allocation, starvation, safe unload under contention.

**Gate:** simulated workloads coordinate correctly with no lease violation and no unload of a Running model. Real multi-model execution only when hardware + backend permit it.

## Phase 9 — Local API

**Goal:** an external app can submit a request and get real model output.

**Tasks:**
1. Decide D-06 (admin-endpoint auth) before writing routes.
2. `crates/falcon-api`: `server.rs` (axum, bind `127.0.0.1` by default), `routes.rs`, `handlers.rs`, `streaming.rs` (SSE; disconnect ⇒ cancel generation).
3. Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /models/load`, `POST /models/unload`, `GET /hardware`, `GET /runtime`, `GET /metrics`.
4. Threading: HTTP on Tokio; inference via the scheduler on blocking threads; HTTP never blocks on generation.
5. Input validation, error mapping to HTTP status + JSON error body, no internal paths leaked in errors.

**Tests:** endpoint behaviour, invalid requests, model selection, generation, streaming, cancellation on disconnect, concurrent clients, clean shutdown.

**Gate:** an external application (e.g. `curl`) submits a request and receives actual model-generated output.

## Phase 10 — GPU Acceleration

**Goal:** use a compatible GPU when one exists; CPU-only machines unaffected.

**Tasks:**
1. Validate GPU discovery (Phase 2 data) against real hardware.
2. Enable `vulkan` feature on the llama.cpp adapter; test on the Intel UHD 620 target. Evaluate CUDA only if an NVIDIA machine is available (not the target).
3. Partial offload (`n_gpu_layers` / equivalent) exposed through `ModelSpec`; selection weighs VRAM, compute, context/KV needs, workload size — small workloads may stay on CPU.
4. GPU memory reporting wired into `falcon-memory` (backend-reported; qualified, not exact).
5. CPU fallback: GPU init failure ⇒ logged reason ⇒ CPU path, model state preserved, runtime survives.

**Tests:** no GPU, GPU present but unsupported, backend init failure, insufficient VRAM, fallback, partial offload.

**Gate:** CPU-only machine fully functional; GPU machine runs real inference on an implemented acceleration backend. No GPU claim without a real run.

## Phase 11 — Telemetry and Performance Optimisation

**Goal:** measured performance, with FALCON overhead separated from backend time.

**Tasks:**
1. `crates/falcon-telemetry`: `metrics.rs` (load time, prompt speed, tok/s, token latency, RAM/VRAM, CPU/GPU use, queue time, backend selection, errors, state changes), `performance.rs`, `diagnostics.rs`. Lightweight, configurable; off the generation hot path.
2. Benchmarks under `benchmarks/` (criterion, Phase 11): model load, prompt processing, generation, memory, backend init, model switching, concurrent workloads, scheduling. Fixed model/prompt/context for comparability.
3. Optimisation loop per change: baseline → profile → hypothesis → one change → re-run → keep only on justified improvement. Suspects: copies in the generation loop, allocations, lock contention, thread oversubscription, backend init overhead, redundant conversion, excessive logging.
4. Produce `docs/PERFORMANCE.md` with measured results on the target ThinkPad.

**Gate:** performance report with measured results; FALCON overhead distinguished from backend execution.

## Phase 12 — Stability, Reliability, Distribution

**Goal:** regular use without leaks, invalid states, or unexplained crashes.

**Tasks:**
1. Failure testing: unexpected model failure, interrupted inference, repeated load/unload cycles, long sessions, memory pressure, backend failure recovery, API shutdown.
2. Resource-cleanup audit; dependency security/maintenance review (`cargo audit`/`cargo deny`).
3. Diagnostics improvement; installation/usage/troubleshooting docs (`docs/` + root `README.md`).
4. Distribution: release builds (`cargo build --release`), Linux install instructions, runtime/model/backend config docs. GPU deps stay optional.

**Gate:** repeated inference + lifecycle operations complete without leaks, invalid states, or unexplained crashes.

---

## After Phase 12 — Future work (not scheduled)

Advanced model formats, vision, audio, multimodal execution, agent integration, continuous batching, prefix caching, KV-cache optimisation, speculative decoding, dynamic batching. Each needs its own plan and a real use case + backend capability before it starts. None of it is in Phases 1–12.
