# FALCON.rs - ARCHITECTURE

**Status:** Phase 0 proposal - for architectural review. Not yet implemented.
**Date:** 2026-12-02

---

## 1. What FALCON is (and is not)

FALCON is a local AI inference **orchestrator** and runtime, not a new transformer kernel library and not a GUI for llama.cpp / Ollama.

It owns: hardware discovery, backend selection, model lifecycle, inference orchestration, memory accounting, workload scheduling, API exposure, performance monitoring.

It does **not** own: the mathematics of inference. That lives in the backend (first: llama.cpp via `llama-cpp-2`). Swapping or adding a backend without a rewrite is the point of the boundaries below.

Genesis is a separate project. FALCON must run without it. Future integration is through the local API or a stable internal interface, never a shared crate dependency in either direction.

## 2. Target hardware (and what we can actually test here)

| | Plan target | This VM (audit host) |
|---|---|---|
| CPU | Intel Core i5-8350U | AMD EPYC 9D25, 4 vCPUs |
| GPU | Intel UHD 620 (integrated, shared memory) | None |
| RAM | 16 GB DDR4 | 7.7 GiB |
| OS | Linux x86_64 | Linux x86_64 (kernel 7.0.0-44-generic) |
| NVIDIA GPU | None | None |

Consequences:

- All target-hardware acceptance criteria (Phases 2, 4, 10, 11) must be re-verified on the real ThinkPad or equivalent. This VM validates logic, CPU fallback, and API behaviour - not target performance.
- Never hardcode CPU features, core counts, or memory sizes. Detect at runtime, every run.
- For integrated GPUs, dedicated VRAM and shared system memory are different numbers. Report them separately; never report shared RAM as VRAM.
- The CPU backend must always work standalone. GPU acceleration is optional at build time and at runtime.

## 3. Workspace layout - proposed, phased

The plan's full diagram lists 10 crates plus a tokenizer crate. Creating all of them in Phase 1 would produce empty shells and violate the plan's own rule ("create crates only when they have real responsibilities").

**Phase 1 crates:**

```text
falcon/
├── Cargo.toml            # [workspace], workspace deps, resolver = "2"
├── Cargo.lock
├── README.md
├── LICENSE               # to be chosen at Phase 1; MIT OR Apache-2.0 is the ecosystem default
├── crates/
│   └── falcon-core/      # errors, config, lifecycle, events, logging setup
├── apps/
│   └── falcon-cli/       # --version, --help, doctor
├── tests/                # integration tests appear from Phase 2 onward
└── docs/                 # this directory (Phase 0 deliverables live here)
```

**Crates added when their phase starts (not before):**

| Crate | Added in | Owns |
|---|---|---|
| `falcon-hardware` | Phase 2 | CPU / memory / GPU discovery, `HardwareProfile` |
| `falcon-backends` | Phase 3 | Backend trait, registry, selector, CPU + llama.cpp adapters |
| `falcon-inference` | Phase 4 | Engine, generation requests, sampling params, streaming, cancellation |
| `falcon-models` | Phase 5 | GGUF metadata, registry, lifecycle state machine |
| `falcon-memory` | Phase 7 | Estimation, reservations, budgets, eviction policy |
| `falcon-scheduler` | Phase 8 | Queues, priorities, leases (Borrow & Return lives here initially) |
| `falcon-api` | Phase 9 | axum server, routes, streaming, shutdown |
| `falcon-telemetry` | Phase 11 | Metrics, benchmarks, diagnostics (lightweight counters from Phase 4 onward, formalised here) |

**Deferred for now:**

- `falcon-tokenizer` - do not create. Tokenization is delegated to the backend (llama.cpp owns the model-specific tokenizer). Revisit only if a second backend needs a shared tokenizer abstraction.
- Separate Borrow & Return crate - stays inside scheduler + memory until the code justifies a split.
- `falcon-models` before Phase 5 - model loading in Phase 4 goes through the backend adapter directly; the registry/state machine is Phase 5 work, not Phase 4 work.

### Dependency direction (must stay acyclic)

```text
apps/falcon-cli, falcon-api
        │  (depend on)
        v
falcon-inference ──> falcon-backends ──> falcon-hardware
        │                 │                    │
        v                 v                    v
falcon-models ──> falcon-memory      falcon-core (errors, config)
        │                 │
        v                 v
falcon-scheduler ──> falcon-telemetry (metrics only, no control)
```

Rules:

- `falcon-core` depends on nothing else in the workspace.
- No crate depends on `falcon-api` or on the CLI.
- Telemetry never controls execution; it only observes.
- The core runtime assembles components; components do not initialise unrelated subsystems.

## 4. Logical architecture

```text
                    APPLICATIONS
                         |
              +----------+----------+
              |                     |
           CLI APP               LOCAL API
              |                     |
              +----------+----------+
                         |
                    FALCON CORE
                         |
           +-------------+-------------+
           |             |             |
           v             v             v
       HARDWARE       MODEL          TELEMETRY
       DETECTION     MANAGER
           |             |
           v             v
        BACKEND       MEMORY
        MANAGER      MANAGER
           |             |
           +------+------+
                  |
                  v
               SCHEDULER
                  |
                  v
             INFERENCE
               ENGINE
                  |
          +-------+-------+
          |       |       |
          v       v       v
         CPU     CUDA   VULKAN
       BACKEND  BACKEND BACKEND
          |       |       |
          +-------+-------+
                  |
                  v
              MODEL OUTPUT
```

(As in the plan. The diagram is a logical view; the crate view above is the physical view. The two must not be confused: e.g. "CPU backend" and "llama.cpp adapter" are the same adapter in Phase 4 - llama.cpp *is* the CPU execution path initially, with GPU offload as a build-time option inside that adapter.)

## 5. Key interfaces (design sketches, not code)

These are the contracts that must be settled before Phase 3. They are written here so review can challenge them; exact signatures are finalised in Phase 3.

### 5.1 Hardware profile

```rust
pub struct HardwareProfile {
    pub cpu: CpuCapabilities,       // vendor, brand, logical/physical cores, features
    pub memory: MemoryCapabilities, // total / available / used RAM, swap, pressure
    pub gpus: Vec<GpuCapabilities>, // vendor, name, dedicated vs shared memory, APIs
}

pub struct CpuCapabilities {
    pub vendor: String,
    pub brand: String,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub features: CpuFeatures,      // avx, avx2, fma, avx512_*, ...
}

pub struct GpuCapabilities {
    pub vendor: GpuVendor,          // Intel | Nvidia | Amd | Unknown
    pub name: String,
    pub dedicated_memory_bytes: Option<u64>, // None for integrated/shared
    pub shared_memory_bytes: Option<u64>,
    pub apis: Vec<AccelApi>,        // Vulkan, Cuda, ...
}
```

Detection must not initialise any inference backend. GPU enumeration failure is a degraded result (empty list + diagnostic), never a startup crash.

### 5.2 Backend trait (the critical boundary)

Requirements: object-safe, `Send + Sync`, no backend-specific types in the signature, fallible operations returning `FalconError`, explicit lifecycle.

```rust
// Finalised in Phase 3 (see TECHNICAL_DECISIONS.md, D-02).
pub trait InferenceBackend: Send + Sync {
    fn id(&self) -> BackendId;
    fn kind(&self) -> BackendKind;
    fn capabilities(&self) -> BackendCapabilities;
    fn health(&self) -> BackendHealth;
    fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle, FalconError>;
    fn unload_model(&mut self, handle: ModelHandle) -> Result<(), FalconError>;
    fn generate(&mut self, handle: ModelHandle, req: &GenerationRequest)
        -> Result<GenerationStream, FalconError>;
    fn apply_chat_template(&mut self, handle: ModelHandle, messages: &[ChatMessage])
        -> Result<String, FalconError>;
    fn memory_usage(&self) -> BackendMemoryReport;
    fn shutdown(&mut self) -> Result<(), FalconError>;
}
```

Notes:

- `generate` returns a stream / channel, not a single string, so cancellation and streaming are first-class (Phase 6) rather than bolted on.
- Backends report memory; FALCON does not pretend to measure inside them.
- The llama.cpp adapter is the only place that may name `llama-cpp-2` types. Everything above it speaks `ModelSpec`, `GenerationRequest`, `GenerationStream`.

### 5.3 Generation request

```rust
pub struct GenerationRequest {
    pub prompt: String,              // empty when chat_messages is used
    pub chat_messages: Vec<ChatMessage>, // rendered by the backend via the model's own template
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub stop_sequences: Vec<String>,
    pub context_limit: Option<u32>,
    pub timeout: Option<Duration>,   // wall-clock limit; expiry cancels the generation
    pub cancellation: Option<CancellationToken>, // shared flag, checked between tokens
}
```

Validation (ranges, empty prompt, context overflow) happens in `falcon-inference` before the backend sees the request, so every backend gets the same guarantees.

### 5.4 Model lifecycle

Explicit states, explicit transitions:

```text
Discovered → Registered → Loading → Loaded → Running → Unloading → Unloaded
                                  ↘ Failed (from Loading / Running)
Loaded → Unloading is allowed; Running → Unloading is not.
```

Rules: no unloading a Running model; no generation against a non-Loaded model; a Failed model keeps its error and can be retried only via an explicit load. The state machine lives in `falcon-models` (Phase 5); Phase 4 loads/unloads directly through the backend and reports success/failure only.

### 5.5 Memory reservations

```rust
// Sketch - Phase 7.
pub struct Reservation { pub id: ReservationId, pub bytes_ram: u64, pub bytes_vram: u64, /* owner, expiry */ }
```

Flow: snapshot → estimate (labelled as estimate) → check budget + OS headroom → reserve → execute → release on completion/failure/cancellation. Reservations are accounting records; they do not pin memory in the OS or in llama.cpp.

## 6. Execution and concurrency model

Decision D-01 (for review): **synchronous inference on dedicated worker threads; async only at the API boundary.**

- llama.cpp generation is blocking. Wrapping it in `async` does not make it non-blocking; it only moves the block onto a Tokio worker and risks starving the HTTP server.
- Therefore: the API (`axum`/`tokio`, Phase 9) receives requests, hands them to the scheduler, and the scheduler runs generation on a bounded blocking-thread pool (`tokio::task::spawn_blocking`, decided in Phase 9).
- Cancellation is cooperative: a cancellation token is checked between tokens, never by killing a thread mid-kernel.
- Scheduler policy (Phase 8, D-11): strictly sequential per loaded model (one generation at a time). Parallel inference is not a Phase 8 goal; the scheduler coordinates *queueing and resources*, and respects each backend's actual concurrency guarantees (an unreported backend is treated as sequential).

## 7. Configuration

- Format: TOML (human-editable, `serde`-friendly). Location: default `~/.config/falcon/config.toml` with `--config` override and environment-variable overrides for the API bind address/port only. Exact keys are defined in Phase 1; the config must never contain secrets.
- Defaults must allow a useful run with no config file at all: CPU backend, localhost API, conservative RAM budget (see §8).
- Invalid config is a startup error with a precise message (file, key, reason), not a silent fallback to defaults.

## 8. Memory and safety invariants

1. Never treat all available RAM as FALCON's. Keep OS headroom (concrete number set in Phase 7; proposal: max(1 GiB, 10% of total RAM), configurable).
2. Never unload a model that is executing. Never release a lease another workload owns.
3. Never report shared GPU memory as dedicated VRAM.
4. No `panic!` as error handling in library code. Structured errors (`thiserror`) in libraries; contextual errors at the application boundary.
5. No global mutable state. State lives in the runtime struct, passed explicitly.
6. Native code can still crash the process (a segfault inside llama.cpp is not catchable in Rust). Mitigation is process-level: validate inputs before FFI, keep the FFI surface minimal, and (Phase 12) consider isolating the backend in a worker process - explicitly *not* a Phase 1-4 goal.

## 9. API (Phase 9, implemented)

Minimum surface, OpenAI-compatible where it costs nothing:

```text
GET  /health
GET  /v1/models
POST /v1/completions
POST /v1/chat/completions
POST /models/load
POST /models/unload
GET  /hardware
GET  /runtime
GET  /metrics
```

- Bind `127.0.0.1` by default. External binding requires explicit config.
- Streaming via SSE; client disconnect cancels the generation (cooperatively, through the Phase 6 token).
- Admin endpoints (`/models/load`, `/models/unload`) need a bearer token (D-06): `api.admin_token` in the config, or a token generated at startup and printed once to stderr.
- HTTP runs on Tokio; generation runs on blocking threads through the scheduler (one generation per model, D-11), so a slow generation never blocks HTTP handling. See `docs/PHASE_9_REPORT.md`.

## 10. GPU acceleration (Phase 10, implemented, not verified on GPU)

- One adapter, two paths: the llama.cpp adapter is the CPU
  path by default and the Vulkan path when built with the
  `vulkan` feature (`GGML_VULKAN=ON`). `kind()` stays `Cpu`;
  offload is a capability, not a second backend (D-12).
- Layer counts flow as `gpu_layers` through `ModelSpec`,
  the config (`[gpu] default_layers`), the CLI
  (`--gpu-layers`), and the API load request. `None` means
  CPU, `Some(0)` forces CPU. A request the build cannot
  honour falls back to CPU with a warning, never an error.
- Offload only moves weights out of RAM when the GPU has
  known dedicated VRAM. On a shared-memory GPU the weights
  stay in system RAM and VRAM stays `None`; the layer count
  for that math comes from the GGUF header
  (`{arch}.block_count`).
- Hardware detection reports the bound kernel driver and
  whether the Vulkan loader is present. Loader presence is
  not proof of a usable GPU.
- No GPU inference has run: the build VM has no GPU. The
  ThinkPad runbook is `docs/GPU_VERIFICATION.md`, and the
  Phase 10 gate closes only when it runs there.

## 11. Telemetry and performance (Phase 11, implemented)

`falcon-telemetry` holds the measurement side: `Metrics` (in-memory
counters and timing stats), `Diagnostics` (uptime, RSS, bounded
32-entry ring buffers for recent errors and backend selections),
and `GenerationTiming` (the measured split of one generation).
Recording is off the generation hot path: atomics for counts, one
short lock per generation or load, never per token. `[telemetry]
enabled = false` records nothing at all. Nothing is persisted
and nothing leaves the machine: the snapshot is served on `GET
/metrics`, and benchmark results are files under `benchmarks/`
plus `docs/PERFORMANCE.md`.

The overhead split is measured, not estimated. The drain loop
times each blocking wait on the backend's channel: while the
drain waits, the backend is working. The rest of the drain
(string appends, stop checks, channel handling) is FALCON's own
work. The backend's own numbers come from llama.cpp's perf
counters (`LlamaContext::timings`), reported through the stream
as `GenerationEvent::BackendTimings` and carried on
`GeneratedText` / `StreamOutcome`. Both drains (engine and API
SSE) measure the same split. Measured on this VM, FALCON's own
work is about 0.01% of a generation; see `docs/PERFORMANCE.md`
for the numbers.

One optimisation came out of the profiling (D-13): the llama.cpp
context is created once per loaded model and reused across
generations, with the KV cache cleared and the perf counters
reset at the start of each generation. The context lives in the
same `LoadedModel` struct as the model, declared first so it
always drops before the model, and is a `LlamaContext<'static>`
built with an `unsafe` transmute. That is the only `unsafe`
block in FALCON's own code. A real-model test proves the reuse
is safe: a second generation on the same load produces exactly
the text a fresh load produces for the same prompt.

Criterion benches under `benchmarks/` (fixed model, prompt,
context) cover model load, prompt processing, generation,
memory, backend init, model switching, concurrent workloads,
and scheduling, in debug and release. The benches are the
baseline for the optimisation loop: one change at a time,
measured before and after, reverted if it does not help.

## 12. Stability, reliability, distribution (Phase 12, implemented)

Phase 12 adds no new crate. It wires up a mechanism that
existed only in tests, hardens shutdown, and makes the
long-session behaviour measurable:

- **Lease reaping on the real path.** The scheduler could
  already reap expired leases, but nothing in production called
  it: a lease whose generation never returned it would sit held
  forever. `Runtime::admit_workload` now reaps expired leases
  before deciding, and `Runtime::reap_expired_leases` exposes
  the same call for shutdown and diagnostics. A reaped lease
  frees its reservation and fails its workload with
  "lease expired".
- **Shutdown cancels running generations.** `serve_listener`
  waits for the shutdown signal, cancels every running
  workload's token, reaps expired leases, and only then lets
  axum stop accepting connections. A stuck generation cannot
  hold its lease and the shutdown forever. Cancelling alone
  frees nothing: the generation task still returns its lease
  through `complete_lease` on every path out, so the
  reservation accounting cannot drift.
- **Diagnostics cover file descriptors.** `Diagnostics` already
  reported RSS; it now also counts open file descriptors from
  `/proc/self/fd`, exposed on `GET /metrics` as `open_fds` and
  printed by `falcon doctor` next to the RSS. Both are live
  gauges for the soak test, not estimates.
- **Distribution.** Release profile is `lto = "thin"`,
  `codegen-units = 1`, `debug = false` (root `Cargo.toml`). The
  llama.cpp build sets `GGML_NATIVE` off unless the Rust build
  uses `target-cpu=native`, so a binary built on this VM does
  not carry instructions the ThinkPad lacks; llama.cpp dispatches
  on the CPU features it finds at runtime. Install, config, and
  troubleshooting docs live in `docs/INSTALL.md`,
  `docs/CONFIGURATION.md`, and `docs/TROUBLESHOOTING.md`.

## 13. Not in the architecture yet

Vision, audio, multimodal execution, continuous batching, prefix caching, speculative decoding, and agent integration (Part VI of the plan) are explicitly post-core. No crate, trait, or config key is created for them now. The backend trait and scheduler are the extension points they will use later; that is enough for now.
