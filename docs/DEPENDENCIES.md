# FALCON.rs - DEPENDENCIES

**Status:** Phase 0 evaluation. Versions are those found in live web search on 2026-12-02, with sources. Where no version was returned by search, the table says so - do not treat a missing version as a verified one. Exact versions are pinned in `Cargo.lock` when each dependency is first added.

**Rule for every phase:** verify the crate exists on crates.io, read its current API/docs, and check its MSRV before adding it. Do not add a dependency from memory.

---

## 1. Inference (the decision that matters most)

| Crate / project | What it does | Verdict | Evidence (2026-12-02 search) |
|---|---|---|---|
| **`llama-cpp-2`** (`utilityai/llama-cpp-rs`, with `llama-cpp-sys-2`) | Low-level Rust bindings to llama.cpp, close to the raw C API. GGUF, all quantizations, Metal/CUDA/Vulkan via Cargo features. | **Adopt as the Phase 4 candidate - verify with a spike before committing.** | v0.1.161, published 2026-11-03; last commit 2026-11-19; ~976k downloads / 90d; ~679 stars; MIT OR Apache-2.0. Described in multiple 2026 surveys as "the maintained llama.cpp binding, and the most-used LLM crate in Rust by a wide margin". Weekly release cadence. |
| `llama_cpp` (edgenai) | Older high-level safe bindings. | **Do not use.** Archived / dormant. Confusingly similar name - this is the crate people find first by mistake. | Listed as "Archived: dormant", v0.3.2, last commit 2024-04. |
| `llm` (rustformers) | Former pure-Rust GGUF inference ecosystem. | **Do not use.** Archived mid-2024, no GGUF support on main. | Repository archival notice; surveys recommend mistral.rs / llama-cpp-2 instead. |
| Candle (`candle-core`, `candle-transformers`) | Hugging Face pure-Rust ML framework; GGUF loading, Llama/Qwen/Gemma/Mistral models. | **Fallback / second-backend candidate only.** Not the first backend. | v0.8.1 in search results; mature and maintained. CPU throughput is reported at roughly 60-70% of llama.cpp for Q4_K_M in one 2025 analysis - treat as indicative, not measured here. The cost of Candle-first is re-implementing model coverage llama.cpp already has. |
| mistral.rs | Pure-Rust engine on Candle: GGUF/GPTQ/AWQ, PagedAttention, prefix caching, OpenAI-compatible server, broad vision coverage. | **Do not adopt as first backend.** Re-evaluate if a pure-Rust second backend is ever wanted. | Broadest vision-model coverage in Rust; but it is a whole engine, not a backend adapter - adopting it would make FALCON a wrapper around mistral.rs, contradicting the orchestration identity. |
| Frink (`frink-inference`) | New pure-Rust GGUF engine. | **Watch only.** Too new / narrow (CPU trails llama.cpp, CUDA behind) to bet Phase 4 on. | Author's own comparison: Metal strongest, CPU trails llama.cpp. |

### llama.cpp integration - what the spike must prove (Phase 4, before any other Phase 4 work)

1. `llama-cpp-2` builds on this Linux x86_64 host with only the CPU features enabled (no CUDA/Vulkan SDK present).
2. Build time and memory are acceptable on a constrained machine (this VM has 7.7 GiB RAM; the target has 16 GiB).
3. A small GGUF model (user-supplied path; e.g. a ~1B Q4_K_M, exact model chosen at spike time) loads, generates, and unloads, and the process exits cleanly.
4. The pinned `llama-cpp-2` version's API matches the code we write - the crate tracks upstream llama.cpp closely and has no semver stability guarantee (0.1.x), so **pin the exact version** and expect API churn on upgrade.
5. Native build requirements: C++ toolchain + CMake. `gcc`/`g++` 13 and `cmake` are present in this VM; `ninja`/`clang` are not. The `llama-cpp-sys-2` build must be checked for whether it needs either.

**If the spike fails**, the fallback order is: (a) fix the build environment (toolchain/CMake/Vulkan headers) and retry once; (b) evaluate Candle/mistral.rs as the first backend and bring that decision back for review - do not silently swap engines.

### GPU backends (Phase 10, not Phase 4)

| Backend | CMake flag (llama.cpp) | Relevance to target |
|---|---|---|
| CPU (default) | - | The only backend guaranteed on the target. Always works. |
| CUDA | `-DGGML_CUDA=ON` | Irrelevant to the target (no NVIDIA GPU). Needs the CUDA toolkit (`nvcc`), not just a driver. Optional feature only. |
| Vulkan | `-DGGML_VULKAN=ON` | **Plausible GPU path for Intel UHD 620.** Cross-vendor, needs only a working Mesa/vendor driver + Vulkan headers. Usually slower than a vendor-native backend. Must be proven by a real run. |
| SYCL / oneAPI | `-DGGML_SYCL=ON` | Intel-GPU alternative; heavier toolchain. Only if Vulkan proves unusable. |
| HIP / ROCm | `-DGGML_HIP=ON` | AMD only. Not relevant to the target. |

Portability warning from the llama.cpp build guides: a native CPU build may use instructions the target machine lacks - build on the target (or a matching container) for release binaries, or accept the performance cost of a portable build. Decide in Phase 12.

---

## 2. Hardware detection

| Crate | What it does | Verdict |
|---|---|---|
| **`sysinfo`** | Cross-platform system info: total/used/free RAM + swap, CPU count/usage, processes, disks. | **Adopt (Phase 2).** v0.39.6 (2026-07-09); MSRV 1.95; 264 releases. Caveats: values are delta-based - keep one `System` instance and call `refresh_*` before reading; CPU usage needs two measurements separated by `MINIMUM_CPU_UPDATE_INTERVAL`. Does **not** do CPUID feature flags or GPU/VRAM. |
| **`raw-cpuid`** | Direct CPUID parsing: vendor, brand string, feature flags (SSE/AVX/AVX2/FMA…), cache info. | **Adopt (Phase 2), behind a std fallback.** Primary feature check should be `std::is_x86_feature_detected!` (no dependency, always correct for the running CPU); `raw-cpuid` adds brand/cache detail. Verify exact version at `cargo add` time - search returned usage, not a version number. Since v0.0.9 the dependency is target-gated to `cfg(target_arch = "x86_64")` in `crates/falcon-hardware/Cargo.toml`, matching its only use in `cpu.rs`, so aarch64 builds do not compile it. |
| `std` (`is_x86_feature_detected!`, `std::thread::available_parallelism`) | Runtime CPU-feature detection, logical core count. | **Use as the baseline.** Zero-dependency, no MSRV concern on stable 1.100. |
| GPU discovery | No single Rust crate covers this well. | **Hand-roll thin detection in `falcon-hardware` (Phase 2):** parse `/sys/class/drm/` + PCI IDs on Linux, `lspci`-style data where available; Vulkan device enumeration later (Phase 10) via the backend, not the detector. Distinguish dedicated vs shared memory explicitly; report `None` when unknown rather than inventing a number. Do not depend on `nvidia-smi` (absent here, NVIDIA-only anyway). |

## 3. GGUF metadata (no inference)

| Crate | What it does | Verdict |
|---|---|---|
| **`gguf-rs-lib`** | Synchronous GGUF v3 header/metadata/tensor-descriptor reader/writer. | **Adopt for Phase 5 metadata only.** v0.3.2 (2026-10-06), MSRV 1.87. Limits, stated by the crate itself: GGUF v3 only, little-endian only, **does not execute models, quantize tensors, or provide inference**. Good fit: registry + estimation need metadata, not weights. |
| `gguf-rs` | GGUF v1/v2/v3 parser, zero-copy metadata, optional mmap. | **Alternative** if v1/v2 files must be supported. v0.1.8. Prefer `gguf-rs-lib` unless a real v1/v2 model forces the switch. |
| Hand-rolled GGUF header parser | ~100 lines for magic/version/KV parsing. | **Do not write first.** Use a crate; only hand-roll if both crates prove unsuitable, and then only the header/metadata subset. |

Note: GGUF metadata is **not** a substitute for backend-reported capability. Architecture/quantization/context length from metadata inform estimation and compatibility checks; the backend remains the authority on whether a model actually loads.

## 4. HTTP API (Phase 9 only)

| Crate | What it does | Verdict |
|---|---|---|
| **`axum`** | HTTP routing/handlers on Tokio + hyper + Tower. | **Adopt (Phase 9).** v0.8.9 (2026-04-14), MSRV 1.80. ~104M downloads in the last quarter per one survey; the pragmatic default. Still 0.x - expect breaking changes on minor upgrades; pin the version. SSE/WebSocket support is first-party. |
| **`tokio`** | Async runtime. | **Adopt (Phase 9), minimal features.** v1.54.x. Do not enable `full` blindly - enable only `rt-multi-thread`, `macros`, `net`, `sync`, `time`, `fs` as needed. Tokio must not leak into `falcon-core`/`falcon-backends` (see ARCHITECTURE.md §6). |
| `tower-http` | Middleware (compression, timeouts, tracing, CORS). | **Adopt with axum** (timeouts + request tracing; CORS only if a local UI ever needs it - default deny). |
| `serde` / `serde_json` | Serialization for API + config. | **Adopt (Phase 1).** Ubiquitous; no evaluation needed beyond pinning. |

## 5. Core / CLI / config / errors / logging (Phase 1)

| Crate | What it does | Verdict |
|---|---|---|
| **`clap`** (derive) | CLI parsing. | **Adopt (Phase 1).** Standard choice. |
| **`thiserror`** | Structured error enums. | **Adopt (Phase 1).** Libraries return `FalconError`; apps add context. |
| **`tracing`** (+ `tracing-subscriber`) | Structured logging/diagnostics. | **Adopt (Phase 1).** `log` is the lighter alternative; `tracing` wins because spans help later when generation, scheduling, and HTTP interleave. Keep log volume out of the generation hot path (Phase 11). |
| **`serde` + `toml`** | Config file parsing. | **Adopt (Phase 1).** TOML config, `serde`-derived structs. |
| `config` crate | Layered config (file/env/CLI). | **Do not adopt yet.** Hand-roll the small layering FALCON needs (defaults → file → CLI/env override) - the `config` crate is heavier than the problem at this size. Revisit if config grows past ~30 keys. |
| `anyhow` | Contextual errors for apps. | **Adopt for binaries only** (CLI/API mains). Libraries use `thiserror`, never `anyhow`. |

## 6. Concurrency, testing, benchmarks

| Crate | Verdict |
|---|---|
| `std::sync` (`Mutex`, `RwLock`, `mpsc`/`std::sync::mpsc`, atomics) | **Default.** Check std first before any concurrency crate (plan rule). |
| `tokio::sync` (watch/mpsc, `CancellationToken` via `tokio-util`) | Phase 8/9 only, for API↔scheduler signalling. `tokio-util`'s `CancellationToken` is the likely cancellation primitive - confirm at Phase 6. |
| `crossbeam-channel` | Only if a bounded multi-producer channel is measurably needed; std channels suffice initially. |
| `criterion` | **Adopted in Phase 11** for repeatable benchmarks: `benchmarks/` package, version 0.8.2, fixed model/prompt/context. Results in `docs/PERFORMANCE.md`. |
| `proptest` / `quickcheck` | Optional, Phase 7 (reservation accounting invariants) if time permits. Not required. |

## 7. Rejected / explicitly not adopted

- **`llama_cpp`, `llm`** - archived (see §1).
- **Writing transformer kernels from scratch** - out of scope; the plan forbids it and the ecosystem already provides the kernels.
- **Ollama / llama-server as a subprocess** - would make FALCON a wrapper, not an engine. The API may be OpenAI-compatible, but the process must be FALCON's own.
- **A GPU SDK as a hard build requirement** - the CPU-only build must never require CUDA/Vulkan. GPU features are Cargo features, off by default.
- **Heavyweight config / DI frameworks** - unjustified at this size.

## 8. Dependency hygiene rules

1. Workspace-level `[workspace.dependencies]` in the root `Cargo.toml`; member crates reference them by name only.
2. Pin inference-critical crates exactly (`llama-cpp-2`, `axum`) - both are 0.x and move fast.
3. `cargo audit` / `cargo deny` (or equivalent) from Phase 1; run before every phase report. Phase 12 ran `cargo audit` 0.23.0: no vulnerabilities, one yanked warning (`pin-project-lite` 0.2.18, transitive via tokio; the update was tried and reverted, see `docs/PHASE_12_REPORT.md`). Phase 12 also ran `cargo deny` 0.22.3 (bans/licenses/sources ok, policy in `deny.toml`); advisories under deny were not run, they are covered by the audit.
4. Every new dependency gets a one-line justification in the phase report that introduced it.
5. No dependency is added "for later". If a phase doesn't use it, it doesn't enter the tree in that phase.

## 9. Paths and OS random bytes (v0.0.9 decision: no new dependency)

Per-OS user paths and OS random bytes are hand-rolled in
`crates/falcon-core/src/paths.rs`, with no `dirs`,
`directories`, `getrandom` or `rand` dependency added.
Neither falcon-core nor falcon-api had a random-number
dependency to reuse (checked in their `Cargo.toml` files and
the workspace table in the v0.0.9 portability round), and
the surface needed is small enough that a dependency would
cost more than it saves on floor-tier build time:

- Paths are environment variables only: XDG bases on Linux,
  `APPDATA` / `LOCALAPPDATA` / `USERPROFILE` on Windows,
  `HOME` plus `Library/Application Support` on macOS. The
  layout rules, including the Linux byte-identical default
  and the Windows data-local/config-roaming split, are
  FALCON's own decisions and are pinned by fixture-env unit
  tests in `paths.rs`; a paths crate would still need those
  decisions made and tested here.
- Random bytes are one OS call per platform:
  `/dev/urandom` read-exact on Unix, `BCryptGenRandom` with
  `BCRYPT_USE_SYSTEM_PREFERRED_RNG` on Windows, linked
  against the system bcrypt library through a single
  `extern "system"` declaration. That is the documented
  system RNG entry point, the same source the `getrandom`
  crate wraps on Windows. There is deliberately no fallback
  to time, pid or a userspace PRNG: these bytes become admin
  tokens and API key secrets, so a platform with no wired
  source returns an error.

Revisit only if a platform appears where the OS source
needs real provider setup (for example a target without
`/dev/urandom` and without a one-call system RNG), or if
path resolution grows shell-folder queries beyond
environment variables (known-folder APIs, sandboxed
containers). At that point evaluate `getrandom` for bytes
and the platform known-folder API for paths, verify the
crate on crates.io and its MSRV first, and record the
change here.
