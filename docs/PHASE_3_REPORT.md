# Phase 3 Report - Backend Abstraction and Selection

**Date:** 2026-12-02
**Author:** FALCON.rs contributors
**Status:** Complete (on this VM; target-ThinkPad verification still open)

## What was built

New crate `crates/falcon-backends` (v0.1.0), wired into the workspace and the CLI:

- `src/types.rs` - shared plain types: `BackendId`, `BackendKind` (Cpu/Cuda/Vulkan), `ModelFormat` (GGUF for now), `ModelSpec`, `ModelHandle`, `GenerationRequest`, `GenerationEvent` / `GenerationStream` (a channel, not a future - the trait stays sync per D-01), `BackendCapabilities`, `BackendHealth`, `BackendMemoryReport`, `ModelRequirements`, `WorkloadKind`.
- `src/traits.rs` - `InferenceBackend: Send + Sync`, object-safe: `id / kind / capabilities / health / load_model / unload_model / generate / memory_usage / shutdown`. No backend-specific types cross it.
- `src/registry.rs` - `BackendRegistry`: register (duplicate id is an error), unregister, `get_mut`, list. Registration order is kept.
- `src/selector.rs` - `select()`: hard filters first (health usable, format supported, context within max, model fits in available memory, `gpu_layers: Some(0)` forces CPU), then a score (GPU layers asked for, streaming for interactive work, concurrency for batch, memory headroom, degraded penalty). A GPU backend is never picked just because a GPU exists. `gpu_layers` is a preference, not a hard requirement: a CPU backend runs a model that asked for GPU layers with 0 layers offloaded, and scores lower for it.
- `src/mock.rs` - `MockBackend` (CPU stand-in with fixed-token generation over a channel, plus a GPU variant for selector tests) and `FailingBackend` (always unavailable). `default_registry()` returns a registry with only the CPU path.
- Cargo features `cuda` and `vulkan` exist on the crate from now, off by default, with no code behind them yet (Phase 10).

CLI: `falcon backends` lists registered backends with health and capabilities; `falcon backends select --context N [--size-mib N] [--gpu-layers N]` runs the selector against detected hardware and prints the pick, score and reason. The list output says plainly that the CPU path is a stand-in until the llama.cpp adapter lands in Phase 4. `doctor` status updated to Phase 3.

## Decisions settled in this phase (D-02)

- Streaming type: `std::sync::mpsc` channel (`GenerationStream` wraps the receiver). No async in the trait.
- `load_model` fails with the shared `FalconError`, not a typed backend error.
- GPU offload in `ModelSpec` is a layer count (`gpu_layers: Option<u32>`); `None` means the backend decides, `Some(0)` forces CPU-only.

## Corrections found during implementation

Two, both in the selector, both caught by tests:

1. The first hard filter rejected a CPU backend whenever a model asked for GPU layers (`Some(_) + no offload => reject`). That made a CPU-only machine fail a model that asked for layers, instead of running it CPU-only. Fixed: `gpu_layers` is a preference; only `Some(0)` is a hard CPU-only constraint.
2. The reason logic checked "only compatible" before "CPU fallback", so a CPU win over a rejected GPU backend was reported as `OnlyCompatible`. Fixed: fallback takes precedence, so the reason always says why the GPU path lost.

## Tests

17 new tests (54 total in the workspace):

- Registry: registration, duplicate registration, unregister, `get_mut`.
- Selector: CPU selected with zero GPU backends; GPU wins when the model wants layers; CPU-only model never picks a healthy GPU backend; unhealthy GPU falls back to CPU with the reason naming it; failing backend never selected; context too large / model too big / empty registry all fail with the cause named.
- Mock: load/generate/unload round trip (fixed tokens, capped by `max_tokens`), missing file fails, unknown handle fails, failing backend fails everything, default registry has only the CPU path.

## Verification (this VM, 2026-12-02)

```text
cargo fmt --all -- --check   # pass
cargo check --workspace      # pass, no warnings
cargo test --workspace       # 54 tests, 0 failed

falcon backends
# cpu, Healthy, gguf, max ctx 8192, streaming yes, gpu offload no

falcon backends select --context 4096 --size-mib 512
# selected backend: cpu, score 60, reason OnlyCompatible

falcon backends select --context 100000
# error: no backend can run this model; rejected: cpu: context 100000 exceeds max 8192

falcon backends select --context 4096 --size-mib 1024
# error: model does not fit in available memory (VM had ~876 MiB available at the time)
```

## Gate

Engine initialises and selects a CPU path on a machine with no GPU backend: **pass**. No real model is loaded in this phase (by design).

## Not done / open

- Real backend: the llama.cpp adapter is Phase 4, gated by the spike.
- `falcon backends` on the ThinkPad will show the same CPU-only registry until a GPU backend exists; the GPU selection paths are covered only by mock tests here.
- D-02 is now decided; the remaining open item from the plan is the model-directory default (Phase 5).
