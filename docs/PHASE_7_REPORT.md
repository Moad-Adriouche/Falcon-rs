# Phase 7 Report - Intelligent Memory Management

**Date:** 2026-12-03
**Author:** FALCON.rs contributors
**Status:** Complete, verified with a real model 2026-12-03 (see Gate)

## What was built

### New crate: `falcon-memory`

- `estimator.rs`: pure estimation. RAM = weights (exact file size)
  + KV cache (context tokens x bytes per token, default 128 KiB)
  + compute scratch (batch tokens x 4 KiB) + backend overhead
  (64 MiB). Every estimate is labelled as an estimate and records
  its inputs. VRAM is estimated only when the caller supplies an
  offload fraction; without it, RAM keeps the full weights and
  VRAM is `None`, never a guess. A `gpu_layers` of `Some(0)` or
  `None` is CPU-only.
- `ram.rs`: `MemorySnapshot` (from a `HardwareProfile`) and
  `RamBudget`. Usable RAM is total minus OS headroom, capped by
  `max_ram_bytes` when set. The live `available` figure is recorded
  for diagnostics, not used as the budget.
- `vram.rs`: `VramBudget`, built only when the total VRAM is
  known. No GPU means a zero budget; an integrated GPU with
  unknown VRAM means no budget and no check. `VramCheck` says
  whether a check actually happened.
- `reservations.rs`: `ReservationBook`. One lock covers the
  check-and-insert, so concurrent reservations cannot over-commit.
  Reservations are accounting records, not pinned memory. Release
  is a no-op for an unknown id.
- `eviction.rs`: pure policy (`Manual`, `Inactive`, `Lru`,
  `MemoryPressure`). A Running model is never returned for
  eviction. LRU orders by last use, never-used first.
- `manager.rs`: `MemoryManager`, the single place a load asks
  "does this fit?" and records the answer. Scheduler-shaped API
  (`reserve` / `release`) so Phase 8 can use it directly.

### Config and errors (`falcon-core`)

- `MemoryConfig` gains `max_vram_bytes: Option<u64>`, validated
  (> 0 when set). `os_headroom_for(total)` returns the larger of
  the configured headroom and 10% of total RAM, the plan's
  proposal. Default headroom stays 1 GiB.
- New `FalconError::Memory` variant: "insufficient memory: ...",
  with the numbers in the message.

### Wiring into model load (`falcon-models`)

- `ModelManager::set_memory_manager` attaches a `MemoryManager`.
  `load` reserves before the backend sees the model; a load that
  does not fit is refused with the reason, and the record goes to
  Failed with the error kept. The reservation is held while the
  model is loaded and released on unload and on load failure.
  Metadata for the estimate is best effort: a header that cannot
  be read still gets an estimate from file size and context.
- Without a memory manager attached, loads behave exactly as in
  Phases 5-6 (no budget check).

### CLI

- `falcon memory estimate --model <path> [--context N] [--batch N]`
  prints the estimate breakdown and totals.
- `falcon memory status` prints the host snapshot, the RAM/VRAM
  budgets, and the reservations held by the process (none: a
  one-shot CLI process holds no reservations).
- `falcon doctor` now reports the memory budget (usable of total,
  OS headroom) and its status line says Phase 7.
- `falcon models load` attaches the memory manager from the
  config, so the gate is enforced on the real load path.

## Decisions settled in this phase (D-10)

Recorded in `docs/TECHNICAL_DECISIONS.md`: estimates are labelled
and record their inputs; the KV default (128 KiB per token)
deliberately overestimates the real Qwen2.5-0.5B (about 84 KiB per
token); the budget is total minus headroom, not live available;
VRAM is never guessed for an integrated GPU; reservations are
accounting only; eviction never touches a Running model.

## Tests

31 new tests (150 total now, 6 ignored, 0 failed):

- Memory crate (26): estimator breakdown and KV scaling,
  CPU-only has no VRAM estimate, offload without a fraction keeps
  weights in RAM, offload with a fraction splits them, KV override
  recorded and used; RAM budget headroom rule and cap, refusal
  message carries the numbers, VRAM snapshot is `None` for an
  unknown GPU; VRAM budget absent for unknown totals, zero for no
  GPU, cap, refusal message; reserve/release accounting, second
  reservation that does not fit fails, 8 concurrent reservations
  never over-commit, VRAM check reports unknown totals; eviction
  never picks Running, LRU order, inactive-only, no pressure means
  nothing, manual only named models, zero bytes evicts nothing;
  manager reserve/release round trip, tiny budget refuses.
- Core (3): `FalconError::Memory` display, headroom is the larger
  of config and 10%, `max_vram_bytes = 0` rejected.
- Models (2): load with a tiny budget is refused and the record
  keeps the error; load holds a reservation until unload.

## Verification (this VM, 2026-12-03)

```text
cargo fmt --all -- --check   # pass
cargo check --workspace      # pass, no warnings
cargo test --workspace       # 150 passed, 6 ignored, 0 failed
```

Real-model verification (Qwen2.5-0.5B-Instruct Q4_K_M, debug build):

```text
falcon memory estimate --model <model> --context 4096
# weights 468.64 MiB, kv_cache 512.00 MiB, compute 2.00 MiB,
# backend_overhead 64.00 MiB, total RAM 1.02 GiB, VRAM none

falcon memory status
# total RAM 7.75 GiB, available 2.42 GiB, total VRAM 0 B
# OS headroom 1.00 GiB, usable RAM 6.75 GiB

falcon models load qwen2.5-0.5b-instruct-q4_k_m --context 4096
# loaded via backend 'llama-cpp', then unloaded, exit 0
# (reservation held during the load, released on unload)

falcon --config <tiny budget: max_ram_bytes 100 MiB> models load <model>
# error: insufficient memory: model needs 1.02 GiB RAM, but only
# 100.00 MiB is left of the 100.00 MiB budget (7.75 GiB total,
# 793.42 MiB OS headroom, 0 B already reserved; 2.28 GiB currently
# available)
# exit 1, the backend was never called
```

## Gate

A load that cannot fit the configured budget is rejected with a
clear reason instead of OOMing the machine: **proven 2026-12-03**
with the real model (tiny-budget refusal above) and with the mock
(manager test). A load that fits the budget loads and unloads
cleanly through the same path, with its reservation held and
released.

## Environment note

Builds need `source ~/workspace/falcon-build-env.sh` first
(libclang 18 in `~/workspace/.local/libclang/`; the system
libclang is gone after a VM replacement). No repo file references
it.

## Not done / open

- `falcon run` / `falcon chat` (the `InferenceEngine` path) do
  not reserve memory yet: the budget is enforced on the
  `ModelManager` load path only. Wiring the engine path is open
  for Phase 8/9, when the scheduler and API use the same manager.
- Eviction is defined and tested, but nothing calls it yet: the
  scheduler (Phase 8) is the caller.
- The KV default (128 KiB per token) is a conservative assumption
  for small CPU models; a model with a much larger hidden size
  would need the override. The estimate records its inputs, so
  the assumption is visible, not hidden.
- The budget check uses total RAM minus headroom, not live
  available RAM: a machine whose free RAM is already consumed by
  other processes can still pass the check and then swap. The
  headroom is the protection, and the snapshot records available
  RAM so the refusal message shows it.
- No timeout on model load, and no load-time memory measurement:
  the estimate is not verified against the real RSS of a load.
  Target ThinkPad verification still deferred, as in prior phases.
