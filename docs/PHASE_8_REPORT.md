# Phase 8 Report - Scheduler and Borrow & Return

**Date:** 2026-12-03
**Author:** FALCON.rs contributors
**Status:** Complete, verified with simulated workloads and a real model 2026-12-03 (see Gate)

## What was built

### New crate: `falcon-scheduler`

- `priority.rs`: `Priority` (Low / Normal / High / Critical, ordered
  so a plain comparison picks the more urgent work) and
  `AgingConfig` (one effective level per 10 s waiting, priority
  floor at 60 s). `effective_level` caps at Critical.
- `workload.rs`: `Workload` (model, backend, priority, estimate
  inputs, shared cancellation token, optional lease timeout,
  submitted time, state, last error), `WorkloadState` (Queued ->
  Running -> Completed / Failed / Cancelled), `WorkloadOutcome`,
  `WorkloadId`. `estimated_ram_bytes` comes from the Phase 7
  estimator, so the scheduler and the memory manager agree on
  what a workload needs.
- `queue.rs`: `WorkloadQueue`. Admission order is effective
  priority (base plus aging) with submission order breaking ties.
  The queue holds Queued workloads only.
- `borrow_return.rs`: `Lease` (workload, model, backend,
  reservation, admitted time, optional deadline) and `LeaseBook`
  (acquire / release / counts per model and per backend /
  expired). A lease is the only thing that may hold a
  reservation for a running workload.
- `scheduler.rs`: `Scheduler` and `SchedulerConfig`. Admission
  needs a free slot for the model and a memory reservation that
  fits the budget. Per-model concurrency is 1 (sequential per
  model); the per-backend cap is also checked, and an unknown
  backend defaults to 1 until the caller reports its real limit
  with `set_backend_limit`. A workload whose model is busy does
  not block workloads for other models. `note_loaded` /
  `note_unloaded` track loaded models and their reservations for
  eviction; `eviction_for` returns names to evict, never a
  Running model. `complete` is the return procedure: release
  the reservation, update accounting, mark the model used again,
  so the next `admit_next` can admit waiting work.
  `reap_expired` fails leases past their deadline and frees
  their reservations.

### Admission failure policy

A workload that cannot fit even after evicting everything
evictable fails with the memory reason kept, instead of sitting
queued forever. That includes memory held by running work: the
scheduler fails fast and the caller retries, rather than
waiting for a lease to return. A failed workload carries the
reason, so the failure is diagnosable, not silent.

### Eviction as a decision, not an action

The scheduler picks names, the caller unloads, then calls
`note_unloaded` and re-admits. The scheduler never unloads
anything itself: it does not own the models or the backends, so
it cannot safely touch them. A Running model is never named for
eviction, so a model is never unloaded under a running
generation.

### Engine reservation gap closed (`falcon-inference`)

- `InferenceEngine::set_memory_manager` attaches a
  `MemoryManager`. `load` reserves memory before the backend
  sees the model; a load that does not fit is refused with the
  memory reason, and the old model is left untouched (the
  refusal happens before unload). The reservation is held while
  the model is loaded and released on unload and on load
  failure, whether the backend unload succeeds or not.
- `falcon run` and `falcon chat` now build a `MemoryManager`
  from the config and attach it, so they enforce the same
  budget as `falcon models load`. This closes the Phase 7 gap
  on the engine path.

### Small fix found by the gate (`falcon-backends`)

- `BackendId` gains `Ord` / `PartialOrd` (it wraps a `String`,
  so the order is lexicographic). The scheduler keys its
  per-backend limits by `BackendId` in a `BTreeMap`, which
  needs `Ord`. No behaviour change.

### CLI

- `falcon scheduler status` reports the policy (sequential per
  model, eviction policy, aging interval and floor) and the
  current state of a fresh scheduler. A one-shot CLI process
  holds no workloads, so the queue is always empty here; the
  command says so. The scheduler runs in the API in Phase 9.
- `falcon doctor` reports Phase 8.
- `falcon run` / `falcon chat` refuse a load that does not fit
  the configured budget before the backend sees the model.

## Decisions settled in this phase (D-11)

See `docs/TECHNICAL_DECISIONS.md`. In short: sequential per
model (backend claims of more concurrency are ignored until a
backend proves parallel inference safe); admission reserves
first, lease holds the reservation; eviction is a decision the
caller acts on; lease expiry is a safety bound separate from
the Phase 6 request timeout; aging plus a 60 s priority floor
is the starvation prevention (defaults, not tuned
measurements); the engine path now reserves like `models
load` does.

## Tests

29 new tests, all simulated workloads and mock backends, no
real model needed:

- `falcon-scheduler` (27): submit/admit/complete round trip;
  second workload for the same model waits; workloads for
  different models admit together (no head-of-line blocking
  across models); backend limit respected even for different
  models; unknown backend defaults to sequential; priority
  beats submission order; memory contention fails a workload
  that cannot fit, with the reason kept; eviction frees room
  for a waiting workload; eviction never names a Running
  model; cancel queued removes it; cancel running cancels its
  token and the lease is returned on completion; expired lease
  is reaped and frees its reservation; completion with failure
  keeps the reason; aging admits a starved workload before new
  high-priority work; unload under contention does not touch a
  Running model; `note_loaded` twice is an error and unload
  releases. Plus unit tests for priority levels and floor,
  queue ordering and aging, lease acquire/release/expiry, and
  workload construction and estimate.
- `falcon-inference` (2): load with a tiny budget is refused
  before the backend runs; load holds a reservation until
  unload (count and bytes return to zero).

Two tests failed on the first run and caught a real
inconsistency: the test helper put every workload on the same
`cpu` backend, so the default per-backend cap of 1 blocked the
second admission in the "different models admit together" and
"memory contention" tests. The design (unknown backend
defaults to sequential) was kept; the tests were fixed to use
different backends, or to report the backend's real limit, so
the scenario under test is what binds.

## Verification (this VM, 2026-12-03)

```
# cargo fmt --all -- --check, cargo check --workspace,
# cargo test --workspace: all pass, no warnings
# falcon-backends 26 passed, falcon-core 24 + 4 passed,
# falcon-hardware 12 passed, falcon-inference 32 passed,
# falcon-memory 26 passed, falcon-models 28 passed,
# falcon-scheduler 27 passed; 6 ignored (real-model tests)
# total: 179 passed, 0 failed, 6 ignored

# falcon doctor
# status: Phase 8 - scheduler and borrow and return
# memory: 6.75 GiB usable of 7.75 GiB total (1.00 GiB OS headroom)
# doctor: OK

# falcon scheduler status
# sequential per model: 1 generation at a time
# eviction policy: Lru
# aging: +1 level per 10s waiting, priority floor after 60s
# queued: 0, running: 0, reserved: 0 B, models loaded: 0

# falcon run --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
#   --prompt "The capital of France is" --max-tokens 16
# ... Paris. It has a population of about 2 million people, making it the
# exit 0 (load reserved, generation ran, unload released)

# falcon chat --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
#   --user "What is the capital of France?" --max-tokens 16
# The capital of France is Paris.
# exit 0

# falcon run --config <700 MiB cap> --model <same> --prompt ... 
# error: insufficient memory: model needs 1.02 GiB RAM, but only
# 700.00 MiB is left of the 700.00 MiB budget (7.75 GiB total,
# 793.42 MiB OS headroom, 0 B already reserved; 1.76 GiB currently
# available)
# exit 1, the backend was never called
```

## Gate

**PASS.** Simulated workloads coordinate correctly: no lease
violation (a reservation is held exactly while its workload
runs, released on completion, failure, cancellation, and lease
expiry) and no unload of a Running model (eviction never names
one, and the unload-under-contention test proves it). The
engine path reserves on real loads and refuses over-budget
loads before the backend runs, verified with the Qwen2.5-0.5B
Q4_K_M model on this VM.

## Environment note

Builds need `source ~/workspace/falcon-build-env.sh`
(libclang 18 in `~/workspace/.local/libclang/`) and
`CARGO_BUILD_JOBS=1`. No repo file references the build env.

## Not done / open

- The scheduler is not yet driven by anything live: no API
  (Phase 9) submits real workloads to it, and the CLI cannot
  queue work across processes. `falcon scheduler status`
  reports policy and an empty queue by design.
- Real parallel execution across models is not proven: the
  per-backend cap and the llama.cpp limit of 1 concurrent
  generation mean this VM runs one generation at a time in
  practice. The scheduler allows different models on different
  backends to run together, but no backend on this VM proves
  that safe yet.
- A workload that cannot fit fails fast rather than waiting
  for a lease to return. That is the documented D-11 policy;
  if Phase 9 wants queueing with a wait instead, it is a
  policy change in `admit_next`, not a bug fix.
- The aging defaults (10 s per level, 60 s floor) are not
  tuned measurements; they are reasonable starting values for
  a local single-user server.
- Target ThinkPad verification is still deferred: all
  scheduling verification here is simulated or on this VM
  (AMD EPYC, 7.75 GiB RAM, no GPU).
