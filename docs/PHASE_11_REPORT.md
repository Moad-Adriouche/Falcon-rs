# Phase 11 Report: Telemetry and Performance Optimisation

## What was built

### New crate: `falcon-telemetry`

- `performance.rs`: `BackendTimings` (llama.cpp's own prompt/token
  eval times and counts, with tok/s helpers), `GenerationTiming`
  (setup, time to first token, backend wait, FALCON work, total,
  tokens generated, prompt tokens, backend timings; `tokens_per_second()`,
  `prompt_tokens_per_second()`, `falcon_overhead_fraction()`),
  `WaitTimer` (accumulates blocking-wait time across polls).
- `metrics.rs`: `TimingStats` (count/total/min/max/mean) and
  `Metrics` (atomics for counts, one short Mutex per timing stat,
  recorded once per generation or load, never per token).
  Records loads, generations, tokens, errors, load/generation/
  time-to-first-token/FALCON-work/backend-eval/prompt-eval/
  admission timings.
- `diagnostics.rs`: `Diagnostics` (uptime, RSS via
  `/proc/self/status` VmRSS, bounded 32-entry ring buffers for
  recent errors, messages truncated to 256 chars, and backend
  selections).

### Backend timings event

`GenerationEvent::BackendTimings { prompt_eval_ms, prompt_tokens,
eval_ms, eval_tokens }` in `falcon-backends`, emitted by the
llama.cpp adapter from `ctx.timings()` before `Finished` and
before a mid-generation `Cancelled`. This forced dropping `Eq`
from `GenerationEvent` and `StreamPoll` (f64 is not Eq;
`PartialEq` kept), and from `GeneratedText` in `falcon-inference`
for the same reason.

### The overhead split, measured

Both drains measure the same split: `drain_controlled` in
`falcon-inference` and `drain_to_sse` in `falcon-api` time each
blocking wait on the backend's channel (while the drain waits,
the backend is working) against the rest of the drain's work.
`GeneratedText.timing` and `StreamOutcome.timing` carry the
result. `falcon run --timing` and `falcon chat --timing` print
the split to stderr. The engine measures setup time (validation
plus the `backend.generate()` call) separately.

### API and config wiring

- `Runtime` in `falcon-api` now holds `falcon_telemetry::Metrics`
  plus `Diagnostics`, replacing the old hand-rolled metrics struct.
  Recording methods cover requests, errors, generation timing,
  loads, load errors, admission, backend selection, and diagnostic
  errors. All recording is a no-op when `[telemetry] enabled` is
  false.
- `GET /metrics` returns the full snapshot: counters, all timing
  stats, RSS, scheduler state, memory reserved, recent errors and
  selections.
- New `[telemetry]` config section (`TelemetryConfig { enabled }`,
  default true). `falcon doctor` reports "Phase 11 - Telemetry and
  performance".

### Benchmarks

New `benchmarks/` package (`falcon-bench`, criterion 0.8.2) with
a fixed model, prompt, and context for comparability: model load,
prompt processing, generation, memory, backend init, model
switching, concurrent workloads, scheduling. Shared setup in
`src/lib.rs` (`bench_model_path`, `bench_spec`, `bench_request`
greedy, `loaded_engine`). Each `[[bench]]` needs `harness = false`;
criterion 0.8 requires it, and without it the benches silently
report "0 tests, 0 benchmarks". Results in `docs/PERFORMANCE.md`.

### Decisions

- D-07 resolved: telemetry storage is in-memory counters plus
  bounded 32-entry rings, exposed on `GET /metrics`, no
  persistence, no service, no phone-home, `[telemetry] enabled =
  false` records nothing.
- D-13 added: telemetry and the overhead split; the `no_perf`
  fix; the optimisation loop rules; sampling settings are a user
  choice, not FALCON overhead; context reuse (below).

## The `no_perf` fix (instrumentation bug)

This llama.cpp version's `llama_context_default_params()` sets
`no_perf = true`, so `ctx.timings()` returned 0.00 ms while the
token counts still moved. FALCON now creates contexts with
`with_no_perf(false)`. The cost is two timestamp reads per decode.
Without this fix the backend timings would have been silently
zero, and the split would have rested on the wait measurement
alone. Verified in the vendored source: `t_eval_us`/`t_p_eval_us`
accumulation is gated on `!cparams.no_perf`, while the counts
increment regardless.

## Optimisation change 1: context reuse (kept)

Profiling showed a fresh llama.cpp context costs 44-53 ms per
generation (KV cache allocation), about 18% of prompt processing.
The context is now created once per loaded model and reused across
generations, with the KV cache cleared and the perf counters reset
at the start of each generation.

The context lives in the same `LoadedModel` struct as the model,
declared first so it always drops before the model, and is a
`LlamaContext<'static>` built with an `unsafe` transmute: the
binding ties the context lifetime to the model borrow, but here
both live in the same struct and the model is never moved out
alone, so the lifetime is sound by construction. This is the only
`unsafe` block in FALCON's own code.

Before/after (full numbers in `docs/PERFORMANCE.md`): prompt
processing bench debug 268 ms to 250 ms (re-run 219 ms), release
250 ms to 266 ms (re-run 225 ms); the direction matches the
removed 44-53 ms and the magnitude is inside the VM noise band.
Generate bench: no change beyond noise; per-token cost unchanged
(53 ms/token debug before and after). Server log, two successive
completions: first "context created in 39.72 ms", second
"context reused". The change is kept because the real-model test
proves it correct, the log shows the init cost gone, and no bench
regressed beyond noise.

## Bug found by the gate, fixed in this phase

The reuse test failed first time: the reused context reported 6
prompt tokens for a 5-token prompt, while a fresh load reported 5.
The cause is in llama.cpp's accounting: only a synchronize moves
a decode into the perf counters, and the last decode of a
generation is still pending when the timings are read. The
queued-token counter survives `reset_timings()`, so the pending
token was added to the next generation's prompt count.

The fix synchronizes before reading the timings (finished and
cancelled paths) and before resetting them at the start of a
generation. That also fixed a pre-existing off-by-one in the
reported counts: the old code reported 31 eval tokens for 32
generated; it now reports 32. The test asserts the reused
generation's prompt count equals the fresh load's, and that the
two texts are identical.

A second, smaller casualty of the reuse change: `LoadedModel`'s
`gpu_layers_offloaded` field became dead code (the old worker
destructure was its only use). It was removed; the requested
layer count is already in the load log.

## Gates

- `cargo fmt --all -- --check`: pass.
- `cargo check --workspace`: pass, no warnings.
- `cargo test --workspace -- --test-threads=2`: **248 passed,
  0 failed, 9 ignored** (was 232 passed + 8 ignored after Phase
  10; 17 new tests: 13 telemetry, 1 inference streaming timing,
  1 API streaming timing, 1 config, 1 real-model context reuse
  counted among the ignored). The 9 ignored are the real-model
  tests, which need `FALCON_TEST_MODEL`.
- Real-model ignored tests, all passing with
  `FALCON_TEST_MODEL=~/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`:
  backends 3/3 (including the new reuse test), inference 4/4,
  models 1/1, API 1/1.
- `cargo bench --profile dev` and `cargo bench`: exit 0, both
  profiles, all benches. Full logs: `/tmp/falcon-bench-dev-reuse.log`,
  `/tmp/falcon-bench-release-reuse.log`. Criterion estimates
  preserved at `/tmp/criterion-dev-reuse/` and
  `/tmp/criterion-release-reuse/` (criterion's `target/criterion/`
  is shared between profiles).

## Measured results (VM numbers)

All on the build VM (AMD EPYC 9D25, 4 vCPUs, 7.75 GiB RAM, no
GPU), Qwen2.5-0.5B Q4_K_M, prompt "The capital of France is",
context 4096. Full tables in `docs/PERFORMANCE.md`.

- **FALCON overhead is about 0.01% of generation time.**
  CLI `--timing`, greedy, 32 tokens, debug, three runs: FALCON
  work 142-228 us per generation, setup about 200 us, total
  1.776-2.249 s, 15.3-20.1 tok/s. Over the API the SSE drain
  does more work: 4.25-5.59 ms per generation, about 0.2%.
- **Phase 4 baseline re-measured:** ~12.6 tok/s (default
  sampling, debug) re-measures at 11.6 tok/s. No regression;
  within VM variance.
- **Sampling dominates, not FALCON:** greedy 14.7-20.1 tok/s vs
  default sampling 11.6 tok/s on the same prompt, debug. The
  repeat-penalty sampler scans the 151k vocab per token inside
  llama.cpp.
- **Prompt eval is noisy on this VM:** 82-292 ms for the same
  5-token prompt across runs. TTFT 122-365 ms debug.
- **Peak RSS** for `falcon run` (32 tokens): 606.7 MiB (Phase 4:
  605 MiB). Server with model loaded: 688 MB.
- **Load time** (criterion means): debug 407-420 ms, release
  422-440 ms. Single runs measured 384-654 ms.

## CPU re-verification (real model, this VM)

- `falcon run --timing` (greedy, 32 tokens): real text, exit 0,
  three runs (see the table in `docs/PERFORMANCE.md`).
- `falcon chat --timing`: "The capital of France is Paris.",
  7 tokens, 17.9 tok/s, FALCON work 39 us.
- `falcon serve` on port 18080 with the debug config:
  `/health` ok, phase 11; load with token 200 in 437 ms;
  two `/v1/completions` 200 with real text; streaming 200 with
  `data: [DONE]`; `/metrics` returns the full telemetry snapshot
  (generations 2, tokens 64, prompt/backend eval stats, RSS,
  scheduler, memory reserved); unload 200; SIGINT exits cleanly.
  The server log shows "context created in 39.72 ms" on the
  first completion and "context reused" on the second and third.
- `falcon doctor`: "Phase 11 - Telemetry and performance", OK.

## What is NOT verified

- **ThinkPad verification deferred, as in every phase.** Every
  number in this report and in `docs/PERFORMANCE.md` is a VM
  number. Re-run the benches on the i5-8350U / UHD 620 / 16 GB
  machine before quoting any number for it.
- **Real GPU inference not verified** (no GPU in this VM). The
  Vulkan path is implemented but unverified; see
  `docs/GPU_VERIFICATION.md`. Context reuse on a GPU-offloaded
  model is untested for the same reason; the reuse code is
  backend-agnostic, but the offload path has never run.
- **The release generate bench is noisy.** Two release runs of
  the generate bench after reuse gave 1.956 s and 2.035 s
  against a 1.84 s baseline, while the dev re-run drifted the
  same way (1.885 to 1.971 s) with no code change in between.
  Criterion found no significant change between the two release
  runs (p = 0.22). The honest reading is that the VM's noise
  band is about 10% on this bench, not that reuse slowed
  generation: the per-token cost is unchanged and the change
  removes work rather than adding it.
- **Single-run CLI numbers are wide.** One CLI run lands
  anywhere between 15 and 20 tok/s greedy on this VM. The
  criterion means, not single runs, are the numbers to quote.
- **Telemetry under load is unmeasured.** The metrics are
  recorded once per generation or load; no concurrent-load
  telemetry test was run beyond the existing scheduler benches.

## Files changed

New:

- `crates/falcon-telemetry/` (`lib.rs`, `metrics.rs`,
  `performance.rs`, `diagnostics.rs`) plus workspace membership
  in the root `Cargo.toml`.
- `benchmarks/` (`Cargo.toml`, `src/lib.rs`,
  `benches/load.rs`, `benches/generate.rs`,
  `benches/model_switch.rs`, `benches/backend_init.rs`,
  `benches/memory.rs`, `benches/scheduling.rs`,
  `benches/concurrent.rs`) plus criterion 0.8.2 in the root
  `[workspace.dependencies]`.
- `docs/PERFORMANCE.md`, `docs/PHASE_11_REPORT.md`.

Changed:

- `crates/falcon-backends/src/types.rs` (`BackendTimings`
  event, `Eq` dropped from `GenerationEvent`/`StreamPoll`),
  `src/llama_cpp/mod.rs` (context reuse, `ensure_context`,
  `generate_with_context`, removed dead `gpu_layers_offloaded`
  field), `src/llama_cpp/generate.rs` (reused context, timing
  flush, `with_no_perf(false)`), `src/mock.rs` (exhaustive
  matches), `tests/llama_cpp_real_model.rs` (reuse test,
  `drain_text` helper).
- `crates/falcon-inference/src/{engine,generation,streaming}.rs`
  (timing split in the drain, `GeneratedText.timing`) and its
  `Cargo.toml`.
- `crates/falcon-api/src/{state,handlers,streaming}.rs`
  (telemetry runtime, `/metrics` snapshot, SSE timing split,
  phase 11), `tests/api.rs` (phase 9 to 11), and its `Cargo.toml`.
- `crates/falcon-core/src/config.rs` (`[telemetry]` section).
- `apps/falcon-cli/src/main.rs` (`--timing` on run/chat,
  `print_timing`, doctor Phase 11) and its `Cargo.toml`.
- `docs/TECHNICAL_DECISIONS.md` (D-07 resolved, D-13 added,
  including the context-reuse decision and the pending-decode
  fix), `docs/ARCHITECTURE.md` (new section 11, telemetry),
  `docs/DEPENDENCIES.md` (criterion adopted in Phase 11),
  `docs/EXAMPLE_CONFIG.toml` (`[telemetry]` section),
  `README.md` (Phase 11 status).
