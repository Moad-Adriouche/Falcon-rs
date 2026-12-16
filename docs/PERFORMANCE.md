# FALCON.rs - PERFORMANCE

Measured numbers for the Phase 11 baseline and the one optimisation
change it produced. Nothing here is estimated or invented: every
number comes from a run listed below, on the machine listed below.
ThinkPad numbers do not exist yet; the runbook for them is
`docs/GPU_VERIFICATION.md`.

## How to read this

- **Machine:** the build VM. AMD EPYC 9D25, 4 vCPUs (1.5 shared
  CPUs in this cell), 7.75 GiB RAM, no GPU. Not the target ThinkPad
  (i5-8350U / UHD 620 / 16 GB). All numbers are VM numbers.
- **Model:** Qwen/Qwen2.5-0.5B-Instruct-GGUF,
  `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491,400,032 bytes
  (468.64 MiB), GGUF v3, qwen2, file_type 15 (Q4_K_M).
- **Fixed bench setup:** prompt "The capital of France is",
  context 4096, greedy sampling (temperature 0, top-k 0, top-p 1,
  repeat penalty 1), unless a row says otherwise. The benches live
  in `benchmarks/` (criterion, sample size 10, 30 s measurement).
  `cargo bench` is the release measurement (bench profile),
  `cargo bench --profile dev` is the debug measurement.
- **Noise:** this VM is noisy. The same 5-token prompt evals in
  82 to 292 ms across runs, and a single CLI run lands anywhere
  between 15 and 20 tok/s greedy. Treat differences under about
  10% on the slow benches as noise, not signal. Criterion's own
  comparison of two release runs of the generate bench found no
  significant change (generate +4.05%, p = 0.22; prompt
  processing -8.88%, p = 0.09). Where a number matters, this file
  gives several runs instead of one.

## The headline: FALCON overhead is about 0.01%

The split is measured, not estimated (D-13). The drain loop times
each blocking wait on the backend's channel: while the drain waits,
the backend is working. The rest of the drain is FALCON's own work.
The backend's own numbers come from llama.cpp's perf counters,
reported through the stream as `GenerationEvent::BackendTimings`.

CLI, `falcon run --timing`, greedy, 32 tokens, debug, three runs:

| Run | Load | Setup | TTFT | Backend wait | FALCON work | Total | tok/s | Overhead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 473 ms | 210 us | 365 ms | 2.167 s | 228 us | 2.167 s | 17.8 | 0.01% |
| 2 | 396 ms | 196 us | 184 ms | 1.776 s | 142 us | 1.776 s | 20.1 | 0.01% |
| 3 | 387 ms | 188 us | 163 ms | 2.249 s | 159 us | 2.249 s | 15.3 | 0.01% |

FALCON's own work per 32-token generation is 142-228 us: string
appends, stop checks, channel handling. Setup (validation plus the
`backend.generate()` call) is about 200 us. Everything else is the
backend. Over the API the drain does more work (SSE chunk
formatting): `GET /metrics` after two completions showed
`falcon_work_ms` of 4.25 and 5.59 ms per generation, still about
0.2% of a 2.1-2.4 s generation.

`falcon chat --timing` (7 tokens, debug): load 557 ms, TTFT
416 ms, backend wait 807 ms, FALCON work 39 us, 17.9 tok/s,
overhead 0.00%. The chat prompt is 15 tokens (template), evaled
in 295 ms.

## Backend timings (llama.cpp's own counters)

The same three CLI runs, backend side:

| Run | Prompt eval | Token eval | Prompt tok/s | Token tok/s |
| --- | --- | --- | --- | --- |
| 1 | 264.99 ms / 5 tokens | 1754.24 ms / 32 tokens | 18.9 | 18.2 |
| 2 | 145.09 ms / 5 tokens | 1550.88 ms / 32 tokens | 34.5 | 20.6 |
| 3 | 126.82 ms / 5 tokens | 1970.37 ms / 32 tokens | 39.4 | 16.2 |

Prompt eval is the noisy one (127-265 ms for the same 5 tokens).
Token eval is steadier at 16-21 tok/s greedy, debug.

Two measurement fixes landed in Phase 11. First, this llama.cpp
version's default context params set `no_perf = true`, so the perf
counters stayed at zero while the token counts still moved. FALCON
now creates contexts with `with_no_perf(false)`; the cost is two
timestamp reads per decode. Second, llama.cpp only moves a decode
into the counters on synchronize, and the last decode of a
generation was still pending when the timings were read, so the
reported token-eval count was one short (31 for 32 generated).
The backend now synchronizes before reading the timings, so the
counts are exact: 32 eval tokens for 32 generated.

## Sampling settings dominate throughput, not FALCON

Same prompt, same machine, debug CLI, greedy vs default sampling
(temperature 0.7, top-k 40, top-p 0.9, repeat penalty 1.1):

- Greedy: 14.7-20.1 tok/s across runs (the three runs above).
- Default sampling: 11.6 tok/s (one run; an earlier run gave
  14.7 tok/s greedy and 11.6 default on the same day).

The repeat-penalty sampler scans the 151k vocab per token inside
llama.cpp; FALCON does not second-guess the user's sampling
choice. The Phase 4 baseline (~12.6 tok/s, default sampling,
debug) re-measures at 11.6 tok/s: no regression, within VM
variance.

## Criterion benches: baseline vs after context reuse

Means. Baseline is the pre-optimisation run; "after" is the run
with context reuse kept. Two extra runs of the generate bench
followed (dev re-run, release re-run) because the release
generate number moved; they are listed separately below the
table.

| Bench | Debug baseline | Debug after | Release baseline | Release after |
| --- | --- | --- | --- | --- |
| generate 32 tokens | 1.90 s | 1.885 s | 1.84 s | 1.956 s |
| prompt processing (1 token) | 268 ms | 250 ms | 250 ms | 266 ms |
| model load + unload | 436 ms | 407 ms | 404 ms | 440 ms |
| model load (fresh engine) | 462 ms | 420 ms | 427 ms | 422 ms |
| model switch (load then load again) | 809 ms | 816 ms | 770 ms | 797 ms |
| default registry creation | 540 ns | 523 ns | 158 ns | 167 ns |
| llama-cpp backend construction | 320 ns | 321 ns | 118 ns | 118 ns |
| backend health + capabilities | 172 ns | 174 ns | 64 ns | 66 ns |
| backend selection (2 mocks) | 1.24 us | 1.26 us | 365 ns | 368 ns |
| memory estimate | 295 ns | 280 ns | 72.5 ns | 80 ns |
| memory reserve + release | 1.22 us | 1.23 us | 182 ns | 182 ns |
| scheduler submit + admit + complete | 9.15 us | 9.35 us | 2.29 us | 2.25 us |
| scheduler admit 8 queued workloads | 81.6 us | 81.5 us | 15.7 us | 16.3 us |
| scheduler status read | 193 ns | 195 ns | 48 ns | 48 ns |
| concurrent submit (4 threads x 8) | 293 us | 298 us | 510 us | 363 us |
| sequential submit (32) | 105 us | 262 us | 61 us | 54 us |

Reading the table:

- Generation is dominated by llama.cpp C++ code, so debug is
  only a few percent slower than release on generate and load.
  The Rust-side ns-to-us operations are 3-4x slower in debug,
  which does not matter next to seconds.
- The concurrent-submit bench is slower than sequential per
  operation because each iteration spawns 4 threads; thread
  creation dominates, not the scheduler lock. Its sequential
  number has a wide confidence interval ([132, 477] us in the
  debug after-run); do not read a regression into it.
- Load and model-switch numbers move by up to 40 ms between
  runs on this VM (single-run loads measured 384-654 ms); the
  reuse change does not touch load, so those moves are noise.

Generate bench re-runs (same code, minutes apart):

| Run | Debug generate | Debug prompt | Release generate | Release prompt |
| --- | --- | --- | --- | --- |
| after (first) | 1.885 s | 250 ms | 1.956 s | 266 ms |
| after (re-run) | 1.971 s | 219 ms | 2.035 s | 225 ms |

The re-runs show the noise band directly: generate moves by
5-9% and prompt processing by 10-15% with no code change in
between. The release generate number sitting above its baseline
(1.84 s) is inside that band, and the dev re-run drifted up the
same way (1.885 to 1.971 s), which a code change cannot explain:
the Rust change is identical in both profiles, and the dev
per-token cost is unchanged (53 ms/token before and after).

## Optimisation change 1: context reuse (kept)

**Profiling:** a fresh llama.cpp context costs 44-53 ms per
generation (KV cache allocation, measured in the debug log:
tokenize ~120-140 us, context init 43.7 and 52.5 ms in two runs),
about 18% of prompt processing and about 2% of a 32-token
generation.

**Change:** the context is created once per loaded model and
reused across generations, with the KV cache cleared and the perf
counters reset at the start of each generation. The context lives
in the same `LoadedModel` struct as the model, declared first so
it always drops before the model. It is a `LlamaContext<'static>`
built with an `unsafe` transmute; that is the only `unsafe`
block in FALCON's own code (D-13).

**Before/after:**

- Debug log, server, two successive completions: first
  "context created in 39.72 ms", second "context reused".
  Prompt eval 165.78 ms then 98.83 ms; token eval 1868.80 ms
  then 2233.31 ms, both for 32 tokens.
- Prompt processing bench: debug 268 ms to 250 ms (re-run
  219 ms); release 250 ms to 266 ms (re-run 225 ms). The
  direction matches the removed 44-53 ms; the magnitude is
  inside the VM noise band, so the precise saving is stated
  from the log (context init gone), not from the bench mean.
- Generate bench: no change beyond noise (see the re-run table
  above). Per-token cost unchanged: 53 ms/token debug before
  and after.
- Nothing else in the bench table moved beyond noise.

**Why kept:** the change is proven correct by a real-model test
(a second generation on the same load produces exactly the text
a fresh load produces for the same prompt), the log shows the
init cost gone on every generation after the first, and no bench
regressed beyond the noise band. The win is largest for the API
server, where every request after the first skips the context
init.

**A bug the test caught:** the pending last decode of one
generation leaked into the next generation's prompt count on a
reused context (6 prompt tokens for a 5-token prompt), because
llama.cpp's queued-token counter survives `reset_timings()`.
The fix synchronizes before resetting the counters at the start
of a generation and before reading them at the end. See D-13.

**Not changed:** per-token string copies (about 5 us/token) and
sampler-chain costs were measured and are negligible or
user-chosen; no change was made for them. No other optimisation
was attempted.

## Memory

- `falcon run`, 32 tokens, debug: peak RSS 606.7 MiB (Phase 4
  measured 605 MiB; unchanged).
- `falcon serve` with the model loaded: RSS 688 MB (from
  `GET /metrics`).
- `falcon memory estimate` for the model at context 4096:
  1.02 GiB total RAM (weights 468.64 MiB, KV 512 MiB, compute
  2 MiB, overhead 64 MiB); the VM budget is 6.75 GiB usable of
  7.75 GiB.

## Telemetry cost

Recording is off the generation hot path: atomics for counts,
one short lock per generation or load, never per token. The
measured FALCON work per generation (142-228 us CLI, 4-6 ms
over the SSE path) includes the recording; there is no separate
telemetry cost to report. `[telemetry] enabled = false` records
nothing at all.

## What is still unverified

- Everything above is VM numbers. The ThinkPad (i5-8350U,
  UHD 620, 16 GB) is a different machine; re-run the benches
  there before quoting any number for it.
- GPU inference has never run (no GPU in this VM). The Vulkan
  path is implemented but unverified; see
  `docs/GPU_VERIFICATION.md`.
- The `no_perf` fix and the context reuse change the
  measurement path itself; the numbers after them are the ones
  to trust, not the Phase 4-era counter readings (which were
  silently zero).

## Phase 12: release build (same VM, same model and prompt)

The release binary (`cargo build --release -p falcon-cli`,
`target/release/falcon`, 10,334,568 bytes) runs the same
prompt, greedy, 32 tokens, three runs, plus one default
sampling run and one chat run. Full tables are in
`docs/PHASE_12_REPORT.md`.

| Run | Load | Total | tok/s | FALCON work | Overhead |
| --- | --- | --- | --- | --- | --- |
| greedy 1 | 1.763 s | 2.379 s | 15.2 | 72 us | 0.00% |
| greedy 2 | 499 ms | 2.214 s | 16.1 | 70 us | 0.00% |
| greedy 3 | 423 ms | 1.891 s | 18.8 | 71 us | 0.00% |
| default sampling | 418 ms | 1.969 s | 17.8 | - | 0.00% |
| chat (7 tokens) | 538 ms | 1.514 s | 18.0 | - | - |

Reading it against the debug numbers above:

- **Release is inside the debug noise band, not faster in
  any meaningful way.** Debug greedy was 15.3-20.1 tok/s;
  release greedy is 15.2-18.8 tok/s. Default sampling
  re-measures at 17.8 tok/s release against 11.6 tok/s debug,
  but that is one run each on a noisy VM, and the debug
  number itself moved between 11.6 and 14.7 across days. Do
  not quote a release speedup from this.
- **The first load is slow (1.76 s) and the rest are not
  (418-538 ms).** The cause was not isolated: cold page
  cache is the likely cause (the model file is 469 MiB and
  the build had just run under memory pressure), but it was
  not proven. Only the warm numbers are comparable to the
  criterion load bench (422-440 ms release).
- **FALCON overhead stays at 0.00% in release** (70-72 us
  of FALCON work per 32-token generation). The split is the
  same measurement as Phase 11.
- **Peak RSS for `falcon run`** was not re-measured with
  `/usr/bin/time` (not installed on this VM). The release
  server with the model loaded reports RSS 626 MiB on
  `GET /metrics` (Phase 11 debug: 688 MB), the same
  ballpark. The soak in `docs/PHASE_12_REPORT.md` tracks
  server RSS across cycles instead: 80.8 MiB after the first
  unload, rising to a flat 138.3 MiB from the fourth cycle
  on, file descriptors flat at 10.

## `falcon bench` (CLI update, 2026-12-07)

`falcon bench --model <path>` loads the model once and runs the
fixed prompt "The capital of France is" N times (default 3, plus
one unmeasured warmup rep), with fixed greedy sampling
(temperature 0, top-k 0, top-p 1, repeat penalty 1) and context
4096. It prints a per-rep table (prompt tok/s, generation tok/s,
time to first token, total, tokens) plus averages and a one-line
summary; `--json` prints the full machine-readable report and
`--output <path>` writes it to a file. Prompt tok/s comes from
the backend's prompt-eval counters when reported, else from the
prompt count over time to first token; generation tok/s from the
backend's token-eval counters, else tokens over (total minus
TTFT). A backend that reports no prompt count leaves prompt
tok/s unknown instead of guessed. Every report states whether
the binary is a debug or release build: never compare a debug
number with a release number, and never compare numbers from a
loaded VM with numbers from a quiet one. The methodology is
D-20 in `docs/TECHNICAL_DECISIONS.md`.

No quiet-VM release number has been recorded with `falcon bench`
yet. The first bench runs on this VM (2026-12-07, debug build,
13 agents compiling in parallel) measured the contention, not
the model: 0.2 tok/s on a loaded VM, back to 18.0 prompt tok/s
once the load cleared. Do not quote those runs as benchmarks;
re-run `falcon bench` on a quiet VM (or the ThinkPad) for a
real number.

## KV prefix reuse: observability and retention (v0.0.9)

The backend has reused the KV prefix across generations on a
loaded model for a while (only the prompt suffix past the
shared prefix is decoded), but the reuse was visible only in
a debug log line. It is now measured where the other
generation numbers are:

- Per generation, the non-streaming response body carries a
  `timings` object next to `usage`: total and
  time-to-first-token milliseconds, the backend prompt eval
  and token eval milliseconds, `prompt_tokens_evaluated`
  (the suffix the backend actually decoded),
  `kv_reused_tokens` and `kv_reuse_fraction`. Unknown
  values are null, never zero: a backend that reports no
  timings leaves reuse unknown, which is not the same as
  no reuse.
- `GET /metrics` carries process totals:
  `kv_measured_generations`, `kv_reuse_generations`,
  `kv_reused_tokens`, `kv_prompt_tokens` and
  `kv_reuse_fraction` (null until one generation is
  measured). The fraction is over measured generations
  only, so unmeasured work cannot dilute it as a fake miss.

The reuse number is derived, not estimated: the full prompt
count the backend tokenized minus the prompt tokens it
evaluated (llama.cpp `n_p_eval`). With prefix reuse the
backend decodes only the suffix, so the difference is the
reused prefix. An evaluated count of zero, or one above
the full prompt, is treated as unknown rather than clamped.
One llama.cpp detail keeps the common chat case exact: when
the prompt matches the cache except for the last token,
which is always re-decoded, that one-token suffix is
counted as token eval and `n_p_eval` reports its floor of
1, so the difference still equals the reused prefix.

Two-turn check, to run on a quiet VM or the ThinkPad before
quoting a magnitude: load the 0.5B model, send the same
long chat prompt twice (or a second turn that extends the
first), and compare `timings.prompt_tokens_evaluated`,
`timings.kv_reused_tokens` and `timings.prompt_eval_ms`
between the two responses, then read the `/metrics` totals.
The first turn should report zero reuse, the second should
report most of the shared prefix reused and a prompt eval
for the suffix only. No such run is recorded here yet, so
no reuse magnitude is claimed in this file.

### Retention decision

Decision: the safe default is to clear the KV prefix when
the account or the model identity behind a request
changes, and to keep it only within one identity on one
loaded model. What is true today, stated plainly:

- Each loaded model has its own context and prefix. A
  different resident model never reuses another model's
  prefix, and unloading a model drops its context and
  prefix with it, so a reload starts clean.
- The same loaded model keeps its prefix across requests,
  missions and API keys, because no account or mission
  identity is threaded from the API into the backend
  generation request today. Reuse only hits when the next
  prompt starts with the exact cached tokens, so cached
  content is never returned to a different caller; the
  exposure is a timing side channel (a faster prompt eval
  reveals a shared prefix), which matters once screen
  control frames share a model with chat.
- Clearing on account or mission switch is therefore not
  implemented yet. It needs identity threaded through the
  generation request and a clear call in the backend when
  the identity changes. Until that lands, the mitigation
  is operational: unload the model to drop its prefix.

Delegated chat streaming also changed in v0.0.9: the
primary answer now streams token by token through a
holdback filter that suppresses delegate markup, instead
of arriving as one buffered chunk after the specialist
finishes. Time to first answer token for a delegated reply
is now the first primary piece that is provably not
delegate markup, not the end of the whole tree. No timing
run for that is recorded here yet either.
