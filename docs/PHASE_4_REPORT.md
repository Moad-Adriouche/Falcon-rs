# Phase 4 Report - First Real GGUF Inference

**Date:** 2026-12-02
**Author:** FALCON.rs contributors
**Status:** Complete, end-to-end verified with a real model 2026-12-02 (see Gate)

## What was built

**`crates/falcon-backends/src/llama_cpp/` - the adapter**

- `LlamaCppBackend` implements `InferenceBackend` over `llama-cpp-2`
  (=0.1.161, CPU-only features). Registered in `default_registry()` as
  the CPU path (id `llama-cpp`), replacing the mock. `falcon backends`
  now lists it: Healthy, GGUF, streaming yes, cancellation no (Phase 6),
  GPU offload no on this machine.
- `load`: rejects non-GGUF formats, checks the path exists first (see
  the quirk below), loads with `gpu_layers` from the spec, records the
  model file size. `unload` and `shutdown` are idempotent where it
  makes sense; unknown handles are errors.
- `generate`: creates a fresh context per generation (context size from
  the spec), tokenizes the prompt, decodes it, then samples in a loop
  with a chain built from the request (repeat penalty, temp or greedy
  at 0, top-k, top-p, distribution sampler). Stops on EOS, a stop
  sequence, or max_tokens. Tokens stream through the existing channel
  type from a worker thread.
- llama-cpp-2 types never leave this module. The process-wide
  `LlamaBackend` is held in a `OnceLock` (init succeeds once per
  process), so any number of adapters can be built; tests do not fight
  over init.
- `memory_usage` reports the one number the backend knows for sure:
  the size of the model files it has loaded. llama.cpp's own usage
  (KV cache, compute buffers) is not guessed at.

**`crates/falcon-inference` (new)**

- `engine.rs` - owns the registry and the loaded model. `load` runs the
  selector and loads through the picked backend; `generate` validates
  the request, drains the stream, tracks the context window;
  `unload` / `shutdown` clean up.
- `request.rs` - request validation: non-empty prompt, max_tokens >= 1,
  temperature 0-2, top_k 0-100, top_p (0, 1], repeat_penalty > 0,
  context_limit within the window.
- `sampling.rs` - plain `SamplingParams` (no llama types) plus
  validation, converted to a sampler chain by the adapter.
- `context.rs` - context window bookkeeping: reserve prompt + generation
  budget, record generated tokens, remaining.
- `generation.rs` - drains a stream into text, truncates at the first
  stop sequence, reports whether the stream finished.

**CLI: `falcon run`**

`falcon run --model <path> --prompt <text> [--max-tokens N]
[--temperature T] [--context N] [--gpu-layers N]`: selects a backend,
loads, generates one shot, prints the text to stdout (status goes to
stderr), unloads. Errors name the cause.

## The missing-model quirk

`LlamaModel::load_from_file` has a `debug_assert!(path.exists())`, so
in debug builds a missing path panics instead of returning an error.
The adapter checks `path.exists()` first and returns a proper
`FalconError::Io` without ever calling into the crate. Tested: a
missing model returns an I/O error, never a panic.

## Decisions

- D-03 is now decided: llama-cpp-2 is the first backend (spike GO).
  Recorded in `docs/TECHNICAL_DECISIONS.md`.
- Streaming is a worker thread plus the existing channel type; the
  model is checked out of the shared map while a generation runs and
  put back when it finishes, so one model is never generated on twice
  at once (max_concurrent_generations is 1).
- A context is created per generation rather than kept across calls.
  Simpler lifetime story (the context borrows the model), at the cost
  of re-allocating the KV cache each time. Revisited if profiling says
  it matters.

## Tests

74 passed, 1 ignored, 0 failed (was 54):

- falcon-backends 20 (17 old + 3 adapter: missing file returns an I/O
  error, second adapter shares the one process backend, capabilities).
- falcon-inference 17 (request validation, sampling params, context
  window, stream draining, engine load/generate/unload with the mock).
- falcon-core 21 + 4 integration, falcon-hardware 12 (unchanged).
- 1 ignored: `tests/llama_cpp_real_model.rs` - load/generate/unload
  against a real GGUF, run with `FALCON_TEST_MODEL=/path/to/model.gguf
  cargo test -- --ignored`. No fake GGUF was used to claim a load.

## Verification (this VM, 2026-12-02)

```text
cargo fmt --all -- --check   # pass
cargo check --workspace      # pass, no warnings (10m 41s, JOBS=1)
cargo test --workspace       # 74 passed, 1 ignored, 0 failed

falcon backends
# llama-cpp, Healthy, gguf, max ctx unlimited, streaming yes

falcon run --model /no/such/model.gguf --prompt "hello"
# error: I/O error at /no/such/model.gguf: model file not found (exit 1)

falcon run --model /tmp/fake-test.gguf --prompt "hello"
# real llama.cpp log ("invalid magic characters, expected 'GGUF'"),
# error: llama.cpp failed to load model '/tmp/fake-test.gguf':
# null result from llama cpp (exit 1, no panic)

falcon backends select --context 4096 --size-mib 512
# selected backend: llama-cpp, score 70, OnlyCompatible
```

## Gate

**Passed 2026-12-02, with a real model.** "Real model -> real prompt
-> real generated text -> clean unload" is now proven on this VM:
Qwen2.5-0.5B-Instruct Q4_K_M (491,400,032 bytes), downloaded from
Hugging Face at the user's request. `falcon run --prompt "The capital
of France is" --max-tokens 32` returned real generated text
(" Paris. It is located in the center of the country...") and exited
0; `falcon models load` / unload work against the same file; the
ignored integration test
(`FALCON_TEST_MODEL=... cargo test -p falcon-backends -- --ignored`)
passes. Measured baseline in `benchmarks/phase4-baseline.md`: load
0.62 s, ~12.6 tokens/s, peak RSS 605 MiB (debug build, this VM, not
the target ThinkPad). The baseline file was written from those
measured runs.

## Build notes

- First `cargo check` with the adapter took 10m 41s (llama.cpp C++
  compile). cmake still ran parallel cc1plus despite JOBS=1; RAM
  stayed under control, no OOM.
- `target/` grew with the llama.cpp static libs; the spike crate in
  `spike/` is untouched and still gitignored.
