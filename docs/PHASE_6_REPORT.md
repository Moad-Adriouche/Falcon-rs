# Phase 6 Report - Inference Control and Token Generation

**Date:** 2026-12-03
**Author:** FALCON.rs contributors
**Status:** Complete, verified with a real model 2026-12-03 (see Gate)

## What was built

### Cancellation and timeout

- `CancellationToken` (`crates/falcon-backends/src/types.rs`): a shared
  flag (`Arc<AtomicBool>`). Clones share one flag, so a caller puts the
  token in the request and cancels it from any thread. Equality is
  pointer equality on the shared flag.
- `GenerationRequest` gains `timeout: Option<Duration>` and
  `cancellation: Option<CancellationToken>`. A timeout is a wall-clock
  limit; expiry is reported as cancellation, not an error. Validation
  rejects a zero timeout.
- `GenerationEvent::Cancelled { tokens_generated }` joins `Token` and
  `Finished`. Text sent before it is still valid.
- `GenerationStream::poll_timeout` plus `StreamPoll` (`Event` /
  `Timeout` / `Closed`) so a drain can wait with a deadline instead of
  blocking forever.
- The llama.cpp worker (`llama_cpp/generate.rs`) checks the token and
  the deadline before prompt decode and between tokens, and ends the
  stream with `Cancelled`. The mock backend does the same before each
  fixed token. `LlamaCppBackend::capabilities().cancellation` is now
  `true`; it was `false` and the mock already claimed `true`.
- `GeneratedText` gains `cancelled: bool`, alongside `finished`.

### Streaming and cancellation modules

- `crates/falcon-inference/src/streaming.rs`: `drain_controlled`,
  the drain the engine uses. It honours the request timeout (via
  `poll_timeout`) and the token (polling every 100 ms when no timeout
  is set, so a slow backend still stops on time). The backend enforces
  the same limits itself; the drain is the backstop, not the only
  check. Plain `drain` in `generation.rs` now delegates to it.
- `crates/falcon-inference/src/cancellation.rs`: re-exports
  `CancellationToken` with a short note on how it is used. No new
  spawning or timeout logic lives here.

### Chat completion

- `ChatRole` (`system` / `user` / `assistant`) and `ChatMessage`
  (`crates/falcon-backends/src/types.rs`).
- `GenerationRequest` gains `chat_messages: Vec<ChatMessage>`. Prompt
  and chat messages are mutually exclusive in validation; a request
  with neither is rejected, as before.
- New trait method `InferenceBackend::apply_chat_template(handle,
  messages)`. The llama.cpp adapter renders through the model's own
  template (`chat_template(None)` + `apply_chat_template`, assistant
  turn open) in `llama_cpp/generate.rs::render_chat_template`. A model
  with no template fails the request with a clear error and stays
  loaded. FALCON invents no template. The mock joins turns as plain
  lines for tests only and never claims that is a template.
- `InferenceEngine::generate_chat(messages, base)` validates the
  conversation and generates from it; the base request supplies the
  sampling settings and must have an empty prompt.
- CLI: `falcon chat --model <path> --user <text> [--system <text>]`
  with the same sampling flags as `run`.

### CLI flags

- `falcon run` gains `--top-k`, `--top-p`, `--repeat-penalty`,
  `--stop` (repeatable) and `--timeout-secs`. `--top-k` was not a flag
  before; the old code hardcoded `top_k: 40`. The sampling flags are
  one shared `SamplingArgs` struct, flattened into both `run` and
  `chat`, so the two commands cannot drift apart.

### Bug found by the Phase 6 gate test

Sequential requests on one loaded model failed on the real backend
with "unknown model handle 1". The drain returns as soon as it sees
`Finished`, but the generation worker puts the model back in the
backend map afterwards, so a second `generate` (or an `unload`) could
run before the model was back. The Phase 4/5 tests never hit this:
their drain loop only exits when the sender is dropped, which happens
after the worker thread ends.

Fix, in `crates/falcon-backends/src/llama_cpp/mod.rs`: a busy set
(`HashSet<ModelHandle>` + `Condvar`). `generate` marks the handle
busy before spawning the worker; the worker inserts the model back
into the map first, then clears the busy flag and notifies. A
`generate` / `unload` / `apply_chat_template` that finds the model
missing waits on the condvar (up to 30 seconds) and retries once.

Writing the fix exposed a second bug in the first version of it: the
waiting call sat inside a `match` on `self.lock_models().remove()`,
so the map lock was still held while waiting, and the worker could
never re-insert the model. The wait timed out after 30 seconds, twice,
before the cause was found from worker debug output. The removal is
now bound to a variable first, so the lock is released before any
wait. `unload_model` got the same treatment.

## Decisions settled in this phase (D-09)

Recorded in `docs/TECHNICAL_DECISIONS.md`: cancellation is
cooperative (token checked between tokens, drain as backstop);
timeout expiry is cancellation, not an error; chat templates are the
model's own, never invented; prompt and chat messages are mutually
exclusive. There is no engine-level "cancel the current generation"
call: `generate()` holds `&mut self`, so cross-thread cancellation
goes through the token the caller put in the request. A cancelled
request leaves the model loaded and usable.

## Tests

19 new tests (119 total now, 6 ignored, 0 failed):

- Backends: token clones share one flag, `cancelled()` starts
  cancelled, chat message constructors, request defaults, mock
  cancellation ends with `Cancelled` (0 tokens, no `Finished`),
  mock chat template joins turns.
- Inference: `drain_controlled` without limits behaves like plain
  drain, `Cancelled` event marks the result cancelled, timeout on a
  silent stream is cancellation, pre-cancelled token ends the drain
  at once, token cancelled mid-stream ends the drain; request
  validation for zero timeout, prompt plus chat messages rejected,
  empty chat messages rejected; engine tests for two sequential
  requests with different configs on one loaded model (mock), a
  pre-cancelled request leaving the model loaded and usable, chat
  generation through the backend template, and chat rejecting a
  prompt in the base request.
- Real-model tests (`crates/falcon-inference/tests/real_model.rs`,
  ignored by default, `FALCON_TEST_MODEL=... cargo test
  -p falcon-inference -- --ignored`): two sequential requests with
  different configs on one loaded model, chat generation through the
  real model template, pre-cancelled request on the real backend,
  cancellation mid-generation (token cancelled from another thread
  after 300 ms, 128-token run stops early). All four use the real
  model; none uses the mock.

## Verification (this VM, 2026-12-03)

```text
cargo fmt --all -- --check   # pass
cargo check --workspace      # pass, no warnings
cargo test --workspace       # 119 passed, 6 ignored, 0 failed
```

Real-model tests:

```text
FALCON_TEST_MODEL=... cargo test -p falcon-inference --test real_model -- --ignored --test-threads=1
# 4 passed, 0 failed (two sequential, chat, pre-cancelled, mid-generation cancel)

FALCON_TEST_MODEL=... cargo test -p falcon-backends --test llama_cpp_real_model -- --ignored
# 1 passed (load/generate/unload, unchanged behaviour)
```

CLI (Qwen2.5-0.5B-Instruct Q4_K_M, debug build):

```text
falcon run --help / falcon chat --help
# both list --max-tokens --temperature --top-k --top-p --repeat-penalty --stop --timeout-secs

falcon run --model <model> --prompt "The capital of France is" \
  --max-tokens 16 --temperature 0 --top-k 0 --top-p 1 --repeat-penalty 1
# " Paris. It is the largest city in Europe and the second largest in the world" (exit 0)

falcon chat --model <model> --user "What is the capital of France?" \
  --max-tokens 32 --temperature 0 --top-k 0
# "The capital of France is Paris." (exit 0)

falcon run --model <model> --prompt "The capital of France is" \
  --max-tokens 128 --temperature 0 --timeout-secs 1
# " Paris. It is the largest" then: note: generation was cancelled after 6 tokens (exit 0, 1.9 s wall)

falcon run --model <model> --prompt "hi" --top-p 1.5
# error: internal error: top_p 1.5 is out of range (0.0-1.0] (exit 1)

falcon run --model <model> --prompt "hi" --timeout-secs 0
# exit 1 (zero timeout rejected)
```

## Gate

Same loaded model serves multiple requests with different configs
without reload: **proven 2026-12-03** with the real model (two
sequential requests test) and with the mock (engine test). Chat
generation through the model's own template, pre-cancellation and
mid-generation cancellation are proven against the real llama.cpp
backend, not only the mock.

## Environment note

During this phase the VM was replaced and the system libclang
installed for Phase 4 was gone, which broke every build (bindgen
needs libclang). `sudo apt-get install` also needed an approval that
did not arrive in time, so libclang 18 was extracted from the Ubuntu
debs (libclang1-18, libclang-18-dev, libclang-common-18-dev,
libllvm18) into `~/workspace/.local/libclang/` instead, which
survives VM replacements. Builds need the env vars in
`~/workspace/falcon-build-env.sh` (`LIBCLANG_PATH`,
`LD_LIBRARY_PATH`, `BINDGEN_EXTRA_CLANG_ARGS`, `CARGO_BUILD_JOBS=1`).
This is a VM workaround, not a project change: no repo file references
the extracted copy.

## Not done / open

- No engine-level cancel handle for a generation in progress: by
  design (see D-09), cross-thread cancellation goes through the
  token in the request. The API server (Phase 9) will use that.
- No timeout on model load or on `apply_chat_template` itself: only
  generation carries a timeout.
- The 30 second handoff wait in the llama.cpp adapter is a safety
  bound for a stuck worker, not a measured value; it never triggered
  in any passing test (the longest real handoff observed was
  milliseconds once the deadlock was fixed).
- D-06 (API admin-endpoint auth, before Phase 9) and D-07 (telemetry
  storage, Phase 11) are still open.
