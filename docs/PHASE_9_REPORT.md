# Phase 9 Report - Local API

**Date:** 2026-12-03
**Author:** FALCON.rs contributors
**Status:** Complete, verified with a real model over HTTP 2026-12-03 (see Gate)

## What was built

### New crate: `falcon-api`

- `server.rs`: `run_server` (blocking entry point for the
  CLI: builds a multi-thread Tokio runtime, binds the
  configured address, prints the startup lines, serves until
  Ctrl-C) and `serve_listener` (serves an already-built
  runtime on an already-bound listener until a shutdown
  signal; tests bind port 0 and read the address back).
  Shutdown is graceful: in-flight work finishes, then the
  server stops. Verified live: SIGINT stops the server in
  about a second and closes the port.
- `routes.rs`: the route table. `GET /health`, `GET
  /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`,
  `POST /models/load`, `POST /models/unload`, `GET /hardware`,
  `GET /runtime`, `GET /metrics`, plus a JSON 404 fallback for
  unknown routes.
- `handlers.rs`: the handlers and the generation core. Every
  handler counts its request; errors count too.
- `state.rs`: `Runtime`, the shared state. It owns the
  engine, the scheduler, the model registry, the loaded
  model, and the metrics counters, all behind plain
  `std::sync::Mutex` guards held only for short work or
  inside `spawn_blocking`, never across an `.await`.
- `streaming.rs`: `drain_to_sse`, the SSE drain (see below).
- `errors.rs`: `ApiError`, status plus JSON error body, and
  path redaction.
- `types.rs`: request bodies. Unknown fields are rejected,
  so a typo fails loudly instead of being silently ignored.

### Endpoints

- `GET /health`: `{"status": "ok", "service": "falcon",
  "phase": 9, "uptime_secs": n}`.
- `GET /v1/models`: OpenAI-shaped list, discovered from the
  model directory on every call, with `state` `loaded` or
  `registered` per model. No file paths in the response.
- `POST /v1/completions` and `POST /v1/chat/completions`:
  OpenAI-shaped bodies (`model`, `prompt` or `messages`,
  sampling fields, `stream`, `timeout_secs`). Responses are
  OpenAI-shaped: `id`, `object`, `created`, `model`,
  `choices` with `finish_reason` (`stop`, `cancelled`, or
  null when the stream ended without finishing), and `usage`.
  `prompt_tokens` is the real count from the backend's own
  tokenization of the prompt it processed (including the
  rendered chat template for chat requests); `completion_tokens`
  and `total_tokens` are real counts. A backend with no
  tokenizer reports nothing, and the count stays null rather
  than invented: the mock backend in tests reports none.
- `POST /models/load` / `/models/unload` (admin, D-06):
  load is idempotent for the already-loaded model; unload
  refuses an unknown model (404) and a model that is not
  loaded (409). The budget is checked through the scheduler
  before the backend sees the model.
- `GET /hardware`: the Phase 2 hardware profile as JSON.
- `GET /runtime`: phase, API address, model directory,
  memory budget and reservations, loaded model, scheduler
  status, uptime.
- `GET /metrics`: in-memory counters only (requests,
  generations, tokens generated, errors, scheduler state,
  memory reserved). No persistence, no external service.

### Threading

HTTP runs on Tokio; generation runs on `spawn_blocking`
through the scheduler, so a slow generation never blocks
HTTP handling. The generation task holds the engine lock for
the whole drain and returns the lease on every path out, so
a lease is never left held, including when the client
disconnects. A second generation for the same model is
refused with 409 (model busy) instead of queueing: the
scheduler's fail-fast policy (D-11) applies to the API too,
and the refused workload is cancelled at once so it does not
sit queued forever.

### Streaming and disconnect

`POST /v1/completions` and `/v1/chat/completions` with
`"stream": true` return SSE: one `data:` chunk per token,
a final chunk with the finish reason, then `data: [DONE]`.
The drain polls the backend stream every 100 ms and checks
whether the client channel closed; a dropped client cancels
the generation through the Phase 6 token and the backend
stops. Verified live: killing `curl` mid-stream frees the
lease, and the next completion returns 200, not 409 (see
Verification). A stop sequence split across two tokens is
held back, not sent early: the drain keeps the tail of the
streamed text that could still grow into a stop until the
next token proves it is not one, or the stream ends, so no
chunk ever carries half a stop. A generation that fails
before its first token sends an SSE `error` event carrying
the failure message and still closes with `data: [DONE]`,
so the client can tell failure from success; the lease is
still returned. The final SSE chunk carries `usage` with the
real prompt count, so streaming clients learn it too.

### Engine streaming (`falcon-inference`)

- `InferenceEngine::generate_stream` and
  `generate_chat_stream` return the live `GenerationStream`
  instead of draining it, after the same validation as
  `generate`. `record_generated` records the tokens a
  streamed generation actually produced, so the context
  window stays honest. The caller must not start another
  generation until the stream is done; the API holds the
  engine lock for the whole drain, and the scheduler admits
  one generation per model at a time.

### Error mapping

Every failure is an HTTP status plus a JSON body of the
form `{"error": {"message", "type", "code"}}`. Mapping:
validation 400, unknown model 404, unknown route 404,
missing or wrong admin token 401, model not loaded or busy
409, insufficient memory 503, anything else 500. Malformed
JSON and unknown fields are 400 with a JSON body, not
axum's default text. Internal paths (home directory, model
directory) are redacted from messages before they leave
the server.

### CLI

- `falcon serve [--host …] [--port …]` starts the server;
  host and port override the config file. The startup lines
  name the address, the model directory, and the admin
  token source (from config, or generated and printed once).
- `falcon doctor` reports Phase 9.

## Decisions settled in this phase (D-06)

See `docs/TECHNICAL_DECISIONS.md`. In short: admin
endpoints need a per-install bearer token. The token comes
from `api.admin_token` in the config when set; otherwise
the server generates one at startup (24 bytes from
`/dev/urandom`, hex), prints it once to stderr, and keeps
it in memory only. Read and generation endpoints need no
token. Localhost binding stays as the first layer, not as
authentication. The token is a shared secret for a local
server: no per-client identity, no rotation, no TLS. If
the server ever binds a non-localhost address, D-06 must be
revisited before that ships.

## Scheduler ownership, stated plainly

The scheduler owns memory reservations in the API path, and
the engine runs without a memory manager there, so a load
reserves exactly once, through `note_loaded`. A generation
reserves only the estimate above what the loaded model
already holds: admission credits the loaded reservation
(`MemoryManager::reserve_with_credit`), so the weights are
not counted twice. On this VM the Qwen2.5-0.5B estimate is
1.02 GiB, and a loaded model plus a running generation
reserves 1.02 GiB in total (two reservations: the loaded one
and a zero-byte workload one), not 2.04 GiB. Verified live
during a running generation; see Fix verification below.
A workload whose true need still does not fit is refused
with the memory reason, as before.

## Tests

41 new tests (31 in the first pass, 10 more for the four
fixes below):

- `falcon-api` lib (19): error mapping (memory 503,
  unknown model 404, validation 400, busy model 409, other
  internal 500, path redaction); token generation (hex,
  long enough, unique); runtime load/unload round trips
  (unknown model, idempotent reload, unload of a model that
  is not loaded, list marks the loaded model); streaming
  drain (plain drain, stop sequence cut, stop split across
  tokens cut from the text, prompt token count kept,
  dropped receiver cancels the generation); request bodies
  (stop as string or list, unknown fields rejected, missing
  prompt rejected).
- `falcon-api` integration (15, mock backends, real HTTP
  through the router): health, model discovery, load auth
  (401 without a token, 401 with a wrong token, 200 with
  the right one, 404 for an unknown model), completions
  need a loaded model, completions return mock text,
  chat completions return a message, invalid requests are
  400 with a JSON body, SSE chunks plus `[DONE]`, unload
  round trip, five concurrent clients get only 200 or 409
  (never 500), runtime/hardware/metrics endpoints, unknown
  route is a JSON 404, a stop split across two tokens is
  never sent in an earlier chunk, a held-back tail is sent
  whole when the stop does not complete, a generation
  failing before its first token ends with an error event
  and `[DONE]` and returns its lease.
- `falcon-api` real model (1, ignored): load, completion,
  streaming, unload over HTTP with the Qwen2.5-0.5B model;
  now also asserts a real `prompt_tokens` count.
- `falcon-inference` (3): `generate_stream` and
  `generate_chat_stream` yield tokens and record them; the
  drain keeps the backend's prompt token count.
- `falcon-memory` (2 new): `reserve_with_credit` counts
  only the net bytes, and still refuses what does not fit.
- `falcon-scheduler` (2 new): a loaded model plus a running
  generation reserves once, and a workload on a loaded model
  still fails when its true need does not fit.

Two bugs were found by the gate and fixed in this phase:

1. `generate_token` read `/dev/urandom` with `fs::read`,
   which reads until EOF. `/dev/urandom` never ends, so the
   token generator grew memory without bound until the OOM
   killer took the test process. It now reads exactly 24
   bytes with `read_exact`. This would have hung every
   `falcon serve` start without a configured token, so it
   is a real fix, not a test artifact.
2. A client error reported as `FalconError::Internal`
   reached the client as `"internal error: prompt must not
   be empty"`. The error body now carries the plain
   message for `Internal` errors, so a bad prompt reads
   `"prompt must not be empty"` and does not look like a
   server failure.

## Verification (this VM, 2026-12-03)

```
# cargo fmt --all -- --check, cargo check --workspace,
# cargo test --workspace: all pass, no warnings
# falcon-api 19 passed (lib) + 15 passed (integration)
# falcon-backends 26 passed, falcon-core 24 + 4 passed,
# falcon-hardware 12 passed, falcon-inference 35 passed,
# falcon-memory 28 passed, falcon-models 28 passed,
# falcon-scheduler 29 passed; 7 ignored (real-model tests)
# total: 220 passed, 0 failed, 7 ignored

# cargo test -p falcon-api --test real_model -- --ignored
# FALCON_TEST_MODEL=<qwen2.5-0.5b-instruct-q4_k_m.gguf>
# test real_model_end_to_end_over_http ... ok (5.18s)

# falcon doctor --config <gate config>
# status: Phase 9 - local API
# memory: 6.75 GiB usable of 7.75 GiB total (1.00 GiB OS headroom)
# doctor: OK

# falcon serve (port 18080, admin token from config)
# curl http://127.0.0.1:18080/health
# {"phase":9,"service":"falcon","status":"ok","uptime_secs":3}
# curl http://127.0.0.1:18080/v1/models
# {"data":[{"id":"qwen2.5-0.5b-instruct-q4_k_m","object":"model",
#   "owned_by":"falcon","state":"registered"}],"object":"list"}

# POST /models/load, no token -> 401
# {"error":{"code":"unauthorized","message":"admin endpoints need
#   a bearer token; see the server startup log",
#   "type":"authentication_error"}}
# POST /models/load, Bearer gate-token-1234567890 -> 200, 0.51s
# {"backend":"llama-cpp","context_tokens":4096,
#   "model":"qwen2.5-0.5b-instruct-q4_k_m","state":"loaded"}

# POST /v1/completions {"prompt":"The capital of France is",
#   "max_tokens":32} -> 200, 2.66s
# {"choices":[{"finish_reason":"stop","index":0,"text":" Paris.
#   It is a city that has a rich history and culture, with its
#   ancient monuments and landmarks still standing tall. The
#   capital of France is also known as"}],
#   "id":"cmpl-1","object":"text_completion",
#   "usage":{"completion_tokens":32,"prompt_tokens":5,
#   "total_tokens":37}}

# POST /v1/chat/completions {"messages":[{"role":"user",
#   "content":"What is the capital of France?"}],
#   "max_tokens":32} -> 200, 0.96s
# {"choices":[{"finish_reason":"stop","index":0,"message":
#   {"content":"The capital of France is Paris.",
#   "role":"assistant"}}],"object":"chat.completion",
#   "usage":{"completion_tokens":7,"prompt_tokens":15,
#   "total_tokens":22}}

# POST /v1/completions {"stream":true,"max_tokens":8}
# -> 200, text/event-stream, 8 token chunks, final chunk with
#   finish_reason "stop" and usage {"prompt_tokens":5,
#   "completion_tokens":8,"total_tokens":13}, then data: [DONE]

# POST /v1/completions {"prompt":""} -> 400
# {"error":{"code":"bad_request","message":"prompt must not be
#   empty","type":"invalid_request_error"}}
# GET /nope -> 404, JSON error body

# Disconnect test: curl streaming max_tokens 128, killed after
# 2s (46 lines received). Next completion immediately after:
# 200, " Paris. It is the capital of France", 8 tokens.
# /metrics then: generations 2, tokens_generated 31,
# scheduler running 0, reserved back to the single loaded-model
# reservation (1.02 GiB). No stuck lease, no 409.

# POST /models/unload -> 200, {"state":"unloaded"}
# SIGINT to the server: exited in about a second, port closed.
```

## Fix verification (this VM, 2026-12-03)

The four open issues from the first pass, fixed and
re-verified live with the same model and server:

```
# 1. Double-counted reservation, fixed. /runtime during a
# running 128-token streaming generation:
# {"memory": {"reservation_count": 2,
#   "reserved_bytes": 1097476960, "usable_bytes": 7245860864},
#  "scheduler": {"running": 1, "reserved_ram_bytes": 1097476960}}
# Two reservations, 1.02 GiB total: the loaded model plus a
# zero-byte workload reservation, not 2.04 GiB. After the
# generation the reserved bytes are back to the same 1.02 GiB
# with one reservation; after unload they are 0.

# 2. Stop split across tokens, fixed. A mock backend emitting
# "abc E" then "ND xyz" with stop "END" sends one chunk,
# "abc ", and never the "E" or "ND" halves; when the next
# token is "F xyz" instead, the held-back "E" is sent whole
# and the chunks join to "abc EF xyz". Both cases are
# integration tests over HTTP.

# 3. Failure before the first token, fixed. A mock backend
# that fails every generation returns an SSE stream with an
# "error" event carrying the failure message, then
# data: [DONE]; /metrics after it shows the scheduler
# running 0, so the lease was returned.

# 4. prompt_tokens, fixed. The llama.cpp backend reports the
# count from its own tokenization of the prompt it decoded
# (5 for "The capital of France is", 15 for the chat prompt
# with its rendered template). Non-streaming usage and the
# final SSE chunk both carry it; the mock backend has no
# tokenizer, so it still reports null there, not a guess.
```

## Gate

**PASS.** An external application (`curl`) submitted requests
to a live `falcon serve` and received actual model-generated
output: real text for completions and chat completions, and
real token chunks over SSE. Auth, validation, unload, and
clean shutdown were verified the same way, and the ignored
real-model test repeats the flow in-repo.

## Environment note

Builds need `source ~/workspace/falcon-build-env.sh`
(libclang 18 in `~/workspace/.local/libclang/`) and
`CARGO_BUILD_JOBS=1`. No repo file references the build env.
New dependencies: `axum` 0.8.9, `tokio` 1.54.1 (minimal
features: `rt-multi-thread`, `macros`, `net`, `sync`,
`signal`, per `docs/DEPENDENCIES.md`), `tokio-stream` 0.1.
The full workspace test run needs the serial
`--test-threads=2` used here; parallel test binaries plus
the llama-linked test binaries can exhaust this VM's RAM.

## Not done / open

- No per-client identity, no token rotation, no TLS
  (localhost only). D-06 must be revisited before any
  non-localhost binding.
- Real parallel execution across models is still not
  proven: llama.cpp caps at 1 concurrent generation, so
  this VM runs one generation at a time in practice.
- Target ThinkPad verification is still deferred: all
  verification here is on this VM (AMD EPYC, 7.75 GiB RAM,
  no GPU).
