# FALCON.rs - TECHNICAL DECISIONS

**Status:** Phase 0. Decisions marked **Proposed** need review approval; **Decided** items follow directly from the plan or from verified facts.

---

## Decisions

### D-01 - Execution model: sync inference, async API boundary - **Proposed**

**Decision:** Inference generation runs synchronously on dedicated blocking worker threads. `tokio`/async exists only in `falcon-api` (Phase 9) and in the scheduler's signalling, not in the core, backend trait, or model manager.

**Alternatives considered:**
- (a) Fully async engine (`async fn generate`) - rejected: llama.cpp is blocking C++; `async` would only relocate the block onto a Tokio worker and risk starving HTTP handling. It also forces `async` through every trait and test for no benefit.
- (b) Fully sync, including the API (e.g. a sync HTTP server or `std::net`) - rejected: axum/tokio is the standard, well-tested choice for SSE streaming and concurrent clients.
- (c) Backend in a separate worker process - deferred to Phase 12: it isolates native crashes, but doubles IPC complexity. Not justified before stable in-process inference exists.

**Implication:** The backend trait is sync. Cancellation is cooperative (token checked between generated tokens). The scheduler hands work to a bounded blocking pool.

### D-02 - Backend trait shape - **Decided in Phase 3**

**Decision:** One object-safe trait (`InferenceBackend: Send + Sync`) with `id / kind / capabilities / health / load_model / unload_model / generate (streaming) / memory_usage / shutdown`. No backend-specific types cross the trait. Mock backends implement the same trait for tests.

**Settled in Phase 3:** streaming is a `std::sync::mpsc` channel (`GenerationStream` wraps the receiver); `load_model` fails with the shared `FalconError`; GPU offload in `ModelSpec` is a layer count (`gpu_layers: Option<u32>`, `None` = backend decides, `Some(0)` = CPU-only). `gpu_layers` is a selection preference, not a hard requirement: a CPU backend runs a model that asked for layers with 0 layers offloaded.

### D-03 - First backend is `llama-cpp-2`, gated by a spike - **Decided in Phase 4**

**Decision:** `llama-cpp-2` (=0.1.161, CPU-only) is the first backend. The spike passed GO: the crate builds and runs on this VM (libclang-18 needed for bindgen at build time; the first attempt failed without it). The adapter is `LlamaCppBackend` in `falcon-backends/src/llama_cpp/`, registered as the CPU path (`llama-cpp`). End-to-end generation is still unverified here - no GGUF model exists on this VM yet.

**Why not Candle/mistral.rs first:** they are credible, but llama.cpp has the widest model/quantization/hardware coverage today, and FALCON's value is orchestration, not re-implementing model coverage.

### D-04 - Reduced initial crate list - **Proposed**

**Decision:** Phase 1 creates `falcon-core` + `falcon-cli` only. `falcon-tokenizer` is not created at all (tokenization stays in the backend adapter); Borrow & Return stays inside scheduler + memory. See `ARCHITECTURE.md` §3 for the phased list.

**Rationale:** the plan itself says to create crates only when they have real responsibilities. Empty crates create dependency churn and false progress.

### D-05 - Config format and location - **Proposed**

**Decision:** TOML, default `~/.config/falcon/config.toml`, `--config` override, env overrides for API bind address/port only. No config file required - sane defaults (CPU backend, localhost API, conservative RAM budget). Invalid config fails startup with file/key/reason.

**Decided in Phase 5:** model directory default is `~/.local/share/falcon/models` (XDG data dir), overridable via config `model_dir`. It was already the default in `falcon-core` since Phase 1; Phase 5 confirmed it and the registry file lives next to it at `~/.local/share/falcon/registry.toml`.

### D-06 - API admin-endpoint auth - **Decided in Phase 9**

**Decision:** (b) a per-install bearer token, required for the
admin endpoints (`POST /models/load`, `POST /models/unload`).
Read endpoints (`/health`, `/v1/models`, `/hardware`,
`/runtime`, `/metrics`) and generation endpoints
(`/v1/completions`, `/v1/chat/completions`) need no token:
reading state and generating text are what a local app is for;
loading and unloading models changes shared state and reserves
large amounts of memory, so those two stay behind the token.

**Token source:** `api.admin_token` in the config file when set;
otherwise the server generates a random token at startup (24
bytes from `/dev/urandom`, hex), prints it once to stderr at
startup, and keeps it in memory only. It is never written to
disk by the server and never logged again. A missing or wrong
token gets 401 with a JSON error body; the token is compared
without leaking timing through a short-circuit string compare.

**Why not (a) localhost-only:** any local process could load or
unload models, which is a real denial-of-service on a 16 GiB
machine (one bad load reserves gigabytes). Binding to
127.0.0.1 stays as the first layer, but it is a boundary, not
authentication.

**Why not (c) Unix socket:** it would break plain `curl`
clients and the OpenAI-shaped tooling the API is meant to
serve, for no gain on a single-user Linux machine where the
token already lives in the user's own config file.

**Limits, stated plainly:** the token is a shared secret for a
local server, not a user system; there is no per-client
identity, no rotation, and no TLS (localhost only, so traffic
never leaves the machine). If the server ever binds a
non-localhost address, this decision must be revisited before
that ships.

### D-07 - Telemetry storage - **Decided in Phase 11**

Metrics are in-memory counters and timing stats (`falcon-telemetry`), plus bounded ring buffers (32 entries) for recent errors and backend selections, exposed through `GET /metrics`. No persistence, no database, no external telemetry service, no phone-home - ever. Benchmark results are files under `benchmarks/` (criterion output plus `docs/PERFORMANCE.md`), not a service. Recording is off the generation hot path: atomics for counts, one short lock per generation or load, never per token. `[telemetry] enabled = false` in the config records nothing at all.

### D-13 - Telemetry and the overhead split - **Decided in Phase 11**

**What is measured, and where:** the split between FALCON overhead and backend execution is measured, not estimated. The drain loop times each blocking wait on the backend's channel: while the drain waits, the backend is working. The rest of the drain (string appends, stop checks, channel handling) is FALCON's own work. The backend's own numbers come from llama.cpp's perf counters (`LlamaContext::timings`), reported through the stream as `GenerationEvent::BackendTimings` and carried on `GeneratedText` / `StreamOutcome` as `GenerationTiming`. Both drains (engine and API SSE) measure the same split.

**The `no_perf` fix:** this llama.cpp version's `llama_context_default_params()` sets `no_perf = true`, so the perf counters stayed at zero while the token counts still moved. FALCON now creates contexts with `with_no_perf(false)`. The cost is two timestamp reads per decode. Without this fix the backend timings would have been silently zero, and the split would have rested on the wait measurement alone.

**Optimisation loop:** baseline first (criterion benches, fixed model/prompt/context, debug and release), then profile, then one change at a time, each measured before and after and reverted if it does not help. No speculative rewrites. Sampling settings are a user choice, not a FALCON overhead: the default sampling (repeat penalty, top-k/top-p) costs real throughput inside llama.cpp's sampler, and FALCON does not second-guess it.

**Optimisation change 1: context reuse.** Profiling showed a fresh llama.cpp context costs 44-53 ms per generation (KV cache allocation, about 18% of prompt processing). The context is now created once per loaded model and reused across generations, with the KV cache cleared and the perf counters reset at the start of each generation. The backend keeps the context in the same `LoadedModel` struct as the model, declared first so it always drops before the model. The context is a `LlamaContext<'static>` built with an `unsafe` transmute: the binding ties the context lifetime to the model borrow, but here both live in the same struct and the model is never moved out alone, so the lifetime is sound by construction. This is the only `unsafe` block in FALCON's own code, and it is flagged as such. A real-model test proves the reuse is safe: a second generation on the same load produces exactly the text a fresh load produces for the same prompt.

**The pending-decode trap found by that test:** llama.cpp only moves a decode into the perf counters when the context is synchronized, and the last decode of a generation is still pending when the timings are read, so the reported token-eval count was one short (31 for 32 generated). Worse, on a reused context that pending token was added to the next generation's prompt count (6 prompt tokens for a 5-token prompt). The fix is to synchronize before reading the timings, and to synchronize before resetting them at the start of a generation, so a stale queued token can never leak across generations. Both the finished and cancelled paths flush first. The same fix made the reported counts exact: 32 eval tokens for 32 generated.

### D-09 - Phase 6 inference control - **Decided 2026-12-03**

**Cancellation:** cooperative, via a shared `CancellationToken` (an `Arc<AtomicBool>`) carried on the request. The backend checks it between tokens and ends the stream with a `Cancelled` event; the drain in `falcon-inference` checks it while waiting (polling every 100 ms when no timeout is set) and treats a timeout the same way. Dropping the stream still stops generation as before. There is no engine-level "cancel the current generation" call: `generate()` holds `&mut self`, so cross-thread cancellation goes through the token the caller put in the request. A cancelled request leaves the model loaded and usable.

**Timeout:** a wall-clock `Duration` on the request. The backend checks the deadline between tokens; the drain enforces it as a backstop with `recv_timeout`, so a backend that ignores the deadline still stops on time at the drain. Expiry is reported as cancellation, not an error.

**Chat templates:** the backend renders conversations through the model's own template (`llama-cpp-2`: `chat_template(None)` + `apply_chat_template`, add_assistant true). FALCON invents no template. A model with no template fails the request with a clear error, and the model stays loaded. Prompt and chat messages are mutually exclusive in validation; the mock backend joins turns as plain lines for tests only and never claims that is a template.

### D-10 - Phase 7 memory management - **Decided 2026-12-03**

**Estimates:** every load estimate is labelled as an estimate and
records its inputs (file size, architecture, quantization,
context, batch, offload). File size is exact; KV cache (default
128 KiB per token), backend overhead (64 MiB) and the compute
scratch buffer (4 KiB per batch token) are documented
assumptions, deliberately conservative for small CPU models. The
default is a fallback only: since v0.0.3 the KV bytes per token
come from the GGUF header when it carries the fields (layers x
KV heads x head dim x 2 bytes x 2 for K and V). The real
Qwen2.5-0.5B needs 12,288 bytes per token from its header
(24 layers x 2 KV heads x 64 dim), 48 MiB at 4096 context, so
the flat default overestimates it by about 10x. (An earlier
version of this decision quoted about 84 KiB per token for this
model; that figure was wrong and is replaced by the header
computation.)

**Budgets:** usable RAM is total RAM minus OS headroom, where the
headroom is the larger of the configured value and 10% of total
RAM, capped by `max_ram_bytes` when set. The live `available`
figure is recorded for diagnostics, not used as the budget,
because it moves with other processes. VRAM is budgeted only
when the total is known; an integrated GPU with unknown VRAM is
never capped by a guessed number, and shared system memory is
never reported as VRAM.

**Reservations:** accounting records only, not pinned memory. The
book holds one lock across check-and-insert, so concurrent
reservations cannot over-commit. A reservation is released on
unload and on load failure; a load that does not fit is refused
before the backend sees the model, and the model record goes to
Failed with the reason kept.

**Eviction:** pure policy (manual, inactive, LRU, memory
pressure). A Running model is never evicted. Phase 7 defines the
policies; Phase 8 wires them into scheduling.

### D-11 - Phase 8 scheduler - **Decided 2026-12-03**

**Concurrency:** one generation at a time per model
(`max_running_per_model: 1`). A backend's claimed max
concurrency is ignored for now: no backend has proven parallel
inference safe, and the llama.cpp backend caps it at 1. Different
models can run side by side in principle, but on this VM the
backends are CPU-bound and memory is the real limit, so admission
is what decides. Real parallel execution is a Phase 10 or later
question, gated by a backend proving it safe.

**Admission:** a workload is admitted only when a reservation for
it fits the budget. The scheduler calls the Phase 7 memory
manager directly and the reservation is held by the lease, so
admission and accounting cannot drift apart. A workload that
cannot fit even after evicting everything evictable fails with
the memory reason kept, instead of sitting queued forever. That
includes memory held by running work: the scheduler does not
wait for a lease to return, it fails fast and the caller (Phase
9) retries. A failed workload carries the reason, so the
failure is diagnosable, not silent.

**Eviction as a decision:** the scheduler picks names, the caller
unloads, then calls `note_unloaded` and re-admits. The scheduler
never unloads anything itself: it does not own the models or the
backends, so it cannot safely touch them. A Running model is
never named for eviction, so a model is never unloaded under a
running generation.

**Leases:** a lease is the scheduler's record of a running
workload: owner, model, reservation, expiry. Expiry is a
safety bound separate from the Phase 6 request timeout; an
expired lease is reaped and its reservation released. The
return procedure is fixed order: release reservation, update
accounting, notify the scheduler, admit waiting workloads,
restore model availability.

**Starvation:** aging raises a workload's effective priority one
level per 10 seconds waiting, and any workload waiting 60
seconds gets the floor: no newer workload is admitted ahead of
it, regardless of priority. Simple, documented, and enough for a
local single-user server. The numbers are defaults in
`AgingConfig`, not tuned measurements.

**Engine reservation:** the Phase 7 gap on the engine path is
closed here: `falcon run` and `falcon chat` now reserve memory
through a `MemoryManager` on the engine before the backend
loads, and release on unload or load failure. The refusal
happens before the old model is unloaded, so a refused load
leaves the previous model intact.

### D-12 - Phase 10 GPU acceleration: Vulkan, conservative offload - **Decided 2026-12-03**

**Decision:** the GPU backend is Vulkan, through the `vulkan`
feature on `falcon-backends`, which builds llama.cpp with
`GGML_VULKAN`. The CPU build stays the default: `cargo build`
with no features changes nothing, and a Vulkan binary is built
with `cargo build -p falcon-backends --features vulkan` (or the
equivalent for the CLI binary). The Vulkan build needs a Vulkan
SDK at build time (headers incl. `vulkan.hpp`, SPIRV-Headers,
`glslc`); on this VM the SDK was extracted from Ubuntu 24.04
debs into `~/workspace/.local/vulkan/` (see
`~/workspace/falcon-build-env-vulkan.sh`), because no system
install was available. No repo file references it.

**Why Vulkan, not CUDA:** the target machine is the ThinkPad
with an Intel UHD 620, an integrated GPU. CUDA only runs on
NVIDIA hardware, which the target does not have. CUDA was not
evaluated at all in this phase: no NVIDIA machine was available,
no CUDA code was written, and the `cuda` feature stays declared
but empty on purpose. It is not wired to `llama-cpp-2/cuda`
until an NVIDIA machine exists to test it on.

**One adapter, two paths:** `LlamaCppBackend` serves both CPU
and GPU. `kind()` stays `Cpu`: offload is a capability
(`capabilities().gpu_offload`), not a second backend. That flag
is a runtime fact, not a build flag: llama.cpp reports offload
support only when it found a GPU or integrated GPU device
(`llama.cpp: llama_supports_gpu_offload` checks
`ggml_backend_dev_by_type` for GPU/IGPU). A Vulkan build on a
machine with no GPU device reports false, which is correct:
there is nothing to offload to. A `Some(0)` request must still
select this backend, which a `Vulkan` kind would forbid.

**Fallback, in order:** (1) a layer request on a machine with
no usable GPU device (CPU-only build, or Vulkan build with no
device present) falls back to CPU with a warning in the log,
never an error; FALCON resolves the request to zero layers
before llama.cpp ever sees it. (2) llama.cpp itself would also
offload zero layers in that case (`act_gpu_layers` is zero when
the device list is empty), as a second net. (3) a load that
fails for a real reason (bad file, out of memory) still fails,
it is not retried on CPU, so a real error is never hidden
behind a fallback.

**Partial offload policy:** `gpu_layers` is a count, `None`
means CPU, `Some(0)` forces CPU. When the user asks for GPU
without naming a count, the conservative default is half the
model's layers on a shared-memory (integrated) GPU and all
layers on a discrete GPU with known dedicated VRAM. Half is a
starting point to measure on the target machine, not a tuned
value. A request above the model's layer count means "all":
llama.cpp clamps it. The default lives in
`falcon-backends/src/gpu.rs` as a pure function, with tests.

**Memory:** offload only moves weights out of RAM when the GPU
has known dedicated VRAM. On a shared-memory GPU the weights
stay in system RAM, so the estimate keeps them in RAM and VRAM
stays `None` (`falcon-memory::offload_fraction`). An integrated
GPU with unknown VRAM is never budgeted against a guessed
number, per D-10. The layer count for the fraction comes from
the GGUF header (`{arch}.block_count`).

**Discovery:** GPU detection now also reports the bound kernel
driver (e.g. `i915`) from sysfs and whether the Vulkan loader
(`libvulkan.so.1`) is present. Loader presence is not proof of
a usable GPU, and `apis` stays empty until a backend proves
real GPU execution. No dedicated VRAM is ever invented for an
iGPU.

**What is NOT verified (stated plainly):** this VM has no GPU
(no `/dev/dri`, no DRM device), so no GPU inference ran here.
The Phase 10 gate "GPU machine runs real inference on an
implemented acceleration backend" can only be closed on the
ThinkPad; `docs/GPU_VERIFICATION.md` is the runbook for it.
No speedup number is claimed anywhere in this phase.

### D-14 - Phase 12 stability and distribution - **Decided 2026-12-03**

**Lease reaping is wired into admission.** The scheduler has
had `reap_expired` since Phase 8, but no production code
called it: only tests did. An expired lease (a generation that
never returned it) would hold its reservation forever and
block later admissions. `Runtime::admit_workload` now reaps
expired leases before submitting, so the mechanism runs on
every generation request. Reaping is fail-fast, not a
background task: there is no reaper thread to watch, and the
call is cheap (it scans only live leases).

**Shutdown cancels running work before stopping the server.**
`serve_listener` used to hand the shutdown signal straight to
axum, which waits for in-flight connections: a stuck
generation would hold the shutdown forever. Now a task waits
for the signal, cancels every running workload's token and
reaps expired leases, and only then notifies axum to stop
accepting. The generation tasks still return their leases
themselves, so cancelling cannot leak a reservation. A test
with a backend that generates one token every 100 ms proves
the server stops in well under a second mid-generation, with
the load's reservation intact.

**Distribution: build on the machine, or a machine like it.**
The release profile (`lto = "thin"`, `codegen-units = 1`) is
unchanged from the workspace defaults set in Phase 1. The
portability question is the native-code one: llama.cpp
(`llama-cpp-sys-2` 0.1.161) sets `GGML_NATIVE` off unless the
Rust build itself uses `target-cpu=native`, which FALCON
never does, so a binary built on this VM (AMD EPYC, AVX-512)
does not carry instructions the ThinkPad (i5-8350U, AVX2) lacks;
llama.cpp dispatches on the CPU features it finds at runtime.
That is a build-system fact, verified in the vendored
`build.rs`, not a run on the ThinkPad: the binary still needs
its first run there before anyone claims it works there.

**Worker-process isolation stays deferred (D-01).** A native
crash inside llama.cpp still takes down the whole runtime.
Phase 12 does not add a worker process: the failure testing
shows the in-process paths recover cleanly, and the IPC
boundary is still unjustified before stable in-process
inference exists. It stays a Phase 12-follow-up option, not a
Phase 12 deliverable.

### D-15 - Short top-level CLI aliases - **Decided 2026-12-05**

**Decision:** The CLI gains visible top-level aliases for the
most-used nested commands (`falcon load`, `unload`, `list` /
`ls`, `inspect` / `info`, `estimate`, `mem`, `sched`), each
dispatching to the same handler as its long form
(`models load`, `models unload`, `models list`,
`models inspect`, `memory estimate`, `memory status`,
`scheduler status`). Aliases are additive only: no command is
renamed or removed, no flag or default changes, and no output
changes. They are declared with clap `visible_alias` where a
second spelling exists, so `falcon --help` shows them.

**Why:** the nested forms are the honest structure, but the
daily commands are typed often and the nesting adds nothing
for them. A short alias keeps one command to type instead of
two, with zero risk to scripts or docs that use the long
forms, since both spellings run the same code.

**When this would change:** if an alias name is ever needed
for a genuinely different command, the alias moves first and
the long form stays the stable spelling. Aliases are
convenience, never the canonical name in docs or scripts.

### D-16 - `falcon pull`: download from Hugging Face - **Decided 2026-12-05**

**Decision:** `falcon pull owner/repo/file.gguf` downloads one
GGUF file from the Hugging Face resolve endpoint for the main
branch into the configured model directory, then registers it
through the manager, so `falcon list` shows it. A bare
`owner/repo` with `--file <name.gguf>` is the second spelling.
`--model-dir` overrides the destination for one pull;
`--force` re-downloads a file that already exists, otherwise
an existing file is refused, never silently overwritten.
`HF_TOKEN` in the environment sends a Bearer header for gated
repos; public repos need no token, and the token is never
printed or stored.

**How it downloads:** the download streams to a `.part` temp
file in the same directory, with progress on stderr (percent
and MB when the server sends a Content-Length). The temp file
is checked for the GGUF magic before it is renamed into
place, and the rename is atomic, so a failed download leaves
no partial file and no registry entry. No resume support in
v1: a cut connection deletes the temp file and the user runs
the pull again. (Superseded by D-31: resume is implemented;
the `.part` file is kept and the next pull resumes it.)

**Why ureq:** the workspace had no HTTP client (only
low-level `hyper` via axum, which would need TLS wired by
hand). `ureq` 3 is the minimal blocking client: pure Rust,
rustls by default, follows the redirects the resolve endpoint
returns, no tokio in the CLI. It is the one new dependency
this command adds. The download is blocking, like the rest
of the one-shot CLI.

**TLS roots:** the client trusts the platform certificate
store (`RootCerts::PlatformVerifier`), not Mozilla's roots
alone. Mozilla roots reject environments where TLS is
intercepted by a proxy with its own CA (this VM's egress
proxy failed the first real pull with `UnknownIssuer`, while
curl worked); the platform store trusts the configured CA
there, and the normal system store everywhere else. This
costs the `platform-verifier` feature on ureq, still pure
Rust, no OpenSSL build dependency.

**When this would change:** if a second command needs HTTP
(a `ps` that talks to the server, for example), the client
choice is revisited as shared code rather than per command.
Resume support is a later addition if large downloads on
slow links make re-pulls painful; it needs a Range request
and a length check on the temp file, not a redesign.

### D-08 - API server language: Rust, not Go - **Decided 2026-12-02**

**Decision:** The Phase 9 API server stays Rust (`axum` + `tokio`, per D-01). Go was proposed and evaluated, and rejected for this project.

**Why not Go:** the engine is Rust, and the API layer is thin - it wraps the engine. A Go server would need an IPC boundary (subprocess, local socket, or HTTP) to reach the Rust engine, adding latency, failure modes, and serialization, and it could not use `falcon-core` / `falcon-inference` types directly. Go's strengths (HTTP ergonomics, goroutines, fast builds) do not solve a real problem here: the server is local-only with modest load, and axum already covers SSE streaming and concurrent clients. Two languages would also mean two toolchains, two builds, and split ownership for no technical gain.

**When this would change:** if the API ever becomes a separate service with its own team, or a distributed deployment where the server and the engine live on different machines, the decision is worth revisiting. Until then it is closed.

### D-17 - Shared server client, `falcon ps`, remote load/unload, restart - **Decided 2026-12-07**

**Decision:** the blocking HTTP client for a running server lives in one place, `apps/falcon-cli/src/server.rs` (`ServerClient`, ureq 3). Later server-aware commands reuse it; no second HTTP client. `falcon ps [--json]` shows what the server holds (loaded model, queue, memory, uptime) via `GET /health` then `GET /runtime`. `falcon remote load <name-or-path>` / `falcon remote unload` act on the server through `POST /models/load` / `POST /models/unload`. `falcon restart [--model <name>]` is unload plus load through the API, nothing more. `--all` is identical to plain `restart` while the server holds one model at a time, and the help text says so.

**Address and token:** the base URL is `http://<api.host>:<api.port>` from the loaded config (defaults 127.0.0.1:8080). The token is `api.admin_token` from the config; when unset, admin commands fail before any request with a message pointing at the config or the token the server printed once at startup. The client never prints the token. Timeouts are 5s connect, 10s read for fast endpoints, 30s read for load/unload. Non-2xx responses surface the server's own error message.

### D-18 - REPL session rules - **Decided 2026-12-07**

**Decision:** `falcon repl` loads the model once per process and reuses the loaded engine across turns; one-shot `falcon chat` still loads per call. The REPL is the only CLI path that holds a model across turns. A turn is only added to the transcript when its reply completes; a failed or cancelled generation drops the user message too, so the stored transcript stays valid user/assistant pairs. `--project` implies saving, and the project must already exist (same rule as `falcon chat --project`). Ctrl-C cancels the current generation and returns to the prompt; it is implemented with a raw `signal(2)` handler, and a `ctrlc`-style crate would be the cleaner form.

**No history trimming yet:** the session grows until the context window overflows, at which point the generation fails with a clear error and `/clear` shrinks the history. Trimming oldest turns (keeping system plus recent) with a printed notice is a later change, not a silent one.

### D-19 - Conversation and run history are plain JSON files - **Decided 2026-12-07**

**Decision:** conversation and run history are stored as plain JSON files under `~/.local/share/falcon/` (one file per conversation in `conversations/`, append-only `runs.jsonl` capped at 2000 lines), not a database. Rationale: the registry already uses the same pattern (`registry.toml`); history is small, human-inspectable, and trivially deletable; no new dependency or migration story. Cost: listing is O(files) and there is no cross-process locking; acceptable for a single-user local tool. Revisit if history grows past thousands of conversations or concurrent writers appear.

**Recording:** `falcon run`, `falcon chat`, and the REPL record each generation (completed, cancelled, unfinished, error) from the timing already measured; the API records kind `"api"` in the same file. A recording failure is logged and never fails the request. `falcon chat --save [name]` saves the exchange as a conversation (title defaults to the first 40 chars of the user message); `falcon conversations list/show/export/star` and `falcon activity` read the store. Export is JSON or Markdown to stdout.

### D-20 - `falcon bench` methodology - **Decided 2026-12-07**

**Fixed setup:** one model load, one fixed prompt ("The capital of France is", the same prompt `docs/PERFORMANCE.md` uses), fixed greedy sampling (temperature 0, top-k 0, top-p 1, repeat penalty 1), context 4096 unless the flag says otherwise. The fixed setup is what makes runs comparable; `--prompt`, `--prompt-file`, `--context` and `--max-tokens` exist to vary it deliberately, and any number quoted from a varied setup must say so.

**Warmup:** one unmeasured warmup repetition runs before the measured reps, on by default (`--no-warmup` skips it). The first generation pays context init and cold caches, so it is not part of the averages.

**What pp and tg mean (per D-13):** prompt tok/s is prompt tokens over prompt-processing time, generation tok/s is generated tokens over generation time. Each prefers the backend's own perf counters (llama.cpp `prompt_eval` / `eval`) and falls back to the FALCON-measured split (prompt count over TTFT; tokens over total minus TTFT). A backend that reports no prompt count leaves pp unknown; the bench never invents a count. Averages are means of the per-rep rates over the reps that measured them.

**Debug vs release:** every bench report states the build profile, and the table header shows it. Debug and release numbers are never compared with each other, and neither is compared across machines or across VM load: the VM is noisy, and a contended run measures the contention, not the model. `docs/PERFORMANCE.md` records the machine and the load next to every number.

### D-21 - Named API keys for admin endpoints - **Decided 2026-12-07**

**Decision:** extends D-06, does not rewrite it. (a) Named keys stored in `~/.local/share/falcon/api_keys.json`, accepted wherever the D-06 admin token is accepted, with the same rights. (b) Hash-only storage: secrets look like `fk_live_<32 hex chars>` (16 bytes from `/dev/urandom`), only the SHA-256 hash is stored, plus a short display prefix (`fk_live_` + 4 hex chars); the full secret is shown once at creation and never again. (c) The server re-reads the key file on every auth check, so CLI changes apply without a restart; a missing or unreadable file falls back to D-06 token only. (d) Expiry is `created_unix + days * 86400`, `None` means no expiry, expired when `now >= expires_unix`; revocation marks the record `revoked: true` and it stays stored, deletion removes it. (e) The store file is 0600, written atomically, and the list endpoint returns metadata only, never hashes or secrets.

**Rejected:** storing plaintext secrets; caching keys in memory at startup (would need a restart or reload signal for CLI changes); giving keys narrower scopes than the D-06 token in this first version (all keys are full admin; per-key scopes are a later decision if needed).

### D-22 - `falcon rm`: delete the file, drop the entry - **Decided 2026-12-07**

**Decision:** `falcon models remove <name>` (alias `falcon rm <name>`) deletes the GGUF file from disk and drops the registry entry, in that order, so a delete failure leaves the registry intact. It refuses a model that is Loaded, Running, Loading, or Unloading; a loaded model must be unloaded first. An unknown name is an error. If the file is already gone but the registry entry remains, plain `rm` cleans up the stale entry and says so; no `--force` flag, because deleting a file that is already gone is not destructive.

**Known limit:** a one-shot CLI cannot refuse removing a model that is loaded by a running `falcon serve` process (the CLI only sees the on-disk registry, where the model comes back as Registered). The API would need its own guard; the manager-level refusal covers any caller that shares the manager.

### D-23 - Missions live in the config file - **Decided 2026-12-07**

**Decision:** a mission is a named entry in the TOML config file (`[missions.<name>]`), not a new concept and not a new store. There is no mission registry, no mission file, and no API for missions. A mission names a model (a GGUF path or a registered model name, resolved with the same rules as `falcon inspect`), an optional system prompt, an optional context window, and optional sampling defaults (temperature, top-p, max-tokens). The CLI resolves a mission at run time from the loaded config; `falcon mission list/show/run` and `falcon chat --mission` are the only entry points.

**Why not a separate store:** missions are user configuration, like the model directory and the API port. A second store would need its own file format, load/save paths, and sync rules for something the config file already does. Keeping them in the config also means `--config` selects a whole mission set at once, which is the useful unit for testing and sharing.

**Sampling precedence:** an explicit CLI flag wins, then the mission value, then the built-in default (128 tokens, 0.7, 0.9, context 4096). For `falcon chat --mission`, a flag left at its clap default is indistinguishable from unset, so the mission value applies in that case; the values coincide when the mission also uses the default.

**When this would change:** if missions ever need state (usage history, per-mission conversation memory), that state belongs in the history store, not in the mission definition; the definition itself stays in the config.

### D-24 - MCP registry and stdio inspection only, no tool bridging - **Decided 2026-12-07**

**Decision:** FALCON keeps an MCP server registry (`~/.local/share/falcon/mcp_servers.json`) and can spawn a registered server over stdio to run the `initialize` handshake (`falcon mcp ping`) and `tools/list` (`falcon mcp tools`). That is the whole scope. MCP tools are NOT bridged into chat, generation, or the API: no MCP tool is ever called during a generation, no MCP result is ever fed to a model, and the API exposes no MCP endpoints. Bridging needs a product decision first (which tools a model may call, how results are sandboxed and shown, what a server failure does to a generation), and it is not built here. Revisit only when that decision is made.

### D-25 - Embeddings as a backend-trait op - **Decided 2026-12-07**

**Decision:** `InferenceBackend::embed` returns one L2-normalised vector per text plus the real tokenized prompt count (`EmbeddingResult`). The llama.cpp adapter runs embeddings on a second, lazily created context with embeddings enabled and mean pooling forced, because the generation context has no embeddings and generative models report pooling NONE; the generation context is never reused for this. Vectors are L2-normalised in FALCON (euclidean, matching llama.cpp's example default) because llama-cpp-2 exposes no normalise helper. The mock backend returns deterministic 8-dim hash vectors, documented as plumbing-only with no similarity meaning. `POST /v1/embeddings` and `falcon embed` are thin callers of `InferenceEngine::embed`; the API call holds the engine lock and bypasses scheduler admission (a gap to fix if embeddings become a hot path). No `embeddings` capability flag was added to `BackendCapabilities`: backends that cannot embed report it as an error from `embed`, and adding the flag would have touched every `BackendCapabilities` literal across the workspace. Revisit the flag if a caller needs to select on embedding support.

**Limits:** overlong texts are rejected, not truncated or chunked; chunking belongs to the RAG layer above, not the backend. The embed context holds a second KV cache for the lifetime of the loaded model once the first embed runs (about 310 MiB for the Qwen 0.5B model in debug); it is freed on unload.

### D-26 - Sampling flags and prompt from file - **Decided 2026-12-07**

**Decision:** `--seed` is a u64 in the CLI and `GenerationRequest`; the llama.cpp backend truncates it to the u32 its `dist` sampler takes (low 32 bits). Repeatability is defined as: same model, same prompt, same flags, same seed gives identical output; verified on Qwen 0.5B. Greedy decoding ignores the seed (no distribution sampler). `--min-p` range is [0.0, 1.0]; 0.0 disables it. Applied after top-p in the sampler chain, matching llama.cpp's own order. `--threads` default is the backend default (llama.cpp: 4); 0 is rejected as an explicit value. It is a context-creation setting: the first generation after a load fixes it, and later requests asking for a different value get a warning, not a silent change. `--flash-attn` is forced on (policy ENABLED, not AUTO) when the flag is given, so llama.cpp skips its support probe and uses the CPU flash-attention kernels when the architecture has them; the context log (`flash_attn = enabled`, `FLASH_ATTN_EXT` graph nodes) is the evidence it took effect. The flag was NOT added to `falcon serve`: threads/flash-attn are load-time context settings, not per-request values, and the API schema has no place for them yet.

**Prompt files:** `--prompt-file` / `--user-file` (and `--text-file` on `tokenize`) read the text verbatim (no trimming), `-` reads stdin to EOF, and they conflict with the inline flag. A missing file or invalid UTF-8 fails before any model is loaded.

### D-27 - Shell completions are generated, never hand-written - **Decided 2026-12-07**

**Decision:** shell completions are generated by clap_complete from the clap definition (`falcon completions <shell>`), so they can never drift from the real CLI. No hand-written completion files are kept in the repo.

### D-28 - `tokenize` is a backend-trait operation - **Decided 2026-12-07**

**Decision:** `InferenceBackend::tokenize` returns the loaded model's own tokens (id plus decoded piece), with the same special-token flags as generation, so the count matches the prompt-token count `falcon run` reports. The trait method has a default implementation that errors: a backend without a tokenizer says so instead of inventing a count. The mock backend implements it as a documented whitespace split (ids from 1000), mock-only, never presented as a real token count. Tokenizing needs the loaded model only, not a context: the vocab lives on the model, so `tokenize` creates no context.

### D-29 - Tool calling and JSON mode - **Decided 2026-12-07**

**Decision:** tool calling is prompt-based parsing with no execution. The API and the CLI render the tool schemas into the conversation as a system instruction and parse `<tool_call>{...}</tool_call>` or bare-JSON calls out of the assistant reply into OpenAI-shaped `tool_calls` (`finish_reason: "tool_calls"`). Nothing in FALCON runs a tool; the caller owns execution. JSON mode (`response_format: {"type": "json_object"}`) is grammar-constrained sampling: the llama.cpp backend applies llama.cpp's `json.gbnf` through `LlamaSampler::grammar`, so the output parses as JSON by construction. `json_schema` is rejected: the binding's schema-to-grammar helper needs the `common` feature, which is not enabled. Revisit when a schema is needed (enable `common`, or a validate-and-retry path). Tool calling needs `stream: false`; streaming tool-call deltas are not implemented.

### D-30 - Config management from the CLI - **Decided 2026-12-07**

**Decision:** `falcon config set` validates key and value and runs `FalconConfig::validate` before writing; a bad value never reaches disk. `reset` deletes the config file rather than writing a defaults file, so defaults stay defined in one place (the struct). `set` rewrites the whole file explicitly; hand-written comments do not survive a set. `get api.admin_token` prints `<set>` or `unset`, never the token value.

### D-31 - `falcon pull`: pause, cancel, resume - **Decided 2026-12-07**

**Decision:** supersedes the D-16 sentence "No resume support in v1: a cut connection deletes the temp file". A cut connection or a Ctrl-C now leaves the `.part` temp file in place, and the next pull of the same file resumes it with `Range: bytes=<existing_len>-`, continuing only when the server answers 206 with a `Content-Range` whose start matches the partial length. The final size is checked against the total from `Content-Range` / `Content-Length`, and the existing GGUF magic check still runs before the atomic rename.

**`.part` retention policy:** the partial file is kept on any interrupted or failed download and on a final-size mismatch. It is deleted only in three cases: the user passes `--force` (start over); the server cannot resume (200 to a Range request, or a 416, or a 206 whose range does not match), in which case it is discarded and the download restarts from zero with a note on stderr; or the downloaded bytes fail the GGUF magic check (corrupt content is not resumable). Pause needs no flag: stop the process, run the same pull again to resume.

**Length checks:** a partial file longer than the remote file (416, or range total below the partial length) is discarded and restarted. A 206 whose `Content-Length` (remaining bytes) disagrees with its `Content-Range` total is treated as a changed remote file and restarted. There is no checksum of the remote file, so a remote file replaced with different bytes of the same length is not detected; the size and magic checks are the guards.

**Progress:** stderr progress shows percent, MB, transfer rate and ETA when Content-Length is known. Rate is measured from the current run only, so resumed bytes are not counted as downloaded now.

**Why Range and not a redesign:** the resolve endpoint redirects to a CDN that honours Range, and ureq keeps the `Range` header across that redirect (it strips only Authorization, Cookie and Content-Length). No new dependency, no new flag, no server side.

### D-32 - List filters and the update check report only what they can determine - **Decided 2026-12-07**

**Decision:** `--quant` / `--arch` filter on the GGUF header (`general.file_type` label, `general.architecture`), not on the registry, because the registry stores only name/path/format. Matching is case-insensitive; unreadable headers are skipped while such a filter is on, with the count reported. `falcon check-updates` reports only what it can determine. The GitHub releases API for the private Moad-Adriouche/Falcon-rs repo is not visible unauthenticated, so the release check normally reports "cannot determine"; it never invents an "up to date" verdict. Model update comparison is not possible: neither the registry nor `falcon pull` records a model's Hugging Face source (repo/file/revision), so there is nothing to compare. Recording the pull source at pull/registration time would be needed before a real model update check can exist.

### D-33 - Projects: named scoping in the data dir - **Decided 2026-12-07**

**Decision:** a project is named scoping for sessions and files, not a new engine concept. One directory per project at `~/.local/share/falcon/projects/<name>/` containing a single `project.json`: `{name, model: Option<String>, created_unix}`. The model is a GGUF path or a registered model name, stored verbatim and never resolved at creation time. Project names use lowercase letters, digits, `-` and `_` only, no spaces. The rule doubles as the directory-safety rule, so no path-escaping check is needed. Conversations belong to a project by name (`Conversation.project`). `falcon chat --project <name>` implies saving the exchange under that project; `--save` only picks the title. The project must exist; an unknown name is an error listing the existing projects, raised before the model loads. Deleting a project cascades to its conversations: every conversation with that project name is deleted with the directory, and the command reports how many were removed. There is no undo and no confirmation prompt; the cascade is the documented behaviour.

**Rejected alternative:** a projects table inside the config file. Projects are data-dir state like conversations, not runtime configuration, so they live next to conversations on disk.

---

## Risks (ranked)

| # | Risk | Likelihood / Impact | Mitigation |
|---|---|---|---|
| R-01 | `llama-cpp-2` build fails or is too heavy on constrained hardware (C++ build, RAM, time) | Medium / High - blocks Phase 4 | Spike first; check RAM before building; pin version; keep CPU-only features minimal |
| R-02 | Target hardware (i5-8350U / UHD 620 / 16 GB) unavailable for verification | High / Medium - acceptance criteria can't be proven here | Validate logic on this VM; explicitly mark target-only criteria "not tested here"; verify on the real machine before claiming them |
| R-03 | `llama-cpp-2` API churn (0.1.x, tracks upstream weekly) | High / Low-Medium | Pin exact version; isolate all llama types inside the adapter; budget upgrade time per phase |
| R-04 | Memory estimates wrong → OOM on a 16 GB (or smaller) machine | Medium / High | Estimates labelled as estimates; OS headroom reserved; budgets enforced before load; never treat all RAM as available |
| R-05 | Native crash inside llama.cpp takes down the whole runtime | Low / High | Minimal FFI surface; validate inputs before FFI; consider worker-process isolation in Phase 12 |
| R-06 | Over-async design / over-segmented crates slow the project down | Medium / Medium | D-01 + D-04; review gate after each phase |
| R-07 | GitHub / crates.io unreachable from this VM (an earlier unrelated clone failed with HTTP 403) | Unknown / High for Phase 4 | Establish connectivity in Phase 1 (`cargo fetch` on a scratch project); do not assume it |
| R-08 | Scope creep: vision/audio/multimodal/advanced optimisation pulled forward | Medium / Medium | Part VI is explicitly post-core; any such request returns here for re-planning |

## Assumptions (challenge these in review)

1. The user can supply a small GGUF model file path for Phase 4 testing; FALCON will not auto-download models.
2. Linux x86_64 is the only target for Phases 1-12. macOS/Windows are not goals.
3. Rust edition 2024, stable toolchain (1.100.1 verified here). No nightly features.
4. The project licence is the FALCON Community License v1.0 (see `LICENSE`): PolyForm Noncommercial 1.0.0 terms verbatim, plus a share-alike clause and a commercial-use clause. Free for personal use and new open-source projects; commercial use needs a separate paid license from Moad Adriouche.
5. "ThinkPad" in the plan = the i5-8350U / UHD 620 / 16 GB machine in Part III. If the actual machine differs, Phase 2's hardware report is the correction point.
