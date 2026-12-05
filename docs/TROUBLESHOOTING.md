# FALCON.rs - TROUBLESHOOTING

Start with `falcon doctor`: it validates the config, reports
the memory budget and the detected hardware, and runs the
runtime lifecycle. Most problems below show up there first.

## Build problems

### `libclang` not found / bindgen fails

The llama.cpp bindings need libclang at build time. On
Ubuntu/Debian: `sudo apt-get install libclang-dev`. If the
system package is not available, point bindgen at a libclang
you have: set `LIBCLANG_PATH` to the directory holding
`libclang.so` before running cargo. On this VM the system
libclang is missing, and the build uses a copy extracted into
`~/workspace/.local/libclang/` with `LIBCLANG_PATH`,
`LD_LIBRARY_PATH`, and `BINDGEN_EXTRA_CLANG_ARGS` set by
`~/workspace/falcon-build-env.sh`; that setup is specific to
this VM, not part of the repo.

### Build runs out of memory

The llama.cpp C++ build is heavy. Build with one job:
`CARGO_BUILD_JOBS=1 cargo build --release -p falcon-cli`.
On a machine with under 8 GiB of RAM, close other programs
first; the link step alone needs a few GiB.

### `cargo` is not on `PATH`

Rust installs to `~/.cargo/bin`. Add it:
`export PATH="$HOME/.cargo/bin:$PATH"`, or restart the shell
after installing from <https://rustup.rs>.

## Startup problems

### `error: failed to parse config ...`

The config file is invalid TOML, or a value fails validation.
`falcon doctor` prints the file, the key, and the reason.
Common cases: `api.port = 0`, `memory.max_ram_bytes` smaller
than `memory.os_headroom_bytes`, an unknown `logging.level`.
Fix the key it names; see `docs/CONFIGURATION.md`.

### `address already in use` on `falcon serve`

Another server (or another program) already holds the port.
Either stop it, or pick another port:
`falcon serve --port 9090`. `falcon doctor` does not bind the
API port, so it stays green while the port is busy.

### `falcon doctor` reports no GPU

That is expected on a CPU-only machine: FALCON runs CPU-only
and does not need a GPU. GPU offload needs a Vulkan build (see
`docs/INSTALL.md`) and a GPU device; `falcon hardware` shows
what was detected. A Vulkan build on a machine with no GPU
reports `gpu offload: no` and still works on CPU.

## Model problems

### `unknown model '...'` / no models listed

The model directory is `~/.local/share/falcon/models` by
default. Check the file is there (`falcon models list`) and
that the name matches the file stem without `.gguf`. If your
models live elsewhere, set `model_dir` in the config (see
`docs/CONFIGURATION.md`).

### Load fails with `insufficient memory`

The estimate for the model at the requested context does not
fit the budget. Check it with
`falcon memory estimate --model <path> --context <n>` and the
budget with `falcon memory status`. Fixes, in order: a smaller
context (`--context 2048`), a smaller model, or a larger
`memory.max_ram_bytes` in the config. Do not just raise the
cap past what the machine has: the OS headroom exists so the
machine stays usable.

### Load fails with a file error

The file is missing, unreadable, or not a GGUF file.
`falcon models inspect <path>` reads the header without
loading: it fails the same way, faster. A model that failed to
load is recorded as Failed with the reason kept
(`falcon models list` shows the last error); fix the file and
load again, the failure does not poison the runtime.

### Generation produces no text / empty output

Check the prompt is not empty (empty prompts are rejected
with a 400) and `max_tokens` is greater than 0. With the API,
check `/metrics`: a generation that finished with 0 tokens and
no error usually means the request was cancelled (timeout or a
client disconnect). Try the same prompt with
`falcon run --timing` to see the timing split and whether the
backend reported timings.

## API problems

### `401` on `/models/load` or `/models/unload`

The admin token is missing or wrong. The token is printed once
on the server's stderr at startup (when it is generated), or it
is the `api.admin_token` from the config. Send it as
`Authorization: Bearer <token>`. Generation and read endpoints
do not need it.

### `409 model is busy`

One generation per model at a time: another request is running
against the same model. Retry after it finishes. A `409` with
`insufficient memory` means the workload cannot fit even after
eviction; see the memory section above.

### A streaming request ends without `[DONE]`

A generation that fails before its first token sends an SSE
`error` event and then `[DONE]`, so the client can tell failure
from a stream that simply ended. If the connection drops with
neither, the server was stopped or the client disconnected:
a disconnect cancels the generation, and the model stays
loaded for the next request.

### The server does not stop on Ctrl-C

Ctrl-C cancels in-flight generations first, then stops the
server. A generation that ignores cancellation (a backend
stuck in native code) holds the shutdown until it returns;
that has not happened with the llama.cpp backend in testing.
If it happens, the server log shows which generations were
cancelled. As a last resort, kill the process; the model
registry on disk is not affected, and the next start is clean.

## Long sessions

### RSS or open file descriptors keep growing

`GET /metrics` reports `rss_bytes` and `open_fds` live, and
`falcon doctor` prints both for the current process. Repeated
load/unload cycles and generations are covered by the Phase 12
soak test (`docs/PHASE_12_REPORT.md`): on this VM, RSS and FD
counts stayed flat across the soak. If you see steady growth
on your machine, note the numbers from `/metrics` before and
after a few cycles and report them with the model, context,
and FALCON version (`falcon --version`).

### `falcon run` is slower than expected

Compare like with like: debug vs release, greedy vs default
sampling, prompt processing vs generation. See
`docs/PERFORMANCE.md` for the measured VM numbers and the noise
band (about 10% on this VM). Default sampling (repeat penalty,
top-k/top-p) costs real throughput inside llama.cpp's sampler;
greedy is faster. A single slow run is usually VM noise, not a
regression.
