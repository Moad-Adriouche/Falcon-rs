# FALCON.rs - INSTALLATION

How to build FALCON from source and install it on Linux. Every
step below was run on this VM (Ubuntu 24.04, x86_64) while
writing it; the measured results are in `docs/PHASE_12_REPORT.md`.

## Prerequisites

- Linux x86_64. Other platforms are not a goal for Phases 1-12.
- Rust stable 1.85 or newer (verified with 1.100.1). Install from
  <https://rustup.rs> if `cargo --version` fails, then make sure
  `~/.cargo/bin` is on your `PATH`.
- A C/C++ toolchain and CMake: the llama.cpp backend compiles C++
  at build time.
- libclang: the llama.cpp bindings generate FFI code with bindgen
  at build time, and the build fails without it.

On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libclang-dev pkg-config git
```

Check the tools are there:

```bash
cargo --version
rustc --version
cmake --version
gcc --version
```

## Build

```bash
git clone <your-falcon-repo-url>
cd falcon
cargo build --release -p falcon-cli
```

The binary is `target/release/falcon`. The first build compiles
llama.cpp, so it takes a while (several minutes on a 4-core
machine); later builds are incremental. The build uses one job
at a time on constrained machines: `CARGO_BUILD_JOBS=1 cargo
build --release -p falcon-cli`. The default CPU build needs no
GPU SDK of any kind.

A debug build (`cargo build -p falcon-cli`, binary at
`target/debug/falcon`) works the same way and is what day-to-day
development uses. It generates at roughly the same speed as the
release build on small models (see `docs/PERFORMANCE.md`), but
use the release binary for anything you measure or ship.

## Install

Either copy the binary somewhere on your `PATH`:

```bash
mkdir -p ~/.local/bin
cp target/release/falcon ~/.local/bin/
falcon --version
falcon doctor
```

or install it through Cargo (same binary, same place when
`~/.cargo/bin` is on your `PATH`):

```bash
cargo install --path apps/falcon-cli --locked
```

`falcon doctor` is the install check: it loads and validates
the config, reports the memory budget, the detected hardware,
and the live RSS and open file descriptor count, then runs the
runtime lifecycle (initialise, shut down cleanly). It prints
`doctor: OK - no problems found.` when everything works.

## Models

FALCON does not download models. Put GGUF files in the model
directory (default `~/.local/share/falcon/models`) and check
they are found:

```bash
mkdir -p ~/.local/share/falcon/models
cp /path/to/model.gguf ~/.local/share/falcon/models/
falcon models list
falcon models inspect <name>
```

`<name>` is the file stem, e.g. `qwen2.5-0.5b-instruct-q4_k_m`
for `qwen2.5-0.5b-instruct-q4_k_m.gguf`.

## First run

```bash
falcon run --model ~/.local/share/falcon/models/<name>.gguf \
  --prompt "The capital of France is" --max-tokens 32
```

Then the API server:

```bash
falcon serve --port 8080
```

The server prints an admin token once at startup (unless one is
set in the config). In another terminal:

```bash
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/models/load \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "<name>"}'
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<name>", "prompt": "The capital of France is", "max_tokens": 32}'
curl -X POST http://127.0.0.1:8080/models/unload \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "<name>"}'
```

Stop the server with Ctrl-C: in-flight generations are
cancelled first, then the server stops. See
`docs/TROUBLESHOOTING.md` when a step fails, and
`docs/CONFIGURATION.md` for the config file.

## GPU build (optional)

The CPU build above is the default and always works. A Vulkan
build offloads layers to a compatible GPU when one exists, and
falls back to CPU with a warning when it does not:

```bash
cargo build --release -p falcon-cli --features falcon-backends/vulkan
```

It needs a Vulkan SDK at build time (headers, SPIRV-Headers,
`glslc`). On Ubuntu: `sudo apt-get install libvulkan-dev
spirv-headers glslang-tools`. The Vulkan C++ library takes much
longer to build than the CPU one (about 45 minutes on this VM),
so only build it when you have a GPU to use it on. GPU
inference itself is not verified yet: see
`docs/GPU_VERIFICATION.md` before quoting any GPU number.
There is no CUDA build; the `cuda` feature is declared but
empty on purpose (see D-12 in `docs/TECHNICAL_DECISIONS.md`).

## Uninstall

```bash
rm ~/.local/bin/falcon        # or ~/.cargo/bin/falcon
rm -rf ~/.config/falcon ~/.local/share/falcon
```

The model directory under `~/.local/share/falcon/models` holds
your downloaded models; remove it only if you mean to delete
the models too.
