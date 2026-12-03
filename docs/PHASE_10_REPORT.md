# Phase 10 Report: GPU Acceleration

Status: implemented, gates pass on CPU. NOT verified on a real GPU.
This VM has no GPU, no Vulkan device, and no `/dev/dri`. No GPU
inference ran here, no speedup is claimed. The gate "GPU machine
runs real inference on an implemented acceleration backend" can
only be closed on the ThinkPad. The runbook for that is
`docs/GPU_VERIFICATION.md`.

## What was built

Vulkan backend, feature gated. `falcon-backends` gains a `vulkan`
feature that turns on `llama-cpp-2/vulkan`, which builds llama.cpp
with `GGML_VULKAN=ON`. The CPU build stays the default: plain
`cargo build` changes nothing. A Vulkan binary is built with
`cargo build -p falcon-cli --features falcon-backends/vulkan`.

One adapter, two paths. `LlamaCppBackend` serves CPU and GPU.
`kind()` stays `Cpu`: offload is a capability
(`capabilities().gpu_offload`), not a second backend, so a
`Some(0)` request still selects this backend. `gpu_layers` flows
from the model spec through config (`[gpu] default_layers`),
CLI (`falcon run` / `chat` / `models load --gpu-layers`),
and the API (`POST /models/load` body field `gpu_layers`).
`None` means CPU, `Some(0)` forces CPU, a positive count asks
for that many layers. llama.cpp clamps a request above the
model layer count, so a large number means "all layers".

Offload policy, pure and tested. New
`crates/falcon-backends/src/gpu.rs`: `GpuSupport` and
`resolve_layers` decide what a request means, `default_offload_layers`
gives the conservative default (all layers with known dedicated
VRAM, half the layers on a shared-memory integrated GPU, 0 when
the count is 0). Half is a starting point to measure on the
target machine, not a tuned value. Decision D-12 in
`docs/TECHNICAL_DECISIONS.md` records Vulkan over CUDA, the
fallback order, and the partial offload policy.

GPU discovery, honest. `falcon-hardware` now reports the bound
kernel driver per card (from the `device/driver` sysfs symlink,
e.g. `i915`) and whether the Vulkan loader (`libvulkan.so.1`)
is present. Loader presence is not proof of a usable GPU.
No dedicated VRAM is ever invented for an integrated GPU:
an iGPU with unknown VRAM reports VRAM unknown, and
`falcon-memory` keeps its weights in RAM.

Memory wiring. The GGUF reader now records the layer count
from `{arch}.block_count` (`GgufInfo.layer_count`,
`ModelMetadata.layer_count`, shown by `falcon models inspect`).
`falcon-memory::offload_fraction` returns a fraction only when
the GPU has known dedicated VRAM; otherwise it returns `None`
and the estimate keeps the weights in RAM. `falcon models load`
and the API load path compute the fraction from the real
metadata and the real hardware profile.

CPU fallback. A layer request on a machine with no usable GPU
device falls back to CPU with a warning in the log, never an
error, and the load still succeeds. The warning is a real
`tracing::warn!` from the adapter, and it now reaches the user
on every load path (see the bug below). A load that fails for
a real reason (bad file, out of memory) still fails; it is not
retried on CPU.

CUDA. Not evaluated. No NVIDIA machine was available, no CUDA
code was written, and the `cuda` feature stays declared but
empty on purpose. It is not wired to `llama-cpp-2/cuda`.

## Vulkan SDK investigation (this VM)

Before this phase the VM had the Vulkan loader (1.3.275) but
no headers, no `vulkaninfo`, and no `glslc`. `apt-cache` showed
no `libvulkan-dev` candidate because the apt lists were empty.
The SDK was assembled from Ubuntu 24.04 (noble) amd64 debs,
extracted with `dpkg-deb -x` into `~/workspace/.local/vulkan/`
(no system install, same pattern as the libclang workaround):
`libvulkan-dev 1.3.275.0-1build1`, `spirv-headers
1.6.1+1.3.275.0+git20240228-1`, `glslang-tools 14.0.0-2`,
`spirv-tools 2023.6~rc1-2`, `glslc 2023.8-1build1`,
`libshaderc1`. `glslang-tools` does not ship `glslc`; it is its
own package. `~/workspace/falcon-build-env-vulkan.sh` exports
`VULKAN_SDK`, PATH, and `LD_LIBRARY_PATH`; source it after
`~/workspace/falcon-build-env.sh`. No repo file references it.

Two build failures were found and fixed while getting the
Vulkan build to work. First, CMake could not find Vulkan
because the prefix had `usr/lib/libvulkan.so` as a symlink
chain to a missing `libvulkan.so.1`; the symlinks now point
directly at `/usr/lib/x86_64-linux-gnu/libvulkan.so.1`.
Second, a stale CMake build directory after the failed
configure needed `cargo clean -p llama-cpp-sys-2` before
re-running. One cost to know: each cargo profile
(check, test, build) rebuilds the llama.cpp C++ library
under a different fingerprint, so a full Vulkan verification
cycle is about 45 minutes of compile on this VM
(check 15m 37s, CLI build 15m 29s, test-profile rebuild
about 16m).

## What the Vulkan build actually proved here

`cargo check -p falcon-backends --features vulkan` passes,
with `-DGGML_VULKAN` in the build and a `ggml-vulkan`
directory in the build output. The Vulkan CLI binary builds
and runs. The Vulkan-featured backend unit tests pass
(34 passed). The two real-model backend tests pass under the
Vulkan build, including the new fallback test that loads the
real model with `gpu_layers: Some(99)`.

One finding corrected the design while verifying. The
Vulkan-built binary reports `gpu offload: no` on this VM.
That is correct, not a failed build. Verified in the vendored
llama.cpp source (`llama.cpp: llama_supports_gpu_offload`):
it returns true only when a GPU or integrated GPU device was
found at runtime (`ggml_backend_dev_by_type` for GPU/IGPU),
not when the build has `GGML_VULKAN`. So
`capabilities().gpu_offload` is a runtime fact: a Vulkan
build on a machine with no GPU device reports false, and
on the ThinkPad the same build reports true. The code was
wrong about this at first (`GpuSupport::from_build`, docs
saying the flag follows the build); it is now
`GpuSupport::from_device` with the corrected docs, and D-12
and the runbook say the same. On a GPU-less machine both
builds show `no`, and the build is proven by the build log
instead.

## Bug found by the gate, fixed in this phase

`falcon run`, `falcon chat`, and `falcon models` never called
`init_logging`. Only `doctor` and `serve` did. That meant
every `tracing` event on the run/chat/load paths was silently
dropped, including the Phase 10 fallback warning: the fallback
itself worked (CPU generation happened) but the user saw no
warning. Fixed by calling `init_logging` after `load_config`
in `run_model`, `chat_model`, and `models`. Verified after
the fix: `falcon run --gpu-layers 12` prints
`WARN GPU offload requested (12 layers) but no usable GPU
device was found; loading '...' on CPU`, and the same line
appears from `falcon models load --gpu-layers 12` and from
the API load path. This was a pre-existing gap (Phase 6
logging on the run path was affected the same way), not a
Phase 10 regression.

## Gates

Run on this VM, 2026-12-03, debug build, `CARGO_BUILD_JOBS=1`.

- `cargo fmt --all -- --check`: pass.
- `cargo check --workspace`: pass, no warnings.
- `cargo check --workspace --features falcon-backends/vulkan`:
  pass, no warnings.
- `cargo test --workspace -- --test-threads=2`: 232 passed,
  0 failed, 8 ignored. Was 220 passed + 7 ignored after the
  Phase 9 fixes: 12 new tests pass, 1 new ignored test
  (the real-model fallback test). New tests cover the offload
  policy, driver and loader detection (fake sysfs), layer
  count from GGUF headers, the offload fraction, and the
  fallback decision. All hardware-dependent tests use
  fakes or mocks and are labelled simulated where they are.
- `cargo test -p falcon-backends --features vulkan`: 34 passed,
  0 failed.
- Real-model ignored tests, run with `FALCON_TEST_MODEL`
  on Qwen2.5-0.5B-Instruct Q4_K_M: falcon-backends 2/2
  (CPU build and Vulkan build), falcon-inference 4/4,
  falcon-models 1/1, falcon-api 1/1.

## CPU re-verification (real model, this VM)

- `falcon doctor`: Phase 10, `gpu: 0 detected, Vulkan
  loader present`, OK.
- `falcon hardware`: 0 GPUs, `Vulkan loader: present
  (libvulkan.so.1 found)`.
- `falcon models inspect qwen2.5-0.5b-instruct-q4_k_m`:
  `layers: 24`.
- `falcon run --prompt "The capital of France is"
  --max-tokens 32`: real text starting "Paris. There are
  many reasons why it is the capital of France...", exit 0.
- `falcon run --gpu-layers 12` (same prompt): warning shown,
  real text, exit 0. CPU path did not regress.
- `falcon chat --user "What is the capital of France?"`:
  "The capital of France is Paris.", exit 0.
- `falcon memory estimate --context 4096 --gpu-layers 12`:
  total RAM 1.02 GiB, total VRAM none (CPU-only load).
  Correct here: no dedicated VRAM exists, so nothing is
  split out of RAM.
- `falcon models load --gpu-layers 12`: warning shown,
  loaded via llama-cpp, unloaded on exit, exit 0.
- `falcon serve` (port 18082) + curl: `/health` ok;
  `POST /models/load` with `gpu_layers: 12` 200, state
  loaded; `POST /v1/completions` 200, real text, 32
  completion tokens, `prompt_tokens` 5; `/runtime` shows
  1 reservation, 1,097,476,960 bytes; `POST /models/unload`
  200, state unloaded.
- One observed behaviour, not a regression: `falcon models
  load` is a one-shot CLI command that unloads on exit, so a
  separate `falcon models unload` afterwards errors with
  `Registered -> Unloading` (there is nothing loaded to
  unload). The API server is the persistent path for
  load/unload, as in Phase 9.

No new tokens/s number is published in this report. The two
32-token runs took 4.7s and 3.4s wall time including model
load, which is not a clean generation measurement. The
Phase 4 baseline stands as the comparison point: about 12.6
tokens/s, debug build, this VM (AMD EPYC, not the ThinkPad).
The ThinkPad numbers are to be measured per the runbook.

## What is NOT verified

- Real GPU inference. Nothing in this phase ran on a GPU.
  No tokens/s on GPU, no offloaded layer count from a real
  device, no VRAM measurement.
- The `gpu offload: yes` path on a machine with a device.
  It is expected on the ThinkPad (Vulkan build + UHD 620
  as an IGPU device) but unproven until run there.
- Whether half offload is faster or slower than full offload
  on the shared-memory UHD 620. The runbook measures both;
  full offload may be slower, and that is a result, not a
  failure.
- CUDA, in any form.
- ThinkPad verification of any kind. Deferred, as in every
  prior phase.

## Files changed

- `crates/falcon-backends/Cargo.toml`: `vulkan` feature
  wired to `llama-cpp-2/vulkan`; `cuda` stays empty.
- `crates/falcon-backends/src/gpu.rs`: new. Offload policy
  (`GpuSupport`, `resolve_layers`, `default_offload_layers`).
- `crates/falcon-backends/src/lib.rs`: exports `gpu`.
- `crates/falcon-backends/src/llama_cpp/mod.rs`: layer
  request resolved per load, fallback warning, records
  `gpu_layers_offloaded` on the loaded model.
- `crates/falcon-backends/tests/llama_cpp_real_model.rs`:
  new ignored fallback test.
- `crates/falcon-hardware/src/capabilities.rs`: `driver`
  on `GpuCapabilities`, `vulkan_loader_present` on the
  profile.
- `crates/falcon-hardware/src/gpu.rs`: driver from sysfs,
  loader presence check, tests on fake sysfs.
- `crates/falcon-hardware/src/detection.rs`: sets the
  loader flag.
- `crates/falcon-memory/src/estimator.rs`: `offload_fraction`.
- `crates/falcon-memory/src/lib.rs`: exports it.
- `crates/falcon-memory/src/{ram,manager}.rs`: test
  profiles carry the new hardware fields.
- `crates/falcon-models/src/gguf.rs`: `layer_count` from
  `{arch}.block_count`.
- `crates/falcon-models/src/metadata.rs`: carries it.
- `crates/falcon-models/src/manager.rs`: estimate uses
  hardware + layer count for the offload fraction.
- `crates/falcon-core/src/config.rs`: `[gpu] default_layers`.
- `crates/falcon-api/src/state.rs`, `handlers.rs`: load
  applies `gpu_layers` from the request or config;
  estimates take hardware.
- `apps/falcon-cli/src/main.rs`: `--gpu-layers` on run,
  chat, models load, memory estimate; `inspect` prints
  layers; hardware/doctor report driver and loader;
  logging initialised on run, chat, and models paths.
- `docs/EXAMPLE_CONFIG.toml`: `[gpu]` section.
- `docs/TECHNICAL_DECISIONS.md`: D-12.
- `docs/ARCHITECTURE.md`: section 10, GPU acceleration.
- `docs/GPU_VERIFICATION.md`: new. ThinkPad runbook.
- `README.md`: Phase 10 status, Vulkan build note.
- This report.

Not pushed. Local only, on top of remote main `99747c67`
(Phase 9 + fixes). No `target/`, no `spike/`, no build-env
scripts in the repo.
