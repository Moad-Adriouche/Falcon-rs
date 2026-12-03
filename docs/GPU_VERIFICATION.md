# FALCON.rs GPU Verification Runbook (ThinkPad)

**Purpose:** close the Phase 10 gate on the target machine
(Intel i5-8350U / Intel UHD 620 / 16 GB RAM, Linux x86_64).
Nothing in this file was verified on the build VM: that machine
has no GPU, so every GPU claim in Phase 10 is unproven until
these steps run on the ThinkPad and pass.

**Read first:** `docs/TECHNICAL_DECISIONS.md` D-12 (Vulkan is
the backend, CUDA was not evaluated, fallback rules, offload
policy).

## 0. What you need on the ThinkPad

- Rust toolchain (1.85 or newer; the project pins Rust 1.100.1
  in the VM, any stable 1.85+ works).
- `libclang` for bindgen (same requirement as the CPU build).
- A Vulkan SDK for the build: headers, SPIRV-Headers, `glslc`.
  On Ubuntu 24.04:
  `sudo apt install libvulkan-dev spirv-headers glslang-tools glslc`
  (also pulls `spirv-tools` and `libshaderc1`).
- The Intel Vulkan driver (Mesa `ANV`, package `mesa-vulkan-drivers`)
  and the loader (`libvulkan1`, usually already installed).
  Check: `vulkaninfo --summary` must list the UHD 620. If it
  lists no device, stop here: the driver is missing, and no
  FALCON step below can pass.

## 1. Confirm the hardware FALCON sees

```
cargo run --release --bin falcon -- hardware
```

Expected:

- One GPU listed, vendor Intel, PCI ID `8086:5917` (UHD 620),
  driver `i915`.
- Dedicated VRAM: unknown (shared memory is not VRAM).
- Vulkan loader: present.

If `falcon hardware` shows no GPU, check `ls /sys/class/drm`
and `ls /dev/dri`. No DRM device means the kernel driver is
not bound; fix that before going on.

## 2. Build the Vulkan binary

```
cargo build --release -p falcon-cli --features falcon-backends/vulkan
```

The build compiles llama.cpp with `GGML_VULKAN=ON`, including
the Vulkan shaders (`glslc` must be on PATH). Expect a long
build (the CPU-only build takes about 10 minutes on a 4-core
VM; the Vulkan build adds the ggml-vulkan sources on top).

Check the binary reports offload support:

```
./target/release/falcon backends
```

Expected: `llama-cpp` shows `gpu offload: yes`. On a CPU-only
build it shows `no`. The flag is a runtime fact, not a build
flag: llama.cpp reports offload support only when it found a
GPU or integrated GPU device, so `yes` here proves both the
Vulkan build and the device in one line. On a machine with no
GPU device both builds show `no`, and that is correct, not a
failed build; the build is then proven by the build log
(`-DGGML_VULKAN=ON`, a `ggml-vulkan` directory under
`target/release/build/llama-cpp-sys-2-*/out/build/src/`).

## 3. Baseline: CPU-only generation

Run the CPU path first, on the same model and prompt, so the
GPU numbers have something to compare against. Use the test
model (Qwen2.5-0.5B-Instruct Q4_K_M) or any small GGUF.

```
time ./target/release/falcon run --model <path> \
  --prompt "The capital of France is" --max-tokens 64 --gpu-layers 0
```

Record: wall time, tokens/s (divide 64 by the generation
time), and peak RSS if you measure it. For reference, the VM
measured about 12.6 tokens/s (debug build, AMD EPYC, not the
ThinkPad) in Phase 4; the ThinkPad CPU number will differ,
and it is the number that matters here, not the VM's.

## 4. Partial offload: half the layers

The model has 24 layers (check with
`./target/release/falcon models inspect <name>`). The
conservative default for a shared-memory iGPU is half:

```
time ./target/release/falcon run --model <path> \
  --prompt "The capital of France is" --max-tokens 64 --gpu-layers 12
```

Expected:

- Real generated text, same prompt, exit 0.
- llama.cpp logs `offloaded 12/24 layers to GPU` (run with
  `RUST_LOG=debug` or watch stderr for the llama.cpp log
  lines).
- Tokens/s higher than the CPU baseline from step 3. How much
  higher is unknown until measured; any claim needs the two
  numbers side by side.

## 5. Full offload

```
time ./target/release/falcon run --model <path> \
  --prompt "The capital of France is" --max-tokens 64 --gpu-layers 999
```

`999` means "all layers" (llama.cpp clamps to the model's
layer count). Compare tokens/s against steps 3 and 4. On a
shared-memory iGPU, full offload is not guaranteed to beat
half: the weights still cross the same system RAM, and the
iGPU is small. If full offload is slower, that is a result,
not a failure; record it and use the faster setting.

## 6. Fallback checks

These prove a bad GPU situation degrades to CPU instead of
crashing:

1. CPU-only build with a layer request:
   `cargo run --release --bin falcon -- run --model <path> \
   --prompt "..." --max-tokens 32 --gpu-layers 12`
   Expected: a warning in the log that GPU layers were
   requested but the build has no GPU backend, then normal
   CPU generation, exit 0.
2. Vulkan build, GPU busy or driver unloaded (if you can
   arrange it): the load must either offload or fall back to
   CPU with a warning, never crash, and the model must stay
   usable afterwards (`falcon models load` then `unload`).

## 7. API check (optional, if you serve from the ThinkPad)

```
./target/release/falcon serve --port 8080
curl http://127.0.0.1:8080/health
```

Load with layers through the API (needs the admin token
printed at startup):

```
curl -X POST http://127.0.0.1:8080/models/load \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "<name>", "gpu_layers": 12}'
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<name>", "prompt": "The capital of France is", "max_tokens": 32}'
```

Expected: `200`, real generated text. `GET /runtime` shows
the loaded model and its reservations.

## 8. What to record when the gate closes

Write the numbers into `benchmarks/phase10-baseline.md`:

- ThinkPad CPU baseline (step 3): tokens/s, load time, RSS.
- Half offload (step 4): tokens/s, llama.cpp offload log line.
- Full offload (step 5): tokens/s.
- Fallback results (step 6).
- Driver and loader versions (`vulkaninfo --summary`,
  `dpkg -l | grep -E "vulkan|mesa-vulkan"`).

The gate closes when a GPU machine runs real inference on
the Vulkan backend and the numbers are written down. Until
then, Phase 10 is "implemented, not verified on GPU".
