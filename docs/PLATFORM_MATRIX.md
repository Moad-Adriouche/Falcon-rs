# Platform matrix

Audit date: 2026-12-15 (v0.0.7 hardware/OS round, gaps 4 to 7 of
the v0.0.7 candidate list). Updated 2026-12-15 for the v0.0.9
portability core (pool item 6 plus finding 10): one paths module
in falcon-core, OS random bytes without a new dependency, error
redaction beyond HOME, the apikeys Windows test gate and the
raw-cpuid target gate are implemented in the tree. The cross
checks that prove them are listed at the end of the paths and
random bytes section below and still have to be run by the
coordinator; nothing in this update is a run claim for Windows
or macOS. This file records what is proven, what
is only compiled, and what is not wired at all, per operating
system and architecture. It is an audit record, not a support
claim: a row only becomes "supported" when a human has run that
build on that platform and the result is written down here.

Labels used below:

- VM-audit: checked in the build VM (grep audit, cross
  `cargo check`, unit tests on the x86_64 Linux host). Proves the
  code compiles or the gap exists; proves nothing about running
  on the target.
- CI-unverified: a CI workflow exists or is prepared for the
  target, but no approved run has produced and exercised an
  artifact yet.
- ThinkPad: needs live evidence on the reference ThinkPad
  (x86_64 Linux) before claiming.
- Real hardware: needs a machine of that platform. None is
  available for Windows, macOS or aarch64 at audit time.

## Status by platform

| Platform | Build | Run evidence | Known blockers |
|---|---|---|---|
| Linux x86_64 (deb, AppImage) | VM-built, bundles exist | ThinkPad class machine is the reference; GUI verified live in earlier versions | None for CPU path. Vulkan offload still unverified on the Intel iGPU (ThinkPad). |
| Linux x86_64 (rpm, pacman, Flatpak) | Not in bundle targets yet (`gui/src-tauri/tauri.conf.json` targets are `deb`, `appimage` at audit time) | None | Packaging work owned by another v0.0.7 point; install proof needs a Fedora/Arch system (real hardware). |
| Linux aarch64 | VM-audit: cross `cargo check` results below; NEON reporting added in `crates/falcon-hardware/src/cpu.rs` | None. Never built as a bundle, never run, no QEMU smoke yet | No arm64 bundle target, no ARM CI runner run, GPU discovery is sysfs/PCI shaped, CPU brand string usually `unknown` (see gaps). |
| Windows x86_64 (NSIS) | VM-audit: cross `cargo check` for `x86_64-pc-windows-gnu` below; CI workflow prepared by another point, CI-unverified | None. No Windows machine available | Terminal control spawns `/bin/bash`, no process-tree kill, file permission modes are no-ops, WebView2 presence unknown. Paths (`%LOCALAPPDATA%\Falcon` data, `%APPDATA%\Falcon` config), token/key random bytes (`BCryptGenRandom`) and error redaction (profile and AppData roots) are wired in falcon-core/falcon-api as of v0.0.9 but unverified on a real Windows machine; the GUI still reads `HOME` itself until it adopts `falcon_core::paths`. Unsigned build: SmartScreen warning expected, document it, do not hide it. |
| macOS Intel (x86_64) | VM-audit: cross `cargo check` for `x86_64-apple-darwin` below; CI-unverified | None. No Mac available | Same Unix-path assumptions mostly work (HOME, `/bin/bash`, `/dev/urandom` exist), GPU discovery returns empty, Metal not wired or proven. Config/data dirs are `~/Library/Application Support/Falcon` in falcon-core as of v0.0.9, unverified on a real Mac; the GUI still reads `HOME` itself until it adopts `falcon_core::paths`. Unsigned build: Gatekeeper warning expected. |
| macOS Apple Silicon (aarch64) | VM-audit: cross `cargo check` for `aarch64-apple-darwin` below; CI-unverified | None. No Mac available | As macOS Intel, plus NEON reporting is compile-proven only, and the brand string has no `/proc/cpuinfo` to fall back to, so it reports `unknown`. |
| HarmonyOS (.hap) | Not started | None | Separate and last, per standing mandate. No action in v0.0.7. |

## Compile audit (VM-audit)

Toolchain: rustc 1.100.1 (2026-11-25), host
`x86_64-unknown-linux-gnu`. Before this audit only the host target
was installed (`rustup target list --installed` showed just
`x86_64-unknown-linux-gnu`). The four cross targets below were
installed during this audit with `rustup target add` (network
fetch of the std components only, no toolchain change); that
install is a VM-local change, not a repo change, and CI must
install its own targets.

Commands, run from the repo root with
`source ~/workspace/falcon-build-env.sh`, `CARGO_BUILD_JOBS=1` and
`TMPDIR=~/workspace/.tmp`:

```
cargo check -p falcon-hardware -p falcon-core --target <target>
```

Results (all exit 0, VM-audit):

| Target | falcon-core | falcon-hardware | Warnings |
|---|---|---|---|
| `aarch64-unknown-linux-gnu` | pass | pass | `raw-cpuid` unused dependency (its use is x86_64 cfg-gated in `cpu.rs`; the dependency in `crates/falcon-hardware/Cargo.toml` is not target-gated, so ARM builds compile a crate they cannot use) |
| `x86_64-pc-windows-gnu` | pass | pass | none |
| `x86_64-apple-darwin` | pass | pass | none |
| `aarch64-apple-darwin` | pass | pass | same `raw-cpuid` unused warning |

The aarch64 passes are also the compile proof for the NEON
detection code in `cpu.rs`: the `is_aarch64_feature_detected!`
calls type-check for both aarch64 Linux and aarch64 macOS. They
prove nothing about runtime values on real ARM silicon.

One more check, test code included:

```
cargo check -p falcon-hardware --tests --target x86_64-pc-windows-gnu
cargo check -p falcon-hardware --tests --target aarch64-unknown-linux-gnu
```

Windows test check fails (exit 101) with exactly two errors,
both `cannot find unix in os` at the ungated
`std::os::unix::fs::symlink` calls in
`crates/falcon-hardware/src/gpu.rs` tests (lines 180 and 223 at
audit time). The library itself compiles for Windows; only the
test harness does not. The aarch64 Linux test check passes.
Fix shape for the Windows test gap: cfg-gate those two tests (or
the fake-sysfs helper) to `#[cfg(unix)]`, since the sysfs layout
they fake does not exist on Windows anyway.

Scope limits of this audit, stated plainly:

- `cargo check` type-checks; it does not link. Windows GNU and
  macOS linking (mingw, SDK frameworks) is not proven here and
  belongs to CI or a real machine.
- Only `falcon-hardware` and `falcon-core` were cross-checked.
  `falcon-backends` builds llama.cpp through CMake and bindgen,
  so cross-checking it in this VM would mostly prove the VM
  lacks cross C/C++ toolchains. Its portability is a CI question.
- The GUI (`gui/src-tauri`) and CLI (`apps/falcon-cli`) were
  grep-audited, not cross-compiled, in this round.

## aarch64 NEON reporting (gap 6, detection part)

`crates/falcon-hardware/src/cpu.rs` now reports aarch64 features
the same way x86_64 features are reported: runtime detection via
`std`, never `/proc/cpuinfo` flags.

- `ArmFeatures { neon, fp16, dotprod, i8mm, bf16, sve, sve2 }`,
  serde-serializable, all `false` by default and on every
  non-aarch64 host.
- `detect_arm_features()` uses
  `std::arch::is_aarch64_feature_detected!` under
  `#[cfg(target_arch = "aarch64")]`; the feature names were
  compile-verified against this rustc for both
  `aarch64-unknown-linux-gnu` and `aarch64-apple-darwin`
  (the old `asimdhp`/`asimddp` spellings are rejected by this
  rustc; `fp16`/`dotprod` are the accepted names).
- `ArmFeatures::reported()` and `simd_feature_report()` give one
  stable `(name, present)` reporting shape for x86_64, aarch64
  and unknown arches (empty list, nothing claimed).
- The x86_64 path is unchanged; host unit tests cover the report
  shape, serialization field names, and that detection matches
  `std` on the host arch (7 cpu tests pass on the VM host).

Integration gap, exact: `CpuFeatures` in
`crates/falcon-hardware/src/capabilities.rs` has only x86 fields,
so `detect_cpu()` and the serialized `HardwareProfile` still do
not carry NEON. This round owned `cpu.rs` only, so the wiring is
left for the coordinator: add the ARM fields to `CpuFeatures`
(or an `arm: ArmFeatures` field with `#[serde(default)]` for
old-profile compatibility), fill them in `detect_features()` /
`detect_cpu()`, re-export from `lib.rs`, and surface them where
AVX2 is surfaced today (CLI hardware output, GUI hardware view,
Engines page). Until then NEON is detected and reportable through
`cpu::detect_arm_features()` / `cpu::simd_feature_report()` but
not present in the profile JSON. Also note the CPU vendor/brand
on aarch64: no CPUID, and aarch64 `/proc/cpuinfo` normally has no
`vendor_id`/`model name`, so both report `unknown` on Linux ARM
and on macOS. That is honest, but a brand source per platform
(sysinfo brand, `/proc/cpuinfo` `Hardware`/`CPU implementer`
mapping, macOS sysctl) is still missing.

What NEON reporting does not prove: that ggml uses NEON well on
any specific chip, any tok/s number, or that a bundle runs on
ARM. llama.cpp's build defaults a non-native aarch64 Linux build
to `armv8-a` (see GPU section), which includes NEON; speed claims
need a real ARM machine.

## cfg gaps found by grep audit (VM-audit)

Exact locations at audit time. "Compiles, wrong at runtime" is
the common case: most Unix assumptions are plain path strings, so
cross `cargo check` passes while the feature silently degrades
or fails on the target. Line numbers will drift; symbols are
named so each gap can be re-found.

### Paths, home directory and random bytes (v0.0.9 portability core)

Closed in falcon-core and falcon-api, pending the cross checks
below; real Windows and macOS runs are still unverified and
labelled as such in the status table.

- One paths logic: `crates/falcon-core/src/paths.rs`
  (`data_dir_from`, `config_path_from`, `home_dir_from`,
  `redaction_candidates_from`, each taking a platform and a
  fixture `PathEnv` so unit tests pin every layout from any
  host). `config::default_data_dir()` and
  `config::default_config_path()` delegate to it, so the CLI
  and API pick it up with no call-site change, and tilde
  expansion uses the per-OS home (`USERPROFILE` on Windows).
  Layouts: Linux `$XDG_DATA_HOME/falcon` and
  `$XDG_CONFIG_HOME/falcon/config.toml` when those hold
  absolute paths (relative values ignored, per the XDG spec),
  else `~/.local/share/falcon` and `~/.config/falcon/config.toml`,
  byte-identical to the historical defaults when no XDG
  variables are set, empty-HOME quirk included. Windows data
  `%LOCALAPPDATA%\Falcon` (models are large and must not
  roam), config `%APPDATA%\Falcon\config.toml`, each falling
  back to the other AppData root, then the matching folder
  under the user profile, then `.falcon` for data and `None`
  for config. macOS data and config under
  `~/Library/Application Support/Falcon`. The
  `FALCON_DATA_DIR` override in `config::resolve_data_dir`
  is unchanged and still wins on every OS.
- Still open in the GUI: `gui/src-tauri/src/backend.rs`
  `config_path()` and `find_falcon_binary()` (`~/.local/bin/falcon`,
  plus a `~/workspace/falcon/target/release/falcon` dev path,
  then bare `falcon` on PATH with no `.exe` handling),
  `gui/src-tauri/src/accounts.rs`, `api.rs`, `session.rs` and
  `terminal.rs` still read `HOME` directly. The GUI crate does
  not depend on falcon-core yet; adopting `falcon_core::paths`
  there is the remaining half of this gap, owned outside the
  portability core round.
- Error redaction is no longer HOME-only:
  `crates/falcon-api/src/errors.rs` `redaction_paths()` takes
  the model dir plus `paths::redaction_candidates()` (home,
  user profile, `APPDATA`, `LOCALAPPDATA`, XDG bases, derived
  data and config dirs), longest first, and `redact_paths()`
  also matches the other separator style and, on Windows,
  case-insensitively.
- Random bytes: `paths::os_random_bytes()` reads
  `/dev/urandom` on Unix and calls `BCryptGenRandom` with
  `BCRYPT_USE_SYSTEM_PREFERRED_RNG` on Windows, linked
  against the system bcrypt library. No new dependency (see
  docs/DEPENDENCIES.md) and no predictable fallback: a
  platform with no wired source is an error. Admin token
  generation (`state.rs` `generate_token()`) and API key
  creation (`apikeys.rs` `random_bytes()`) both go through
  it, so the Windows hard failure is closed in code.
  `crates/falcon-history/src/lib.rs` `new_id()` still reads
  `/dev/urandom` with a time+pid fallback; predictable ids
  are fine for file names, not a pattern to copy for secrets,
  and it can adopt `os_random_bytes` when that crate is next
  touched.
- `raw-cpuid` is target-gated to `cfg(target_arch = "x86_64")`
  in `crates/falcon-hardware/Cargo.toml`, matching its use in
  `cpu.rs`, so aarch64 builds no longer compile it or warn
  about it. The compile-audit table above records the state
  before this gate.
- The ungated `PermissionsExt` mode assertion in
  `crates/falcon-api/src/apikeys.rs` tests is now
  `#[cfg(unix)]`. The ungated `std::os::unix::fs::symlink`
  calls in `crates/falcon-hardware/src/gpu.rs` tests and the
  same pattern in `apps/falcon-cli/src/mcp.rs` tests are
  outside this round's files and still break a Windows
  `--tests` check until gated.

Cross checks the coordinator must run before this section
counts as verified (VM-audit; linking and real runs belong to
CI or real hardware). From the repo root, with
`source ~/workspace/falcon-build-env.sh`:

```
cargo check -p falcon-core -p falcon-api -p falcon-hardware --tests --target x86_64-pc-windows-gnu
cargo check -p falcon-core -p falcon-api -p falcon-hardware --tests --target x86_64-apple-darwin
cargo check -p falcon-core -p falcon-api -p falcon-hardware --tests --target aarch64-apple-darwin
cargo check -p falcon-core -p falcon-api -p falcon-hardware --tests --target aarch64-unknown-linux-gnu
cargo test -p falcon-core paths::
cargo test -p falcon-api errors:: apikeys::
```

Expected: no `raw-cpuid` unused warning on either aarch64
target, no `cannot find unix in os` from falcon-api tests on
Windows (falcon-hardware tests will still fail that way until
the gpu.rs symlink tests are gated, which is a known,
separately owned gap, not a regression from this round), and
the fixture-env path tests green on the Linux host.

### Process control (Windows, partly macOS)

- `gui/src-tauri/src/terminal.rs`: terminal runs spawn
  `Command::new("/bin/bash")` with `-c`, `HOME` as cwd (fallback
  `/`), a Unix process group via `CommandExt::process_group(0)`
  and `killpg` for tree kill. The cfg fallbacks compile on
  Windows (direct-child kill only, no group), but `/bin/bash`
  does not exist there, so terminal control cannot start at all;
  it needs a Windows shell choice (PowerShell/cmd) and a Job
  Object for tree kill. The destructive-command denylist in the
  same file is Unix-shaped (`/bin`, `/etc`, `/dev/sd...`), so
  Windows paths and commands are not classified by it.
- `gui/src-tauri/src/backend.rs` `stop_owned_child()` shells out
  to `kill -TERM <pid>` before `child.kill()`. No `kill` command
  on Windows; the graceful-stop step silently does nothing and
  only the hard kill remains. macOS has `kill`, so this is
  Windows-only.
- `apps/falcon-cli/src/repl.rs`: SIGINT handling is
  `#[cfg(unix)]` libc `sigaction` plus raw `read`, with a
  `#[cfg(not(unix))]` fallback to `stdin().read_line()` and no
  handler. Compiles on Windows; Ctrl-C behaviour there is
  whatever the console does by default, untested.
- `crates/falcon-history/src/runs.rs` `lock_is_stale()`: pid
  liveness via `/proc/<pid>` is `#[cfg(target_os = "linux")]`,
  other OSes fall back to lock-file age. Correct shape, already
  cfg-gated; listed so the pattern is visible.
- `gui/src-tauri/src/lib.rs` uses the `ctrlc` crate with the
  `termination` feature for SIGTERM/SIGINT/SIGHUP. That crate
  maps to console control events on Windows, but the handler
  path has never run there.

### Hardware discovery (Windows, macOS, aarch64 Linux)

- `crates/falcon-hardware/src/gpu.rs`: GPU discovery reads
  `/sys/class/drm/card*` and the PCI sysfs dir behind it
  (vendor/device ids, driver symlink, AMD `mem_info_*` files).
  On Windows and macOS the directory does not exist, discovery
  returns an empty list with a warning, and the GUI would report
  no GPU on machines that have one. On aarch64 Linux it works
  only for DRM/PCI-shaped devices; most ARM SoC GPUs are platform
  devices, not PCI cards, so expect empty or partial results.
- `vulkan_loader_present()` checks three Linux library paths for
  `libvulkan.so.1` (one is the x86_64 multiarch dir). Windows
  (`vulkan-1.dll`) and macOS (MoltenVK) loaders are never found,
  so the flag is always false off Linux.
- `crates/falcon-hardware/src/cpu.rs`: vendor/brand from CPUID
  (x86_64 only) or `/proc/cpuinfo`; cache size from
  `/proc/cpuinfo` only. Off Linux x86_64 these degrade to
  `unknown`/`None`, never to invented values. Physical cores come
  from `sysinfo`, which supports all three desktop OSes.
- `crates/falcon-telemetry/src/diagnostics.rs`: RSS from
  `/proc/self/status`, open fds from `/proc/self/fd`. Both return
  `None` off Linux (honest), and their unit tests assert Linux
  values unconditionally, so the test suite would fail at runtime
  on Windows/macOS even though it compiles.
- `gui/src-tauri/src/api.rs` reads `/proc/meminfo` and
  `/proc/cpuinfo` for a hardware view; empty off Linux.
- `AccelApi` in `capabilities.rs` already has `Vulkan`, `Cuda`
  and `Metal` variants, but nothing in the workspace constructs
  any of them yet: `apis` is always empty, which is the honest
  state until a backend proves execution on that API.

### File permissions and test-only Unix code (Windows)

- Secret-file modes are `#[cfg(unix)]` `PermissionsExt` calls
  (`crates/falcon-api/src/apikeys.rs` atomic write,
  `apps/falcon-cli/src/mcp.rs`, `gui/src-tauri/src/accounts.rs`,
  `gui/src-tauri/src/vault.rs`), with `#[cfg(not(unix))]` no-ops.
  Compiles everywhere; on Windows the API key store, account
  files and vault file get default ACLs instead of 0600/0700.
  That is a real protection gap to close with ACLs or to state
  plainly in the Windows docs, not a cosmetic one.
- Test code that breaks a Windows test build: ungated
  `std::os::unix::fs::symlink` in
  `crates/falcon-hardware/src/gpu.rs` tests and the same
  `PermissionsExt` pattern in `apps/falcon-cli/src/mcp.rs`
  tests. The apikeys mode assertion was gated `#[cfg(unix)]`
  in the v0.0.9 portability core. `cargo check` without
  `--tests` passes; `cargo check --tests --target
  x86_64-pc-windows-gnu` is the command that would catch these
  in CI.
- `gui/src-tauri/src/icons.rs` runs `gtk-update-icon-cache` and
  `update-desktop-database` and writes under
  `/usr/share/applications` / hicolor icon dirs. Linux-desktop
  only; harmless if it fails quietly elsewhere, meaningless on
  Windows/macOS.

## GPU feature flags in llama-cpp-2 0.1.161 (gap 7, check only)

Read from the cargo registry cache copy of `llama-cpp-2` and
`llama-cpp-sys-2` 0.1.161 (the exact pin in
`crates/falcon-backends/Cargo.toml`). Nothing was wired in this
round; `falcon-backends` still declares `vulkan` wired and `cuda`
declared-but-empty, and has no `metal`/`rocm` feature.

Features `llama-cpp-2` 0.1.161 exposes (each forwards to the
same-named `llama-cpp-sys-2` feature): `cuda`, `cuda-no-vmm`,
`metal`, `rocm`, `vulkan`, `opencl`, `webgpu`, `mkl`, `mtmd`,
`openmp`, `static-openmp`, `dynamic-backends`, `dynamic-link`,
`system-ggml`, `system-ggml-static`, `llguidance`, `sampler`,
plus Android stdcxx variants. Default features are `openmp`,
`android-shared-stdcxx` and `common`; note FALCON depends on
`llama-cpp-2 = "=0.1.161"` without `default-features = false`,
so those defaults are on in current builds.

What the sys crate build script does with the GPU ones:

- `cuda`: defines `GGML_CUDA=ON` (and `GGML_CUDA_NCCL=OFF`;
  `cuda-no-vmm` adds `GGML_CUDA_NO_VMM=ON`). Needs the CUDA
  toolkit at build time and an NVIDIA GPU at runtime. Wiring
  `cuda = ["llama-cpp-2/cuda"]` is one line; proving it needs
  NVIDIA hardware, which does not exist here. Keep the empty
  feature and its honest comment until then.
- `rocm`: there is no feature literally named `hip`; `rocm`
  defines `GGML_HIP=ON`. Needs the ROCm/HIP toolchain at build
  time and a supported AMD GPU at runtime. Same rule: check
  done, wiring waits for hardware. AMD Linux users are served
  by Vulkan meanwhile, once Vulkan itself is proven.
- `metal`: the feature exists in both crates, but the sys build
  script never reads it. On Apple targets it links the
  Foundation, Metal, MetalKit and Accelerate frameworks
  unconditionally (except watchOS), and ggml's CMake defaults
  `GGML_METAL` to ON on Apple platforms. So a macOS build of the
  current pin most likely already compiles the Metal backend
  whether or not a FALCON `metal` feature exists; the feature
  flag would be a label, not a switch. That makes the honest
  sequence: first macOS CI build, check whether the Metal
  backend is in the binary and whether offload runs, then decide
  what a FALCON-level flag should mean (possibly forcing
  `GGML_METAL=OFF` for a CPU-only build). Do not add a `metal`
  feature that implies control it does not have.
- `vulkan`: defines `GGML_VULKAN=ON`, links `vulkan-1` on
  Windows (needs `VULKAN_SDK`) and `vulkan` elsewhere. Already
  wired in `falcon-backends`; runtime proof on the ThinkPad
  Intel iGPU is still the open item (ThinkPad label).
- `opencl` / `webgpu`: exposed (`GGML_OPENCL=ON`; WebGPU only on
  Emscripten). Not relevant to the desktop matrix now; listed so
  nobody re-checks from scratch.
- aarch64 CPU note from the same build script: a non-native
  aarch64 Linux build defines `GGML_CPU_ARM_ARCH=armv8-a` (NEON
  baseline, no dotprod/i8mm kernels) unless `dynamic-backends`
  is on, in which case ggml builds armv8.0 to armv9.2 variants
  and dispatches at load time. Which of those FALCON ships is a
  packaging decision for the first ARM build; NEON reporting
  above is how the GUI can later show what the host could use.

Rule restated from the candidate list, still in force: a feature
flag is not support. Support is a measured run on that hardware,
recorded here with its label.
