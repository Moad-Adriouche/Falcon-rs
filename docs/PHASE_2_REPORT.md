# FALCON.rs - PHASE 2 REPORT

**Phase:** 2 - Hardware Detection Engine
**Status:** Completed (on this VM; target-ThinkPad verification deferred - see §7)
**Date:** 2026-12-02

---

## 1. Implemented

- `falcon-hardware` (v0.1.0): `capabilities.rs` (`HardwareProfile`, `CpuCapabilities`, `CpuFeatures`, `MemoryCapabilities`, `GpuCapabilities`, `GpuVendor`, `AccelApi`), `cpu.rs`, `memory.rs`, `gpu.rs`, `detection.rs` (`detect() -> HardwareProfile`), `lib.rs` (+ `format_bytes`).
- CPU detection: vendor/brand via `raw-cpuid` (`get_vendor_info`, `get_processor_brand_string` - the v11 API; the v10 `get_extended_function_info` name does not exist in raw-cpuid 11.6.0), fallback to `/proc/cpuinfo`; features via `std::is_x86_feature_detected!` as the authority; logical cores via `available_parallelism`, physical cores via `sysinfo::System::physical_core_count`; cache size from `/proc/cpuinfo`.
- Memory detection: `sysinfo` (`refresh_memory` before read; total/available/used/free, swap total/used).
- GPU discovery: Linux `/sys/class/drm/card*` + PCI device dirs (`vendor`/`device` hex IDs, `mem_info_vram_total` / `mem_info_gtt_total` when present - AMD only in practice). Integrated GPUs report `dedicated_memory_bytes: None`; shared memory is never reported as VRAM. `apis` stays empty until Phase 10 proves real GPU execution. No GPU / unreadable DRM = empty list + `tracing::warn!`, never a startup error. No external command is spawned and no inference backend is initialised.
- CLI: `falcon hardware` (human-readable) and `falcon hardware --json` (pretty JSON of the same profile).

## 2. Files changed

Created:

```text
crates/falcon-hardware/Cargo.toml
crates/falcon-hardware/src/lib.rs
crates/falcon-hardware/src/capabilities.rs
crates/falcon-hardware/src/cpu.rs
crates/falcon-hardware/src/memory.rs
crates/falcon-hardware/src/gpu.rs
crates/falcon-hardware/src/detection.rs
docs/PHASE_2_REPORT.md
```

Modified:

```text
Cargo.toml            (member + sysinfo/raw-cpuid workspace deps)
Cargo.lock            (sysinfo 0.39.6, raw-cpuid 11.6.0, and their deps)
README.md             (Phase 2 status, hardware usage)
apps/falcon-cli/Cargo.toml   (falcon-hardware + serde_json deps)
apps/falcon-cli/src/main.rs  (hardware subcommand)
```

Removed: none.

## 3. Architecture

As proposed in Phase 0 (`ARCHITECTURE.md` §5.1). One correction from implementation: raw-cpuid 11 renamed the brand-string API - `CpuId::get_processor_brand_string()` is now a direct method; the plan's assumed `get_extended_function_info().processor_brand_string()` does not exist. Feature detection does not use raw-cpuid at all (std is the authority), so the crate is only a vendor/brand source.

## 4. Dependencies

Added (resolved versions from `Cargo.lock`):

| Crate | Version | Purpose |
|---|---|---|
| `sysinfo` | 0.39.6 | RAM/swap + physical core count |
| `raw-cpuid` | 11.6.0 | CPU vendor + brand string only |

## 5. Tests

```bash
cargo check --workspace        # pass, no warnings
cargo test --workspace         # pass: 37 tests total (25 from Phase 1 + 12 new), 0 failed
cargo fmt --all -- --check     # pass
```

New tests (12): CPU detection sane values; feature detection matches `std::is_x86_feature_detected!`; this VM has AVX2+FMA (host assertion, documented as such); memory sanity (total > 0, available/used ≤ total, swap used ≤ swap total); Intel iGPU fake-sysfs (no dedicated VRAM reported); AMD fake-sysfs (VRAM + GTT read when present); missing DRM dir → empty list, not an error; `card0-VGA-1` connector entries ignored; `detect()` succeeds on a CPU-only machine; profile JSON round-trip; `format_bytes` units.

Real run on this VM (`cargo run -q -p falcon-cli -- hardware`):

```text
CPU
  vendor:         AuthenticAMD
  brand:          AMD EPYC 9D25 126-Core Processor
  logical cores:  4
  physical cores: 4
  cache size:     1.00 MiB
  features: SSE/SSSE3/SSE4.1/SSE4.2/AVX/AVX2/FMA/F16C/AES/POPCNT/AVX-512F/BW/DQ/VL/BMI1/BMI2: yes (all)
Memory
  total:     7.75 GiB
  available: 1.16 GiB
  used:      6.59 GiB
  free:      238.79 MiB
  swap:      1024.00 MiB total, 470.38 MiB used
GPUs
  none detected (no GPU, or GPU enumeration found nothing).
  FALCON runs CPU-only on this machine.
```

Cross-checked against Phase 0 audit (`/proc/cpuinfo` flags include avx2/fma/avx512; `free -h` showed 7.7 GiB total). `hardware --json` prints the same profile as JSON (exit 0).

## 6. Performance

No performance data - detection runs once at startup and is not on any inference path. No benchmark is claimed.

## 7. Remaining issues

1. **Target hardware not verified.** The acceptance criterion "must start on the target ThinkPad" cannot be proven here: this VM is an AMD EPYC with no GPU, not an i5-8350U / UHD 620 / 16 GB. The UHD 620 path (Intel iGPU → `dedicated_memory_bytes: None`, shared memory unknown) is covered by a fake-sysfs test, not by a real Intel GPU. Run `falcon hardware` on the real ThinkPad before claiming Phase 2 acceptance for the target.
2. **GPU name is PCI-ID-based** (`Intel (8086:5917)`), not a marketing name - there is no PCI ID database in the crate. Acceptable for Phase 2; a name database is a polish item, not a gate item.
3. **Cache size is a single reported number** from `/proc/cpuinfo`, not an L1/L2/L3 breakdown. raw-cpuid exposes cache parameters, but wiring them in was deferred - the single number is what the plan's acceptance needs.
4. **Low free memory on this VM** (1.16 GiB available at run time) is a host condition, not a FALCON bug - but it reinforces the Phase 4 warning: check RAM before building llama.cpp here.

## 8. Acceptance criteria

| Criterion (Phase 2) | Result |
|---|---|
| `cargo check / test / fmt --check` pass | **Passed** (37 tests) |
| CPU detection (arch, brand, cores, AVX2, FMA) | **Passed** on this host |
| Memory reporting (total/available/used) | **Passed** on this host |
| GPU absence handled, no crash | **Passed** (empty list, CPU-only message) |
| GPU enumeration failure handled | **Passed** (fake missing-dir test + warn, not error) |
| Shared vs dedicated GPU memory distinguished | **Passed** (fake-sysfs Intel + AMD tests) |
| `falcon hardware` reports without initialising inference | **Passed** |
| Starts on the target ThinkPad without a dedicated GPU | **Not tested here** - target hardware unavailable in this VM; must be run on the real machine |

## 9. Next phase

Phase 3 - Backend Abstraction and Selection (`falcon-backends`): finalise the `InferenceBackend` trait (D-02), registry, selector (model → hardware → availability → memory → workload → capabilities; never "GPU exists ⇒ GPU backend"), capability + health reporting, CPU fallback, mock backends. No real model is loaded in Phase 3.
