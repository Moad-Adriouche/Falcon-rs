# Phase 5 Report - Model Management System

**Date:** 2026-12-02
**Author:** FALCON.rs contributors
**Status:** Complete, verified with a real model 2026-12-02 (see Gate)

## What was built

New crate `crates/falcon-models` (v0.1.0), wired into the workspace and the CLI:

- `src/manager.rs` - the lifecycle state machine: Discovered -> Registered -> Loading -> Loaded -> Running -> Unloading -> Unloaded, with Failed from Loading/Running. Every transition is checked; anything else is a `Lifecycle` error naming the states. Rules as specified: no unloading a Running model, no generation against a non-Loaded model, a Failed model keeps its error and retries only via an explicit load. State is runtime-only.
- `src/loader.rs` - loads/unloads through a backend: picks one with the selector, calls it, reports success or failure. Owns no model state.
- `src/registry.rs` - discovers `*.gguf` files under the model dir, register/unregister (duplicate name is an error), persists to `<data dir>/registry.toml`. The file stores metadata only (name, path, format) - never weights, never state. A missing file means an empty registry; entries whose file is gone are skipped on load.
- `src/metadata.rs` - metadata from a file: path, name, format, size, architecture, quantization, context length. Only what the file reliably provides; missing keys are `None`, not errors.
- `src/formats.rs` - format identification from magic bytes (`GGUF`), not file names. Unknown magic is an error naming the bytes.
- `src/gguf.rs` - GGUF header reading over `gguf-rs-lib` **=0.3.9** (pinned exact; current version, verified via cargo search; Phase 0 vetted 0.3.2). Reads `general.architecture`, `{arch}.context_length`, `general.file_type` (mapped to a label for known values only), `general.name`. Invalid files return errors, never panic.

CLI: `falcon models list` (discovered + registered, with state), `falcon models inspect <model>` (metadata from the header), `falcon models load <model>` (loads through the manager, then unloads on exit - the CLI is one-shot, persistent serving comes with the API in Phase 9), `falcon models unload <model>`. A model is a name (file stem) or a path. The registry is saved after a load.

## Decision settled in this phase (D-05)

The model-directory default is `~/.local/share/falcon/models` (XDG data dir), overridable via config `model_dir`. It was already the default in `falcon-core` since Phase 1; D-05 is now recorded as decided, no new default invented.

## Correction found during implementation

Discovery failed the whole command when one `.gguf` file in the directory was invalid (bad magic aborted `list`/`inspect`/`load` for every model). Fixed: discovery skips bad files with a warning and carries on. Found by running the CLI against a directory holding a good synthetic GGUF next to a bad one.

## Corrections found by real-model testing (2026-12-02)

- `general.file_type` labels were wrong. The table in `gguf.rs`
  mapped 8 to Q4_K_M and 15 to Q5_K_S; the real file (type 15) was
  reported as Q5_K_S while its name says Q4_K_M. Checked against
  `llama_ftype` in llama.cpp's own `llama.h`: 8 is Q5_0, 15 is
  Q4_K_M, and most other values were shifted too. The table now
  matches llama.h exactly (0-3, 7-32, 36-41; removed values 4-6,
  33-35 map to no label). Covered by `file_type_labels_match_llama_cpp`
  and the corrected synthetic-header tests. `falcon models inspect`
  now reports Q4_K_M for the Qwen file.
- `falcon models load` failed the second time with "already
  registered": the CLI registers unconditionally, and the manager
  treated any already-registered record as an error. Registering
  the same file at the same path is now a no-op in states
  Registered/Failed/Unloaded, so a model loads as many times as
  needed; a different file under the same name, or registering
  while loaded, is still an error. Covered by the updated
  `unregister_refuses_loaded_models` test.

## Tests

25 new tests at implementation time (99 total then, 2 ignored); real-model testing added one more, `file_type_labels_match_llama_cpp`, so the workspace now has 100 tests, 2 ignored:

- Formats: GGUF magic recognised, other magic rejected with the bytes named, empty/missing file errors.
- GGUF header: synthetic valid v3 header parses (architecture, context, file type label), missing keys are `None`, non-GGUF and missing files are errors.
- Registry: discover finds only `*.gguf`, missing dir is empty, duplicate registration, non-model rejected, save/load round trip (metadata only), load skips entries whose file is gone.
- Manager: full lifecycle with the mock backend (Discovered -> Registered -> Loaded -> Running -> Loaded -> Unloaded -> reload), every invalid transition rejected (checked per state, including unload of Running), load failure marks Failed and keeps the error (and a retry after restoring the file succeeds), unregister refuses loaded models.
- Loader: mock round trip, missing-file load fails cleanly.
- Real-model test (`crates/falcon-models/tests/real_model.rs`): discover/inspect/load/unload, `#[ignore]`d, driven by `FALCON_TEST_MODEL`.

## Verification (this VM, 2026-12-02)

```text
cargo fmt --all -- --check   # pass
cargo check --workspace      # pass, no warnings
cargo test --workspace       # 99 passed, 2 ignored, 0 failed

falcon models list
# (empty model dir) no models found.

# Temp dir with a synthetic valid GGUF header + a bad .gguf file:
falcon --config <cfg> models list
# tiny-llama-q4_k_m [discovered]

falcon --config <cfg> models inspect tiny-llama-q4_k_m
# format gguf, size 160 B, architecture llama, quantization Q4_K_M, context 4096 tokens

falcon --config <cfg> models inspect not-a-model
# error: unknown format (magic bytes [4e, 4f, 50, 45], expected GGUF)

falcon --config <cfg> models load tiny-llama-q4_k_m
# error: llama.cpp failed to load model ...: null result from llama cpp (exit 1)
# (0-tensor synthetic header: valid GGUF, not a loadable model - the error path is what is verified)

falcon --config <cfg> models load nope
# error: unknown model 'nope' (no such file or registered name) (exit 1)

falcon --config <cfg> models unload tiny-llama-q4_k_m
# error: invalid model transition: Discovered -> Unloading (exit 1)
```

## Gate

Discover, inspect, load, and unload a real local GGUF model through FALCON: **proven 2026-12-02** with Qwen2.5-0.5B-Instruct Q4_K_M from Hugging Face (491,400,032 bytes, GGUF v3, qwen2, context 32768). `falcon models list` discovers it, `inspect` reads the header, `load` loads it through llama-cpp and unloads cleanly, and the ignored integration test (`FALCON_TEST_MODEL=... cargo test -p falcon-models -- --ignored`) passes. Real-model testing also caught two bugs, both fixed and covered by tests (see "Corrections").

## Not done / open

- Persistent loaded state across processes: out of scope until the API server (Phase 9); the CLI loads and unloads in one invocation.
- D-05 decided. Remaining open items: API admin-endpoint auth (D-06, before Phase 9), telemetry storage (D-07, Phase 11).
