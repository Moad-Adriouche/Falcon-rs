# FALCON.rs - VISION_SPIKE

Spike result for v0.0.7 point S2 (vision plumbing), checked
2026-12-15 against the cargo cache copy of the pinned binding.
Question: does llama-cpp-2 0.1.161 expose llama.cpp libmtmd
(the multimodal library that loads an mmproj projector), or
does FALCON need its own FFI, a sidecar binary, or a binding
upgrade before vision work can start?

## Answer

Yes, it exposes it. No FFI of our own, no sidecar, and no
binding upgrade are needed for the first vision build. What is
missing is one Cargo feature flag in `falcon-backends` and the
backend code that calls it. Neither is in this spike; the
registry pair plumbing that landed with it is described at
the end.

## Evidence

Checked in
`~/.cargo/registry/src/index.crates.io-*/llama-cpp-2-0.1.161/`
and the matching `llama-cpp-sys-2-0.1.161/`, the exact versions
pinned in `crates/falcon-backends/Cargo.toml` and `Cargo.lock`.

- Feature flag: `llama-cpp-2` has `mtmd = ["llama-cpp-sys-2/mtmd"]`.
  It is off by default and FALCON does not enable it yet
  (`falcon-backends` features are `cuda` and `vulkan` only).
- Safe wrapper: `src/mtmd.rs`, about 1040 lines, gated behind
  `#[cfg(feature = "mtmd")]` in `src/lib.rs`. The module header
  warns the API is experimental and subject to breaking
  changes, which matches upstream. The exact pin is what makes
  that acceptable.
- Sys layer: `llama-cpp-sys-2/build.rs` handles the feature end
  to end. With `mtmd` on it adds `wrapper_mtmd.h` to the
  bindgen allowlist (`mtmd_.*`), sets `LLAMA_BUILD_MTMD=ON` for
  the vendored llama.cpp build, and links the result. The
  vendored tree carries `tools/mtmd/` (clip.cpp and friends),
  so nothing extra is downloaded at build time.
- API surface that matters for FALCON:
  - `MtmdContext::init_from_file(mmproj_path, &LlamaModel, &MtmdContextParams)`
    loads the projector against an already loaded language
    model. This is exactly the pair shape the registry now
    stores.
  - `support_vision()`, `support_audio()`,
    `decode_use_non_causal()`, `decode_use_mrope()` report what
    the loaded pair needs. M-RoPE and non-causal decode are the
    two places where vision generation differs from the text
    path, and both are queryable instead of guessed.
  - `MtmdBitmap::from_image_data(nx, ny, rgb_bytes)` takes raw
    pixels, so a screenshot frame does not need an image codec
    round trip. `from_file` and `from_buffer` exist for encoded
    images.
  - `MtmdContext::tokenize(...)` splits text plus bitmaps into
    chunks (media marker `<__media__>` by default), and
    `MtmdInputChunks::eval_chunks(...)` encodes and decodes
    them into the llama context, returning the new `n_past`.
    After that, generation is the existing sampler loop.
  - Typed errors (`MtmdInitError`, `MtmdBitmapError`,
    `MtmdTokenizeError`, `MtmdEncodeError`, `MtmdEvalError`)
    instead of bare codes.

## What this does not prove

- It was read, not compiled or run. Enabling the feature
  changes the vendored llama.cpp build (more C++ to compile,
  a bigger binary) and that build has not happened yet. First
  step of the vision build point is `mtmd` on, full build,
  size delta recorded.
- No vision pair has been downloaded (that needs user
  approval, as with every model), so no projector has been
  loaded, no frame encoded, and no latency or grounding number
  exists. Pair sizes in the v0.0.7 candidates are published
  file sizes, not measurements.
- The wrapper being safe Rust does not make the pair matched.
  A projector built for a different language model will fail
  at `init_from_file` or produce garbage; FALCON must surface
  that as a plain error, and the suggestion table must only
  offer known-good pairs.

## Registry pair plumbing (landed with this spike)

In `crates/falcon-models`, so the backend work has something
to load:

- A registry record carries an optional `projector_path`
  (serde default, skipped when absent). Registry files written
  before pairs existed load unchanged as text-only models, and
  saving them back does not invent the field.
- A projector is never a loadable record. `discover` skips
  mmproj files, `register` refuses them with a plain error,
  and a projector registered as a model by an old registry
  file is skipped on load with a warning. Detection is the
  GGUF header (`general.architecture = "clip"`) or an `mmproj`
  file name, either signal alone.
- Pairing is explicit: `register_pair`, `attach_projector`,
  `detach_projector` on both the registry and the manager.
  Validation refuses a language model as projector, a
  projector as language model, a missing projector file, and
  a projector already owned by another model. Discovery never
  guesses which model a stray projector belongs to.
- `remove` deletes both files and reports both halves
  (`projector_bytes_freed`, `total_bytes_freed`), including
  the stale-entry case where the projector file is already
  gone. It refuses when a hand-edited registry points the
  projector at another model's file.
- Size accounting prices the pair: `pair_size_bytes()` on the
  record, and the manager's estimator inputs add the projector
  file size to the model file size, so the memory planner
  cannot admit a pair by pricing only half of it.
- Loading a paired model is still text-only until the backend
  point lands, and the load path logs that plainly instead of
  letting a paired model look vision-capable.

Still missing, owned by later points: pull both files or
neither, GUI pair display, API content-part image input, the
`mtmd` feature and backend vision path, and a downloaded pair
to prove any of it.

## Observe and describe groundwork (v0.0.9 point S4, VM-safe half)

Landed in `crates/falcon-control/src/observe.rs`, with tests in
`crates/falcon-control/tests/observe.rs`. This is the
deterministic core between a captured frame and a vision pair.
It is plumbing, proven against mocks only, and it does not
enable the `mtmd` feature, download a pair, capture a screen,
read an accessibility tree, or expose anything through the API.

What it does:

- `ObserveSession` wraps the S3 `CaptureSession`, so explicit
  user start, platform consent, expiry (idle and wall clock),
  pause, kill, frame budgets, redaction zones, retention
  decisions, and history without image bytes are reused, not
  reimplemented. A model request, an API request, or a schedule
  cannot start one; that refusal is in code, not convention.
- Clean refusal when no pair is installed. The pair check runs
  before the frame source is touched, so a screen is never
  captured for a model that cannot see it, no frame budget is
  spent, and the session stays alive for a retry. The refusal
  text is plain language, carries the caller-supplied tier
  suggestion when there is one, and states that nothing is
  downloaded automatically. A text model is never asked to
  pretend it can see. An invalid pair (empty ids, a model as
  its own projector) refuses the same way.
- `VisionDescriber` is the backend boundary. It reports the
  installed pair or `None`, and describes a `DescribeRequest`
  carrying frame metadata, the sanitized element list, and the
  user question. No pixels cross this boundary: the GUI hands
  pixels to the real backend directly, so they cannot be
  logged, persisted, or replayed through this crate.
  `MockVisionDescriber` is the only implementation here; its
  text says no model saw the frame, and its fixed synthetic
  timings are flagged as mock on the observation and in
  history.
- AT-SPI-like element list types: closed `ElementRole` set with
  `from_atspi_role` mapping (unknown platform roles stay
  `Unknown`), element ids, labels, bounds in screenshot pixels,
  enabled and focused flags. There is no value field by design.
  Validation refuses zero-size, negative, off-frame, and
  duplicate-id elements, caps the list at 256, truncates labels
  at 128 characters, and drops password fields and elements
  touching a redaction zone before the describer runs, labels
  included. `mock_element_fixture` is the deterministic
  labelled fixture for a 1280x720 frame, password field
  included so the drop rule is always exercised.
- Timing fields per step: caller-measured capture ms, backend
  vision encode ms and decode ms plus decode tokens where the
  backend can separate them, total ms, and a decode tokens per
  second helper that stays `None` without a measured decode.
  Absurd timings and malformed descriptions kill the session,
  like a malformed frame in S3. If the session expires during
  the describe, the answer is discarded.
- Coordinate fallback labelling. `CoordinateMode` says whether
  element ids were available or the answer is vision only.
  A proposed target is validated against the exact frame:
  element ids must exist in the filtered list and resolve to
  the element centre; raw coordinates must be in-frame and
  outside every redaction zone and are labelled "vision
  coordinates (fallback, unverified)" wherever they surface.
  A hallucinated id or a redacted or off-frame point drops the
  target with a visible refusal reason and keeps the answer,
  which is the failure shape the grounding harness needs to
  score. Nothing here executes a target; injection is S5.
- History is the S3 record shape, merged capture and observe
  records in time order: frame hash, counts, retention verdict,
  mock or real describer. No image bytes, no window titles, no
  element labels, no question text, no description text.

Proven versus mock versus gated:

- Proven by the test suite design (coordinator runs it; this
  groundwork was not compiled by its author under the
  serialized-build rule): no-pair and invalid-pair refusal
  before capture, user-started-only, denylist and vault refusal
  before describe, mock describe with labelled timings and
  element grounding, vision-coordinate fallback labelling,
  hallucinated and redacted target dropping, redacted and
  password element dropping, history free of labels, question,
  answer, and image bytes, element bounds validation before
  the describer runs, expiry before and during describe,
  describer failure and malformed output killing the session,
  question caps, pause and kill delegation.
- Mock only: the frame source, the describer, its timings, and
  the element fixture. No frame was captured, no tree was read,
  no pair was loaded, and no latency or grounding number
  exists.
- ThinkPad-gated: real portal capture feeding this core, a real
  AT-SPI tree converted into screenshot space, frame latency at
  the 16 GB tier, and any claim about a real pair describing a
  real screen.

Exact next step, owned by falcon-backends, not done here:

1. Enable the feature in `crates/falcon-backends/Cargo.toml`:
   add `mtmd = ["llama-cpp-2/mtmd"]` to `[features]` (whether it
   joins `default` is a size decision for that point), full
   build, binary size delta recorded in the ledger.
2. At paired model load, call
   `MtmdContext::init_from_file(projector_path, &model, params)`
   and surface a mismatched pair as a plain error; a paired
   model stops logging that it is text-only, or says why not.
   Price the pair through the existing `pair_size_bytes`.
3. Implement `VisionDescriber` on the backend and GUI side:
   report the registered pair or `None`, build the bitmap from
   the raw frame pixels the GUI holds
   (`MtmdBitmap::from_image_data`), tokenize with the media
   marker, `eval_chunks`, then the existing sampler loop,
   reporting real encode and decode timings. Redaction must
   already be applied to the pixels by the capture path before
   this runs.
4. Only then, with a user-approved pair download (both files or
   neither, known-good pairs only in the suggestion table),
   prove a real describe and record latency. API `image_url`
   input is a separate decision in falcon-api and stays a clear
   400 until that point takes it; control observe never goes
   behind an API route or key scope.
