# Astrolabe

Standalone installer for FALCON. Tauri 2 app, blurry (frosted)
glass, language first (English, Arabic with RTL, French), real
hardware scan through the shared `falcon-hardware` crate, engine
and model choices, install location or portable mode, privacy
note, and a summary with the exact install plan.

Status: version 0.0.7. On Linux the per-user, portable and
custom modes really install, with progress events in the wizard
and a finish screen that reports exactly what landed where.
System-wide mode is shown disabled with its reason; this build
never asks for administrator rights. Windows and macOS installs
are not executable yet and the plan says so.

What an install does, and does not do:

- Copies a `payload/` folder bundled next to the Astrolabe
  executable (or pointed to by `FALCON_ASTROLABE_PAYLOAD`) into
  `<install>/app/`, preserving executable bits. Symlinks and
  special files in the payload are refused.
- When no payload is bundled, lays down a clearly labelled
  placeholder structure instead: a stub script that explains
  itself, a README, and `payload_kind: "placeholder"` in the
  config. The wizard names the placeholder before and after
  installing, and Launch stays disabled for it.
- Creates `<install>/data/` (with `data/models/`), writes
  `<install>/install.json` carrying the language choice, engine,
  model choice and paths, creates a desktop entry (per-user
  applications folder, or inside the folder in portable mode),
  and generates `<install>/uninstall.sh`. The script keeps
  `data/` by default (`--keep-data`); `--remove-data` removes
  everything. It refuses to run without the Astrolabe marker in
  `install.json`.
- Downloads nothing. A chosen model is recorded in the config
  (`model_download: "pending"`) for FALCON to download on first
  run, with the consent given in the wizard.
- Builds the whole tree in a staging folder next to the target,
  verifies the copy (file and byte counts, readable config,
  executable uninstall script), then renames it into place. A
  previous Astrolabe install is held in a backup folder until
  the desktop entry lands, its `data/` is preserved across the
  reinstall, and any failure rolls back to the previous state.
  A folder holding someone else's files is refused untouched.
  System folders, the home folder itself and relative paths are
  refused as targets.

Layout:

- `src-tauri/` Rust shell. Commands: `scan_hardware`,
  `install_defaults`, `build_install_plan`, `execute_install`
  (emits `astrolabe://install-progress`), `launch_installed`.
  Scan logic in `src/scan.rs`, plan validation in `src/plan.rs`,
  execution in `src/install.rs`. Unit tests plus
  `tests/install_flow.rs` run entirely in throwaway folders with
  injected paths, never a real home directory.
- `frontend/dist/` static SPA, no build step, zero external
  requests. Open `index.html` in a browser for a labelled
  preview with sample scan data; Install is disabled there.
  Inside Tauri the same screens use the real scan and, on Linux,
  the real install.

Proven in the sandbox: the full install flow above (placeholder
and payload, all three modes, desktop entry, config language,
uninstall keep-data and remove-data, rollback on injected
failure, reinstall data preservation) by the Rust test suite.
Not yet proven on a real distro: desktop entry pickup by real
desktop environments, a real bundled GUI payload end to end, and
launching FALCON from the finish screen on target hardware.

See `../docs/ASTROLABE.md` for the original design and per-OS
packaging plan; its T1 status section predates this install
execution.
