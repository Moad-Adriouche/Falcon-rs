# FALCON Desktop GUI v0.0.3

Tauri 2 app shell for the FALCON desktop GUI, with accounts,
auto backend lifecycle, Phase 2 backend wiring, and an
integrated terminal. v0.0.1 was never committed; v0.0.2 was the
first committed version and includes all v0.0.1 fixes. v0.0.3 is
the current version: bug fixes, performance, and packaging work
on top of v0.0.2, with no new pages.

## Run it

```sh
cd src-tauri
cargo run
```

Needs the Tauri 2 system libraries on Linux (webkit2gtk 4.1, GTK 3,
appindicator, librsvg). On Ubuntu:

```sh
sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev \
  libayatana-appindicator3-dev librsvg2-dev patchelf
```

## Installable bundles (.deb, .rpm, pacman, .AppImage, Flatpak)

```sh
cd src-tauri
cargo tauri build
```

Run `sh scripts/generate-assets.sh` from the project root first if the
generated icon PNGs are missing (they are generated, not committed):
it builds the bundle icons from `assets/brand/svg/falcon-glass-dark.svg`
with `cargo tauri icon` and the 10 runtime window-icon renders from
the SVGs with rsvg-convert.

Bundles land in `src-tauri/target/release/bundle/`: `deb/`, `rpm/`,
`pacman/` (a tarball with PKGBUILD and .SRCINFO for the AUR), and
`appimage/`. A Flatpak manifest lives in `packaging/flatpak/`.
`packaging/README.md` is the packaging reference: dependency names
per distro, the Flatpak sandbox decisions, and what is not verified
yet on Fedora, Arch, and in the sandbox. .exe, .app, and .hap are
later rounds.

### Packaging notes (v0.0.3)

Release binaries are stripped of their symbol table
(`strip = "symbols"` in `src-tauri/Cargo.toml`, and in the falcon
workspace root `Cargo.toml` for the CLI). That is about 5 MB off
`falcon-gui` and about 2.3 MB off `falcon`. Debug builds keep
symbols. To keep a symbols copy of a release build for debugging,
build once with stripping off and copy the binary aside before the
normal build overwrites it:

```sh
CARGO_PROFILE_RELEASE_STRIP=false cargo build --release
cp target/release/falcon-gui /tmp/falcon-gui.with-symbols
```

The AppImage carries a full WebKitGTK, so it is far bigger than the
.deb. `scripts/slim-appimage.sh` trims the AppDir linuxdeploy
produces: duplicated soname copies in `usr/lib` become symlinks
(about 19 MiB uncompressed), and the per-library copyright files
under `usr/share/doc` plus the `girepository-1.0` typelibs go away
(about 4.6 MB more). Measured on the v0.0.2 AppDir: 274,015,159
bytes down to 249,434,572 uncompressed. The packed AppImage only
shrank by about 0.9 MB (84,232,696 to 83,319,288 bytes in the same
test), because squashfs already deduplicates identical files; the
win is mostly in extracted size. Stripping the GUI binary is the
bigger packed-size saving. Tauri has no hook between AppDir creation and
packing, so the order is build first, then slim and repack:

```sh
scripts/build-appimage.sh
```

That one script builds, slims, repacks, and fails if the AppImage
is over the size ceiling (88 MiB by default). `--skip-build` slims
and asserts an existing bundle, `--check-only` only asserts the
size. The manual steps it replaced were build, then
`slim-appimage.sh --check`, then `slim-appimage.sh --repack`.

GStreamer stays. The GUI plays no audio or video and
`bundle.linux.appimage.bundleMediaFramework` is false, so no media
framework or asset plugin is bundled, but `libwebkit2gtk` links ten
`libgst*` libraries directly and the loader needs them present
before any page loads. The script checks this itself and refuses to
drop them while a shipped binary needs them.

## Layout

- `frontend/dist/` is the frontend, a plain static SPA. `index.html`
  is a copy of the FALCON Desktop GUI Prototype, live build 2322cfe1:
  sidebar 240px/68px, 10 pages, 3 overlays plus confirm dialog, liquid
  glass (SVG/canvas refraction), Tokyo Night dark, Zap composer, red
  destructive pills. The fidelity checklist is
  `../falcon-gui/audit.md` (338 items); the verbatim copy plus the
  documented adaptations below is what guarantees nothing is forgotten.
- `src-tauri/tauri.conf.json` points at `../frontend/dist` and opens a
  1440x900 window. No frontend build step. Bundle targets are
  `["deb", "rpm", "pacman", "appimage"]`; see `packaging/README.md`.
- `src-tauri/src/main.rs` is a thin entry point.
  `src-tauri/src/lib.rs` holds the Tauri setup.
  `src-tauri/src/commands.rs` holds the Tauri commands.
  `src-tauri/src/app_info.rs` holds plain app metadata with no Tauri
  dependency. `src-tauri/src/icons.rs` holds the desktop icon logic
  (plain std plus serde_json and the image crate, no Tauri types).
- `assets/brand/` holds the official logo sources.
  `assets/brand/svg/` holds the 10 desktop icon styles as real vector
  SVGs with transparent backgrounds (bird traced once from the flat
  original, same path reused). `src-tauri/resources/brand-svg/` and
  `src-tauri/resources/brand-png/` are the copies bundled with the app;
  the PNGs are 512px renders generated from the SVGs by
  `scripts/generate-assets.sh` (rsvg-convert) for the runtime window
  icon, and are not committed. `frontend/dist/assets/brand/svg/` is
  the copy the Settings picker shows.

## Design note: built for a future switch

Tauri is the choice for now. If a pure-Rust framework that supports
liquid glass appears later, the app switches to it. That is why the
Tauri-specific code is isolated: setup in `src-tauri/src/lib.rs`,
commands in `src-tauri/src/commands.rs`, icon logic in
`src-tauri/src/icons.rs`, and the frontend stays a plain static SPA
with no Tauri-only dependencies in its own logic. The only Tauri touch
points in the frontend are the bridge shim (below), the icon picker
script, and the `withGlobalTauri` setting in `tauri.conf.json`.

## App icon and desktop icon picker

- The bundle icon (`src-tauri/icons/icon.png` plus 128/32px sizes) is
  the dark glass tile style, generated from
  `assets/brand/svg/falcon-glass-dark.svg` with `cargo tauri icon`
  (see `scripts/generate-assets.sh`). The bird in that SVG was traced
  to a polygon (silhouette IoU 0.972 vs the original mark, eye hole
  preserved) from `assets/brand/falcon-icon-white-navy.jpg`; the
  earlier AI-generated glass icon was measured IoU 0.72 and is not
  used as a source. `scripts/build-icon.py` is the original
  design-time script that composed the first icon from the traced
  bird; the SVGs are the source of truth now, and the script is kept
  for reference only. Note the generated bundle icon has a transparent
  background with a pale bird, so it reads best on dark docks and
  taskbars and is faint on light backgrounds.
- The sidebar logo is the ORIGINAL prototype logo (embedded base64
  PNG), unchanged. The 10 styles are for the desktop icon only.
- Settings has a "Desktop icon" picker with the 10 styles. Picking one
  on Linux: copies the SVG to
  `~/.local/share/icons/hicolor/scalable/apps/falcon.svg`, writes a
  user-level override at `~/.local/share/applications/rs.falcon.desktop`
  (the installed `/usr/share/applications` file is never touched),
  refreshes the icon cache and desktop database (best effort), sets the
  running window icon, and persists the choice in
  `~/.config/rs.falcon.desktop/desktop-icon.json` so it survives
  restart (the window icon is restored on startup). Default until the
  user picks: Dark glass tile.
- A separate `assets/brand/falcon-sidebar-logo.svg` (bird only, no
  text, transparent) exists for a future sidebar logo swap; it is NOT
  applied in v0.0.1.

## Frontend adaptations (minimal, all in the Tauri copy only)

1. One line added to `frontend/dist/index.html` after `<body>`:
   `<script src="tauri-bridge.js"></script>`.
2. `frontend/dist/tauri-bridge.js` (new, isolated shim): calls the
   `get_app_info` command once to prove the Rust to frontend bridge,
   and forwards page errors to Rust so a headless run can prove the
   page loads clean. It is inert in a normal browser (it only runs
   when `window.__TAURI__` exists) and no prototype code depends on it.
3. `src-tauri/tauri.conf.json` sets an explicit CSP. Tauri's default
   would block the prototype's inline scripts, so the config allows
   `unsafe-inline` for scripts and styles while keeping everything
   else local-only. The app loads no remote content, so the risk is
   low; revisit in phase 2. The config also drops `devUrl`: a debug
   build with `devUrl` set tries to load the dev server instead of
   the dist folder, so plain `cargo run` failed to load the page until
   it was removed.
4. The Settings "Desktop icon" picker (card plus CSS plus script in
   `frontend/dist/index.html`, SVGs in
   `frontend/dist/assets/brand/svg/`). In a plain browser the tiles
   render and picking only previews; the real change needs the app.

## Backend commands (v0.0.1)

- `get_app_info` returns `{ name: "FALCON", version: "0.0.1" }`.
- `report_frontend_event(level, message)` prints a frontend log line
  to the Rust process output. Used by the bridge shim and the picker.
- `get_desktop_icon` returns the current style and the 10 styles.
- `set_desktop_icon(style)` installs the style as the Linux desktop
  icon (see above) and returns the install report.

## Verification

- `cargo fmt` clean, `cargo test` 8 passed, 0 failed.
- `cargo build` passes with no errors or warnings.
- Headless run under Xvfb: the window starts, the frontend loads, the
  bridge reports `bridge ok: FALCON 0.0.1` and the picker reports
  `desktop icon picker ready: 10 styles, current falcon-glass-dark`,
  zero frontend errors. Screenshot compared against the prototype's
  desktop screenshot (mean abs diff 11.5/255, 9.0% of pixels differ by
  more than 40, mostly the glass canvas repaint timing and the demo
  pill position).
- Picker click-tested headless with xdotool under a throwaway HOME:
  Settings opens, picking Neon glow writes the .desktop override,
  copies the SVG, refreshes the icon cache, persists
  `{"style":"falcon-neon"}`, and moves the selected state to Neon in
  the UI. The running window icon is set from the PNG render (no error
  surfaced; the taskbar icon itself was not visible under Xvfb).
- Bundles, built 2026-12-08 with `cargo tauri build` (tauri-cli 2.13.0):
  `src-tauri/target/release/bundle/deb/FALCON_0.0.2_amd64.deb`
  (5,971,124 bytes, 5.69 MiB) and
  `src-tauri/target/release/bundle/appimage/FALCON_0.0.2_amd64.AppImage`
  (84,220,408 bytes, 80.32 MiB). v0.0.1 bundles were
  9,268,818 / 87,800,312 bytes.
  `/usr/bin/falcon-gui`, icons in hicolor at 32/128/256@2/512,
  `/usr/share/applications/FALCON.desktop`, and all 10 brand SVGs plus
  all 10 PNGs under `/usr/lib/FALCON/resources/`. The AppImage was run
  headless under Xvfb: bridge `bridge ok: FALCON 0.0.1`, picker ready
  with 10 styles, screenshot shows the full GUI.
- Build notes for this VM: the AppImage step needs two things the
  default shell does not provide. First, the VM has no `/dev/fuse`,
  so the AppImage tools must run extracted:
  `APPIMAGE_EXTRACT_AND_RUN=1` (libfuse2t64 is installed but the
  device node is missing). Second, the shell umask is 0007, which
  makes appimagetool refuse the AppDir (files mode 0660); build with
  `umask 0022`, and keep the project tree itself at 0664/0755
  (`chmod -R a+rX` on the project outside `target/`). Full command:
  `umask 0022 && APPIMAGE_EXTRACT_AND_RUN=1 cargo tauri build`.
  Earlier failures on the way there: `Image::from_bytes` does not
  exist in tauri 2.13 (decode PNG with the image crate, then
  `Image::new_owned`), and the first AppImage failures were the FUSE
  and permission issues above, not the app itself.

## Phase 2 (done in v0.0.2)

The shell is wired to Falcon utilities: the app auto-starts
`falcon serve` after sign-in (or connects to a running one),
loads the last/default model, and stops an owned server on
close. Chat, models, runtime, hardware, metrics, API keys,
and the terminal all call the real backend; conversations,
projects, and runs read the local falcon-history stores.
See `docs/CLEANUP_WIRING.md` for the full command map and
the known gaps.
