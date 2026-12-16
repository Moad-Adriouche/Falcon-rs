# Packaging

What ships, how each format is built, and what is not proven yet.
The GUI binary links exactly two system libraries that matter for
packaging, WebKitGTK 4.1 and GTK 3 (checked with ldd on the
release binary). There is no tray icon, so no appindicator
dependency. librsvg is only a recommendation everywhere: the
desktop uses it to render SVG icons, the app itself never links
it.

## deb, rpm, pacman, AppImage (Tauri bundle targets)

All four are configured in `src-tauri/tauri.conf.json` under
`bundle.targets` and `bundle.linux`. Tauri adds no dependencies
of its own, so the `depends` lists in the config are the whole
story; each distro names the same libraries differently:

| library       | Debian/Ubuntu          | Fedora/RHEL     | Arch           |
|---------------|------------------------|-----------------|----------------|
| WebKitGTK 4.1 | libwebkit2gtk-4.1-0    | webkit2gtk4.1   | webkit2gtk-4.1 |
| GTK 3         | libgtk-3-0t64 or -0    | gtk3            | gtk3           |
| librsvg (rec) | librsvg2-2             | librsvg2        | librsvg        |

Build one format with `cargo tauri build --bundles rpm` (or
`deb`, `pacman`, `appimage`) from `src-tauri`, or all of them
with plain `cargo tauri build`. Output lands in
`src-tauri/target/release/bundle/<format>/`.

Notes per format:

- rpm: the package name comes from the product name. Needs the
  `rpm` tooling on the build machine. Dependency names follow
  Fedora; RHEL and derivatives get webkit2gtk4.1 from EPEL, so
  the same package should install there, but that is unverified.
- pacman: produces a `.tar.gz` with a PKGBUILD and .SRCINFO for
  the AUR, package name `falcon-gui-bin` (the `-bin` suffix is
  what the AUR requires for prebuilt binaries, and it keeps the
  name clear of a future `falcon` CLI package). Building the
  tarball is fine; publishing it to the AUR is a separate,
  approval-gated step. The PKGBUILD maintainer line defaults to
  the Cargo.toml authors.
- License: `bundle.license` is
  `LicenseRef-FALCON-Community-1.0` because the FALCON Community
  License is a custom license with no SPDX identifier. The full
  text is `LICENSE` at the root of this tree, referenced as
  `../LICENSE` from `src-tauri`; pacman installs it to
  `/usr/share/licenses/falcon-gui-bin/`. Keep this copy in sync
  with the repository root LICENSE when the license changes.
- AppImage: use `scripts/build-appimage.sh`. It builds, slims
  the AppDir with `scripts/slim-appimage.sh`, repacks, and fails
  if the result is over the size ceiling (88 MiB by default,
  `FALCON_APPIMAGE_MAX_BYTES` to override). `--skip-build` slims
  and asserts an existing bundle, `--check-only` only asserts.

## Flatpak

`packaging/flatpak/rs.falcon.desktop.yml` wraps a prebuilt
release binary in the GNOME runtime, which provides WebKitGTK
and GTK. Local builds only; no Flathub submission, and a store
build would compile from source with vendored dependencies
instead of wrapping a binary.

Sandbox decisions, plainly:

- Backend: the GUI talks to `falcon serve` on 127.0.0.1:8080.
  The manifest shares the network namespace (`--share=network`)
  so the sandboxed GUI can reach the host backend. Flatpak has
  no localhost-only permission, so this also grants general
  network access the GUI does not use. The GUI cannot auto-start
  the backend inside the sandbox, because the `falcon` binary
  lives on the host: start `falcon serve` on the host first, or
  accept the GUI connecting to one that is already running.
  Bundling the CLI into the Flatpak is possible later, but then
  model files and GPU access have to cross the sandbox too, and
  that trade needs its own decision.
- Data directory: one grant,
  `--filesystem=~/.local/share/falcon:create`. That is the
  directory the GUI and CLI already share: model registry,
  downloaded models, accounts, vault, conversations. Models are
  read by the host backend, so no separate model directory grant
  is needed. Nothing else in the home directory is visible.
- Terminal control: disabled in code. The manifest sets
  `FALCON_FLATPAK=1`; terminal approve and run refuse plainly
  when the GUI sees it, so no approval token is issued inside
  the sandbox. Host shell access via flatpak-spawn is
  deliberately not granted: it would punch a hole in the
  sandbox exactly where the approval model matters most.
- Screen and mouse control (planned) is the one feature that
  gets more correct under Flatpak: xdg-desktop-portal is the
  sanctioned path inside a sandbox, and portal access needs no
  extra manifest permission.
- GPU: `--device=dri` for WebKit compositing. Inference stays in
  the host backend, so no GPU compute access is needed here.

## What is not verified

- rpm install and run on Fedora or RHEL: no such machine here.
- pacman tarball install on Arch. The tarball, PKGBUILD and
  .SRCINFO are built and inspected in the VM; Arch install and
  AUR publication remain unverified and approval-gated.
- Flatpak build and run: flatpak-builder is not installed in
  the build VM. `packaging/flatpak/check-manifest.py` validates
  the manifest, source paths and sandbox permissions, but that
  is preflight only. Runtime version, resource paths inside
  /app, portals and the backend connection all need a real run.
- The deb dependency list is new too (the deb shipped with no
  declared dependencies before): install on a clean Debian or
  Ubuntu without the dev libraries is the real test.
