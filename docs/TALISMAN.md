# Astrolabe, the FALCON installer

Renamed from Talisman in v0.0.9. The astrolabe is the guiding
instrument of the astronomers: it reads the stars and shows the
way, which is what this installer does with your hardware.

Astrolabe is the standalone installer for FALCON. It is a separate
Tauri 2 app under `talisman/` (directory name kept from before the rename), with blurry (frosted) glass. The
main FALCON GUI keeps liquid glass; the installer is deliberately
simpler so it stays smooth on the weakest target machine (4 GB
RAM, dual-core, no GPU, HDD).

Status: real Linux install flow since v0.0.7, renamed Astrolabe
in v0.0.9. The wizard scans the hardware, builds an exact plan,
then installs the bundled payload (the FALCON app together with
its backend) per-user, portable, or into a custom folder, with
staging, verification, atomic rename and rollback. It writes an
install.json and an uninstall script. When no payload is bundled
it lays down a clearly labelled placeholder instead of pretending
FALCON is inside. The interface adapts to the machine: floor
tier machines get the minimal flat logo, opaque panels and no
blur or animation; standard 8 GB keeps a light blur; stronger
machines get the full blurry glass.

## Wizard steps

1. Welcome and language. English, Arabic, French. Arabic flips
   the whole wizard to right-to-left immediately, same step, same
   choices. Every string exists in all three languages.
2. Hardware scan. CPU, RAM, GPU and free disk from the shared
   `falcon-hardware` crate (the same code behind `falcon suggest`),
   plus free disk space. The result is stated in plain words with
   the tier name (floor, 8 GB class, 16 GB class, 32 GB+ class),
   technical details expand on request, and unknown values say
   unknown instead of inventing a number. An empty GPU list means
   none found or enumeration failed, and the screen says FALCON
   runs on CPU either way.
3. Engine selection. Auto is the default and resolves from the
   scan: llama.cpp on CPU unless the machine has a GPU with at
   least 4 GiB of dedicated VRAM and the Vulkan loader is present,
   in which case auto means Vulkan. CPU is the proven path.
   Vulkan is labelled unverified, because a present loader is not
   proof that GPU inference works on that machine. The FALCON own
   engine slot is shown as not yet available and cannot be
   selected; the plan builder rejects it too, so it can never be
   faked into a plan.
4. Model recommendation by tier, from the shared suggestion
   logic. Download size and estimated RAM at 8K context are shown
   (the RAM figure is labelled an estimate). Downloading needs an
   explicit consent tick; a chosen model without consent is
   refused by the plan builder, not silently downloaded. Skip is a
   first-class button. Downloading still needs that consent tick every time.
5. Install location or portable mode. Per-user is the default and
   needs no administrator password on any OS. Portable keeps
   everything in one FALCON folder next to Astrolabe. A custom
   folder can be typed. If the home directory cannot be read, the
   per-user option is disabled with the reason, not guessed.
6. Privacy note. All local, no account, no telemetry, and the
   only downloads are the ones the user approved, each verified
   before anything runs.
7. Summary and dry-run plan. Language, tier, engine, model and
   location, then the exact ordered steps an install would take:
   create folder, download payload, verify checksum, place files,
   download the model or skip it, create shortcuts and an
   uninstall entry where the OS allows, offer to launch. The
   Install button runs the plan for real on Linux.

Back and Next on every step, progress always visible, everything
reachable by keyboard (Tab through native radios and buttons,
Alt+Arrow between steps, direction aware in RTL). Light and dark
themes follow the system first and can be toggled. Reduced motion
and reduced transparency are respected, and panels fall back to
opaque when backdrop blur is unavailable.

## How it is built

- `talisman/src-tauri/` is its own crate (empty workspace table,
  mirroring `gui/src-tauri`), identifier `rs.falcon.astrolabe`,
  version 0.0.9, window 960x640.
- Path dependency on `../../crates/falcon-hardware`, so scan and
  suggestion are the real shared code, never a copy. One extra
  dependency, `sysinfo`, only for free disk space, pinned to the
  same version as the root workspace.
- `talisman/frontend/dist/` is a static SPA with no build step:
  `index.html`, `styles.css`, `i18n.js` (the three string tables),
  `app.js`. Zero external requests; system fonts only. In a plain
  browser it runs as a labelled preview with sample scan data.
- Rust commands: `scan_hardware` (blocking thread),
  `install_defaults`, `build_install_plan`. Plan validation and
  the auto-engine rule are pure functions with unit tests,
  including the refusal cases (model without consent, own engine,
  custom location without a path, unknown values).
- Known gap: bundle icons are not set yet (`"icon": []` in
  `tauri.conf.json`). A real Astrolabe icon set (png, ico, icns)
  must land before any bundle is shipped; Windows and macOS
  bundling will not be correct without it.

One honest i18n limit: the model suggestion reasons and notes
inside `falcon-hardware` are English. The wizard does not show
that raw text; it shows its own localized wording for the same
picks (name, size, estimated RAM, repo and file). Localizing the
crate text itself is future work if the CLI ever needs it.

## Payload strategy

Recommendation, from the v0.0.6 design: small Astrolabe plus a
verified download, with an offline full variant later if users
ask.

- Astrolabe itself stays small and downloads the FALCON bundle for
  the OS and chosen engine. Embedded payloads would make one
  large installer per OS and go stale between releases.
- Every download is verified (checksum, and signature once
  signing exists) before anything runs. A failed check means
  nothing is placed and the error screen says what failed and
  what was left behind.
- The model download stays separate and optional, with its own
  consent and size, and reuses the pull resume and integrity work
  from v0.0.5.
- Downloading needs network. If the machine is offline, Astrolabe
  must say so plainly and offer the portable or offline path
  instead of failing halfway.

None of this runs in T1. The plan steps name the download and the
checksum verification so T2 implements exactly what the user saw.

## Per-OS packaging plan

- Linux: Astrolabe as AppImage (and deb). It installs a per-user
  or portable payload; rpm and pacman payloads join as the
  packaging matrix lands. Honest limit: Tauri needs WebKitGTK on
  Linux, which a minimal or old distro may lack. The AppImage
  route must bundle or detect and explain; a bare binary on a
  system without WebKitGTK will not start, and the download page
  must say so.
- Windows: NSIS installer, per-user install mode
  (`installMode: currentUser` is already set in the Tauri
  config), no admin. WebView2 is usually present on Windows 10
  and 11; the bootstrapper fallback needs network and must be
  stated before it runs.
- macOS: `.app` in a `.dmg`, Intel and Apple Silicon builds.
  WKWebView is part of the OS, so no webview problem.
- Repair, update and uninstall entry points where the OS allows,
  one tool for the lifecycle. Uninstall asks separately about
  models and account data, defaulting to keep both.

Windows and macOS builds come from CI workflows prepared in this
repo (`.github/workflows/astrolabe-build.yml` for Astrolabe,
`.github/workflows/falcon-build.yml` for the main GUI). They are
manual only (`workflow_dispatch`), they need the project owner's
approval to run, and every target they produce is unverified
until it has actually run on that OS. Nothing in this document
claims a Windows or macOS result.

## Unsigned builds: SmartScreen and Gatekeeper

Until code signing and notarization exist, Astrolabe and FALCON
builds are unsigned, and the operating systems will warn. That
warning is the OS doing its job. Astrolabe and the download page
must explain the per-app steps below, and must never tell users
to disable security features globally.

Windows SmartScreen:

1. Run the downloaded installer.
2. If "Windows protected your PC" appears, click "More info".
3. Check the app name is Astrolabe (or FALCON), then click
   "Run anyway".
4. Do not turn SmartScreen off for the whole system. The
   per-app step above is enough, and it keeps protection for
   everything else.

macOS Gatekeeper:

1. Open the `.dmg` and drag the app to Applications.
2. The first time, right-click (or Control-click) the app and
   choose "Open", then confirm "Open" in the dialog.
3. If macOS still refuses, open System Settings, Privacy and
   Security, and use "Open Anyway" for this app only.
4. Do not disable Gatekeeper system-wide (no `spctl
   --master-disable`, no "allow apps from anywhere"). The
   per-app step above is enough.

Only follow these steps for a download you got from the official
FALCON source, and check the published checksum when one is
provided. If the name or publisher looks wrong, stop and delete
the file.

## What T2 needs

- Real install flow for Linux first: per-user and portable modes,
  payload download with checksum verification, per-step progress,
  and an error screen that says what failed and what was left
  behind. VM-verified, with throwaway folders in tests, never a
  real home directory.
- Astrolabe icon set, then Linux bundle proof (AppImage and deb).
- Model download wired to the consent already collected here,
  with resume and integrity checks.
- Shortcuts and uninstall entry per OS, uninstall keeping models
  and account data by default.
- Windows and macOS packaging runs, approval gated, labelled
  unverified until run on those systems.
