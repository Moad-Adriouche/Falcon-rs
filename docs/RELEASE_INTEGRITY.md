# Release integrity

Tooling: `scripts/release-integrity.sh`. It produces three things
for a release: a `SHA256SUMS` checksum file over the bundle
artifacts, a dependency inventory parsed from the Cargo lockfiles,
and an offline `cargo deny` run when cargo-deny is installed.

None of this is code signing. Builds are unsigned today: Windows
SmartScreen and macOS Gatekeeper will warn, and nothing here
changes that. See "Signing readiness gaps" below.

## Generating checksums

```sh
scripts/release-integrity.sh sums SHA256SUMS \
    falcon-gui_0.0.8_amd64.deb \
    falcon-gui-0.0.8-1.x86_64.rpm \
    FALCON_0.0.8_amd64.AppImage
```

Rules the script enforces:

- Every named artifact must exist and be a regular file. Missing
  inputs are refused; nothing is silently skipped.
- Entries use basenames only, sorted in byte order, so output is
  identical regardless of argument order and contains no local
  paths, timestamps, hostnames, or user names.
- Filenames with spaces work. Names containing a newline, two
  artifacts sharing one basename, and an artifact literally named
  `SHA256SUMS` are refused.
- Format is the standard one: 64 hex digits, two spaces, filename.

Cover every bundle format the release ships (deb, rpm, pacman,
AppImage, Flatpak, aarch64 builds, Astrolabe) in one file when they
are published together, so a downloader checks one file.

## Verifying checksums

With the script, from anywhere:

```sh
scripts/release-integrity.sh verify SHA256SUMS /path/to/downloads
```

The directory argument defaults to the directory holding the
`SHA256SUMS` file. Exit status is nonzero if any entry is missing,
malformed, or mismatched; each failure is named on stderr.

Without the script, the file is plain `sha256sum` format:

```sh
cd /path/to/downloads
sha256sum -c SHA256SUMS        # Linux
shasum -a 256 -c SHA256SUMS    # macOS
```

On Windows, compare `Get-FileHash <file> -Algorithm SHA256`
output against the matching line by eye or script.

A matching checksum proves the file is byte-identical to the one
that was hashed. It does not prove who hashed it. If an attacker
can replace both the bundle and the `SHA256SUMS` file, checksums
detect nothing; that is what signing is for.

## Dependency inventory (SBOM-like)

```sh
scripts/release-integrity.sh sbom DEPENDENCIES.txt
```

With no arguments it reads the three workspace lockfiles
(`Cargo.lock`, `gui/src-tauri/Cargo.lock`,
`talisman/src-tauri/Cargo.lock`); explicit lockfile paths may be
given instead, and a missing one is refused. Output is a flat,
sorted, deduplicated tab-separated list of name, version, source,
and registry checksum per package, with a short header. Path
dependencies have `-` for source and checksum. No network access.

Honest limits: this is an inventory, not an SBOM in a standard
format. It is not SPDX and not CycloneDX, it carries no license
data, no dependency graph edges, and it only sees Rust crates in
the lockfiles. Bundled system libraries (WebKitGTK and friends,
linked at runtime on Linux), the llama.cpp C++ code compiled into
the backend, and frontend assets are not listed. A real SBOM
(for example via `cargo sbom` or Syft, plus the non-Rust parts)
is future work if a consumer ever requires the format.

## cargo-deny

```sh
scripts/release-integrity.sh deny
```

When cargo-deny is installed this runs, from the repo root:

```sh
cargo deny --offline check bans licenses sources
```

against `deny.toml`, whose header documents the policy. Offline
mode is deliberate: bans, licenses, and sources need no network.
Advisories are not checked here because they need the RustSec
database; run a full `cargo deny check` (or `cargo audit`) with
network access for that, and record which one ran in the release
ledger.

When cargo-deny is not installed the script prints `SKIPPED`,
states plainly that nothing was checked, and exits 0 so the rest
of the release steps can proceed. A skipped run must never be
reported as a passed check.

## All of it at once

```sh
scripts/release-integrity.sh all release-out/ bundle1 bundle2 ...
```

Writes `SHA256SUMS`, `DEPENDENCIES.txt`, and `cargo-deny.txt`
(the deny output, including an honest SKIPPED) into the output
directory, and verifies the checksums when all artifacts share
one directory. When they do not, it says so; copy the artifacts
next to `SHA256SUMS` and run `verify` there.

## CI artifacts

`.github/workflows/falcon-build.yml` and
`.github/workflows/astrolabe-build.yml` each gained a checksum
step before the artifact upload: it collects the bundles the job
produced, fails if there are none, generates `SHA256SUMS` with
this script, prints it to the job log, and uploads it with the
bundles. Both workflows remain manual-only (`workflow_dispatch`),
prepared and unverified; they have never run, and this step is
unproven on Windows and macOS runners until a first approved run.
The step is invoked through `bash` explicitly so it does not
depend on the executable bit surviving checkout.

## Signing readiness gaps

Not done, and not claimed anywhere:

- No Authenticode signing for Windows NSIS installers, so
  SmartScreen warns. Needs a code-signing certificate (paid, with
  identity validation) and secret handling in CI.
- No Apple Developer ID signing or notarization for macOS dmg
  builds, so Gatekeeper warns. Needs a paid Apple Developer
  account and notarization credentials in CI.
- `SHA256SUMS` itself is unsigned. Signing it (minisign, GPG, or
  Sigstore) is the cheapest real upgrade: one key, no per-OS
  program, and it closes the replace-both-files hole above for
  anyone who checks. Key custody and rotation need a decision
  first; a lost or leaked release key is worse than none.
- No reproducible-build claim. Checksums verify a specific
  artifact, not that rebuilding the source reproduces it.
- Linux packages (deb, rpm, pacman, Flatpak, AppImage) are not
  signed with a repository key; distribution through distro or
  Flathub infrastructure would change that picture.
- No provenance attestation (for example SLSA) tying artifacts
  to a specific commit and builder.

Until some of that exists, release notes should say builds are
unsigned and give the checksum verification steps above, never
instructions to disable security features globally.
