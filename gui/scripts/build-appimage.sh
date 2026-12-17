#!/usr/bin/env bash
# Build the AppImage, slim it, and fail if it grows past the ceiling.
#
# This is the one command for a release AppImage. It replaces the
# manual build, check, slim, repack dance that used to live in the
# README, where nothing stopped a fat AppImage from shipping.
#
#   scripts/build-appimage.sh              build, slim, assert size
#   scripts/build-appimage.sh --skip-build slim and assert the
#                                          AppDir that is already
#                                          in target/release/bundle
#   scripts/build-appimage.sh --check-only assert the size of the
#                                          existing AppImage only,
#                                          change nothing
#
# Size ceiling: FALCON_APPIMAGE_MAX_BYTES, default 100 MiB. The
# v0.0.8 AppImage was 83,700,216 bytes after slimming, GUI only.
# From v0.0.9 the falcon backend ships inside as a sidecar, so
# the ceiling rose on purpose in the same change. It still
# catches accidents like a bundled media framework or an
# unstripped binary. Raise it on purpose, in the same commit
# that needs it, never just to make a red build green.
#
# Exit codes: 0 ok, 1 over the ceiling or slimming failed,
# 2 usage or missing build output.

set -u

root=$(cd "$(dirname "$0")/.." && pwd)
bundle_dir="$root/src-tauri/target/release/bundle/appimage"
appdir="$bundle_dir/FALCON.AppDir"
max_bytes=${FALCON_APPIMAGE_MAX_BYTES:-104857600} # 100 MiB
mode=build

case "${1:-}" in
  "") ;;
  --skip-build) mode=slim ;;
  --check-only) mode=check ;;
  -h|--help) sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option: $1" >&2; exit 2 ;;
esac

say() { printf '%s\n' "$*"; }
hr() { awk -v b="$1" 'BEGIN { printf "%.2f MiB (%d bytes)", b/1048576, b }'; }

find_appimage() {
  # Newest FALCON_*.AppImage in the bundle dir, empty if none.
  find "$bundle_dir" -maxdepth 1 -name 'FALCON_*.AppImage' \
    -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2-
}

assert_size() {
  local file=$1 size
  size=$(stat -c %s "$file")
  say "AppImage: $file"
  say "  size:    $(hr "$size")"
  say "  ceiling: $(hr "$max_bytes")"
  if [ "$size" -gt "$max_bytes" ]; then
    say "FAIL: AppImage is over the size ceiling by $(hr $((size - max_bytes)))." >&2
    say "Look at what grew before raising FALCON_APPIMAGE_MAX_BYTES." >&2
    exit 1
  fi
  say "  headroom: $(hr $((max_bytes - size)))"
}

if [ "$mode" = check ]; then
  img=$(find_appimage)
  [ -n "$img" ] || { echo "no AppImage in $bundle_dir, build first" >&2; exit 2; }
  assert_size "$img"
  exit 0
fi

if [ "$mode" = build ]; then
  # umask and APPIMAGE_EXTRACT_AND_RUN: see the build notes in the
  # README. The VM has no /dev/fuse and a 0007 umask that
  # appimagetool refuses; both settings are harmless elsewhere.
  say "building AppImage (cargo tauri build --bundles appimage)"
  ( cd "$root/src-tauri" && umask 0022 && APPIMAGE_EXTRACT_AND_RUN=1 \
      cargo tauri build --bundles appimage ) || {
    echo "FAIL: cargo tauri build failed" >&2
    exit 1
  }
fi

img=$(find_appimage)
if [ -z "$img" ] || [ ! -d "$appdir" ]; then
  echo "no AppImage/AppDir in $bundle_dir, build first" >&2
  exit 2
fi

say "before slimming: $(hr "$(stat -c %s "$img")")"
"$root/scripts/slim-appimage.sh" --check "$appdir" || {
  echo "FAIL: slim-appimage.sh --check failed" >&2
  exit 1
}
"$root/scripts/slim-appimage.sh" "$appdir" --repack "$img" || {
  echo "FAIL: slimming or repacking failed" >&2
  exit 1
}
assert_size "$img"
say "ok: slimmed AppImage is within the ceiling"
