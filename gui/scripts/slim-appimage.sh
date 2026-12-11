#!/usr/bin/env bash
# Slim a Tauri/linuxdeploy AppDir before it is packed as an AppImage.
#
# Tauri runs linuxdeploy with --output appimage in one step, so there
# is no hook between AppDir creation and packing. The flow is:
#   1. cargo tauri build --bundles appimage   (makes FALCON.AppDir
#      and a first, unslimmed AppImage next to it)
#   2. scripts/slim-appimage.sh <path>/FALCON.AppDir --repack <out.AppImage>
# Step 2 edits the AppDir in place and repacks it. Run with --check
# first to see the savings without changing anything. The script is
# idempotent: a second run finds nothing left to do.
#
# What it does:
#   - Duplicated soname copies in usr/lib (the same library shipped
#     as libfoo.so, libfoo.so.0 and libfoo.so.0.1.2, all full copies)
#     become relative symlinks to the longest name. Only files with
#     identical content and the same stem before .so are merged.
#   - usr/share/doc (per-library copyright files) is removed.
#   - usr/lib/girepository-1.0 typelibs are removed, but only when
#     no shipped binary links libgirepository. Nothing in the GUI
#     uses GObject introspection; the tray and GTK calls go through
#     the plain C APIs.
#   - GStreamer libraries are removed only when no remaining binary
#     needs them. In practice libwebkit2gtk links ten libgst*
#     libraries directly, so this check fails and they stay: the
#     loader would refuse to start WebKit without them, media
#     playback or not. --drop-gstreamer forces it anyway and will
#     break the AppImage; it exists for experiments, not releases.
#
# Options:
#   --check            print what would happen, change nothing
#   --keep-doc         keep usr/share/doc
#   --keep-typelibs    keep usr/lib/girepository-1.0
#   --drop-gstreamer   force GStreamer removal (breaks WebKitGTK)
#   --repack OUT       after slimming, pack AppDir into OUT.AppImage
#                      with appimagetool if present, else the
#                      linuxdeploy-plugin-appimage from the bundle
#                      tools dir or the Tauri cache

set -u

check=0
keep_doc=0
keep_typelibs=0
force_gst=0
repack=""
appdir=""

while [ $# -gt 0 ]; do
  case "$1" in
    --check) check=1 ;;
    --keep-doc) keep_doc=1 ;;
    --keep-typelibs) keep_typelibs=1 ;;
    --drop-gstreamer) force_gst=1 ;;
    --repack) shift; repack="${1:-}" ;;
    -h|--help) sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) appdir="$1" ;;
  esac
  shift
done

if [ -z "$appdir" ] || [ ! -d "$appdir/usr/lib" ] || [ ! -d "$appdir/usr/bin" ]; then
  echo "usage: $0 [--check] [--repack OUT.AppImage] <FALCON.AppDir>" >&2
  exit 2
fi
appdir=$(cd "$appdir" && pwd)
lib="$appdir/usr/lib"
total_saved=0

say() { printf '%s\n' "$*"; }
# Human readable size, bytes in.
hr() { awk -v b="$1" 'BEGIN { if (b >= 1048576) printf "%.2f MiB", b/1048576; else if (b >= 1024) printf "%.1f KiB", b/1024; else printf "%d B", b }'; }
dir_bytes() { [ -d "$1" ] && du -sb "$1" | cut -f1 || echo 0; }

# Names of libraries a file needs, one per line. Empty for non-ELF.
needed_of() {
  readelf -d "$1" 2>/dev/null | sed -n 's/.*Shared library: \[\(.*\)\].*/\1/p'
}

# Which shipped files (outside libgst* itself) need a library whose
# name matches $1. Prints "file -> lib" lines.
consumers_of() {
  local pattern="$1" f base
  for f in "$appdir"/usr/bin/* "$lib"/*.so*; do
    [ -f "$f" ] || continue
    base=$(basename "$f")
    case "$base" in libgst*) continue ;; esac
    needed_of "$f" | grep -E "$pattern" | while read -r need; do
      echo "$base -> $need"
    done
  done
}

# --- 1. duplicated soname copies -----------------------------------
# Group regular files in usr/lib by content hash plus stem (the part
# before .so), keep the longest name, symlink the rest to it.
declare -A group_files group_size
while read -r hash name; do
  stem=${name%%.so*}
  [ "$stem" != "$name" ] || continue
  key="$hash $stem"
  group_files["$key"]="${group_files[$key]:-} $name"
  group_size["$key"]=$(stat -c %s "$lib/$name")
done <<EOF
$(cd "$lib" && find . -maxdepth 1 -type f -name '*.so*' -printf '%f\n' | sort | xargs -r sha256sum)
EOF

dedup_saved=0
for key in "${!group_files[@]}"; do
  # shellcheck disable=SC2206
  names=(${group_files[$key]})
  [ "${#names[@]}" -gt 1 ] || continue
  canonical=""
  for n in "${names[@]}"; do
    [ "${#n}" -gt "${#canonical}" ] && canonical="$n"
  done
  for n in "${names[@]}"; do
    [ "$n" = "$canonical" ] && continue
    dedup_saved=$((dedup_saved + group_size[$key]))
    if [ "$check" -eq 1 ]; then
      say "would link: usr/lib/$n -> $canonical ($(hr "${group_size[$key]}"))"
    else
      rm -f "$lib/$n"
      ln -s "$canonical" "$lib/$n"
      say "linked: usr/lib/$n -> $canonical ($(hr "${group_size[$key]}"))"
    fi
  done
done
say "duplicate soname copies: $(hr "$dedup_saved")"
total_saved=$((total_saved + dedup_saved))

# --- 2. usr/share/doc ----------------------------------------------
doc_dir="$appdir/usr/share/doc"
doc_bytes=$(dir_bytes "$doc_dir")
if [ "$keep_doc" -eq 1 ]; then
  say "usr/share/doc: kept by --keep-doc ($(hr "$doc_bytes"))"
elif [ "$doc_bytes" -gt 0 ]; then
  say "usr/share/doc: $([ "$check" -eq 1 ] && echo would\ remove || echo removing) $(hr "$doc_bytes")"
  [ "$check" -eq 0 ] && rm -rf "$doc_dir"
  total_saved=$((total_saved + doc_bytes))
else
  say "usr/share/doc: already gone"
fi

# --- 3. girepository typelibs --------------------------------------
type_dir="$lib/girepository-1.0"
type_bytes=$(dir_bytes "$type_dir")
if [ "$keep_typelibs" -eq 1 ]; then
  say "girepository-1.0: kept by --keep-typelibs ($(hr "$type_bytes"))"
elif [ "$type_bytes" -eq 0 ]; then
  say "girepository-1.0: already gone"
else
  gi_users=$(consumers_of '^libgirepository')
  if [ -n "$gi_users" ]; then
    say "girepository-1.0: kept, shipped binaries link libgirepository:"
    say "$gi_users" | sed 's/^/  /'
  else
    say "girepository-1.0: $([ "$check" -eq 1 ] && echo would\ remove || echo removing) $(hr "$type_bytes") (no shipped binary links libgirepository)"
    [ "$check" -eq 0 ] && rm -rf "$type_dir"
    total_saved=$((total_saved + type_bytes))
  fi
fi

# --- 4. GStreamer libraries ----------------------------------------
gst_bytes=0
gst_files=""
for f in "$lib"/libgst*.so*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  gst_bytes=$((gst_bytes + $(stat -c %s "$f")))
  gst_files="$gst_files $f"
done
if [ "$gst_bytes" -eq 0 ]; then
  say "gstreamer: no libgst* files present"
else
  gst_users=$(consumers_of '^libgst')
  if [ -n "$gst_users" ] && [ "$force_gst" -eq 0 ]; then
    say "gstreamer: kept ($(hr "$gst_bytes")), still needed by:"
    say "$gst_users" | sed 's/^/  /'
  else
    [ -n "$gst_users" ] && say "WARNING: --drop-gstreamer with live consumers, the AppImage will not start:"
    [ -n "$gst_users" ] && say "$gst_users" | sed 's/^/  /'
    say "gstreamer: $([ "$check" -eq 1 ] && echo would\ remove || echo removing) $(hr "$gst_bytes")"
    # shellcheck disable=SC2086
    [ "$check" -eq 0 ] && rm -f $gst_files
    total_saved=$((total_saved + gst_bytes))
  fi
fi

say "total $([ "$check" -eq 1 ] && echo would\ save || echo saved): $(hr "$total_saved") uncompressed"
say "AppDir size now: $(hr "$(dir_bytes "$appdir")")"

# --- 5. sanity: symlinks resolve -----------------------------------
broken=$(find "$lib" -maxdepth 1 -type l ! -exec test -e {} \; -print)
if [ -n "$broken" ]; then
  say "WARNING: broken symlinks in usr/lib:"
  say "$broken" | sed 's/^/  /'
  exit 1
fi

# --- 6. repack ------------------------------------------------------
if [ -n "$repack" ]; then
  if [ "$check" -eq 1 ]; then
    say "--check given, not repacking"
    exit 0
  fi
  case "$repack" in /*) ;; *) repack="$PWD/$repack" ;; esac
  if command -v appimagetool >/dev/null 2>&1; then
    ARCH=x86_64 appimagetool "$appdir" "$repack"
  else
    plugin=""
    for cand in "$(dirname "$appdir")/tools/linuxdeploy-plugin-appimage.AppImage" \
                "$HOME/.cache/tauri/linuxdeploy-plugin-appimage-x86_64/linuxdeploy-plugin-appimage.AppImage"; do
      [ -f "$cand" ] && [ -x "$cand" ] && plugin="$cand" && break
    done
    if [ -z "$plugin" ]; then
      say "no appimagetool or linuxdeploy-plugin-appimage found;" >&2
      say "AppDir is slimmed, pack it manually" >&2
      exit 1
    fi
    # The plugin writes the AppImage into the current directory and
    # takes the output name from OUTPUT when set.
    work=$(mktemp -d)
    ( cd "$work" && ARCH=x86_64 LDAI_OUTPUT="$repack" OUTPUT="$repack" \
        APPIMAGE_EXTRACT_AND_RUN=1 "$plugin" --appdir "$appdir" )
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$repack" ]; then
      # Older plugin builds ignore OUTPUT; take whatever it made.
      made=$(find "$work" -maxdepth 1 -name '*.AppImage' | head -n 1)
      [ -n "$made" ] && mv "$made" "$repack" && rc=0
    fi
    rm -rf "$work"
    [ $rc -eq 0 ] && [ -f "$repack" ] || { say "repack failed" >&2; exit 1; }
  fi
  say "repacked: $repack ($(hr "$(stat -c %s "$repack")"))"
fi
