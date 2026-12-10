#!/bin/sh
# Regenerate the PNG icon assets from the SVG sources. Run before
# `cargo tauri build`: the PNGs are generated, never committed.
#   sh scripts/generate-assets.sh
# Bundle icons come from the default desktop icon style
# (falcon-glass-dark.svg) via `cargo tauri icon`. The 10 runtime
# window-icon renders come from assets/brand/svg/*.svg via rsvg-convert.
# No em dashes in this file.
set -eu
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
# Generated files must be world-readable: the AppImage tools refuse
# AppDir files at mode 0660, and this shell defaults to umask 0007.
umask 0022

# Bundle icons: 32x32, 128x128, 128x128@2x, icon.png (512). The -p
# flag limits the tool to plain PNGs (no .ico/.icns, no store logos).
# The tool names outputs by size; rename the two the bundle config
# expects under the Tauri names.
# The bundle icon is the glass-dark bird on an opaque dark navy
# rounded tile, so it reads on light and dark taskbars alike. The
# source SVG stays transparent (the picker preview needs it); the
# tile lives only in a temp copy built here, never in the source.
tmp_icon="$(mktemp /tmp/falcon-bundle-icon.XXXXXX.svg)"
trap 'rm -f "$tmp_icon"' EXIT INT TERM
python3 - assets/brand/svg/falcon-glass-dark.svg "$tmp_icon" <<'EOF'
import sys
src, dst = sys.argv[1], sys.argv[2]
svg = open(src, encoding="utf-8").read()
tile_grad = ('<linearGradient id="tileNavy" x1="0" y1="0" x2="0" y2="1">'
             '<stop offset="0" stop-color="#101c33"/>'
             '<stop offset="1" stop-color="#0a1628"/>'
             '</linearGradient>')
tile = ('<rect x="0" y="0" width="512" height="512" rx="112" '
        'fill="url(#tileNavy)"/>')
svg = svg.replace("<defs>", "<defs>" + tile_grad, 1)
svg = svg.replace("</defs>", "</defs>" + tile, 1)
open(dst, "w", encoding="utf-8").write(svg)
EOF
cargo tauri icon -o src-tauri/icons -p 32 -p 128 -p 256 -p 512 "$tmp_icon"
mv src-tauri/icons/256x256.png src-tauri/icons/128x128@2x.png
mv src-tauri/icons/512x512.png src-tauri/icons/icon.png

# Runtime window icons: 512px renders of the 10 desktop icon styles.
# The sidebar logo SVG is not a desktop icon style, so it is skipped.
mkdir -p src-tauri/resources/brand-png
for style in engraved flat frosted glass-dark glass-light gold gradient neon outline wordmark; do
  rsvg-convert -w 512 -h 512 "assets/brand/svg/falcon-$style.svg" \
    -o "src-tauri/resources/brand-png/falcon-$style.png"
done

echo "assets generated: src-tauri/icons/*.png + src-tauri/resources/brand-png/*.png"
