#!/usr/bin/env python3
"""Subset the Material Symbols Rounded icon font to the glyphs this UI uses.

The full variable font is 5.2 MB; the UI uses about 100 icons, so the
subset is ~140 KB. Run this after adding a new icon name to the frontend.

Why the subset needs a shim (see index.html, ICON_PUA): subsetting a
ligature icon font with fontTools drops the `liga` lookups, because keeping
the ligature component letters pulls every icon back in through the
substitution closure. So the subset keeps the icons by their PUA codepoints
instead, and a tiny script in index.html rewrites each `.ms` span from its
readable ligature name (e.g. `search`) to its PUA character (e.g. U+E8B6).
The markup stays readable; the font stays small.

Only icon names that exist in the font can be used: `delete_outline`,
`file_download`, `lens` and `auto_fix_high` are NOT Material Symbols names
and used to render as literal text. Their replacements are `delete`,
`download`, `lens_blur` and `auto_fix`.

Usage:
  python3 scripts/subset-icons.py --full-font <path-to-full-font>

The full font is the Material Symbols Rounded variable font (OFL, Google
Fonts): download it from Google Fonts ("Material Symbols Rounded",
variable, axes FILL GRAD opsz wght) and pass the .ttf/.woff2 path here.
Requires: pip install fonttools brotli
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DIST = os.path.join(ROOT, "frontend", "dist")
OUT = os.path.join(DIST, "assets", "material-symbols-rounded.woff2")

EXTRA = ['menu', 'close', 'check', 'error', 'warning', 'info', 'add', 'remove',
         'edit', 'delete', 'search', 'home', 'settings', 'arrow_back',
         'arrow_forward', 'refresh', 'download', 'upload', 'play_arrow',
         'pause', 'stop', 'visibility', 'visibility_off', 'more_vert',
         'more_horiz', 'star', 'favorite', 'share', 'link', 'lock', 'lock_open',
         'person', 'group', 'help', 'help_outline', 'support', 'filter_list',
         'sort', 'tune', 'grid_view', 'view_list', 'chevron_left',
         'chevron_right', 'expand_more', 'expand_less', 'arrow_drop_down',
         'keyboard_arrow_down', 'logout', 'login', 'account_circle', 'public',
         'language']


def find_names(text):
    """Every icon name the frontend can show: .ms spans plus the JS call
    sites that set an icon by name (toast, confirm actions, proto/key
    buttons, textContent assignments, theme toggle)."""
    names = set(re.findall(r"<span class=\"ms[^>]*>([a-z0-9_]+)</span>", text))
    names |= set(re.findall(r"textContent = '([a-z][a-z0-9_]+)'", text))
    names |= set(re.findall(r"textContent = \(icon \|\| '([a-z0-9_]+)'\)", text))
    names |= set(re.findall(r"icon: '([a-z0-9_]+)'", text))
    names |= set(re.findall(r"toast\('[^']*',\s*'[^']*',\s*'([a-z0-9_]+)'\)", text))
    names |= set(re.findall(r"(?:protoBtn|confirmBtn|keyBtn)\('[^']*',\s*'([a-z0-9_]+)'", text))
    for _a, _b in re.findall(r"\(t === 'dark'\) \? '([a-z0-9_]+)' : '([a-z0-9_]+)'", text):
        names.add(_a)
        names.add(_b)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-font", required=True,
                    help="path to the full Material Symbols Rounded variable font")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    from fontTools.ttLib import TTFont
    from fontTools import subset

    text = ""
    for name in ["index.html", "falcon-data.js", "tauri-bridge.js"]:
        with open(os.path.join(DIST, name)) as fh:
            text += fh.read() + "\n"
    font = TTFont(args.full_font)
    glyphs = set(font.getGlyphOrder())
    cands = find_names(text)
    used = sorted(set(c for c in cands if c in glyphs)
                  | set(e for e in EXTRA if e in glyphs))
    not_in_font = sorted(c for c in cands if c not in glyphs)
    if not_in_font:
        print("icon names NOT in the font (fix them in the frontend first):",
              not_in_font)
        sys.exit(1)
    cmap = font.getBestCmap()
    inv = {name: cp for cp, name in cmap.items() if name in used}
    missing = [u for u in used if u not in inv]
    if missing:
        print("icons without a PUA codepoint (not subset, fix the list):", missing)
        sys.exit(1)

    keep = set(used)
    for u in used:
        if u + ".fill" in glyphs:
            keep.add(u + ".fill")
    opts = subset.Options()
    opts.flavor = "woff2"
    opts.layout_features = ["liga"]
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    opts.recalc_bounds = True
    sub = subset.Subsetter(options=opts)
    sub.populate(glyphs=sorted(keep), text="abcdefghijklmnopqrstuvwxyz0123456789_")
    sub.subset(font)
    font.flavor = "woff2"
    font.save(args.out)
    print("wrote %s (%d bytes, %d icons)" %
          (args.out, os.path.getsize(args.out), len(used)))
    # print the ICON_PUA map for index.html (paste it into the shim)
    print("ICON_PUA={" + ",".join(
        "'%s':'\\u%04X'" % (k, inv[k]) for k in sorted(inv)) + "};")


if __name__ == "__main__":
    main()
