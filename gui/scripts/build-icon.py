# Build script for the FALCON glass app icon (dark glass tile, the
# default desktop icon). Traces the official bird mark and writes
# src-tauri/icons/*.png. No em dashes in this file.
# Source of truth: the official logos in ../assets/brand/ (never edited).
# The bird silhouette is traced from falcon-icon-white-navy.jpg, never
# redrawn. The glass tile is composed here with PIL/numpy. Run with:
#   python3 scripts/build-icon.py
# It writes src-tauri/icons/*.png.
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

BRAND = "/home/hatch/workspace/falcon-gui-tauri/assets/brand"
OUT_ICONS = "/home/hatch/workspace/falcon-gui-tauri/src-tauri/icons"
OUT_ASSETS = "/home/hatch/workspace/falcon-gui-tauri/frontend/dist/assets"

NAVY = (0, 6, 12)


def bird_mask():
    # White bird on dark navy. Smoothstep threshold kills JPEG noise.
    orig = np.asarray(
        Image.open(f"{BRAND}/falcon-icon-white-navy.jpg").convert("L"),
        dtype=np.float64,
    )
    m = np.clip((orig - 90) / 90.0, 0, 1) > 0.5
    m = ndimage.binary_closing(m, iterations=1)
    lab, n = ndimage.label(m)
    sizes = ndimage.sum_labels(np.ones_like(lab), lab, range(1, n + 1))
    bird = lab == (np.argmax(sizes) + 1)
    # Drop interior specks smaller than 4 px (JPEG noise). The eye hole
    # (11 px) is part of the mark and is kept.
    bg = ~bird
    blab, bn = ndimage.label(bg)
    border = set(
        np.unique(
            np.concatenate([blab[0, :], blab[-1, :], blab[:, 0], blab[:, -1]])
        )
    )
    for i in range(1, bn + 1):
        if i not in border and (blab == i).sum() < 4:
            bird[blab == i] = True
    return bird


def trace_boundary(mask):
    # Moore-Neighbor tracing of the outer boundary of a binary mask.
    # Returns ordered (x, y) pixel centers. The mark is geometric, so
    # tracing plus polygon simplification gives clean straight edges.
    ys, xs = np.where(mask)
    sy = int(ys.min())
    sx = int(xs[ys == sy].min())
    # Clockwise neighbour order: N, NE, E, SE, S, SW, W, NW.
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    h, w = mask.shape

    def inside(y, x):
        return 0 <= y < h and 0 <= x < w and mask[y, x]

    px, py = sx, sy
    bdir = 6  # backtrack starts west of the start pixel
    contour = [(px, py)]
    first_step = None
    while True:
        found = None
        for k in range(1, 9):
            d = (bdir + k) % 8
            dy, dx = dirs[d]
            if inside(py + dy, px + dx):
                found = (px + dx, py + dy, d)
                break
        if found is None:
            break
        nx, ny, d = found
        if first_step is None:
            first_step = (nx, ny)
        bdir = (d + 4) % 8
        px, py = nx, ny
        if (px, py) == (sx, sy):
            # Jacob's stopping rule: stop when re-entering the start
            # pixel would repeat the first step.
            nxt = None
            for k in range(1, 9):
                dd = (bdir + k) % 8
                dy, dx = dirs[dd]
                if inside(py + dy, px + dx):
                    nxt = (px + dx, py + dy)
                    break
            if nxt == first_step:
                break
            continue
        contour.append((px, py))
        if len(contour) > 10000:
            break
    return contour


def douglas_peucker(pts, eps):
    # Simplify a closed polygon ring, keeping real corners and dropping
    # the 1 px staircase of the JPEG mask.
    def perp_dist(p, a, b):
        ax, ay = a
        bx, by = b
        px, py = p
        dx, dy = bx - ax, by - ay
        if dx == 0 and dy == 0:
            return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
        return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5

    def simplify(chain):
        if len(chain) < 3:
            return chain
        a, b = chain[0], chain[-1]
        dmax, idx = 0.0, 0
        for i in range(1, len(chain) - 1):
            d = perp_dist(chain[i], a, b)
            if d > dmax:
                dmax, idx = d, i
        if dmax > eps:
            return simplify(chain[: idx + 1])[:-1] + simplify(chain[idx:])
        return [a, b]

    ring = pts + [pts[0]]
    return simplify(ring)[:-1]


def bird_polys(eps=1.0, eye_eps=0.5):
    # Outer silhouette plus the eye hole, as simplified polygons.
    # The eye is tiny (11 px), so it gets a smaller epsilon than the body.
    m = bird_mask()
    outer = douglas_peucker(trace_boundary(m), eps)
    bg = ~m
    blab, bn = ndimage.label(bg)
    border = set(
        np.unique(
            np.concatenate([blab[0, :], blab[-1, :], blab[:, 0], blab[:, -1]])
        )
    )
    eye = None
    for i in range(1, bn + 1):
        if i not in border and (blab == i).sum() >= 4:
            eye = douglas_peucker(trace_boundary(blab == i), eye_eps)
    return outer, eye


def bird_alpha(width, eps=1.0):
    # Bird silhouette rasterized from the traced polygons at 4x
    # supersampling, then downscaled: clean straight edges and smooth
    # anti-aliasing, no JPEG staircase.
    outer, eye = bird_polys(eps)
    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    ss = 4
    scale = (width * ss) / bw
    h = int(round(bh * scale))
    img = Image.new("L", (width * ss, h), 0)
    d = ImageDraw.Draw(img)

    def map_pts(pts):
        return [((x - x0) * scale, (y - y0) * scale) for (x, y) in pts]

    d.polygon(map_pts(outer), fill=255)
    if eye:
        d.polygon(map_pts(eye), fill=0)
    return img.resize((width, int(round(bh * width / bw))), Image.LANCZOS)


def rounded_mask(size, box, radius):
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle(box, radius=radius, fill=255)
    return mask


def vgrad(size, top, bottom):
    # Vertical RGBA gradient over a square canvas.
    t = np.linspace(0, 1, size, dtype=np.float64)[:, None, None]
    top = np.array(top, dtype=np.float64)
    bottom = np.array(bottom, dtype=np.float64)
    arr = top + (bottom - top) * t
    arr = np.repeat(arr, size, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def radial_glow(size, center, radius, color, peak):
    # Soft radial glow, white fading to transparent.
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    d = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2) / radius
    a = np.clip(1 - d, 0, 1) ** 2 * peak
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, 0:3] = color
    arr[:, :, 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def build_icon(size=512):
    S = size
    tile = (36, 36, S - 36, S - 36)
    radius = 112

    # Background: near-black navy, slightly lighter toward the top.
    bg = vgrad(S, (10, 22, 38, 255), (0, 6, 12, 255)).convert("RGBA")
    bg.alpha_composite(radial_glow(S, (S // 2, S // 2 - 40), 340, (38, 64, 110), 90))

    # Tile drop shadow.
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow)
    ds.rounded_rectangle(
        [tile[0], tile[1] + 12, tile[2], tile[3] + 12], radius=radius, fill=(0, 0, 0, 140)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    bg.alpha_composite(shadow)

    # Tile glass fill: white gradient over navy, clipped to the tile.
    fill = vgrad(S, (255, 255, 255, 42), (255, 255, 255, 10))
    tile_mask = rounded_mask(S, tile, radius)
    glass = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    glass.paste(fill, (0, 0), tile_mask)
    # Refraction hint: a lighter navy blob, offset up-left inside the tile.
    blob = radial_glow(S, (S // 2 - 60, S // 2 - 90), 260, (52, 84, 138), 110)
    inner = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    inner.alpha_composite(blob)
    inner.putalpha(Image.composite(inner.split()[3], Image.new("L", (S, S), 0), tile_mask))
    glass.alpha_composite(inner)
    # Top sheen.
    sheen = radial_glow(S, (S // 2, tile[1] + 40), 300, (255, 255, 255), 100)
    sheen.putalpha(Image.composite(sheen.split()[3], Image.new("L", (S, S), 0), tile_mask))
    glass.alpha_composite(sheen)
    # Bottom inner shade.
    shade = vgrad(S, (0, 0, 0, 0), (0, 0, 0, 70))
    shade.putalpha(Image.composite(shade.split()[3], Image.new("L", (S, S), 0), tile_mask))
    glass.alpha_composite(shade)
    bg.alpha_composite(glass)

    # Rim: bright outline, plus faint chromatic offsets left/right.
    rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(rim)
    dr.rounded_rectangle([tile[0] - 2, tile[1], tile[2] - 2, tile[3]], radius=radius, outline=(255, 90, 90, 40), width=2)
    dr.rounded_rectangle([tile[0] + 2, tile[1], tile[2] + 2, tile[3]], radius=radius, outline=(90, 150, 255, 40), width=2)
    dr.rounded_rectangle(tile, radius=radius, outline=(255, 255, 255, 255), width=3)
    dr.rounded_rectangle([tile[0] + 2, tile[1] + 2, tile[2] - 2, tile[3] - 2], radius=radius - 2, outline=(255, 255, 255, 70), width=1)
    bg.alpha_composite(rim)

    # Small bubble highlight on the top-right rim.
    bubble = radial_glow(S, (tile[2] - 70, tile[1] + 46), 26, (255, 255, 255), 200)
    bg.alpha_composite(bubble)

    # Bird: white, from the original mark, with a soft shadow.
    bw = 240
    bird = bird_alpha(bw)
    bh = bird.size[1]
    bx = (S - bw) // 2
    by = (S - bh) // 2 - 8
    shadow_img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    black = Image.new("RGBA", bird.size, (0, 0, 0, 255))
    black.putalpha(bird)
    shadow_img.paste(black, (bx, by + 7), black)
    shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(6))
    bg.alpha_composite(shadow_img)
    white = Image.new("RGBA", bird.size, (255, 255, 255, 255))
    white.putalpha(bird)
    bg.alpha_composite(white, (bx, by))

    return bg


def main():
    master = build_icon(512)
    master.save(f"{OUT_ICONS}/icon.png")
    for name, s in [("128x128@2x", 256), ("128x128", 128), ("32x32", 32)]:
        master.resize((s, s), Image.LANCZOS).save(f"{OUT_ICONS}/{name}.png")
    print("icons written: icon.png 512, 128x128@2x 256, 128x128, 32x32")

    # Fidelity check: polygon rasterized at native size vs the mask.
    m = bird_mask()
    outer, eye = bird_polys()
    native = Image.new("L", (m.shape[1], m.shape[0]), 0)
    dn = ImageDraw.Draw(native)
    dn.polygon([(x + 0.5, y + 0.5) for (x, y) in outer], fill=255)
    if eye:
        dn.polygon([(x + 0.5, y + 0.5) for (x, y) in eye], fill=0)
    back = np.asarray(native) > 127
    inter = np.logical_and(m, back).sum()
    union = np.logical_or(m, back).sum()
    print("polygon silhouette IoU (native size):", round(float(inter) / union, 3))


if __name__ == "__main__":
    main()
