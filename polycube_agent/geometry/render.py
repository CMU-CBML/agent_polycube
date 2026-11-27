"""Flat-shaded orthographic panels of a triangle mesh, with per-triangle colours.

Triangles are painted far to near by default; build comparisons ask for per-pixel depth testing, which stays
correct through thin geometry.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


LINE_INK = (30, 40, 60)


def basis(forward, up):
    f = np.asarray(forward, float); f /= np.linalg.norm(f)
    u = np.asarray(up, float); u -= f * (u @ f); u /= np.linalg.norm(u)
    return np.cross(f, u), u, f


def signed(v):
    k = int(np.argmax(np.abs(v)))
    return ("+" if v[k] > 0 else "-") + "xyz"[k]


def panel(tris, colours, centre, span, title, forward, up, size, *, depth_test=False, lines=None):
    r, u, f = basis(forward, up)
    p = tris - centre
    scale = size * 0.70 / span
    sx = size / 2 + (p @ r) * scale
    sy = size * 0.56 - (p @ u) * scale
    vertex_depth = p @ f
    depth = vertex_depth.mean(axis=1)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = -f * 0.8 + u * 0.45 + r * 0.25
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    if depth_test:
        # Per-pixel visibility: sorting whole triangles by their centre can paint a rear
        # cavity through a thin front wall.  Callers ask for it; the plain views keep the painter's order.
        pixels = np.full((size, size, 3), 255, dtype=np.uint8)
        zbuffer = np.full((size, size), np.inf)
        for i in range(len(tris)):
            xs, ys = sx[i], sy[i]
            x0, x1 = max(0, int(np.floor(xs.min()))), min(size - 1, int(np.ceil(xs.max())))
            y0, y1 = max(0, int(np.floor(ys.min()))), min(size - 1, int(np.ceil(ys.max())))
            if x1 < x0 or y1 < y0:
                continue
            denominator = ((ys[1] - ys[2]) * (xs[0] - xs[2]) +
                           (xs[2] - xs[1]) * (ys[0] - ys[2]))
            if abs(denominator) < 1e-12:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            a = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / denominator
            b = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / denominator
            c = 1 - a - b
            z = a * vertex_depth[i, 0] + b * vertex_depth[i, 1] + c * vertex_depth[i, 2]
            tile = zbuffer[y0:y1 + 1, x0:x1 + 1]
            seen = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9) & (z < tile)
            tile[seen] = z[seen]
            pixels[y0:y1 + 1, x0:x1 + 1][seen] = np.clip(np.asarray(colours[i]) * shade[i], 0, 255)
        if lines is not None and len(lines):
            # segments lying on faces (e.g. the four hexahedra of a THC), each as (start, end, face normal):
            # drawn where the face turns to the camera and the line is not behind another face; the
            # tolerance is a small part of the object so a line on a face shows
            eps = 2e-3 * span
            for a3, b3, normal in np.asarray(lines, float):
                if normal @ f > -0.05:                                  # the face is edge-on or turned away
                    continue
                pa, pb = a3 - centre, b3 - centre
                ax, ay = size / 2 + (pa @ r) * scale, size * 0.56 - (pa @ u) * scale
                bx, by = size / 2 + (pb @ r) * scale, size * 0.56 - (pb @ u) * scale
                steps = max(2, int(np.hypot(bx - ax, by - ay) * 2))
                t = np.linspace(0, 1, steps)
                xs, ys = np.floor(ax + (bx - ax) * t).astype(int), np.floor(ay + (by - ay) * t).astype(int)
                zs = pa @ f + (pb @ f - pa @ f) * t
                ok = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
                xs, ys, zs = xs[ok], ys[ok], zs[ok]
                show = zs <= zbuffer[ys, xs] + eps
                pixels[ys[show], xs[show]] = LINE_INK
        img = Image.fromarray(pixels)
    else:
        img = Image.new("RGB", (size, size), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for i in np.argsort(-depth):
            col = tuple(int(c * shade[i]) for c in colours[i])
            d.polygon([(sx[i, k], sy[i, k]) for k in range(3)], fill=col)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, size - 1, size - 1], outline=(160, 160, 160))
    d.text((8, 6), title, fill=(20, 20, 20), font=font(15))
    d.text((8, 26), f"right={signed(r)}  up={signed(u)}", fill=(90, 90, 90), font=font(13))
    return img
