"""Shaded and depth pictures of the part from named cameras, with an axis gizmo on every panel.

* Every panel carries an axis gizmo in the mesh's own coordinate frame, derived from the camera basis, never
  typed by hand, so it cannot disagree with the picture.
* Panel titles name only where the camera sits.  Nothing on the sheet hints at what the parts are.
* A shaded view colours a face by which way it points, so a recess whose floor is parallel to the face around
  it is simply not in the picture; the depth sheet, how far each point is from the camera, shows it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (255, 255, 255)
SURFACE = np.array([196, 200, 206], dtype=np.float64)
AXIS_COLOURS = {"x": (214, 64, 52), "y": (46, 150, 72), "z": (40, 96, 200)}


def camera(forward, up):
    """Orthonormal (right, up, forward) with forward pointing into the screen."""
    f = np.asarray(forward, dtype=np.float64)
    f /= np.linalg.norm(f)
    u = np.asarray(up, dtype=np.float64)
    u = u - f * (u @ f)
    u /= np.linalg.norm(u)
    # forward x up gives the viewer's right hand, so right x up points back at
    # the viewer.  The reverse order mirrors every panel: the labels still agree
    # with the pixels, but anything reasoned about as left or right comes out
    # on the wrong side.
    r = np.cross(f, u)
    return r, u, f


def signed_axis(vector) -> str:
    axis = int(np.argmax(np.abs(vector)))
    return ("+" if vector[axis] > 0 else "-") + "xyz"[axis]


# Camera position is stated as the side of the model it sits on; forward is the
# opposite direction.  Up is +y for the four side views.
VIEWS = [
    ("camera on -z side", (0, 0, 1), (0, 1, 0)),
    ("camera on +z side", (0, 0, -1), (0, 1, 0)),
    ("camera on -x side", (1, 0, 0), (0, 1, 0)),
    ("camera on +x side", (-1, 0, 0), (0, 1, 0)),
    ("camera on +y side (above)", (0, -1, 0), (0, 0, -1)),
    ("camera on -y side (below)", (0, 1, 0), (0, 0, 1)),
    ("oblique, camera at (-x, +y, -z)", (1, -1, 1), (0, 1, 0)),
]


# Every camera a caller may ask for by name: the six sides, and the eight corners looking in.
SIDES = {
    "-z": VIEWS[0], "+z": VIEWS[1], "-x": VIEWS[2], "+x": VIEWS[3], "+y": VIEWS[4], "-y": VIEWS[5],
}
for _sx in "+-":
    for _sy in "+-":
        for _sz in "+-":
            _pos = tuple(1 if c == "+" else -1 for c in (_sx, _sy, _sz))
            SIDES[f"{_sx}x{_sy}y{_sz}z"] = (f"oblique, camera at ({_sx}x, {_sy}y, {_sz}z)",
                                            tuple(-v for v in _pos), (0, 1, 0))


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def rasterise(vertices, faces, centre, span, forward, up, size):
    """Per-pixel depth and normal, by z-buffer.

    A recess whose floor is parallel to the face around it has that face's normal, so a picture
    shaded by normal alone paints the two the same and the recess is simply not in it.  The
    difference between them is how far each lies from the camera, which a depth map carries
    directly.  Three pictures of the same geometry: what it looks like, how far away each point is,
    and which way each point faces.
    """
    r, u, f = camera(forward, up)
    p = vertices - centre
    scale = size * 0.72 / span
    sx = size / 2 + (p @ r) * scale
    sy = size * 0.55 - (p @ u) * scale
    sz = p @ f                                            # larger is further from the camera

    zbuf = np.full((size, size), np.inf)
    nrm = np.zeros((size, size, 3))
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)

    for i, (a, b, c) in enumerate(faces):
        xs, ys, zs = sx[[a, b, c]], sy[[a, b, c]], sz[[a, b, c]]
        x0, x1 = int(max(0, np.floor(xs.min()))), int(min(size - 1, np.ceil(xs.max())))
        y0, y1 = int(max(0, np.floor(ys.min()))), int(min(size - 1, np.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = ((ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2]))
        if abs(d) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
        patch = zbuf[y0:y1 + 1, x0:x1 + 1]
        take = inside & (z < patch)
        patch[take] = z[take]
        nrm[y0:y1 + 1, x0:x1 + 1][take] = normal[i]
    return zbuf, nrm, camera(forward, up)


def depth_panel(zbuf, title, size):
    seen = np.isfinite(zbuf)
    img = np.zeros((size, size, 3), np.uint8)
    if seen.any():
        near, far = zbuf[seen].min(), zbuf[seen].max()
        scale = 1.0 if far - near < 1e-9 else (far - near)
        grey = 255 - (zbuf - near) / scale * 195          # near bright, far dark, nothing below 60
        img[seen] = np.clip(grey, 60, 255)[seen][:, None]
    return label(Image.fromarray(img), title, size)


def label(image, title, size):
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, size - 1, size - 1], outline=(150, 150, 150))
    draw.text((10, 8), title, fill=(255, 255, 255), font=font(18))
    return image


def render_panel(vertices, faces, centre, span, title, forward, up, size, colours=None):
    r, u, f = camera(forward, up)
    p = vertices - centre
    scale = size * 0.72 / span
    sx = size / 2 + (p @ r) * scale
    sy = size * 0.55 - (p @ u) * scale
    depth = p @ f

    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    key = -f * 0.8 + u * 0.45 + r * 0.25
    key /= np.linalg.norm(key)
    shade = 0.30 + 0.70 * np.abs(normal @ key)

    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    order = np.argsort(-depth[faces].mean(axis=1))          # far faces first
    for i in order:
        a, b, c = faces[i]
        base = SURFACE if colours is None else colours[i]
        colour = tuple(int(v) for v in np.clip(base * shade[i], 0, 255))
        draw.polygon([(sx[a], sy[a]), (sx[b], sy[b]), (sx[c], sy[c])], fill=colour)

    draw.rectangle([0, 0, size - 1, size - 1], outline=(150, 150, 150))
    draw.text((10, 8), title, fill=(20, 20, 20), font=font(18))
    draw.text((10, 32), f"image right = {signed_axis(r)}   image up = {signed_axis(u)}",
              fill=(70, 70, 70), font=font(15))

    # Axis gizmo, bottom-left: arrows for in-plane axes, text for the rest.
    ox, oy, length = 62, size - 62, 42
    notes = []
    for name, unit in zip("xyz", np.eye(3)):
        dx, dy = unit @ r, -(unit @ u)
        colour = AXIS_COLOURS[name]
        if np.hypot(dx, dy) < 0.25:
            toward = "toward viewer" if unit @ f < 0 else "into screen"
            notes.append((f"+{name}: {toward}", colour))
            continue
        ex, ey = ox + dx * length, oy + dy * length
        draw.line([(ox, oy), (ex, ey)], fill=colour, width=4)
        draw.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=colour)
        draw.text((ex + 6 * np.sign(dx or 1), ey - 18), f"+{name}", fill=colour, font=font(17))
    for k, (text, colour) in enumerate(notes):
        draw.text((120, size - 50 + 20 * k), text, fill=colour, font=font(15))
    return image


def sheets(vertices, faces, views=None, size=720, region=None, depth=True, shaded=True, colours=None):
    """(shaded sheet, depth sheet) for the given cameras (default: the seven views), framed on the part or on
    `region` = [[xlo, xhi], [ylo, yhi], [zlo, zhi]].  `colours`, one per triangle, replaces the single surface
    colour in the shaded sheet; the shading by direction stays, so the shape reads as before."""
    views = views or VIEWS
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    if region is not None:
        lo = np.array([r[0] for r in region], dtype=np.float64)
        hi = np.array([r[1] for r in region], dtype=np.float64)
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    cols = min(3, len(views))
    rows = -(-len(views) // cols)
    out_shaded = Image.new("RGB", (cols * size, rows * size), BACKGROUND) if shaded else None
    out_depth = Image.new("RGB", (cols * size, rows * size), (0, 0, 0)) if depth else None
    for index, (title, forward, up) in enumerate(views):
        name = title if region is None else f"{title}   [framed on a part of the whole]"
        at = ((index % cols) * size, (index // cols) * size)
        if shaded:
            out_shaded.paste(render_panel(vertices, faces, centre, span, name, forward, up, size, colours), at)
        if depth:
            zbuf, _, _ = rasterise(vertices, faces, centre, span, forward, up, size)
            out_depth.paste(depth_panel(zbuf, name, size), at)
    return out_shaded, out_depth
