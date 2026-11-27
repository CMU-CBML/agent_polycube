"""Orienting an organic shape before any grid is laid on it: which way is up, then the turn about the vertical.

The polycube is built on the mesh's own axes, so a shape standing at a slant has no square layout: its limbs fall
to different nearest axes and a symmetric body gets an asymmetric grid.  Which way a shape squarely faces is a
judgement of what it is, which a program cannot make, so the program only turns and draws candidates and the
model picks one.  About the vertical only the angle modulo 90 degrees matters (facing front, back or either side
are all square), so the candidates are 0, 15, ..., 75 degrees.

Some shapes do not stand along y at all (lying on the side or on the belly), and turning them about y only spins
them in their own body plane.  So the shape is first tilted: the model picks which of 18 directions is up
(candidate 1: as given; the other five axis directions; the twelve 45-degree diagonals between two axes), each
candidate drawn by two level cameras.
"""

from __future__ import annotations


import numpy as np
from PIL import Image, ImageDraw

from .views import font, render_panel

FRONT = ("camera on -z side", (0, 0, 1), (0, 1, 0))
TOP = ("camera on +y side (above)", (0, -1, 0), (0, 0, -1))


def turn_y(V: np.ndarray, degrees: float) -> np.ndarray:
    """V turned by `degrees` about the vertical (y) axis through the middle of its bounding box."""
    t = np.radians(degrees)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    mid = (V.max(0) + V.min(0)) / 2
    return (V - mid) @ R.T + mid


def turned_obj(text: str, W: np.ndarray) -> str:
    """The OBJ text with its vertex lines replaced by W, every other line (faces and their order) unchanged."""
    lines, k = [], 0
    for line in text.splitlines():
        if line.startswith("v "):
            lines.append("v %.6f %.6f %.6f" % tuple(W[k]))
            k += 1
        else:
            lines.append(line)
    if k != len(W):
        raise ValueError(f"{k} vertex lines but {len(W)} vertices")
    return "\n".join(lines) + "\n"


def tilt_to_up(d) -> np.ndarray:
    """The shortest rotation taking the unit vector d onto +y."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    y = np.array([0.0, 1.0, 0.0])
    c = float(d @ y)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])                  # upside down: half a turn about x
    k = np.cross(d, y); k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sqrt(1 - c * c) * K + (1 - c) * K @ K


def plain_panel(V, F, centre, span, forward, up, size):
    """The shape shaded by direction, nothing else drawn: in a small tile the axis gizmo and captions of the
    views would cover it."""
    from .views import SURFACE, camera
    r, u, f = camera(forward, up)
    p = V - centre
    scale = size * 0.9 / span
    sx, sy, depth = size / 2 + (p @ r) * scale, size / 2 - (p @ u) * scale, p @ f
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    key = -f * 0.8 + u * 0.45 + r * 0.25
    shade = 0.30 + 0.70 * np.abs(n @ (key / np.linalg.norm(key)))
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for i in np.argsort(-depth[F].mean(axis=1)):
        a, b, c = F[i]
        d.polygon([(sx[a], sy[a]), (sx[b], sy[b]), (sx[c], sy[c])],
                  fill=tuple(int(v) for v in np.clip(SURFACE * shade[i], 0, 255)))
    d.rectangle([0, 0, size - 1, size - 1], outline=(150, 150, 150))
    return img


def tilt_ups() -> list:
    """Candidate up directions: +y (the shape as given) first, the other five axes, then the twelve 45-degree
    diagonals between two axes.  With the axes alone, a shape whose up lies between two axes looks equally slanted
    in every candidate."""
    axes = [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    diagonals = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 2]
    return [np.array(v, float) / np.linalg.norm(v) for v in axes + diagonals]


def tilt_sheet(V: np.ndarray, F: np.ndarray, dirs, size: int = 220) -> Image.Image:
    """For each candidate up direction, the shape tilted so that direction points up, seen by two level cameras
    (from the front and from the side), all framed alike, numbered from 1.  Two cameras because one hides any tilt
    toward or away from itself."""
    mid = (V.max(0) + V.min(0)) / 2
    span = 2 * float(np.linalg.norm(V - mid, axis=1).max()) + 1e-12
    pairs_per_row = 3                                   # 18 candidates: 6 rows
    rows = -(-len(dirs) // pairs_per_row)
    sheet = Image.new("RGB", (pairs_per_row * 2 * size, rows * (size + 26)), "white")
    d = ImageDraw.Draw(sheet)
    for k, up in enumerate(dirs):
        W = (V - mid) @ tilt_to_up(up).T + mid
        x, y = (k % pairs_per_row) * 2 * size, (k // pairs_per_row) * (size + 26)
        d.text((x + 6, y + 3), f"candidate {k + 1}   (left: from the front, right: from the side)", fill=(0, 0, 0), font=font(15))
        sheet.paste(plain_panel(W, F, mid, span, (0, 0, 1), (0, 1, 0), size), (x, y + 26))
        sheet.paste(plain_panel(W, F, mid, span, (-1, 0, 0), (0, 1, 0), size), (x + size, y + 26))
        d.line([(x, y), (x, y + size + 26)], fill=(90, 90, 90), width=2)
    return sheet


def candidate_sheet(V: np.ndarray, F: np.ndarray, angles, size: int = 300, columns: int = 3) -> Image.Image:
    """For each candidate turn, the front view above the view from above, all framed alike, numbered from 1."""
    mid = (V.max(0) + V.min(0)) / 2
    span = 2 * float(np.linalg.norm((V - mid)[:, [0, 2]], axis=1).max()) + 1e-12
    span = max(span, float(np.ptp(V[:, 1])))
    rows = -(-len(angles) // columns)
    sheet = Image.new("RGB", (columns * size, rows * (2 * size + 30)), "white")
    d = ImageDraw.Draw(sheet)
    for k, a in enumerate(angles):
        W = turn_y(V, a)
        x, y = (k % columns) * size, (k // columns) * (2 * size + 30)
        d.text((x + 10, y + 4), f"candidate {k + 1}", fill=(0, 0, 0), font=font(20))
        for j, (title, fwd, up) in enumerate((FRONT, TOP)):
            sheet.paste(render_panel(W, F, mid, span, title, fwd, up, size), (x, y + 30 + j * size))
    return sheet


def read_choice(answer: str, n: int) -> int:
    """The candidate number from <candidate>N</candidate>, 1..n.  The same number written more than once, or
    with the '>' left out, is still one choice: a reply naming one candidate unambiguously is not failed on its
    format; two different numbers are not one choice."""
    import re
    found = {int(x) for x in re.findall(r"<candidate>?\s*(\d+)\s*</candidate>", answer or "")}
    if len(found) != 1:
        raise ValueError("give exactly one <candidate>N</candidate>")
    k = found.pop()
    if not 1 <= k <= n:
        raise ValueError(f"candidate must be 1..{n}")
    return k
