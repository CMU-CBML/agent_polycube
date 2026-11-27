"""One-cell ways out of an edge-only contact, with what each one changes.  Facts only: nothing is chosen or applied.

Where two solid cells meet only along an edge, four cells stand round that edge: the two solid ones and two empty
ones.  The contact goes if one empty cell is filled (the edge becomes a concave corner) or one solid cell is removed.
Both kinds change the air as well as the solid: filling can close a passage, removing can open one (filling
an opening under a stray column closes the opening; removing the column keeps it).  Which one is right depends
on the source, so the program lists every such change with its
objective results and the cells round it, and the model chooses.

'after' gives genus only when the boundary is a valid closed surface (otherwise the Euler number
is not a genus); contacts after a change are counted in places, the unit of edge_only_contacts_at; filling an empty
cell with a through-hole cell is listed where air lies on both sides of it along one axis (it ends the contact and
keeps that passage); when the list is cut, fills, through-hole fills and removes share it.
"""
import numpy as np

from .lattice import SUB, occupancy, topology
from .manifold import defects

SIDES = (("-x", (-1, 0, 0)), ("+x", (1, 0, 0)), ("-y", (0, -1, 0)), ("+y", (0, 1, 0)),
         ("-z", (0, 0, -1)), ("+z", (0, 0, 1)))
MAX_OPTIONS = 24                       # each option is one topology check of the whole grid


def _cells_round(c1, c2):
    """The two other cells round the edge shared by diagonal neighbours c1 and c2."""
    i, j = [k for k in range(3) if c1[k] != c2[k]]
    a, b = list(c1), list(c1)
    a[j], b[i] = c2[j], c2[i]
    return [tuple(a), tuple(b)]


def _round(grid, cell):
    out = []
    for side, d in SIDES:
        q = tuple(cell[k] + d[k] for k in range(3))
        if not all(0 <= q[k] < grid.shape[k] for k in range(3)):
            out.append(f"{side} outside")
        elif grid[q] == ".":
            out.append(f"{side} air")
        else:
            out.append(f"{side} {'solid' if grid[q] == '#' else grid[q]}")
    return ", ".join(out)


def _places(occ, d):
    """Edge-only and point-only contacts counted as places (one per pair of solid grid cells), as build lists them."""
    def solid_cells(sub_cells):
        return tuple(sorted({tuple(int(v) // SUB for v in q) for q in sub_cells
                             if all(0 <= q[k] < occ.shape[k] for k in range(3)) and occ[tuple(q)]}))
    edges = {(e["axis"], solid_cells(e["incident_cells"])) for e in d["edges"]}
    return len(edges), d["point_only_vertex_count"]


def _state(grid):
    occ = occupancy(grid)
    t, d = topology(occ), defects(occ)
    edges, points = _places(occ, d)
    return {"boundary_valid": bool(d["valid"]),
            "genus": t["genus"] if d["valid"] else "not defined: edge or point contacts remain",
            "components": t["components"], "enclosed_voids": t["cavities"],
            "edge_only_contact_places": edges, "point_only_contacts": points}


def _through_axes(grid, cell):
    """Axes along which both neighbours of an empty cell are air or outside: a T there keeps that passage."""
    out = []
    for k in range(3):
        ends = []
        for step in (-1, 1):
            q = list(cell); q[k] += step
            ends.append(not 0 <= q[k] < grid.shape[k] or grid[tuple(q)] == ".")
        if all(ends):
            out.append("xyz"[k])
    return out


def edge_contact_options(grid, contacts):
    """grid: parsed layers (object array).  contacts: [(cell_a, cell_b), ...], the two solid cells of each
    edge-only contact.  Returns (options, truncated)."""
    grid = np.asarray(grid, dtype=object)
    edits = {}                                          # (change, cell) -> contacts it removes
    for n, (a, b) in enumerate(contacts):
        a, b = tuple(int(v) for v in a), tuple(int(v) for v in b)
        if sum(a[k] != b[k] for k in range(3)) != 2:
            continue                                    # not diagonal neighbours: not one shared edge
        for cell in (a, b):
            if grid[cell] != ".":
                edits.setdefault(("remove", cell), set()).add(n)
        for cell in _cells_round(a, b):
            if all(0 <= cell[k] < grid.shape[k] for k in range(3)) and grid[cell] == ".":
                edits.setdefault(("fill", cell), set()).add(n)
                for axis in _through_axes(grid, cell):
                    edits.setdefault((f"fill T{axis}", cell), set()).add(n)
    # the three kinds share the list when it is cut, each kind best-first (most contacts removed)
    kinds = {}
    for e in sorted(edits, key=lambda e: (-len(edits[e]), e[1], e[0])):
        kinds.setdefault(e[0].split()[0] + (" T" if " T" in e[0] else ""), []).append(e)
    queues = [kinds[k] for k in ("remove", "fill", "fill T") if k in kinds]
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    options = []
    for change, cell in order[:MAX_OPTIONS]:
        g = grid.copy()
        before = g[cell]
        g[cell] = "." if change == "remove" else ("#" if change == "fill" else change.split()[1])
        label = f"fill {list(cell)} with {change.split()[1]}" if " T" in change else f"{change} {list(cell)}"
        options.append({"change": label + (f" (a {before} cell)" if change == "remove" and before != "#" else ""),
                        "removes_listed_contacts": len(edits[(change, cell)]),
                        "around_that_cell": _round(grid, cell),
                        "after": _state(g)})
    return options, len(order) > MAX_OPTIONS


NOTE = ("Each option changes one cell to remove one or more of the listed edge-only contacts; 'after' is the whole "
        "grid with only that change, its contacts counted in places as in edge_only_contacts_at, and its genus given "
        "only when the boundary is valid. Filling makes an air cell solid, filling with a through-hole cell keeps the "
        "air passage along that axis, and removing makes a solid cell air; each can close or open an air passage: "
        "'around_that_cell' says what touches that cell on each side now. The program does not choose, and a change "
        "outside this list is also possible.")
