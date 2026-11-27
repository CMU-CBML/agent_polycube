"""Deterministically expand model-authored coordinates, without interpreting intent."""
import hashlib
import json
import math
import re

import numpy as np

from polycube_agent.environment.workspace import _sha
from polycube_agent.geometry.lattice import parse_layers
from polycube_agent.tools.registry import Result

TOKENS = ['#', '.', 'Tx', 'Ty', 'Tz']        # a blind hole is a T with a closing cube (#) behind it
NAME = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")
VECTOR = {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}, 'minItems': 3, 'maxItems': 3}
VALUE = {'type': 'string', 'enum': TOKENS}


def format_failure(exc):
    """A grid that does not parse: every error at once, bounded for pathological input."""
    errors = exc.errors[:50]
    return {"ok": False, "format_valid": False, "error_code": "invalid_grid_format",
            "error": errors[0], "errors": errors, "error_count": len(exc.errors),
            "errors_truncated": len(exc.errors) > len(errors)}


PART = {'type': 'string', 'minLength': 1, 'maxLength': 40}
LABELS_NOTE = ('Each operation may also carry "part": the name of the part that box builds, as in your parts list. '
               'The cells of a box take its name (an operation without one leaves its cells unnamed, which counts '
               'as body; "body" is also body). build then reports every pair of differently named parts whose '
               'cells share a face.')


def operation_schema(edit=False, labels=False):
    properties = {'min': VECTOR, 'max': VECTOR, 'value': VALUE}
    if edit:
        properties['expect'] = VALUE                    # what the base holds; any token may be read
    required = list(properties)
    if labels:
        properties['part'] = PART                       # optional: the program never guesses a name
    return {'type': 'array', 'maxItems': 1000, 'items': {'type': 'object',
            'properties': properties, 'required': required, 'additionalProperties': False}}


def part_name(value, label):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 40:
        raise ValueError(f'{label} must be a name of 1-40 characters')
    value = value.strip()
    return None if value.lower() == 'body' else value


def read_labels(ws, name, shape):
    """The part name of every cell of a saved grid (None = body); all None if it was saved without names."""
    labels = np.full(shape, None, dtype=object)
    rel = f'grid_labels/{name}.json'
    if rel in ws.manifest:
        for part, cells in json.loads(ws.get(rel).read_text()).items():
            for c in cells:
                labels[tuple(c)] = part
    return labels


def vector(value, label):
    if not isinstance(value, list) or len(value) != 3 or any(type(v) is not int for v in value):
        raise ValueError(f'{label} must be three integers in [x,y,z] order (not booleans)')
    return value


def token(value, label):
    if not isinstance(value, str) or value not in TOKENS:
        raise ValueError(f'{label} must be one of {TOKENS}')


def recorded_grid(ws, name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError('invalid base name')
    rel = f'grids/{name}.txt'
    path = ws.get(rel)
    if _sha(path) != ws.manifest[rel]['sha256']:
        raise ValueError('base grid changed after recording')
    return parse_layers(path.read_text()), ws.manifest[rel]['sha256']


def serialize(grid):
    nx, ny, nz = grid.shape
    lines = [f'# grid x={nx} y={ny} z={nz}']
    for y in range(ny - 1, -1, -1):
        lines.append(f'layer y={y}')
        lines.extend(' '.join(grid[:, y, z]) for z in range(nz))
    return '\n'.join(lines) + '\n'


def apply_operations(grid, operations, edit=False, labels=None):
    if not isinstance(operations, list) or len(operations) > 1000:
        raise ValueError('operations must be a list with at most 1000 entries')
    touched = np.zeros(grid.shape, dtype=bool)
    result = grid.copy()
    receipts = []
    for index, op in enumerate(operations):
        fields = {'min', 'max', 'value'} | ({'expect'} if edit else set())
        allowed = fields | ({'part'} if labels is not None else set())
        if not isinstance(op, dict) or not fields <= set(op) <= allowed:
            raise ValueError(f'operation {index}: expected exactly {sorted(fields)}'
                             + (' and optionally part' if labels is not None else ''))
        lo, hi = vector(op['min'], f'operation {index} min'), vector(op['max'], f'operation {index} max')
        if any(not 0 <= lo[k] <= hi[k] < grid.shape[k] for k in range(3)):
            raise ValueError(f'operation {index}: invalid inclusive bounds for size {list(grid.shape)}')
        token(op['value'], f'operation {index} value')
        region = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
        if touched[region].any():
            raise ValueError(f'operation {index}: overlaps an earlier operation; split into disjoint boxes')
        before = grid[region]
        if edit:
            token(op['expect'], f'operation {index} expect')
            mismatch = before != op['expect']
            if mismatch.any():
                at = np.argwhere(mismatch)[0] + np.array(lo)
                raise ValueError(f'operation {index}: expect {op["expect"]!r} at {at.tolist()}, '
                                 f'found {grid[tuple(at)]!r}; nothing saved')
        values, counts = np.unique(before, return_counts=True)
        receipts.append({**op, 'cells': int(before.size),
                         'changed_cells': int((before != op['value']).sum()),
                         'before_counts': dict(zip(values.tolist(), counts.tolist()))})
        result[region] = op['value']
        touched[region] = True
        if labels is not None:
            name = part_name(op['part'], f'operation {index} part') if 'part' in op else None
            labels[region] = name if op['value'] != '.' else None
    return result, receipts


def execute(ws, name, *, size=None, fill=None, base=None, operations=None, edit=False, extra=None,
            part_labels=False):
    try:
        if extra:
            raise ValueError(f'unknown fields: {sorted(extra)}')
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError('name: 1–40 letters/digits/_/-')
        grid_path, spec_path = f'grids/{name}.txt', f'grid_specs/{name}.json'
        for path in (grid_path, spec_path):
            if path in ws.manifest or ws.path(path).exists():
                raise ValueError('attempt exists; use a new name (earlier candidates are immutable)')
        request = {'name': name, 'operations': operations}
        parent_sha = None
        if edit:
            grid, parent_sha = recorded_grid(ws, base)
            request['base'] = base
        else:
            vector(size, 'size')
            if min(size) <= 0 or math.prod(size) > 250000:
                raise ValueError('size must be positive and at most 250000 cells')
            token(fill, 'fill')
            grid = np.full(size, fill, dtype=object)
            request.update(size=size, fill=fill)
        labels = None
        if part_labels:
            labels = read_labels(ws, base, grid.shape) if edit else np.full(grid.shape, None, dtype=object)
        expanded, receipts = apply_operations(grid, operations, edit, labels)
        text = serialize(expanded)
        if not np.array_equal(parse_layers(text), expanded):
            raise ValueError('internal serialization roundtrip mismatch')
    except (ValueError, KeyError, OSError) as exc:
        return Result({'ok': False, 'saved': False, 'error': str(exc)})
    by = 'edit_grid' if edit else 'create_grid'
    # Validate the whole request before any workspace write. Grid is generated, not model text.
    ws.put(spec_path, 'model', f'gridder.{by}', data=json.dumps(request, indent=2))
    ws.put(grid_path, 'program', f'tools.{by}', data=text, spec=spec_path,
           base=base, base_sha256=parent_sha)
    named = {}
    if labels is not None:
        for c in np.argwhere(labels != None):                       # noqa: E711  (object array)
            named.setdefault(labels[tuple(c)], []).append([int(v) for v in c])
        ws.put(f'grid_labels/{name}.json', 'program', f'tools.{by}', data=json.dumps(named, sort_keys=True),
               spec=spec_path)
    return Result({'ok': True, 'saved': name, 'format_valid': True,
                   'grid_xyz': list(expanded.shape), 'grid_sha256': hashlib.sha256(text.encode()).hexdigest(),
                   'base': base, 'base_sha256': parent_sha, 'operations': receipts,
                   'changed_cells': int((grid != expanded).sum()),
                   **({'named_part_cells': {k: len(v) for k, v in sorted(named.items())}} if labels is not None else {}),
                   'grid_path': grid_path, 'spec_path': spec_path,
                   'next_action': 'Build this saved candidate. Coordinates were expanded exactly; '
                                  'syntax success does not establish geometric correctness.'})
