from polycube_agent.tools._structured_grid import LABELS_NOTE, VECTOR, VALUE, execute, operation_schema

STATE_FILES = ('grids/*.txt', 'grid_specs/*.json')
PARAMETERS = {'type': 'object', 'properties': {
    'name': {'type': 'string'}, 'size': VECTOR, 'fill': VALUE, 'operations': operation_schema()},
    'required': ['name', 'size', 'fill', 'operations'], 'additionalProperties': False}


def parameters_for(options):
    labels = bool(options.get('part_labels'))
    return {**PARAMETERS, 'properties': {**PARAMETERS['properties'], 'operations': operation_schema(False, labels)}}


def describe(options):
    return LABELS_NOTE if options.get('part_labels') else None


def run(ws, name=None, size=None, fill=None, operations=None, _options=None, **extra):
    return execute(ws, name, size=size, fill=fill, operations=operations, extra=extra,
                   part_labels=bool((_options or {}).get('part_labels')))
