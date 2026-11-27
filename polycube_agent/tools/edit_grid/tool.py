from polycube_agent.tools._structured_grid import LABELS_NOTE, execute, operation_schema

STATE_FILES = ('grids/*.txt', 'grid_specs/*.json')
PARAMETERS = {'type': 'object', 'properties': {
    'name': {'type': 'string'}, 'base': {'type': 'string'}, 'operations': operation_schema(edit=True)},
    'required': ['name', 'base', 'operations'], 'additionalProperties': False}


def parameters_for(options):
    labels = bool(options.get('part_labels'))
    return {**PARAMETERS, 'properties': {**PARAMETERS['properties'], 'operations': operation_schema(True, labels)}}


def describe(options):
    return LABELS_NOTE if options.get('part_labels') else None


def run(ws, name=None, base=None, operations=None, _options=None, **extra):
    return execute(ws, name, base=base, operations=operations, edit=True, extra=extra,
                   part_labels=bool((_options or {}).get('part_labels')))
