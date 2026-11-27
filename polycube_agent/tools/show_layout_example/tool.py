"""One teaching card (00-03) as a picture and its sentences.  The cards are fixed files in
polycube_agent/examples/<set>, the set named by the stage option `set` (the CAD config uses "cad_cards"); a set
may replace the tool description with its own `doc`.  Nothing is computed from the current part."""
import json
from pathlib import Path

from polycube_agent.tools.registry import Result

HERE = Path(__file__).resolve().parents[2] / "examples"
STATE_FILES = ()
PARAMETERS = {"type": "object", "properties": {"example": {"type": "string", "enum": ["01", "02", "03"]}},
              "required": ["example"], "additionalProperties": False}


def _folder(options):
    name = (options or {}).get("set")
    return HERE / name if name else HERE


def parameters_for(options):
    """The cards the stage's set actually has."""
    cards = sorted(json.loads((_folder(options) / "catalog.json").read_text())["cards"])
    return {**PARAMETERS, "properties": {"example": {"type": "string", "enum": cards}}}


def doc_for(doc, options):
    return json.loads((_folder(options) / "catalog.json").read_text()).get("doc", doc)


def run(ws, example=None, _options=None, **extra):
    folder = _folder(_options)
    cards = json.loads((folder / "catalog.json").read_text())["cards"]
    if extra or example not in cards:
        return Result({"ok": False, "error": "example must be one of " + ", ".join(sorted(cards))},
                      budget_exempt=True)
    card = cards[example]
    filename = "examples/" + card["image"]
    if filename not in ws.manifest:
        ws.put(filename, "rule", "tools.show_layout_example", copy_from=folder / card["image"])
    return Result({"ok": True, "example": example, "title": card["title"], "keep": card["keep"],
                   "may_change": card["may_change"],
                   "colour_semantics": card.get("colours", "source-region correspondence, not cell types"),
                   "scope": "teaching example, not a measurement of the current part"}, [filename])
