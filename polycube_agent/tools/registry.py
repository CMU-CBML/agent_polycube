"""Tools: one folder each, the code apart from the words the model reads.

    tools/<name>/doc.md     the description the model is given, as it is sent
    tools/<name>/tool.py    PARAMETERS (JSON schema of the arguments) and run(ws, **args) -> Result;
                            STATE_FILES, if the answer depends on workspace state that calls change

A tool acts on the workspace only.  Anything it writes goes through ws.put with source "program", so the
run's manifest says which tool made it; pictures it returns are named files in the workspace.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Result:
    data: dict                                   # sent back to the model as JSON
    images: list[str] = field(default_factory=list)   # workspace file names, shown to the model after the text
    budget_exempt: bool = False                  # internal only: rejected before an expensive operation


@dataclass
class Tool:
    name: str
    doc: str
    parameters: dict
    run: object
    state_files: tuple = ()      # workspace files the tool's answer depends on (cut, undo_cut read and change the pieces)
    describe: object = None      # optional describe(options) -> extra sentence, for a stage option the model must know
    parameters_for: object = None  # optional parameters_for(options) -> schema, when an option adds an argument
    doc_for: object = None       # optional doc_for(doc, options) -> doc, when an option removes something it names

    def schema(self, options: dict | None = None) -> dict:
        doc = self.doc_for(self.doc, options or {}) if self.doc_for else self.doc
        extra = self.describe(options or {}) if self.describe else None
        if extra:
            doc = doc + " " + extra
        parameters = self.parameters_for(options or {}) if self.parameters_for else self.parameters
        return {"type": "function", "function": {"name": self.name, "description": doc,
                                                 "parameters": parameters}}


def load(name: str) -> Tool:
    folder = HERE / name
    if not (folder / "tool.py").exists():
        raise KeyError(f"no tool {name!r} (expected {folder}/tool.py)")
    mod = importlib.import_module(f"polycube_agent.tools.{name}.tool")
    doc = (folder / "doc.md").read_text().strip()
    return Tool(name, doc, getattr(mod, "PARAMETERS", {"type": "object", "properties": {}}), mod.run,
                tuple(getattr(mod, "STATE_FILES", ())), getattr(mod, "describe", None),
                getattr(mod, "parameters_for", None), getattr(mod, "doc_for", None))


def available() -> list[str]:
    return sorted(p.name for p in HERE.iterdir() if (p / "tool.py").exists())
