"""Fill a prompt template with files the run has already recorded.

A template is fixed text in this folder with {{slot}} markers.  Each slot is filled with the contents of a
workspace file, byte for byte, so what a model is told is either the rule text written once for every part,
or a recorded output of a program or an earlier model.  A slot left unfilled is an error, not a blank.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOT = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")


def render(template: str, slots: dict[str, str], ws) -> tuple[str, dict]:
    text = (HERE / template).read_text()
    ws.put(f"rules/{template}", "rule", "prompts", data=text)
    wanted = set(SLOT.findall(text))
    missing = wanted - set(slots)
    if missing:
        raise KeyError(f"{template} needs slots {sorted(missing)} that the config does not fill")
    unused = set(slots) - wanted
    if unused:
        # otherwise a table the config means to hand over is silently left out of what the model reads
        raise KeyError(f"the config fills slots {sorted(unused)} that {template} never uses")
    used = {}
    for name in wanted:
        body = ws.get(slots[name]).read_text().strip()
        text = text.replace("{{" + name + "}}", body)
        used[name] = slots[name]
    return text, {"template": template, "slots": used}
