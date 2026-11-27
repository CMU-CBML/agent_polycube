"""The two main configs name only things that exist: stages, prompts, tools, slots and the example card set."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polycube_agent.pipeline.stages import STAGES  # noqa: E402
from polycube_agent.tools.registry import load  # noqa: E402

PROMPTS = ROOT / "polycube_agent/prompts"


def check(path):
    cfg = json.loads((ROOT / path).read_text())
    assert cfg["pipeline"][0] == "load_part" and cfg["pipeline"][-1] == "verify", path
    for name in cfg["pipeline"]:
        assert name in STAGES, (path, name)
    for name, stage in cfg["stages"].items():
        assert name in cfg["pipeline"], f"{path}: stage {name} is configured but not in the pipeline"
        if "prompt" in stage:
            assert (PROMPTS / stage["prompt"]).is_file(), (path, stage["prompt"])
        for tool in stage.get("tools", []):
            load(tool)
        card_set = stage.get("tool_options", {}).get("show_layout_example", {}).get("set")
        if card_set:
            assert (ROOT / "polycube_agent/examples" / card_set / "catalog.json").is_file(), (path, card_set)


def test_the_cad_config_names_only_what_exists():
    check("config/cad.json")


def test_the_organic_config_names_only_what_exists():
    check("config/organic.json")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
