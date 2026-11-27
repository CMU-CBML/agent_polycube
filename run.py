"""Run the polycube agent on one part.

    python run.py PART.obj --config config/cad.json [--model MODEL.json] [--runs RUNS_DIR] [--name NAME]
    python run.py --partition RUNS_DIR/EARLIER_RUN --config config/cad.json     # reuse that run's partition
    python run.py --check-model [--model MODEL.json]                            # test the model endpoint only

Each run gets a new directory holding the config as used, every file the run made with a record of where it
came from (manifest.json), and the full exchange with the model (trajectory.jsonl).  The run ends with an
audit: any file without a record is reported, and such a run does not count.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from polycube_agent.environment.workspace import Workspace, code_version
from polycube_agent.models.openai_compatible import make_model
from polycube_agent.models.settings import use_model
from polycube_agent.pipeline.stages import run_pipeline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", type=Path, nargs="?", help="the input mesh (OBJ)")
    ap.add_argument("--config", type=Path, default=Path("config/cad.json"))
    ap.add_argument("--model", type=Path, default=None,
                    help="a model file (config/models/*.json) replacing the config's model; its limits cap the stages'")
    ap.add_argument("--check-model", action="store_true",
                    help="send two small requests to the model (from --model, else --config) and report; no run")
    ap.add_argument("--partition", type=Path, default=None,
                    help="an earlier CAD run whose part and partition to reuse; the partitioner stage is skipped")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--name", default=None, help="run name (default: time, part and config)")
    args = ap.parse_args()

    config = json.loads(args.config.read_text())
    if args.model is not None:
        config = use_model(config, json.loads(args.model.read_text()))
    if args.check_model:
        from polycube_agent.models.check import check
        report = check(config["model"])
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 0 if report.get("turn_2", {}).get("ok") and not report["problems"] else 1
    state = None
    if args.partition is not None:
        # the paper's grids on a separately run partition: that run's mesh and pieces, the grid side of this config
        state = args.partition / "partition" / "state.json"
        if args.part is not None:
            ap.error("with --partition the part is the one that run used; leave PART out")
        if not state.is_file():
            ap.error(f"{args.partition} has no partition/state.json")
        args.part = args.partition / "part.obj"
        config["pipeline"] = [s for s in config["pipeline"] if s != "partitioner"]
    if args.part is None:
        ap.error("provide a part OBJ")
    stem = args.partition.name if args.partition is not None else args.part.stem
    name = args.name or f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}_{args.config.stem}"
    ws = Workspace(args.runs / name)
    ws.put("config.json", "input", "run.py", data=json.dumps(
        {"config_file": str(args.config), "model_file": str(args.model) if args.model else None,
         "partition_from": str(args.partition) if args.partition else None,
         "code": code_version(), "part": str(args.part), **config},
        indent=1, ensure_ascii=False))
    if state is not None:
        ws.put("partition/state.json", "input", "run.py", copy_from=state, from_run=str(args.partition))

    stages = run_pipeline(ws, config, {"part": args.part, "model": make_model(config["model"])})
    problems = ws.audit()
    summary = {"run": str(ws.root), "stages": stages, "audit": problems or "every file has a record"}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    ws.put("run_summary.json", "program", "run.py", data=json.dumps(summary, indent=1, ensure_ascii=False))
    return 1 if problems or any(s.get("status") not in (None, "done") for s in stages) else 0


if __name__ == "__main__":
    sys.exit(main())
