"""The world an agent acts in: one run directory, and a record of where every file in it came from.

Every file a run produces is written through `Workspace.put`, which records its source:

    program   a deterministic step (which module, with which parameters)
    model     a model's output (which agent, which step)
    rule      fixed text written by people once for all parts (a prompt template)
    input     the part itself, as given

`Workspace.audit` then lists every file in the run directory that has no record.  A run whose audit is
not empty did not come only from programs, the model and fixed rules, and does not count.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

SOURCES = ("program", "model", "rule", "input")
BOOKKEEPING = {"manifest.json", "config.json", "trajectory.jsonl"}   # written by the harness itself


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def code_version() -> str:
    """The commit the code ran at, with a mark if the working tree had uncommitted changes."""
    here = Path(__file__).resolve().parents[2]
    try:
        rev = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class Workspace:
    def __init__(self, root: Path):
        if root.exists():
            raise FileExistsError(f"{root} exists; every run gets a new directory")
        self.root = root
        root.mkdir(parents=True)
        self.manifest: dict[str, dict] = {}
        self._save()

    @classmethod
    def open(cls, root: Path) -> "Workspace":
        ws = cls.__new__(cls)
        ws.root = root
        ws.manifest = json.loads((root / "manifest.json").read_text())
        return ws

    def path(self, name: str) -> Path:
        path = self.root / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("workspace paths must stay inside the run directory")
        return path

    def put(self, name: str, source: str, by: str, *, data: str | bytes | None = None,
            copy_from: Path | None = None, **details) -> Path:
        """Write one file and record where it came from."""
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        dst = self.path(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if copy_from is not None:
            shutil.copyfile(copy_from, dst)
        elif isinstance(data, bytes):
            dst.write_bytes(data)
        elif data is not None:
            dst.write_text(data)
        elif not dst.exists():
            raise ValueError(f"{name}: give data, copy_from, or write the file before recording it")
        self.manifest[name] = {"source": source, "by": by, "sha256": _sha(dst), "time": time.time(), **details}
        self._save()
        return dst

    def get(self, name: str) -> Path:
        if name not in self.manifest:
            raise KeyError(f"{name} was never recorded in this run")
        return self.path(name)

    def audit(self) -> list[str]:
        """Files in the run directory with no record, or changed after they were recorded."""
        problems = []
        for name in sorted(self.manifest):
            if not self.path(name).is_file():
                problems.append(f"{name}: recorded file is missing")
        for f in sorted(p for p in self.root.rglob("*") if p.is_file()):
            rel = str(f.relative_to(self.root))
            if rel in BOOKKEEPING and rel not in self.manifest:
                continue
            rec = self.manifest.get(rel)
            if rec is None:
                problems.append(f"{rel}: no record of where it came from")
            elif rec["sha256"] != _sha(f):
                problems.append(f"{rel}: changed after it was recorded")
        return problems

    def _save(self) -> None:
        (self.root / "manifest.json").write_text(json.dumps(self.manifest, indent=1, ensure_ascii=False))
