# environment

`workspace.py`: the run directory. Every file is written through `Workspace.put`, which records its origin
(program, model, fixed text, or input) in `manifest.json`; `audit()` lists any file without such a record.
