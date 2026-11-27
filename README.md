# Agent-Polycube: polycube construction

Code for the agent-guided polycube construction in *Agent-Polycube: An AI-Agent-Guided CAD-to-IGA Framework for
Polycube Construction, All-Hexahedral Control Mesh Generation, and Volumetric Spline Construction*.

A multimodal large language model (MLLM) designs a polycube structure for a triangle mesh from geometric
observations: it arranges Cube and through-hole Cube (THC) primitives on a grid and leaves the other positions
Empty. Geometric tools generate the observations, construct candidate polycube structures from the arrangement,
report topological and contact defects, and run the final topology and boundary checks. The selected polycube
structure is written as hexahedral blocks (VTK) for all-hex control mesh generation. The all-hex control mesh,
the volumetric splines and IGA that follow in the paper are not part of this repository.

## Two routes

The route is selected by the user before construction.

```
mechanical-part route   config/cad.json
  load_part → partitioner → detect_holes → bridge → gridder → verify

organic-shape route     config/organic.json
  load_part → orient_up → upright → parts → gridder → verify
```

- **Mechanical-part route.** The MLLM partitions the part into regions by proposing axis-aligned cuts, which the
  partitioning tool checks before accepting. The hole-detection tool then builds a hole table, and the
  measurements and contacts of each region are summarised (`bridge`). These references support the grid design
  but do not fix the grid. Before its first grid the MLLM views four example cards on structural simplification
  (`polycube_agent/examples/cad_cards`); after construction it can compare paired cross-sections of the input
  and the candidate polycube structure.
- **Organic-shape route.** The MLLM selects an up direction from 18 candidates and a rotation about the vertical
  axis from 6 candidates, which the tools apply to the mesh. It then lists the parts that extend from the body and
  end freely (`parts`), and may name grid cells after these parts so that the tools report contacts between them.

In both routes the MLLM sees six axis-aligned and two oblique views, can request cross-sections and enlarged
views, and selects one constructed candidate polycube structure for final verification.

## Where the paper's method is in the code

| paper (Agent-guided polycube construction) | code |
|---|---|
| Agent operation and tool interaction | `agents/base.py` (the tool-calling loop and its limits), `pipeline/stages.py` (stage order, a further selection after an invalid one), `tools/registry.py` |
| Geometric observation and feature analysis | `geometry/views.py` (eight views and depth images), `geometry/section.py` (cross-sections by ray-crossing parity), `geometry/mesh.py` (genus), `geometry/heights.py` (height measurement), `geometry/holes_voxel.py` (hole table), `geometry/piece_facts.py` (region measurements and contacts) |
| Automatic partitioning for mechanical parts | `geometry/topology.py` (voxel Betti numbers, spacing D/400 → D/600 → D/900), `geometry/partition.py` (snapping, hole check, β1 condition), `tools/cut`, `tools/undo_cut` |
| Orientation selection and part identification for organic shapes | `geometry/upright.py`, the `orient_up`, `upright` and `parts` stages in `pipeline/stages.py` |
| Grid and primitive representation | `geometry/lattice.py` (`cell_block`, `occupancy`: 4×4×4 subcells per grid cell), part names in `tools/_structured_grid.py` |
| Structural simplification and design guidance | `examples/cad_cards/` (the four example cards), `tools/show_layout_example`, `prompts/grid_cad.md`, `prompts/grid_organic.md` |
| Construction of candidate polycube structures | `tools/create_grid`, `tools/edit_grid`, `tools/_structured_grid.py` (consistency checks), `geometry/lattice.py` (`hex_cells`, `write_vtk`, `write_cell_stl`) |
| Inspection and feedback-guided correction | `tools/build` (program checks, comparison images, contacts between named parts), `geometry/contact_options.py` (evaluated local changes), `geometry/compare.py`, `tools/candidate_section`, `tools/zoom` |
| Final verification and termination | `pipeline/verification.py`, `geometry/manifold.py` (edge and vertex checks), `completion_gate` in `pipeline/stages.py` |

Paths are under `polycube_agent/`.

## Run

```
pip install -r requirements.txt                          # numpy, scipy, pillow
python run.py PART.obj --config config/cad.json          # mechanical-part route
python run.py PART.obj --config config/organic.json      # organic-shape route
```

The input is a closed triangle mesh in OBJ format; for the mechanical-part route its planar directions should be
aligned with the axes. `--runs DIR` (default `runs/`) and `--name NAME` choose where the run is written.

To construct candidate polycube structures on the partition of an earlier mechanical-part run (as for the runs
whose partition was generated separately), give that run instead of the part; the partitioning stage is skipped:

```
python run.py --partition runs/EARLIER_RUN --config config/cad.json
```

Runs differ because the model samples at temperature 1.0. A failed model call ends the run without a retry.

## Reproducing the paper's setup

The results were produced on one NVIDIA RTX PRO 6000 Blackwell (96 GB, driver 595.99.02) with the models served
locally by SGLang:

| model | checkpoint | server | agent side |
|---|---|---|---|
| Qwen3.8-Flash-Next | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | `scripts/serve_qwen38_flash_next.sh` (port 30001; SGLang source at commit 4ccff14) | `config/cad.json`, `config/organic.json` |
| Qwen3.8-27B (the runs the paper's table notes mark) | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | `scripts/serve_qwen38_27b.sh` (port 30000; SGLang source at commit 1cf2b8c) | add `--model config/models/local_sglang_27b.json` |

Both servers used torch 2.13.0+cu132, transformers 5.12.1 and flashinfer-python 0.6.17; the agent ran under
Python 3.11 with numpy 2.4, scipy 1.17 and Pillow 12.2. Each script's header explains its flags.

```
MODEL_PATH=/models/Qwen3.8-Flash-Next-NVFP4 PYTHON=/envs/sglang/bin/python scripts/serve_qwen38_flash_next.sh
python run.py --check-model                       # the server answers as the agent expects
python run.py PART.obj --config config/cad.json
```

Sampling uses temperature 1.0, top-p 0.95, top-k 20, min-p 0 and presence penalty 0, with thinking enabled.
The context, output, agent-turn and tool limits of Section "Input geometries and experimental settings" are in
the route configs.

## Using another model

The model needs image input and tool calling, through an OpenAI-compatible endpoint. Only the setup above was
used for the paper's results.

1. Copy `config/models/hosted_api.json` and fill in `base_url`, `name` and `limits` (see `config/README.md`).
2. Put the API key in the environment variable named by `api_key_env`: `export POLYCUBE_API_KEY=...`
3. Check the endpoint: `python run.py --check-model --model config/models/YOUR_FILE.json`. The report lists
   anything that will not work and the setting to change.
4. Run with `--model config/models/YOUR_FILE.json` added.

Common differences between providers are handled in `polycube_agent/models/openai_compatible.py`; if a provider
differs further, `build_request` and `parse_response` there are the two functions to adapt.

## Output

Each run is a directory `runs/<name>/`:

| file | contents |
|---|---|
| `verify/selected_grid.txt` | the selected primitive arrangement (format below) |
| `builds/<grid>/<grid>.vtk` | that candidate polycube structure as hexahedral blocks (legacy VTK, cell type 12): a Cube is one block, a THC four blocks around its hole, and a Cube closing a THC hole along its axis five blocks |
| `builds/<grid>/<grid>.stl` | the outer surface of those blocks |
| `builds/<grid>/comparison.png` | the input geometry and the candidate polycube structure from the same viewing directions |
| `verify/result.json` | the final verification: one face-connected solid component, no enclosed cavities, no edge-only or point-only contacts, and the genus of the input |
| `part.obj` | the mesh the grid refers to; in the organic-shape route the reoriented mesh, with the rotations in `orient/rotation.json` and `upright/rotation.json` |
| `run_summary.json` | the outcome of each stage |
| `trajectory.jsonl` | the full exchange with the model, including its reasoning |
| `manifest.json` | the origin of every file (program, model, fixed text, input) |

### Grid format

```
# grid x=7 y=9 z=9
layer y=8
. . . # . . .
...            (nz rows per layer, first row z=0; nx tokens per row, first token x=0)
layer y=7
...
```

Layers run from y = ny−1 down to 0; the axes are those of `part.obj`. Tokens: `#` Cube, `.` Empty, and `Tx`,
`Ty`, `Tz` a THC whose square hole (half the cell width) runs along x, y or z. A blind hole is a THC closed by a
Cube along its axis.

## Limitations

As discussed in the paper:

- The final verification applies to connected solids with closed, orientable boundaries and no enclosed cavities.
- Route selection requires user interaction, and the mechanical-part route assumes the part’s principal directions are aligned
  with the axes. Orientation selection chooses from a finite set of poses, so some parts may remain obscured.
- Matching the voxel Betti number with the genus does not ensure that every local feature is resolved, and the
  hole detector may omit small holes or segments of curved or branching holes.
- Topology and local boundary checks alone do not ensure that all features are preserved.
- The block division handles THC–Cube interfaces along a single hole axis; divisions that meet within a Cube or
  reach a THC with a different hole direction need not match.
- Construction can take many model calls; reaching the agent-turn or context limit leaves an attempt incomplete,
  and a failed final verification ends the attempt.

## Layout

| path | contents |
|---|---|
| `polycube_agent/agents/` | the tool-calling loop (`base.py`) and the roles |
| `polycube_agent/models/` | access to the model, and a scripted stand-in for the tests |
| `polycube_agent/environment/` | the run directory and the origin of each file |
| `polycube_agent/tools/` | one folder per tool: `doc.md` is what the model reads, `tool.py` what runs |
| `polycube_agent/geometry/` | the geometric computations; no model calls |
| `polycube_agent/pipeline/` | the stages and the final verification |
| `polycube_agent/prompts/` | the task texts |
| `polycube_agent/examples/cad_cards/` | the example cards |
| `config/` | the two routes, and `models/` (model settings) |
| `scripts/` | the SGLang launch scripts |
| `tests/` | offline tests with a scripted model |

## Tests

```
for t in tests/test_*.py; do python $t > /dev/null && echo "ok $t" || echo "FAIL $t"; done
```

No GPU or model server is needed.
