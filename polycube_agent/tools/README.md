# tools

One folder per tool: `doc.md` is the description the model receives, and `tool.py` defines the arguments
(`PARAMETERS`) and `run`. A tool writes only through the workspace, so every file it makes is recorded. A config
offers tools to a stage by name and may pass options (`tool_options`).

The task texts and tool descriptions call the partition regions *pieces* and the example cards *teaching cards*.

| tool | stage | what |
|---|---|---|
| `facts` | all | bounding box, closedness, components and genus of the input |
| `views` | all | six axis-aligned and two oblique views, with depth images |
| `section` | all | cross-sections of the input geometry, up to three positions per call |
| `check_height` | mechanical part | height measurement of planar surfaces along an axis |
| `cut`, `undo_cut`, `show_pieces` | mechanical-part partitioning | propose a cut, undo the last one, show the regions |
| `create_grid`, `edit_grid` | grid design | a primitive arrangement from integer boxes, or a local revision of a saved one |
| `build` | grid design | construct a candidate polycube structure: program checks, comparison images, VTK and STL |
| `show_layout_example` | mechanical-part grid design | one of the four example cards |
| `candidate_section` | mechanical-part grid design | paired cross-sections of the input geometry and a candidate polycube structure |
| `zoom` | grid design | an enlarged view of a region of a constructed candidate, at least 3 grid cells along each axis |

Saved arrangements are never overwritten; `<final_grid>name</final_grid>` selects a constructed candidate polycube
structure, and its recorded files are checked before final verification.
