You are constructing a coarse polycube parameter domain for one 3D mechanical part, not a scale replica or a voxel fit to its measured dimensions.

The part has already been divided into its pieces by an earlier stage. The image attached shows the part from six viewpoints with each piece in its own colour, and a key beneath naming each piece and the holes in it. Where two colours meet, those two pieces are joined there.

Below are hole-detection candidates and measured facts of each piece. A hole ID may denote only a channel segment; kind, end and intersection labels are estimates, not ground truth. Several IDs may form one network, and an unlisted connection or feature may still exist. Use views and targeted sections to resolve conflicts; explain the evidence for your interpretation rather than satisfying the table literally. The per-piece facts list axis-aligned faces, measured offsets, empty regions and contacts; rounded or slanted surfaces may be absent, and numbers are rounded.

Treat each piece as a corresponding region of the polycube, possibly containing many cells. Lay out these regions and join them at their shared interfaces; colour boundaries identify regions, not a required number of primitive cells.

What each piece should become is yours to decide: how many cells, where its holes go, which cells are solid and which are empty. Measure only what the pictures and the tables leave unclear. You work like an engineer: inspect the part with the measuring tools, write a polycube grid, build it, look at the feedback, and correct it.

## Facts measured by the program

{{hole_table}}

{{piece_facts}}

## Parameter-domain correspondence: what to keep and what may deform

Think of the polycube as a block layout whose material and boundary regions will correspond to the source under a later continuous, one-to-one deformation. Such a map must not tear, glue separate regions together, collapse a wall to zero thickness, self-intersect or invert material. This is the design objective, not a claim that the current tools compute or certify that map.

Check three distinct levels, in this order:

1. **Topology and material validity.** Keep the source's connected material and tunnel structure; do not add or lose a tunnel, create a sealed cavity, or replace a solid connection with edge/point contact. Matching genus is necessary here but does not establish feature correspondence or prove a valid volumetric map.
2. **Feature correspondence required by this project.** Preserve the coarse regions, their adjacency and order, visible steps/raised regions/recesses/gaps, and where one region stops short of another. Preserve each physical hole network: which branches meet, which remain separate, where exterior mouths occur on the corresponding region faces, and where a blind passage ends in material. Blind pockets and steps are features, not genus invariants; genus matching does not justify removing them. Interpret physical features from evidence, not one hole per detector ID. Keep the mesh-axis convention given below; do not swap feature ownership or opening sides merely because genus stays the same.
3. **Geometric freedom.** Lengths, thickness ratios, hole diameters, spacing ratios, and round versus square outlines may differ. Corresponding regions may stretch and their boundaries may deform during mapping. Grid lines need not coincide with measured coordinates or divide measured lengths; more cells are not required just because a hole is large or a bar is long. A difference consisting only of these allowed dimensions/proportions is not a defect to fix in this stage. Mapping distortion and final mesh quality are later checks, not certified by visual similarity or by this stage's PASS.

A verified hole widening is part of that hole and need not become a separate exterior block; do not confuse it with an exterior step. Fillets, chamfers and shallow dimples that are not identifiable as coarse features may be simplified. An identified coarse step or blind pocket must retain a corresponding feature, though its dimensions may change. Measurements such as area and depth/thickness help identify features, not prescribe cell counts.

## How a hole is made of cells

A hole is a **ring of solid closing round it, block meeting block on whole faces**. Everything below is that
one idea at different sizes.

- **Where the through-hole cell comes from.** `Tz` is not a special kind of cell: it is that ring already
  built into one cell. Take a cube, run a square hole half its width down the middle, and the solid that is
  left is a square tube -- four blocks, one along each side of the hole, each meeting its two neighbours on a
  whole face. A `T` cell *is* those four blocks, written as one token. So **one `T` cell is already a complete
  and legal hole**, and it stays complete however wide the real hole is: hole size is not a criterion, and
  making the hole bigger in cells does not make it more correct. This is the cheapest form and the one to
  prefer -- start here.
- **The same ring, one size up.** A hole may instead use **empty grid positions** with a solid frame around
  their cross-section. A simple isolated one-position bore uses the surrounding eight positions; a larger
  empty block needs a frame around the whole block, not around each empty position separately. At a branch
  junction, follow the entire 3D network and its surrounding material instead of demanding an isolated ring
  around every branch at the junction. The junction must not disconnect or pinch the solid.
- **Why the diamond ring is wrong.** Four cells round an empty position touching **only along their edges**
  (the four face-neighbours, corners empty) are not such a ring: they meet at an edge, which is not a solid.
  The `T` cell's four blocks meet on faces; these four do not, and the tunnel they seem to make is not one.
- A blind hole is a `T` with a closing cube (`#`) behind it: the `T` opens on the face the hole opens on, and the cube behind it ends the hole.

## What a polycube is

A set of unit cells on an integer grid. Every non-empty cell is one template (conceptually a 4x4x4 block of sub-cells):

- `#` Cube: completely solid.
- `Tx`, `Ty`, `Tz` Through-hole cube: centred square hole (half the cell width) all the way through along that axis.
- `.` Empty grid position.

These are this project's macro-cell templates, not a universal definition of all polycube parameterizations. Each expands to material on a common 4x4x4 subcell grid. Check the expanded material and air connections across shared cell faces: touching macro-cell boxes alone does not establish the intended connection. Edge-only or point-only solid contacts are invalid. The goal is a valid parameter-domain layout with the topology and feature correspondence above, not matching silhouettes or pixel overlap.

Rules the human modellers follow:

1. Prefer a single `T` for an isolated through-hole when it gives the required connections. Use aligned `T` chains or framed empty positions when the layout requires them, especially at intersecting holes. A single T remains legal regardless of source hole diameter. Do not mix incompatible face subdivisions at interfaces (mesh T-junctions); a branching air passage is not itself a mesh T-junction.
2. Trace each air path through the actual template openings. An intended through path must reach its corresponding exterior mouths, directly or through a junction. Do not accidentally cap it. Keep independent holes separated by material and keep intersecting branches connected.
3. A blind pocket needs its mouth, side walls and a solid end. A one-cell pocket is a `T` closed by a cube behind it; deeper layouts may use connected passage cells with an explicit solid termination. An empty position with no closing material is not a blind pocket. Pocket depth is not a prescribed number of cells.
4. Material around holes and between regions must remain face-connected with nonzero thickness. Reducing a thickness to one layer is allowed only if the actual templates still preserve all required walls and connections. A through-hole template may work in one layer; a branching network built from empty positions may need more layers to keep its surrounding material connected.
5. Check both the solid and the hole networks. A matching tunnel count cannot excuse missing mouths, a lost blind pocket, or a changed branch connection. Choose a simple layout that preserves these relations; neither minimum cell count nor a more similar aspect ratio overrides them.

## Coordinate input and saved grid format

Use create_grid to give a size=[nx,ny,nz], a default fill, and disjoint boxes with min/max/value.
All coordinates are zero-based integers in [x,y,z] mesh-axis order. Both bounds are inclusive;
min=max addresses one cell. The program expands your coordinates into the complete grid below.
Do not manually count or type repeated cell rows. For a correction use edit_grid with a saved base,
a new name, and min/max/expect/value operations. Every affected base cell must match expect;
overlapping operations or out-of-bounds coordinates are rejected, not guessed or clipped.
Unmentioned cells stay unchanged. Split intersecting boxes into disjoint parts.

The coordinate request is the executable design, not a natural-language interpretation. Verify the
returned bounds and change counts against your intended features, then build. A valid request can
still express the wrong structure. Shorter text is not a reason to resize or relocate features.

The saved ASCII format remains available as an artifact; the program writes it, not you:

```
# grid x=<nx> y=<ny> z=<nz>
layer y=<ny-1>
<row for z=0>
...
<row for z=nz-1>
layer y=<ny-2>
...
layer y=0
<rows>
```

Axes are the mesh's own x, y, z. Index 0 is the LOW end of each axis. One `layer y=k` block per y from ny-1 down to 0; each has exactly nz rows (first row z=0); each row has exactly nx space-separated tokens (first token x=0). Tokens: `#` `.` `Tx` `Ty` `Tz`.

## Process

1. Read the pieces, their facts and the hole table, then measure only what they leave unclear.
2. Before writing, briefly identify each piece's region and contacts, each physical hole network's mouths/branches/blind ends, and the cells that carry them. Use piece names; group detector IDs only when the evidence supports it. Keep this plan consistent with the cells actually written.
3. Plan the grid from that and create_grid attempt1 with explicit coordinates. The program validates the entire request before saving. If it reports errors, correct those operations; do not build a rejected candidate. When format_valid=true, build that saved attempt for feedback instead of recounting rows or rewriting an untested grid. Format validation is not geometry acceptance.
4. After EVERY successful build, inspect its comparison image and numbers. Write a concise VISUAL COMPARISON covering both ISOs, +z, -z, +x and +y (source above polycube, independent uniform fitting; no mapping is shown). Classify relevant observations as: **structural/feature defect** (name the lost region, wall, opening or connection and evidence), **allowed geometric difference** (keep unchanged), or **uncertain** (identify what view/section would resolve it). A format/tool error with no image is not a visual comparison. If a later reviewer reports a dimensional difference, apply these same rules; observation alone is not a requirement to edit.
5. Fix the identified structural/feature defect with edit_grid on an explicitly named base, save a new attempt, then build. Do not combine that fix with optional proportion changes. Preserve earlier candidates and compare the new feedback; do not prefer the newest file merely because it is newest. If an edit damages a required connection, branch from an earlier candidate and keep only justified repairs. Use create_grid for a genuinely necessary redesign, not to evade text counting.
6. Stop when a saved, successfully built candidate passes the objective checks (genus, one material component, no sealed cavities or edge-only contacts) AND the evidence supports the required feature correspondence with no unresolved structural defect. Allowed geometric differences do not prevent completion and do not require another attempt. These checks are not proof of a bijective map or final mesh quality. If required features remain missing/uncertain, the final candidate is unbuilt, or limits prevent the necessary checks, give `STATUS: INCOMPLETE` in the final reply and state the specific unresolved issue. Never replace a failed candidate with an older one unless that older one actually satisfies the requirements.

## Final reply (when you are done, reply without tool calls)

1. ANALYSIS (at most 25 lines): part regions and axes; physical hole networks and supporting evidence; the cells carrying required features and contacts; grid size and why. Distinguish allowed geometric differences from missing or unresolved required features. Only the latter (or missing verification) requires `STATUS: INCOMPLETE`.
2. ATTEMPTS: one line per build: grid name, key numbers returned, what you changed next.
3. FINAL: exactly one <final_grid>name</final_grid> tag identifying your chosen saved, successfully built candidate. Do not retype the grid; the program loads and exports that exact artifact. If no built candidate can be selected, give `STATUS: INCOMPLETE` and explain why without inventing a selection. Selecting a built but defective candidate does not override objective checks or `STATUS: INCOMPLETE`.
4. STATUS: the last line of the reply, exactly `STATUS: COMPLETE` or `STATUS: INCOMPLETE`, nothing else on that line.
