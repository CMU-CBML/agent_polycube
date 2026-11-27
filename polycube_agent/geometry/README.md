# geometry

The geometric computations; no model is called from here.

| file | contents |
|---|---|
| `mesh.py` | reading the mesh; bounding box, closedness, components and genus |
| `views.py`, `render.py` | the six axis-aligned and two oblique views, shaded and depth images |
| `section.py` | cross-sections of the input geometry and of candidate polycube structures |
| `voxel.py` | inside/outside of sample points by ray-crossing parity |
| `heights.py` | height measurement of planar surfaces along an axis |
| `holes_voxel.py`, `hole_evidence.py` | hole detection and the hole table |
| `topology.py` | the voxelized solid and its Betti numbers |
| `partition.py` | cut evaluation and the partition regions |
| `piece_facts.py`, `primitives.py` | measurements and contacts of each partition region |
| `upright.py` | candidate orientations of organic shapes |
| `lattice.py` | the primitive grid: parsing, 4×4×4 subcells, topology, hexahedral blocks (VTK), surface (STL) |
| `manifold.py` | the local edge and vertex checks |
| `contact_options.py` | evaluated one-cell changes for edge-only contacts |
| `compare.py` | comparison images of the input geometry and a candidate polycube structure |
