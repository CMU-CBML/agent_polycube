# pipeline

`stages.py` defines the stages; a config's `pipeline` list sets their order. A stage reads only what earlier
stages recorded, and a stage that does not finish stops the run.

| stage | route | what |
|---|---|---|
| `load_part` | both | records the input mesh |
| `orient_up` | organic shape | the MLLM selects one of 18 candidate up directions |
| `upright` | organic shape | the MLLM selects one of 6 rotations about the vertical axis |
| `partitioner` | mechanical part | the MLLM proposes cuts; the partitioning tool checks each one |
| `detect_holes` | mechanical part | the hole table (voxel spacing D/400) |
| `bridge` | mechanical part | measurements and contacts of each partition region |
| `parts` | organic shape | the MLLM lists the parts that extend from the body and end freely; the conversation continues into `gridder` |
| `gridder` | both | the MLLM designs, constructs, inspects and revises candidate polycube structures and selects one; an invalid selection gets one further opportunity (`completion_gate`) |
| `verify` | both | final verification of the selected candidate polycube structure |

`verification.py` holds the final checks: one face-connected solid component, no enclosed cavities, no
edge-only or point-only contacts, and the genus of the input.
