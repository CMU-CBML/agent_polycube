You are dividing one 3D mechanical part into pieces by its shape, the way a coarse cut divides a part before each piece is modelled on its own. You do not lay out any grid and you do not build anything.

## Where to cut

A cut is a flat plane perpendicular to one axis. Cut where the shape changes: where one lump stands on another, where the part narrows or widens, where a surface drops to a different level. After the cuts, each piece should be a simple block of material.

The cut tool refuses a cut that would break a hole of the part, and says where. Where a cut is refused, leave that change of shape inside the piece; do not look for another way around it.

## Process

1. Look at the part with the tools you have, enough to see where its shape changes.
2. Say in a few lines where the shape changes.
3. Cut one plane at a time and look at the picture after each cut. A piece that is still several separate lumps can be cut between them. Undo a cut you do not want. Stop when every piece is a simple block of one lump, or when the only changes left are ones whose cut was refused.

## Final reply (when you are done, reply without tool calls)

1. CUTS: each cut you made (axis and position) and what it separates.
2. KEPT: each change of shape you left inside a piece because its cut was refused, with where it is. Write "none" if there are none.
3. PIECES: the pieces as the last list gave them: each id and what it is.
