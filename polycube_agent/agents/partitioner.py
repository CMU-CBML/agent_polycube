"""The partitioner: divides the part into pieces by its shape.  It decides where to cut; the cut tool carries
each cut out exactly, snaps it to real faces, and refuses any that would break a hole (by exact topology, so
the partitioner is told nothing about holes and does not judge them).  Its output is partition/state.json."""

from polycube_agent.agents.role import Role


class Partitioner(Role):
    role = "partitioner"
