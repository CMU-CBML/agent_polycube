"""The gridder: lays out the polycube grid from the pieces and their measured facts, builds it, compares it
with the part and corrects it. Its output explicitly selects a saved, built candidate, not necessarily
the last one built."""

from polycube_agent.agents.role import Role


class Gridder(Role):
    role = "gridder"
