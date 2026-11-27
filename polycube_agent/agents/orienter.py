"""Picks which turn of the shape stands squarely, from a sheet of candidate pictures; one reply, no tools."""

from polycube_agent.agents.role import Role


class Orienter(Role):
    role = "orienter"


class Tilter(Role):
    """Picks which tilt of the shape stands the right way up, before the turn about the vertical is picked."""
    role = "tilter"
