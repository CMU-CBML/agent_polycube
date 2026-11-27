"""Putting a model file (config/models/*.json) into a route config.

A model file is the config's "model" block, optionally with "limits" describing the model itself:

    "limits": {"context_length": 128000, "max_tokens": 32768,
               "image_token_policy": {"kind": "pixels", "pixels_per_token": 750, "per_image": 0}}

The route configs set each stage's context and output limits for the model they were written for.  Another model
may have less room, and counts image tokens its own way, so its limits cap every stage's (the smaller of the two
is used) and its image_token_policy replaces the stages' one.  Tool budgets, turns and everything else in the
route config stay as they are.
"""

from __future__ import annotations

import copy

from polycube_agent.agents.token_budget import validate_image_policy

CAPS = ("context_length", "max_tokens")
DEFAULTS = {"context_length": 131072, "max_tokens": 32768}     # agents.base.ToolAgent's defaults


def use_model(config: dict, model: dict) -> dict:
    """The config with `model` as its model, its stage limits capped by the model's own limits."""
    out = copy.deepcopy(config)
    model = copy.deepcopy(model)
    limits = model.pop("limits", None) or {}
    unknown = set(limits) - set(CAPS) - {"image_token_policy"}
    if unknown:
        raise ValueError(f"model limits: unknown key(s) {sorted(unknown)}; use {list(CAPS)} and image_token_policy")
    for key in CAPS:
        if key in limits and (type(limits[key]) is not int or limits[key] <= 0):
            raise ValueError(f"model limits: {key} must be a positive integer")
    if "image_token_policy" in limits:
        validate_image_policy(limits["image_token_policy"])
    out["model"] = model
    for stage in out.get("stages", {}).values():
        if not isinstance(stage, dict) or "limits" not in stage:
            continue
        mine = stage["limits"]
        for key in CAPS:
            if key in limits:
                mine[key] = min(mine.get(key, DEFAULTS[key]), limits[key])
        if "image_token_policy" in limits:
            mine["image_token_policy"] = limits["image_token_policy"]
    return out
