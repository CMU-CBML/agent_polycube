"""Stages and the order they run in.  A stage is a function (ws, stage_cfg, ctx) -> dict of what it did.

The order comes from the config's "pipeline" list, so adding a stage is: write the function here (or in
its own module and register it), then name it in a config.  Program stages write with source "program";
agent stages run an agent role.  Nothing between stages is decided by hand: a stage reads only what
earlier stages recorded.
"""

from __future__ import annotations

import io
import re
import sys
import json
from contextlib import contextmanager

from polycube_agent.agents.partitioner import Partitioner
from polycube_agent.agents.gridder import Gridder

STAGES: dict = {}


def stage(name):
    def wrap(fn):
        STAGES[name] = fn
        return fn
    return wrap


ROUTES = ("cad", "organic")


def axis_plane_share(V, F) -> float:
    """Share of the surface area lying in faces exactly perpendicular to an axis.  Machined parts aligned with
    the axes are dominated by such faces (typically well over half the area); scanned or sculpted organic shapes
    have almost none."""
    import numpy as np
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    axial = np.abs(n).max(1) > (1 - 1e-6) * np.maximum(a, 1e-300)
    return float(a[axial].sum() / max(a.sum(), 1e-300))


def route_check(route, share):
    """The route is declared by whoever runs the part; the program only says whether the surface agrees.
    CAD tools (flat-face snapping, facts, heights) live on axis-aligned faces; organic tools do not need them."""
    if share >= 0.5:
        looks = "cad"
    elif share < 0.02:
        looks = "organic"
    else:
        looks = "ambiguous"
    warning = None if looks == route else (
        f"declared route {route!r} but {share:.1%} of the surface lies in axis-aligned faces, which looks "
        f"{looks}; a person should confirm the route")
    return {"declared": route, "axis_plane_share": round(share, 4), "looks": looks, "warning": warning}


@stage("load_part")
def load_part(ws, cfg, ctx):
    ws.put("part.obj", "input", "run.py", copy_from=ctx["part"])
    out = {"part": str(ctx["part"])}
    route = cfg.get("route")
    if route is not None:
        if route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}, not {route!r}")
        from polycube_agent.geometry.mesh import load_obj
        check = route_check(route, axis_plane_share(*load_obj(ws.get("part.obj"))))
        ws.put("route_check.json", "program", "pipeline.load_part", data=json.dumps(check, indent=1))
        out["route"] = check
        if check["warning"]:
            print("ROUTE WARNING:", check["warning"], file=sys.stderr)
    return out


@stage("orient_up")
def orient_up(ws, cfg, ctx):
    """Direction: which way is up (geometry/upright.py).  An organic shape may come lying on its side or leaning
    between two axes; laid on the grid that way, parts that should stand apart overlap in the views and the body's
    main directions do not follow the grid axes.  The program draws the part tilted to 18 up directions
    (candidate 1 as given), each by two level cameras; the model picks; the program applies it.  The original and
    the rotation are kept; faces keep their order; a part picked as given keeps its mesh file byte for byte.
    Squaring about the vertical is the next, separate stage (upright)."""
    from polycube_agent.agents.orienter import Tilter
    from polycube_agent.geometry.mesh import load_obj
    from polycube_agent.geometry.upright import read_choice, tilt_sheet, tilt_to_up, tilt_ups, turned_obj
    V, F = load_obj(ws.get("part.obj"))
    ws.put("orient/original.obj", "input", "run.py", copy_from=ws.get("part.obj"))
    ups = tilt_ups()
    buf = io.BytesIO(); tilt_sheet(V, F, ups).save(buf, format="PNG")
    ws.put("orient/candidates.png", "program", "geometry.upright", data=buf.getvalue(),
           up_directions=[d.round(4).tolist() for d in ups])
    out = Tilter(ctx["model"], ws, [], {**cfg.get("limits", {}), "max_steps": 1}).perform(
        {"prompt": cfg.get("prompt", "orient_up.md"), "attach": ["orient/candidates.png"]})
    if out.status != "done":
        return {"status": out.status}
    try:
        k = read_choice(out.answer, len(ups))
    except ValueError as exc:
        return {"status": "invalid_choice", "error": str(exc)}
    up = ups[k - 1]
    mid = (V.max(0) + V.min(0)) / 2
    R = tilt_to_up(up)
    if k != 1:
        text = turned_obj(ws.get("orient/original.obj").read_text(), (V - mid) @ R.T + mid)
        ws.put("part.obj", "program", "pipeline.orient_up", data=text, up_was=up.round(4).tolist())
    ws.put("orient/rotation.json", "program", "pipeline.orient_up", data=json.dumps(
        {"candidate": k, "up_was": up.round(4).tolist(), "matrix": R.round(6).tolist(), "about": mid.round(6).tolist(),
         "applied_as": "v' = matrix @ (v - about) + about"}, indent=1))
    return {"status": "done", "candidate": k, "up_was": up.round(4).tolist()}


@stage("upright")
def upright(ws, cfg, ctx):
    """View squaring: turn the part about the vertical so it stands square to the grid axes (geometry/upright.py).
    The program draws the candidate turns and applies the chosen one; the model only picks.  It works on the part as
    the stage before handed it over (after orient_up, if any).  The mesh it started from and the angle are kept, so
    the turn can be undone; faces keep their order; a part already square keeps its mesh
    file byte for byte."""
    from polycube_agent.agents.orienter import Orienter
    from polycube_agent.geometry.mesh import load_obj
    from polycube_agent.geometry.upright import candidate_sheet, read_choice, turn_y, turned_obj
    angles = cfg.get("angles", list(range(0, 90, 15)))   # 6 tiles: the sheet is not shrunk
    V, F = load_obj(ws.get("part.obj"))
    came = ws.manifest["part.obj"]                         # the input, or the part as orient_up turned it
    ws.put("upright/original.obj", came["source"], came["by"], copy_from=ws.get("part.obj"))
    buf = io.BytesIO(); candidate_sheet(V, F, angles).save(buf, format="PNG")
    ws.put("upright/candidates.png", "program", "geometry.upright", data=buf.getvalue(), angles=angles)
    out = Orienter(ctx["model"], ws, [], {**cfg.get("limits", {}), "max_steps": 1}).perform(
        {"prompt": cfg.get("prompt", "upright.md"), "attach": ["upright/candidates.png"]})
    if out.status != "done":
        return {"status": out.status}
    try:
        k = read_choice(out.answer, len(angles))
    except ValueError as exc:
        return {"status": "invalid_choice", "error": str(exc)}
    angle = angles[k - 1]
    if angle:                                   # a part already square keeps its mesh file, byte for byte
        text = turned_obj(ws.get("upright/original.obj").read_text(), turn_y(V, angle))
        ws.put("part.obj", "program", "pipeline.upright", data=text, turned_about_y_degrees=angle)
    ws.put("upright/rotation.json", "program", "pipeline.upright", data=json.dumps(
        {"candidate": k, "turned_about_y_degrees": angle, "about": "the middle of the bounding box of upright/original.obj",
         "angles": angles}, indent=1))
    return {"status": "done", "candidate": k, "turned_about_y_degrees": angle}


def _agent_stage(role_cls):
    def run(ws, cfg, ctx):
        # a parts stage before it has already started the gridder's conversation: carry on in it
        agent = ctx.get("gridder_agent") if role_cls is Gridder else None
        resume = agent is not None
        if agent is None:
            agent = role_cls(ctx["model"], ws, cfg["tools"], cfg.get("limits", {}), cfg.get("tool_options", {}))
        if role_cls is Partitioner:
            from polycube_agent.tools._partition_state import load
            load(ws)  # even a legitimate no-cut answer must hand on a partition
        out = agent.perform(cfg, resume=resume)
        reminders = 0
        if role_cls is Gridder:
            out, reminders = completion_gate(ws, agent, out, cfg.get("completion_reminders", 1))
            ctx["gridder_agent"] = agent
            ctx["gridder_outcome"] = out
        return {"status": out.status, "steps": out.steps, "tool_counts": out.tool_counts,
                **({"completion_reminders": reminders} if reminders else {})}
    return run


def selection_problem(ws, answer):
    """Why a final answer's selection would not be accepted, from the records only; None if it would be."""
    from polycube_agent.pipeline.verification import final_grid
    try:
        final_grid(ws, answer)
        return None
    except (ValueError, KeyError, OSError) as exc:
        chosen = re.findall(r"<final_grid>\s*([A-Za-z0-9_-]{1,40})\s*</final_grid>", answer or "")
        if len(chosen) == 1 and f"builds/{chosen[0]}/result.json" not in ws.manifest:
            return f"no build of {chosen[0]} is recorded in this run"
        return str(exc).strip("'\"")


def completion_gate(ws, agent, out, limit):
    """A final answer is checked against the records before it is accepted: the selected candidate must have a
    recorded, successful build.  A model can report a build it never made, or select a grid it changed after the
    build; such an answer would otherwise only fail at verify.  Here the reason goes back at once,
    with the candidates actually built, and the gridder may carry on; nothing is built or chosen for it."""
    reminders = 0
    while out.status == "done" and reminders < limit:
        problem = selection_problem(ws, out.answer)
        if problem is None:
            break
        reminders += 1
        built = [k.split("/")[1] for k in ws.manifest
                 if k.startswith("builds/") and k.endswith("/result.json")
                 and json.loads(ws.get(k).read_text()).get("ok")]
        note = (f"Your final answer cannot be accepted yet: {problem}. Candidates built in this run: "
                f"{', '.join(built) if built else 'none'}. A final answer selects exactly one of them with "
                "<final_grid>name</final_grid>. If a grid changed after its last build, build it and look at the "
                "result before selecting it. Then give your final answer again.")
        ws.put(f"gridder/answer_before_reminder_{reminders}.md", "model", "gridder", data=out.answer or "")
        ws.put(f"gridder/completion_reminder_{reminders}.md", "program", "pipeline.completion_gate", data=note)
        agent.record("completion_gate", problem=problem, reminder=reminders)
        out = agent.run(note, resume=True)
        ws.put("gridder/answer.md", "model", "gridder", data=out.answer or "", status=out.status,
               steps=out.steps, tool_counts=out.tool_counts, after_reminder=reminders)
    return out, reminders


STAGES["partitioner"] = _agent_stage(Partitioner)
STAGES["gridder"] = _agent_stage(Gridder)


@stage("detect_holes")
def detect_holes(ws, cfg, ctx):
    """The hole table: candidates from enclosed sections, listed only where a straight line confirms them."""
    from polycube_agent.geometry.holes_voxel import report
    from polycube_agent.geometry.mesh import facts, load_obj

    V, F = load_obj(ws.get("part.obj"))
    pitch = float((V.max(0) - V.min(0)).max()) / cfg.get("cells", 400)
    table, md, sheet = report("part.obj", V[F], facts(V, F), pitch)
    ws.put("holes/holes.json", "program", "geometry.holes", data=json.dumps(table, indent=1))
    ws.put("holes/holes.md", "program", "geometry.holes", data=md)
    buf = io.BytesIO(); sheet.save(buf, format="PNG")
    ws.put("holes/holes_views.png", "program", "geometry.holes", data=buf.getvalue())
    return {"holes": table["holes_found"], "through": table["through_holes"], "mesh_genus": table["mesh_genus"]}


@stage("bridge")
def bridge(ws, cfg, ctx):
    from polycube_agent.tools._partition_state import context, load
    from polycube_agent.geometry.piece_facts import facts_of_pieces, as_markdown
    from polycube_agent.geometry.partition import picture
    V, F, mat = context(ws)
    state = load(ws)
    holes = json.loads(ws.get("holes/holes.json").read_text())["holes"]
    data = facts_of_pieces(V, F, mat, state, holes)
    ws.put("bridge/piece_facts.json", "program", "geometry.piece_facts", data=json.dumps(data, indent=1))
    ws.put("bridge/piece_facts.md", "program", "geometry.piece_facts", data=as_markdown(data))
    buf = io.BytesIO(); picture(V, F, state).save(buf, format="PNG")
    ws.put("bridge/pieces.png", "program", "geometry.partition", data=buf.getvalue())
    return {"pieces": len(state["pieces"])}


PARTS = re.compile(r"<parts>\s*(.*?)\s*</parts>", re.S)
LOOKING = ["facts", "views", "section"]

def parts_block(answer: str) -> str:
    found = PARTS.findall(answer or "")
    if not found or not found[-1].strip():
        raise ValueError("no <parts> ... </parts> block with a list (or none) in it")
    return found[-1].strip()


@contextmanager
def only_tools(agent, names):
    """Offer the agent only some of its tools for a while; the grid tools come back for the gridder stage."""
    full = agent.tools
    unknown = set(names) - set(full)
    if unknown:
        raise ValueError(f"tools {sorted(unknown)} are not among the gridder's tools {sorted(full)}")
    agent.tools = {n: full[n] for n in names}
    try:
        yield
    finally:
        agent.tools = full


@stage("parts")
def parts(ws, cfg, ctx):
    """The organic route's parts list, written before any grid, as one list.  The
    gridder writes it with only its looking tools and keeps this conversation into its own stage; the list is
    shown back with every build result.  Without a written list, parts recognised early in a long stretch of
    thinking can be forgotten or merged by the time the grid is laid out.  A shape with no
    separate parts writes none: tunnels are not listed, the genus already counts them exactly."""
    from polycube_agent.prompts.render import render
    grid = ctx["stage_configs"]["gridder"]
    agent = Gridder(ctx["model"], ws, grid["tools"], grid.get("limits", {}), grid.get("tool_options", {}))
    task, how = render(cfg["prompt"], {}, ws)
    ws.put("parts/task.md", "program", "prompts.render", data=task, **how)
    with only_tools(agent, cfg.get("tools", LOOKING)):
        out = agent.run(task)
    ws.put("parts/answer.md", "model", "gridder", data=out.answer or "", status=out.status)
    ctx["gridder_agent"] = agent
    if out.status != "done":
        return {"status": out.status, "steps": out.steps}
    try:
        text = parts_block(out.answer)
    except ValueError as exc:
        return {"status": "missing_parts", "error": str(exc)}
    ws.put("parts/draft.md", "model", "gridder", data=text)
    if cfg.get("final"):
        # `final`: the list as written is the one shown back with every build; no second counting pass follows
        ws.put("parts/list.md", "model", "gridder", data=text)
    return {"status": "done", "steps": out.steps, "tool_counts": out.tool_counts, "final": bool(cfg.get("final"))}


@stage("verify")
def verify_stage(ws, cfg, ctx):
    from polycube_agent.pipeline.verification import verify
    result = verify(ws, ws.get("gridder/answer.md").read_text())
    return {"status": "done" if result["result"] == "PASS" else "failed", "result": result["result"],
            "reasons": result["reasons"], "incomplete": result["incomplete"]}


def run_pipeline(ws, config: dict, ctx: dict) -> list[dict]:
    ctx.setdefault("stage_configs", config.get("stages", {}))     # the parts stage starts the gridder's agent
    done = []
    for name in config["pipeline"]:
        if name not in STAGES:
            raise KeyError(f"unknown stage {name!r}; known: {', '.join(sorted(STAGES))}")
        try:
            result = STAGES[name](ws, config.get("stages", {}).get(name, {}), ctx)
        except Exception as exc:
            # Preserve the failure and partial artifacts. No retry of a stage or model call.
            import traceback
            ws.put(f"pipeline/{name}_error.txt", "program", "pipeline", data=traceback.format_exc())
            result = {"status": "stage_failed", "error": f"{type(exc).__name__}: {exc}"}
        ws.put(f"pipeline/{name}.json", "program", "pipeline", data=json.dumps(result, ensure_ascii=False, indent=1))
        done.append({"stage": name, **result})
        if result.get("status") not in (None, "done"):
            break                                       # an agent that did not finish stops the run here
    return done
