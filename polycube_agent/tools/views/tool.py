import io

from polycube_agent.geometry.mesh import load_obj
from polycube_agent.geometry.views import SIDES, VIEWS, sheets
from polycube_agent.tools.registry import Result

PARAMETERS = {"type": "object", "properties": {}, "required": []}

# second_oblique: the one oblique looks from (-x, +y, -z), so +x, -y and +z faces are only ever seen
# head-on, where a flat-shaded top cannot tell raised from sunk (a field of posts can read as pockets).
# The opposite corner adds a slanted look at those three face directions; +z is kept up in the picture (with +y up,
# as SIDES has it, the top faces lie on their side and raised features still do not read as raised).
SECOND_OBLIQUE = (SIDES["+x-y+z"][0], SIDES["+x-y+z"][1], (0, 0, 1))
# An organic shape stands with +y up (upright stage), so there the second oblique is named as a corner, e.g. "+x+y+z":
# that corner's camera from SIDES, +y kept up, looking down at the +x and +z sides the first oblique never sees.


def second_oblique(options):
    pick = (options or {}).get("second_oblique")
    if not pick:
        return None
    return SECOND_OBLIQUE if pick is True else SIDES[pick]


def panels(options):
    extra = second_oblique(options)
    return VIEWS + [extra] if extra else VIEWS


def doc_for(doc, options):
    pick = (options or {}).get("second_oblique")
    if not pick:
        return doc
    assert doc.count("seven") == 2
    if pick is True:
        return doc.rstrip().replace("seven", "eight") + (" The two oblique panels look from opposite corners, so every "
                                                "face direction is seen at a slant in one of them.")
    return doc.rstrip().replace("seven", "eight") + (" The two oblique panels look from different corners, so sides "
                                            "hidden in one are seen at a slant in the other.")


def run(ws, _options=None, **_):
    opts = {"depth": True, "size": 720, **(_options or {})}
    V, F = load_obj(ws.get("part.obj"))
    views = panels(opts)
    shaded, depth = sheets(V, F, views=views, size=opts["size"], depth=opts["depth"])
    n = sum(1 for k in ws.manifest if k.startswith("views/") and k.endswith("_shaded.png")) + 1
    names = []
    for kind, img in (("shaded", shaded), ("depth", depth)):
        if img is None:
            continue
        buf = io.BytesIO(); img.save(buf, format="PNG")
        name = f"views/views_{n:02d}_{kind}.png"
        ws.put(name, "program", "geometry.views", data=buf.getvalue(), size=opts["size"])
        names.append(name)
    out = {"tool": "views", "ok": True,
           "how_to_read": "each panel title names the camera side; 'image right'/'image up' give the axis directions"}
    if opts["depth"]:
        out["how_to_read_depth"] = (f"the second picture is the same {('seven', 'eight')[len(views) - 7]} panels as depth: brighter is nearer "
                                    "that panel's camera, black is nothing there")
    return Result(out, names)
