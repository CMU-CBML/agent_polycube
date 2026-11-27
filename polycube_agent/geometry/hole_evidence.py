"""The wording of the hole table the model reads: only holes the program confirmed are listed."""


def semantics(method):
    return {
        "method": method,
        "record_scope": "one record per confirmed hole or hole piece; holes on one straight line are named "
                        "as such, not merged; candidates the program could not confirm are counted, not listed",
        "kind_and_open_ends": "confirmed by a straight line along the hole's axis through its narrowest section: "
                              "through = clear from outside to outside; blind = clear from outside to a floor",
        "crossings": "where listed holes share space; an empty list does not prove separation",
        "completeness": "not guaranteed; openings may exist that are not listed - look at the source views/sections",
    }


def introduction(name, holes, genus, method, candidates=None):
    counts = {kind: sum(h["kind"] == kind for h in holes) for kind in ("through", "blind")}
    found = "" if candidates is None else f" The detector found {candidates} candidate openings; these are the ones it could confirm."
    return [f"# Holes of {name} confirmed by the program", "",
            f"{len(holes)} holes listed ({counts['through']} through, {counts['blind']} blind); mesh genus is {genus}.{found}",
            f"Method: {method}.", "",
            "Each listed hole was checked with a straight line along its axis through the middle of its narrowest "
            "section: through means the line runs clear from outside the part to outside on the other side; blind "
            "means it comes in clear from outside and stops at material where the hole ends (its floor). Openings "
            "that could not be confirmed this way - a piece of a hole cut by a crossing, a bent passage, a cavity "
            "reached sideways - are not listed, so the list is not complete. A wide blind opening may be a pocket "
            "or recess rather than a drilled hole. The diameter is that of the narrowest section. A blind hole's extent runs "
            "from its mouth to its floor, the mouth including any wider opening it is reached through (a recess, a "
            "counterbore). Holes on one straight line "
            "are named in each other's rows: they may be two pieces of one bore or two separate holes in two walls "
            "that line up; the program does not decide which. This table is for "
            "reference: use the source views and sections for what it does not settle.", ""]


def crossing_note(found):
    if found:
        return "Listed holes that share space (they meet or cross):"
    return ("No two listed holes share space. This does not establish that the physical openings are separate; "
            "unlisted openings may connect them.")
