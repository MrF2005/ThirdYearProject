"""Random placements for the blanket sweep (runTrials.py --sweep, 11 Dec 2026).

Pure Python, no robot: builds the shuffled list of trials (every piece x --per-piece), gives each a
random spot on the mat and, for squares, a random rotation, and turns that into instructions for the
person placing the piece. Tested offline by scripts/selftest_sweep.py.

Mat frame: the workspace's relative coordinates, the frame detection already uses.
    u (x_rel)  0 at marker 1, 1 at marker 2     (markers 1, 2, 3, 4 = (0,0), (1,0), (1,1), (0,1))
    v (y_rel)  0 at marker 1, 1 at marker 4
Spots stay at least `margin` (fraction of the mat) in from the marker lines, so the whole piece is
inside the calibrated workspace and clear of the marker corners (vision ignores pieces within 0.12 of
a corner): a 42 mm square turned 45 degrees reaches ~30 mm from its centre, and 0.2 x 170 mm = 34 mm.
"""
import math
import random

COLOURS = ("red", "green", "blue")
SHAPES = ("square", "circle")
ALL_PIECES = [f"{c}_{s}" for s in SHAPES for c in COLOURS]
DEFAULT_MARGIN = 0.20
MIN_MARGIN = 0.15          # below this a turned square can overlap a marker line
CENTRE_RADIUS = 0.15       # within this of (0.5, 0.5) a spot counts as 'centre' in the summary
ANGLE_BINS = ((0, 22), (23, 45), (46, 67), (68, 89))


def parse_piece(piece):
    """'red_square' or 'red square' -> ('red', 'square'). ValueError if not a known piece."""
    bits = piece.replace(" ", "_").lower().split("_")
    if len(bits) != 2 or bits[0] not in COLOURS or bits[1] not in SHAPES:
        raise ValueError(f"unknown piece '{piece}' (use e.g. red_square, blue_circle)")
    return bits[0], bits[1]


def random_spot(rng, margin=DEFAULT_MARGIN):
    """(u, v), each uniform in [margin, 1 - margin], rounded to 0.001."""
    return (round(rng.uniform(margin, 1 - margin), 3), round(rng.uniform(margin, 1 - margin), 3))


def random_yaw(rng, shape):
    """Whole degrees 0-89 for a square (it repeats every 90), None for a circle (no orientation)."""
    return rng.randrange(90) if shape == "square" else None


def build_plan(pieces, per_piece, seed, margin=DEFAULT_MARGIN):
    """Every piece `per_piece` times, shuffled, each with its own random spot and rotation.

    Same seed and arguments -> same plan, so a sweep can be repeated exactly (e.g. under other lighting).
    """
    if not MIN_MARGIN <= margin < 0.5:
        raise ValueError(f"margin {margin} must be between {MIN_MARGIN} and 0.5")
    rng = random.Random(seed)
    plan = []
    for piece in pieces:
        colour, shape = parse_piece(piece)
        for _ in range(per_piece):
            plan.append({"piece": f"{colour}_{shape}", "colour": colour, "shape": shape})
    rng.shuffle(plan)
    for n, t in enumerate(plan, 1):
        t["n"] = n
        t["u"], t["v"] = random_spot(rng, margin)
        t["yaw_deg"] = random_yaw(rng, t["shape"])
    return plan


def region(u, v):
    """'centre' near the middle, else the quarter of the mat by its nearest marker (m1..m4)."""
    if math.hypot(u - 0.5, v - 0.5) <= CENTRE_RADIUS:
        return "centre"
    return {(False, False): "m1", (True, False): "m2", (True, True): "m3", (False, True): "m4"}[(u >= 0.5, v >= 0.5)]


def angle_bin(yaw_deg):
    """'0-22' .. '68-89' for a square's rotation, '' for none."""
    if yaw_deg is None or yaw_deg == "":
        return ""
    y = int(yaw_deg) % 90
    for lo, hi in ANGLE_BINS:
        if lo <= y <= hi:
            return f"{lo}-{hi}"
    return ""


def spot_mm(trial, size_mm):
    """Spot in mm along the mat edges from marker 1: (towards m2, towards m4)."""
    return round(trial["u"] * size_mm[0]), round(trial["v"] * size_mm[1])


def mat_map(u, v, cols=21, rows=11):
    """A small text map of the mat with the spot marked X: m1 top left, m2 top right (u to the right, v down).

    Drawn in mat terms, so it may be a mirror image of the mat as seen from above; the turn direction
    in instructions() is given on this map, so it stays the same in mat terms either way."""
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    grid[round(v * (rows - 1))][round(u * (cols - 1))] = "X"
    lines = ["".join(r) for r in grid]
    pad = " " * 4
    out = [f"  m1 {'-' * (cols - 2)} m2"]
    out += [pad + line for line in lines]
    out.append(f"  m4 {'-' * (cols - 2)} m3")
    return "\n".join(out)


def instructions(trial, size_mm):
    """What to tell the person placing the piece."""
    a, b = spot_mm(trial, size_mm)
    name = f"{trial['colour']} {trial['shape']}"
    text = [f"Place the {name} with its centre {a} mm from marker 1 towards marker 2, "
            f"and {b} mm from marker 1 towards marker 4 (u {trial['u']:.2f}, v {trial['v']:.2f})."]
    if trial["yaw_deg"] is not None:
        if trial["yaw_deg"] == 0:
            text.append("Square edges parallel to the mat edges (0 deg).")
        else:
            text.append(f"Start square-on to the mat edges, then turn it {trial['yaw_deg']} deg clockwise as "
                        "drawn on the map (an edge along m1->m2 swings towards m4).")
    else:
        text.append("Circle: any orientation.")
    return "\n".join(text) + "\n" + mat_map(trial["u"], trial["v"])


def notes_tag(trial, size_mm):
    """Machine-readable placement for the notes column, e.g. 'sweep 7/18 spot 62,31 mm rel 0.36,0.18 yaw 35 m1'."""
    a, b = spot_mm(trial, size_mm)
    yaw = "-" if trial["yaw_deg"] is None else str(trial["yaw_deg"])
    return (f"sweep {trial['n']}/{trial.get('of', '?')} spot {a},{b} mm rel {trial['u']:.3f},{trial['v']:.3f} "
            f"yaw {yaw} {region(trial['u'], trial['v'])}")


def parse_notes_tag(notes):
    """Inverse of notes_tag: dict with u, v, yaw_deg (int or None), region, or None if not a sweep row."""
    import re
    m = re.search(r"sweep \d+/\S+ spot -?\d+,-?\d+ mm rel ([\d.]+),([\d.]+) yaw (-|\d+) (\w+)", notes or "")
    if not m:
        return None
    return {"u": float(m.group(1)), "v": float(m.group(2)),
            "yaw_deg": None if m.group(3) == "-" else int(m.group(3)), "region": m.group(4)}


def summarise(rows):
    """Success by piece, region and square angle for sweep rows (dicts with 'success' and 'notes').

    Rows with an empty success (excluded) are left out. Returns a list of text lines."""
    groups = {}
    for r in rows:
        if r.get("success") in ("", None):
            continue
        tag = parse_notes_tag(r.get("notes"))
        if tag is None:
            continue
        ok = int(r["success"])
        piece = f"{r.get('color_filter', '?')} {r.get('shape_filter', '?')}"
        keys = [("piece", piece), ("region", tag["region"])]
        if tag["yaw_deg"] is not None:
            keys.append(("square angle", angle_bin(tag["yaw_deg"]) + " deg"))
        for k in keys:
            groups.setdefault(k, []).append(ok)
    lines = []
    for kind in ("piece", "region", "square angle"):
        items = sorted((k[1], v) for k, v in groups.items() if k[0] == kind)
        if items:
            lines.append(f"By {kind}:")
            lines += [f"  {name:16s} {sum(v)}/{len(v)}" for name, v in items]
    return lines
