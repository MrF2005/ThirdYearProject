"""PERCEPTION ENGINE layer: an 'accuracy score' for one camera's view of one piece. No robot calls.

Added 1 Dec 2026 for the two-camera setup (wrist camera + Orbbec Femto Bolt above the mat).
Both cameras' crops are warped to the same workspace frame, so their detections can be compared
piece by piece; the score says how much to trust each camera's position for a given piece, and
the pick uses the camera that scores higher (perception_engine/fusion.py).

The score is a PREDICTION of accuracy from things that can be measured at run time; there is no
ground truth when it is computed. Whether it really predicts pick success / localisation error is
something to test (log the score with every trial, then compare against the outcome).

Components, each 0-1 (1 = no sign of a problem):

  shape       shape vote confidence: 3/3 votes -> 1.0, 2/3 -> 0.6 (vision.classify_shape)
  size        measured size vs the calibrated piece size: 1 at the expected size, 0 at the edge of
              the size filter's tolerance band. A washed-out edge or a shadow in the mask shows here.
  solidity    mask cleanliness: area / convex hull area, 0.88 (the reject limit) -> 0, 0.98+ -> 1
  colour      margin of the piece's median HSV inside its threshold: how far hue is from the range
              edges and saturation / value from their minimums. Small margins = one change in the
              light from dropping out of the mask.
  exposure    share of the piece's own pixels that are clipped (a channel >= 250: top face washing
              out) and of piece + surrounding ring that are very dark (grey <= 20: shadow).
              10 % clipped or 50 % dark -> 0; a fully white ring round the piece costs a little.
  stability   over several frames: position spread (mm) and how often the piece was found at all.
              exp(-spread / 1 mm) x (frames seen / frames looked at). Needs 2+ frames.
  resolution  source-image pixels per mm on the mat (from the marker quadrilateral): 3 px/mm -> 1.
              Logged and used as a tie-break only (weight 0, see WEIGHTS).

Total = weighted geometric mean of the available components x 100. A geometric mean means one
very bad component (say a washed-out piece) pulls the whole score down, which is what we want for
'can I trust this position'. Weights below; every component is logged so the weighting can be
checked against the trial results later.
"""
import math

import cv2
import numpy as np

# 1 Dec 2026 (perception engine): resolution no longer counts towards the score. It is a constant per
# camera (wrist 0.51, Bolt 1.00 in every logged row), so it put the wrist ~5 points down whatever the
# piece looked like, and the Bolt won 56 of 58 dual trials. It is still computed and logged, and
# breaks ties: if two cameras are within TIE_POINTS, the one with more pixels per mm is picked.
WEIGHTS = {"shape": 1.0, "size": 1.0, "solidity": 0.5, "colour": 0.75, "exposure": 1.0,
           "stability": 1.5, "resolution": 0.0}
TIE_POINTS = 2.0        # scores this close count as a tie (resolution decides)
FLOOR = 0.02            # lowest value a component counts as (log 0 is undefined)
RES_FULL_PX_MM = 3.0    # source px per mm that scores 1 for resolution
STAB_MM = 1.0           # spread (mm) at which stability falls to 1/e
CLIP_FULL = 0.10        # clipped fraction of the piece's own pixels that scores 0
DARK_FULL = 0.50        # very dark fraction around the piece that scores 0
MATCH_MM = 8.0          # same piece in two frames of one camera if within this distance
AGREE_MM = 10.0         # same piece in both cameras if within this distance
SOLIDITY_MIN, SOLIDITY_FULL = 0.88, 0.98


def clamp01(v):
    return 0.0 if v is None or not math.isfinite(v) else max(0.0, min(1.0, float(v)))


# ---------------------------------------------------------------- per-frame components

def _hue_margin(h, lo, hi, invert):
    """Distance (hue units) from hue h to the nearest edge of the accepted hue range."""
    if not invert:
        return min(h - lo, hi - h)
    a, b = sorted((lo, hi))           # accepted: [0, a] and [b, 179] (wraps round 0)
    if h <= a:
        return min(a - h, h + 180 - b)
    if h >= b:
        return min(h - b, a + 180 - h)
    return -min(h - a, b - h)          # outside the range


def colour_margin(crop, contour, hsv_range):
    lo, hi, inv = hsv_range
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))      # skip the edge pixels
    px = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[mask > 0]
    if len(px) < 10:
        return None
    if inv:     # red: take the median on the wrapped hue so 178 and 2 average to 0, not 90
        hh = px[:, 0].astype(float)
        hh = np.where(hh > 90, hh - 180, hh)
        h = float(np.median(hh)) % 180
    else:
        h = float(np.median(px[:, 0]))
    s, v = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
    hm = clamp01(_hue_margin(h, lo[0], hi[0], inv) / 8.0)    # 8 hue units clear of the edge = safe
    sm = clamp01((s - lo[1]) / 60.0)
    vm = clamp01((v - lo[2]) / 60.0)
    return (max(hm, FLOOR) * max(sm, FLOOR) * max(vm, FLOOR)) ** (1 / 3)


def exposure(crop, contour):
    """(score, clipped, dark) for the piece and a thin ring round it.

    clipped = share of the piece's own pixels with a channel >= 250 (its top face washing out, as
    near m3 on 18 Nov); the white mat around a piece is often near 255 on a bright camera and does
    no harm, so the ring only counts fully white pixels and only lightly. dark = share of piece +
    ring pixels with grey <= 20 (shadow)."""
    piece = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(piece, [contour], -1, 255, -1)
    x, y, w, h = cv2.boundingRect(contour)
    k = max(3, int(0.15 * max(w, h)) | 1)
    ring = cv2.dilate(piece, np.ones((k, k), np.uint8))
    ring[piece > 0] = 0
    inner = cv2.erode(piece, np.ones((3, 3), np.uint8))
    if not inner.any():
        return None, None, None
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clipped = float((crop.max(axis=2)[inner > 0] >= 250).mean())
    ring_white = float((grey[ring > 0] >= 252).mean()) if ring.any() else 0.0
    both = (piece > 0) | (ring > 0)
    dark = float((grey[both] <= 20).mean())
    score = ((1 - min(1.0, clipped / CLIP_FULL)) * (1 - 0.3 * min(1.0, ring_white / 0.5))
             * (1 - min(1.0, dark / DARK_FULL)))
    return score, clipped, dark


def frame_components(det, crop, hsv_range, expected_mm=None, tolerance=0.20):
    """Components that come from one frame's detection of the piece."""
    c = {"shape": {3: 1.0, 2: 0.6}.get(int(det.get("votes", 0)), 0.0),
         "solidity": clamp01((det["solidity"] - SOLIDITY_MIN) / (SOLIDITY_FULL - SOLIDITY_MIN))}
    if expected_mm and "w_mm" in det and tolerance > 0:
        err = max(abs(det["w_mm"] - expected_mm), abs(det["h_mm"] - expected_mm)) / expected_mm
        c["size"] = clamp01(1 - err / tolerance)
    if hsv_range is not None:
        c["colour"] = colour_margin(crop, det["contour"], hsv_range)
    c["exposure"], c["clipped"], c["dark"] = exposure(crop, det["contour"])
    return c


# ---------------------------------------------------------------- tracks across frames

def workspace_mm(det, crop_shape, mm_per_px):
    """Piece centre in mm from the crop's top-left corner (marker 1), or crop px if no scale."""
    h, w = crop_shape[:2]
    k = mm_per_px or 1.0
    return det["x_rel"] * (w - 1) * k, det["y_rel"] * (h - 1) * k     # x_rel spans pixels 0..w-1


def build_tracks(views, mm_per_px):
    """Group accepted detections across frames into one track per piece.

    views: list of {"crop": ..., "dets": [...]} (one per frame; crop None = no workspace that frame).
    Returns tracks sorted most-seen first, then largest: each {"color", "shape", "items": [(i, det)],
    "pos": [(x_mm, y_mm)]}.
    """
    tracks = []
    for i, v in enumerate(views):
        if v.get("crop") is None:
            continue
        for d in v["dets"]:
            if not d.get("ok"):
                continue
            p = workspace_mm(d, v["crop"].shape, mm_per_px)
            best, best_dist = None, MATCH_MM
            for t in tracks:
                if t["color"] != d["color"] or t["shape"] != d["shape"] or t["items"][-1][0] == i:
                    continue
                dist = math.hypot(p[0] - t["pos"][-1][0], p[1] - t["pos"][-1][1])
                if dist <= best_dist:
                    best, best_dist = t, dist
            if best is None:
                best = {"color": d["color"], "shape": d["shape"], "items": [], "pos": []}
                tracks.append(best)
            best["items"].append((i, d))
            best["pos"].append(p)
    tracks.sort(key=lambda t: (-len(t["items"]), -np.mean([d["area_px"] for _, d in t["items"]])))
    return tracks


def _circular_mean(angles_deg, period):
    k = 2 * math.pi / period
    s = sum(math.sin(k * a) for a in angles_deg)
    c = sum(math.cos(k * a) for a in angles_deg)
    return math.degrees(math.atan2(s, c)) / (360.0 / period) if (s or c) else 0.0


def track_summary(track, views):
    """Median position (x_rel, y_rel), mean square angle and the frame indices of a track."""
    xs = [d["x_rel"] for _, d in track["items"]]
    ys = [d["y_rel"] for _, d in track["items"]]
    angle = 0.0
    if track["shape"] == "SQUARE":   # squares repeat every 90 degrees: average on that circle
        norm = [(d["angle_deg"] + 45.0) % 90.0 - 45.0 for _, d in track["items"]]
        angle = (_circular_mean(norm, 90.0) + 45.0) % 90.0 - 45.0
    return {"x_rel": float(np.median(xs)), "y_rel": float(np.median(ys)), "angle_deg": angle,
            "shape": track["shape"], "color": track["color"], "frames": [i for i, _ in track["items"]]}


def combine(components, weights=WEIGHTS):
    """Weighted geometric mean of the available components, 0-100."""
    num = den = 0.0
    for k, w in weights.items():
        v = components.get(k)
        if v is None or w <= 0:
            continue
        num += w * math.log(max(float(v), FLOOR))
        den += w
    return 100.0 * math.exp(num / den) if den else 0.0


def score_track(track, views, hsv_table, expected_mm_fn=None, tolerance=0.20, n_frames=None):
    """Accuracy score for one piece as seen by one camera over several frames.

    hsv_table: {colour: (lo, hi, invert)} the camera's detector used; expected_mm_fn(colour, shape)
    gives the calibrated size. Returns {"score", "components", "spread_mm", "seen", "frames"}.
    Per-frame components are averaged over the frames the piece was seen in.
    """
    per = []
    for i, d in track["items"]:
        exp_mm = expected_mm_fn(d["color"], d["shape"]) if expected_mm_fn else None
        per.append(frame_components(d, views[i]["crop"], hsv_table.get(d["color"]), exp_mm, tolerance))
    comp = {}
    for k in ("shape", "size", "solidity", "colour", "exposure", "clipped", "dark"):
        vals = [p[k] for p in per if p.get(k) is not None]
        if vals:
            comp[k] = float(np.mean(vals))
    n = n_frames if n_frames is not None else len(views)
    seen = len(track["items"])
    spread = None
    if n >= 2:
        if seen >= 2:
            a = np.array(track["pos"], float)
            spread = float(math.sqrt(a[:, 0].var() + a[:, 1].var()))
            comp["stability"] = math.exp(-spread / STAB_MM) * seen / n
        else:
            comp["stability"] = 0.3 * seen / n          # found in one frame only
    res = [views[i].get("px_per_mm") for i, _ in track["items"] if views[i].get("px_per_mm")]
    if res:
        comp["px_per_mm"] = float(np.mean(res))
        comp["resolution"] = clamp01(comp["px_per_mm"] / RES_FULL_PX_MM)
    return {"score": combine(comp), "components": comp, "spread_mm": spread, "seen": seen, "frames": n}


def short_components(comp):
    """'shape 1.00 size 0.81 ...' for notes and logs."""
    keys = ("shape", "size", "solidity", "colour", "exposure", "stability", "resolution")
    return " ".join(f"{k[:4]} {comp[k]:.2f}" for k in keys if comp.get(k) is not None)


# ---------------------------------------------------------------- live scoreboard (NedVision)

class ScoreBoard:
    """Rolling per-camera history for the live GUI: scores every piece each camera sees and
    matches pieces across cameras. update() from each camera's frame loop, table() for display."""

    def __init__(self, window=8):
        import threading
        from collections import deque
        self.window = window
        self.lock = threading.Lock()
        self.hist = {}                     # camera -> deque of views
        self.meta = {}                     # camera -> {"hsv": table, "mm_per_px": .., "expected": fn, "tol": ..}
        self._deque = deque

    def update(self, camera, crop, dets, mm_per_px, px_per_mm, hsv_table, expected_fn, tolerance):
        view = {"crop": crop, "dets": [d for d in dets if d.get("ok")] if crop is not None else [],
                "px_per_mm": px_per_mm}
        with self.lock:
            q = self.hist.setdefault(camera, self._deque(maxlen=self.window))
            q.append(view)
            self.meta[camera] = {"hsv": hsv_table, "mm_per_px": mm_per_px, "expected": expected_fn,
                                 "tol": tolerance}

    def clear(self, camera):
        with self.lock:
            self.hist.pop(camera, None)

    def table(self):
        with self.lock:
            hist = {k: list(v) for k, v in self.hist.items()}
            meta = dict(self.meta)
        per_cam = {}
        for cam, views in hist.items():
            m = meta[cam]
            out = []
            for t in build_tracks(views, m["mm_per_px"]):
                sc = score_track(t, views, m["hsv"], m["expected"], m["tol"])
                if sc["seen"] < max(2, len(views) // 3):      # ignore flickers
                    continue
                pos = np.median(np.array(t["pos"], float), axis=0) if m["mm_per_px"] else None
                out.append({"color": t["color"], "shape": t["shape"], "score": sc["score"],
                            "components": sc["components"], "spread_mm": sc["spread_mm"],
                            "seen": sc["seen"], "frames": sc["frames"],
                            "pos_mm": [float(pos[0]), float(pos[1])] if pos is not None else None})
            per_cam[cam] = out
        return match_cameras(per_cam)


def best_camera(cams, tie=TIE_POINTS):
    """Camera with the highest score; within `tie` points of the top, the higher resolution wins."""
    top = max(e["score"] for e in cams.values())
    close = [c for c, e in cams.items() if e["score"] >= top - tie]
    res = lambda c: (cams[c].get("components") or {}).get("px_per_mm") or 0.0
    return max(close, key=lambda c: (res(c), cams[c]["score"]))


def match_cameras(per_cam, agree_mm=AGREE_MM):
    """Rows of pieces matched across cameras (same colour and shape, within agree_mm).

    Each row: {"piece", "cams": {camera: entry}, "best": camera, "diff_mm"}."""
    cams = list(per_cam)
    rows = []
    used = {c: set() for c in cams}
    for ci, cam in enumerate(cams):
        for i, e in enumerate(per_cam[cam]):
            if i in used[cam]:
                continue
            used[cam].add(i)
            row = {"piece": f"{e['color']} {e['shape']}".lower(), "cams": {cam: e}}
            for other in cams[ci + 1:]:
                best_j, best_d = None, agree_mm
                for j, f in enumerate(per_cam[other]):
                    if j in used[other] or f["color"] != e["color"] or f["shape"] != e["shape"]:
                        continue
                    if e["pos_mm"] is None or f["pos_mm"] is None:
                        d = 0.0 if len(per_cam[other]) == 1 else agree_mm + 1
                    else:
                        d = math.hypot(e["pos_mm"][0] - f["pos_mm"][0], e["pos_mm"][1] - f["pos_mm"][1])
                    if d <= best_d:
                        best_j, best_d = j, d
                if best_j is not None:
                    used[other].add(best_j)
                    row["cams"][other] = per_cam[other][best_j]
                    row["diff_mm"] = best_d
            row["best"] = best_camera(row["cams"])
            rows.append(row)
    rows.sort(key=lambda r: r["piece"])
    return rows
