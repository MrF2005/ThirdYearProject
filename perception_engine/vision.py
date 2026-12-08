"""PERCEPTION layer, image side: pure OpenCV functions on camera frames. No robot calls.

Used by vision_gui.py for the live view, and intended as the place where the
degradation (for experiments) and recovery (CLAHE, Retinex, grey-world, ...) steps
live, so the same code can later be plugged into a local Perception class.

Pipeline:  frame -> degrade() -> recover() -> find_workspace() -> warp crop -> detect_local()
"""
import math

import cv2
import numpy as np
from pyniryo.vision.markers_detection import (
    complicated_sort_markers,
    extract_sub_img,
    find_markers_from_img_thresh,
    sort_markers_detection,
)

# Same values as pyniryo.vision.enums.ColorHSV: (min HSV, max HSV, invert hue).
# OpenCV HSV: H 0-179, S 0-255, V 0-255. Invert hue keeps H in [0, min] or [max, 179],
# which is how red wraps round the hue circle.
HSV_PRESETS = {
    "RED": ([15, 80, 75], [170, 255, 255], True),
    "GREEN": ([40, 60, 75], [85, 255, 255], False),
    "BLUE": ([90, 50, 85], [125, 255, 255], False),
    "ANY": ([0, 50, 100], [179, 255, 255], False),
}
# Tuned for this lab's camera, used by LocalPerception and NedVision. Niryo's presets above are
# kept unchanged for reference. Freeze after the baseline.
#
# 16 Nov 2026: Niryo's GREEN max 85 / BLUE min 90 put the green piece in BLUE (and merged both
# pieces into one blob), so the green/blue boundary was moved.
# 18 Nov 2026, re-measured from two NedVision snapshots with all 5 pieces on the mat
# (data/gui/snap_20261118_135358, snap_20261118_135430), pixels with S > 90 per piece:
#   green pieces  H median 83-87 (1st-99th percentile 81-99)
#   blue pieces   H median 104-109 (1st-99th percentile 94-111)
#   red square    H median 2-7, wrapping (-7..10, i.e. 173-179 and 0-10)
#   all pieces    S core 130-255, V 124-214
#   white mat     H 80-92, S median 18-52 depending on the cast, S 99.9th percentile up to 94
# Changes: green/blue boundary at the midpoint of the medians (H 96/97). S min raised from
# 50/60 to 100 for green and blue, because with a strong cast the mat reaches S 60-94 and the
# old GREEN (S >= 60) and Niryo's BLUE (S >= 50) leaked into the whole mat. Red keeps S >= 80
# (the mat is never red) and its upper hue edge moves to 160 to keep the red square's edges.
HSV_TUNED = {
    "RED": ([15, 80, 75], [160, 255, 255], True),
    "GREEN": ([40, 100, 75], [96, 255, 255], False),
    "BLUE": ([97, 100, 85], [130, 255, 255], False),
}
CORNER_MARGIN = 0.12  # fraction of the crop treated as 'marker corner' by detect_local()

# Shape classification (classify_shape). Each feature compares the blob with an ideal square
# and an ideal circle; the threshold sits between the measured values of the real pieces.
# Measured: 18 Nov snapshots (6 squares, 4 circles) and the 18 Nov size calibration
# (logs/size_calibration.csv session 20261118-140707: 41 square and 40 circle samples, 6 pieces,
# 5 mat positions):
#   extent       = area / rotated bounding box area     square 1.0 ideal (0.85-0.97 measured),
#                                                        circle pi/4 = 0.785 (0.76-0.81)
#   circle fill  = area / minimum enclosing circle area  square 2/pi = 0.637 (0.66-0.72, snapshots),
#                                                        circle 1.0 (0.82-0.92, snapshots)
#   circularity  = 4 pi area / perimeter^2               square pi/4 = 0.785 (0.66-0.80),
#                                                        circle 1.0 (0.79-0.90)
# Each feature votes; the majority decides, and the vote count (2/3 or 3/3) is the confidence.
# Extent separates the calibration samples completely (threshold at the gap midpoint, 0.83).
# Circularity overlaps (0.79-0.80): at 0.77, 21 of 41 squares voted circle; at 0.80, 3 squares
# and 4 circles vote the wrong way, so it is the weakest vote. Circle fill was not logged in the
# first calibration (added since). Unlike counting polygon corners, none of these break when the
# camera sees a piece's side face (5-6 corners). Freeze after the baseline.
SHAPE_THRESHOLDS = {"extent": 0.83, "circle_fill": 0.77, "circularity": 0.80}
MIN_SOLIDITY = 0.88        # area / convex hull area: below this the blob is not one convex piece
MAX_ASPECT = 1.35          # long side / short side of the rotated box (pieces measure up to ~1.15)
DETECT_COLOURS = ("RED", "GREEN", "BLUE")
# BGR drawing colours for each detection colour
DRAW_BGR = {"RED": (70, 70, 255), "GREEN": (90, 230, 90), "BLUE": (255, 150, 40),
            "ANY": (0, 220, 255), "CUSTOM": (255, 120, 255)}


def decode_jpeg(raw):
    """pyniryo's uncompress_image() breaks on NumPy 2, so decode the JPEG directly."""
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- degradation (simulated)

def degrade(img, s, rng=None):
    """Simulated degradation. s keys: deg_brightness, deg_shadow, deg_shadow_angle,
    deg_shadow_pos, deg_shadow_soft, deg_blur, deg_noise."""
    out = img
    if s["deg_brightness"] != 1.0 or s["deg_shadow"] > 0:
        f = img.astype(np.float32)
        if s["deg_brightness"] != 1.0:
            f *= s["deg_brightness"]
        if s["deg_shadow"] > 0:
            f *= shadow_map(img.shape[:2], s["deg_shadow"], s["deg_shadow_angle"],
                            s["deg_shadow_pos"], s["deg_shadow_soft"])[..., None]
        out = np.clip(f, 0, 255).astype(np.uint8)
    k = int(s["deg_blur"])
    if k > 0:
        out = cv2.GaussianBlur(out, (2 * k + 1, 2 * k + 1), 0)
    n = float(s["deg_noise"])
    if n > 0:
        rng = rng or np.random.default_rng()
        out = np.clip(out.astype(np.float32) + rng.normal(0, n, out.shape), 0, 255).astype(np.uint8)
    return out


def shadow_map(shape, strength, angle_deg, pos, softness):
    """Multiplier image (1 = lit) for a straight cast shadow edge with a soft penumbra."""
    h, w = shape
    a = math.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d = xs * math.cos(a) + ys * math.sin(a)
    lo, hi = float(d.min()), float(d.max())
    edge = lo + (hi - lo) * pos
    inside = 1.0 / (1.0 + np.exp(np.clip((d - edge) / max(1.0, float(softness)), -50, 50)))
    return 1.0 - strength * inside


# ---------------------------------------------------------------- recovery

def gray_world(img):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    return np.clip(f * (means.mean() / means), 0, 255).astype(np.uint8)


def retinex(img, sigma=40):
    """Single-scale Retinex: log(I) - log(blur(I)), stretched per channel (1st-99th percentile)."""
    f = img.astype(np.float32) + 1.0
    small = cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / 4.0), (img.shape[1], img.shape[0]))
    r = np.log(f) - np.log(blur)
    out = np.empty_like(r)
    for c in range(3):
        lo, hi = np.percentile(r[..., c], (1, 99))
        out[..., c] = (r[..., c] - lo) / max(hi - lo, 1e-6) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(img, clip=2.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gamma(img, g):
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / g)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def recover(img, s):
    """Recovery steps in a fixed order. s keys: rec_grayworld, rec_retinex, rec_clahe,
    rec_clahe_clip, rec_gamma."""
    out = img
    if s["rec_grayworld"]:
        out = gray_world(out)
    if s["rec_retinex"]:
        out = retinex(out)
    if s["rec_clahe"]:
        out = clahe(out, s["rec_clahe_clip"])
    if abs(float(s["rec_gamma"]) - 1.0) > 1e-3:
        out = gamma(out, float(s["rec_gamma"]))
    return out


# ---------------------------------------------------------------- workspace markers

def find_workspace(img, ratio=1.0):
    """Same steps as pyniryo extract_img_markers, but also returns the markers for drawing.

    Returns (ordered, candidates): ordered is the 4 corner markers in pyniryo's order
    (or None if the workspace was not found), candidates is every marker-like blob.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 25)
    cands = find_markers_from_img_thresh(thresh) or []
    ordered = None
    if 0 < len(cands) <= 6:
        ordered = sort_markers_detection(cands) if len(cands) == 4 else \
            complicated_sort_markers(cands, workspace_ratio=ratio)
        if ordered is not None and len(ordered) != 4:
            ordered = None
    return (list(ordered) if ordered is not None else None), cands


def warp_workspace(img, ordered, ratio=1.0):
    """Perspective-warp the workspace (200 px on the short side, as pyniryo does)."""
    return extract_sub_img(img, ordered, ratio_w_h=ratio) if ordered else None


# ---------------------------------------------------------------- markers from any camera
#
# Added 1 Dec 2026 for the second camera (Orbbec Femto Bolt, fixed above the mat). The functions
# above are unchanged and still used for the wrist camera.
#
# pyniryo's marker finder is tuned to the wrist camera: it only keeps rings 4-35 px in radius and
# thresholds with a 15 px block (find_markers_from_img_thresh, extract_img_markers). From the Bolt
# the rings are about 20-30 px at 1080p but 40-60 px at 4K, depending on height, so it misses them.
# find_workspace_any_scale() runs the same finder on scaled-down copies until the workspace is found,
# then re-measures each marker centre on the full-resolution image (sub-pixel), so the warp keeps
# the full camera resolution. It also insists that the corner order came from the marker ids
# (exactly one marker of one type), because otherwise pyniryo falls back to ordering by image
# position and the crop would be rotated differently from the wrist camera's: the same x_rel/y_rel
# would then mean a different place on the mat.

class FullResMarker:
    """A marker centre in full-resolution pixels (float), with the interface the warp code expects."""

    def __init__(self, cx, cy, radius, identifiant):
        self.cx_f, self.cy_f = float(cx), float(cy)
        self.cx, self.cy = int(round(cx)), int(round(cy))
        self.radius = int(round(radius))
        self.identifiant = identifiant

    def get_center(self):
        return self.cx, self.cy

    def get_radius(self):
        return self.radius

    def center_f(self):
        return self.cx_f, self.cy_f


def markers_id_ordered(ordered):
    """True if pyniryo ordered the corners from the marker ids (one odd marker, listed first).

    Only then is corner 1 the same physical marker for every camera, so crops from different
    cameras share one orientation."""
    if not ordered or len(ordered) != 4:
        return False
    ids = [getattr(m, "identifiant", None) for m in ordered]
    for odd in ("A", "B"):
        if ids.count(odd) == 1:
            return ids[0] == odd
    return False


def _refine_marker(gray, m, k):
    """Re-measure a marker found on a copy scaled by 1/k, on the full-resolution grey image."""
    cx0, cy0, r0 = m.cx * k, m.cy * k, m.radius * k
    half = int(r0 * 1.5 + 4)
    h, w = gray.shape[:2]
    x0, y0 = max(0, int(cx0) - half), max(0, int(cy0) - half)
    x1, y1 = min(w, int(cx0) + half + 1), min(h, int(cy0) + half + 1)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return FullResMarker(cx0, cy0, r0, m.identifiant)
    block = max(3, int(round(15 * k)) | 1)
    thresh = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 25)
    centres = []
    for c in cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        (x, y), rad = cv2.minEnclosingCircle(c)
        if not (4 * k < rad < 1.2 * r0 + 2):
            continue
        if math.hypot(x + x0 - cx0, y + y0 - cy0) <= 3 * k + 1:     # concentric with the marker
            centres.append((x + x0, y + y0))
    if len(centres) >= 2:
        cx, cy = np.mean(centres, axis=0)
        return FullResMarker(cx, cy, r0, m.identifiant)
    return FullResMarker(cx0, cy0, r0, m.identifiant)


# ---------------------------------------------------------------- marker validation (8 Dec 2026)
#
# pyniryo's finder accepts any blob with 3 or more contours sharing a centre, whatever their shape. On
# the Bolt's wide view that includes keyboard keys (key gap, keycap, dished top, letter) and the robot
# base's ring, and when a real marker is hidden or missed one of them was taken in its place, which
# skewed the workspace (synthetic test: corner error 460-1230 px). Two checks fix that:
#   1. each candidate must look like a Niryo marker: at least three concentric contours must be
#      ellipses, the largest spanning most of the marker (the very outermost can merge with the mat's
#      dark border, so it is not required). The test is area / minimum-area-rectangle area, which is
#      pi/4 = 0.785 for any circle or ellipse (so camera tilt does not matter), 1.0 for a square and
#      about 0.9-0.95 for a rounded keycap. Measured: real markers 0.76-0.86 on every Bolt snapshot in
#      the repo (960x540 to 3840x2160, incl. the strongly tilted bolt_probe view); drawn keyboard keys
#      0.90-1.00 or below 0.45 (a letter O inside a key is round but only ~1/3 of the key's size).
#   2. the 4 chosen must form a plausible workspace: one odd id, a convex quadrilateral, keystone and
#      aspect within limits, marker radii alike, and (if given) close to the last good corners.
# pyniryo's own choice among 5-6 candidates (determinant nearest 1) prefers the smallest quadrilateral,
# so it is replaced by select_workspace() here. The wrist camera path (find_workspace) is unchanged.

MARKER_FILL_RANGE = (0.70, 0.88)  # contour area / min-area-rect area; ellipse pi/4, square 1.0
MARKER_MIN_RINGS = 3           # elliptical concentric contours (a letter O or 0 on a key gives 2)
MARKER_MIN_OUTER = 0.55        # the largest of them spans at least this fraction of the marker radius
MARKER_MAX_RADIUS_RATIO = 1.35 # largest / smallest marker radius among the 4 (same printed size)
WS_MAX_KEYSTONE = 0.15        # same limit as profiles.BOLT_MAX_KEYSTONE
WS_MAX_ASPECT_ERR = 0.25      # measured width/height vs the workspace ratio
WS_MAX_PRIOR_SHIFT = 0.10     # fraction of the workspace side a corner may move from the prior
MAX_SELECT_CANDIDATES = 12    # C(12, 4) = 495 combinations at most


def marker_rings(gray, cx, cy, r, k=1.0):
    """Concentric contours round (cx, cy) on the full-resolution grey image: [(radius_px, fill)], largest first.

    fill = contour area / area of its minimum-area rectangle (pi/4 for an ellipse, 1.0 for a square)."""
    half = int(r * 1.4 + 4)
    h, w = gray.shape[:2]
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    roi = gray[y0:min(h, int(cy) + half + 1), x0:min(w, int(cx) + half + 1)]
    if roi.size == 0:
        return []
    block = max(3, int(round(15 * k)) | 1)
    th = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 25)
    out = []
    for c in cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]:
        (x, y), rad = cv2.minEnclosingCircle(c)
        if not (0.3 * r <= rad <= 1.3 * r + 2) or rad < 3:
            continue
        if math.hypot(x + x0 - cx, y + y0 - cy) > max(3 * k + 1, 0.1 * r):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        out.append((float(rad), float(cv2.contourArea(c)) / max(rw * rh, 1e-6)))
    return sorted(out, reverse=True)


def marker_check(gray, cx, cy, r, k=1.0):
    """(roundness, reason): roundness is 1 - |fill - pi/4| of the largest elliptical ring (1.0 = a perfect
    ellipse, 0 if none); reason is None for a plausible Niryo marker, else why it was refused."""
    rings = marker_rings(gray, cx, cy, r, k)
    lo, hi = MARKER_FILL_RANGE
    round_rings = [(rad, f) for rad, f in rings if lo <= f <= hi]
    if len(round_rings) < MARKER_MIN_RINGS:
        return 0.0, f"{len(round_rings)} round rings"
    rad, f = round_rings[0]
    if rad < MARKER_MIN_OUTER * r:
        # e.g. a letter O on a keycap: round, but small inside a square outline
        return 0.0, f"round rings only in the middle ({rad / r:.0%} of the radius)"
    return 1.0 - abs(f - math.pi / 4), None


def _pts(ms):
    return [np.array(m.center_f() if hasattr(m, "center_f") else m.get_center(), float) for m in ms]


def workspace_geometry(ordered, ratio=1.0):
    """{"keystone", "aspect_err", "radius_ratio", "side_px", "convex"} for 4 ordered markers."""
    p = _pts(ordered)
    side = [float(np.linalg.norm(p[i] - p[(i + 1) % 4])) for i in range(4)]
    a = abs(side[0] - side[2]) / max(side[0], side[2], 1e-6)
    b = abs(side[1] - side[3]) / max(side[1], side[3], 1e-6)
    w, h = (side[0] + side[2]) / 2, (side[1] + side[3]) / 2
    def _cross(u, v):
        return float(u[0] * v[1] - u[1] * v[0])
    cross = [_cross(p[(i + 1) % 4] - p[i], p[(i + 2) % 4] - p[(i + 1) % 4]) for i in range(4)]
    radii = [max(1.0, float(m.get_radius())) for m in ordered]
    return {"keystone": max(a, b), "aspect_err": abs((w / max(h, 1e-6)) / ratio - 1.0),
            "radius_ratio": max(radii) / min(radii), "side_px": (w + h) / 2,
            "convex": all(c > 0 for c in cross) or all(c < 0 for c in cross)}


def corners_plausible(pts, ratio=1.0, max_keystone=WS_MAX_KEYSTONE):
    """True if 4 saved corner centres [[x, y], ...] pass the same geometry checks as a fresh detection.

    Used on saved corners before they are trusted (a file written before 8 Dec 2026 may hold corners
    that included a keyboard key)."""
    if pts is None or len(pts) != 4:
        return False
    g = workspace_geometry([FullResMarker(x, y, 20, None) for x, y in pts], ratio)
    return g["convex"] and g["keystone"] <= max_keystone and g["aspect_err"] <= WS_MAX_ASPECT_ERR


def select_workspace(cands, ratio=1.0, prior=None, require_ids=True, max_keystone=WS_MAX_KEYSTONE):
    """The best 4 of the validated candidates as a workspace, in pyniryo's corner order, or (None, reason).

    prior: the last good 4 corner centres [[x, y], ...] (same order). With a prior, a set whose corners
    moved more than WS_MAX_PRIOR_SHIFT of the side is refused; the camera is fixed, so a jump means a
    wrong marker (the caller drops the prior once the camera is known to have moved)."""
    import itertools
    if len(cands) < 4:
        return None, f"{len(cands)} valid markers"
    pool = sorted(cands, key=lambda m: -getattr(m, "roundness", 1.0))[:MAX_SELECT_CANDIDATES]
    best, best_score, why = None, None, "no plausible set of 4"
    for combo in itertools.combinations(pool, 4):
        ordered = sort_markers_detection(list(combo))
        if require_ids and not markers_id_ordered(ordered):
            why = "no set with one odd marker"
            continue
        g = workspace_geometry(ordered, ratio)
        if not g["convex"] or g["keystone"] > max_keystone or g["aspect_err"] > WS_MAX_ASPECT_ERR \
                or g["radius_ratio"] > MARKER_MAX_RADIUS_RATIO:
            why = (f"geometry implausible (keystone {g['keystone']:.0%}, aspect {g['aspect_err']:.0%}, "
                   f"radii x{g['radius_ratio']:.1f})")
            continue
        score = g["keystone"] + g["aspect_err"] + 0.1 * (g["radius_ratio"] - 1.0)
        if prior is not None:
            shift = max(float(np.linalg.norm(a - np.asarray(b, float))) for a, b in zip(_pts(ordered), prior))
            if shift > WS_MAX_PRIOR_SHIFT * g["side_px"]:
                why = f"corners moved {shift:.0f} px from the last good ones"
                continue
            score += shift / g["side_px"]
        if best_score is None or score < best_score:
            best, best_score = ordered, score
    return (best, None) if best is not None else (None, why)


def find_workspace_any_scale(img, ratio=1.0, require_ids=True, base_width=1920, prior=None,
                             max_keystone=WS_MAX_KEYSTONE, info=None):
    """find_workspace() for a camera of any resolution or distance (used for the second camera).

    Tries scales from base_width/width upwards and downwards until pyniryo's finder sees 4 valid
    markers forming a plausible workspace (with an id-based corner order if require_ids). Returns
    (ordered, candidates, scale): ordered holds FullResMarker objects in full-resolution pixels (or None),
    candidates are the marker-like blobs at the scale that was used (scaled back up, for drawing; each has
    .rejected = None or the reason it was refused), scale is the factor the image was shrunk by.
    prior: last good corners (see select_workspace). info: optional dict, gets "reason" on failure.
    """
    h, w = img.shape[:2]
    first = min(1.0, base_width / float(w))
    scales = [first] + [s for s in (1.0, 0.75, 0.5, 1 / 3, 0.25) if abs(s - first) > 0.05 and s * w >= 480]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    last_cands, last_scale, reason = [], first, "no marker-like blobs"
    for s in scales:
        small = gray if s >= 0.999 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        thresh = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 25)
        raw = find_markers_from_img_thresh(thresh) or []
        if not raw:
            continue
        k = 1.0 / s
        cands = []
        for c in raw:
            fm = FullResMarker(c.cx * k, c.cy * k, c.radius * k, getattr(c, "identifiant", None))
            fm.roundness, fm.rejected = marker_check(gray, fm.cx_f, fm.cy_f, fm.radius, k)
            fm.src = c
            cands.append(fm)
        last_cands, last_scale = cands, s
        good = [c for c in cands if c.rejected is None]
        ordered, reason = select_workspace(good, ratio, prior, require_ids, max_keystone)
        if ordered is None:
            continue
        chosen = {id(m) for m in ordered}
        for c in good:
            if id(c) not in chosen:
                c.rejected = "not part of the workspace"
        return [_refine_marker(gray, m.src, k) for m in ordered], cands, s
    if info is not None:
        info["reason"] = reason
    return None, last_cands, last_scale


def workspace_size_px(ratio, short_px):
    """(width, height) of a workspace crop with short_px on its short side (pyniryo's convention)."""
    if ratio >= 1.0:
        return int(round(ratio * short_px)), int(short_px)
    return int(short_px), int(round(short_px / ratio))


def warp_workspace_px(img, ordered, ratio=1.0, short_px=200):
    """Like warp_workspace(), but with any crop size and sub-pixel marker centres.

    Returns (crop, H) where H maps full-image pixels to crop pixels, or (None, None).
    With short_px=200 and integer centres this gives the same crop as pyniryo's extract_sub_img.
    """
    if not ordered or len(ordered) != 4:
        return None, None
    tw, th = workspace_size_px(ratio, short_px)
    src = np.array([m.center_f() if hasattr(m, "center_f") else m.get_center() for m in ordered], np.float32)
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (tw, th), flags=cv2.INTER_LINEAR), H


def marker_quad_px_per_mm(ordered, ws_short_mm, ratio=1.0):
    """Average source-image pixels per mm over the workspace (from the marker quadrilateral)."""
    if not ordered or not ws_short_mm:
        return None
    pts = np.array([m.center_f() if hasattr(m, "center_f") else m.get_center() for m in ordered], np.float32)
    area_px = abs(float(cv2.contourArea(pts)))
    long_mm = ws_short_mm * (ratio if ratio >= 1.0 else 1.0 / ratio)
    return math.sqrt(area_px / (ws_short_mm * long_mm)) if area_px > 0 else None


def keystone(ordered):
    """How far the marker quadrilateral is from a parallelogram, as a fraction (0 = square-on view).

    A tilted camera sees the top of each piece shifted sideways (piece height x tan(tilt)), which
    the marker homography cannot remove, so this is shown as a positioning aid."""
    if not ordered or len(ordered) != 4:
        return None
    p = [np.array(m.center_f() if hasattr(m, "center_f") else m.get_center(), float) for m in ordered]
    side = [np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]
    a = abs(side[0] - side[2]) / max(side[0], side[2], 1e-6)
    b = abs(side[1] - side[3]) / max(side[1], side[3], 1e-6)
    return max(a, b)


# ---------------------------------------------------------------- colour and shape

def hsv_mask(img, hsv_min, hsv_max, invert_hue=False, morph=5):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo = [int(v) for v in hsv_min]
    hi = [int(v) for v in hsv_max]
    if not invert_hue:
        mask = cv2.inRange(hsv, tuple(lo), tuple(hi))
    else:
        h_a, h_b = sorted([lo[0], hi[0]])
        mask = cv2.bitwise_or(cv2.inRange(hsv, (0, lo[1], lo[2]), (h_a, hi[1], hi[2])),
                              cv2.inRange(hsv, (h_b, lo[1], lo[2]), (179, hi[1], hi[2])))
    k = int(morph)
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def classify(contour):
    """Old corner-counting classifier (polygon approximation at 4 % of the perimeter).

    Kept for comparison only: a square seen with its side face often has 5-6 corners and comes
    out as OTHER(5). classify_shape() is used for detection.
    """
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    n = len(cv2.approxPolyDP(contour, 0.04 * peri, True))
    circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0
    if n == 4:
        return "SQUARE", circ
    if n == 3:
        return "TRIANGLE", circ
    if circ > 0.75:
        return "CIRCLE", circ
    return f"OTHER({n})", circ


def shape_features(contour):
    """Geometry of one blob, in crop pixels. See SHAPE_THRESHOLDS for what each feature means."""
    area = float(cv2.contourArea(contour))
    peri = float(cv2.arcLength(contour, True))
    (cx_box, cy_box), (rw, rh), ang = cv2.minAreaRect(contour)
    (_, _), r = cv2.minEnclosingCircle(contour)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    return {
        "area_px": area, "w_px": float(rw), "h_px": float(rh), "angle_deg": float(ang),
        "circularity": 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0,
        "extent": area / max(rw * rh, 1e-6),
        "circle_fill": area / max(math.pi * r * r, 1e-6),
        "solidity": area / max(hull_area, 1e-6),
        "aspect": max(rw, rh) / max(min(rw, rh), 1e-6),
        "corners": len(cv2.approxPolyDP(contour, 0.04 * peri, True)) if peri > 0 else 0,
    }


def classify_shape(f, thresholds=SHAPE_THRESHOLDS):
    """(shape, votes) from shape_features(): majority vote of three square-vs-circle features.

    Returns ("CIRCLE" or "SQUARE", number of features that agree out of 3), or ("OTHER", 0) if
    the blob is not one convex, roughly square-proportioned piece (merged pieces, slivers).
    """
    if f["solidity"] < MIN_SOLIDITY or f["aspect"] > MAX_ASPECT:
        return "OTHER", 0
    circle_votes = (int(f["extent"] < thresholds["extent"])
                    + int(f["circle_fill"] >= thresholds["circle_fill"])
                    + int(f["circularity"] >= thresholds["circularity"]))
    return ("CIRCLE", circle_votes) if circle_votes >= 2 else ("SQUARE", 3 - circle_votes)


def split_touching(blob_mask, expected_area_px=None):
    """Split a blob of touching same-colour pieces with a distance-transform watershed.

    Only tried when the blob is clearly not one piece: too big for one piece (when the expected
    area is known), not convex, or too elongated. Returns a list of contours (just the original
    if it cannot be split).
    """
    contours = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    f = shape_features(c)
    too_big = expected_area_px is not None and f["area_px"] > 1.6 * expected_area_px
    if not too_big and f["solidity"] >= MIN_SOLIDITY and f["aspect"] <= MAX_ASPECT:
        return [c]
    dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
    # Seeds = the cores of each piece. Raise the level until the cores separate (touching pieces
    # have one peak each, joined by a narrower neck).
    for level in (0.5, 0.6, 0.7, 0.8):
        seeds = (dist > level * dist.max()).astype(np.uint8)
        n, markers = cv2.connectedComponents(seeds)
        if n > 2:
            break
    if n <= 2:              # still one core: cannot split
        return [c]
    markers = markers + 1
    markers[(blob_mask > 0) & (seeds == 0)] = 0      # unknown: let the watershed decide
    cv2.watershed(cv2.cvtColor(blob_mask, cv2.COLOR_GRAY2BGR), markers)
    parts = []
    for label in range(2, n + 1):
        part = ((markers == label) & (blob_mask > 0)).astype(np.uint8) * 255
        pcs = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if pcs:
            parts.append(max(pcs, key=cv2.contourArea))
    return parts or [c]


def detect_objects(crop, hsv_table, mm_per_px=None, expected_mm=None, tolerance=0.20, shape="ANY",
                   morph=5, min_area_px=150, ignore_corners=True, split=True, max_per_colour=10, repair=False):
    """Every coloured piece on the workspace crop, one HSV mask per colour.

    hsv_table:   {"RED": (hsv_min, hsv_max, invert_hue), ...}; masks are separate, so pieces of
                 different colours stay separate objects even when they touch.
    mm_per_px:   crop scale. If given, the size filter checks width and height against
                 expected_mm(colour, shape) +/- tolerance and min_area_px is replaced by a quarter
                 of a piece's area. If None, only aspect and solidity are checked ('size unchecked').
    expected_mm: function (colour, shape) -> expected size in mm (default 38.5 for both shapes).
    shape:       "ANY", "SQUARE" or "CIRCLE": others are kept but marked rejected.
    repair:      try to recover pieces the strict mask cut up (repair_rejected); needs mm_per_px.

    Returns (masks, detections). Detections include rejected blobs (ok False) with the reason,
    so a miss can be split into colour, shape and size failures. Accepted ones come first, then
    largest first; ids number the accepted ones 1, 2, 3...
    """
    expected_mm = expected_mm or (lambda colour, shp: 38.5)
    shape = (shape or "ANY").upper()
    h, w = crop.shape[:2]
    piece_px = (38.5 / mm_per_px) if mm_per_px else None
    exp_area = piece_px * piece_px if piece_px else None
    min_area = 0.25 * exp_area if exp_area else float(min_area_px)
    masks, dets = {}, []
    for colour, (lo, hi, inv) in hsv_table.items():
        mask = hsv_mask(crop, lo, hi, inv, morph)
        masks[colour] = mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        order = sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
        for i in order[:max_per_colour]:
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                break
            blob = (labels == i).astype(np.uint8) * 255
            parts = split_touching(blob, exp_area) if split else \
                cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2][:1]
            for c in parts:
                d = _describe(c, colour, w, h, len(parts) > 1)
                if d is None or d["area_px"] < min_area:
                    continue
                if ignore_corners and min(d["x_rel"], 1 - d["x_rel"]) < CORNER_MARGIN \
                        and min(d["y_rel"], 1 - d["y_rel"]) < CORNER_MARGIN:
                    continue    # the marker rings sit in the crop corners and pass dark blue
                d["ok"], d["reason"] = _judge(d, shape, mm_per_px, expected_mm, tolerance)
                dets.append(d)
    if repair and mm_per_px:
        dets = repair_rejected(crop, masks, dets, hsv_table, mm_per_px, expected_mm, tolerance, shape, morph)
    dets.sort(key=lambda d: (not d["ok"], -d["area_px"]))
    k = 0
    for d in dets:
        if d["ok"]:
            k += 1
            d["id"] = k
        else:
            d["id"] = None
    return masks, dets


# ---------------------------------------------------------------- repair of cut-up pieces
#
# Added 1 Dec 2026. In clean light the wrist camera sees the blue square's top face at a median
# saturation of ~104 against BLUE's minimum of 100, so about half the face drops out of the mask and
# the rest is rejected as 'not one piece' (snap_20261201_150235; the 4 BLUE_SQUARE misses in
# configs/piece_sizes.json). Lowering the global minimum does not work: with a colour cast the mat
# reaches the same saturation (green leaks into the mat, sizes grow 1-3 mm).
#
# Instead, only a blob the strict mask REJECTS ('not one piece' or wrong size) is retried:
#   * seed = the whole strict-mask component under it (before the watershed split)
#   * the background is measured in a ring 0.8-1.3 piece widths out from the seed's edge (clear of
#     the piece itself, other pieces excluded); grow threshold = max(REPAIR_S_FLOOR,
#     95th percentile of the ring's saturation + REPAIR_S_MARGIN), and never at or above the strict
#     minimum (then the mat is too saturated to tell apart and nothing is grown)
#   * the seed grows only into same-hue pixels above that threshold, within 0.75 piece widths of
#     the seed, and not into another piece
#   * the result must pass the usual shape and size checks and be at most 1.6 x a piece's area
# Accepted pieces are never touched, so a scene the strict mask already gets right is unchanged.
# Repaired detections say so in their reason ('(repaired: ...)') and carry d["repair"].

REPAIR_S_FLOOR = 50
REPAIR_S_MARGIN = 15
REPAIR_RING = (0.8, 1.3)     # background ring, in piece widths from the seed's edge
REPAIR_REACH = 0.75          # how far the seed may grow, in piece widths
REPAIR_MAX_AREA = 1.6        # x a piece's area


def _hue_in(h, lo, hi, invert):
    return ((h <= lo) | (h >= hi)) if invert else ((h >= lo) & (h <= hi))


def piece_mask_all_colours(crop, morph=5):
    """Every pixel any colour's strict mask (HSV_TUNED) calls a piece: excluded from repair backgrounds,
    whatever colour the current target is."""
    m = np.zeros(crop.shape[:2], bool)
    for lo, hi, inv in HSV_TUNED.values():
        m |= hsv_mask(crop, lo, hi, inv, morph) > 0
    return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def repair_blob(crop, seed_contour, hsv_range, mm_per_px, exclude=(), morph=5, exclude_mask=None):
    """Grow one strict-mask blob into the low-saturation part of its piece. Returns (contour, info);
    contour is None if nothing could be grown (info["why"] says why).

    The background is the ring's pixels IN THIS COLOUR'S HUE BAND (other pieces excluded): the
    question is whether the mat, at this hue, ever gets as saturated as the pixels being added. If
    the ring has almost no pixels of this hue, the mat cannot leak into the mask, and the floor is used."""
    lo, hi, inv = hsv_range
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, Vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = _hue_in(H, lo[0], hi[0], inv) & (Vv >= lo[2]) & (Vv <= hi[2])
    piece = 38.5 / mm_per_px
    seed = np.zeros(S.shape, np.uint8)
    cv2.drawContours(seed, [seed_contour], -1, 1, -1)
    dist = cv2.distanceTransform((1 - seed).astype(np.uint8), cv2.DIST_L2, 5)
    excl = np.zeros(S.shape, bool) if exclude_mask is None else exclude_mask & (seed == 0)
    for oc in exclude:
        m = np.zeros(S.shape, np.uint8)
        cv2.drawContours(m, [oc], -1, 1, -1)
        excl |= cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
    ring = (dist >= REPAIR_RING[0] * piece) & (dist <= REPAIR_RING[1] * piece) & ~excl
    if ring.sum() < 50:
        return None, {"why": "no background around it"}
    bg = S[ring & hue]
    thr = max(REPAIR_S_FLOOR, float(np.percentile(bg, 95)) + REPAIR_S_MARGIN if bg.size >= 30 else 0.0)
    if thr >= lo[1]:
        return None, {"why": f"background too saturated (grow threshold {thr:.0f})", "thr": round(thr)}
    allowed = ((hue & (S >= thr) & (dist <= REPAIR_REACH * piece) & ~excl) | (seed > 0)).astype(np.uint8)
    grown, kernel = seed, np.ones((3, 3), np.uint8)
    for _ in range(int(np.ceil(REPAIR_REACH * piece))):
        nxt = cv2.dilate(grown, kernel) & allowed
        if np.array_equal(nxt, grown):
            break
        grown = nxt
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, morph | 1),) * 2)
    grown = cv2.morphologyEx(grown * 255, cv2.MORPH_CLOSE, k)
    grown = cv2.morphologyEx(grown, cv2.MORPH_OPEN, k)
    cs = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not cs:
        return None, {"why": "nothing left", "thr": round(thr)}
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) > REPAIR_MAX_AREA * piece * piece:
        return None, {"why": "grew too large", "thr": round(thr)}
    return c, {"thr": round(thr), "added_px": int(cv2.contourArea(c) - cv2.contourArea(seed_contour))}


def repair_rejected(crop, masks, dets, hsv_table, mm_per_px, expected_mm, tolerance, shape, morph=5):
    """detect_objects() helper: retry rejected blobs with repair_blob(). Returns the new detection list."""
    h, w = crop.shape[:2]
    out, done = list(dets), set()
    all_pieces = None
    for d in dets:
        if d["ok"] or not (d["reason"].startswith("not one piece") or d["reason"].startswith("size")):
            continue
        n, lab = cv2.connectedComponents(masks[d["color"]])
        inside = np.zeros(lab.shape, np.uint8)
        cv2.drawContours(inside, [d["contour"]], -1, 1, -1)
        ids = np.unique(lab[(inside > 0) & (lab > 0)])
        if len(ids) != 1 or (d["color"], int(ids[0])) in done:
            continue
        cid = int(ids[0])
        done.add((d["color"], cid))
        comp = (lab == cid).astype(np.uint8)
        seed_c = max(cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2], key=cv2.contourArea)

        def in_comp(o):
            x, y = (int(min(max(round(v), 0), lim - 1)) for v, lim in zip(o["centre_px"], (w, h)))
            return o["color"] == d["color"] and lab[y, x] == cid
        parts = [o for o in dets if in_comp(o)]
        if not parts or any(o["ok"] for o in parts):
            continue                      # part of it is already an accepted piece: leave it alone
        others = [o["contour"] for o in dets if o not in parts]
        if all_pieces is None:
            all_pieces = piece_mask_all_colours(crop, morph)
        c, info = repair_blob(crop, seed_c, hsv_table[d["color"]], mm_per_px, others, morph,
                              exclude_mask=all_pieces & ~(cv2.dilate(comp, np.ones((5, 5), np.uint8)) > 0))
        if c is None:
            for o in parts:
                o["repair"] = info
            continue
        nd = _describe(c, d["color"], w, h, False)
        if nd is None:
            continue
        nd["ok"], nd["reason"] = _judge(nd, shape, mm_per_px, expected_mm, tolerance)
        nd["repair"] = info
        if nd["ok"]:
            nd["reason"] += f" (repaired: {d['reason'].split(' (')[0]})"
            out = [o for o in out if o not in parts] + [nd]
        else:
            for o in parts:
                o["repair"] = dict(info, why=f"grown blob rejected: {nd['reason']}")
    return out


def _describe(c, colour, w, h, was_split):
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    d = shape_features(c)
    d["shape"], d["votes"] = classify_shape(d)
    # The marker centres are warped to crop pixels 0 and w-1 (h-1), so a position between the markers is
    # cx / (w - 1). pyniryo divides by w, which under-reads by up to one crop pixel at the far edge
    # (0.84 mm on the wrist crop, 0.42 mm on the Bolt's). Changed 1 Dec 2026 (perception engine).
    d.update(color=colour, x_rel=cx / max(w - 1, 1), y_rel=cy / max(h - 1, 1), split=was_split, contour=c,
             centre_px=(cx, cy))
    return d


def _judge(d, shape, mm_per_px, expected_mm, tolerance):
    """(ok, reason) for one described blob."""
    size = f"{d['w_px']:.0f}x{d['h_px']:.0f} px"
    if mm_per_px:
        d["w_mm"], d["h_mm"] = d["w_px"] * mm_per_px, d["h_px"] * mm_per_px
        size = f"{d['w_mm']:.1f}x{d['h_mm']:.1f} mm"
    if d["shape"] == "OTHER":
        why = "not one piece" if d["solidity"] < MIN_SOLIDITY else "too elongated"
        return False, f"{why} ({size}, solidity {d['solidity']:.2f}, aspect {d['aspect']:.2f})"
    if shape != "ANY" and d["shape"] != shape:
        return False, f"shape {d['shape']} ({size})"
    if mm_per_px:
        target = expected_mm(d["color"], d["shape"])
        lo, hi = target * (1 - tolerance), target * (1 + tolerance)
        if not (lo <= d["w_mm"] <= hi and lo <= d["h_mm"] <= hi):
            return False, f"size {size} (expected {lo:.1f}-{hi:.1f})"
        return True, size
    return True, f"{size}, size unchecked"


def combined_mask_bgr(masks):
    """Colour-coded view of several masks (each pixel drawn in its detection colour)."""
    any_mask = next(iter(masks.values()), None)
    if any_mask is None:
        return None
    out = np.zeros(any_mask.shape + (3,), np.uint8)
    for colour, m in masks.items():
        out[m > 0] = DRAW_BGR.get(colour, (255, 255, 255))
    return out


def detect_local(crop, s, max_objects=10):
    """Single-threshold detection with the settings dict s (kept for older callers).

    Uses the threshold in s (hsv_min, hsv_max, invert_hue, morph, min_area, ignore_corners)
    and the new shape classifier. Returns (mask, accepted detections).
    """
    table = {s.get("color", "CUSTOM"): (s["hsv_min"], s["hsv_max"], s["invert_hue"])}
    masks, dets = detect_objects(crop, table, morph=s["morph"], min_area_px=s["min_area"],
                                 ignore_corners=s.get("ignore_corners", True), max_per_colour=max_objects)
    return next(iter(masks.values())), [d for d in dets if d["ok"]]


def light_stats(img):
    """Light on the mat, for the lighting columns of results.csv (7 Dec 2026).

    brightness  mean grey level, 0-255
    cast        green cast index G / ((R + B) / 2), as image_stats' green_cast (1.0 = neutral)
    clipped_pct share of pixels with any channel >= 250 (washing out, as near m3 on 18 Nov), in %
    """
    if img is None or getattr(img, "size", 0) == 0:
        return None
    b, g, r = (float(v) for v in img.reshape(-1, 3).mean(axis=0))
    return {"brightness": round(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()), 1),
            "cast": round(g / max((r + b) / 2.0, 1e-6), 3),
            "clipped_pct": round(100.0 * float((img.max(axis=2) >= 250).mean()), 2)}


def image_stats(img, bins=64):
    """Brightness, channel means, green cast index and a normalised RGB histogram."""
    hist = [cv2.calcHist([img], [c], None, [bins], [0, 256]).ravel() for c in (2, 1, 0)]
    peak = max(float(x.max()) for x in hist) or 1.0
    b, g, r = (float(v) for v in img.reshape(-1, 3).mean(axis=0))
    return {
        "brightness": float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()),
        "mean_rgb": [r, g, b],
        "green_cast": g / max((r + b) / 2.0, 1e-6),
        "hist": [[round(float(v) / peak, 4) for v in x] for x in hist],
    }
