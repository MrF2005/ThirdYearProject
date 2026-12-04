"""PERCEPTION ENGINE layer: camera-measured map from mat positions to arm coordinates (4 Dec 2026).

Why: the hand-touched workspace calibration (tip on the 4 markers) puts the corners in the arm's own
coordinates, but by hand technique, a tip that sits ~1.5 mm off the wrist axis, and the robot storing
the workspace as a rectangle (the arm's corners form a trapezoid: near-base side ~161 mm, far ~167 mm
on 4 Dec, while the mat is 170 x 170). Instead, scripts/camera_calibrate.py has the arm hold a circle
just above the mat at a grid of points and the overhead Bolt measures where it is. That gives pairs
(mat-relative position seen by the camera, arm pose that put the circle there), and a smooth map
between them that includes the gripper's real grip point, the arm's distortion and the trapezoid.

Positions are mat-relative (x_rel, y_rel from the markers, as every detection already is), so the map
does not depend on where the Bolt is, and it applies to wrist-camera detections too. It is only valid
while neither the mat nor the robot base moves.

    fit = fit_held_circle(crop, hsv_range, radius_px)     # the held circle, partly hidden by the gripper
    m = fit_map(rel_points, arm_points_mm)                # quadratic in (x_rel, y_rel)
    x_mm, y_mm = apply_map(m, x_rel, y_rel)
"""
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from perception_engine import vision

MAP_FILE = Path("configs/camera_map.json")


# ------------------------------------------------------------------ the held circle

def mat_like(crop):
    """Mask of white mat pixels (low saturation, bright)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] < 70) & (hsv[..., 2] > 110)).astype(np.uint8) * 255


def fit_held_circle(crop, hsv_range, radius_px, seed=None, ring_px=3, max_iter=6):
    """Centre of a circle of known radius that the gripper partly hides.

    Only the circle's edge against the white mat is used (edges against the gripper or its shadow are
    not the circle's outline). The centre is fitted with the radius fixed, so two arcs either side of
    the fingers are enough. Returns {"ok", "cx", "cy", "n", "rms_px", "coverage_deg", "radius_free_px",
    "note"}; cx/cy in crop pixels.
    """
    out = {"ok": False, "cx": None, "cy": None, "n": 0, "rms_px": None, "coverage_deg": 0.0,
           "radius_free_px": None, "note": ""}
    if crop is None:
        out["note"] = "no crop"
        return out
    lo, hi, inv = hsv_range
    mask = vision.hsv_mask(crop, lo, hi, inv, morph=3)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        out["note"] = "no pixels of the circle's colour"
        return out
    # the fingers can cut the circle into two or more pieces: take every piece of the circle's colour
    # within 1.6 radii of the expected position (the seed, else the largest piece)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.02 * math.pi * radius_px ** 2]
    if not big:
        out["note"] = "no pixels of the circle's colour"
        return out
    if seed is None:
        k0 = max(big, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        seed = cents[k0]
    parts = [i for i in big if math.dist(cents[i], seed) < 1.6 * radius_px]
    if not parts:
        out["note"] = "nothing of the circle's colour near the expected position"
        return out
    blob = np.isin(lab, parts).astype(np.uint8) * 255
    area = int(sum(stats[i, cv2.CC_STAT_AREA] for i in parts))
    if area < 0.15 * math.pi * radius_px ** 2:
        out["note"] = f"circle mostly hidden ({area} px)"
        return out
    k = None
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    ring = cv2.subtract(cv2.dilate(blob, kern), blob)
    good_ring = cv2.bitwise_and(ring, mat_like(crop))
    edge = cv2.subtract(blob, cv2.erode(blob, np.ones((3, 3), np.uint8)))
    edge_ok = cv2.bitwise_and(edge, cv2.dilate(good_ring, kern))
    ys, xs = np.nonzero(edge_ok)
    if len(xs) < 20:
        out["note"] = f"too little edge against the mat ({len(xs)} px)"
        return out
    pts = np.column_stack([xs, ys]).astype(float)
    m_ = cv2.moments(blob, binaryImage=True)
    c = np.array([m_["m10"] / m_["m00"], m_["m01"] / m_["m00"]], float)
    keep = np.ones(len(pts), bool)
    for _ in range(max_iter):
        p = pts[keep]
        for _gn in range(10):                       # Gauss-Newton, radius fixed
            d = p - c
            r = np.hypot(d[:, 0], d[:, 1]) + 1e-9
            res = r - radius_px
            J = -d / r[:, None]
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
            c = c + step
            if np.hypot(*step) < 1e-3:
                break
        d = pts - c
        res_all = np.hypot(d[:, 0], d[:, 1]) - radius_px
        new_keep = np.abs(res_all) < max(2.0, 2.5 * np.std(res_all[keep]))
        if new_keep.sum() < 20 or (new_keep == keep).all():
            keep = new_keep if new_keep.sum() >= 20 else keep
            break
        keep = new_keep
    p = pts[keep]
    d = p - c
    res = np.hypot(d[:, 0], d[:, 1]) - radius_px
    ang = np.sort(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360)
    gaps = np.diff(np.concatenate([ang, ang[:1] + 360]))
    coverage = 360.0 - gaps.max() if len(gaps) else 0.0
    # free-radius fit (algebraic) as a check that the colour edge is the circle's
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    sol, *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
    r_free = math.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0))
    out.update(cx=float(c[0]), cy=float(c[1]), n=int(keep.sum()), rms_px=float(np.sqrt(np.mean(res ** 2))),
               coverage_deg=float(coverage), radius_free_px=float(r_free))
    if coverage < 100:
        out["note"] = f"edge covers only {coverage:.0f} deg of the circle"
    elif out["rms_px"] > 2.0:
        out["note"] = f"edge does not fit a {radius_px:.0f} px circle well (rms {out['rms_px']:.1f} px)"
    else:
        out["ok"] = True
    return out


def rel_from_px(cx, cy, crop_shape):
    """Crop pixel -> mat-relative position, same convention as vision._describe (x / (w - 1))."""
    h, w = crop_shape[:2]
    return cx / max(w - 1, 1), cy / max(h - 1, 1)


# ------------------------------------------------------------------ the map

def _basis(u, v, order=2):
    u, v = np.asarray(u, float), np.asarray(v, float)
    cols = [np.ones_like(u), u, v]
    if order >= 2:
        cols += [u * u, u * v, v * v]
    return np.column_stack(cols)


def fit_map(rel, arm_mm, order=2):
    """Least-squares (x_rel, y_rel) -> (X, Y) mm, quadratic by default. With leave-one-out errors."""
    rel, arm = np.asarray(rel, float), np.asarray(arm_mm, float)
    B = _basis(rel[:, 0], rel[:, 1], order)
    cx, *_ = np.linalg.lstsq(B, arm[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(B, arm[:, 1], rcond=None)
    res = np.hypot(B @ cx - arm[:, 0], B @ cy - arm[:, 1])
    loo = []
    for i in range(len(rel)):
        k = np.arange(len(rel)) != i
        ax, *_ = np.linalg.lstsq(B[k], arm[k, 0], rcond=None)
        ay, *_ = np.linalg.lstsq(B[k], arm[k, 1], rcond=None)
        loo.append(float(np.hypot(B[i] @ ax - arm[i, 0], B[i] @ ay - arm[i, 1])))
    return {"order": order, "cx": cx.tolist(), "cy": cy.tolist(),
            "rms_mm": float(np.sqrt(np.mean(res ** 2))), "max_mm": float(res.max()),
            "loo_rms_mm": float(np.sqrt(np.mean(np.square(loo)))), "loo_max_mm": float(max(loo)),
            "residuals_mm": [round(float(r), 3) for r in res]}


def apply_map(m, x_rel, y_rel):
    b = _basis([x_rel], [y_rel], m.get("order", 2))[0]
    return float(b @ np.asarray(m["cx"])), float(b @ np.asarray(m["cy"]))


def corners(m):
    """Where the map puts the 4 marker centres (rel (0,0), (1,0), (1,1), (0,1)), mm."""
    return [list(apply_map(m, u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]


def side_lengths(pts):
    return [math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]


# ------------------------------------------------------------------ file

_cache = {"mtime": None, "data": None}


def load_map(path=None):
    """The saved map (dict) or None; re-read when the file changes."""
    path = Path(path or MAP_FILE)
    try:
        mt = path.stat().st_mtime
    except OSError:
        return None
    if _cache["mtime"] != mt:
        try:
            _cache["data"], _cache["mtime"] = json.loads(path.read_text()), mt
        except (OSError, ValueError):
            return None
    return _cache["data"]


def save_map(data, path=None):
    path = Path(path or MAP_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(data, saved=datetime.now().isoformat(timespec="seconds"))
    path.write_text(json.dumps(data, indent=2))
    return path
