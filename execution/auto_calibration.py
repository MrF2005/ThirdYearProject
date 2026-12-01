"""EXECUTION layer, calibration side: the maths of the camera-based ('place and observe') workspace
calibration. No robot or camera calls here, so it can be tested on its own.

Added 1 Dec 2026. The hand-guided calibration (execution/calibration.py) touches the four markers
with the calibration tip; a touch a few mm off a marker centre bends the whole mapping from
workspace position to robot position (1 Dec: picks fine near m1, off by several mm near m3/m4).
Instead (scripts/auto_calibrate.py):

  1. the arm PLACES a piece at commanded robot positions on a grid over the mat
  2. after each placement both cameras measure where it landed, in workspace-relative
     coordinates (x_rel, y_rel: 0-1 between the markers, the frame detection already uses)
  3. every frame of every camera is a vote; votes are cleaned per camera (median, outliers
     out), then the cameras must agree (vote_camera, consensus)
  4. a robust affine fit (RANSAC over the points, then least squares on the inliers) maps
     (x_rel, y_rel) -> robot (x, y): exactly the job of the workspace calibration
  5. the four marker corners (0,0) (1,0) (1,1) (0,1) through that fit become the new workspace

Why affine: the markers sit at the corners of a rectangle on a flat mat, and x_rel / y_rel come
from a perspective warp that sends the marker centres to the crop corners, so physical mat
position -> (x_rel, y_rel) is affine; the robot frame is a rigid move of the mat plane.
Because the points are measured with the gripper itself (where it actually releases the piece),
any constant offset of the gripper is calibrated in as well.

Accuracy is reported three ways: residuals of the points used (mm), leave-one-out errors (fit
without a point, predict it: what to expect at positions that were not measured), and the old
calibration's error at each point (how far off the hand calibration was).
"""
import itertools
import math

import numpy as np


# ---------------------------------------------------------------- votes from the cameras

def vote_camera(rels, n_frames, mm_scale, max_spread_mm=1.5, min_seen_frac=0.6, score=None):
    """Combine one camera's per-frame positions of the piece into one estimate.

    rels: [(x_rel, y_rel), ...] for the frames the piece was found in; n_frames: frames looked at;
    mm_scale: (mm per unit x_rel, mm per unit y_rel), only used for thresholds and reporting.
    Frames further than max(3 x MAD, 0.75 mm) from the median are outvoted.
    """
    out = {"n_frames": int(n_frames), "seen": len(rels), "votes": 0, "valid": False, "score": score}
    if not rels:
        out["why"] = "not seen"
        return out
    a = np.array(rels, float)
    k = np.array(mm_scale, float)
    med = np.median(a, axis=0)
    dist = np.linalg.norm((a - med) * k, axis=1)
    mad = float(np.median(dist))
    keep = dist <= max(3.0 * mad, 0.75)
    kept = a[keep]
    est = kept.mean(axis=0)
    spread = float(np.sqrt(np.mean(np.sum(((kept - est) * k) ** 2, axis=1)))) if len(kept) > 1 else 0.0
    out.update(rel=[float(est[0]), float(est[1])], votes=int(keep.sum()), outvoted=int((~keep).sum()),
               spread_mm=round(spread, 3))
    frac = len(rels) / max(1, n_frames)
    if frac < min_seen_frac:
        out["why"] = f"seen in {len(rels)}/{n_frames} frames"
    elif spread > max_spread_mm:
        out["why"] = f"spread {spread:.2f} mm"
    else:
        out["valid"] = True
    return out


def consensus(cams, mm_scale, agree_mm=3.0):
    """Agree one position from the cameras' votes.

    cams: {camera: vote_camera(...)}. Accepted if every valid camera lies within agree_mm of the
    others (weighted mean, weights = accuracy score x votes), or if only one camera is valid
    ('single camera'). Two valid cameras that disagree -> rejected (re-measure or skip).
    """
    valid = {c: v for c, v in cams.items() if v.get("valid")}
    k = np.array(mm_scale, float)
    res = {"cameras": sorted(valid), "status": "rejected", "rel": None, "agree_mm": None}
    if not valid:
        res["why"] = "; ".join(f"{c}: {v.get('why', '?')}" for c, v in cams.items())
        return res
    pts = {c: np.array(v["rel"], float) for c, v in valid.items()}
    if len(pts) >= 2:
        d = max(float(np.linalg.norm((pts[a] - pts[b]) * k)) for a, b in itertools.combinations(pts, 2))
        res["agree_mm"] = round(d, 2)
        if d > agree_mm:
            res["why"] = f"cameras {d:.1f} mm apart (limit {agree_mm})"
            return res
    w = {c: max(1e-3, (v.get("score") or 50.0) / 100.0) * v["votes"] for c, v in valid.items()}
    rel = sum(pts[c] * w[c] for c in pts) / sum(w.values())
    res.update(status="accepted" if len(pts) >= 2 else "single camera", rel=[float(rel[0]), float(rel[1])],
               weights={c: round(x, 2) for c, x in w.items()})
    return res


# ---------------------------------------------------------------- the fit

def _design(rel):
    rel = np.asarray(rel, float)
    return np.column_stack([rel[:, 0], rel[:, 1], np.ones(len(rel))])


def fit_affine(rel, robot):
    """Least-squares B (3x2) with robot_xy = [x_rel, y_rel, 1] @ B."""
    B, *_ = np.linalg.lstsq(_design(rel), np.asarray(robot, float), rcond=None)
    return B


def apply(B, rel):
    return _design(np.atleast_2d(rel)) @ B


def residuals_mm(B, rel, robot):
    return np.linalg.norm(apply(B, rel) - np.asarray(robot, float), axis=1)


def ransac_affine(rel, robot, inlier_mm=2.5):
    """Robust fit: every non-degenerate triple of points proposes an affine map and votes are the
    points it explains within inlier_mm; the best proposal's inliers are refitted by least squares
    (twice, so the inlier set settles). Returns (B, inlier mask)."""
    rel, robot = np.asarray(rel, float), np.asarray(robot, float)
    n = len(rel)
    if n < 3:
        raise ValueError(f"need at least 3 accepted points, have {n}")
    best, best_key = None, None
    for tri in itertools.combinations(range(n), 3):
        A = _design(rel[list(tri)])
        if abs(np.linalg.det(A)) < 1e-6:          # collinear points
            continue
        B = np.linalg.solve(A, robot[list(tri)])
        r = residuals_mm(B, rel, robot)
        inl = r <= inlier_mm
        key = (int(inl.sum()), -float(np.sum(np.minimum(r, inlier_mm))))
        if best_key is None or key > best_key:
            best, best_key = inl, key
    if best is None or best.sum() < 3:
        raise ValueError("no three non-collinear points agree")
    inl = best
    for _ in range(2):
        B = fit_affine(rel[inl], robot[inl])
        new = residuals_mm(B, rel, robot) <= inlier_mm
        if new.sum() < 3 or np.array_equal(new, inl):
            break
        inl = new
    return fit_affine(rel[inl], robot[inl]), inl


def leave_one_out_mm(rel, robot, mask):
    """For each inlier: fit without it, predict it. NaN for outliers or if too few points remain."""
    rel, robot = np.asarray(rel, float), np.asarray(robot, float)
    idx = np.flatnonzero(mask)
    out = np.full(len(rel), np.nan)
    if len(idx) < 4:
        return out
    for i in idx:
        others = [j for j in idx if j != i]
        B = fit_affine(rel[others], robot[others])
        out[i] = residuals_mm(B, rel[i:i + 1], robot[i:i + 1])[0]
    return out


CORNERS_REL = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]     # markers 1, 2, 3, 4


# ---------------------------------------------------------------- rectangle model (what the robot stores)
#
# 1 Dec 2026, first real run: the robot turns any four workspace points into a RECTANGLE (the old
# workspace's corners meet at exactly 90 degrees), so a general affine fit with a skew cannot be
# saved (85.5 degrees fitted -> up to 11 mm between the fit and the robot's mapping). The markers
# really are on a rectangle, so the right model is: robot = t + x_rel * W * ex + y_rel * H * ey,
# with ex, ey perpendicular unit vectors (angle theta, handedness s): 5 parameters.

def _rect_B(theta, s, W, H, t):
    ex = np.array([math.cos(theta), math.sin(theta)])
    ey = s * np.array([-math.sin(theta), math.cos(theta)])
    return np.vstack([W * ex, H * ey, t])


def _rect_given_theta(rel, robot, theta, s):
    """Linear least squares for (tx, ty, W, H) at a fixed angle. Returns (B, sum of squares)."""
    u, v = rel[:, 0], rel[:, 1]
    c, sn = math.cos(theta), math.sin(theta)
    n = len(rel)
    A = np.zeros((2 * n, 4))
    A[:n, 0], A[n:, 1] = 1.0, 1.0
    A[:n, 2], A[n:, 2] = u * c, u * sn
    A[:n, 3], A[n:, 3] = -s * v * sn, s * v * c
    b = np.concatenate([robot[:, 0], robot[:, 1]])
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    B = _rect_B(theta, s, p[2], p[3], p[:2])
    return B, float(np.sum((A @ p - b) ** 2))


def fit_rectangle(rel, robot):
    """Least-squares rectangle map (see above). Returns B (3x2), usable with apply()/corners()."""
    rel, robot = np.asarray(rel, float), np.asarray(robot, float)
    A = fit_affine(rel, robot)
    s = 1.0 if (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) > 0 else -1.0
    th_x = math.atan2(A[0, 1], A[0, 0])                       # angle of the x_rel axis
    th_y = math.atan2(-s * A[1, 0], s * A[1, 1])              # same angle seen from the y_rel axis
    th0 = math.atan2(math.sin(th_x) + math.sin(th_y), math.cos(th_x) + math.cos(th_y))
    grid = np.linspace(th0 - 0.15, th0 + 0.15, 301)
    best = min(grid, key=lambda th: _rect_given_theta(rel, robot, th, s)[1])
    lo, hi = best - 0.001, best + 0.001                       # golden-section polish
    g = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if _rect_given_theta(rel, robot, a, s)[1] < _rect_given_theta(rel, robot, b, s)[1]:
            hi = b
        else:
            lo = a
    return _rect_given_theta(rel, robot, (lo + hi) / 2, s)[0]


def ransac_rectangle(rel, robot, inlier_mm=2.5):
    """Robust rectangle fit: affine RANSAC picks the first inliers, then the rectangle is refitted on
    them and the inlier set re-checked against the rectangle (up to 3 rounds). Returns (B, mask)."""
    rel, robot = np.asarray(rel, float), np.asarray(robot, float)
    _, inl = ransac_affine(rel, robot, inlier_mm)
    B = fit_rectangle(rel[inl], robot[inl])
    for _ in range(3):
        new = residuals_mm(B, rel, robot) <= inlier_mm
        if new.sum() < 3 or np.array_equal(new, inl):
            break
        inl = new
        B = fit_rectangle(rel[inl], robot[inl])
    return B, inl


def leave_one_out_rect_mm(rel, robot, mask):
    rel, robot = np.asarray(rel, float), np.asarray(robot, float)
    idx = np.flatnonzero(mask)
    out = np.full(len(rel), np.nan)
    if len(idx) < 4:
        return out
    for i in idx:
        others = [j for j in idx if j != i]
        B = fit_rectangle(rel[others], robot[others])
        out[i] = residuals_mm(B, rel[i:i + 1], robot[i:i + 1])[0]
    return out


def reference_value(cams, reference, mm_scale, agree_mm=3.0):
    """Like consensus(), but the position comes from ONE reference camera only; the other camera
    just checks it. The cameras see the top of the piece from different angles and differ by a
    steady 1-3 mm, so averaging them would mix two biases depending on who saw which point."""
    ref = cams.get(reference, {})
    k = np.array(mm_scale, float)
    res = {"reference": reference, "status": "rejected", "rel": None, "agree_mm": None, "checked_by": []}
    if not ref.get("valid"):
        res["why"] = f"{reference}: {ref.get('why', 'no votes')}"
        return res
    res.update(status="accepted", rel=list(ref["rel"]))
    for c, v in cams.items():
        if c == reference or not v.get("valid"):
            continue
        d = float(np.linalg.norm((np.array(v["rel"]) - np.array(ref["rel"])) * k))
        res["agree_mm"] = round(d, 2)
        res["checked_by"].append(c)
        if d > agree_mm:
            res["status"] = "accepted, cameras disagree"
    return res


def corners(B):
    """Robot (x, y) of markers 1-4 under the fit."""
    return apply(B, CORNERS_REL)


def fit_summary(B):
    """Side lengths (mm), right-angle error (deg) and the ratio the new workspace would have."""
    c = corners(B)
    side = lambda a, b: float(np.linalg.norm(c[a] - c[b]))
    ex, ey = c[1] - c[0], c[3] - c[0]
    ang = math.degrees(math.acos(np.clip(np.dot(ex, ey) / (np.linalg.norm(ex) * np.linalg.norm(ey)), -1, 1)))
    return {"m1_m2_mm": side(0, 1), "m2_m3_mm": side(1, 2), "m3_m4_mm": side(2, 3), "m4_m1_mm": side(3, 0),
            "diag_13_mm": side(0, 2), "diag_24_mm": side(1, 3), "corner_angle_deg": ang,
            "ratio": side(0, 1) / side(0, 3)}


def grid_points(n=3, margin=0.22):
    """n x n workspace-relative targets, snake order (short moves), kept away from the markers."""
    vals = np.linspace(margin, 1.0 - margin, n)
    pts = []
    for i, v in enumerate(vals):
        row = [(float(u), float(v)) for u in vals]
        pts += row if i % 2 == 0 else row[::-1]
    return pts
