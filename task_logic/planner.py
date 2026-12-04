"""TASK LOGIC layer: decides what to do with a Detection. No robot calls, no camera.

Rule-based for now: pick whatever was found, applying the pick offset for the camera the position
came from. Swap this for a different planner (confidence-aware, VLM, etc.) without touching the
perception engine or execution.

Per-camera offsets (1 Dec 2026): the single --dy -4 was tuned on wrist-camera detections but was
also applied to Bolt positions, and the two cameras disagree by 1-3 mm depending on where the piece
is. Offsets now live in configs/pick_offsets.json, one per camera; Detection.camera says which one
applies. Until the Bolt's offset has been measured it is the same as the wrist's (what dual runs
used so far). scripts/camera_offsets.py suggests a Bolt offset from the logged trials.
"""
import json
from pathlib import Path
from typing import Optional

from messages import Detection, PickPlan

OFFSETS_FILE = Path("configs/pick_offsets.json")
DEFAULT_OFFSETS = {"wrist": (0.0, 0.0), "bolt": (0.0, 0.0)}    # 4 Dec 2026: dy 0 since the 1 Dec hand recalibration


def load_correction(path=OFFSETS_FILE):
    """Measured pick corrections across the mat (4 Dec 2026): [{"x": mm, "y": mm, "dx": mm, "dy": mm}, ...].

    Found by hover tests: put a circle somewhere, hover with --height-offset 0.02, adjust --dy/--dx until the
    gripper is centred over it, and note the robot position (est_x_mm, est_y_mm in results.csv) with the
    dx/dy that centred it. With 2+ points the correction is a straight line in y (the arm's sideways error
    grows across the mat); with 3+ points not on one line, a plane in x and y."""
    try:
        pts = json.loads(Path(path).read_text()).get("correction_points") or []
        return [{k: float(p_[k]) for k in ("x", "y", "dx", "dy")} for p_ in pts]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def fit_correction(points):
    """(fn(x_mm, y_mm) -> (dx, dy), description) from measured points, or (None, '') with fewer than 2."""
    import numpy as np
    if len(points) < 2:
        return None, ""
    P = np.array([[p_["x"], p_["y"]] for p_ in points])
    D = np.array([[p_["dx"], p_["dy"]] for p_ in points])
    # 4 Dec 2026: 3 points fit a plane exactly and it extrapolated wildly (-14.7 at m4, -0.5 at m2), so a
    # plane needs 5+ points; below that a line in y. Results are clamped to the measured range +/- 2 mm.
    plane = len(points) >= 5 and np.linalg.matrix_rank(np.column_stack([np.ones(len(P)), P])) == 3
    A = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]]) if plane else np.column_stack([np.ones(len(P)), P[:, 1]])
    coef, *_ = np.linalg.lstsq(A, D, rcond=None)

    lo, hi = D.min(axis=0) - 2.0, D.max(axis=0) + 2.0

    def fn(x, y):
        row = np.array([1.0, x, y]) if plane else np.array([1.0, y])
        dx, dy = np.clip(row @ coef, lo, hi)
        return float(dx), float(dy)
    kind = "plane in x, y" if plane else "line in y"
    return fn, f"measured correction ({kind}, {len(points)} points)"


def load_offsets(path=OFFSETS_FILE):
    """{"wrist": (dx_mm, dy_mm), "bolt": (dx_mm, dy_mm)} from the config, else the defaults."""
    out = dict(DEFAULT_OFFSETS)
    try:
        data = json.loads(Path(path).read_text())
        for cam, v in data.get("offsets_mm", {}).items():
            out[cam] = (float(v["dx"]), float(v["dy"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return out


class TaskLogic:
    def __init__(self, dx_mm=None, dy_mm=None, offsets=None, use_correction=True):
        """offsets: {camera: (dx_mm, dy_mm)}; dx_mm / dy_mm, if given, replace the wrist's (as --dx/--dy did)."""
        self.offsets = dict(offsets) if offsets is not None else load_offsets()
        if dx_mm is not None or dy_mm is not None:
            wx, wy = self.offsets.get("wrist", (0.0, 0.0))
            self.offsets["wrist"] = (wx if dx_mm is None else float(dx_mm), wy if dy_mm is None else float(dy_mm))
        self.last_offset = None
        # 4 Dec 2026: measured corrections across the mat replace the constant offsets when present,
        # unless --dx/--dy were given (an explicit offset wins, e.g. while hover-tuning a new point)
        self.correction, self.correction_text = (None, "")
        if dx_mm is None and dy_mm is None and offsets is None and use_correction:
            self.correction, self.correction_text = fit_correction(load_correction())

    # kept for older callers that read logic.dx_mm / logic.dy_mm
    dx_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[0])
    dy_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[1])

    def offset_for(self, camera):
        return self.offsets.get(camera or "wrist", self.offsets.get("wrist", (0.0, 0.0)))

    def describe(self):
        if self.correction is not None:
            cx, cy = self.correction(256.0, 0.0)
            return f"pick offsets: {self.correction_text}, at the mat centre dx {cx:+.1f} dy {cy:+.1f} mm"
        return "pick offsets (mm): " + ", ".join(f"{c} dx {dx:+.1f} dy {dy:+.1f}" for c, (dx, dy) in self.offsets.items())

    def decide(self, det: Detection) -> Optional[PickPlan]:
        if not det.found:
            self.last_offset = None
            return None  # nothing to do; the runner logs "not detected"
        cam = getattr(det, "camera", None) or "wrist"
        if self.correction is not None:
            dx, dy = self.correction(det.x * 1000.0, det.y * 1000.0)
        else:
            dx, dy = self.offset_for(cam)
        self.last_offset = {"camera": cam, "dx": dx, "dy": dy}
        note = ""
        x, y = det.x, det.y
        if dx or dy:
            x += dx / 1000.0
            y += dy / 1000.0
            note = (f"offset {'measured' if self.correction is not None else cam} dx={dx:.1f} dy={dy:.1f} mm")
        return PickPlan(x, y, det.z, det.roll, det.pitch, det.yaw, note)
