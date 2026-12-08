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
HEIGHT_FILE = Path("configs/pick_height.json")              # 8 Dec 2026: local, gitignored (see the .example)
HEIGHT_CLAMP_MM = 1.0                                       # extrapolation limit beyond the measured points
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


def load_height(path=HEIGHT_FILE):
    """Measured grasp heights (8 Dec 2026), written by scripts/height_probe.py:
    {"piece_height_mm": 10.0, "points": [{"x": mm, "y": mm, "grasp_mm": mm}, ...], ...}.

    grasp_mm is the gripper pose z that gave a good grasp on a real piece at that spot (jogged down around
    the piece and checked by closing on it), minus the calibrated workspace plane z there
    (get_target_pose_from_rel with height offset 0). It takes in everything between the plane the robot
    thinks the mat is on and where the fingers really close: the gripper's grip point, a tilted or offset
    workspace calibration (tip lean at the near markers on 7 Dec), the raised stand."""
    out = {"piece_height_mm": None, "points": []}
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return out
    try:
        out["piece_height_mm"] = float(data["piece_height_mm"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        out["points"] = [{k: float(p_[k]) for k in ("x", "y", "grasp_mm")} for p_ in data.get("points") or []]
    except (KeyError, TypeError, ValueError):
        out["points"] = []
    for k in ("cal_id", "measured"):
        if data.get(k):
            out[k] = data[k]
    return out


def fit_grasp(points):
    """(fn(x_mm, y_mm) -> grasp_mm, description), or (None, '') with no points.

    The real mat and the calibrated plane are both flat, so the difference between them is a plane: 3+ points
    not on one line fit one (least squares, clamped to the measured range +/- HEIGHT_CLAMP_MM); 1-2 points
    give their mean."""
    import numpy as np
    if not points:
        return None, ""
    P = np.array([[p_["x"], p_["y"]] for p_ in points])
    G = np.array([p_["grasp_mm"] for p_ in points])
    lo, hi = G.min() - HEIGHT_CLAMP_MM, G.max() + HEIGHT_CLAMP_MM
    A = np.column_stack([np.ones(len(P)), P])
    if len(points) >= 3 and np.linalg.matrix_rank(A) == 3:
        coef, *_ = np.linalg.lstsq(A, G, rcond=None)
        return (lambda x, y: float(np.clip(np.array([1.0, x, y]) @ coef, lo, hi)),
                f"plane through {len(points)} measured grasp points")
    mean = float(G.mean())
    return (lambda x, y: mean), f"mean of {len(points)} measured grasp point{'s' if len(points) > 1 else ''}"


class TaskLogic:
    def __init__(self, dx_mm=None, dy_mm=None, offsets=None, use_correction=True, height_offset_m=None,
                 height=None, measured_height=True):
        """offsets: {camera: (dx_mm, dy_mm)}; dx_mm / dy_mm, if given, replace the wrist's (as --dx/--dy did).

        height_offset_m: the height offset the perception layer already put into Detection.z (the scripts'
        --height-offset). With it and measured grasp points (configs/pick_height.json), the grasp z is set
        from those instead: plane + grasp_mm at that spot (scripts/height_probe.py).
        measured_height=False keeps Detection.z (an explicit --height-offset, e.g. a hover test). Without either,
        Detection.z is used unchanged (the behaviour before 8 Dec 2026)."""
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
        self.height = dict(height) if height is not None else load_height()
        self.height_offset_m = height_offset_m
        self.grasp, self.grasp_text = (None, "")
        self.measured_height = measured_height
        if height_offset_m is not None and measured_height:
            self.grasp, self.grasp_text = fit_grasp(self.height.get("points") or [])
        self.last_height = None

    # kept for older callers that read logic.dx_mm / logic.dy_mm
    dx_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[0])
    dy_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[1])

    def offset_for(self, camera):
        return self.offsets.get(camera or "wrist", self.offsets.get("wrist", (0.0, 0.0)))

    def describe(self):
        if self.correction is not None:
            cx, cy = self.correction(256.0, 0.0)
            xy = f"pick offsets: {self.correction_text}, at the mat centre dx {cx:+.1f} dy {cy:+.1f} mm"
        else:
            xy = "pick offsets (mm): " + ", ".join(f"{c} dx {dx:+.1f} dy {dy:+.1f}" for c, (dx, dy) in self.offsets.items())
        return xy + "\n" + self.describe_height()

    def describe_height(self):
        if self.grasp is None:
            ho = "" if self.height_offset_m is None else f" {self.height_offset_m * 1000:+.1f} mm"
            if not self.measured_height:
                return f"grasp height: workspace plane + height offset{ho} (given on the command line)"
            return (f"grasp height: workspace plane + height offset{ho} (no measured grasp points in "
                    f"{HEIGHT_FILE}; scripts/height_probe.py measures them)")
        h = self.height
        piece = f", piece {h['piece_height_mm']:.1f} mm" if h.get("piece_height_mm") else ""
        cal = f", measured on cal {h['cal_id']}" if h.get("cal_id") else ""
        return f"grasp height: {self.grasp_text}{piece}{cal} (an explicit --height-offset overrides it)"

    def grasp_z(self, det_z, x_mm, y_mm):
        """(z in m, dz in mm vs Detection.z). Detection.z = plane + height_offset; returns plane + grasp_mm
        when measured grasp points exist, otherwise Detection.z unchanged."""
        if self.grasp is None or self.height_offset_m is None:
            return det_z, 0.0
        z = det_z - self.height_offset_m + self.grasp(x_mm, y_mm) / 1000.0
        return z, (z - det_z) * 1000.0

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
        z, dz = self.grasp_z(det.z, x * 1000.0, y * 1000.0)
        self.last_height = {"z_mm": round(z * 1000.0, 1), "dz_mm": round(dz, 1)}
        if self.grasp is not None:
            hnote = f"grasp z {z * 1000:.1f} mm (measured, {dz:+.1f} vs --height-offset)"
            note = f"{note}; {hnote}" if note else hnote
        return PickPlan(x, y, z, det.roll, det.pitch, det.yaw, note)
