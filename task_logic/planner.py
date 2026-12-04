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
    def __init__(self, dx_mm=None, dy_mm=None, offsets=None):
        """offsets: {camera: (dx_mm, dy_mm)}; dx_mm / dy_mm, if given, replace the wrist's (as --dx/--dy did)."""
        self.offsets = dict(offsets) if offsets is not None else load_offsets()
        if dx_mm is not None or dy_mm is not None:
            wx, wy = self.offsets.get("wrist", (0.0, 0.0))
            self.offsets["wrist"] = (wx if dx_mm is None else float(dx_mm), wy if dy_mm is None else float(dy_mm))
        self.last_offset = None

    # kept for older callers that read logic.dx_mm / logic.dy_mm
    dx_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[0])
    dy_mm = property(lambda self: self.offsets.get("wrist", (0.0, 0.0))[1])

    def offset_for(self, camera):
        return self.offsets.get(camera or "wrist", self.offsets.get("wrist", (0.0, 0.0)))

    def describe(self):
        return "pick offsets (mm): " + ", ".join(f"{c} dx {dx:+.1f} dy {dy:+.1f}" for c, (dx, dy) in self.offsets.items())

    def decide(self, det: Detection) -> Optional[PickPlan]:
        if not det.found:
            self.last_offset = None
            return None  # nothing to do; the runner logs "not detected"
        cam = getattr(det, "camera", None) or "wrist"
        dx, dy = self.offset_for(cam)
        self.last_offset = {"camera": cam, "dx": dx, "dy": dy}
        note = ""
        x, y = det.x, det.y
        if dx or dy:
            x += dx / 1000.0
            y += dy / 1000.0
            note = f"offset {cam} dx={dx:g} dy={dy:g} mm"
        return PickPlan(x, y, det.z, det.roll, det.pitch, det.yaw, note)
