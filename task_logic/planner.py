"""TASK LOGIC layer: decides what to do with a Detection. No robot calls, no camera.

Rule-based for now: pick whatever was found, applying the manual pick offsets.
Swap this for a different planner (confidence-aware, VLM, etc.) without
touching perception or execution.
"""
from typing import Optional
from messages import Detection, PickPlan


class TaskLogic:
    def __init__(self, dx_mm=0.0, dy_mm=0.0):
        self.dx_mm = dx_mm
        self.dy_mm = dy_mm

    def decide(self, det: Detection) -> Optional[PickPlan]:
        if not det.found:
            return None  # nothing to do; the runner logs "not detected"
        note = ""
        x, y = det.x, det.y
        if self.dx_mm or self.dy_mm:
            x += self.dx_mm / 1000.0
            y += self.dy_mm / 1000.0
            note = f"offset dx={self.dx_mm} dy={self.dy_mm} mm"
        return PickPlan(x, y, det.z, det.roll, det.pitch, det.yaw, note)
    