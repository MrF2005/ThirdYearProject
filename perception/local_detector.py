"""PERCEPTION layer, local version: detection runs on this Mac instead of on the robot.

Same interface as perception.Perception (detect() -> Detection), so task logic and
execution do not change. Differences from the robot's onboard detection:

  * our own HSV thresholds (vision.HSV_TUNED) and multi-object detector (vision.detect_objects),
    the same code NedVision draws on its Workspace view
  * shape from a majority vote of extent, circle fill and circularity (vision.classify_shape),
    not from polygon corners
  * a SIZE FILTER: a blob only counts as an object if its measured width and height
    are within +/- SIZE_TOLERANCE of the real Vision Set piece (38.5 mm square,
    38.5 mm diameter circle). This rejects things like the printed Niryo logo.
  * a hook for recovery steps (vision.recover) before detection, for the experiments

Pixel size: the workspace crop is 200 px on its short side (as in pyniryo), and that
side spans the distance between marker centres, measured by asking the robot
for the robot coordinates of the crop corners. So mm per px is measured, not guessed.

Every candidate blob and the reason it was accepted or rejected is kept in
Detection.note, so "not detected" can be split into colour vs size failures.
"""
import json
import math
import time
from pathlib import Path

from messages import Detection
from perception import vision

PIECE_SIZE_MM = {"SQUARE": 38.5, "CIRCLE": 38.5}   # true square side / circle diameter (fallback)
SIZES_FILE = Path("configs/piece_sizes.json")      # camera-measured sizes from scripts/calibrate_sizes.py


def load_piece_sizes(path=SIZES_FILE):
    """{"RED_SQUARE": mean_mm, ...} from the size calibration, or {} if it has not been run."""
    try:
        data = json.loads(Path(path).read_text())
        return {k: float(v["mean_mm"]) for k, v in data.get("sizes", {}).items()}
    except (OSError, ValueError, KeyError):
        return {}
SIZE_TOLERANCE = 0.20                               # +/- 20 % on width and on height
CROP_SHORT_PX = 200                                 # pyniryo's warp size (short side)
COLOURS = ("RED", "GREEN", "BLUE")                  # what "any" means here


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


class LocalPerception:
    def __init__(self, robot, workspace, shape="any", colors=("any",), height_offset=0.0,
                 recovery=None, tolerance=SIZE_TOLERANCE, ws_short_mm=None):
        self.robot = robot
        self.workspace = workspace
        self.set_target(shape, colors)
        self.height_offset = height_offset
        self.recovery = recovery          # dict of vision.recover() settings, or None
        self.tolerance = tolerance
        self.ratio = robot.get_workspace_ratio(workspace)
        self.ws_short_mm = ws_short_mm or self._workspace_short_side_mm()
        self.mm_per_px = self.ws_short_mm / CROP_SHORT_PX
        self.sizes = load_piece_sizes()   # camera-measured expected sizes, per colour and shape

    def set_target(self, shape="any", colors=("any",)):
        """What to look for next, e.g. ("circle", ["blue"]). Used between trials in runTrials -i."""
        self.shape = shape.upper()
        cols = [c.upper() for c in colors]
        self.colors = list(COLOURS) if "ANY" in cols else cols

    def expected_size(self, colour, shape):
        """Expected measured size (mm): calibrated value if available, else the true size."""
        return self.sizes.get(f"{colour}_{shape}", PIECE_SIZE_MM.get(shape))

    def _workspace_short_side_mm(self):
        """Short side of the workspace in mm, measured through the robot's own mapping.

        pyniryo's get_workspace_poses() is not implemented (raises NotImplementedError), so
        instead ask the robot where the crop corners (0,0), (1,0) and (0,1) are in robot
        coordinates. Same calibration the picks use, so mm/px matches the pick geometry.
        """
        rel = lambda x, y: self.robot.get_target_pose_from_rel(self.workspace, 0.0, x, y, 0.0)
        p00, p10, p01 = rel(0.0, 0.0), rel(1.0, 0.0), rel(0.0, 1.0)
        return min(_dist(p00, p10), _dist(p00, p01)) * 1000.0

    def describe(self):
        head = (f"LocalPerception: workspace {self.workspace}, short side {self.ws_short_mm:.1f} mm, "
                f"{self.mm_per_px:.3f} mm/px, tolerance +/-{100 * self.tolerance:.0f}%")
        if not self.sizes:
            return head + f", size band {38.5 * (1 - self.tolerance):.1f}-{38.5 * (1 + self.tolerance):.1f} mm " \
                          "(true size; run scripts/calibrate_sizes.py to calibrate)"
        bands = ", ".join(f"{k} {v * (1 - self.tolerance):.1f}-{v * (1 + self.tolerance):.1f}"
                          for k, v in sorted(self.sizes.items()))
        return head + f"\n  calibrated size bands (mm, from {SIZES_FILE}): {bands}"

    def grab_crop(self):
        img = vision.decode_jpeg(self.robot.get_img_compressed())
        if img is None:
            return None, "no frame"
        if self.recovery:
            img = vision.recover(img, self.recovery)
        ordered, _ = vision.find_workspace(img, self.ratio)
        if ordered is None:
            return None, "workspace not found"
        return vision.warp_workspace(img, ordered, self.ratio), ""

    def find(self, crop):
        """All candidates (accepted and rejected) across the colour filters, accepted first.

        Same detector as NedVision (vision.detect_objects): one tuned HSV mask per colour, the
        shape vote (vision.classify_shape) and the size filter against the expected piece size.
        """
        table = {c: vision.HSV_TUNED[c] for c in self.colors}
        _, dets = vision.detect_objects(crop, table, mm_per_px=self.mm_per_px,
                                        expected_mm=self.expected_size, tolerance=self.tolerance,
                                        shape=self.shape)
        return dets

    def detect(self) -> Detection:
        t0 = time.time()
        crop, err = self.grab_crop()
        if crop is None:
            return Detection(False, detect_s=round(time.time() - t0, 2), note=f"local: {err}")
        cands = self.find(crop)
        log = "; ".join(f"{d['color']} {d['shape']} {d['reason']} {'ok' if d['ok'] else 'REJECTED'}"
                        for d in cands) or "no blobs"
        best = next((d for d in cands if d["ok"]), None)    # accepted first, largest first
        if best is None:
            return Detection(False, detect_s=round(time.time() - t0, 2), note=f"local: {log}")
        # Square's rotation relative to the mat edges, normalised to [-45, 45) degrees the same way
        # Niryo's own vision does (niryo_robot_vision contours.py: (angle + 45) % 90 - 45). A square
        # looks the same every 90 degrees, so this is the smallest wrist turn that grips it square-on.
        # minAreaRect returns [-90, 0) here, so without this an aligned square (-90) turned the wrist
        # 90 degrees, away from the orientation the standing dx/dy correction was tuned at.
        angle = (best["angle_deg"] + 45.0) % 90.0 - 45.0 if best["shape"] == "SQUARE" else 0.0
        pose = self.robot.get_target_pose_from_rel(self.workspace, self.height_offset,
                                                   best["x_rel"], best["y_rel"], math.radians(angle))
        return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw,
                         f"ObjectShape.{best['shape']}", f"ObjectColor.{best['color']}",
                         round(time.time() - t0, 2), note=f"local: angle {angle:+.1f} deg; {log}")

    # ---- added 1 Dec 2026 for the two-camera setup (perception/dual_perception.py).
    # detect(), grab_crop() and find() above are unchanged, so the frozen single-camera baseline
    # behaves exactly as before. These methods expose the same pipeline frame by frame, so each
    # camera's view of a piece can be scored (perception/scoring.py) and compared.
    name = "wrist"

    def hsv_table(self):
        """The thresholds find() uses, per target colour (needed by the colour-margin score)."""
        return {c: vision.HSV_TUNED[c] for c in self.colors}

    def grab_view(self):
        """One frame through the same steps as grab_crop(), keeping the markers and frame too.

        Returns {"frame", "ordered", "crop", "px_per_mm", "error"}; crop is None on failure.
        px_per_mm is source-image pixels per mm on the mat (for the resolution score).
        """
        img = vision.decode_jpeg(self.robot.get_img_compressed())
        if img is None:
            return {"frame": None, "ordered": None, "crop": None, "px_per_mm": None, "error": "no frame"}
        if self.recovery:
            img = vision.recover(img, self.recovery)
        ordered, _ = vision.find_workspace(img, self.ratio)
        if ordered is None:
            return {"frame": img, "ordered": None, "crop": None, "px_per_mm": None,
                    "error": "workspace not found"}
        return {"frame": img, "ordered": ordered, "crop": vision.warp_workspace(img, ordered, self.ratio),
                "px_per_mm": vision.marker_quad_px_per_mm(ordered, self.ws_short_mm, self.ratio), "error": ""}

    def observe(self, n_frames=5):
        """n_frames views, each with its detections ("dets", accepted and rejected) added."""
        views = []
        for _ in range(max(1, int(n_frames))):
            v = self.grab_view()
            v["dets"] = self.find(v["crop"]) if v["crop"] is not None else []
            views.append(v)
        return views

    def pose_for(self, x_rel, y_rel, shape, angle_deg=0.0):
        """Robot pose for a workspace-relative position, with detect()'s square-angle rule."""
        angle = (angle_deg + 45.0) % 90.0 - 45.0 if shape == "SQUARE" else 0.0
        pose = self.robot.get_target_pose_from_rel(self.workspace, self.height_offset, x_rel, y_rel,
                                                   math.radians(angle))
        return pose, angle
