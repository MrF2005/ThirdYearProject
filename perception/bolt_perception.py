"""PERCEPTION layer, second camera: LocalPerception running on the Femto Bolt's frames.

Added 1 Dec 2026. Same detector as the wrist camera (vision.detect_objects: tuned HSV, shape vote,
size filter, touching-piece split) and the same detect() -> Detection interface, so it can stand in
for LocalPerception anywhere (runTrials.py --perception bolt). What changes:

  * frames come from the Bolt (perception/bolt_camera.py), not from the robot's camera
  * markers are found at any scale and the corner order must come from the marker ids
    (vision.find_workspace_any_scale), so the crop has the same orientation as the wrist camera's:
    the same x_rel / y_rel means the same place on the mat, and robot.get_target_pose_from_rel()
    turns it into a pick pose with the robot's own workspace calibration
  * the crop keeps more of the Bolt's resolution: CROP_SHORT_PX_BOLT on the short side (the wrist
    camera uses pyniryo's 200 px), with the morphology kernel scaled to the same size in mm
  * HSV thresholds can differ per camera: configs/bolt_hsv.json if it exists (save it from
    NedVision), otherwise the wrist camera's tuned values. The Bolt's colours are not the wrist
    camera's, so check its masks in NedVision before trusting them.
  * expected piece sizes: configs/piece_sizes_bolt.json if it exists, otherwise the true size
    (the wrist camera's calibrated sizes include its view of the side faces)

mm per crop pixel uses the workspace size measured through the robot (as LocalPerception does), so
size filter and positions are in the same mm for both cameras.

A camera that is not straight above the mat sees the TOP of each piece shifted sideways by about
piece height x tan(tilt); the marker warp cannot remove that. Keep the Bolt close to overhead
(scripts/bolt_live.py shows the tilt).
"""
import json
from pathlib import Path

from perception import vision
from perception.local_detector import CROP_SHORT_PX, SIZE_TOLERANCE, LocalPerception, load_piece_sizes

CROP_SHORT_PX_BOLT = 400
BOLT_HSV_FILE = Path("configs/bolt_hsv.json")
# Expected piece sizes for the Bolt. configs/piece_sizes.json was measured through the wrist
# camera, which sees side faces (blue reads ~42 mm); from nearly overhead the Bolt measures close
# to the true 38.5 mm (1 Dec snapshots: 36.9-41.6 mm), so without a Bolt calibration it uses the
# true size. A calibration file in the same format can be saved here later.
BOLT_SIZES_FILE = Path("configs/piece_sizes_bolt.json")


def load_bolt_hsv(path=BOLT_HSV_FILE):
    """{"RED": (lo, hi, invert), ...}: the saved Bolt thresholds over the wrist camera's tuned ones."""
    table = {c: (list(lo), list(hi), inv) for c, (lo, hi, inv) in vision.HSV_TUNED.items()}
    try:
        data = json.loads(Path(path).read_text())
        for c, v in data.get("hsv", {}).items():
            if c in table:
                table[c] = (list(v["min"]), list(v["max"]), bool(v["invert_hue"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return table


def save_bolt_hsv(colour, hsv_min, hsv_max, invert, path=BOLT_HSV_FILE, note=""):
    """Store one colour's Bolt thresholds (keeps the others)."""
    from datetime import datetime
    p = Path(path)
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        data = {}
    data.setdefault("hsv", {})[colour] = {"min": [int(v) for v in hsv_min], "max": [int(v) for v in hsv_max],
                                          "invert_hue": bool(invert),
                                          "saved": datetime.now().isoformat(timespec="seconds"), "note": note}
    data["about"] = ("HSV thresholds for the Femto Bolt (OpenCV scale), used by BoltPerception and "
                     "NedVision instead of vision.HSV_TUNED. Colours not listed use HSV_TUNED.")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2))
    return data


def bolt_morph(crop_short_px):
    """The wrist camera's 5 px kernel (at 200 px) scaled to the same size in mm, odd."""
    return max(3, int(round(5 * crop_short_px / CROP_SHORT_PX)) | 1)


class BoltPerception(LocalPerception):
    name = "bolt"

    def __init__(self, robot, workspace, camera, shape="any", colors=("any",), height_offset=0.0,
                 recovery=None, tolerance=SIZE_TOLERANCE, ws_short_mm=None, crop_short_px=CROP_SHORT_PX_BOLT):
        super().__init__(robot, workspace, shape, colors, height_offset, recovery, tolerance, ws_short_mm)
        self.camera = camera
        self.crop_short_px = int(crop_short_px)
        self.mm_per_px = self.ws_short_mm / self.crop_short_px
        self.morph = bolt_morph(self.crop_short_px)
        self.hsv = load_bolt_hsv()
        self.sizes = load_piece_sizes(BOLT_SIZES_FILE)    # {} -> true sizes (PIECE_SIZE_MM)
        self._last_id = 0

    def describe(self):
        saved = [c for c in self.hsv if BOLT_HSV_FILE.exists() and self.hsv[c] != tuple(vision.HSV_TUNED[c])]
        hsv = f"Bolt HSV from {BOLT_HSV_FILE} for {', '.join(saved)}" if saved else \
            "Bolt HSV = wrist camera's tuned values (none saved for the Bolt yet)"
        sizes = f"sizes from {BOLT_SIZES_FILE}" if self.sizes else "true piece sizes (38.5 mm)"
        return (f"BoltPerception: {self.camera.label}, crop {self.crop_short_px} px short side, "
                f"{self.mm_per_px:.3f} mm/px, morph {self.morph}, tolerance +/-{100 * self.tolerance:.0f}%, "
                f"{sizes}; {hsv}")

    def hsv_table(self):
        return {c: self.hsv[c] for c in self.colors}

    def _frame(self):
        frame, fid = self.camera.wait_frame(self._last_id, timeout=2.0)
        if frame is not None:
            self._last_id = fid
        return frame

    def grab_view(self):
        img = self._frame()
        if img is None:
            return {"frame": None, "ordered": None, "crop": None, "px_per_mm": None, "error": "no Bolt frame"}
        if self.recovery:
            img = vision.recover(img, self.recovery)
        ordered, _, _ = vision.find_workspace_any_scale(img, self.ratio)
        if ordered is None:
            return {"frame": img, "ordered": None, "crop": None, "px_per_mm": None,
                    "error": "workspace not found (all 4 markers, id-ordered)"}
        crop, _ = vision.warp_workspace_px(img, ordered, self.ratio, self.crop_short_px)
        return {"frame": img, "ordered": ordered, "crop": crop, "error": "",
                "px_per_mm": vision.marker_quad_px_per_mm(ordered, self.ws_short_mm, self.ratio)}

    def grab_crop(self):
        v = self.grab_view()
        return v["crop"], v["error"]

    def find(self, crop):
        _, dets = vision.detect_objects(crop, self.hsv_table(), mm_per_px=self.mm_per_px,
                                        expected_mm=self.expected_size, tolerance=self.tolerance,
                                        shape=self.shape, morph=self.morph)
        return dets
