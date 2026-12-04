"""PERCEPTION ENGINE layer: one camera profile per camera. No robot calls, no camera access.

Replaces the LocalPerception / BoltPerception subclasses (1 Dec 2026). Both cameras run the same
pipeline (perception_engine/pipeline.py); what differs between them is only configuration:

                 wrist (Vision Set)                    bolt (Femto Bolt, overhead)
  markers        pyniryo finder + sub-pixel refine     any-scale finder + sub-pixel refine, id order
  crop           200 px short side (pyniryo's size)    400 px short side
  morph kernel   5 px                                  same size in mm (11 px at 400)
  HSV            vision.HSV_TUNED                      configs/bolt_hsv.json over HSV_TUNED
  piece sizes    configs/piece_sizes.json              configs/piece_sizes_bolt.json, else true 38.5 mm

mm per crop pixel = the workspace's short side (measured through the robot) / crop short side, so
both cameras report positions and sizes in the same mm.
"""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from perception_engine import vision

PIECE_SIZE_MM = {"SQUARE": 38.5, "CIRCLE": 38.5}   # true square side / circle diameter
COLOURS = ("RED", "GREEN", "BLUE")                  # what "any" means
SIZE_TOLERANCE = 0.20                               # +/- 20 % on width and on height
CROP_SHORT_PX = 200                                 # wrist crop (pyniryo's warp size)
CROP_SHORT_PX_BOLT = 400                            # Bolt crop

SIZES_FILE = Path("configs/piece_sizes.json")       # wrist sizes, from scripts/calibrate_sizes.py
BOLT_SIZES_FILE = Path("configs/piece_sizes_bolt.json")
BOLT_HSV_FILE = Path("configs/bolt_hsv.json")


def load_piece_sizes(path=SIZES_FILE):
    """{"RED_SQUARE": mean_mm, ...} from a size calibration, or {} if there is none."""
    try:
        data = json.loads(Path(path).read_text())
        return {k: float(v["mean_mm"]) for k, v in data.get("sizes", {}).items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def load_bolt_hsv(path=BOLT_HSV_FILE):
    """{"RED": (lo, hi, invert), ...}: saved Bolt thresholds over the wrist camera's tuned ones."""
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
    """Store one colour's Bolt thresholds (keeps the others). Used by NedVision."""
    p = Path(path)
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        data = {}
    data.setdefault("hsv", {})[colour] = {"min": [int(v) for v in hsv_min], "max": [int(v) for v in hsv_max],
                                          "invert_hue": bool(invert),
                                          "saved": datetime.now().isoformat(timespec="seconds"), "note": note}
    data["about"] = ("HSV thresholds for the Femto Bolt (OpenCV scale), used by the perception engine and "
                     "NedVision instead of vision.HSV_TUNED. Colours not listed use HSV_TUNED.")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2))
    return data


BOLT_MAX_KEYSTONE = 0.15     # the Bolt is mounted about 4 % off square; 4 Dec: the base ring gave 53 %


def bolt_morph(crop_short_px):
    """The wrist camera's 5 px kernel (at 200 px) scaled to the same size in mm, odd."""
    return max(3, int(round(5 * crop_short_px / CROP_SHORT_PX)) | 1)


@dataclass
class CameraProfile:
    name: str                 # "wrist" or "bolt"
    crop_short_px: int
    morph: int
    markers: str              # "niryo" (wrist) or "any_scale" (bolt)
    hsv_file: Path = None     # None = vision.HSV_TUNED
    sizes_file: Path = SIZES_FILE
    # 4 Dec 2026: a fixed camera's marker quadrilateral more keystoned than this is refused (a marker
    # hidden by the arm and something else taken for it, e.g. the robot base's ring). None = no check.
    max_keystone: float = None

    def hsv(self):
        """Full colour table {colour: (lo, hi, invert)}; re-read each time so NedVision saves apply."""
        if self.hsv_file is None:
            return {c: tuple(v) for c, v in vision.HSV_TUNED.items()}
        return load_bolt_hsv(self.hsv_file)

    def hsv_table(self, colours):
        table = self.hsv()
        return {c: table[c] for c in colours}

    def sizes(self):
        return load_piece_sizes(self.sizes_file)

    def expected_fn(self):
        """expected_mm(colour, shape): calibrated size for this camera, else the true size."""
        sizes = self.sizes()
        return lambda colour, shape: sizes.get(f"{colour}_{shape}", PIECE_SIZE_MM.get(shape, 38.5))

    def mm_per_px(self, ws_short_mm):
        return ws_short_mm / float(self.crop_short_px) if ws_short_mm else None

    def describe(self):
        sizes = self.sizes()
        hsv = "HSV_TUNED" if self.hsv_file is None else \
            (f"{self.hsv_file}" if Path(self.hsv_file).exists() else "HSV_TUNED (no Bolt HSV saved)")
        return (f"{self.name}: crop {self.crop_short_px} px, morph {self.morph}, markers {self.markers}, "
                f"HSV {hsv}, sizes {'from ' + str(self.sizes_file) if sizes else 'true 38.5 mm'}")


def wrist_profile():
    return CameraProfile("wrist", CROP_SHORT_PX, 5, "niryo", None, SIZES_FILE)


def bolt_profile(crop_short_px=CROP_SHORT_PX_BOLT):
    return CameraProfile("bolt", int(crop_short_px), bolt_morph(crop_short_px), "any_scale",
                         BOLT_HSV_FILE, BOLT_SIZES_FILE, max_keystone=BOLT_MAX_KEYSTONE)


def profile(name, bolt_crop_px=CROP_SHORT_PX_BOLT):
    if name == "wrist":
        return wrist_profile()
    if name == "bolt":
        return bolt_profile(bolt_crop_px)
    raise ValueError(f"unknown camera {name!r} (wrist or bolt)")


def colours_for(colors):
    """['any'] -> all three; ['red', 'blue'] -> ['RED', 'BLUE'] (tried in that order)."""
    cols = [c.upper() for c in colors]
    return list(COLOURS) if "ANY" in cols else cols
