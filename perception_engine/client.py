"""PERCEPTION ENGINE layer, client side: what scripts and NedVision use to talk to the engine.

    from execution.connection import connect_engine
    from perception_engine.client import EnginePerception
    robot = connect_engine(host)                   # the engine's shared robot connection
    perception = EnginePerception(robot, "dual", "Test_2", frames=5)
    det = perception.detect()                      # -> messages.Detection (with .camera)

EnginePerception keeps the interface the trial scripts already used (set_target, describe, detect,
last_report, grab_crop, find, cams, ratio, ws_short_mm, mm_per_px, sizes), so TaskLogic and the
Executor do not change. EngineCamera is one camera's view, for the calibration scripts (observe,
grab_crop, find, expected_size, hsv_table, pose_for). The detection itself runs in the engine;
find(crop) runs the same pipeline code here on a crop the engine sent.

EngineWristStream / EngineBoltCamera give NedVision the engine's frames with the same calls it
made on RosCameraStream / BoltCamera, each on its own viewer connection so a frame wait never holds
up NedVision's robot calls.
"""
import json
import threading
import time
from datetime import datetime
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

from messages import Detection
from perception_engine import pipeline
from perception_engine.profiles import SIZE_TOLERANCE, colours_for, profile

ENGINE_LOG_DIR = Path("logs/engine")
MODES = ("robot", "local", "bolt", "dual")


def log_trial(perception, row, perception_name, frames=None, log_dir=ENGINE_LOG_DIR):
    """Append one JSON line per trial (the engine's report and the outcome) to logs/engine/<date>.jsonl."""
    report = getattr(perception, "last_report", None)
    if report is None:
        return None
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    rec = {"timestamp": row.get("timestamp"), "condition": row.get("condition"), "trial": row.get("trial"),
           "perception": perception_name, "frames": frames, "success": row.get("success"),
           "found_shape": row.get("found_shape"), "found_color": row.get("found_color"),
           "est_mm": [row.get("est_x_mm"), row.get("est_y_mm"), row.get("est_z_mm")],
           "offset": row.get("_offset"), "offsets": row.get("_offsets"), "notes": row.get("notes"), "report": report}
    path = Path(log_dir) / f"{datetime.now():%Y%m%d}.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return path


def run_tag(perception):
    """' | cal ab12cd, engine-1, rec none' for the notes column: which calibration and pipeline a row used."""
    r = getattr(perception, "last_report", None) or {}
    g = getattr(perception, "geom", None) or {}
    cal = r.get("cal_id") or g.get("cal_id")
    bits = [f"cal {cal}" if cal else None, r.get("engine"),
            f"rec {r['recovery']}" if r.get("recovery") not in (None, "none") else None,
            "xy camera" if r.get("xy_model") == "camera" else None]
    bits = [b for b in bits if b]
    return (" | " + ", ".join(bits)) if bits else ""


class EngineCamera:
    """One camera through the engine (replaces LocalPerception / BoltPerception for the scripts)."""

    def __init__(self, robot, name, workspace, shape="any", colors=("any",), height_offset=0.0,
                 tolerance=SIZE_TOLERANCE, recovery=None, repair=True, wrist_frames="tcp", refresh=True):
        self.robot, self.name, self.workspace = robot, name, workspace
        self.height_offset, self.tolerance = height_offset, tolerance
        self.recovery, self.repair, self.wrist_frames = recovery, repair, wrist_frames
        self.prof = profile(name)
        self.geom = robot.engine("geometry", workspace=workspace, refresh=refresh)
        self.set_target(shape, colors)

    ratio = property(lambda self: self.geom["ratio"])
    ws_short_mm = property(lambda self: self.geom["ws_short_mm"])
    mm_per_px = property(lambda self: self.prof.mm_per_px(self.geom["ws_short_mm"]))
    sizes = property(lambda self: self.prof.sizes())

    def set_target(self, shape="any", colors=("any",)):
        self.shape = shape.upper()
        self.colors = colours_for(colors)

    def expected_size(self, colour, shape):
        return self.prof.expected_fn()(colour, shape)

    def hsv_table(self):
        return self.prof.hsv_table(self.colors)

    def describe(self):
        return f"{self.prof.describe()}, {self.mm_per_px:.3f} mm/px, calibration id {self.geom['cal_id']}"

    def observe(self, n_frames=5):
        return self.robot.engine("observe", camera=self.name, workspace=self.workspace, colors=self.colors,
                                 shape=self.shape, tolerance=self.tolerance, n_frames=n_frames,
                                 wrist_frames=self.wrist_frames, recovery=self.recovery, repair=self.repair)

    def grab_view(self):
        views = self.observe(1)
        if not views:      # 2 Dec 2026: the camera gave no frames (was an IndexError that stopped the trial)
            return {"crop": None, "dets": [], "error": f"no frames from the {self.name} camera (feed lost?)",
                    "px_per_mm": None, "mm_per_px": self.mm_per_px, "frame_t": 0.0, "ordered": None,
                    "frame_wh": None}
        return views[0]

    def grab_crop(self):
        v = self.grab_view()
        return v["crop"], v["error"]

    def find(self, crop):
        return pipeline.detect(crop, self.prof, self.mm_per_px, self.colors, self.shape, self.tolerance, self.repair)

    def pose_for(self, x_rel, y_rel, shape, angle_deg=0.0):
        return self.robot.engine("pose_for", workspace=self.workspace, height_offset=self.height_offset,
                                 x_rel=x_rel, y_rel=y_rel, shape=shape, angle_deg=angle_deg)


class EnginePerception:
    """The perception layer for runTrials / test_local_all: detect() runs in the engine."""

    def __init__(self, robot, mode, workspace, shape="any", colors=("any",), height_offset=0.0,
                 tolerance=SIZE_TOLERANCE, frames=None, min_score=0.0, wrist_frames="tcp", recovery=None,
                 repair=True, xy_model="robot"):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}: one of {MODES}")
        self.robot, self.mode, self.workspace = robot, mode, workspace
        self.height_offset, self.tolerance, self.min_score = height_offset, tolerance, float(min_score)
        self.frames = frames
        self.wrist_frames, self.recovery, self.repair = wrist_frames, recovery, repair
        self.xy_model = xy_model                  # robot or camera (configs/camera_map.json), 4 Dec 2026
        self.geom = robot.engine("geometry", workspace=workspace, refresh=True)
        running = robot.engine("cameras")
        names = {"robot": ["wrist"], "local": ["wrist"], "bolt": ["bolt"], "dual": ["wrist", "bolt"]}[mode]
        missing = [n for n in names if n not in running]
        if missing:
            raise SystemExit(f"--perception {mode} needs the {', '.join(missing)} camera, which the engine is not "
                             f"running (engine cameras: {', '.join(running)}). Restart the engine with the Bolt.")
        self.cams = {n: EngineCamera(robot, n, workspace, shape, colors, height_offset, tolerance, recovery,
                                     repair, wrist_frames, refresh=False) for n in names}
        self.last_report = None
        self.set_target(shape, colors)

    # ---- same interface as the old perception classes
    def set_target(self, shape="any", colors=("any",)):
        self.shape = shape.upper()
        self.colors = colours_for(colors)
        self._target = (shape, list(colors))
        for c in self.cams.values():
            c.set_target(shape, colors)

    primary = property(lambda self: next(iter(self.cams.values())))
    ratio = property(lambda self: self.geom["ratio"])
    ws_short_mm = property(lambda self: self.geom["ws_short_mm"])
    mm_per_px = property(lambda self: self.primary.mm_per_px)
    sizes = property(lambda self: self.primary.sizes)

    def grab_crop(self):
        return self.primary.grab_crop()

    def find(self, crop):
        return self.primary.find(crop)

    def describe(self):
        text = self.robot.engine("describe", workspace=self.workspace)
        n = self.frames or (5 if self.mode == "dual" else 1)
        extra = "" if self.mode == "robot" else (
            f"; {n} frame(s) per camera, wrist frames via {self.wrist_frames}, recovery "
            f"{pipeline.recovery_label(self.recovery)}, repair {'on' if self.repair else 'off'}"
            + (f", minimum score {self.min_score:.0f}" if self.min_score else "")
            + (", x/y from the camera map" if self.xy_model == "camera" else ""))
        return f"{text}\n  --perception {self.mode}{extra}"

    def detect(self) -> Detection:
        shape, colors = self._target
        det, report = self.robot.engine("detect", mode=self.mode, workspace=self.workspace, shape=shape,
                                        colors=colors, height_offset=self.height_offset, tolerance=self.tolerance,
                                        frames=self.frames, min_score=self.min_score,
                                        wrist_frames=self.wrist_frames, recovery=self.recovery, repair=self.repair,
                                        xy_model=self.xy_model)
        self.last_report = report
        return det

    # ---- the trial's side of NedVision's 'Last decision, step by step' panel (2 Dec 2026)
    def report_plan(self, plan, offset=None):
        """Task logic's decision: which offset was added and the final pick pose."""
        data = None
        if plan is not None:
            o = offset or {}
            data = {"camera": o.get("camera"), "dx": o.get("dx", 0.0), "dy": o.get("dy", 0.0),
                    "pick_mm": [round(plan.x * 1000, 1), round(plan.y * 1000, 1), round(plan.z * 1000, 1)],
                    "rpy": [round(plan.roll, 3), round(plan.pitch, 3), round(plan.yaw, 3)],
                    "height_offset_mm": round(self.height_offset * 1000, 1), "note": plan.note}
        try:
            self.robot.engine("trace_event", event="plan", data=data)
        except Exception:
            pass

    def report_outcome(self, success, notes=""):
        try:
            self.robot.engine("trace_event", event="outcome",
                              data={"success": success, "notes": str(notes)[:400]})
        except Exception:
            pass


# ---------------------------------------------------------------------- NedVision's frame streams

def _viewer(name, host=None):
    """A separate viewer connection to the engine (frame waits must not hold the GUI's robot calls)."""
    from execution.connection import connect
    proxy = connect(host, name=name, quiet=True)
    if not getattr(proxy, "has_engine", False):
        raise RuntimeError("the perception engine is not running")
    return proxy


class EngineWristStream:
    """Same calls as camera_stream.RosCameraStream (is_live, wait_frame -> jpeg), from the engine."""

    def __init__(self, host=None, log=print):
        self.host, self.log = host, log
        self._proxy, self._live_t = None, 0.0
        self._lock = threading.Lock()

    def start(self):
        return self

    def stop(self):
        if self._proxy is not None:
            try:
                self._proxy.close_connection()
            except Exception:
                pass
            self._proxy = None

    def is_live(self):
        if time.time() - self._live_t < 1.5:
            return True
        try:
            with self._lock:
                if self._proxy is None:
                    self._proxy = _viewer("vision_gui.py#wrist", self.host)
                live = bool(self._proxy.engine("state")["cameras"].get("wrist", {}).get("live"))
            if live:
                self._live_t = time.time()
            return live
        except Exception:
            self._proxy = None
            return False

    def wait_frame(self, after_id, timeout=1.0):
        try:
            with self._lock:
                if self._proxy is None:
                    self._proxy = _viewer("vision_gui.py#wrist", self.host)
                jpeg, fid, t = self._proxy.engine("frame", camera="wrist", after_id=after_id, timeout=timeout)
        except Exception:
            self._proxy = None
            time.sleep(0.5)
            return None, after_id
        if jpeg is not None:
            self._live_t = time.time()
        return jpeg, fid


class EngineBoltCamera:
    """Same calls as bolt_camera.BoltCamera (start, stop, is_live, wait_frame -> BGR), from the engine."""

    def __init__(self, host=None, log=print, max_w=None):
        self.host, self.log, self.max_w = host, log, max_w
        self._proxy = None
        self.fps, self.error, self.index = 0.0, "", None
        self.width = self.height = None
        self.label = "Femto Bolt (via the perception engine)"
        self._live_t = 0.0

    def start(self):
        self._proxy = _viewer("vision_gui.py#bolt", self.host)
        st = self._proxy.engine("state")["cameras"].get("bolt")
        if st is None:
            raise RuntimeError("the engine is not running the Bolt")
        self.label = f"{st.get('label', 'Femto Bolt')} (via the perception engine)"
        return self

    def stop(self):
        if self._proxy is not None:
            try:
                self._proxy.close_connection()
            except Exception:
                pass
            self._proxy = None

    def is_live(self):
        return time.time() - self._live_t < 1.5

    def wait_frame(self, after_id=0, timeout=2.0):
        try:
            if self._proxy is None:
                self._proxy = _viewer("vision_gui.py#bolt", self.host)
            jpeg, fid, t = self._proxy.engine("frame", camera="bolt", after_id=after_id, timeout=timeout,
                                              max_w=self.max_w)
        except Exception as e:
            self.error, self._proxy = str(e), None
            time.sleep(0.5)
            return None, after_id
        if jpeg is None:
            return None, after_id
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        now = time.time()
        if self._live_t:
            inst = 1.0 / max(now - self._live_t, 1e-3)
            self.fps = inst if not self.fps else 0.85 * self.fps + 0.15 * inst
        self._live_t = now
        self.height, self.width = img.shape[:2]
        return img, fid
