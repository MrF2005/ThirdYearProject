#!/usr/bin/env python3
"""
Live computer vision GUI for the Ned2 camera, opened in your browser.

Nothing extra to install: uses pyniryo, opencv-python and numpy from ~/venvs/ned2 plus the
Python standard library. Served on http://localhost:8008 (only reachable from this Mac).

Usage:
    python3 vision_gui.py                              # robot at 10.30.18.12
    python3 vision_gui.py --host 10.30.18.12 --workspace Test_2
    python3 vision_gui.py --demo                       # no robot: replays ned2_test_output/raw.png
    python3 vision_gui.py --image data/frames          # no robot: replays an image or a folder
    python3 vision_gui.py --allow-move                 # adds 'Go to observation pose' (the arm moves)
    python3 vision_gui.py --image data/gui/snap_x/raw.png --mm-per-px 0.85   # replay with the size filter

Layers used:
    perception/vision.py   image processing for the live view (degrade, recover, markers, mask, shapes)
    perception.Perception  'Robot detect' and 'Repeat': the robot's own detection, as used by runTrials.py
    execution.Executor     'Go to observation pose' (only with --allow-move)

The arm never moves from the GUI unless you start with --allow-move and press that button.

Sharing the robot: the Ned2 serves one connection at a time.
  Recommended: run scripts/perception_engine.py first. It holds the connection; this GUI and the
  scripts (runTrials, recalibrate, diagnose) all connect through it, and the GUI can be closed
  or restarted without dropping the robot.
  Without the server: this GUI holds the connection itself and shares it with the scripts.
Either way: one controlling script at a time, and the GUI's move button is disabled while a
script is in control.

Live view during motion: frames come from the robot's ROS bridge (ws://<host>:9090, topic
/niryo_robot_vision/compressed_video_stream), which keeps streaming while the arm moves. If
the bridge can't be reached, frames come over TCP instead and pause during moves. The Robot
panel shows which ('frames via'). Use --stream tcp to force TCP.
Software degradation and recovery change only what this GUI's local pipeline sees. The robot's
own detection (Robot detect, runTrials.py) still uses the robot's own camera image.

Local detection (Workspace view): colour 'ALL' (default) finds red, green and blue pieces at
once with the tuned HSV values (perception/vision.py HSV_TUNED), one mask per colour, so touching
pieces of different colours stay separate. Same detector as runTrials.py --perception local
(vision.detect_objects): shape from a vote of extent, circle fill and circularity, a size filter
against the expected piece size, and touching same-colour pieces split by a watershed. Rejected
blobs are drawn grey with the reason.

Axes (A, or the Axes box next to Grid): x/y axes on every view, origin at the top-left, x to
the right, y down. Camera-based views are in camera pixels (each half of Split has its own
axes); the Workspace view (crop and mask) is in mm from the workspace's top-left corner when
the crop scale is known, crop pixels otherwise. The footer shows the cursor in the same units.
Drawn in the browser, in a margin around the image, so snapshots and recordings stay clean.

Perception engine (1 Dec 2026): when scripts/perception_engine.py is running (start_ned2.sh starts
it), NedVision is a viewer of the engine. Its wrist and Bolt frames come from the engine (the Bolt is
on automatically if the engine has it), its robot calls go through the engine, and the 'Perception
engine' panel shows the engine's own live detections, the last trial detection and the calibration id.
The sliders below still only change what NedVision draws (tuning); trials use the engine's pipeline.
Without the engine NedVision works as before (it opens its own streams; --bolt opens the Bolt).

Second camera (Orbbec Femto Bolt above the mat, added 1 Dec 2026): start with --bolt (without the engine).
    python3 vision_gui.py --bolt                          # Bolt found by its 4K mode, captured at 4K
    python3 vision_gui.py --bolt --bolt-res 1920x1080     # lighter on the Mac
    python3 vision_gui.py --image data/gui/snap_x/raw.png --mm-per-px 0.84 --bolt-image snapshots/bolt_live/x_raw.jpg
The Bolt runs the same local detector (its own HSV from configs/bolt_hsv.json, else the tuned values;
true piece sizes) on a crop warped to the same id-ordered workspace frame, so both cameras report
positions in the same workspace mm. Views 8 Bolt (camera, markers, detections), 9 Bolt workspace
(crop + mask, use it to tune the Bolt's HSV and save with 'Save sliders as Bolt HSV'), 0 Compare
(both workspaces side by side with each piece's accuracy score). The 'Cameras & accuracy score'
panel lists every piece with each camera's score (perception/scoring.py, over the last few frames)
and which camera a dual-perception pick would use (runTrials.py --perception dual).
Simulated degradation and recovery apply to the wrist camera only, unless 'Apply to the Bolt too'
is ticked (a simulated shadow is drawn in each image's own pixels, so it is not the same physical
shadow in both views; real lighting changes affect both).

Browser keys: 1-7 views, 8 Bolt, 9 Bolt workspace, 0 Compare, Space pause, S snapshot, R record, G grid,
A axes, P pick colour. Ctrl+C here to stop.
Outputs go to data/gui/.
"""
import argparse
import csv
import json
import math
import sys
import threading
import time
import traceback
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from pyniryo import NiryoRobot, ObjectColor, ObjectShape

from execution.connection import RobotBroker, broker_available, connect, engine_info
from perception_engine.detector import Perception
from perception_engine import pipeline, scoring
from perception_engine import vision as V
from perception_engine.profiles import (BOLT_SIZES_FILE, CROP_SHORT_PX, CROP_SHORT_PX_BOLT, PIECE_SIZE_MM,
                                        bolt_morph, load_bolt_hsv, load_piece_sizes, save_bolt_hsv)
from perception_engine.camera_stream import RosCameraStream

OUT_DIR = Path("data/gui")
VIEWS = ["camera", "processed", "markers", "workspace", "mask", "edges", "split", "bolt", "bolt_ws", "compare"]
BOLT_VIEWS = {"bolt", "bolt_ws", "compare"}     # drawn by the Bolt's frame loop
BOLT_VIEW_MAX_W = 1280                          # the Bolt view is shrunk to this width for the browser

DEFAULT_SETTINGS = {
    "view": "camera", "paused": False, "undistort": False, "workspace": "Test_2",
    # simulated degradation
    "deg_brightness": 1.0, "deg_shadow": 0.0, "deg_shadow_angle": 30, "deg_shadow_pos": 0.5,
    "deg_shadow_soft": 40, "deg_blur": 0, "deg_noise": 0,
    # recovery
    "rec_grayworld": False, "rec_retinex": False, "rec_clahe": False, "rec_clahe_clip": 2.0,
    "rec_gamma": 1.0,
    # colour threshold and local detection
    # colour "ALL" = red, green and blue at once (tuned HSV); a single colour uses the sliders
    "color": "ALL", "hsv_min": [15, 80, 75], "hsv_max": [160, 255, 255], "invert_hue": True,
    "morph": 5, "min_area": 150, "ignore_corners": True,
    "niryo_presets": False, "size_filter": True, "size_tol": 0.20, "split_touching": True,
    "repair": True,      # retry pieces the strict mask cut up (vision.repair_rejected), as the engine does
    # edges
    "canny_lo": 50, "canny_hi": 150,
    # second camera: apply the simulated degradation and recovery to the Bolt's frames too
    "bolt_deg_rec": False,
}
LIMITS = {
    "deg_brightness": (0.0, 3.0), "deg_shadow": (0.0, 1.0), "deg_shadow_angle": (0, 360),
    "deg_shadow_pos": (0.0, 1.0), "deg_shadow_soft": (1, 300), "deg_blur": (0, 31),
    "deg_noise": (0, 100), "rec_clahe_clip": (0.5, 10.0), "rec_gamma": (0.2, 3.0),
    "morph": (0, 31), "min_area": (0, 20000), "canny_lo": (0, 500), "canny_hi": (0, 500),
    "size_tol": (0.0, 1.0),
}


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def short(v):
    """'ObjectShape.SQUARE' -> 'SQUARE'."""
    return str(v).split(".")[-1] if v is not None else None


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def label(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    """Text on a dark box (an outline stroke changes glyph spacing in OpenCV 5, so avoid it)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    x0, y0 = max(0, x - 3), max(0, y - th - 4)
    x1, y1 = min(img.shape[1], x + tw + 3), min(img.shape[0], y + base + 2)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(img.dtype)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)



def axis_panel(x0, w, h, unit="px", per_px=1.0):
    """One panel of a view for the browser's x/y axes: left edge and size in view pixels, the unit,
    and how many units one view pixel is."""
    return {"x0": int(x0), "w": int(w), "h": int(h), "unit": unit, "per_px": float(per_px)}


# ---------------------------------------------------------------------------------- sources


def robot_blob(crop, rd, max_gap_px=12):
    """Contour on the crop that matches the robot's detection: a blob in the robot's reported
    colour that contains (or lies within max_gap_px of) the robot's workspace-relative point."""
    colour = str(rd.get("color", "")).upper()
    preset = V.HSV_TUNED.get(colour) or V.HSV_PRESETS.get(colour)
    if crop is None or preset is None:
        return None
    lo, hi, inv = preset
    mask = V.hsv_mask(crop, lo, hi, inv, 5)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    ch, cw = crop.shape[:2]
    pt = (float(rd["rel"][0] * cw), float(rd["rel"][1] * ch))
    best, best_d = None, -max_gap_px
    for c in contours:
        d = cv2.pointPolygonTest(c, pt, True)   # >0 inside, <0 distance outside
        if d >= best_d:
            best, best_d = c, d
    return best


class ImageSource:
    """Replays an image (or a folder of images) as if it were the camera."""
    is_robot = False
    host = None

    def __init__(self, path, fps):
        p = Path(path)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")) \
            if p.is_dir() else [p]
        self.frames = [img for img in (cv2.imread(str(f)) for f in files) if img is not None]
        if not self.frames:
            sys.exit(f"No readable images at {path}")
        self.label = f"replay: {p.name} ({len(self.frames)} frame{'s' * (len(self.frames) != 1)})"
        self.period, self.i, self.t_next = 1.0 / fps, 0, time.time()

    def grab(self, app):
        delay = self.t_next - time.time()
        if delay > 0:
            time.sleep(delay)
        self.t_next = max(self.t_next + self.period, time.time())
        self.i += 1
        return self.frames[(self.i - 1) % len(self.frames)].copy()


class RobotSource:
    is_robot = True

    def __init__(self, host):
        self.host = host
        self.label = f"robot {host}"
        self.stream = None          # RosCameraStream, set in main() unless --stream tcp
        self.last_id = 0

    def grab(self, app):
        st = self.stream
        if st is not None and st.is_live():
            jpeg, fid = st.wait_frame(self.last_id, timeout=1.0)
            if jpeg is not None:
                self.last_id = fid
                app.robot_info["frames"] = ("perception engine (ROS bridge, live while moving)"
                                            if type(st).__name__ == "EngineWristStream" else "ROS bridge (live while moving)")
                app.ensure_robot_async()     # TCP side for status and detection, never blocks frames
                img = V.decode_jpeg(jpeg)
                if img is not None:
                    return img
        app.robot_info["frames"] = "TCP (pauses while moving)"
        robot = app.ensure_robot()
        with app.lock:
            raw = robot.get_img_compressed()
        img = V.decode_jpeg(raw)
        if img is None:
            raise RuntimeError("camera frame could not be decoded")
        return img


class BoltImageCamera:
    """Replays an image (or folder) as if it were the Femto Bolt (--bolt-image), for testing offline.
    Same calls NedVision makes on perception.bolt_camera.BoltCamera."""

    def __init__(self, path, fps=5.0):
        p = Path(path)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")) if p.is_dir() else [p]
        self.frames = [img for img in (cv2.imread(str(f)) for f in files) if img is not None]
        if not self.frames:
            sys.exit(f"No readable Bolt images at {path}")
        self.height, self.width = self.frames[0].shape[:2]
        self.label = f"Bolt replay: {p.name} ({len(self.frames)} frame{'s' * (len(self.frames) != 1)})"
        self.period, self.i, self.fps, self.error, self.index = 1.0 / fps, 0, fps, "", None

    def start(self):
        return self

    def stop(self):
        pass

    def is_live(self):
        return True

    def wait_frame(self, after_id=0, timeout=2.0):
        time.sleep(self.period)
        self.i += 1
        return self.frames[(self.i - 1) % len(self.frames)].copy(), self.i


# ---------------------------------------------------------------------------------- app

class VisionApp:
    def __init__(self, args, source):
        self.args, self.source = args, source
        self.settings = json.loads(json.dumps(DEFAULT_SETTINGS))
        self.settings["workspace"] = args.workspace
        self.settings_lock = threading.Lock()
        self.lock = threading.RLock()        # the pyniryo socket takes one request at a time
        self.stop = threading.Event()
        self.rng = np.random.default_rng(0)

        self.robot = None
        self.next_connect = 0.0
        self.robot_info = {"connected": False, "host": source.host}
        self.intrinsics = None
        self.ratio = args.ratio or 1.0
        self.mm_per_px = args.mm_per_px      # crop scale for the size filter (read from the robot)
        self.piece_sizes = load_piece_sizes()  # configs/piece_sizes.json from calibrate_sizes.py

        self.cond = threading.Condition()
        self.jpeg, self.frame_id = None, 0
        self.stats, self.view_meta, self.last = {}, {}, {}
        self.fps, self.t_prev = 0.0, None
        self.logs = deque(maxlen=80)

        self.robot_detection = None
        self.repeat = {"running": False, "done": 0, "total": 0, "summary": None, "file": None}
        self.recorder = self.record_path = self.record_size = None
        self.last_saved = None
        self.busy = None
        self.script = None
        self._connecting = False

        # second camera (Femto Bolt), set in main() with --bolt / --bolt-image
        self.bolt = None
        self.bolt_crop_px = getattr(args, "bolt_crop", CROP_SHORT_PX_BOLT)
        self.bolt_hsv = load_bolt_hsv()                     # configs/bolt_hsv.json over HSV_TUNED
        self.bolt_sizes = load_piece_sizes(BOLT_SIZES_FILE)  # {} -> true piece sizes
        self.bolt_last, self.bolt_stats = {}, {"enabled": False}
        # 8 Dec 2026: the Bolt's last good marker centres (in memory only): the prior that stops keyboard keys
        # being taken for markers, and held for frames where a marker is hidden by the arm
        self.bolt_mcache = pipeline.MarkerCache()
        self.bolt_marker_r = 20
        self.wrist_last = {}
        self.scoreboard = scoring.ScoreBoard(window=8)
        self.scores, self.scores_t = [], 0.0
        from perception_engine.profiles import wrist_profile
        self.wrist_profile = wrist_profile()
        self.engine_state = None             # the perception engine's state, if it is running

    # ---- utilities
    def log(self, msg):
        line = f"{datetime.now():%H:%M:%S}  {msg}"
        self.logs.append(line)
        print(line, flush=True)

    def set_script(self, name):
        """Called by the broker when a script starts or stops using the shared connection."""
        self.script = name
        self.busy = f"Script in control: {name}" if name else None

    def get_settings(self):
        with self.settings_lock:
            return json.loads(json.dumps(self.settings))

    def update_settings(self, patch):
        with self.settings_lock:
            for k, v in patch.items():
                if k not in DEFAULT_SETTINGS:
                    continue
                default = DEFAULT_SETTINGS[k]
                try:
                    if k in LIMITS:
                        lo, hi = LIMITS[k]
                        v = min(max(float(v), lo), hi)
                        v = int(round(v)) if isinstance(default, int) else v
                    elif k in ("hsv_min", "hsv_max"):
                        v = [int(min(max(float(x), 0), 179 if i == 0 else 255)) for i, x in enumerate(v[:3])]
                    elif isinstance(default, bool):
                        v = bool(v)
                    elif k == "view" and v not in VIEWS:
                        continue
                    elif k == "color" and v not in list(V.HSV_PRESETS) + ["ALL", "CUSTOM"]:
                        continue
                    elif k == "workspace":
                        v = str(v)[:30]
                except (TypeError, ValueError, IndexError):
                    continue
                self.settings[k] = v
        if "workspace" in patch and self.robot is not None:
            threading.Thread(target=self.refresh_ratio, daemon=True).start()

    # ---- robot connection
    def ensure_robot(self):
        if self.robot is not None:
            return self.robot
        if time.time() < self.next_connect:
            raise ConnectionError("waiting to reconnect")
        self.next_connect = time.time() + 3.0
        host = self.source.host
        self.log(f"Connecting to {host}:40001 ...")
        with self.lock:
            try:
                robot = connect(host)   # through the perception engine if it is running
            except Exception as e:
                self.robot_info.update(connected=False, error=str(e))
                self.log(f"Could not connect: {e}. Retrying every 3 s (check: nc -vz {host} 40001)")
                raise ConnectionError(str(e))
            self.robot = robot
            info = {"connected": True, "host": host, "error": ""}
            try:
                info["workspaces"] = robot.get_workspace_list()
            except Exception as e:
                self.log(f"Could not list workspaces: {e}")
            try:
                info["camera_params"] = list(robot.get_image_parameters())
            except Exception as e:
                self.log(f"Could not read camera parameters: {e}")
            try:
                mtx, dist = robot.get_camera_intrinsics()
                self.intrinsics = (np.array(mtx, np.float64), np.array(dist, np.float64))
                info["intrinsics"] = {"fx": mtx[0][0], "fy": mtx[1][1], "cx": mtx[0][2], "cy": mtx[1][2]}
            except Exception as e:
                self.log(f"Could not read camera intrinsics: {e}")
        self.robot_info.update(info)
        self.log(f"Connected. Workspaces on robot: {info.get('workspaces')}")
        self.refresh_ratio()
        self.poll_status()
        return robot

    def ensure_robot_async(self):
        """Connect the TCP side in the background, so a slow connect never stalls the live view."""
        if self.robot is not None or self._connecting or time.time() < self.next_connect:
            return
        self._connecting = True

        def run():
            try:
                self.ensure_robot()
            except Exception:
                pass
            finally:
                self._connecting = False

        threading.Thread(target=run, daemon=True).start()

    def drop_robot(self, reason):
        if self.robot is not None:
            self.log(f"Robot connection lost: {reason}")
            try:
                with self.lock:
                    self.robot.close_connection()
            except Exception:
                pass
        self.robot = None
        self.robot_info.update(connected=False, error=str(reason))

    def refresh_ratio(self):
        if self.robot is None:
            return
        ws = self.get_settings()["workspace"]
        try:
            with self.lock:
                spaces = self.robot.get_workspace_list() or []
                self.robot_info["workspaces"] = spaces
                if ws not in spaces:
                    self.robot_info["ratio"] = None
                    self.log(f"Workspace '{ws}' is not on the robot")
                    return
                robot_ratio = float(self.robot.get_workspace_ratio(ws))
            self.robot_info["ratio"] = robot_ratio
            if not self.args.ratio:
                self.ratio = robot_ratio
            self.log(f"Workspace {ws}: ratio {robot_ratio:.3f}")
        except Exception as e:
            self.log(f"Could not read workspace ratio: {e}")
            return
        if self.args.mm_per_px:
            return
        try:
            # Same measurement as LocalPerception: robot coordinates of the crop corners.
            with self.lock:
                rel = lambda x, y: self.robot.get_target_pose_from_rel(ws, 0.0, x, y, 0.0)
                p00, p10, p01 = rel(0.0, 0.0), rel(1.0, 0.0), rel(0.0, 1.0)
            dist = lambda a, b: math.hypot(a.x - b.x, a.y - b.y)
            short_mm = min(dist(p00, p10), dist(p00, p01)) * 1000.0
            self.mm_per_px = short_mm / CROP_SHORT_PX
            self.robot_info["mm_per_px"] = self.mm_per_px
            self.log(f"Workspace {ws}: short side {short_mm:.1f} mm, {self.mm_per_px:.3f} mm/px (size filter on)")
        except Exception as e:
            self.log(f"Could not measure mm/px ({e}): size filter off")

    def poll_status(self):
        robot = self.robot
        if robot is None:
            return
        try:
            with self.lock:
                hw = robot.get_hardware_status()
                learning = robot.get_learning_mode()
                tool = robot.get_current_tool_id()
            self.robot_info.update(calibration_needed=bool(hw.calibration_needed),
                                   rpi_temperature=hw.rpi_temperature, hw_error=hw.error_message or "",
                                   motor_errors=any(hw.hardware_errors or []),
                                   learning_mode=bool(learning), tool=short(tool), status_time=time.time())
        except Exception as e:
            self.log(f"Status poll failed: {e}")

    def status_loop(self):
        n = 0
        while not self.stop.wait(1.0):
            self.poll_engine()
            n += 1
            if n % 3:
                continue
            self.poll_clients()
            if self.robot is not None and not self.repeat["running"] and not self.busy:
                self.poll_status()

    def poll_engine(self):
        """The perception engine's state (cameras, robot, live pieces, last detection), once a second."""
        robot = self.robot
        if robot is None or not getattr(robot, "has_engine", False):
            self.engine_state = None
            return
        try:
            with self.lock:
                self.engine_state = robot.engine("state")
        except Exception as e:
            self.engine_state = {"error": str(e)}

    def poll_clients(self):
        """Through the perception engine: show which script (if any) is in control."""
        robot = self.robot
        if robot is None or not hasattr(robot, "broker_clients"):
            return
        try:
            with self.lock:
                others = [c for c in robot.broker_clients() if c != "vision_gui.py"]
        except Exception:
            return
        if others:
            self.busy = f"Script in control: {others[0]}"
        elif self.busy and self.busy.startswith("Script in control"):
            self.busy = None

    # ---- frame loop
    def grab_loop(self):
        raw, grab_ms = None, 0.0
        while not self.stop.is_set():
            s = self.get_settings()
            if s["paused"] and raw is not None:
                time.sleep(0.08)        # frozen frame: keep re-processing so sliders still apply
            else:
                try:
                    t0 = time.time()
                    raw = self.source.grab(self)
                    t1 = time.time()
                    grab_ms = (t1 - t0) * 1000
                    if self.t_prev is not None:
                        inst = 1.0 / max(t1 - self.t_prev, 1e-3)
                        self.fps = inst if not self.fps else 0.85 * self.fps + 0.15 * inst
                    self.t_prev = t1
                except ConnectionError:
                    time.sleep(0.5)
                    continue
                except Exception as e:
                    if self.source.is_robot:
                        self.drop_robot(e)
                    else:
                        self.log(f"Frame error: {e}")
                    time.sleep(1.0)
                    continue
            if raw is None:
                continue
            try:
                self.process(raw, s, grab_ms)
            except Exception as e:
                self.log(f"Processing error: {e}")
                traceback.print_exc()
                time.sleep(0.3)

    def process(self, raw, s, grab_ms):
        t0 = time.time()
        cam = cv2.undistort(raw, *self.intrinsics) if s["undistort"] and self.intrinsics else raw
        img = V.recover(V.degrade(cam, s, self.rng), s)
        # same markers (sub-pixel) and warp as the perception engine's wrist profile
        ordered, cands = pipeline.find_markers(img, self.wrist_profile, self.ratio)
        crop = V.warp_workspace_px(img, ordered, self.ratio, CROP_SHORT_PX)[0] if ordered else None
        crop_mask, dets = self.detect(crop, s) if crop is not None else (None, [])
        self.wrist_last = {"crop": crop, "dets": dets, "mask": crop_mask, "time": time.time()}
        if self.bolt is not None:      # accuracy score needs a history of the wrist camera too
            ws_mm = self.mm_per_px * CROP_SHORT_PX if self.mm_per_px else None
            self.scoreboard.update("wrist", crop, dets, self.mm_per_px,
                                   V.marker_quad_px_per_mm(ordered, ws_mm, self.ratio) if ordered else None,
                                   self.hsv_table(s), self.expected_mm, s["size_tol"])
        # Bolt views are drawn and published by bolt_loop(); this loop still keeps its results fresh
        view = None if s["view"] in BOLT_VIEWS else self.render(s, cam, img, ordered, cands, crop, crop_mask, dets)

        stats = V.image_stats(img)
        stats.update({
            "width": raw.shape[1], "height": raw.shape[0],
            "fps": self.fps, "grab_ms": grab_ms, "proc_ms": (time.time() - t0) * 1000,
            "brightness_raw": float(cv2.cvtColor(cam, cv2.COLOR_BGR2GRAY).mean()),
            "markers_found": len(cands), "workspace_ok": crop is not None,
            "detections": [{k: v for k, v in d.items() if k not in ("contour", "centre_px")} for d in dets],
        })
        if view is not None:
            stats.update(view_w=view.shape[1], view_h=view.shape[0])
        with self.cond:
            self.last = {"raw": raw, "processed": img, "view": view if view is not None else self.last.get("view"),
                         "crop": crop, "mask": crop_mask, "settings": s}
            self.stats = stats
        if view is not None:
            self.publish(view)

    def publish(self, view):
        """Send a rendered view to the browser (and the recorder, if recording)."""
        ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if self.recorder is not None:
            try:
                size = (view.shape[1], view.shape[0])
                self.recorder.write(view if size == self.record_size else cv2.resize(view, self.record_size))
            except Exception as e:
                self.log(f"Recording error: {e}")
        with self.cond:
            if ok:
                self.jpeg = buf.tobytes()
            self.frame_id += 1
            self.cond.notify_all()

    # ---- second camera (Femto Bolt)
    def bolt_mm_per_px(self):
        """Bolt crop scale: the same workspace (measured through the robot) over a bigger crop."""
        return self.mm_per_px * CROP_SHORT_PX / self.bolt_crop_px if self.mm_per_px else None

    def bolt_expected_mm(self, colour, shape):
        return self.bolt_sizes.get(f"{colour}_{shape}", PIECE_SIZE_MM.get(shape, 38.5))

    def bolt_hsv_table(self, s):
        """Like hsv_table(), but ALL uses the Bolt's own thresholds (single colours use the sliders,
        so the sliders can be tuned on the Bolt workspace view and saved)."""
        if s["color"] == "ALL":
            src = V.HSV_PRESETS if s["niryo_presets"] else self.bolt_hsv
            return {c: src[c] for c in V.DETECT_COLOURS}
        return {s["color"]: (s["hsv_min"], s["hsv_max"], s["invert_hue"])}

    def bolt_loop(self):
        last_id, raw = 0, None
        while not self.stop.is_set():
            s = self.get_settings()
            if s["paused"] and raw is not None:
                time.sleep(0.08)
            else:
                frame, fid = self.bolt.wait_frame(last_id, timeout=1.0)
                if frame is None:
                    self.bolt_stats.update(live=False, error=getattr(self.bolt, "error", "") or "no frames")
                    if s["view"] in BOLT_VIEWS:
                        self.publish(self.placeholder("Femto Bolt: waiting for frames..."))
                    continue
                last_id, raw = fid, frame
            try:
                self.process_bolt(raw, s)
            except Exception as e:
                self.log(f"Bolt processing error: {e}")
                traceback.print_exc()
                time.sleep(0.3)

    def process_bolt(self, raw, s):
        t0 = time.time()
        img = V.recover(V.degrade(raw, s, self.rng), s) if s["bolt_deg_rec"] else raw
        ordered, cands, scale, markers_src, markers_why = self.bolt_markers(img)
        crop, H = V.warp_workspace_px(img, ordered, self.ratio, self.bolt_crop_px) if ordered else (None, None)
        mm = self.bolt_mm_per_px()
        table = self.bolt_hsv_table(s)
        k = self.bolt_crop_px / CROP_SHORT_PX
        dets, mask = [], None
        if crop is not None:
            morph = (int(round(s["morph"] * k)) | 1) if s["morph"] > 1 else s["morph"]
            masks, dets = V.detect_objects(
                crop, table, mm_per_px=mm if s["size_filter"] else None, expected_mm=self.bolt_expected_mm,
                tolerance=s["size_tol"], morph=morph, min_area_px=s["min_area"] * k * k,
                ignore_corners=s["ignore_corners"], split=s["split_touching"],
                repair=s.get("repair", True) and s["size_filter"])
            mask = V.combined_mask_bgr(masks) if len(masks) > 1 else next(iter(masks.values()))
        ws_mm = self.mm_per_px * CROP_SHORT_PX if self.mm_per_px else None
        px_mm = V.marker_quad_px_per_mm(ordered, ws_mm, self.ratio) if ordered and ws_mm else None
        self.scoreboard.update("bolt", crop, dets, mm, px_mm, table, self.bolt_expected_mm, s["size_tol"])
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.bolt_last = {"raw": raw, "processed": img, "ordered": ordered, "cands": cands, "crop": crop,
                          "mask": mask, "dets": dets, "H": H, "time": time.time()}
        self.bolt_stats = {
            "enabled": True, "live": True, "label": self.bolt.label, "error": "",
            "width": raw.shape[1], "height": raw.shape[0], "fps": getattr(self.bolt, "fps", 0.0),
            "proc_ms": (time.time() - t0) * 1000, "workspace_ok": crop is not None,
            "markers_found": sum(1 for m in cands if getattr(m, "rejected", None) is None),
            "markers_rejected": sum(1 for m in cands if getattr(m, "rejected", None)),
            "markers_src": markers_src, "markers_why": markers_why,
            "marker_scale": scale, "keystone": V.keystone(ordered), "px_per_mm": px_mm, "mm_per_px": mm,
            "crop_px": self.bolt_crop_px, "brightness": float(grey.mean()),
            "clipped": float((img.max(axis=2) >= 250).mean()),
            "hsv_source": "Niryo presets" if s["niryo_presets"] and s["color"] == "ALL" else
            ("sliders" if s["color"] != "ALL" else "Bolt HSV"),
            "detections": [{k2: v for k2, v in d.items() if k2 not in ("contour", "centre_px")} for d in dets],
        }
        if time.time() - self.scores_t > 0.25:       # scoring every frame is wasteful
            self.scores, self.scores_t = self.scoreboard.table(), time.time()
        if s["view"] in BOLT_VIEWS:
            self.publish(self.render_bolt(s))

    def bolt_markers(self, img):
        """The Bolt's 4 workspace markers (8 Dec 2026): (ordered, cands, scale, source, reason).

        The last good corners are the prior, so a set of marker-like blobs far from them (keyboard keys)
        is refused. If this frame has no valid set but the saved corners still match the image (the camera
        has not moved), they are held (source "held"); if they no longer match, the search runs afresh."""
        c, info = self.bolt_mcache, {}
        prior = c.pts if c.ready(img) else None
        ordered, cands, scale = V.find_workspace_any_scale(img, self.ratio, prior=prior, info=info)
        src = "found" if ordered else None
        if ordered is None and prior is not None:
            ok, _ = c.check(img)
            if ok:
                ordered = [V.FullResMarker(x, y, self.bolt_marker_r, "held") for x, y in c.pts]
                src = "held"
            else:
                ordered, cands, scale = V.find_workspace_any_scale(img, self.ratio, info=info)
                src = "found (camera moved)" if ordered else None
        if src and src.startswith("found"):
            c.update(img, ordered)
            self.bolt_marker_r = int(np.median([m.radius for m in ordered]))
        return ordered, cands, scale, src, (None if ordered else info.get("reason"))

    def placeholder(self, text, w=960, h=480):
        out = np.full((h, w, 3), 24, np.uint8)
        label(out, text, (20, h // 2), 0.6, (180, 180, 180))
        self.view_meta = {"view": "placeholder", "panels": [], "out_w": w, "out_h": h}
        return out

    def score_label(self, camera, d, mm_per_px, crop_shape):
        """This camera's accuracy score for detection d, from the scoreboard rows (or None)."""
        if not mm_per_px:
            return None
        x, y = scoring.workspace_mm(d, crop_shape, mm_per_px)
        for row in self.scores:
            e = row["cams"].get(camera)
            if e and e["pos_mm"] and e["color"] == d["color"] and e["shape"] == d["shape"] \
                    and math.hypot(e["pos_mm"][0] - x, e["pos_mm"][1] - y) <= scoring.AGREE_MM:
                return e["score"], row["best"] == camera and len(row["cams"]) > 1
        return None

    def render_bolt(self, s):
        b, v = self.bolt_last, s["view"]
        if not b:
            return self.placeholder("Femto Bolt: no frame processed yet")
        if v == "bolt_ws":
            meta = {"view": v}
            if b["crop"] is None:
                out = self.placeholder("Bolt: workspace not found - all 4 markers must be visible (id-ordered)")
                return out
            out = self.render_workspace(s, b["crop"], b["mask"], b["dets"], meta, mm_per_px=self.bolt_mm_per_px(),
                                        robot_overlay=False, title="Bolt", camera="bolt")
            meta.update(out_w=int(out.shape[1]), out_h=int(out.shape[0]))
            self.view_meta = meta
            return out
        if v == "compare":
            return self.render_compare(s)
        # "bolt": the camera image with markers, workspace outline and detections mapped back
        img = b["processed"]
        h, w = img.shape[:2]
        k = min(1.0, BOLT_VIEW_MAX_W / w)
        out = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
        for m in b["cands"]:
            # 8 Dec 2026: refused candidates (keyboard keys, ...) in grey with a cross, valid ones in red
            c = (int(m.cx_f * k), int(m.cy_f * k))
            if getattr(m, "rejected", None):
                r = max(2, int(m.radius * k))
                cv2.circle(out, c, r, (130, 130, 130), 1)
                cv2.line(out, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), (130, 130, 130), 1)
                cv2.line(out, (c[0] - r, c[1] + r), (c[0] + r, c[1] - r), (130, 130, 130), 1)
            else:
                cv2.circle(out, c, max(2, int(m.radius * k)), (0, 0, 255), 2)
        if b["ordered"]:
            pts = np.array([[m.cx_f * k, m.cy_f * k] for m in b["ordered"]], np.int32)
            cv2.polylines(out, [pts], True, (0, 220, 255), 1, cv2.LINE_AA)
            for i, (px, py) in enumerate(pts):
                cv2.circle(out, (int(px), int(py)), max(3, int(b["ordered"][i].radius * k)), (0, 200, 0), 2)
                label(out, str(i + 1), (px + 6, py - 14), 0.8, (0, 230, 0), 2)
        if b["H"] is not None and b["dets"]:
            Hinv = np.linalg.inv(b["H"])
            mm = self.bolt_mm_per_px()
            for d in sorted(b["dets"], key=lambda d: d["ok"]):
                cnt = cv2.perspectiveTransform(d["contour"].reshape(-1, 1, 2).astype(np.float32), Hinv) * k
                cnt = cnt.astype(np.int32)
                if not d["ok"]:
                    cv2.drawContours(out, [cnt], -1, (150, 150, 150), 1, cv2.LINE_AA)
                    continue
                col = V.DRAW_BGR.get(d["color"], (255, 160, 0))
                cv2.drawContours(out, [cnt], -1, col, 2, cv2.LINE_AA)
                sc = self.score_label("bolt", d, mm, b["crop"].shape)
                bx, by, _, _ = cv2.boundingRect(cnt)
                label(out, f"{d['color'].lower()} {d['shape'].lower()}" + (f" {sc[0]:.0f}" if sc else ""),
                      (bx, max(14, by - 6)), 0.45, col)
        st = self.bolt_stats
        ks = st.get("keystone")
        src = st.get("markers_src") or ""
        txt = (f"Femto Bolt {w}x{h} | workspace {'OK' if b['ordered'] else 'NOT found'}"
               + (" (held: a marker is hidden)" if src == "held" else "")
               + f" ({st.get('markers_found', 0)} markers, {st.get('markers_rejected', 0)} refused)"
               + (f" - {st['markers_why']}" if not b["ordered"] and st.get("markers_why") else "")
               + (f" | tilt {100 * ks:.0f}%" if ks is not None else "")
               + (f" | {st['px_per_mm']:.2f} px/mm" if st.get("px_per_mm") else ""))
        label(out, txt, (10, out.shape[0] - 12), 0.55, (0, 230, 0) if b["ordered"] else (60, 80, 255))
        oh, ow = out.shape[:2]
        self.view_meta = {"view": v, "panels": [axis_panel(0, ow, oh, "px", 1.0 / k)], "out_w": ow, "out_h": oh}
        return out

    def render_compare(self, s):
        """Wrist and Bolt workspaces side by side, every accepted piece labelled with its score."""
        H = 480
        halves = []
        for cam, data, mm, title in (("wrist", self.wrist_last, self.mm_per_px, "wrist camera"),
                                     ("bolt", self.bolt_last, self.bolt_mm_per_px(), "Femto Bolt")):
            crop = data.get("crop") if data else None
            if crop is None:
                half = np.full((H, H, 3), 24, np.uint8)
                label(half, f"{title}: no workspace", (20, H // 2), 0.6, (180, 180, 180))
                halves.append(half)
                continue
            ch, cw = crop.shape[:2]
            kk = H / ch
            half = cv2.resize(crop, (int(round(cw * kk)), H), interpolation=cv2.INTER_LINEAR)
            for d in data["dets"]:
                if not d["ok"]:
                    continue
                cnt = (d["contour"] * kk).astype(np.int32)
                col = V.DRAW_BGR.get(d["color"], (255, 160, 0))
                sc = self.score_label(cam, d, mm, crop.shape)
                cv2.drawContours(half, [cnt], -1, col, 4 if (sc and sc[1]) else 2, cv2.LINE_AA)
                p = (int(d["centre_px"][0] * kk), int(d["centre_px"][1] * kk))
                cv2.drawMarker(half, p, (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
                if sc:
                    label(half, f"{sc[0]:.0f}" + (" pick" if sc[1] else ""), (p[0] - 16, p[1] - 12), 0.6,
                          (120, 255, 120) if sc[1] else (235, 235, 235), 2 if sc[1] else 1)
            label(half, title, (8, 22), 0.6, (0, 220, 255))
            halves.append(half)
        out = cv2.hconcat([halves[0], np.full((H, 4, 3), 40, np.uint8), halves[1]])
        label(out, "number = accuracy score for that piece in that camera; thick outline + 'pick' = camera "
                   "a dual pick would use", (8, H - 10), 0.42, (220, 220, 220))
        w0 = halves[0].shape[1]
        self.view_meta = {"view": "compare", "out_w": int(out.shape[1]), "out_h": H, "panels": [
            axis_panel(0, w0, H, "mm" if self.mm_per_px else "px",
                       (self.mm_per_px * CROP_SHORT_PX / H) if self.mm_per_px else 1.0),
            axis_panel(w0 + 4, halves[1].shape[1], H, "mm" if self.mm_per_px else "px",
                       (self.mm_per_px * CROP_SHORT_PX / H) if self.mm_per_px else 1.0)]}
        return out

    def hsv_table(self, s):
        """{colour: (hsv_min, hsv_max, invert)} for the current colour setting."""
        if s["color"] == "ALL":
            src = V.HSV_PRESETS if s["niryo_presets"] else V.HSV_TUNED
            return {c: src[c] for c in V.DETECT_COLOURS}
        return {s["color"]: (s["hsv_min"], s["hsv_max"], s["invert_hue"])}

    def expected_mm(self, colour, shape):
        return self.piece_sizes.get(f"{colour}_{shape}", PIECE_SIZE_MM.get(shape, 38.5))

    def detect(self, crop, s):
        """Local detection on the crop (vision.detect_objects, as runTrials.py --perception local)."""
        masks, dets = V.detect_objects(
            crop, self.hsv_table(s), mm_per_px=self.mm_per_px if s["size_filter"] else None,
            expected_mm=self.expected_mm, tolerance=s["size_tol"], morph=s["morph"],
            min_area_px=s["min_area"], ignore_corners=s["ignore_corners"], split=s["split_touching"],
            repair=s.get("repair", True) and s["size_filter"])
        mask = V.combined_mask_bgr(masks) if len(masks) > 1 else next(iter(masks.values()))
        return mask, dets

    # ---- views
    def render(self, s, cam, img, ordered, cands, crop, crop_mask, dets):
        v, (h, w) = s["view"], img.shape[:2]
        meta = {"view": v}
        if v == "camera":
            out = cam.copy()
        elif v == "processed":
            out = img.copy()
        elif v == "split":
            left, right = cam.copy(), img.copy()
            label(left, "camera", (10, 24))
            label(right, "processed (local pipeline input)", (10, 24))
            out = cv2.hconcat([left, right])
        elif v == "markers":
            out = img.copy()
            for m in cands:
                cv2.circle(out, m.get_center(), m.get_radius(), (0, 0, 255), 2)
            if ordered:
                cv2.polylines(out, [np.array([m.get_center() for m in ordered], np.int32)], True,
                              (0, 220, 255), 1, cv2.LINE_AA)
                for i, m in enumerate(ordered):
                    cx, cy = m.get_center()
                    cv2.circle(out, (cx, cy), m.get_radius(), (0, 200, 0), 2)
                    label(out, str(i + 1), (cx + 6, cy - 14), 0.8, (0, 230, 0), 2)
            label(out, f"{len(cands)} marker candidates - workspace {'OK' if ordered else 'NOT found'}",
                  (10, h - 12), 0.55, (0, 230, 0) if ordered else (60, 80, 255))
        elif v == "workspace":
            out = self.render_workspace(s, crop, crop_mask, dets, meta)
        elif v == "mask":
            masks = {c: V.hsv_mask(img, lo, hi, inv, s["morph"]) for c, (lo, hi, inv) in self.hsv_table(s).items()}
            out = V.combined_mask_bgr(masks) if len(masks) > 1 else \
                cv2.cvtColor(next(iter(masks.values())), cv2.COLOR_GRAY2BGR)
            frac = float(np.mean(np.any(np.stack([m > 0 for m in masks.values()]), axis=0)))
            if ordered:
                cv2.polylines(out, [np.array([m.get_center() for m in ordered], np.int32)], True,
                              (0, 200, 255), 2, cv2.LINE_AA)
            label(out, f"{s['color']} mask: {100 * frac:.1f}% of frame (yellow outline = workspace)",
                  (10, 24), 0.55, (0, 220, 255))
        elif v == "edges":
            e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), int(s["canny_lo"]), int(s["canny_hi"]))
            out = cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)
        else:
            out = img.copy()
        if "panels" not in meta:      # render_workspace sets its own (mm on the crop)
            oh, ow = out.shape[:2]
            meta["panels"] = [axis_panel(0, w, h), axis_panel(w, w, h)] if v == "split" else [axis_panel(0, ow, oh)]
        meta.update(out_w=int(out.shape[1]), out_h=int(out.shape[0]))
        self.view_meta = meta
        return out

    def render_workspace(self, s, crop, crop_mask, dets, meta, mm_per_px=None, robot_overlay=True, title="",
                         camera="wrist"):
        """Crop with detections | mask. Defaults draw the wrist camera; the Bolt passes its own scale,
        no robot overlay, a title and camera="bolt" (pieces then show the Bolt's accuracy score)."""
        H = 480
        mmpp = self.mm_per_px if mm_per_px is None else mm_per_px
        if crop is None:
            out = np.full((H, 960, 3), 24, np.uint8)
            label(out, "Workspace not found: all 4 markers must be visible (see Markers view)",
                  (20, H // 2), 0.6, (180, 180, 180))
            meta["panels"] = []
            return out
        ch, cw = crop.shape[:2]
        k = H / ch
        W = int(round(cw * k))
        big = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
        for q in (0.25, 0.5, 0.75):
            cv2.line(big, (int(W * q), 0), (int(W * q), H), (90, 90, 90), 1)
            cv2.line(big, (0, int(H * q)), (W, int(H * q)), (90, 90, 90), 1)
        for d in sorted(dets, key=lambda d: d["ok"]):          # rejected first, so accepted draw on top
            cnt = (d["contour"] * k).astype(np.int32)
            p = (int(d["centre_px"][0] * k), int(d["centre_px"][1] * k))
            if not d["ok"]:
                cv2.drawContours(big, [cnt], -1, (150, 150, 150), 1, cv2.LINE_AA)
                label(big, f"x {d['color'].lower()} {d['reason'].split(' (')[0]}", (p[0] - 30, p[1] + 4),
                      0.4, (190, 190, 190))
                continue
            col = V.DRAW_BGR.get(d["color"], (255, 160, 0))
            cv2.drawContours(big, [cnt], -1, col, 3, cv2.LINE_AA)
            cv2.drawMarker(big, p, (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            if d["shape"] == "SQUARE":    # orientation only means something for squares
                a = math.radians(d["angle_deg"])
                cv2.arrowedLine(big, p, (int(p[0] + 26 * math.cos(a)), int(p[1] + 26 * math.sin(a))), (255, 255, 255), 1)
            bx, by, bw, bh = cv2.boundingRect(cnt)     # labels above and below the piece
            x0 = max(4, min(bx, W - 170))
            sc = self.score_label(camera, d, mmpp, crop.shape) if self.bolt is not None else None
            label(big, f"#{d['id']} {d['color']} {d['shape']} {d['votes']}/3" + (f"  score {sc[0]:.0f}" if sc else ""),
                  (x0, max(14, by - 7)), 0.42, col)
            size = f"{d['w_mm']:.0f}x{d['h_mm']:.0f} mm" if "w_mm" in d else f"{d['w_px']:.0f}x{d['h_px']:.0f} px"
            label(big, size + (" (split)" if d.get("split") else ""), (x0, min(H - 24, by + bh + 15)), 0.4,
                  (230, 230, 230))
        rd = self.robot_detection if robot_overlay else None
        if rd and rd.get("found") and rd.get("rel") and time.time() - rd["time"] < 20:
            p = (int(rd["rel"][0] * W), int(rd["rel"][1] * H))
            blob = robot_blob(crop, rd)
            if blob is not None:
                # Outline the blob the robot picked (found locally in the robot's reported colour).
                cv2.drawContours(big, [(blob * k).astype(np.int32)], -1, (0, 255, 0), 3, cv2.LINE_AA)
                (_, _), (bw, bh), _ = cv2.minAreaRect(blob)
                txt = f"robot: {rd['color']} {rd['shape']}  {bw:.0f}x{bh:.0f} px"
            else:
                # No matching local blob (local HSV differs from the robot's): fall back to a cross.
                cv2.drawMarker(big, p, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
                txt = f"robot: {rd['color']} {rd['shape']} (no local outline)"
            label(big, txt, (p[0] + 12, p[1] + 22), 0.5, (120, 255, 120))
        n_ok = sum(1 for d in dets if d["ok"])
        scale = f", {mmpp:.3f} mm/px" if mmpp and s["size_filter"] else ", size filter off"
        label(big, f"{title + ': ' if title else ''}crop {cw}x{ch}, ratio {self.ratio:.3f}{scale}  |  {n_ok} object(s), "
                   f"{len(dets) - n_ok} rejected", (8, H - 10), 0.45, (220, 220, 220))
        m = cv2.resize(crop_mask, (W, H), interpolation=cv2.INTER_NEAREST)
        if m.ndim == 2:
            m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        src = (" - Bolt HSV" if s["color"] == "ALL" and not s["niryo_presets"] else "") if camera == "bolt" else ""
        label(m, f"{s['color']} mask{'s' if s['color'] == 'ALL' else ''}{src} (what local detection sees)",
              (8, 22), 0.5, (0, 220, 255))
        meta.update(crop_w=W, crop_h=H)
        if mmpp:                      # view px -> crop px (ch / H) -> mm
            unit, per = "mm", mmpp * ch / H
        else:
            unit, per = "crop px", ch / H
        meta["panels"] = [axis_panel(0, W, H, unit, per), axis_panel(W + 4, W, H, unit, per)]
        return cv2.hconcat([big, np.full((H, 4, 3), 40, np.uint8), m])

    # ---- actions (called from the browser)
    def require_robot(self):
        if not self.source.is_robot:
            raise RuntimeError("Replay mode: there is no robot")
        if self.robot is None:
            raise RuntimeError("Robot not connected")
        return self.robot

    def robot_detect_once(self, shape, color, height_offset):
        """The robot's own detection via the perception layer (read-only, nothing moves)."""
        robot = self.require_robot()
        ws = self.get_settings()["workspace"]
        with self.lock:
            det = Perception(robot, ws, shape.lower(), (color.lower(),), float(height_offset)).detect()
            rel = None
            if det.found:   # workspace-relative position too, so it can be drawn on the crop
                f2, rel_pose, _, _ = robot.detect_object(ws, ObjectShape[shape.upper()], ObjectColor[color.upper()])
                rel = [float(x) for x in rel_pose] if f2 else None
        res = {"time": time.time(), "found": det.found, "filter": f"{shape}/{color}".upper(),
               "detect_s": det.detect_s, "workspace": ws, "height_offset": float(height_offset)}
        if det.found:
            res.update(shape=short(det.shape), color=short(det.color), x_mm=det.x * 1000, y_mm=det.y * 1000,
                       z_mm=det.z * 1000, yaw_deg=math.degrees(det.yaw), rel=rel)
        return res

    def act_robot_detect(self, p):
        r = self.robot_detect_once(p.get("shape", "ANY"), p.get("color", "RED"), p.get("height_offset", 0.0))
        self.robot_detection = r
        self.log(f"Robot detect {r['filter']}: " + (
            f"{r['color']} {r['shape']} at ({r['x_mm']:.1f}, {r['y_mm']:.1f}, {r['z_mm']:.1f}) mm"
            if r["found"] else "nothing found"))
        return r

    def act_repeat(self, p):
        self.require_robot()
        if self.repeat["running"]:
            raise RuntimeError("A repeat run is already in progress")
        n = min(max(int(p.get("n", 20)), 1), 200)
        shape, color, ho = p.get("shape", "ANY"), p.get("color", "RED"), float(p.get("height_offset", 0.0))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"repeatability_{stamp()}.csv"
        self.repeat = {"running": True, "done": 0, "total": n, "summary": None, "file": str(path)}
        fields = ["i", "timestamp", "workspace", "ratio", "filter", "height_offset", "found", "shape", "color",
                  "x_mm", "y_mm", "z_mm", "yaw_deg", "x_rel", "y_rel", "detect_s", "brightness", "green_cast"]

        def run():
            rows = []
            try:
                with path.open("w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=fields)
                    wr.writeheader()
                    for i in range(1, n + 1):
                        if self.stop.is_set() or self.repeat.get("cancel"):
                            break
                        r = self.robot_detect_once(shape, color, ho)
                        self.robot_detection = r
                        row = {"i": i, "timestamp": datetime.now().isoformat(timespec="seconds"),
                               "workspace": r["workspace"], "ratio": round(self.ratio, 4), "filter": r["filter"],
                               "height_offset": ho, "found": int(r["found"]), "detect_s": r["detect_s"],
                               "brightness": round(self.stats.get("brightness_raw", 0), 1),
                               "green_cast": round(self.stats.get("green_cast", 0), 3)}
                        if r["found"]:
                            row.update({k: round(r[k], 2) for k in ("x_mm", "y_mm", "z_mm", "yaw_deg")},
                                       shape=r["shape"], color=r["color"])
                            if r.get("rel"):
                                row.update(x_rel=round(r["rel"][0], 4), y_rel=round(r["rel"][1], 4))
                        wr.writerow(row)
                        f.flush()
                        rows.append(row)
                        self.repeat["done"] = i
                        time.sleep(0.25)
                self.repeat["summary"] = summarise(rows)
                self.log(f"Repeat done: found {self.repeat['summary']['found']}/{len(rows)}. Saved {path}")
            except Exception as e:
                self.repeat["summary"] = summarise(rows)
                self.log(f"Repeat stopped: {e}")
            finally:
                self.repeat["running"] = False

        threading.Thread(target=run, daemon=True).start()
        return {"started": True, "file": str(path)}

    def act_cancel_repeat(self, p):
        self.repeat["cancel"] = True
        return {"ok": True}

    def act_snapshot(self, p):
        with self.cond:
            last, stats = dict(self.last), dict(self.stats)
        if not last:
            raise RuntimeError("No frame yet")
        d = OUT_DIR / f"snap_{stamp()}"
        d.mkdir(parents=True, exist_ok=True)
        for key in ("raw", "processed", "view", "crop", "mask"):
            if last.get(key) is not None:
                cv2.imwrite(str(d / f"{key}.png"), last[key])
        stats.pop("hist", None)
        info = {"time": datetime.now().isoformat(timespec="seconds"), "source": self.source.label,
                "workspace_ratio": self.ratio, "mm_per_px": self.mm_per_px, "settings": last["settings"],
                "stats": stats,
                "robot": self.robot_info, "last_robot_detection": self.robot_detection}
        if self.bolt is not None and self.bolt_last:      # second camera, same moment
            b = dict(self.bolt_last)
            for key in ("raw", "crop", "mask"):
                if b.get(key) is not None:
                    cv2.imwrite(str(d / f"bolt_{key}.{'jpg' if key == 'raw' else 'png'}"), b[key])
            if last["settings"].get("view") in BOLT_VIEWS:
                with self.cond:
                    jpeg = self.jpeg
                if jpeg:
                    (d / "bolt_view.jpg").write_bytes(jpeg)
            info["bolt"] = {k: v for k, v in self.bolt_stats.items()}
            info["bolt_hsv"] = self.bolt_hsv
            info["accuracy_scores"] = self.scores
        (d / "info.json").write_text(json.dumps(jsonable(info), indent=2))
        self.last_saved = str(d)
        self.log(f"Snapshot saved to {d}")
        return {"saved": str(d)}

    def act_record(self, p):
        if self.recorder is not None:
            self.recorder.release()
            self.recorder = None
            self.last_saved = str(self.record_path)
            self.log(f"Recording saved to {self.record_path}")
            return {"recording": False}
        with self.cond:
            view = self.last.get("view")
        if view is None:
            raise RuntimeError("No frame yet")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.record_path = OUT_DIR / f"rec_{stamp()}.mp4"
        self.record_size = (view.shape[1], view.shape[0])
        fps = float(min(max(round(self.fps) or 10, 2), 30))
        rec = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.record_size)
        if not rec.isOpened():
            raise RuntimeError("Could not open the video writer")
        self.recorder = rec
        self.log(f"Recording the current view to {self.record_path} at {fps:.0f} fps")
        return {"recording": True}

    def act_camera(self, p):
        robot = self.require_robot()
        with self.lock:
            for key, fn in (("brightness", robot.set_brightness), ("contrast", robot.set_contrast),
                            ("saturation", robot.set_saturation)):
                if key in p:
                    fn(float(p[key]))
            params = list(robot.get_image_parameters())
        self.robot_info["camera_params"] = params
        self.log(f"Robot camera stream (brightness, contrast, saturation) set to {params}")
        return {"camera_params": params}

    def act_move_observation(self, p):
        if not self.args.allow_move:
            raise RuntimeError("Start with --allow-move to enable arm motion")
        robot = self.require_robot()
        if self.busy:
            raise RuntimeError(f"Busy: {self.busy}")
        from execution import Executor   # execution layer owns all motion
        with self.lock:
            if robot.need_calibration():
                raise RuntimeError("Robot needs calibration first (recalibrate.py or diagnose.py --calibrate)")
            if robot.get_learning_mode():
                robot.set_learning_mode(False)
                time.sleep(0.5)
            try:
                robot.clear_collision_detected()
            except Exception:
                pass
            try:
                executor = Executor(robot, speed=40)
            except SystemExit as e:
                raise RuntimeError(str(e))
        self.busy = "Moving to observation pose"

        def run():
            try:
                self.log("Moving to observation pose (the stream pauses while the arm moves)")
                with self.lock:
                    executor.go_to_observation()
                self.log("At observation pose")
            except Exception as e:
                self.log(f"Move failed: {e}")
            finally:
                self.busy = None

        threading.Thread(target=run, daemon=True).start()
        return {"moving": True}

    def act_save_bolt_hsv(self, p):
        """Store the current single-colour slider values as the Bolt's thresholds for one colour."""
        colour = str(p.get("colour", "")).upper()
        if colour not in V.DETECT_COLOURS:
            raise RuntimeError("Choose RED, GREEN or BLUE")
        st = self.get_settings()
        if st["color"] == "ALL":
            raise RuntimeError("Pick one colour (or CUSTOM) and tune the sliders first; ALL uses fixed presets")
        save_bolt_hsv(colour, st["hsv_min"], st["hsv_max"], st["invert_hue"],
                      note=f"saved from NedVision ({st['color']} sliders)")
        self.bolt_hsv = load_bolt_hsv()
        self.log(f"Bolt HSV for {colour} saved: min {st['hsv_min']}, max {st['hsv_max']}, invert {st['invert_hue']} "
                 f"(configs/bolt_hsv.json)")
        return {"saved": colour, "bolt_hsv": self.bolt_hsv}

    def act_reconnect(self, p):
        if not self.source.is_robot:
            raise RuntimeError("Replay mode: there is no robot")
        self.drop_robot("reconnect requested")
        self.next_connect = 0.0
        return {"ok": True}

    def act_reset(self, p):
        prefix = {"degradation": "deg_", "recovery": "rec_"}.get(p.get("group"), "\0")
        self.update_settings({k: v for k, v in DEFAULT_SETTINGS.items() if k.startswith(prefix)})
        return {"ok": True}

    def state(self):
        return jsonable({
            "source": self.source.label, "is_robot": self.source.is_robot, "allow_move": self.args.allow_move,
            "settings": self.get_settings(), "stats": self.stats, "view_meta": self.view_meta,
            "robot": self.robot_info, "ratio": self.ratio, "robot_detection": self.robot_detection,
            "repeat": self.repeat, "recording": str(self.record_path) if self.recorder else None,
            "last_saved": self.last_saved, "busy": self.busy, "log": list(self.logs)[-40:],
            "presets": {**V.HSV_TUNED, "ANY": V.HSV_PRESETS["ANY"]}, "niryo_presets": V.HSV_PRESETS,
            "mm_per_px": self.mm_per_px, "has_intrinsics": self.intrinsics is not None,
            "bolt": self.bolt_stats, "bolt_hsv": self.bolt_hsv, "scores": self.scores_for_state(),
            "engine": self.engine_state,
        })

    def scores_for_state(self):
        if self.bolt is None:
            return []
        rows = []
        for r in self.scores:
            cams = {}
            for c, e in r["cams"].items():
                comp = {k: round(v, 2) for k, v in e["components"].items() if v is not None}
                cams[c] = {"score": round(e["score"], 1), "components": comp, "seen": e["seen"],
                           "frames": e["frames"], "spread_mm": e["spread_mm"], "pos_mm": e["pos_mm"]}
            rows.append({"piece": r["piece"], "best": r["best"], "diff_mm": r.get("diff_mm"), "cams": cams})
        return rows


def summarise(rows):
    found = [r for r in rows if r.get("found")]
    out = {"n": len(rows), "found": len(found), "shapes": {}, "colors": {}}
    for r in found:
        out["shapes"][r["shape"]] = out["shapes"].get(r["shape"], 0) + 1
        out["colors"][r["color"]] = out["colors"].get(r["color"], 0) + 1
    if found:
        for ax in ("x", "y"):
            a = np.array([r[f"{ax}_mm"] for r in found], float)
            out[f"{ax}_mean"], out[f"{ax}_range"] = a.mean(), a.max() - a.min()
            out[f"{ax}_std"] = a.std(ddof=1) if len(a) > 1 else 0.0
    return out


# ---------------------------------------------------------------------------------- http

def make_handler(app):
    actions = {name[4:]: getattr(app, name) for name in dir(app) if name.startswith("act_")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, ctype="application/json", headers=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(jsonable(body)).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self.reply(200, HTML_PAGE, "text/html; charset=utf-8")
            if u.path == "/frame.jpg":
                try:
                    since = int(parse_qs(u.query).get("since", ["0"])[0])
                except ValueError:
                    since = 0
                with app.cond:
                    if app.frame_id <= since:
                        app.cond.wait(timeout=1.0)
                    jpeg, fid = app.jpeg, app.frame_id
                if jpeg is None or fid <= since:
                    return self.reply(204, b"", "text/plain", {"X-Frame-Id": str(fid)})
                return self.reply(200, jpeg, "image/jpeg", {"X-Frame-Id": str(fid)})
            if u.path == "/state":
                return self.reply(200, app.state())
            if u.path == "/favicon.ico":
                return self.reply(204, b"", "image/x-icon")
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except Exception:
                return self.reply(400, {"error": "bad JSON"})
            try:
                if u.path == "/settings":
                    app.update_settings(payload)
                    return self.reply(200, {"settings": app.get_settings()})
                if u.path == "/action":
                    fn = actions.get(payload.get("action"))
                    if fn is None:
                        return self.reply(400, {"error": "unknown action"})
                    return self.reply(200, fn(payload))
            except Exception as e:
                app.log(f"{payload.get('action', u.path)} failed: {e}")
                return self.reply(400, {"error": str(e)})
            self.reply(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Ned2 live vision GUI (opens in the browser)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--host", default="10.30.18.12")
    src.add_argument("--image", help="replay an image file or a folder of images instead of the robot")
    src.add_argument("--demo", action="store_true", help="replay ned2_test_output/raw.png")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--ratio", type=float, help="override the workspace ratio (default: read from the robot)")
    ap.add_argument("--mm-per-px", type=float,
                    help="crop scale for the size filter (default: measured from the robot; replays have none)")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--fps", type=float, default=10.0, help="replay speed")
    ap.add_argument("--allow-move", action="store_true", help="enable 'Go to observation pose' (arm moves)")
    ap.add_argument("--stream", choices=["auto", "tcp"], default="auto",
                    help="auto: live frames from the ROS bridge (TCP fallback); tcp: TCP frames only")
    ap.add_argument("--ros-port", type=int, default=9090, help="robot's ROS bridge WebSocket port")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--bolt", action="store_true", help="also use the Femto Bolt (second camera above the mat)")
    ap.add_argument("--bolt-index", type=int, help="Bolt camera index (default: found by its 4K mode)")
    ap.add_argument("--bolt-res", default="3840x2160", help="Bolt capture resolution (3840x2160 or 1920x1080)")
    ap.add_argument("--bolt-crop", type=int, default=CROP_SHORT_PX_BOLT,
                    help="short side of the Bolt's workspace crop in px (default %(default)s)")
    ap.add_argument("--bolt-image", help="replay an image or folder as the Bolt (testing without the camera)")
    ap.add_argument("--no-bolt", action="store_true", help="with the engine: do not show its Bolt frames")
    ap.add_argument("--bolt-max-w", type=int, default=1920,
                    help="with the engine: shrink Bolt frames to this width before sending (default 1920; "
                         "0 = full size). Display and HSV tuning only: trials use the engine's full-size frames")
    args = ap.parse_args()

    if args.demo:
        args.image = "ned2_test_output/raw.png"
    source = ImageSource(args.image, args.fps) if args.image else RobotSource(args.host)
    app = VisionApp(args, source)
    app.log(f"Source: {source.label}")
    eng = engine_info() if source.is_robot else None
    use_engine = bool(eng and eng.get("engine"))
    if use_engine:
        from perception_engine.client import EngineBoltCamera, EngineWristStream
        app.log("Perception engine is running: frames, detections and robot calls come through it")
        if args.stream == "auto":
            source.stream = EngineWristStream(args.host, log=app.log).start()
    elif source.is_robot and args.stream == "auto":
        source.stream = RosCameraStream(args.host, args.ros_port, log=app.log)
        source.stream.start()
    grab_thread = threading.Thread(target=app.grab_loop, daemon=True)
    grab_thread.start()
    bolt_thread = None
    if use_engine and not args.bolt_image and not args.no_bolt:
        try:
            app.bolt = EngineBoltCamera(args.host, log=app.log, max_w=args.bolt_max_w or None).start()
            app.bolt_stats = {"enabled": True, "live": False, "label": app.bolt.label}
            app.log(f"Second camera: {app.bolt.label}")
            bolt_thread = threading.Thread(target=app.bolt_loop, daemon=True)
            bolt_thread.start()
        except Exception as e:
            app.bolt = None
            app.bolt_stats = {"enabled": False, "error": f"engine: {e}"}
            app.log(f"Femto Bolt not shown: {e}")
    elif args.bolt or args.bolt_image:
        try:
            if args.bolt_image:
                app.bolt = BoltImageCamera(args.bolt_image).start()
            else:
                from perception_engine.bolt_camera import BoltCamera
                bw, bh = (int(v) for v in args.bolt_res.lower().split("x"))
                app.bolt = BoltCamera(index=args.bolt_index, width=bw, height=bh, log=app.log).start()
            app.bolt_stats = {"enabled": True, "live": False, "label": app.bolt.label}
            app.log(f"Second camera: {app.bolt.label}")
            bolt_thread = threading.Thread(target=app.bolt_loop, daemon=True)
            bolt_thread.start()
        except Exception as e:
            app.bolt = None
            app.bolt_stats = {"enabled": False, "error": str(e)}
            app.log(f"Femto Bolt not started: {e}")
    threading.Thread(target=app.status_loop, daemon=True).start()
    broker = None
    if source.is_robot and broker_available():
        app.log(f"{(eng or {}).get('owner', 'robot_server.py')} is sharing the robot: connecting through it")
    elif source.is_robot:
        broker = RobotBroker(app.ensure_robot, app.lock, args.host, log=app.log, on_client=app.set_script)
        try:
            broker.start()
        except OSError as e:
            app.log(f"Could not share the robot connection with scripts: {e}")
            broker = None

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    server.daemon_threads = True
    url = f"http://localhost:{args.port}"
    app.log(f"GUI at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        app.stop.set()
        if getattr(source, "stream", None) is not None:
            source.stream.stop()
        grab_thread.join(timeout=3)   # let the frame thread leave OpenCV before exit, or the process aborts
        if bolt_thread is not None:
            bolt_thread.join(timeout=3)
        if app.bolt is not None:
            app.bolt.stop()
        if broker is not None:
            broker.stop()
        if app.recorder is not None:
            app.recorder.release()
            print(f"Recording saved to {app.record_path}")
        server.server_close()
        if app.robot is not None:
            try:
                with app.lock:
                    app.robot.close_connection()
            except Exception:
                pass


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Ned2 Vision</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{
  --bg:#0d0f13; --panel:#151820; --panel2:#1b1f29; --line:#262b37; --text:#d9dee7; --mute:#8590a2;
  --acc:#4ea1ff; --ok:#38c98a; --warn:#f0a63a; --bad:#f0565c; --mono:ui-monospace,SFMono-Regular,Menlo,monospace;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  display:grid;grid-template-rows:44px 1fr 30px;overflow:hidden}
button,select,input{font:inherit;color:inherit}
header{display:flex;align-items:center;gap:12px;padding:0 14px;background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:14px;font-weight:600;margin:0;letter-spacing:.2px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--line);font-size:12px;color:var(--mute);white-space:nowrap}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mute)}
.dot.ok{background:var(--ok)} .dot.bad{background:var(--bad)} .dot.warn{background:var(--warn)}
.spacer{flex:1}
.btn{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
.btn:hover{border-color:#3a4252} .btn:disabled{opacity:.45;cursor:not-allowed}
.btn.primary{background:#1f3a5c;border-color:#2d5689} .btn.on{background:#5a2328;border-color:#8a343b}
.btn.small{padding:3px 8px;font-size:12px}
main{display:grid;grid-template-columns:1fr 370px;min-height:0}
#viewer{display:flex;flex-direction:column;min-width:0;min-height:0}
#tabs{display:flex;gap:4px;padding:7px 10px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap;align-items:center}
.tab{padding:4px 10px;border-radius:6px;border:1px solid transparent;background:none;cursor:pointer;color:var(--mute)}
.tab:hover{color:var(--text)} .tab.active{background:var(--panel2);border-color:var(--line);color:var(--text)}
.tab kbd{font:10px var(--mono);color:var(--mute);margin-left:5px}
#stage{flex:1;position:relative;min-height:0;display:flex;align-items:center;justify-content:center;
  background:#08090c;background-image:linear-gradient(45deg,#0c0e12 25%,transparent 25%,transparent 75%,#0c0e12 75%),linear-gradient(45deg,#0c0e12 25%,transparent 25%,transparent 75%,#0c0e12 75%);
  background-size:24px 24px;background-position:0 0,12px 12px;overflow:hidden}
#wrap{position:relative;box-shadow:0 0 0 1px var(--line)}
#img,#ovl{display:block}
#ovl{position:absolute;left:0;top:0;cursor:crosshair}
#ovl.pick{cursor:copy}
#axc{position:absolute;pointer-events:none;display:none}
#banner{position:absolute;top:10px;left:50%;transform:translateX(-50%);background:#2a2110;border:1px solid #6b5220;color:#f3c875;
  padding:5px 12px;border-radius:6px;font-size:12px;display:none;z-index:5}
#nosignal{position:absolute;color:var(--mute);text-align:center}
aside{overflow-y:auto;background:var(--panel);border-left:1px solid var(--line)}
details{border-bottom:1px solid var(--line)}
summary{cursor:pointer;padding:9px 14px;font-weight:600;font-size:12px;letter-spacing:.4px;text-transform:uppercase;color:#b5bdcb;list-style:none;display:flex;align-items:center;gap:8px}
summary::-webkit-details-marker{display:none}
summary::before{content:"\25B8";color:var(--mute);font-size:10px;transition:transform .15s}
details[open] summary::before{transform:rotate(90deg)}
summary .badge{margin-left:auto;text-transform:none;font-weight:500;letter-spacing:0}
.body{padding:2px 14px 12px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:12px}
.kv span:nth-child(odd){color:var(--mute)} .kv span:nth-child(even){text-align:right;font-family:var(--mono)}
.ctl{margin:7px 0}
.ctl label{display:flex;justify-content:space-between;font-size:12px;color:var(--mute);margin-bottom:2px}
.ctl label b{color:var(--text);font-weight:500;font-family:var(--mono)}
input[type=range]{width:100%;accent-color:var(--acc);margin:0}
.check{display:flex;align-items:center;gap:7px;margin:6px 0;font-size:12.5px;cursor:pointer}
.check input{accent-color:var(--acc)}
.row{display:flex;gap:6px;align-items:center;margin:6px 0;flex-wrap:wrap}
.row select,.row input[type=number]{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
.row input[type=number]{width:78px}
.note{font-size:11.5px;color:var(--mute);margin:6px 0}
.note.warn{color:#e5b25a}
table{width:100%;border-collapse:collapse;font-size:12px;font-family:var(--mono)}
th{color:var(--mute);font-weight:500;text-align:right;padding:3px 4px;border-bottom:1px solid var(--line);font-family:inherit}
td{text-align:right;padding:3px 4px;border-bottom:1px solid #1e222c}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
.hsvgrid{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}
#hist{width:100%;height:96px;display:block;background:var(--panel2);border-radius:6px}
.bars{display:grid;grid-template-columns:14px 1fr 34px;gap:4px 8px;align-items:center;font-size:12px;margin-top:8px}
.bar{height:7px;border-radius:4px;background:var(--panel2);overflow:hidden}
.bar i{display:block;height:100%}
.result{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:8px 10px;font-size:12px;margin-top:8px}
.result .big{font-size:14px;font-weight:600}
#log{font:11px/1.5 var(--mono);color:#aab3c2;max-height:180px;overflow-y:auto;white-space:pre-wrap;background:var(--panel2);border-radius:6px;padding:6px 8px}
.tstep{border-left:3px solid var(--line);padding:3px 0 5px 9px;margin:9px 0}
.tstep.ok{border-color:var(--ok)} .tstep.warn{border-color:var(--warn)} .tstep.bad{border-color:var(--bad)} .tstep.info{border-color:var(--acc)}
.tstep h4{margin:0 0 4px;font-size:12px;font-weight:600;color:var(--text)}
.tstep h4 i{font-style:normal;color:var(--mute);font-family:var(--mono);margin-right:6px}
.tkv{display:grid;grid-template-columns:minmax(92px,36%) 1fr;gap:2px 10px;font-size:11.5px}
.tkv span:nth-child(odd){color:var(--mute)} .tkv span:nth-child(even){font-family:var(--mono);word-break:break-word}
.tstep table{margin-top:5px}
.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;border:1px solid #444;vertical-align:-2px}
footer{display:flex;align-items:center;gap:18px;padding:0 14px;background:var(--panel);border-top:1px solid var(--line);font:11.5px var(--mono);color:var(--mute);white-space:nowrap;overflow:hidden}
footer b{color:var(--text);font-weight:500}
.progress{height:5px;background:var(--panel2);border-radius:3px;overflow:hidden;margin-top:6px}
.progress i{display:block;height:100%;background:var(--acc);width:0}
</style>
</head>
<body>
<header>
  <h1>Ned2 Vision</h1>
  <span class="pill"><span class="dot" id="connDot"></span><span id="srcLabel">-</span></span>
  <span class="pill" id="wsPill">workspace -</span>
  <span class="pill" id="fpsPill">- fps</span>
  <span class="pill" id="boltPill" style="display:none"><span class="dot" id="boltDot"></span><span id="boltPillTxt">Bolt</span></span>
  <span class="spacer"></span>
  <span class="pill" id="recPill" style="display:none"><span class="dot bad"></span>REC</span>
  <button class="btn" id="pauseBtn" title="Freeze the frame. Sliders still apply (Space)">Pause</button>
  <button class="btn" id="snapBtn" title="Save raw, processed, view, crop and mask PNGs plus settings (S)">Snapshot</button>
  <button class="btn" id="recBtn" title="Record the current view to MP4 (R)">Record</button>
</header>

<main>
  <section id="viewer">
    <div id="tabs">
      <button class="tab" data-view="camera">Camera<kbd>1</kbd></button>
      <button class="tab" data-view="processed">Processed<kbd>2</kbd></button>
      <button class="tab" data-view="markers">Markers<kbd>3</kbd></button>
      <button class="tab" data-view="workspace">Workspace<kbd>4</kbd></button>
      <button class="tab" data-view="mask">Mask<kbd>5</kbd></button>
      <button class="tab" data-view="edges">Edges<kbd>6</kbd></button>
      <button class="tab" data-view="split">Split<kbd>7</kbd></button>
      <button class="tab boltTab" data-view="bolt" title="Femto Bolt camera: markers, workspace and detections">Bolt<kbd>8</kbd></button>
      <button class="tab boltTab" data-view="bolt_ws" title="Femto Bolt workspace crop and mask">Bolt workspace<kbd>9</kbd></button>
      <button class="tab boltTab" data-view="compare" title="Both workspaces with each piece's accuracy score">Compare<kbd>0</kbd></button>
      <span class="spacer"></span>
      <label class="check" style="margin:0 6px"><input type="checkbox" id="gridChk">Grid <kbd style="font:10px var(--mono);color:var(--mute)">G</kbd></label>
      <label class="check" style="margin:0 6px" title="x/y axes on every view: camera pixels, or mm on the Workspace view (A)"><input type="checkbox" id="axesChk">Axes <kbd style="font:10px var(--mono);color:var(--mute)">A</kbd></label>
      <button class="btn small" id="pickBtn" title="Click a pixel to set a custom HSV range around its colour (P)">Pick colour</button>
    </div>
    <div id="stage">
      <div id="banner"></div>
      <div id="nosignal">Waiting for frames...</div>
      <div id="wrap" style="display:none"><canvas id="img"></canvas><canvas id="ovl"></canvas><canvas id="axc"></canvas></div>
    </div>
  </section>

  <aside>
    <details open id="robotPanel">
      <summary>Robot <span class="badge pill" id="robotBadge">-</span></summary>
      <div class="body">
        <div class="kv" id="robotKv"></div>
        <div class="row" style="margin-top:8px">
          <select id="wsSelect" title="Vision workspace"></select>
          <button class="btn small" id="reconnectBtn">Reconnect</button>
          <button class="btn small" id="moveBtn" style="display:none" title="Moves the arm (execution layer, 40% speed)">Go to observation pose</button>
        </div>
        <div class="note">Robot detect and Repeat use the robot's own vision through <code>perception.Perception</code>, the same call <code>runTrials.py</code> makes. Read-only: the arm does not move.</div>
        <div class="row">
          <select id="rdShape"><option>ANY</option><option>SQUARE</option><option>CIRCLE</option></select>
          <select id="rdColor"><option>RED</option><option>BLUE</option><option>GREEN</option><option>ANY</option></select>
          <input type="number" id="rdHo" step="0.001" value="0.000" title="height offset (m)">
        </div>
        <div class="row">
          <button class="btn primary" id="rdBtn">Robot detect</button>
          <button class="btn" id="repBtn" title="Run robot detection N times on a static scene and log the spread to CSV">Repeat</button>
          <input type="number" id="repN" value="20" min="1" max="200" title="number of repeats" style="width:58px">
        </div>
        <div id="rdResult"></div>
        <div id="repResult"></div>
      </div>
    </details>

    <details open>
      <summary>Image stats <span class="badge pill" id="markBadge">markers -</span></summary>
      <div class="body">
        <canvas id="hist" width="680" height="192"></canvas>
        <div class="bars" id="bars"></div>
        <div class="kv" style="margin-top:8px" id="statKv"></div>
      </div>
    </details>

    <details open>
      <summary>Colour threshold</summary>
      <div class="body">
        <div class="row">
          <select id="colorSel" title="ALL = red, green and blue at once"><option>ALL</option><option>RED</option><option>GREEN</option><option>BLUE</option><option>ANY</option><option>CUSTOM</option></select>
          <label class="check" style="margin:0"><input type="checkbox" data-k="invert_hue">Invert hue (red wraps)</label>
        </div>
        <div class="hsvgrid">
          <div class="ctl"><label>H min <b></b></label><input type="range" min="0" max="179" data-k="hsv_min" data-i="0"></div>
          <div class="ctl"><label>H max <b></b></label><input type="range" min="0" max="179" data-k="hsv_max" data-i="0"></div>
          <div class="ctl"><label>S min <b></b></label><input type="range" min="0" max="255" data-k="hsv_min" data-i="1"></div>
          <div class="ctl"><label>S max <b></b></label><input type="range" min="0" max="255" data-k="hsv_max" data-i="1"></div>
          <div class="ctl"><label>V min <b></b></label><input type="range" min="0" max="255" data-k="hsv_min" data-i="2"></div>
          <div class="ctl"><label>V max <b></b></label><input type="range" min="0" max="255" data-k="hsv_max" data-i="2"></div>
        </div>
        <div class="hsvgrid">
          <div class="ctl"><label>Morph kernel <b></b></label><input type="range" min="0" max="21" step="1" data-k="morph"></div>
          <div class="ctl"><label>Min area (crop px) <b></b></label><input type="range" min="0" max="3000" step="10" data-k="min_area"></div>
        </div>
        <label class="check"><input type="checkbox" data-k="ignore_corners">Ignore blobs in the marker corners</label>
        <label class="check"><input type="checkbox" data-k="niryo_presets">Use Niryo's original presets (instead of the tuned values)</label>
        <div class="note">Presets are the tuned values in <code>vision.HSV_TUNED</code> (or pyniryo's <code>ColorHSV</code> with the box above). OpenCV scale: H 0-179, S and V 0-255. <b>ALL</b> runs red, green and blue together with fixed presets, so the sliders only apply to a single colour.</div>
      </div>
    </details>

    <details open>
      <summary>Local detections <span class="badge pill" id="detBadge">0</span></summary>
      <div class="body">
        <div class="hsvgrid">
          <div class="ctl"><label>Size tolerance (+/-) <b></b></label><input type="range" min="0" max="0.6" step="0.01" data-k="size_tol"></div>
          <div>
            <label class="check" style="margin:2px 0"><input type="checkbox" data-k="size_filter">Size filter (needs mm/px)</label>
            <label class="check" style="margin:2px 0"><input type="checkbox" data-k="split_touching">Split touching pieces</label>
            <label class="check" style="margin:2px 0" title="Retry blobs the strict mask cut up (e.g. the blue square in clean light), as the perception engine does"><input type="checkbox" data-k="repair">Repair cut-up pieces</label>
          </div>
        </div>
        <table><thead><tr><th>#</th><th>colour</th><th>shape</th><th>votes</th><th>x_rel</th><th>y_rel</th><th>size</th></tr></thead><tbody id="detBody"></tbody></table>
        <div class="note">Same detector as <code>runTrials.py --perception local</code>. Shape = majority vote of extent, circle fill and circularity (votes = how many agree). Grey rows were rejected, with the reason. Positions are 0-1 across the crop, like <code>detect_object()</code>.</div>
      </div>
    </details>

    <details open id="enginePanel">
      <summary>Perception engine <span class="badge pill" id="engineBadge">off</span></summary>
      <div class="body">
        <div class="kv" id="engineKv"></div>
        <table style="margin-top:8px"><thead><tr><th>piece</th><th>pick</th><th>wrist</th><th>bolt</th><th>apart</th></tr></thead><tbody id="engineBody"></tbody></table>
        <div class="note">What the engine itself sees (<code>scripts/perception_engine.py</code>): every piece on the mat, scored on its own pipeline a few times a second while no trial is running. <b>Last detection</b> is what the last trial was given. Score resolution is a tie-break only. <b>cal</b> = calibration id, recorded with every trial row.</div>
      </div>
    </details>

    <details open id="tracePanel">
      <summary>Last decision, step by step <span class="badge pill" id="traceBadge">-</span></summary>
      <div class="body">
        <div id="traceBody"><div class="note">Needs the perception engine. Fills in when a trial runs (runTrials.py or test_local_all.py).</div></div>
        <div class="note">The engine's account of the last trial: what each camera captured and found, how the pieces were matched and scored, which piece and camera were chosen and why, where that puts the pick, the pick offset task logic added, every arm motion, and the outcome. Colour: green ok, amber worth a look, red failed, blue settings.</div>
      </div>
    </details>

    <details open id="scorePanel">
      <summary>Cameras &amp; accuracy score <span class="badge pill" id="scoreBadge">Bolt off</span></summary>
      <div class="body">
        <div class="kv" id="boltKv"></div>
        <table style="margin-top:8px"><thead><tr><th>piece</th><th>pick</th><th>wrist</th><th>bolt</th><th>apart</th></tr></thead><tbody id="scoreBody"></tbody></table>
        <div class="note">Accuracy score 0-100 per piece and camera over the last 8 frames (<code>perception/scoring.py</code>): shape vote, size match, mask solidity, colour margin, exposure, stability, resolution, combined as a weighted geometric mean. Hover a score for its parts. <b>pick</b> = the camera <code>runTrials.py --perception dual</code> would use. <b>apart</b> = how far the two cameras place the same piece.</div>
        <div class="row">
          <select id="boltHsvColour" title="colour to store the current sliders for"><option>RED</option><option>GREEN</option><option>BLUE</option></select>
          <button class="btn small" id="saveBoltHsv" title="Store the current H/S/V sliders as the Bolt's threshold for this colour (configs/bolt_hsv.json)">Save sliders as Bolt HSV</button>
        </div>
        <div class="note">Tuning the Bolt's colours: choose one colour in Colour threshold, open <b>Bolt workspace</b> (9), move the sliders until the mask covers the pieces of that colour and nothing else, then save it here. Used by NedVision's ALL mode for the Bolt and by <code>--perception bolt/dual</code>.</div>
      </div>
    </details>

    <details>
      <summary>Simulated degradation <span class="badge pill" id="degBadge">off</span></summary>
      <div class="body">
        <div class="ctl"><label>Brightness <b></b></label><input type="range" min="0.1" max="2" step="0.05" data-k="deg_brightness"></div>
        <div class="ctl"><label>Shadow strength <b></b></label><input type="range" min="0" max="0.95" step="0.05" data-k="deg_shadow"></div>
        <div class="hsvgrid">
          <div class="ctl"><label>Shadow angle <b></b></label><input type="range" min="0" max="360" step="5" data-k="deg_shadow_angle"></div>
          <div class="ctl"><label>Shadow edge pos <b></b></label><input type="range" min="0" max="1" step="0.02" data-k="deg_shadow_pos"></div>
        </div>
        <div class="ctl"><label>Penumbra softness (px) <b></b></label><input type="range" min="1" max="200" step="1" data-k="deg_shadow_soft"></div>
        <div class="hsvgrid">
          <div class="ctl"><label>Blur <b></b></label><input type="range" min="0" max="15" step="1" data-k="deg_blur"></div>
          <div class="ctl"><label>Noise sigma <b></b></label><input type="range" min="0" max="50" step="1" data-k="deg_noise"></div>
        </div>
        <label class="check"><input type="checkbox" data-k="bolt_deg_rec">Apply degradation and recovery to the Bolt too</label>
        <div class="row"><button class="btn small" data-reset="degradation">Reset degradation</button></div>
        <div class="note warn">Software only: affects this GUI's local pipeline, not the robot's own detection. A simulated shadow is drawn in each image's own pixels, so on the Bolt it is not the same physical shadow.</div>
      </div>
    </details>

    <details>
      <summary>Recovery <span class="badge pill" id="recBadge">off</span></summary>
      <div class="body">
        <label class="check"><input type="checkbox" data-k="rec_grayworld">Grey-world white balance</label>
        <label class="check"><input type="checkbox" data-k="rec_retinex">Single-scale Retinex</label>
        <label class="check"><input type="checkbox" data-k="rec_clahe">CLAHE (L channel)</label>
        <div class="ctl"><label>CLAHE clip limit <b></b></label><input type="range" min="0.5" max="8" step="0.1" data-k="rec_clahe_clip"></div>
        <div class="ctl"><label>Gamma <b></b></label><input type="range" min="0.3" max="2.5" step="0.05" data-k="rec_gamma"></div>
        <label class="check" id="undistRow"><input type="checkbox" data-k="undistort">Undistort (robot camera intrinsics)</label>
        <div class="row"><button class="btn small" data-reset="recovery">Reset recovery</button></div>
        <div class="note">Applied in order: grey-world, Retinex, CLAHE, gamma. Code lives in <code>perception/vision.py</code>.</div>
      </div>
    </details>

    <details>
      <summary>Edges</summary>
      <div class="body">
        <div class="hsvgrid">
          <div class="ctl"><label>Canny low <b></b></label><input type="range" min="0" max="300" step="5" data-k="canny_lo"></div>
          <div class="ctl"><label>Canny high <b></b></label><input type="range" min="0" max="400" step="5" data-k="canny_hi"></div>
        </div>
      </div>
    </details>

    <details id="camPanel">
      <summary>Robot camera stream</summary>
      <div class="body">
        <div class="ctl"><label>Brightness <b id="cbV"></b></label><input type="range" id="cb" min="0.2" max="2" step="0.05" value="1"></div>
        <div class="ctl"><label>Contrast <b id="ccV"></b></label><input type="range" id="cc" min="0.2" max="2" step="0.05" value="1"></div>
        <div class="ctl"><label>Saturation <b id="csV"></b></label><input type="range" id="cs" min="0" max="2" step="0.05" value="1"></div>
        <div class="row"><button class="btn small" id="camApply">Apply to robot</button><button class="btn small" id="camReset">Reset to 1.0</button></div>
        <div class="note warn">Changes the robot's own stream, so it also affects the robot's detection and other users of this shared robot. Reset before you leave.</div>
      </div>
    </details>

    <details open>
      <summary>Log</summary>
      <div class="body"><div id="log"></div><div class="note" id="savedNote"></div></div>
    </details>
  </aside>
</main>

<footer>
  <span>res <b id="fRes">-</b></span>
  <span>frame <b id="fId">-</b></span>
  <span>grab <b id="fGrab">-</b></span>
  <span>proc <b id="fProc">-</b></span>
  <span>view fps <b id="fCli">-</b></span>
  <span class="spacer"></span>
  <span>xy <b id="fXY">-</b></span>
  <span id="fAxWrap" style="display:none">axes <b id="fAx">-</b></span>
  <span id="fRelWrap" style="display:none">rel <b id="fRel">-</b></span>
  <span>RGB <b id="fRGB">-</b></span>
  <span>HSV <b id="fHSV">-</b></span>
  <span class="swatch" id="fSw"></span>
</footer>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const img = $("img"), ovl = $("ovl"), axc = $("axc"), ctx = img.getContext("2d", {willReadFrequently: true}), octx = ovl.getContext("2d");
let S = null;            // last /state
let settings = null;     // last known server settings
let since = 0, imgW = 0, imgH = 0, scale = 1, cliFrames = 0, cliFps = 0;
let mouse = null, pickMode = false, grid = false, axes = false;
const lastEdit = new Map();

const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const esc = (s) => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { flash(j.error || ("HTTP " + r.status)); throw new Error(j.error); }
  return j;
}
const action = (name, extra = {}) => post("/action", Object.assign({action: name}, extra));
let pending = {}, pendTimer = null;
function setSetting(patch) {
  Object.assign(pending, patch);
  if (settings) Object.assign(settings, patch);
  clearTimeout(pendTimer);
  pendTimer = setTimeout(() => { const p = pending; pending = {}; post("/settings", p).catch(() => {}); }, 40);
}
let flashTimer = null;
function flash(msg) {
  const b = $("banner"); b.textContent = msg; b.style.display = "block";
  clearTimeout(flashTimer); flashTimer = setTimeout(() => b.style.display = "none", 4000);
}

/* ---------------- frames ---------------- */
const AXM = {l: 46, t: 20, r: 12, b: 18};     // screen px kept around the image for the axes
function fit() {
  if (!imgW) return;
  const st = $("stage"), pad = 16, m = axes ? AXM : {l: 0, t: 0, r: 0, b: 0};
  scale = Math.min((st.clientWidth - pad - m.l - m.r) / imgW, (st.clientHeight - pad - m.t - m.b) / imgH);
  scale = Math.max(0.1, Math.min(scale, 3));
  for (const c of [img, ovl]) { c.style.width = (imgW * scale) + "px"; c.style.height = (imgH * scale) + "px"; }
  $("wrap").style.transform = `translate(${(m.l - m.r) / 2}px, ${(m.t - m.b) / 2}px)`;
}
window.addEventListener("resize", () => { fit(); drawOverlay(); });

async function frameLoop() {
  for (;;) {
    try {
      const r = await fetch("/frame.jpg?since=" + since, {cache: "no-store"});
      if (r.status !== 200) { await sleep(150); continue; }
      since = +r.headers.get("X-Frame-Id") || since;
      const bmp = await createImageBitmap(await r.blob());
      if (bmp.width !== imgW || bmp.height !== imgH) {
        imgW = img.width = ovl.width = bmp.width; imgH = img.height = ovl.height = bmp.height;
        $("wrap").style.display = "block"; $("nosignal").style.display = "none"; fit();
      }
      ctx.drawImage(bmp, 0, 0);
      if (bmp.close) bmp.close();
      cliFrames++;
      drawOverlay(); readPixel();
    } catch (e) { await sleep(500); }
  }
}
setInterval(() => { cliFps = cliFrames; cliFrames = 0; $("fCli").textContent = cliFps; }, 1000);

/* ---------------- overlay, pixel inspector, colour pick ---------------- */
function drawOverlay() {
  octx.clearRect(0, 0, ovl.width, ovl.height);
  const lw = 1 / scale;
  if (grid) {
    octx.strokeStyle = "rgba(78,161,255,.35)"; octx.lineWidth = lw;
    const n = 8;
    for (let i = 1; i < n; i++) {
      octx.beginPath(); octx.moveTo(imgW * i / n, 0); octx.lineTo(imgW * i / n, imgH); octx.stroke();
      octx.beginPath(); octx.moveTo(0, imgH * i / n); octx.lineTo(imgW, imgH * i / n); octx.stroke();
    }
  }
  drawAxes();
  if (mouse) {
    octx.strokeStyle = pickMode ? "rgba(255,200,60,.9)" : "rgba(255,255,255,.55)"; octx.lineWidth = lw;
    octx.setLineDash([4 * lw, 4 * lw]);
    octx.beginPath(); octx.moveTo(mouse.x + .5, 0); octx.lineTo(mouse.x + .5, imgH); octx.stroke();
    octx.beginPath(); octx.moveTo(0, mouse.y + .5); octx.lineTo(imgW, mouse.y + .5); octx.stroke();
    octx.setLineDash([]);
    if (pickMode) { octx.strokeRect(mouse.x - 2, mouse.y - 2, 5, 5); }
  }
}
function axisPanels() {
  const vm = S && S.view_meta;
  if (vm && Array.isArray(vm.panels) && vm.out_w === imgW && vm.out_h === imgH) return vm.panels;
  return [{x0: 0, w: imgW, h: imgH, unit: "px", per_px: 1}];   // view metadata not caught up yet
}
function niceStep(raw) {          // 1, 2 or 5 times a power of ten
  const p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}
function drawAxes() {
  if (!axes || !imgW) { axc.style.display = "none"; return; }
  const dpr = window.devicePixelRatio || 1, cw = imgW * scale + AXM.l + AXM.r, ch = imgH * scale + AXM.t + AXM.b;
  Object.assign(axc.style, {display: "block", left: -AXM.l + "px", top: -AXM.t + "px", width: cw + "px", height: ch + "px"});
  const bw = Math.round(cw * dpr), bh = Math.round(ch * dpr);
  if (axc.width !== bw || axc.height !== bh) { axc.width = bw; axc.height = bh; }
  const g = axc.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cw, ch);
  g.translate(AXM.l, AXM.t);                  // (0, 0) = the image's top-left corner, units = screen px
  g.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  g.strokeStyle = g.fillStyle = "rgb(255,214,90)"; g.lineWidth = 1;
  const panels = axisPanels().filter(p => p.w > 0 && p.h > 0 && p.per_px > 0);
  panels.forEach((p, idx) => {
    const first = idx === 0, last = idx === panels.length - 1;
    const step = niceStep(45 * p.per_px / scale), half = step / 2;     // labels at least 45 screen px apart
    const dec = step >= 1 ? 0 : Math.ceil(-Math.log10(step) - 1e-9);
    const maxX = p.w * p.per_px, maxY = p.h * p.per_px;
    const sx = (v) => (p.x0 + v / p.per_px) * scale, sy = (v) => v / p.per_px * scale;
    const x0 = p.x0 * scale, x1 = (p.x0 + p.w) * scale, h = p.h * scale;
    g.beginPath();
    g.moveTo(x0, -0.5); g.lineTo(x1, -0.5);                 // x axis along the top
    g.moveTo(x0 - 0.5, 0); g.lineTo(x0 - 0.5, h);           // y axis down the left
    for (let i = 1; i * half < maxX; i++) { const x = Math.round(sx(i * half)) + 0.5; g.moveTo(x, -0.5); g.lineTo(x, i % 2 ? -3.5 : -6.5); }
    const dir = first ? -1 : 1;     // y ticks point into the margin, or into the image for a second panel
    for (let i = 1; i * half < maxY; i++) { const y = Math.round(sy(i * half)) + 0.5; g.moveTo(x0 - 0.5, y); g.lineTo(x0 - 0.5 + dir * (i % 2 ? 3 : 6), y); }
    g.stroke();
    g.textAlign = "center"; g.textBaseline = "bottom";
    const xEnd = x1 - (last ? 34 : 22);                     // room for "x ->" or the next panel's 0
    for (let i = first ? 1 : 0; i * step < maxX; i++) {
      const x = sx(i * step);
      if (x > xEnd) break;
      g.fillText((i * step).toFixed(dec), x, -8);
    }
    if (last) { g.textAlign = "right"; g.fillText("x →", x1, -8); }
    if (first) {                    // y is the same for every panel, so it is labelled once
      g.textAlign = "right"; g.textBaseline = "middle";
      for (let i = 0; i * step < maxY; i++) {
        const y = sy(i * step);
        if (y > h - 8) break;
        g.fillText((i * step).toFixed(dec), -8, y);
      }
      g.textBaseline = "top"; g.fillText("y ↓", -8, h + 3);
      g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText(p.unit, -AXM.l + 2, -8);
    }
  });
}
function rgb2hsv(r, g, b) {   // OpenCV scale: H 0-179, S 0-255, V 0-255
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d) {
    if (mx === r) h = ((g - b) / d) % 6; else if (mx === g) h = (b - r) / d + 2; else h = (r - g) / d + 4;
    h *= 60; if (h < 0) h += 360;
  }
  return [Math.round(h / 2) % 180, mx ? Math.round(255 * d / mx) : 0, mx];
}
function sample(x, y, r = 0) {
  const x0 = Math.max(0, x - r), y0 = Math.max(0, y - r);
  const w = Math.min(imgW, x + r + 1) - x0, h = Math.min(imgH, y + r + 1) - y0;
  const d = ctx.getImageData(x0, y0, w, h).data;
  let R = 0, G = 0, B = 0, n = 0;
  for (let i = 0; i < d.length; i += 4) { R += d[i]; G += d[i + 1]; B += d[i + 2]; n++; }
  return [Math.round(R / n), Math.round(G / n), Math.round(B / n)];
}
function readPixel() {
  if (!mouse || !imgW) return;
  const [r, g, b] = sample(mouse.x, mouse.y);
  const [h, s, v] = rgb2hsv(r, g, b);
  $("fXY").textContent = mouse.x + "," + mouse.y;
  $("fRGB").textContent = r + "," + g + "," + b;
  $("fHSV").textContent = h + "," + s + "," + v;
  $("fSw").style.background = `rgb(${r},${g},${b})`;
  const vm = S && S.view_meta;
  if (vm && vm.view === "workspace" && vm.crop_w && mouse.x < vm.crop_w) {
    $("fRelWrap").style.display = ""; $("fRel").textContent = fmt(mouse.x / vm.crop_w, 3) + "," + fmt(mouse.y / vm.crop_h, 3);
  } else $("fRelWrap").style.display = "none";
  const pan = axes && axisPanels().find(p => mouse.x >= p.x0 && mouse.x < p.x0 + p.w && mouse.y < p.h);
  if (pan) {
    const whole = pan.unit === "px", d = whole ? 0 : 1, off = whole ? 0 : 0.5;   // px: pixel index; mm: pixel centre
    $("fAxWrap").style.display = "";
    $("fAx").textContent = `${fmt((mouse.x - pan.x0 + off) * pan.per_px, d)},${fmt((mouse.y + off) * pan.per_px, d)} ${pan.unit}`;
  } else $("fAxWrap").style.display = "none";
}
ovl.addEventListener("mousemove", (e) => {
  const rc = ovl.getBoundingClientRect();
  mouse = {x: Math.min(imgW - 1, Math.max(0, Math.floor((e.clientX - rc.left) / scale))),
           y: Math.min(imgH - 1, Math.max(0, Math.floor((e.clientY - rc.top) / scale)))};
  drawOverlay(); readPixel();
});
ovl.addEventListener("mouseleave", () => { mouse = null; drawOverlay(); });
ovl.addEventListener("click", () => {
  if (!pickMode || !mouse) return;
  const [r, g, b] = sample(mouse.x, mouse.y, 2);
  const [h, s, v] = rgb2hsv(r, g, b);
  const dh = 10, lo = h - dh, hi = h + dh;
  let hmin, hmax, inv = false;
  if (lo < 0) { inv = true; hmin = hi; hmax = lo + 180; }          // keep [0, h+dh] and [h-dh+180, 179]
  else if (hi > 179) { inv = true; hmin = hi - 180; hmax = lo; }   // keep [0, h+dh-180] and [h-dh, 179]
  else { hmin = lo; hmax = hi; }
  const patch = {color: "CUSTOM", invert_hue: inv, hsv_min: [hmin, Math.max(0, s - 70), Math.max(0, v - 70)],
                 hsv_max: [hmax, 255, 255], view: "mask"};
  setSetting(patch); markEdited(["hsv_min", "hsv_max", "invert_hue"]); syncControls(true);
  flash(`Custom range from pixel HSV ${h},${s},${v}: H ${hmin}-${hmax}${inv ? " (wrapped)" : ""}, S>=${patch.hsv_min[1]}, V>=${patch.hsv_min[2]}`);
  togglePick(false);
});
function togglePick(on) { pickMode = on === undefined ? !pickMode : on; ovl.classList.toggle("pick", pickMode); $("pickBtn").classList.toggle("on", pickMode); drawOverlay(); }
$("pickBtn").onclick = () => togglePick();
$("gridChk").onchange = (e) => { grid = e.target.checked; drawOverlay(); };
try { axes = localStorage.getItem("nedvision.axes") === "1"; } catch (e) {}     // remembered between reloads
$("axesChk").checked = axes;
$("axesChk").onchange = (e) => {
  axes = e.target.checked;
  try { localStorage.setItem("nedvision.axes", axes ? "1" : "0"); } catch (err) {}
  if (!axes) $("fAxWrap").style.display = "none";
  fit(); drawOverlay(); readPixel();
};

/* ---------------- controls bound to settings ---------------- */
const bound = [...document.querySelectorAll("[data-k]")];
function markEdited(keys) { const t = Date.now(); for (const k of keys) lastEdit.set(k, t); }
function ctlValue(el) {
  const k = el.dataset.k, v = settings[k];
  return el.dataset.i !== undefined ? v[+el.dataset.i] : v;
}
function showLabel(el) {
  const b = el.closest(".ctl") && el.closest(".ctl").querySelector("label b");
  if (b) b.textContent = el.step && +el.step < 1 ? Number(el.value).toFixed(el.step < 0.05 ? 3 : 2) : el.value;
}
for (const el of bound) {
  el.addEventListener("input", () => {
    if (!settings) return;
    const k = el.dataset.k;
    let v = el.type === "checkbox" ? el.checked : +el.value;
    markEdited([k]);
    if (el.dataset.i !== undefined) { const arr = settings[k].slice(); arr[+el.dataset.i] = v; v = arr; }
    const patch = {[k]: v};
    if (k.startsWith("hsv") || k === "invert_hue") { patch.color = "CUSTOM"; $("colorSel").value = "CUSTOM"; }
    setSetting(patch); showLabel(el); badges();
  });
}
function syncControls(force) {
  if (!settings) return;
  const now = Date.now();
  for (const el of bound) {
    if (!force && (document.activeElement === el || now - (lastEdit.get(el.dataset.k) || 0) < 1500)) continue;
    const v = ctlValue(el);
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
    showLabel(el);
  }
  if (force || now - (lastEdit.get("color") || 0) > 1500) $("colorSel").value = settings.color;
  if (force || now - (lastEdit.get("workspace") || 0) > 1500) { if ([...$("wsSelect").options].some(o => o.value === settings.workspace)) $("wsSelect").value = settings.workspace; }
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t.dataset.view === settings.view);
  $("pauseBtn").textContent = settings.paused ? "Resume" : "Pause";
  $("pauseBtn").classList.toggle("on", settings.paused);
  badges();
}
$("colorSel").onchange = (e) => {
  const c = e.target.value; markEdited(["color", "hsv_min", "hsv_max", "invert_hue"]);
  if (c === "CUSTOM" || c === "ALL" || !S) { setSetting({color: c}); return; }
  const [mn, mx, inv] = ((settings && settings.niryo_presets) ? S.niryo_presets : S.presets)[c];
  setSetting({color: c, hsv_min: mn, hsv_max: mx, invert_hue: inv}); syncControls(true);
};
for (const t of document.querySelectorAll(".tab")) t.onclick = () => setView(t.dataset.view);
function setView(v) { setSetting({view: v}); markEdited(["view"]); syncControls(true); }
for (const b of document.querySelectorAll("[data-reset]")) b.onclick = () => action("reset", {group: b.dataset.reset}).then(() => setTimeout(() => refresh(true), 100));
function badges() {
  if (!settings) return;
  const s = settings, deg = [];
  if (s.deg_brightness !== 1) deg.push("bright"); if (s.deg_shadow > 0) deg.push("shadow");
  if (s.deg_blur > 0) deg.push("blur"); if (s.deg_noise > 0) deg.push("noise");
  $("degBadge").textContent = deg.length ? deg.join(", ") : "off";
  $("degBadge").style.color = deg.length ? "var(--warn)" : "";
  const rec = [];
  if (s.rec_grayworld) rec.push("grey"); if (s.rec_retinex) rec.push("retinex"); if (s.rec_clahe) rec.push("clahe");
  if (Math.abs(s.rec_gamma - 1) > 1e-3) rec.push("gamma"); if (s.undistort) rec.push("undist");
  $("recBadge").textContent = rec.length ? rec.join(", ") : "off";
  $("recBadge").style.color = rec.length ? "var(--ok)" : "";
}

/* ---------------- header buttons ---------------- */
$("pauseBtn").onclick = () => { setSetting({paused: !settings.paused}); markEdited(["paused"]); syncControls(true); };
$("snapBtn").onclick = () => action("snapshot").then(j => flash("Saved " + j.saved)).catch(() => {});
$("recBtn").onclick = () => action("record").then(() => refresh()).catch(() => {});
$("reconnectBtn").onclick = () => action("reconnect").catch(() => {});
$("moveBtn").onclick = () => { if (confirm("The arm will move to the saved observation pose at 40% speed. Workspace clear and e-stop in reach?")) action("move_observation").catch(() => {}); };
$("wsSelect").onchange = (e) => { markEdited(["workspace"]); setSetting({workspace: e.target.value}); };
const rdParams = () => ({shape: $("rdShape").value, color: $("rdColor").value, height_offset: +$("rdHo").value || 0});
$("rdBtn").onclick = async () => {
  $("rdBtn").disabled = true;
  try { await action("robot_detect", rdParams()); } catch (e) {} finally { $("rdBtn").disabled = false; refresh(); }
};
$("repBtn").onclick = () => {
  if (S && S.repeat.running) { action("cancel_repeat").catch(() => {}); return; }
  action("repeat", Object.assign(rdParams(), {n: +$("repN").value || 20})).then(() => refresh()).catch(() => {});
};
for (const [id, out] of [["cb", "cbV"], ["cc", "ccV"], ["cs", "csV"]]) { $(id).oninput = () => $(out).textContent = (+$(id).value).toFixed(2); $(id).oninput(); }
$("saveBoltHsv").onclick = () => action("save_bolt_hsv", {colour: $("boltHsvColour").value})
  .then(j => flash("Bolt HSV saved for " + j.saved + " (configs/bolt_hsv.json)")).catch(() => {});
$("camApply").onclick = () => action("camera", {brightness: +$("cb").value, contrast: +$("cc").value, saturation: +$("cs").value}).catch(() => {});
$("camReset").onclick = () => { for (const id of ["cb", "cc", "cs"]) { $(id).value = 1; $(id).oninput(); } $("camApply").onclick(); };

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
  if (e.target.tagName === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
  const views = ["camera", "processed", "markers", "workspace", "mask", "edges", "split"];   // 8, 9, 0: Bolt views
  if (e.key >= "1" && e.key <= "7") { setView(views[+e.key - 1]); e.preventDefault(); }
  else if (e.key === "8" || e.key === "9" || e.key === "0") { setView({"8": "bolt", "9": "bolt_ws", "0": "compare"}[e.key]); e.preventDefault(); }
  else if (e.key === " ") { $("pauseBtn").onclick(); e.preventDefault(); }
  else if (e.key === "s" || e.key === "S") $("snapBtn").onclick();
  else if (e.key === "r" || e.key === "R") $("recBtn").onclick();
  else if (e.key === "g" || e.key === "G") { $("gridChk").checked = !grid; $("gridChk").onchange({target: $("gridChk")}); }
  else if (e.key === "a" || e.key === "A") { $("axesChk").checked = !axes; $("axesChk").onchange({target: $("axesChk")}); }
  else if (e.key === "p" || e.key === "P") togglePick();
  else if (e.key === "Escape") togglePick(false);
});

/* ---------------- state polling and panels ---------------- */
function drawHist(h) {
  const c = $("hist"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = "rgba(255,255,255,.06)"; g.lineWidth = 1;
  for (let i = 1; i < 4; i++) { g.beginPath(); g.moveTo(W * i / 4, 0); g.lineTo(W * i / 4, H); g.stroke(); }
  if (!h) return;
  const cols = ["240,86,92", "56,201,138", "78,161,255"];
  g.globalCompositeOperation = "lighter";
  h.forEach((ch, k) => {
    const n = ch.length;
    g.beginPath(); g.moveTo(0, H);
    ch.forEach((v, i) => g.lineTo(i / (n - 1) * W, H - 4 - v * (H - 10)));
    g.lineTo(W, H); g.closePath();
    g.fillStyle = `rgba(${cols[k]},.28)`; g.fill();
    g.strokeStyle = `rgba(${cols[k]},.9)`; g.lineWidth = 2; g.stroke();
  });
  g.globalCompositeOperation = "source-over";
}
function kv(el, pairs) { el.innerHTML = pairs.map(([k, v]) => `<span>${esc(k)}</span><span>${v}</span>`).join(""); }
const ok = (t) => `<span style="color:var(--ok)">${t}</span>`, bad = (t) => `<span style="color:var(--bad)">${t}</span>`, warnTxt = (t) => `<span style="color:var(--warn)">${t}</span>`;

function render() {
  const st = S.stats || {}, rb = S.robot || {};
  // header
  $("srcLabel").textContent = S.source;
  $("connDot").className = "dot " + (!S.is_robot ? "warn" : rb.connected ? "ok" : "bad");
  $("wsPill").textContent = `${settings.workspace}  ratio ${fmt(S.ratio, 3)}`;
  $("fpsPill").textContent = `${fmt(st.fps, 1)} fps`;
  $("recPill").style.display = S.recording ? "" : "none";
  $("recBtn").textContent = S.recording ? "Stop" : "Record"; $("recBtn").classList.toggle("on", !!S.recording);
  // footer
  $("fRes").textContent = st.width ? `${st.width}x${st.height}` : "-";
  $("fId").textContent = since; $("fGrab").textContent = fmt(st.grab_ms, 0) + " ms"; $("fProc").textContent = fmt(st.proc_ms, 0) + " ms";
  // robot
  const robotOnly = S.is_robot;
  for (const id of ["rdBtn", "repBtn", "reconnectBtn", "camApply", "camReset", "wsSelect"]) $(id).disabled = !robotOnly || (!rb.connected && id !== "reconnectBtn");
  $("moveBtn").style.display = S.allow_move ? "" : "none"; $("moveBtn").disabled = !rb.connected || !!S.busy;
  $("robotBadge").innerHTML = !robotOnly ? warnTxt("replay") : rb.connected ? ok("connected") : bad("offline");
  if (!imgW) $("nosignal").textContent = robotOnly && !rb.connected ? `Robot offline at ${rb.host}, retrying every 3 s. Check: ping -c 4 ${rb.host} and nc -vz ${rb.host} 40001` : "Waiting for frames...";
  if (robotOnly) {
    kv($("robotKv"), [
      ["host", esc(rb.host || "-")],
      ["frames via", rb.frames ? (rb.frames.startsWith("ROS") ? ok(esc(rb.frames)) : warnTxt(esc(rb.frames))) : "-"],
      ["calibration", rb.calibration_needed === undefined ? "-" : rb.calibration_needed ? bad("NEEDED") : ok("ok")],
      ["tool", esc(rb.tool || "-")],
      ["learning mode", rb.learning_mode === undefined ? "-" : rb.learning_mode ? warnTxt("on") : "off"],
      ["motor errors", rb.motor_errors ? bad("yes") : rb.motor_errors === false ? "none" : "-"],
      ["Pi temp", rb.rpi_temperature !== undefined ? fmt(rb.rpi_temperature, 0) + " C" : "-"],
      ["stream b/c/s", rb.camera_params ? rb.camera_params.map(v => fmt(v, 2)).join(" / ") : "-"],
      ["crop scale", S.mm_per_px ? fmt(S.mm_per_px, 3) + " mm/px" : warnTxt("unknown (size filter off)")],
      ["status", S.busy ? warnTxt(esc(S.busy)) : rb.connected ? "idle" : bad(esc((rb.error || "not connected").slice(0, 60)))],
    ]);
    const ws = rb.workspaces || [];
    const sel = $("wsSelect"), cur = [...sel.options].map(o => o.value).join("|");
    const want = (ws.includes(settings.workspace) ? ws : [settings.workspace, ...ws]);
    if (cur !== want.join("|")) { sel.innerHTML = want.map(w => `<option>${esc(w)}</option>`).join(""); sel.value = settings.workspace; }
  } else {
    kv($("robotKv"), [["mode", "replaying frames"], ["robot features", "disabled"],
                      ["crop scale", S.mm_per_px ? fmt(S.mm_per_px, 3) + " mm/px" : "unknown (use --mm-per-px)"]]);
    $("wsSelect").innerHTML = `<option>${esc(settings.workspace)}</option>`;
  }
  const rd = S.robot_detection;
  if (rd) {
    const age = Math.round(Date.now() / 1000 - rd.time);
    $("rdResult").innerHTML = `<div class="result">${rd.found
      ? `<div class="big">${esc(rd.color)} ${esc(rd.shape)}</div>x ${fmt(rd.x_mm)} mm, y ${fmt(rd.y_mm)} mm, z ${fmt(rd.z_mm)} mm, yaw ${fmt(rd.yaw_deg)}&deg;<br>`
        + (rd.rel ? `workspace rel ${fmt(rd.rel[0], 3)}, ${fmt(rd.rel[1], 3)} (green outline in Workspace view)<br>` : "")
      : `<div class="big" style="color:var(--bad)">Nothing found</div>`}
      <span style="color:var(--mute)">filter ${esc(rd.filter)}, ${fmt(rd.detect_s, 2)} s, ${age} s ago</span></div>`;
  }
  const rp = S.repeat;
  $("repBtn").textContent = rp.running ? "Cancel" : "Repeat";
  if (rp.running || rp.summary) {
    let h = `<div class="result">`;
    if (rp.running) h += `Repeat ${rp.done}/${rp.total}<div class="progress"><i style="width:${100 * rp.done / Math.max(1, rp.total)}%"></i></div>`;
    const sm = rp.summary;
    if (sm) {
      h += `<div class="big">Found ${sm.found}/${sm.n}</div>`;
      if (sm.found) h += `x ${fmt(sm.x_mean)} &plusmn; ${fmt(sm.x_std, 2)} mm (range ${fmt(sm.x_range, 2)})<br>y ${fmt(sm.y_mean)} &plusmn; ${fmt(sm.y_std, 2)} mm (range ${fmt(sm.y_range, 2)})<br>`
        + `shapes ${esc(Object.entries(sm.shapes).map(([k, v]) => k + " " + v).join(", "))}<br>colours ${esc(Object.entries(sm.colors).map(([k, v]) => k + " " + v).join(", "))}<br>`;
      h += `<span style="color:var(--mute)">${esc(rp.file || "")}</span>`;
    }
    $("repResult").innerHTML = h + "</div>";
  }
  // stats
  drawHist(st.hist);
  const m = st.mean_rgb || [0, 0, 0];
  $("bars").innerHTML = ["R", "G", "B"].map((c, i) => `<span style="color:${["#f0565c", "#38c98a", "#4ea1ff"][i]}">${c}</span><div class="bar"><i style="width:${m[i] / 2.55}%;background:${["#f0565c", "#38c98a", "#4ea1ff"][i]}"></i></div><span style="font-family:var(--mono);text-align:right">${fmt(m[i], 0)}</span>`).join("");
  const gc = st.green_cast;
  kv($("statKv"), [
    ["brightness (camera / processed)", `${fmt(st.brightness_raw, 0)} / ${fmt(st.brightness, 0)}`],
    ["green cast G/((R+B)/2)", gc === undefined ? "-" : (gc > 1.08 ? warnTxt(fmt(gc, 3)) : fmt(gc, 3))],
    ["marker candidates", st.markers_found ?? "-"],
    ["workspace crop", st.workspace_ok ? ok("found") : bad("not found")],
  ]);
  $("markBadge").innerHTML = st.workspace_ok ? ok("workspace ok") : bad(`markers ${st.markers_found ?? 0}`);
  // detections
  const dets = st.detections || [];
  const nOk = dets.filter(d => d.ok).length;
  $("detBadge").textContent = nOk + (dets.length > nOk ? ` (+${dets.length - nOk} rejected)` : "");
  const sz = d => d.w_mm !== undefined ? `${fmt(d.w_mm, 0)}x${fmt(d.h_mm, 0)} mm` : `${fmt(d.w_px, 0)}x${fmt(d.h_px, 0)} px`;
  const sw = {RED: "#ff5a5a", GREEN: "#5fe35f", BLUE: "#3c9bff"};
  $("detBody").innerHTML = dets.length ? dets.map(d => d.ok
      ? `<tr><td>${d.id}</td><td style="color:${sw[d.color] || "inherit"}">${esc(d.color)}</td><td>${esc(d.shape)}</td><td>${d.votes}/3</td><td>${fmt(d.x_rel, 3)}</td><td>${fmt(d.y_rel, 3)}</td><td>${sz(d)}</td></tr>`
      : `<tr style="color:var(--mute)"><td>-</td><td>${esc(d.color)}</td><td colspan="5" style="text-align:left">${esc(d.reason)}</td></tr>`).join("")
    : `<tr><td colspan="7" style="text-align:center;color:var(--mute)">${st.workspace_ok ? "nothing above min area" : "no workspace crop"}</td></tr>`;
  // second camera and accuracy scores
  renderBolt();
  renderEngine();
  renderTrace();
  // undistort only with intrinsics
  $("undistRow").style.opacity = S.has_intrinsics ? 1 : 0.4;
  $("undistRow").querySelector("input").disabled = !S.has_intrinsics;
  // log
  const lg = $("log"), atBottom = lg.scrollTop + lg.clientHeight >= lg.scrollHeight - 4;
  lg.textContent = (S.log || []).join("\n");
  if (atBottom) lg.scrollTop = lg.scrollHeight;
  $("savedNote").textContent = S.last_saved ? "Last saved: " + S.last_saved : "Snapshots and recordings go to data/gui/";
}

function scoreCell(e) {
  if (!e) return `<td style="color:var(--mute)">-</td>`;
  const c = e.score >= 80 ? "var(--ok)" : e.score >= 60 ? "var(--warn)" : "var(--bad)";
  const parts = Object.entries(e.components).filter(([k]) => !["clipped", "dark", "px_per_mm"].includes(k))
    .map(([k, v]) => `${k} ${Number(v).toFixed(2)}`).join("\n");
  const extra = `\nseen ${e.seen}/${e.frames} frames` + (e.spread_mm !== null && e.spread_mm !== undefined ? `, spread ${Number(e.spread_mm).toFixed(2)} mm` : "")
    + (e.pos_mm ? `\nat ${fmt(e.pos_mm[0])}, ${fmt(e.pos_mm[1])} mm` : "");
  return `<td style="color:${c}" title="${esc(parts + extra)}">${fmt(e.score, 0)}</td>`;
}
function renderEngine() {
  const e = S.engine;
  if (!e || e.error) {
    $("engineBadge").textContent = e && e.error ? "error" : "off";
    kv($("engineKv"), [["engine", e && e.error ? bad(esc(e.error.slice(0, 80))) : "not running (start scripts/perception_engine.py)"]]);
    $("engineBody").innerHTML = "";
    return;
  }
  const c = e.cameras || {}, g = e.geometry || {}, r = e.robot || {}, ld = e.last_detect;
  const cam = n => c[n] ? (c[n].live ? ok(`live ${fmt(c[n].fps, 0)} fps`) : warnTxt(c[n].error ? esc(c[n].error) : "no frames")) : "off";
  $("engineBadge").textContent = (e.busy ? e.busy : (r.moving ? "arm moving" : "idle")) + (g.cal_id ? ` | cal ${g.cal_id}` : "");
  kv($("engineKv"), [
    ["cameras", `wrist ${cam("wrist")}, bolt ${cam("bolt")}`],
    ["robot", (r.connected ? ok("connected") : bad("not connected")) + (r.controller ? ` | in control: ${esc(r.controller)}` : "") + (r.moving ? ` | ${warnTxt("moving: " + esc(r.moving))}` : ` | still ${fmt(r.since_motion_s, 0)} s`)],
    ["workspace", g.cal_id ? `${esc(e.workspace)}: ${fmt(g.ws_short_mm, 1)} mm, cal ${esc(g.cal_id)}` : "-"],
    ["last detection", ld ? `${esc(ld.time.slice(11))} ${esc(ld.mode)}: ${ld.found ? esc((ld.piece || "") + " from " + (ld.camera || "?")) : bad("nothing found")} (${fmt(ld.detect_s, 2)} s)` : "-"],
  ]);
  const rows = e.world || [];
  $("engineBody").innerHTML = rows.length ? rows.map(w => `<tr><td>${esc(w.piece)}</td><td>${esc(w.best)}</td>${scoreCell(w.cams.wrist)}${scoreCell(w.cams.bolt)}<td>${w.diff_mm !== undefined && w.diff_mm !== null ? fmt(w.diff_mm, 1) + " mm" : "-"}</td></tr>`).join("")
    : `<tr><td colspan="5" style="text-align:center;color:var(--mute)">${e.world_age_s === null ? "waiting for frames" : "no pieces"}</td></tr>`;
}
let lastTraceKey = "";
function renderTrace() {
  const t = S.engine && !S.engine.error ? S.engine.trace : null;
  const key = t ? JSON.stringify([t.id, t.plan, t.motions, t.outcome]) : "none";
  if (key === lastTraceKey) return;
  lastTraceKey = key;
  if (!t) {
    $("traceBadge").textContent = S.engine && !S.engine.error ? "no trial yet" : "engine off";
    $("traceBody").innerHTML = `<div class="note">${S.engine && !S.engine.error ? "Fills in when a trial asks the engine to detect (runTrials.py or test_local_all.py)." : "Needs the perception engine (scripts/perception_engine.py)."}</div>`;
    return;
  }
  const steps = (t.steps || []).slice();
  if (t.found) {
    const p = t.plan;
    if (p) {
      const items = [
        ["pick offset", `${esc(p.camera || "?")} dx ${fmt(p.dx, 1)}, dy ${fmt(p.dy, 1)} mm (configs/pick_offsets.json, or --dx/--dy/--bolt-dx/--bolt-dy)`],
        ["final pick pose", `x ${fmt(p.pick_mm[0], 1)}, y ${fmt(p.pick_mm[1], 1)}, z ${fmt(p.pick_mm[2], 1)} mm`],
        ["roll / pitch / yaw", `${fmt(p.rpy[0], 2)} / ${fmt(p.rpy[1], 2)} / ${fmt(p.rpy[2], 2)} rad`],
        ["height offset", `${fmt(p.height_offset_mm, 1)} mm (already in z)`],
      ];
      if (p.note) items.push(["note", esc(p.note)]);
      steps.push({title: "Task logic: pick offset and final coordinates", status: "ok", items, raw: true});
    } else {
      steps.push({title: "Task logic: pick offset and final coordinates", status: "info", items: [["", "waiting for the trial script (older scripts do not report this)"]], raw: true});
    }
  }
  if ((t.motions || []).length) {
    const rows = t.motions.map(m => [esc(m.call), esc(m.detail || ""), m.dur_s === null ? "running" : fmt(m.dur_s, 1) + " s",
      m.ok === null ? warnTxt("...") : m.ok ? ok("ok") : bad("error")]);
    const st = t.motions.some(m => m.ok === false) ? "bad" : t.motions.some(m => m.ok === null) ? "info" : "ok";
    steps.push({title: "Execution: arm motions", status: st, items: [], table: {head: ["call", "target", "time", ""], rows}, raw: true});
  }
  if (t.outcome) {
    const s = t.outcome.success, txt = s === 1 || s === "1" ? ok("picked and placed") : s === 0 || s === "0" ? bad("failed") : warnTxt("excluded (not counted)");
    const items = [["result", txt]];
    if (t.outcome.notes) items.push(["notes", esc(t.outcome.notes)]);
    steps.push({title: "Outcome", status: s === 1 || s === "1" ? "ok" : s === 0 || s === "0" ? "bad" : "warn", items, raw: true});
  }
  $("traceBadge").textContent = `#${t.id} ${t.time.slice(11)} ` + (t.found ? `${t.piece || ""} from ${t.camera || "?"}` : "nothing found");
  $("traceBody").innerHTML = steps.map((s, i) => {
    const items = (s.items || []).map(([k, v]) => `<span>${s.raw ? k : esc(k)}</span><span>${s.raw ? v : esc(v)}</span>`).join("");
    const tb = s.table ? `<table><thead><tr>${s.table.head.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${
      s.table.rows.map(r => `<tr>${r.map(c => `<td>${s.raw ? c : esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>` : "";
    return `<div class="tstep ${s.status}"><h4><i>${i + 1}</i>${esc(s.title)}</h4>${items ? `<div class="tkv">${items}</div>` : ""}${tb}</div>`;
  }).join("") + `<div class="note">detect ${fmt(t.detect_s, 2)} s, calibration id ${esc(t.cal_id || "-")}</div>`;
}
function renderBolt() {
  const b = S.bolt || {}, on = !!b.enabled;
  for (const t of document.querySelectorAll(".boltTab")) t.style.opacity = on ? 1 : 0.45;
  $("boltPill").style.display = on || b.error ? "" : "none";
  $("boltDot").className = "dot " + (on && b.live ? "ok" : on ? "warn" : "bad");
  $("boltPillTxt").textContent = on ? `Bolt ${fmt(b.fps, 0)} fps` : "Bolt off";
  $("saveBoltHsv").disabled = !on;
  if (!on) {
    $("scoreBadge").innerHTML = warnTxt("Bolt off");
    kv($("boltKv"), [["Femto Bolt", b.error ? bad(esc(b.error.slice(0, 70))) : "start NedVision with --bolt"]]);
    $("scoreBody").innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--mute)">needs the second camera</td></tr>`;
    return;
  }
  const ks = b.keystone;
  kv($("boltKv"), [
    ["Bolt", esc(b.label || "-")],
    ["capture", b.width ? `${b.width}x${b.height}, ${fmt(b.fps, 1)} fps, proc ${fmt(b.proc_ms, 0)} ms` : "-"],
    ["workspace", b.workspace_ok ? ok("found") : bad(`not found (${b.markers_found ?? 0} markers)`)],
    ["tilt (keystone)", ks === null || ks === undefined ? "-" : (ks < 0.10 ? fmt(100 * ks, 0) + " %" : warnTxt(fmt(100 * ks, 0) + " %"))],
    ["resolution", b.px_per_mm ? `${fmt(b.px_per_mm, 2)} px/mm (crop ${fmt(b.mm_per_px, 3)} mm/px)` : warnTxt("needs mm/px from the robot")],
    ["brightness / clipped", `${fmt(b.brightness, 0)} / ${fmt(100 * (b.clipped || 0), 1)} %`],
    ["colour thresholds", esc(b.hsv_source || "-")],
  ]);
  const rows = S.scores || [];
  const nBolt = rows.filter(r => r.best === "bolt" && r.cams.wrist).length, nBoth = rows.filter(r => r.cams.wrist && r.cams.bolt).length;
  $("scoreBadge").textContent = rows.length ? `${rows.length} piece(s), Bolt better on ${nBolt}/${nBoth}` : "no pieces";
  $("scoreBody").innerHTML = rows.length ? rows.map(r => `<tr><td>${esc(r.piece)}</td><td>${esc(r.best)}</td>${scoreCell(r.cams.wrist)}${scoreCell(r.cams.bolt)}<td>${r.diff_mm !== undefined && r.diff_mm !== null ? fmt(r.diff_mm, 1) + " mm" : "-"}</td></tr>`).join("")
    : `<tr><td colspan="5" style="text-align:center;color:var(--mute)">no pieces seen in the last frames</td></tr>`;
}

let firstState = true;
async function refresh(force) {
  try {
    const r = await fetch("/state", {cache: "no-store"});
    S = await r.json();
    const local = settings;
    settings = Object.assign({}, S.settings, pending);
    if (firstState || force) { syncControls(true); firstState = false; } else syncControls(false);
    render();
  } catch (e) { $("connDot").className = "dot bad"; $("srcLabel").textContent = "GUI server not responding"; }
}
setInterval(refresh, 300);
refresh(true);
frameLoop();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
