"""A stand-in robot and Bolt for running the whole stack without the lab (scripts/perception_engine.py --fake).

FakeRobot answers the PyNiryo calls the engine, runTrials, test_local_all and NedVision make, with the
wrist camera replaying a NedVision snapshot (data/gui/snap_*/raw.png) and a simple flat mapping from
workspace-relative positions to robot coordinates. Motion calls just wait a moment. ReplayCamera plays
a folder or image as the Femto Bolt. Nothing here is used when the real robot is connected.
"""
import glob
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

DEFAULT_WRIST = "data/gui/snap_20261201_150235/raw.png"
DEFAULT_BOLT = "snapshots/bolt_live/bolt_20261201_150231_raw.jpg"


class FakePose(SimpleNamespace):
    def to_list(self):
        return [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]


class FakeRobot:
    """Enough of pyniryo.NiryoRobot for an offline run. Workspace 'Test_2', 170 x 168 mm."""

    def __init__(self, host="fake", wrist_image=DEFAULT_WRIST, ratio=None, motion_s=0.3):
        self.host = host
        p = Path(wrist_image)
        files = sorted(glob.glob(str(p / "*.png"))) if p.is_dir() else [str(p)]
        self.frames = [cv2.imencode(".jpg", cv2.imread(f), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                       for f in files if cv2.imread(f) is not None]
        if not self.frames:
            raise FileNotFoundError(f"no wrist replay image at {wrist_image}")
        info = Path(files[0]).with_name("info.json")
        self.ratio = ratio or (json.loads(info.read_text()).get("workspace_ratio", 1.0) if info.exists() else 1.0)
        self.i = 0
        self.motion_s = motion_s
        self.learning = False
        self.lock = threading.Lock()
        # workspace corners in robot metres: (0,0) -> m1 ... like Test_2 seen from the robot base
        # sized like the real Test_2 (1 Dec: 0.8397 mm/px x 200 px = 167.9 mm short side, ratio 1.0146)
        self.origin, self.ex, self.ey = (0.373, 0.085), (0.0, -0.1704), (-0.1679, 0.0)

    # ---- motion (just wait)
    def _move(self, *a, **k):
        time.sleep(self.motion_s)

    move_joints = move_pose = pick_from_pose = place_from_pose = move_to_home_pose = _move
    calibrate_auto = request_new_calibration = _move

    def set_learning_mode(self, on):
        self.learning = bool(on)

    def set_arm_max_velocity(self, v):
        pass

    def clear_collision_detected(self):
        pass

    def update_tool(self):
        pass

    def close_connection(self):
        pass

    # ---- read-only
    def need_calibration(self):
        return False

    def get_learning_mode(self):
        return self.learning

    def get_current_tool_id(self):
        return 11

    def get_workspace_list(self):
        return ["Test_2"]

    def get_workspace_ratio(self, ws):
        return self.ratio

    def get_target_pose_from_rel(self, ws, height_offset, x_rel, y_rel, yaw_rad):
        x = self.origin[0] + self.ex[0] * x_rel + self.ey[0] * y_rel
        y = self.origin[1] + self.ex[1] * x_rel + self.ey[1] * y_rel
        return FakePose(x=x, y=y, z=0.045 + height_offset, roll=0.0, pitch=1.57, yaw=yaw_rad)

    def get_target_pose_from_cam(self, ws, height_offset, shape, color):
        return False, None, shape, color

    def get_img_compressed(self):
        with self.lock:
            self.i += 1
            return self.frames[(self.i - 1) % len(self.frames)]

    def get_hardware_status(self):
        return SimpleNamespace(hardware_version="fake", calibration_needed=False, hardware_errors=[0] * 7,
                               error_message="",
                               rpi_temperature=40, connection_up=True, hardware_state="OK")

    def get_joints(self):
        return [0.0] * 6

    def get_pose(self):
        return FakePose(x=0.25, y=0.0, z=0.3, roll=0.0, pitch=1.57, yaw=0.0)

    def get_image_parameters(self):
        return (1.0, 1.0, 1.0)

    def get_camera_intrinsics(self):
        raise NotImplementedError("fake robot has no intrinsics")


class ReplayCamera:
    """Plays an image or a folder of images as the Femto Bolt (BoltCamera's calls)."""

    def __init__(self, path=DEFAULT_BOLT, fps=5.0):
        p = Path(path)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")) if p.is_dir() else [p]
        self.frames = [img for img in (cv2.imread(str(f)) for f in files) if img is not None]
        if not self.frames:
            raise FileNotFoundError(f"no Bolt replay image at {path}")
        self.height, self.width = self.frames[0].shape[:2]
        self.label = f"Bolt replay: {p.name}"
        self.fps, self.error, self.index = fps, "", None
        self._id, self._t = 0, 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(1.0 / self.fps):
            with self._cond:
                self._id, self._t = self._id + 1, time.time()
                self._cond.notify_all()

    def is_live(self):
        return self._t and time.time() - self._t < 1.0

    def wait_frame_stamped(self, after_id=0, timeout=2.0):
        with self._cond:
            if self._id <= after_id:
                self._cond.wait(timeout)
            if self._id <= after_id:
                return None, after_id, 0.0
            return self.frames[(self._id - 1) % len(self.frames)].copy(), self._id, self._t

    def wait_frame(self, after_id=0, timeout=2.0):
        f, i, _ = self.wait_frame_stamped(after_id, timeout)
        return f, i
