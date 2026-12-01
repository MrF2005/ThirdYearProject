"""PERCEPTION layer, second camera: the Orbbec Femto Bolt's colour camera, fixed above the mat.

Added 1 Dec 2026. macOS sees the Bolt's RGB camera as a normal UVC webcam, so OpenCV reads it
through AVFoundation and no Orbbec SDK is needed (the SDK's depth engine has no macOS build, and
depth and infrared are not used here).

OpenCV only knows cameras by index, and the order changes (e.g. when the iPhone's Continuity
Camera connects), so the Bolt is found by the one thing the other cameras cannot do: deliver
3840x2160. A background thread keeps the newest frame, like camera_stream.RosCameraStream does
for the wrist camera:

    cam = BoltCamera(width=3840, height=2160).start()
    frame, frame_id = cam.wait_frame(after_id=0, timeout=2.0)
    cam.stop()

Terminal needs Camera permission (System Settings > Privacy & Security > Camera).
"""
import threading
import time

import cv2

BOLT_SIGNATURE = (3840, 2160)


def find_bolt(max_index=4, log=print):
    """Index of the camera that delivers 3840x2160, or None."""
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, BOLT_SIGNATURE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, BOLT_SIGNATURE[1])
        frame = None
        t_end = time.perf_counter() + 3.0
        while time.perf_counter() < t_end:
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                break
            time.sleep(0.05)
        cap.release()
        if frame is not None and tuple(frame.shape[1::-1]) == BOLT_SIGNATURE:
            return i
    return None


class BoltCamera:
    def __init__(self, index=None, width=3840, height=2160, log=print, stale_after=1.0):
        self.index, self.width, self.height, self.log = index, int(width), int(height), log
        self.stale_after = stale_after
        self._cap = None
        self._frame, self._id, self._t = None, 0, 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self.fps = 0.0
        self.error = ""

    @property
    def label(self):
        return f"Femto Bolt RGB (index {self.index}, {self.width}x{self.height})"

    # ---- public
    def start(self):
        if self.index is None:
            self.index = find_bolt(log=self.log)
            if self.index is None:
                raise RuntimeError("Femto Bolt not found: no camera delivered 3840x2160. Plugged in? "
                                   "Terminal allowed to use the camera?")
        if not self._open():
            raise RuntimeError(f"Femto Bolt on index {self.index} gave no frames")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.log(f"Femto Bolt: capturing on index {self.index} at {self.width}x{self.height}")
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_live(self):
        return self._frame is not None and time.time() - self._t < self.stale_after

    def wait_frame(self, after_id=0, timeout=2.0):
        """(frame, frame_id) for the first frame newer than after_id, or (None, after_id)."""
        with self._cond:
            if self._id <= after_id:
                self._cond.wait(timeout)
            if self._id <= after_id or self._frame is None:
                return None, after_id
            return self._frame, self._id

    def latest(self):
        with self._cond:
            return self._frame, self._id

    # ---- capture
    def _open(self, timeout=6.0):
        """Open and wait for the first good frame (AVFoundation drops a few after a resolution change)."""
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            if ok and frame is not None:
                self._cap = cap
                self.height, self.width = frame.shape[:2]
                self._publish(frame)
                return True
            time.sleep(0.05)
        cap.release()
        return False

    def _publish(self, frame):
        now = time.time()
        with self._cond:
            if self._t:
                inst = 1.0 / max(now - self._t, 1e-3)
                self.fps = inst if not self.fps else 0.9 * self.fps + 0.1 * inst
            self._frame, self._id, self._t = frame, self._id + 1, now
            self._cond.notify_all()

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if ok and frame is not None:
                fails = 0
                self.error = ""
                self._publish(frame)
                continue
            fails += 1
            time.sleep(0.03)
            if fails % 60 == 0:          # ~2 s without frames: reopen
                self.error = "no frames, reopening"
                self.log("Femto Bolt: no frames for ~2 s, reopening the camera")
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                if not self._open():
                    self.error = "camera gave no frames"
                    self._stop.wait(2.0)
