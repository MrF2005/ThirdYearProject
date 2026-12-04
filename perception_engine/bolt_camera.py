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
        self.req_w, self.req_h = int(width), int(height)    # what we ask for (width/height = what we get)
        self.size_warning = ""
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
        asked = "" if (self.width, self.height) == (self.req_w, self.req_h) else f", asked {self.req_w}x{self.req_h}"
        return f"Femto Bolt RGB (index {self.index}, {self.width}x{self.height}{asked})"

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

    def wait_frame_stamped(self, after_id=0, timeout=2.0):
        """(frame, frame_id, capture_time) for the first frame newer than after_id, or (None, after_id, 0)."""
        with self._cond:
            if self._id <= after_id:
                self._cond.wait(timeout)
            if self._id <= after_id or self._frame is None:
                return None, after_id, 0.0
            return self._frame, self._id, self._t

    def latest(self):
        with self._cond:
            return self._frame, self._id

    # ---- capture
    def _open(self, timeout=6.0, tries=3):
        """Open and wait for the first good frame (AVFoundation drops a few after a resolution change).

        2 Dec 2026: always asks for the requested size (not the last size received), and checks the
        size of the frames that actually arrive. Just after a USB reconnect AVFoundation can hand
        out the camera's default 1920x1080 although 3840x2160 was asked for (2 Dec: px/mm halved
        for 18 trials and nothing said so), so a wrong size is retried after a pause, and if it
        persists the camera is used with a WARNING in the log, in self.size_warning and the label."""
        for attempt in range(1, tries + 1):
            cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap.release()
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
            frame = None
            t_end = time.perf_counter() + timeout
            while time.perf_counter() < t_end:
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
                    break
                time.sleep(0.05)
            if frame is None:
                cap.release()
                return False
            got = (frame.shape[1], frame.shape[0])
            if got != (self.req_w, self.req_h) and attempt < tries:
                self.log(f"Femto Bolt: asked for {self.req_w}x{self.req_h}, got {got[0]}x{got[1]}; "
                         f"retrying in 1.5 s ({attempt}/{tries - 1})")
                cap.release()
                time.sleep(1.5)
                continue
            self._cap = cap
            self.width, self.height = got
            if got != (self.req_w, self.req_h):
                self.size_warning = (f"capturing at {got[0]}x{got[1]}, not the {self.req_w}x{self.req_h} asked for: "
                                     "restart the engine (close other apps using the camera first)")
                self.log("WARNING Femto Bolt: " + self.size_warning)
            else:
                self.size_warning = ""
            self._publish(frame)
            return True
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
                # 2 Dec 2026: the index can change when USB devices reconnect (unplugging a monitor
                # from the dock did it), so look for the Bolt again instead of reopening the old
                # index, which may now be another camera or nothing.
                idx = find_bolt(log=self.log)
                if idx is None:
                    self.error = "Femto Bolt not found (no camera delivers 3840x2160 yet); retrying"
                    self.log("Femto Bolt: " + self.error)
                    self._stop.wait(2.0)
                    continue
                if idx != self.index:
                    self.log(f"Femto Bolt: now on index {idx} (was {self.index})")
                    self.index = idx
                if not self._open():
                    self.error = "camera gave no frames"
                    self._stop.wait(2.0)
                else:
                    self.log(f"Femto Bolt: back, capturing on index {self.index} at {self.width}x{self.height}")
