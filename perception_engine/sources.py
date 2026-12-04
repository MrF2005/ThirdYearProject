"""PERCEPTION ENGINE layer: the two camera streams, owned by the engine process only.

Before the engine, three processes opened cameras on their own (NedVision its ROS stream and the
Bolt, the trial scripts the Bolt again and wrist frames through the robot server), so the live view
could show something different from what a trial used. Now only the engine opens them, and
NedVision and the scripts get frames and detections from it.

Every frame carries the time it arrived. The wrist camera moves with the arm, and a pick changes
what either camera sees, so detection only uses frames that arrived after the arm last moved plus a
settle time (PerceptionEngine.fresh_after()).

Wrist frames for detection come one of two ways (--wrist-frames):
  tcp  (default) robot.get_img_compressed() through the engine's robot link, as runTrials did
       before, so the baseline stays comparable; always taken after the last move returned
  ros  the ROS bridge stream (port 9090) that also feeds NedVision while the arm moves; only frames
       stamped after the settle time count
"""
import threading
import time

import cv2

from perception_engine import vision
from perception_engine.camera_stream import RosCameraStream


class WristSource:
    name = "wrist"

    def __init__(self, host, link, ros_port=9090, use_ros=True, log=print):
        self.link, self.log = link, log
        self.stream = RosCameraStream(host, ros_port, log=log) if use_ros else None
        self._fps, self._last = 0.0, (0, 0.0)
        self.label = f"Vision Set (wrist) via {'ROS bridge + ' if use_ros else ''}TCP"

    def start(self):
        if self.stream is not None:
            self.stream.start()
        return self

    def stop(self):
        if self.stream is not None:
            self.stream.stop()

    def live(self):
        return self.stream is not None and self.stream.is_live()

    def _track_fps(self, fid, t):
        lid, lt = self._last
        if fid > lid and lt and t > lt:
            inst = (fid - lid) / (t - lt)
            self._fps = inst if not self._fps else 0.8 * self._fps + 0.2 * inst
        self._last = (fid, t)

    def fps(self):
        return self._fps if self.live() else 0.0

    def viewer_jpeg(self, after_id, timeout=1.0):
        """(jpeg, id, t) from the ROS stream for viewers, or (None, after_id, 0) if it is not live."""
        if self.stream is None:
            time.sleep(min(timeout, 0.5))
            return None, after_id, 0.0
        jpeg, fid, t = self.stream.wait_frame_stamped(after_id, timeout)
        if jpeg is not None:
            self._track_fps(fid, t)
        return jpeg, fid, t

    def latest_image(self, after_t=0.0, timeout=0.5):
        """Newest ROS frame newer than after_t, decoded (no robot call), or (None, 0)."""
        if not self.live():
            return None, 0.0
        jpeg, fid, t = self.stream.wait_frame_stamped(0, timeout)
        if jpeg is None or t <= after_t:
            return None, 0.0
        return vision.decode_jpeg(jpeg), t

    def grab(self, n, after_t, mode="tcp", timeout=3.0):
        """n frames [(image, arrival_time)], every one newer than after_t."""
        if mode == "ros" and self.live():
            out, last_id, t_end = [], 0, time.time() + timeout + n * 0.2
            while len(out) < n and time.time() < t_end:
                jpeg, fid, t = self.stream.wait_frame_stamped(last_id, 0.5)
                if jpeg is None:
                    continue
                last_id = fid
                if t > after_t:
                    out.append((vision.decode_jpeg(jpeg), t))
            if len(out) == n:
                return out
            self.log(f"wrist: ROS stream gave {len(out)}/{n} fresh frames, using TCP for the rest")
            return out + self.grab(n - len(out), after_t, "tcp", timeout)
        wait = after_t - time.time()
        if wait > 0:
            time.sleep(wait)
        out = []
        for _ in range(n):
            raw = self.link.call("get_img_compressed")
            out.append((vision.decode_jpeg(raw), time.time()))
        return out


class BoltSource:
    name = "bolt"

    def __init__(self, camera, log=print):
        self.cam, self.log = camera, log      # perception_engine.bolt_camera.BoltCamera (or a replay)
        self._jpeg = (0, None, 0.0, None)     # (frame id, jpeg, t, max_w) cache for viewers
        self._jlock = threading.Lock()

    @property
    def label(self):
        return self.cam.label

    def start(self):
        self.cam.start()
        return self

    def stop(self):
        self.cam.stop()

    def live(self):
        return self.cam.is_live()

    def fps(self):
        return getattr(self.cam, "fps", 0.0)

    def error(self):
        return getattr(self.cam, "error", "")

    def size(self):
        return getattr(self.cam, "width", None), getattr(self.cam, "height", None)

    def latest_image(self, after_t=0.0, timeout=0.5):
        frame, fid, t = self.cam.wait_frame_stamped(0, timeout)
        if frame is None or t <= after_t:
            return None, 0.0
        return frame, t

    def grab(self, n, after_t, timeout=3.0):
        """n distinct frames [(image, capture_time)], every one newer than after_t."""
        out, last_id, t_end = [], 0, time.time() + timeout + n * 0.3
        while len(out) < n and time.time() < t_end:
            frame, fid, t = self.cam.wait_frame_stamped(last_id, 0.5)
            if frame is None:
                continue
            last_id = fid
            if t > after_t:
                out.append((frame, t))
        return out

    def viewer_jpeg(self, after_id, timeout=1.0, max_w=None, quality=90):
        """(jpeg, id, t) of the first frame newer than after_id, encoded once per frame for all viewers."""
        frame, fid, t = self.cam.wait_frame_stamped(after_id, timeout)
        if frame is None:
            return None, after_id, 0.0
        with self._jlock:
            cid, cj, ct, cw = self._jpeg
            if cid == fid and cw == max_w:
                return cj, fid, ct
        img = frame
        if max_w and frame.shape[1] > max_w:
            k = max_w / float(frame.shape[1])
            img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None, after_id, 0.0
        with self._jlock:
            self._jpeg = (fid, buf.tobytes(), t, max_w)
        return buf.tobytes(), fid, t
