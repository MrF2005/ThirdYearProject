"""PERCEPTION layer, live camera feed: frames pushed from the Ned2's ROS bridge.

The PyNiryo TCP server (port 40001) runs one command at a time, so while the arm moves no
frame can be requested through it. The robot also runs a ROS bridge (WebSocket, port 9090)
that accepts many clients at once; subscribing to the camera topic there keeps frames coming
while the arm moves, and does not compete with the engine's robot link or the scripts.

Standard library only (a minimal WebSocket client), so nothing extra to install.

    stream = RosCameraStream("10.30.18.12", log=print)
    stream.start()
    jpeg, frame_id = stream.wait_frame(after_id=0, timeout=1.0)
"""
import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time

TOPIC = "/niryo_robot_vision/compressed_video_stream"
MSG_TYPE = "sensor_msgs/CompressedImage"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class RosCameraStream:
    def __init__(self, host, port=9090, topic=TOPIC, log=print, stale_after=1.5):
        self.host, self.port, self.topic, self.log = host, port, topic, log
        self.stale_after = stale_after
        self.connected = False
        self._jpeg, self._id, self._t = None, 0, 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._sock = None
        self._thread = None

    # ---- public
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)

    def is_live(self):
        """True if frames are arriving (the last one is recent)."""
        return self.connected and time.time() - self._t < self.stale_after

    def wait_frame(self, after_id, timeout=1.0):
        """Return (jpeg_bytes, frame_id) for the first frame newer than after_id, or (None, after_id)."""
        with self._cond:
            if self._id <= after_id:
                self._cond.wait(timeout)
            if self._id <= after_id or self._jpeg is None:
                return None, after_id
            return self._jpeg, self._id

    def wait_frame_stamped(self, after_id, timeout=1.0):
        """(jpeg_bytes, frame_id, arrival_time) for the first frame newer than after_id, or (None, after_id, 0).

        Added for the perception engine: the arrival time lets it ignore frames from before the arm
        settled (the wrist camera moves with the arm)."""
        with self._cond:
            if self._id <= after_id:
                self._cond.wait(timeout)
            if self._id <= after_id or self._jpeg is None:
                return None, after_id, 0.0
            return self._jpeg, self._id, self._t

    # ---- connection loop
    def _run(self):
        announced_fail = False
        while not self._stop.is_set():
            try:
                self._connect()
                self._send({"op": "subscribe", "id": "nedvision_camera", "topic": self.topic,
                            "type": MSG_TYPE, "queue_length": 1})
                self.connected = True
                announced_fail = False
                self.log(f"Live camera: subscribed to {self.topic} on ws://{self.host}:{self.port}")
                while not self._stop.is_set():
                    self._handle(self._recv_message())
            except Exception as e:
                if self._stop.is_set():
                    break
                if self.connected or not announced_fail:
                    self.log(f"Live camera via ROS bridge unavailable ({e}); using TCP frames. Retrying.")
                    announced_fail = True
            finally:
                self.connected = False
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
            self._stop.wait(3.0)

    def _handle(self, text):
        msg = json.loads(text)
        if msg.get("op") != "publish" or msg.get("topic") != self.topic:
            return
        data = msg.get("msg", {}).get("data")
        if isinstance(data, str):
            jpeg = base64.b64decode(data)       # rosbridge sends uint8[] as base64
        elif isinstance(data, list):
            jpeg = bytes(data)
        else:
            return
        with self._cond:
            self._jpeg, self._id, self._t = jpeg, self._id + 1, time.time()
            self._cond.notify_all()

    # ---- minimal WebSocket client (RFC 6455)
    def _connect(self):
        sock = socket.create_connection((self.host, self.port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET / HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(1024)
            if not chunk:
                raise ConnectionError("closed during handshake")
            resp += chunk
            if len(resp) > 16384:
                raise ConnectionError("bad handshake")
        head, self._buf = resp.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        if " 101 " not in lines[0] + " ":
            raise ConnectionError(f"not a WebSocket server: {lines[0]}")
        headers = {k.strip().lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:] if ":" in l)}
        expect = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        if headers.get("sec-websocket-accept") != expect:
            raise ConnectionError("bad WebSocket accept key")
        sock.settimeout(10)      # no data for 10 s = stream broken, reconnect
        self._sock = sock

    def _read(self, n):
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("connection closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_frame(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack("!H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack("!Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(head + mask + masked)

    def _send(self, obj):
        self._send_frame(0x1, json.dumps(obj).encode())

    def _recv_message(self):
        parts = []
        while True:
            b1, b2 = self._read(2)
            fin, opcode = b1 & 0x80, b1 & 0x0F
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            mask = self._read(4) if b2 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:
                raise ConnectionError("server closed the WebSocket")
            if opcode == 0x9:
                self._send_frame(0xA, payload)      # pong
                continue
            if opcode == 0xA:
                continue
            parts.append(payload)
            if fin:
                return b"".join(parts).decode("utf-8")
