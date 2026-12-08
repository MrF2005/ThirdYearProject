#!/usr/bin/env python3
"""
Offline checks for the perception engine (no robot, no cameras, a few seconds).

    python3 scripts/selftest_engine.py

Checks the 1 Dec changes against the saved snapshots in data/gui/ and snapshots/bolt_live/:
  1. blue square repair: the 1 Dec wrist snapshot finds 6 pieces (strict mask: 5), nothing else changes
     on any snapshot, and a simulated colour cast does not create extra pieces
  2. resolution is a tie-break only (weight 0), and a close call goes to the higher resolution
  3. per-camera pick offsets: Detection.camera picks the offset
  4. crop maths: a blob centred on the last crop pixel reads x_rel = 1.0 (was 1 - 1/w)
  5. recovery runs on the crop, quickly (ms, not hundreds of ms)
  6. the whole engine in-process with the fake robot: local, bolt and dual detections, freshness
     (frames older than the last motion are not used), ROS-stream wrist frames
  7. the 4 Dec changes: where recovery runs (crop, frame, auto), the 4K check, results.csv upgrade,
     the shared calibration id, the previous ratio per workspace, the robot owner file
  8. the 8 Dec marker checks: keyboard keys beside the mat are never taken for workspace markers
"""
import glob
import math
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import numpy as np

from messages import Detection
from perception_engine import pipeline, scoring, vision as V
from perception_engine.profiles import wrist_profile, bolt_profile
from task_logic import TaskLogic

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def snap(name):
    d = Path("data/gui") / name
    info = json.loads((d / "info.json").read_text())
    return cv2.imread(str(d / "raw.png")), info


def accepted(view):
    return sorted((d["color"], d["shape"]) for d in view["dets"] if d["ok"])


def test_repair():
    print("1. Repair of cut-up pieces")
    prof = wrist_profile()
    img, info = snap("snap_20261201_150235")
    ws = info["mm_per_px"] * 200
    strict = pipeline.make_view(img, prof, info["workspace_ratio"], ws, ["RED", "GREEN", "BLUE"], repair=False)
    rep = pipeline.make_view(img, prof, info["workspace_ratio"], ws, ["RED", "GREEN", "BLUE"], repair=True)
    check("1 Dec: strict mask misses the blue square", ("BLUE", "SQUARE") not in accepted(strict), f"{len(accepted(strict))} pieces")
    check("1 Dec: repair finds it (6 pieces)", len(accepted(rep)) == 6 and ("BLUE", "SQUARE") in accepted(rep))
    bs = next(d for d in rep["dets"] if d["ok"] and d["color"] == "BLUE" and d["shape"] == "SQUARE")
    check("repaired blue square size close to the wrist calibration (42.0 mm)",
          abs(bs["w_mm"] - 42.0) < 1.5 and abs(bs["h_mm"] - 42.0) < 1.5, f"{bs['w_mm']:.1f}x{bs['h_mm']:.1f} mm")
    only = pipeline.make_view(img, prof, info["workspace_ratio"], ws, ["BLUE"], "SQUARE", repair=True)
    check("repair also works with a 'blue square' target", ("BLUE", "SQUARE") in accepted(only))
    changed = []
    for d in sorted(glob.glob("data/gui/snap_*/")):
        name = Path(d).name
        img, info = snap(name)
        mm = info.get("mm_per_px") or 0.828
        a = pipeline.make_view(img, prof, info["workspace_ratio"], mm * 200, ["RED", "GREEN", "BLUE"], repair=False)
        b = pipeline.make_view(img, prof, info["workspace_ratio"], mm * 200, ["RED", "GREEN", "BLUE"], repair=True)
        sa = {(x["color"], x["shape"]): (round(x["w_mm"], 2), round(x["h_mm"], 2)) for x in a["dets"] if x["ok"]}
        sb = {(x["color"], x["shape"]): (round(x["w_mm"], 2), round(x["h_mm"], 2)) for x in b["dets"] if x["ok"]}
        if any(sb.get(k) != v for k, v in sa.items()):
            changed.append(name)
    check("pieces the strict mask accepts are never changed (all snapshots)", not changed, ", ".join(changed))
    img, info = snap("snap_20261118_135358")
    extra = 0
    for k in ((0.75, 1.05, 0.95), (1.15, 0.97, 0.80), (0.6, 0.6, 0.6), (1.3, 1.3, 1.3)):
        cast = np.clip(img.astype(np.float32) * np.array(k, np.float32), 0, 255).astype(np.uint8)
        a = accepted(pipeline.make_view(cast, prof, info["workspace_ratio"], 0.828 * 200, ["RED", "GREEN", "BLUE"], repair=False))
        b = accepted(pipeline.make_view(cast, prof, info["workspace_ratio"], 0.828 * 200, ["RED", "GREEN", "BLUE"], repair=True))
        extra += len([p for p in b if p not in a and p not in [("RED", "SQUARE"), ("GREEN", "SQUARE"), ("BLUE", "SQUARE"),
                                                                 ("BLUE", "CIRCLE"), ("GREEN", "CIRCLE")]])
    check("simulated colour casts: no phantom pieces", extra == 0)


def test_scoring():
    print("2. Accuracy score")
    check("resolution weight is 0", scoring.WEIGHTS["resolution"] == 0.0)
    a = {"score": 80.0, "components": {"px_per_mm": 1.5}}
    b = {"score": 81.0, "components": {"px_per_mm": 3.0}}
    c = {"score": 90.0, "components": {"px_per_mm": 1.5}}
    check("within 2 points: higher resolution wins", scoring.best_camera({"wrist": a, "bolt": b}) == "bolt")
    check("clear lead: higher score wins", scoring.best_camera({"wrist": c, "bolt": b}) == "wrist")
    comp = {"shape": 1.0, "size": 0.9, "solidity": 1.0, "colour": 1.0, "exposure": 1.0, "stability": 1.0}
    check("same evidence, different resolution: same score",
          abs(scoring.combine(dict(comp, resolution=0.5)) - scoring.combine(dict(comp, resolution=1.0))) < 1e-9)


def test_offsets():
    print("3. Per-camera pick offsets")
    logic = TaskLogic(offsets={"wrist": (0.0, -4.0), "bolt": (1.0, -2.5)})
    pw = logic.decide(Detection(True, 0.3, 0.0, 0.04, camera="wrist"))
    pb = logic.decide(Detection(True, 0.3, 0.0, 0.04, camera="bolt"))
    check("wrist detection uses the wrist offset", abs(pw.y - (-0.004)) < 1e-9 and abs(pw.x - 0.3) < 1e-9)
    check("Bolt detection uses the Bolt offset", abs(pb.y - (-0.0025)) < 1e-9 and abs(pb.x - 0.301) < 1e-9)
    logic2 = TaskLogic(dx_mm=0.5, dy_mm=-3.0, offsets={"wrist": (0.0, -4.0), "bolt": (0.0, -4.0)})
    check("--dx/--dy replace the wrist's only", logic2.offset_for("wrist") == (0.5, -3.0) and logic2.offset_for("bolt") == (0.0, -4.0))


def test_crop_maths():
    print("4. Crop position maths")
    w, h = 201, 199
    crop = np.full((h, w, 3), 230, np.uint8)
    cv2.circle(crop, (w - 1, 100), 20, (200, 60, 20), -1)       # blue disc centred on the last column
    c = max(cv2.findContours(V.hsv_mask(crop, *V.HSV_TUNED["BLUE"], 1), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)[-2], key=cv2.contourArea)
    d = V._describe(c, "BLUE", w, h, False)
    cx = d["centre_px"][0]
    check("positions divide by (w - 1): the far marker is x_rel 1.0", abs(d["x_rel"] - cx / (w - 1)) < 1e-9, f"cx {cx:.2f}, x_rel {d['x_rel']:.4f}")
    img, info = snap("snap_20261201_150235")
    ordered, _ = pipeline.find_markers(img, wrist_profile(), info["workspace_ratio"])
    frac = [abs(m.center_f()[0] - round(m.center_f()[0])) for m in ordered]
    check("wrist marker centres are sub-pixel", any(f > 0.01 for f in frac), "fractions " + ", ".join(f"{f:.2f}" for f in frac))


def test_recovery_speed():
    print("5. Recovery on the crop")
    bolt = cv2.imread("snapshots/bolt_live/bolt_20261201_150231_raw.jpg")
    prof = bolt_profile()
    s = pipeline.parse_recovery("grayworld+retinex+clahe")
    t = time.perf_counter()
    v = pipeline.make_view(bolt, prof, 1.0146, 167.9, ["RED", "GREEN", "BLUE"], recovery=s)
    dt = (time.perf_counter() - t) * 1000
    check("Bolt frame with all recovery steps (markers + crop + recovery + detection)", v["crop"] is not None and dt < 400,
          f"{dt:.0f} ms, {len(accepted(v))} pieces")
    check("recovery parser", pipeline.recovery_label(pipeline.parse_recovery("clahe+gamma1.2")) == "clahe+gamma1.2")


def test_engine():
    print("6. Engine in-process (fake robot)")
    from perception_engine import fake
    from perception_engine.engine import PerceptionEngine, RobotLink
    from perception_engine.sources import BoltSource, WristSource
    link = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.05), log=lambda m: None)
    eng = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m: None),
                           BoltSource(fake.ReplayCamera(fps=20.0)), watch_hz=0, log=lambda m: None).start()
    try:
        g = eng.geometry()
        check("geometry and calibration id", abs(g["ws_short_mm"] - 167.9) < 0.1 and len(g["cal_id"]) == 6, g["cal_id"])
        det, rep = eng.detect("local", shape="square", colors=["blue"])
        check("local: blue square found (repaired)", det.found and det.camera == "wrist" and "repaired" in det.note)
        det, rep = eng.detect("bolt", shape="square", colors=["blue"])
        check("bolt: blue square found", det.found and det.camera == "bolt")
        det, rep = eng.detect("dual", shape="circle", colors=["green"])
        both = rep.get("estimates", {})
        check("dual: both cameras' estimates with robot positions",
              det.found and set(both) == {"wrist", "bolt"} and all(v.get("robot_mm") for v in both.values()),
              f"from {det.camera}, apart {rep.get('diff_mm', 0):.1f} mm")
        link.call("move_joints", [0] * 6)
        t_moved = link.scene_t
        det, rep = eng.detect("bolt", shape="circle", colors=["green"])
        ages = rep["cameras"]["bolt"]["frame_age_s"]
        check("frames after a move are newer than move + settle", det.found and rep["cameras"]["bolt"]["frames"] == 1
              and time.time() - t_moved >= eng.settle_s, f"frame age {ages}")
    finally:
        eng.stop()

    # 2 Dec 2026: the Bolt's feed was lost mid-run (monitor unplugged from the dock) and dual trials
    # stopped with "list index out of range"; with no Bolt frames the wrist camera must carry on.
    class DeadCamera:
        label, fps, error = "dead Bolt", 0.0, "no frames"

        def start(self):
            return self

        def stop(self):
            pass

        def is_live(self):
            return False

        def wait_frame_stamped(self, after_id=0, timeout=2.0):
            time.sleep(min(timeout, 0.05))
            return None, after_id, 0.0
    link2 = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.05), log=lambda m: None)
    eng2 = PerceptionEngine(link2, WristSource("fake", link2, use_ros=False, log=lambda m: None),
                            BoltSource(DeadCamera()), watch_hz=0, log=lambda m: None).start()
    try:
        det, rep = eng2.detect("dual", shape="circle", colors=["green"])
        check("dual with no Bolt frames: wrist camera used, no crash",
              det.found and det.camera == "wrist" and rep["cameras"]["bolt"].get("frames") == 0,
              rep["cameras"]["bolt"].get("note"))
        views = eng2.observe("bolt", n_frames=1)
        check("observe with no frames returns an empty list (grab_view handles it)", views == [])
        from perception_engine.client import EngineCamera
        class NoFrames(EngineCamera):
            mm_per_px = 0.414

            def __init__(self):
                self.name = "bolt"

            def observe(self, n_frames=5):
                return []
        stub = NoFrames()
        try:
            v = stub.grab_view()
            ok = v["crop"] is None and "no frames" in v["error"]
        except Exception as ex:
            ok, v = False, {"error": repr(ex)}
        check("client grab_view with no frames: 'seen none' instead of IndexError", ok, v["error"])
    finally:
        eng2.stop()

    # Bolt resolution: a camera that only gives 1080p is retried, then used with a warning, and the
    # label shows the real size (2 Dec: px/mm halved for 18 trials while the label said 3840x2160).
    from perception_engine import bolt_camera as BC
    import numpy as _np

    class FakeCap:
        def __init__(self, size):
            self.size = size

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def read(self):
            return True, _np.zeros((self.size[1], self.size[0], 3), _np.uint8)

        def release(self):
            pass
    real_vc, real_sleep = BC.cv2.VideoCapture, BC.time.sleep
    msgs = []
    try:
        BC.time.sleep = lambda s: None
        BC.cv2.VideoCapture = lambda i, api=None: FakeCap((1920, 1080))
        cam = BC.BoltCamera(index=0, log=msgs.append)
        opened = cam._open(timeout=0.5)
        check("Bolt at 1080p: retried, then a WARNING and the real size in the label",
              opened and cam.size_warning and "1920x1080" in cam.label and "asked 3840x2160" in cam.label
              and sum("retrying" in m for m in msgs) == 2, cam.label)
        BC.cv2.VideoCapture = lambda i, api=None: FakeCap((3840, 2160))
        cam2 = BC.BoltCamera(index=0, log=msgs.append)
        check("Bolt at 4K: no warning", cam2._open(timeout=0.5) and not cam2.size_warning
              and cam2.label.endswith("3840x2160)"), cam2.label)
        cam.width, cam.height = 1920, 1080
        check("reopen asks for the requested size, not the last size received",
              (cam.req_w, cam.req_h) == (3840, 2160))
    finally:
        BC.cv2.VideoCapture, BC.time.sleep = real_vc, real_sleep

    class StubStream:          # a ROS stream that delivers a frame every 30 ms, stamped
        def __init__(self, jpeg):
            self.jpeg, self.id, self.t, self.cond = jpeg, 0, 0.0, threading.Condition()
            threading.Thread(target=self.run, daemon=True).start()

        def run(self):
            for _ in range(200):
                time.sleep(0.03)
                with self.cond:
                    self.id, self.t = self.id + 1, time.time()
                    self.cond.notify_all()

        def is_live(self):
            return time.time() - self.t < 0.5

        def wait_frame_stamped(self, after_id, timeout=1.0):
            with self.cond:
                if self.id <= after_id:
                    self.cond.wait(timeout)
                return (self.jpeg, self.id, self.t) if self.id > after_id else (None, after_id, 0.0)

        def start(self):
            pass

        def stop(self):
            pass
    robot = fake.FakeRobot("fake")
    src = WristSource("fake", None, use_ros=False, log=lambda m: None)
    src.stream = StubStream(robot.get_img_compressed())
    time.sleep(0.1)
    after = time.time() + 0.2
    frames = src.grab(3, after, mode="ros")
    check("ROS wrist frames: 3 distinct frames, all newer than the settle time",
          len(frames) == 3 and all(t > after for _, t in frames) and len({t for _, t in frames}) == 3)


def test_4dec():
    print("7. 4 Dec changes")
    import csv
    import tempfile
    import trial_log
    # where recovery runs: wrist snapshots under shadow 0.45 with grey-world + CLAHE (2 Dec: the crop
    # path lost the markers on 2 of 8 frames, the whole-frame path on none)
    prof = wrist_profile()
    deg = {"deg_brightness": 1.0, "deg_shadow": 0.45, "deg_shadow_angle": 30, "deg_shadow_pos": 0.5,
           "deg_shadow_soft": 40, "deg_blur": 0, "deg_noise": 0}
    counts = {"crop": [0, 0], "frame": [0, 0], "auto": [0, 0]}
    rescued, auto_ge_crop, labels_ok = 0, True, True
    for d in sorted(Path("data/gui").glob("snap_*")):
        if not (d / "raw.png").exists():
            continue
        img, info = snap(d.name)
        img = V.degrade(img, deg)
        ws = info.get("mm_per_px", 0.8281) * 200
        got = {}
        for on in counts:
            v = pipeline.make_view(img, prof, info.get("workspace_ratio") or 1.0, ws, ["RED", "GREEN", "BLUE"],
                                   recovery=pipeline.parse_recovery("grayworld+clahe", on))
            got[on] = v
            counts[on][0] += v["crop"] is not None
            counts[on][1] += len(accepted(v))
        auto_ge_crop &= len(accepted(got["auto"])) >= len(accepted(got["crop"]))
        rescued += got["crop"]["crop"] is None and got["auto"]["crop"] is not None
        labels_ok &= got["frame"]["recovered_on"] == "frame" and got["crop"]["recovered_on"] in ("crop",)
    summary = ", ".join(f"{k} markers {m} pieces {p}" for k, (m, p) in counts.items())
    check("recovery auto: never fewer pieces than crop", auto_ge_crop, summary)
    check("recovery auto: recovers frames whose markers the crop path lost", rescued >= 1, f"{rescued} frame(s)")
    check("recovery place recorded in the view and the label", labels_ok and
          pipeline.recovery_label(pipeline.parse_recovery("clahe", "auto")) == "clahe@auto" and
          pipeline.recovery_label(pipeline.parse_recovery("clahe")) == "clahe")
    # 4K check
    rep_bad = {"cameras": {"bolt": {"frame_wh": [1920, 1080], "asked_wh": [3840, 2160]}}}
    rep_ok = {"cameras": {"bolt": {"frame_wh": [3840, 2160], "asked_wh": [3840, 2160]}}}
    rep_low = {"cameras": {"bolt": {"frame_wh": [1920, 1080], "asked_wh": [1920, 1080]}}}
    check("4K check: 1080p when 4K was asked is refused, asked 1080p is fine, wrist-only is fine",
          bool(trial_log.bolt_size_problem(rep_bad)) and not trial_log.bolt_size_problem(rep_ok)
          and not trial_log.bolt_size_problem(rep_low) and not trial_log.bolt_size_problem({"cameras": {}}))
    # results.csv upgrade keeps old rows
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "results.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(trial_log.BASE_FIELDS)
            w.writerow([str(i) for i in range(len(trial_log.BASE_FIELDS))])
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            trial_log.prepare_results(p)
        finally:
            os.chdir(cwd)
        rows = list(csv.DictReader(p.open()))
        check("results.csv upgrade: new header, old row kept, backup made",
              list(rows[0].keys()) == trial_log.RESULT_FIELDS and rows[0]["notes"] == "16" and rows[0]["miss_dir"] == ""
              and any(Path(tmp, "logs").glob("results_before_*.csv")))
    # the original pipeline's calibration id matches the engine's
    from perception_engine import fake
    from perception_engine.engine import PerceptionEngine, RobotLink
    from perception_engine.sources import BoltSource, WristSource
    link = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.05), log=lambda m: None)

    class Cam4K(fake.ReplayCamera):
        req_w, req_h = 3840, 2160
    eng = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m: None),
                           BoltSource(Cam4K(fps=20.0)), watch_hz=0, log=lambda m: None).start()
    try:
        same = trial_log.cal_id_for(fake.FakeRobot("fake"), "Test_2") == eng.geometry()["cal_id"]
        check("calibration id: trial_log.cal_id_for gives the engine's id", same, eng.geometry()["cal_id"])
        det, rep = eng.detect("bolt", shape="circle", colors=["green"])
        check("engine report has the Bolt's asked size and where recovery ran",
              rep["cameras"]["bolt"].get("asked_wh") == [3840, 2160] and rep["cameras"]["bolt"].get("recovered_on") == ["none"])
    finally:
        eng.stop()
    # previous ratio per workspace
    sys.path.insert(0, str(ROOT / "scripts"))
    import recalibrate
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "calibration_log.csv"
        log.write_text("workspace,ratio\nTest_2,1.018\nTest_2_auto,1.040\n")
        old, recalibrate.LOG_FILE = recalibrate.LOG_FILE, log
        try:
            check("previous ratio ignores other workspaces", recalibrate.last_ratio("Test_2") == 1.018
                  and recalibrate.last_ratio("Test_2_auto") == 1.040)
        finally:
            recalibrate.LOG_FILE = old
    # owner file
    from execution import connection
    with tempfile.TemporaryDirectory() as tmp:
        old, connection.OWNER_FILE = connection.OWNER_FILE, Path(tmp) / "owner.json"
        try:
            connection.write_owner("perception_engine.py", True)
            mine = connection.read_owner()
            connection.OWNER_FILE.write_text(json.dumps({"owner": "x", "pid": 999999999, "holds_bolt": True}))
            dead = connection.read_owner()
            connection.write_owner("perception_engine.py", True)
            connection.clear_owner()
            check("owner file: live owner read, dead owner ignored, cleared on stop",
                  mine and mine["holds_bolt"] and dead is None and not connection.OWNER_FILE.exists())
        finally:
            connection.OWNER_FILE = old


def test_camera_map():
    print("8. Camera map (held-circle calibration)")
    import math
    import tempfile
    from perception_engine import camera_map as CM
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(15):
        img = np.full((400, 400, 3), (225, 228, 230), np.uint8)
        cx, cy, R = 150 + rng.uniform(0, 100), 150 + rng.uniform(0, 100), 45.8
        cv2.circle(img, (int(cx * 16), int(cy * 16)), int(R * 16), (30, 30, 200), -1, cv2.LINE_AA, shift=4)
        M = cv2.getRotationMatrix2D((cx, cy), rng.uniform(0, 180), 1)
        bar = np.array([[cx - 28, cy - 200], [cx + 28, cy - 200], [cx + 28, cy + 200], [cx - 28, cy + 200]])
        cv2.fillPoly(img, [cv2.transform(bar[None], M)[0].astype(np.int32)], (25, 25, 25))
        f = CM.fit_held_circle(img, V.HSV_TUNED["RED"], R, seed=(cx, cy))
        errs.append(math.hypot(f["cx"] - cx, f["cy"] - cy) if f["ok"] else 99)
    check("held circle: centre found with the gripper hiding 60 % of its width", max(errs) < 0.5,
          f"max error {max(errs):.2f} px")
    u, v = np.meshgrid(np.linspace(.15, .85, 4), np.linspace(.15, .85, 4))
    u, v = u.ravel(), v.ravel()
    X = 172 + 170 * v + 3 * (u - .5) * v
    Y = -82 + 170 * u * (0.962 + 0.018 * v)
    m = CM.fit_map(np.column_stack([u, v]), np.column_stack([X, Y]))
    s = CM.side_lengths(CM.corners(m))
    check("map fit reproduces a trapezoid (near side shorter)", m["rms_mm"] < 0.05 and s[0] < s[2] - 2,
          "sides " + ", ".join(f"{x:.1f}" for x in s))
    from perception_engine import fake
    from perception_engine.engine import PerceptionEngine, RobotLink
    from perception_engine.sources import WristSource
    link = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.0), log=lambda m_: None)
    eng = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m_: None), None, watch_hz=0,
                           log=lambda m_: None)
    with tempfile.TemporaryDirectory() as tmp:
        old = CM.MAP_FILE
        CM.MAP_FILE = Path(tmp) / "camera_map.json"
        try:
            pts = [(a, b) for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)]
            arm = []
            for a, b in pts:
                p, _ = eng.pose_for("Test_2", 0.0, a, b, "CIRCLE")
                arm.append([p.x * 1000 + 1.0, p.y * 1000 - 2.0])           # camera says: 1 mm +x, 2 mm -y
            CM.save_map({"workspace": "Test_2", "map": CM.fit_map(pts, arm)})
            pr, _ = eng.pose_for("Test_2", 0.0, 0.4, 0.6, "CIRCLE")
            pc, _ = eng.pose_for("Test_2", 0.0, 0.4, 0.6, "CIRCLE", xy_model="camera")
            dx, dy = (pc.x - pr.x) * 1000, (pc.y - pr.y) * 1000
            check("engine --xy-map camera: x/y from the map, height from the robot",
                  abs(dx - 1.0) < 0.05 and abs(dy + 2.0) < 0.05 and abs(pc.z - pr.z) < 1e-9, f"shift {dx:+.2f}, {dy:+.2f} mm")
            CM.MAP_FILE = Path(tmp) / "none.json"
            try:
                eng.pose_for("Test_2", 0.0, 0.4, 0.6, "CIRCLE", xy_model="camera")
                ok = False
            except RuntimeError:
                ok = True
            check("engine --xy-map camera without a map: refuses instead of guessing", ok)
        finally:
            CM.MAP_FILE = old


def test_saved_markers():
    print("9. Bolt markers: implausible sets refused, saved markers when the arm hides one")
    import tempfile
    from perception_engine import engine as E
    old_dir, tmp_dir = E.MARKER_DIR, tempfile.TemporaryDirectory()
    E.MARKER_DIR = Path(tmp_dir.name)             # never touch the real logs/engine/bolt_markers.npz
    try:
        _test_saved_markers()
    finally:
        E.MARKER_DIR = old_dir
        tmp_dir.cleanup()


def _test_saved_markers():
    from perception_engine import fake
    from perception_engine.engine import PerceptionEngine, RobotLink
    from perception_engine.sources import WristSource
    img = cv2.imread("snapshots/bolt_live/bolt_20261201_150231_raw.jpg")
    link = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.0), log=lambda m_: None)
    eng = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m_: None), None, watch_hz=0,
                           log=lambda m_: None)
    g, C = {"ratio": 1.0146, "ws_short_mm": 167.9}, ["RED", "GREEN", "BLUE"]
    clean = eng.make_view("bolt", img, g, C)
    pts = [m.center_f() for m in clean["ordered"]]
    ref = {(d["color"], d["shape"]): (d["x_rel"], d["y_rel"]) for d in clean["dets"] if d["ok"]}

    def hide(im, k, r=45):
        im = im.copy()
        x, y = map(int, pts[k])
        cv2.rectangle(im, (x - r, y - r), (x + r, y + r), (40, 40, 40), -1)
        return im
    # the 4 Dec failure: marker 3 hidden and the robot base's ring taken for it (keystone 53 %)
    real = pipeline.find_markers
    bad = [V.FullResMarker(*p, 20, None) for p in pts]
    bad[2] = V.FullResMarker(pts[2][0] - 400, pts[2][1] - 250, 20, None)
    pipeline.find_markers = lambda im, prof, ratio, prior=None: (bad, [])
    try:
        rej = pipeline.make_view(img, eng.profiles["bolt"], 1.0146, 167.9, C)
    finally:
        pipeline.find_markers = real
    check("a skewed Bolt marker set (a false marker) is refused", rej["crop"] is None and "implausible" in rej["error"],
          f"keystone {rej['keystone']}")
    v = eng.make_view("bolt", hide(img, 2), g, C)
    worst = max((math.hypot(d["x_rel"] - ref[k][0], d["y_rel"] - ref[k][1])
                 for d in v["dets"] if d["ok"] for k in [(d["color"], d["shape"])] if k in ref), default=1)
    check("a marker hidden by the arm: the saved markers are used, same pieces in the same places",
          v["markers_src"] == "saved" and len([d for d in v["dets"] if d["ok"]]) == len(ref) and worst < 1e-4,
          f"{v.get('cache_check', {}).get('matched')} of 4 markers still in place")
    m = eng.make_view("bolt", np.roll(hide(img, 2), 20, axis=1), g, C)
    check("camera moved 20 px: the saved markers are not used", m["crop"] is None and "not used" in m["error"])
    import tempfile
    from perception_engine import engine as E
    with tempfile.TemporaryDirectory() as tmp:
        old = E.MARKER_DIR
        E.MARKER_DIR = Path(tmp)
        try:
            e1 = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m_: None), None,
                                  watch_hz=0, log=lambda m_: None)
            e1.make_view("bolt", img, g, C)                       # all 4 seen: saved to disk
            e2 = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m_: None), None,
                                  watch_hz=0, log=lambda m_: None)
            r = e2.make_view("bolt", hide(img, 2), g, C)         # restarted engine, marker hidden at once
        finally:
            E.MARKER_DIR = old
    check("engine restarted with a marker hidden: markers saved last session are used (checked first)",
          r["markers_src"] == "saved")
    w = eng.make_view("wrist", None, g, C)
    check("wrist camera: no keystone limit, no saved markers", eng.profiles["wrist"].max_keystone is None
          and "wrist" not in eng._mcache)


def _draw_keys(im, x, y, rows, cols, pitch, w):
    """Synthetic keyboard: dark keycaps (gap, cap, dished top) with a white letter, like the Bolt sees them."""
    letters = "OQDB80OPQD"
    for r in range(rows):
        for c in range(cols):
            cx, cy = x + c * pitch + r * pitch // 4, y + r * pitch
            x0, y0, i = cx - w // 2, cy - w // 2, max(2, w // 8)
            cv2.rectangle(im, (x0 - i // 2, y0 - i // 2), (x0 + w + i // 2, y0 + w + i // 2), (20, 20, 20), -1)
            cv2.rectangle(im, (x0, y0), (x0 + w, y0 + w), (40, 40, 42), -1)
            cv2.rectangle(im, (x0 + i, y0 + i), (x0 + w - i, y0 + w - i), (62, 62, 64), -1)
            fs = w / 55.0
            ch = letters[(r * cols + c) % len(letters)]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, w // 20))
            cv2.putText(im, ch, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (235, 235, 235),
                        max(1, w // 20), cv2.LINE_AA)
    return im


def test_keyboard_markers():
    """8 Dec 2026: keyboard keys (and other square, high-contrast blobs) are never taken for markers."""
    print("\n[8] keyboard keys are not workspace markers")
    from perception_engine import fake
    from perception_engine.engine import PerceptionEngine, RobotLink
    from perception_engine.sources import WristSource
    for f in ("snapshots/bolt_live/bolt_20261201_150231_raw.jpg", "data/gui/snap_20261207_153711/bolt_raw.jpg"):
        img = cv2.imread(f)
        truth, _, _ = V.find_workspace_any_scale(img, 1.0)
        pts = [m.center_f() for m in truth]
        side = math.dist(pts[0], pts[1])
        key = int(side * 0.12)                          # ~18 mm keys on a ~170 mm workspace
        name = f.split("/")[-1]

        def err(o):
            return max(math.dist(m.center_f(), p) for m, p in zip(o, pts)) if o else None
        kb = _draw_keys(img.copy(), int(pts[3][0] + key), int(pts[3][1] + key), 3, 8, int(key * 1.2), key)
        o, cands, _ = V.find_workspace_any_scale(kb, 1.0)
        nref = sum(1 for c in cands if c.rejected and c.rejected != "not part of the workspace")
        check(f"{name}: keyboard beside the mat, all 4 markers seen: same corners", o is not None and err(o) < 2,
              f"corner error {err(o)} px, {nref} candidates refused as not marker-like")
        for hidden in range(4):
            im = kb.copy()
            x, y = map(int, pts[hidden])
            r = int(key * 0.9)
            cv2.circle(im, (x, y), r, (200, 160, 60), -1)          # the arm over a marker
            near = _draw_keys(im, int(pts[hidden][0] + key * 1.5), int(pts[hidden][1] + key * 1.5), 2, 3,
                              int(key * 1.2), key)
            o, _, _ = V.find_workspace_any_scale(near, 1.0)
            check(f"{name}: marker {hidden + 1} hidden, keys nearby: no workspace rather than a key as a marker",
                  o is None, f"corner error {err(o)} px" if o else "")
    # through the engine: a hidden marker plus keys falls back to the saved (real) corners
    img = cv2.imread("snapshots/bolt_live/bolt_20261201_150231_raw.jpg")
    link = RobotLink("fake", factory=lambda h: fake.FakeRobot(h, motion_s=0.0), log=lambda m_: None)
    eng = PerceptionEngine(link, WristSource("fake", link, use_ros=False, log=lambda m_: None), None, watch_hz=0,
                           log=lambda m_: None)
    g, C = {"ratio": 1.0146, "ws_short_mm": 167.9}, ["RED", "GREEN", "BLUE"]
    clean = eng.make_view("bolt", img, g, C)
    pts = [m.center_f() for m in clean["ordered"]]
    side = math.dist(pts[0], pts[1])
    key = int(side * 0.12)
    im = img.copy()
    cv2.circle(im, tuple(map(int, pts[2])), int(key * 0.9), (200, 160, 60), -1)
    im = _draw_keys(im, int(pts[2][0] + key * 1.5), int(pts[2][1] + key * 1.5), 2, 3, int(key * 1.2), key)
    v = eng.make_view("bolt", im, g, C)
    check("engine: marker hidden and keys nearby: the saved corners are used, not a key",
          v["markers_src"] == "saved" and v["crop"] is not None, v.get("error", ""))
    # a saved corner file that already holds a key (written before this fix) is not trusted
    eng._mcache["bolt"].pts = [list(p) for p in pts]
    eng._mcache["bolt"].pts[2] = [pts[2][0] + 400, pts[2][1] + 250]
    v = eng.make_view("bolt", img, g, C)
    check("engine: implausible saved corners are dropped and the real markers found again",
          v["markers_src"] == "found" and max(math.dist(a.center_f(), b) for a, b in zip(v["ordered"], pts)) < 1)


def main():
    import tempfile
    from perception_engine import engine as E
    tmp_dir = tempfile.TemporaryDirectory()
    E.MARKER_DIR = Path(tmp_dir.name)         # the self-test never touches logs/engine/bolt_markers.npz
    for t in (test_repair, test_scoring, test_offsets, test_crop_maths, test_recovery_speed, test_engine,
              test_4dec, test_camera_map, test_saved_markers, test_keyboard_markers):
        try:
            t()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check(f"{t.__name__} ran", False, f"{type(e).__name__}: {e}")
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
