"""PERCEPTION ENGINE layer: the one long-running process that owns the cameras and the robot link.

Replaces scripts/robot_server.py and the per-script perception classes (1 Dec 2026).

    Vision Set (wrist) --+                                    +--> NedVision (viewer: frames, state)
                         +--> sources -> pipeline -> fusion --+
    Femto Bolt ----------+          (one code path,           +--> runTrials / test_local_all:
                                     two camera profiles)          TaskLogic -> Executor
    Ned2 <------------------------ robot link <---------------------------- (motion calls)

What it answers is "what is on the mat, where, and how sure are we". It does not decide what to
pick (task logic) or how to move (executor); motion calls from the executor pass through its
robot link, which is how it knows when the arm last moved.

Requests (through execution.connection.RobotProxy.engine(op, ...)):
  detect     the pick target: Detection + a report (both cameras' estimates, scores, calibration id)
  observe    raw per-frame views for one camera (calibration and test scripts)
  geometry   workspace ratio, short side (mm), corner positions and the calibration id
  pose_for   robot pose for a workspace-relative position (square-angle rule applied)
  frame      newest JPEG from a camera, for NedVision
  state      cameras, robot, last detection and the live world state (all pieces, both cameras)

Freshness: detection only uses frames that arrived after max(request time, last motion + settle).
Any robot call that is not read-only (get_*, need_*, ...) counts as motion, so a move, a pick or
learning mode all reset it.

Calibration id: a short hash of where the robot puts the four workspace corners. It changes when
the workspace is recalibrated, and every trial row records it, so results can be split by which
calibration they used.
"""
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from datetime import datetime

from messages import Detection
from perception_engine import camera_map, fusion, pipeline, scoring, vision
from perception_engine import trace as dtrace
from perception_engine.profiles import (COLOURS, CROP_SHORT_PX_BOLT, SIZE_TOLERANCE, bolt_profile, colours_for,
                                        wrist_profile)

VERSION = "engine-1"
MARKER_DIR = Path("logs/engine")          # saved Bolt markers (logs/ is not in git)
READ_ONLY_PREFIXES = ("get_", "need_", "calculate_", "forward_kinematics", "inverse_kinematics", "is_")
NOT_MOTION = {"set_arm_max_velocity", "clear_collision_detected", "update_tool", "close_connection"}
WORKSPACE_CHANGES = ("save_workspace", "delete_workspace")


def is_motion(method):
    return not (method.startswith(READ_ONLY_PREFIXES) or method in NOT_MOTION)


class RobotLink:
    """The single PyNiryo connection, (re)connected on demand, with motion tracking."""

    def __init__(self, host, factory=None, log=print, on_workspace_change=None):
        self.host, self.log = host, log
        self.factory = factory
        self.robot = None
        self.lock = threading.RLock()        # the PyNiryo socket takes one request at a time
        self.scene_t = time.time()           # last time the arm (or the scene) may have changed
        self.moving = None                   # name of the motion call in progress
        self.controller = None               # the script in control, if any
        self.on_workspace_change = on_workspace_change or (lambda: None)
        self.on_motion = lambda method, phase, ok, args: None     # the decision trace (NedVision)

    def get(self):
        with self.lock:
            if self.robot is None:
                self.log(f"Connecting to {self.host}:40001 ...")
                if self.factory is None:
                    from pyniryo import NiryoRobot
                    self.robot = NiryoRobot(self.host)
                else:
                    self.robot = self.factory(self.host)
                self.log("Connected to the robot")
            return self.robot

    def drop(self):
        with self.lock:
            if self.robot is not None:
                self.log("Robot connection lost; will reconnect on the next call")
                try:
                    self.robot.close_connection()
                except Exception:
                    pass
            self.robot = None

    def connected(self):
        return self.robot is not None

    # hooks the broker runs round every robot call (already under self.lock)
    def before_call(self, method, args=(), kwargs=None):
        if is_motion(method):
            self.moving = method
            self.scene_t = time.time()
            try:
                self.on_motion(method, "start", None, args)
            except Exception:
                pass

    def after_call(self, method, ok):
        if is_motion(method):
            self.moving = None
            self.scene_t = time.time()
            try:
                self.on_motion(method, "end", ok, None)
            except Exception:
                pass
        if ok and method.startswith(WORKSPACE_CHANGES):
            self.on_workspace_change()

    def call(self, method, *args, **kwargs):
        """A robot call made by the engine itself (same lock and hooks as the scripts' calls)."""
        robot = self.get()
        with self.lock:
            ok = False
            self.before_call(method)
            try:
                value = getattr(robot, method)(*args, **kwargs)
                ok = True
                return value
            finally:
                self.after_call(method, ok)


class PerceptionEngine:
    def __init__(self, link, wrist, bolt=None, workspace="Test_2", settle_s=0.25, watch_hz=2.0,
                 bolt_crop_px=CROP_SHORT_PX_BOLT, log=print):
        self.link, self.log = link, log
        self.workspace = workspace
        self.settle_s = float(settle_s)
        self.watch_hz = float(watch_hz)
        self.sources = {"wrist": wrist}
        if bolt is not None:
            self.sources["bolt"] = bolt
        self.profiles = {"wrist": wrist_profile(), "bolt": bolt_profile(bolt_crop_px)}
        self._geom = {}
        self._geom_lock = threading.Lock()
        self._detect_lock = threading.Lock()
        self.detecting = None
        self.last_detect = None
        self.trace, self._trace_n = None, 0          # step-by-step account of the last detection
        self.xy_model = "robot"                       # set per detection (robot or camera, 4 Dec 2026)
        self._mcache = {}                             # fixed camera's last good markers (4 Dec 2026)
        self.board = scoring.ScoreBoard(window=6)
        self.world, self.world_t = [], 0.0
        self._stop = threading.Event()
        self.started = datetime.now().isoformat(timespec="seconds")
        link.on_workspace_change = self.invalidate_geometry
        link.on_motion = self._on_motion

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        for cam in list(self.sources):
            try:
                self.sources[cam].start()
            except Exception as e:
                if cam == "wrist":
                    raise
                self.log(f"{cam} camera failed to start ({e}); carrying on without it")
                self.sources.pop(cam)
        if self.watch_hz > 0:
            threading.Thread(target=self._watch_loop, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()
        for src in self.sources.values():
            try:
                src.stop()
            except Exception:
                pass

    # ------------------------------------------------------------------ workspace geometry
    def invalidate_geometry(self):
        with self._geom_lock:
            self._geom.clear()
        self.log("Workspace changed on the robot: geometry will be re-read")

    def geometry(self, workspace=None, refresh=False):
        """{"workspace", "ratio", "ws_short_mm", "corners_mm", "cal_id"} measured through the robot.

        ws_short_mm is the distance between marker centres along the short side, from the robot's own
        mapping (same as LocalPerception measured it), so mm per px matches the pick geometry."""
        ws = workspace or self.workspace
        with self._geom_lock:
            if not refresh and ws in self._geom:
                return self._geom[ws]
        ratio = float(self.link.call("get_workspace_ratio", ws))
        corners = [self.link.call("get_target_pose_from_rel", ws, 0.0, u, v, 0.0)
                   for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
        dist = lambda a, b: math.hypot(a.x - b.x, a.y - b.y)
        ws_short_mm = min(dist(corners[0], corners[1]), dist(corners[0], corners[3])) * 1000.0
        corners_mm = [[round(p.x * 1000, 1), round(p.y * 1000, 1)] for p in corners]
        cal_id = hashlib.sha1(json.dumps([ws] + corners_mm).encode()).hexdigest()[:6]
        g = {"workspace": ws, "ratio": ratio, "ws_short_mm": ws_short_mm, "corners_mm": corners_mm,
             "cal_id": cal_id, "read": datetime.now().isoformat(timespec="seconds")}
        with self._geom_lock:
            old = self._geom.get(ws)
            self._geom[ws] = g
        if old is None or old["cal_id"] != cal_id:
            self.log(f"Workspace {ws}: ratio {ratio:.4f}, short side {ws_short_mm:.1f} mm, calibration id {cal_id}")
        return g

    def mm_per_px(self, camera, workspace=None):
        return self.profiles[camera].mm_per_px(self.geometry(workspace)["ws_short_mm"])

    # ------------------------------------------------------------------ frames
    def fresh_after(self, t_request):
        return max(t_request, self.link.scene_t + self.settle_s)

    def _source(self, camera):
        src = self.sources.get(camera)
        if src is None:
            raise RuntimeError(f"camera {camera!r} is not running in the engine"
                               + (" (start the engine without --no-bolt, Bolt plugged in)" if camera == "bolt" else ""))
        return src

    def asked_size(self, camera):
        """[w, h] the camera was asked for (the Bolt's requested mode), or None if not known."""
        cam = getattr(self.sources.get(camera), "cam", None)
        if hasattr(cam, "req_w"):
            return [int(cam.req_w), int(cam.req_h)]
        return None

    def _grab(self, camera, n, after_t, wrist_frames):
        src = self._source(camera)
        if camera == "wrist":
            return src.grab(n, after_t, wrist_frames)
        return src.grab(n, after_t)

    def make_view(self, camera, img, geom, colours, shape="ANY", tolerance=SIZE_TOLERANCE, recovery=None,
                  repair=True):
        """pipeline.make_view with the fixed camera's saved markers (4 Dec 2026).

        For a camera with a keystone limit (the Bolt): good markers are saved; when a frame's markers fail
        (hidden by the arm, or refused as implausible) the saved ones are used if the camera has not moved."""
        prof = self.profiles[camera]
        args = (prof, geom["ratio"], geom["ws_short_mm"], colours, shape, tolerance, recovery, repair)
        if prof.max_keystone is None or img is None:
            return pipeline.make_view(img, *args)
        cache = self._mcache.get(camera)
        if cache is None:
            cache = self._mcache[camera] = pipeline.MarkerCache(path=MARKER_DIR / f"{camera}_markers.npz")
        if cache.pts is not None and not vision.corners_plausible(cache.pts, geom["ratio"], prof.max_keystone):
            cache.pts = None      # saved before the 8 Dec checks and implausible: forget them
        # 8 Dec 2026: the saved corners are also the prior, so a set of marker-like things far from them
        # (keyboard keys, the base ring) is refused even if it happens to look like a workspace.
        prior = cache.pts if cache.ready(img) else None
        v = pipeline.make_view(img, *args, prior=prior)
        if v["crop"] is not None:
            cache.update(img, v["ordered"])
            return v
        if not cache.ready(img):
            v["error"] += "; no saved markers yet (they are saved the first time all 4 are seen)"
            return v
        ok, info = cache.check(img)
        if not ok:
            # the saved corners no longer match the image: the camera (or mat) moved, so look afresh
            v2 = pipeline.make_view(img, *args)
            if v2["crop"] is not None:
                cache.update(img, v2["ordered"])
                v2["markers_note"] = "saved markers out of place (camera moved?): new corners found and saved"
                return v2
            v["error"] += (f"; saved markers not used: only {info['matched']} of 4 still in place "
                           f"(camera moved, or too many hidden)")
            v["cache_check"] = info
            return v
        v2 = pipeline.make_view(img, *args, fixed=cache.pts)
        v2["markers_error"], v2["cache_check"] = v["error"], info
        return v2

    def _views(self, camera, frames, geom, colours, shape, tolerance, recovery, repair):
        out = []
        for img, t in frames:
            v = self.make_view(camera, img, geom, colours, shape, tolerance, recovery, repair)
            v["frame_t"] = t
            v["frame_wh"] = [int(img.shape[1]), int(img.shape[0])] if img is not None else None
            v["ordered"] = [m.center_f() if hasattr(m, "center_f") else m.get_center() for m in v["ordered"]] \
                if v["ordered"] else None
            out.append(v)
        return out

    def _observe_all(self, cams, n, after_t, geom, colours, shape, tolerance, wrist_frames, recovery, repair):
        """Both cameras at the same time (each in its own thread). {camera: [views]} or {camera: error}."""
        results = {}

        def run(cam):
            try:
                t0 = time.time()
                frames = self._grab(cam, n, after_t, wrist_frames)
                results[cam] = (self._views(cam, frames, geom, colours, shape, tolerance, recovery, repair),
                                round(time.time() - t0, 2))
            except Exception as e:
                results[cam] = e
        threads = [threading.Thread(target=run, args=(c,)) for c in cams]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    # ------------------------------------------------------------------ requests
    def pose_for(self, workspace, height_offset, x_rel, y_rel, shape, angle_deg=0.0, xy_model=None):
        """Robot pose for a mat-relative position. xy_model 'robot' (default): the robot's workspace mapping.
        'camera' (4 Dec 2026): height and gripper angle from the robot, x/y from the camera-measured map
        (configs/camera_map.json, scripts/camera_calibrate.py)."""
        angle = pipeline.square_angle(shape, angle_deg)
        pose = self.link.call("get_target_pose_from_rel", workspace, height_offset, x_rel, y_rel,
                              math.radians(angle))
        if (xy_model or self.xy_model) == "camera":
            m = self.camera_map(workspace)
            if m is None:
                raise RuntimeError("--xy-map camera: no camera map for this workspace "
                                   "(run scripts/camera_calibrate.py)")
            x_mm, y_mm = camera_map.apply_map(m["map"], x_rel, y_rel)
            pose.x, pose.y = x_mm / 1000.0, y_mm / 1000.0
        return pose, angle

    def camera_map(self, workspace=None):
        """The saved camera map if it was made for this workspace, else None."""
        m = camera_map.load_map()
        if m and m.get("workspace") == (workspace or self.workspace) and m.get("map"):
            return m
        return None

    def map_mm(self, workspace, x_rel, y_rel):
        m = self.camera_map(workspace)
        if m is None:
            return None
        return [round(v, 2) for v in camera_map.apply_map(m["map"], x_rel, y_rel)]

    def observe(self, camera, workspace=None, colors=("any",), shape="any", tolerance=SIZE_TOLERANCE,
                n_frames=1, wrist_frames="tcp", recovery=None, repair=True):
        """n views from one camera: [{"crop", "dets", "px_per_mm", "error", "frame_t", "ordered"}]."""
        with self._detect_lock:
            self.detecting = f"observe {camera}"
            try:
                geom = self.geometry(workspace)
                after = self.fresh_after(time.time())
                res = self._observe_all([camera], max(1, int(n_frames)), after, geom, colours_for(colors),
                                        shape.upper(), tolerance, wrist_frames, recovery, repair)[camera]
                if isinstance(res, Exception):
                    raise res
                return res[0]
            finally:
                self.detecting = None

    def detect(self, mode="dual", workspace=None, shape="any", colors=("any",), height_offset=0.0,
               tolerance=SIZE_TOLERANCE, frames=None, min_score=0.0, wrist_frames="tcp", recovery=None,
               repair=True, xy_model="robot"):
        """(Detection, report) for the target. mode: robot (onboard), local/wrist, bolt or dual.
        xy_model: robot (the robot's workspace mapping) or camera (configs/camera_map.json)."""
        with self._detect_lock:
            self.detecting = f"detect {mode}"
            self.xy_model = xy_model or "robot"
            try:
                det, report = self._detect(mode, workspace or self.workspace, shape.upper(), colours_for(colors),
                                           height_offset, tolerance, frames, min_score, wrist_frames, recovery,
                                           repair)
            finally:
                self.detecting = None
                self.xy_model = "robot"
        self.last_detect = {"time": datetime.now().isoformat(timespec="seconds"), "mode": mode,
                            "found": det.found, "camera": det.camera, "piece": report.get("piece"),
                            "note": det.note[:300], "detect_s": det.detect_s, "cal_id": report.get("cal_id"),
                            "scores": {p["piece"]: p["scores"] for p in report.get("pieces", [])}}
        try:
            tr = dtrace.build(report, det, det.detect_s)
            self._trace_n += 1
            tr["id"] = self._trace_n
            self.trace = tr
        except Exception as e:          # never let the account of a decision break the decision
            self.log(f"decision trace failed: {e}")
        return det, report

    # ------------------------------------------------------------------ decision trace (NedVision)
    def _on_motion(self, method, phase, ok, args):
        """Arm motions relayed after the last detection (pick, place, back to observation)."""
        tr = self.trace
        if tr is None or self.detecting or tr["outcome"] is not None or time.time() - tr["t"] > 300:
            return
        if phase == "start":
            if len(tr["motions"]) < dtrace.MAX_MOTIONS:
                tr["motions"].append({"call": method, "detail": dtrace.pose_text(args), "start": time.time(),
                                      "dur_s": None, "ok": None})
        else:
            for m in reversed(tr["motions"]):
                if m["call"] == method and m["ok"] is None:
                    m["dur_s"], m["ok"] = round(time.time() - m["start"], 1), bool(ok)
                    break

    def trace_event(self, event, data=None):
        """The trial script's part: 'plan' (task logic: offset and final pick pose) or 'outcome'."""
        tr = self.trace
        if tr is None:
            return False
        if event == "plan":
            tr["plan"] = data
        elif event == "outcome":
            tr["outcome"] = data
        return True

    def _detect(self, mode, ws, shape, colours, height_offset, tolerance, frames, min_score, wrist_frames,
                recovery, repair):
        t0 = time.time()
        geom = self.geometry(ws)
        report = {"engine": VERSION, "mode": mode, "target": {"shape": shape, "colors": colours},
                  "workspace": ws, "cal_id": geom["cal_id"], "ws_short_mm": round(geom["ws_short_mm"], 2),
                  "settle_s": self.settle_s, "wrist_frames": wrist_frames,
                  "recovery": pipeline.recovery_label(recovery), "repair": bool(repair), "cameras": {},
                  "xy_model": self.xy_model}
        cm = self.camera_map(ws)
        if cm is not None:
            report["camera_map"] = {"saved": cm.get("saved"), "rms_mm": cm["map"].get("rms_mm"),
                                    "cal_id": cm.get("cal_id")}
        if mode == "robot":
            return self._detect_onboard(ws, shape, colours, height_offset, report, t0)
        cams = {"local": ["wrist"], "wrist": ["wrist"], "bolt": ["bolt"], "dual": ["wrist", "bolt"]}[mode]
        n = max(1, int(frames if frames else (5 if len(cams) > 1 else 1)))
        report["frames"] = n
        after = self.fresh_after(t0)
        results = self._observe_all(cams, n, after, geom, colours, shape, tolerance, wrist_frames, recovery,
                                    repair)
        label = {"wrist": "local", "bolt": "bolt"}[cams[0]] if len(cams) == 1 else "dual"
        views = {}
        for cam in cams:
            r = results[cam]
            if isinstance(r, Exception):
                report["cameras"][cam] = {"camera": cam, "pieces": 0, "note": f"error: {r}"}
            elif not r[0]:
                # 2 Dec 2026: no frames at all (e.g. the Bolt's feed lost): the other camera carries on
                report["cameras"][cam] = {"camera": cam, "pieces": 0, "frames": 0, "look_s": r[1],
                                          "note": f"no frames from the {cam} camera (feed lost?)"}
            else:
                views[cam] = r[0]
                report["cameras"][cam] = {"camera": cam, "look_s": r[1], "frames": len(r[0]),
                                          "frame_wh": r[0][0].get("frame_wh"), "asked_wh": self.asked_size(cam),
                                          "markers": sorted({str(v.get("markers_src")) for v in r[0]}),
                                          "keystone": r[0][0].get("keystone"),
                                          "recovered_on": sorted({v.get("recovered_on", "none") for v in r[0]}),
                                          "candidates": pipeline.candidate_log(r[0][0]["dets"])
                                          if r[0][0]["crop"] is not None else r[0][0]["error"],
                                          "frame_age_s": [round(t0 - v["frame_t"], 3) for v in r[0]],
                                          "light": pipeline.mean_light(r[0])}
        if len(cams) == 1 and n == 1:
            return self._detect_single(cams[0], views.get(cams[0]), ws, height_offset, geom, label, report, t0)
        return self._detect_scored(cams, views, ws, height_offset, geom, colours, tolerance, min_score, label,
                                   report, t0)

    def _detect_single(self, cam, views, ws, height_offset, geom, label, report, t0):
        """One frame from one camera: the first accepted candidate (largest first), as LocalPerception did."""
        def miss(note):
            report["chosen"] = None
            return Detection(False, detect_s=round(time.time() - t0, 2), note=f"{label}: {note}", camera=cam), report
        if not views:
            return miss(report["cameras"][cam].get("note", "no frame"))
        v = views[0]
        if v["crop"] is None:
            return miss(v["error"])
        log = pipeline.candidate_log(v["dets"])
        best = next((d for d in v["dets"] if d["ok"]), None)
        if best is None:
            return miss(log)
        pose, angle = self.pose_for(ws, height_offset, best["x_rel"], best["y_rel"], best["shape"], best["angle_deg"])
        piece = f"{best['color']} {best['shape']}".lower()
        report.update(chosen=cam, piece=piece, pose_mm=[round(pose.x * 1000, 2), round(pose.y * 1000, 2),
                                                       round(pose.z * 1000, 2)],
                      estimates={cam: {"x_rel": round(best["x_rel"], 5), "y_rel": round(best["y_rel"], 5),
                                       "map_mm": self.map_mm(ws, best["x_rel"], best["y_rel"]),
                                       "angle_deg": round(best["angle_deg"], 1), "repaired": bool(best.get("repair")),
                                       "reason": best["reason"]}})
        rep = "; repaired" if best.get("repair") else ""
        return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw,
                         f"ObjectShape.{best['shape']}", f"ObjectColor.{best['color']}", round(time.time() - t0, 2),
                         note=f"{label}: angle {angle:+.1f} deg{rep}; {log}", camera=cam), report

    def _detect_scored(self, cams, views, ws, height_offset, geom, colours, tolerance, min_score, label, report, t0):
        per_cam = {}
        for cam in cams:
            if cam not in views:
                per_cam[cam] = []
                continue
            info, entries = fusion.score_camera(cam, views[cam], self.profiles[cam],
                                                self.profiles[cam].mm_per_px(geom["ws_short_mm"]), colours, tolerance)
            report["cameras"][cam].update(info)
            per_cam[cam] = entries
        rows, row = fusion.choose(per_cam)
        report["pieces"] = [{"piece": r["piece"], "best": r["best"], "diff_mm": r.get("diff_mm"),
                             "scores": {c: e["score"] for c, e in r["cams"].items()}} for r in rows]
        if row is None:
            report["chosen"] = None
            notes = "; ".join(f"{n}: {c.get('note', '')}" for n, c in report["cameras"].items())
            return Detection(False, detect_s=round(time.time() - t0, 2), note=f"{label}: nothing found ({notes})",
                             camera=None), report
        chosen = row["best"]
        e = row["cams"][chosen]
        report["choice"] = dtrace.choice_text(row, rows, chosen, min_score)
        report.update(chosen=chosen, piece=row["piece"], diff_mm=row.get("diff_mm"),
                      estimates={c: dict(v) for c, v in row["cams"].items()})
        # every camera's estimate of this piece as a robot position too (for per-camera offsets)
        for c, v in report["estimates"].items():
            try:
                p, _ = self.pose_for(ws, height_offset, v["x_rel"], v["y_rel"], v["shape"], v["angle_deg"],
                                     xy_model="robot")
                v["robot_mm"] = [round(p.x * 1000, 2), round(p.y * 1000, 2)]
                v["map_mm"] = self.map_mm(ws, v["x_rel"], v["y_rel"])
            except Exception as ex:
                v["robot_mm"] = None
                v["robot_error"] = str(ex)
        if e["score"] < min_score:
            report["chosen"], report["below_min"] = None, True
            return Detection(False, detect_s=round(time.time() - t0, 2),
                             note=f"{label}: best score {e['score']:.0f} ({chosen}) below minimum {min_score:.0f}",
                             camera=chosen), report
        pose, angle = self.pose_for(ws, height_offset, e["x_rel"], e["y_rel"], e["shape"], e["angle_deg"])
        report["pose_mm"] = [round(pose.x * 1000, 2), round(pose.y * 1000, 2), round(pose.z * 1000, 2)]
        apart = f", cameras {row['diff_mm']:.1f} mm apart" if row.get("diff_mm") is not None else ""
        note = (f"{label}: {row['piece']} from {chosen} ({e['score']:.0f}){apart}, angle {angle:+.1f} deg; "
                + "; ".join(fusion.camera_text(n, row, report["cameras"][n]) for n in cams))
        return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw,
                         f"ObjectShape.{e['shape']}", f"ObjectColor.{e['color']}", round(time.time() - t0, 2),
                         note=note, camera=chosen), report

    def _detect_onboard(self, ws, shape, colours, height_offset, report, t0):
        """Niryo's own detection on the robot (the baseline), same calls as perception_engine.detector."""
        from pyniryo import ObjectColor, ObjectShape
        wait = self.fresh_after(t0) - time.time()
        if wait > 0:
            time.sleep(wait)
        shp = ObjectShape[shape]
        for c in colours:
            found, pose, f_shape, f_color = self.link.call("get_target_pose_from_cam", ws, height_offset, shp,
                                                           ObjectColor[c])
            if found:
                report.update(chosen="wrist", piece=f"{str(f_color).split('.')[-1]} {str(f_shape).split('.')[-1]}".lower(),
                              pose_mm=[round(pose.x * 1000, 2), round(pose.y * 1000, 2), round(pose.z * 1000, 2)])
                return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw, str(f_shape),
                                 str(f_color), round(time.time() - t0, 2), camera="wrist"), report
        report["chosen"] = None
        return Detection(False, detect_s=round(time.time() - t0, 2), camera="wrist"), report

    def describe(self, workspace=None):
        g = self.geometry(workspace)
        lines = [f"Perception engine {VERSION}: workspace {g['workspace']}, short side {g['ws_short_mm']:.1f} mm, "
                 f"calibration id {g['cal_id']}, settle {self.settle_s:.2f} s"]
        for cam, src in self.sources.items():
            prof = self.profiles[cam]
            lines.append(f"  {prof.describe()}, {prof.mm_per_px(g['ws_short_mm']):.3f} mm/px; {src.label}")
        w = ", ".join(f"{k} {v:g}" for k, v in scoring.WEIGHTS.items())
        lines.append(f"  score weights: {w} (resolution = tie-break within {scoring.TIE_POINTS:g} points)")
        return "\n".join(lines)

    def frame(self, camera, after_id=0, timeout=1.0, max_w=None):
        src = self._source(camera)
        if camera == "bolt":
            return src.viewer_jpeg(after_id, timeout, max_w)
        return src.viewer_jpeg(after_id, timeout)

    def state(self):
        cams = {}
        for cam, src in self.sources.items():
            d = {"live": src.live(), "fps": round(src.fps(), 1), "label": src.label}
            if cam == "bolt":
                d["error"] = src.error()
                d["width"], d["height"] = src.size()
            cams[cam] = d
        g = self._geom.get(self.workspace)
        return {"engine": VERSION, "started": self.started, "workspace": self.workspace,
                "geometry": None if g is None else {k: g[k] for k in ("ratio", "ws_short_mm", "cal_id", "read")},
                "robot": {"connected": self.link.connected(), "moving": self.link.moving,
                          "since_motion_s": round(time.time() - self.link.scene_t, 1),
                          "controller": self.link.controller},
                "busy": self.detecting, "cameras": cams, "last_detect": self.last_detect, "trace": self.trace,
                "world": self.world, "world_age_s": round(time.time() - self.world_t, 1) if self.world_t else None}

    def handlers(self):
        """Requests served through the shared connection: {op: fn(client_name, **kwargs)}."""
        def observe(client, **kw):
            return self.observe(**kw)

        def detect(client, **kw):
            return self.detect(**kw)

        def pose_for(client, workspace=None, height_offset=0.0, x_rel=0.5, y_rel=0.5, shape="ANY", angle_deg=0.0,
                     xy_model="robot"):
            return self.pose_for(workspace or self.workspace, height_offset, x_rel, y_rel, shape.upper(), angle_deg,
                                 xy_model)
        return {
            "state": lambda client: self.state(),
            "frame": lambda client, **kw: self.frame(**kw),
            "geometry": lambda client, workspace=None, refresh=False: self.geometry(workspace, refresh),
            "describe": lambda client, workspace=None: self.describe(workspace),
            "observe": observe, "detect": detect, "pose_for": pose_for,
            "cameras": lambda client: sorted(self.sources),
            "trace_event": lambda client, event, data=None: self.trace_event(event, data),
        }

    # ------------------------------------------------------------------ live world state (for NedVision)
    def _watch_loop(self):
        """A few times a second, while nothing else is using the cameras: every piece both cameras see,
        scored over the last few frames. Only ROS and Bolt frames (no robot calls), and skipped while the
        arm moves or a detection runs, so it never slows a trial down."""
        period = 1.0 / self.watch_hz
        while not self._stop.wait(period):
            g = self._geom.get(self.workspace)
            if g is None or self.detecting or self.link.moving:
                continue
            try:
                for cam, src in self.sources.items():
                    img, t = src.latest_image(self.link.scene_t + self.settle_s, timeout=0.2)
                    if img is None:
                        self.board.clear(cam)
                        continue
                    prof = self.profiles[cam]
                    v = self.make_view(cam, img, g, list(COLOURS))
                    self.board.update(cam, v["crop"], v["dets"], v["mm_per_px"], v["px_per_mm"],
                                      prof.hsv_table(COLOURS), prof.expected_fn(), SIZE_TOLERANCE)
                rows = self.board.table()
                self.world = [{"piece": r["piece"], "best": r["best"], "diff_mm": r.get("diff_mm"),
                               "cams": {c: {"score": round(e["score"], 1), "seen": e["seen"], "frames": e["frames"],
                                            "pos_mm": e["pos_mm"],
                                            "components": {k: round(v, 2) for k, v in e["components"].items()
                                                           if v is not None}}
                                        for c, e in r["cams"].items()}} for r in rows]
                self.world_t = time.time()
            except Exception as e:
                self.log(f"world state: {type(e).__name__}: {e}")
                self._stop.wait(2.0)
