"""PERCEPTION layer, two cameras: wrist camera + Femto Bolt, pick with whichever scores higher.

Added 1 Dec 2026. Same interface as LocalPerception (set_target, describe, detect -> Detection), so
task logic and execution do not change (runTrials.py --perception dual).

For each detect():
  1. each camera takes n frames (default 5) and runs its detector on every frame
     (LocalPerception on the wrist camera, BoltPerception on the Bolt; both warp to the same
     id-ordered workspace frame, so their positions are in the same workspace mm)
  2. per camera, detections of the same piece across frames form a track, and every track gets an
     accuracy score (perception/scoring.py): shape vote, size match, mask solidity, colour margin,
     exposure, stability over the frames, resolution
  3. pieces are matched across the cameras (same colour and shape, within scoring.AGREE_MM)
  4. the piece whose best camera scores highest is picked, with that camera's position (median
     over its frames) and square angle; the robot turns it into a pick pose with its own workspace
     calibration. With one piece of the target on the mat this simply means: the camera with the
     higher score decides where to pick.

Both cameras' estimates for the chosen piece, all scores and every score component are kept in
self.last_report (runTrials.py writes it to logs/dual/), so the score can be checked against what
actually happened. 'diff_mm' is how far apart the two cameras put the same piece: a useful check on
the calibration and on the Bolt's tilt.
"""
import json
import time
from datetime import datetime
from pathlib import Path

from messages import Detection
from perception import scoring
from perception.bolt_perception import CROP_SHORT_PX_BOLT, BoltPerception
from perception.local_detector import SIZE_TOLERANCE, LocalPerception

MAX_PIECES = 8          # tracks scored per camera
DUAL_LOG_DIR = Path("logs/dual")


def log_trial(perception, row, perception_name, frames=None, log_dir=DUAL_LOG_DIR):
    """Append one JSON line per trial (scores, both cameras' estimates, outcome) to logs/dual/<date>.jsonl.

    Called by runTrials.py and test_local_all.py after the row is written; does nothing for
    perception classes without a report (robot, local, bolt)."""
    report = getattr(perception, "last_report", None)
    if report is None:
        return None
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    rec = {"timestamp": row.get("timestamp"), "condition": row.get("condition"), "trial": row.get("trial"),
           "perception": perception_name, "frames": frames, "success": row.get("success"),
           "found_shape": row.get("found_shape"), "found_color": row.get("found_color"),
           "est_mm": [row.get("est_x_mm"), row.get("est_y_mm"), row.get("est_z_mm")],
           "notes": row.get("notes"), "report": report}
    path = Path(log_dir) / f"{datetime.now():%Y%m%d}.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return path


class DualPerception:
    def __init__(self, robot, workspace, camera, shape="any", colors=("any",), height_offset=0.0,
                 tolerance=SIZE_TOLERANCE, frames=5, bolt_crop_px=CROP_SHORT_PX_BOLT, min_score=0.0):
        self.robot, self.workspace = robot, workspace
        self.wrist = LocalPerception(robot, workspace, shape, colors, height_offset, tolerance=tolerance)
        self.bolt = BoltPerception(robot, workspace, camera, shape, colors, height_offset, tolerance=tolerance,
                                   ws_short_mm=self.wrist.ws_short_mm, crop_short_px=bolt_crop_px)
        self.cams = {"wrist": self.wrist, "bolt": self.bolt}
        self.frames = max(1, int(frames))
        self.min_score = float(min_score)
        self.last_report = None

    # ---- same interface as LocalPerception
    def set_target(self, shape="any", colors=("any",)):
        for p in self.cams.values():
            p.set_target(shape, colors)

    @property
    def shape(self):
        return self.wrist.shape

    @property
    def colors(self):
        return self.wrist.colors

    # the wrist camera's workspace geometry (both cameras share the robot's workspace calibration)
    ratio = property(lambda self: self.wrist.ratio)
    ws_short_mm = property(lambda self: self.wrist.ws_short_mm)
    mm_per_px = property(lambda self: self.wrist.mm_per_px)
    sizes = property(lambda self: self.wrist.sizes)

    def describe(self):
        w = ", ".join(f"{k} {v:g}" for k, v in scoring.WEIGHTS.items())
        return (f"DualPerception: {self.frames} frames per camera, pick with the higher accuracy score"
                f"{f' (minimum {self.min_score:.0f})' if self.min_score else ''}\n"
                f"  wrist: {self.wrist.describe()}\n  bolt:  {self.bolt.describe()}\n"
                f"  score weights: {w}")

    def grab_crop(self):          # for callers that look at one crop (test_local_all's check)
        return self.wrist.grab_crop()

    def find(self, crop):
        return self.wrist.find(crop)

    # ---- detection
    def look(self, name):
        """One camera: n frames, tracks, a score per piece. Returns (camera info, [piece entries])."""
        p = self.cams[name]
        t0 = time.time()
        views = p.observe(self.frames)
        info = {"camera": name, "frames": len(views), "look_s": round(time.time() - t0, 2),
                "workspace_frames": sum(v["crop"] is not None for v in views),
                "errors": sorted({v["error"] for v in views if v["error"]})}
        entries = []
        crop_shape = next((v["crop"].shape for v in views if v["crop"] is not None), None)
        for t in scoring.build_tracks(views, p.mm_per_px)[:MAX_PIECES]:
            sc = scoring.score_track(t, views, p.hsv_table(), p.expected_size, p.tolerance, len(views))
            s = scoring.track_summary(t, views)
            x_mm, y_mm = s["x_rel"] * crop_shape[1] * p.mm_per_px, s["y_rel"] * crop_shape[0] * p.mm_per_px
            entries.append({
                "camera": name, "color": s["color"], "shape": s["shape"], "score": round(sc["score"], 1),
                "components": {k: round(v, 3) for k, v in sc["components"].items()},
                "spread_mm": None if sc["spread_mm"] is None else round(sc["spread_mm"], 2),
                "seen": sc["seen"], "x_rel": round(s["x_rel"], 4), "y_rel": round(s["y_rel"], 4),
                "angle_deg": round(s["angle_deg"], 1), "pos_mm": [round(x_mm, 1), round(y_mm, 1)],
                "area_px_mm2": round(float(sum(d["area_px"] for _, d in t["items"]) / len(t["items"]))
                                     * p.mm_per_px ** 2, 0)})
        if not entries:
            rejected = [f"{d['color']} {d['shape']} {d['reason']}" for v in views for d in v["dets"] if not d["ok"]]
            info["note"] = "; ".join(info["errors"] + sorted(set(rejected))[:3]) or "no blobs"
        info["pieces"] = len(entries)
        return info, entries

    def detect(self) -> Detection:
        t0 = time.time()
        report = {"target": {"shape": self.shape, "colors": list(self.colors)}, "cameras": {}}
        per_cam = {}
        for name in self.cams:
            try:
                info, entries = self.look(name)
            except Exception as e:                  # one camera failing must not stop the other
                info, entries = {"camera": name, "pieces": 0, "note": f"error: {e}"}, []
            report["cameras"][name] = info
            per_cam[name] = entries
        rows = scoring.match_cameras(per_cam)
        report["pieces"] = [{"piece": r["piece"], "best": r["best"], "diff_mm": r.get("diff_mm"),
                             "scores": {c: e["score"] for c, e in r["cams"].items()}} for r in rows]
        if not rows:
            self.last_report = report | {"chosen": None}
            notes = "; ".join(f"{n}: {c.get('note', '')}" for n, c in report["cameras"].items())
            return Detection(False, detect_s=round(time.time() - t0, 2), note=f"dual: nothing found ({notes})")

        # the piece whose best view is best; ties -> larger piece (LocalPerception's 'largest first')
        row = max(rows, key=lambda r: (r["cams"][r["best"]]["score"], r["cams"][r["best"]]["area_px_mm2"]))
        chosen = row["best"]
        e = row["cams"][chosen]
        report.update(chosen=chosen, piece=row["piece"], diff_mm=row.get("diff_mm"),
                      estimates={c: v for c, v in row["cams"].items()})
        if e["score"] < self.min_score:
            self.last_report = report | {"chosen": None, "below_min": True}
            return Detection(False, detect_s=round(time.time() - t0, 2),
                             note=f"dual: best score {e['score']:.0f} ({chosen}) below minimum {self.min_score:.0f}")
        pose, angle = self.cams[chosen].pose_for(e["x_rel"], e["y_rel"], e["shape"], e["angle_deg"])
        report["pose_mm"] = [round(pose.x * 1000, 1), round(pose.y * 1000, 1), round(pose.z * 1000, 1)]
        self.last_report = report

        def cam_txt(n):
            if n in row["cams"]:
                v = row["cams"][n]
                return f"{n} {v['score']:.0f} [{scoring.short_components(v['components'])}]"
            other = report["cameras"][n]
            return f"{n} did not see it ({other.get('note') or str(other.get('pieces', 0)) + ' other piece(s)'})"
        apart = f", cameras {row['diff_mm']:.1f} mm apart" if row.get("diff_mm") is not None else ""
        note = (f"dual: {row['piece']} from {chosen} ({e['score']:.0f}){apart}, angle {angle:+.1f} deg; "
                + "; ".join(cam_txt(n) for n in self.cams))
        return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw,
                         f"ObjectShape.{e['shape']}", f"ObjectColor.{e['color']}",
                         round(time.time() - t0, 2), note=note)
