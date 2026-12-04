#!/usr/bin/env python3
"""
Camera calibration of the pick positions (4 Dec 2026): the arm shows the overhead Bolt where its gripper is.

The arm picks up one circle, holds it a couple of mm above the mat and moves it to a grid of points
(it never lets go: 1 Dec's attempt failed because a released piece moves by up to ~10 mm). At each
point the Bolt measures where the circle is, from the parts of its outline the gripper does not hide.
The pairs (mat-relative position seen by the camera, arm pose that put the circle there) give a
smooth map, saved to configs/camera_map.json. Trials use it with --xy-map camera: x/y of every pick
then come from the camera map, height and gripper angle still from the robot's workspace.

The map is mat-relative, so it does not depend on where the Bolt stands, and wrist-camera detections
use it too. Redo it whenever the mat or the robot base moves (a workspace recalibration alone does not
change it, but redoing both together is simplest).

    python3 scripts/camera_calibrate.py                       # engine running with the Bolt, gripper fitted
    python3 scripts/camera_calibrate.py --grid 5 --color blue # 25 points, blue circle

Arm moves on its own at --speed (default 30). Keep the mat clear apart from the one circle, the
Bolt's tripod and cables out of the way, and the e-stop within reach.
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
from pyniryo import PoseObject

import trial_log
from execution import Executor, ensure_ready
from execution.connection import connect_engine
from perception_engine import camera_map as CM
from perception_engine.client import EngineCamera, EnginePerception


def pose_at(p, z):
    return PoseObject(p.x, p.y, z, p.roll, p.pitch, p.yaw)


def grid_points(n, margin):
    vals = np.linspace(margin, 1.0 - margin, n)
    pts = []
    for i, v in enumerate(vals):                       # serpentine, so moves stay short
        row = [(float(u), float(v)) for u in vals]
        pts += row if i % 2 == 0 else row[::-1]
    return pts


class Calibrator:
    def __init__(self, robot, args):
        self.robot, self.args = robot, args
        self.cam = EngineCamera(robot, "bolt", args.workspace)
        self.colour = args.color.upper()
        self.hsv = self.cam.prof.hsv()[self.colour]
        size_mm = self.cam.expected_size(self.colour, "CIRCLE")
        self.radius_px = size_mm / self.cam.mm_per_px / 2.0
        self.holding = False
        self.z_hold = None

    def target(self, u, v, yaw_rel=0.0):
        return self.robot.get_target_pose_from_rel(self.args.workspace, self.args.height_offset, u, v, yaw_rel)

    def move(self, pose):
        self.robot.move_pose(pose)

    def travel_to(self, pose, z_final):
        """Up, across, down: never drag the circle over the mat."""
        cur = self.robot.get_pose()
        up = self.z_hold + self.args.travel if self.z_hold else pose.z + self.args.travel
        self.move(pose_at(cur, max(cur.z, up)))
        self.move(pose_at(pose, up))
        self.move(pose_at(pose, z_final))

    def measure(self, seed_rel=None):
        """Median circle centre (mat-relative) over a few Bolt frames, or None."""
        time.sleep(self.args.settle)
        views = self.cam.observe(self.args.frames)
        fits = []
        for v in views:
            crop = v.get("crop")
            if crop is None:
                continue
            h, w = crop.shape[:2]
            seed = (seed_rel[0] * (w - 1), seed_rel[1] * (h - 1)) if seed_rel else None
            f = CM.fit_held_circle(crop, self.hsv, self.radius_px, seed=seed)
            if f["ok"]:
                fits.append((f, CM.rel_from_px(f["cx"], f["cy"], crop.shape)))
        if not fits:
            notes = "; ".join(sorted({CM.fit_held_circle(v["crop"], self.hsv, self.radius_px)["note"]
                                      for v in views if v.get("crop") is not None})) or "no Bolt frames"
            return None, notes
        rel = np.median(np.array([r for _, r in fits]), axis=0)
        spread_px = float(np.max(np.hypot(*(np.array([r for _, r in fits]) - rel).T)) * (crop.shape[1] - 1))
        f0 = fits[0][0]
        return {"rel": [float(rel[0]), float(rel[1])], "frames": len(fits), "edge_px": f0["n"],
                "coverage_deg": round(f0["coverage_deg"]), "rms_px": round(f0["rms_px"], 2),
                "radius_free_px": round(f0["radius_free_px"], 1), "spread_px": round(spread_px, 2)}, ""

    def pick_circle(self, executor):
        executor.go_to_observation()
        mode = "bolt"
        per = EnginePerception(self.robot, mode, self.args.workspace, "circle", [self.args.color],
                               self.args.height_offset, frames=3)
        det = per.detect()
        if not det.found:
            raise SystemExit(f"No {self.args.color} circle found on the mat: {det.note}")
        print(f"  {self.args.color} circle at ({det.x * 1000:.1f}, {det.y * 1000:.1f}) mm: picking it up")
        grasp = PoseObject(det.x, det.y, det.z, det.roll, det.pitch, det.yaw)
        self.robot.release_with_tool()
        self.move(pose_at(grasp, det.z + self.args.travel))
        self.move(grasp)
        self.robot.grasp_with_tool()
        self.holding = True
        self.z_hold = det.z + self.args.lift
        self.move(pose_at(grasp, self.z_hold))
        return grasp

    def put_back(self, grasp, executor):
        self.travel_to(grasp, grasp.z)
        self.robot.release_with_tool()
        self.holding = False
        self.move(pose_at(grasp, grasp.z + self.args.travel))
        executor.go_to_observation()

    def run(self):
        a = self.args
        ensure_ready(self.robot, a.workspace)
        executor = Executor(self.robot, a.speed)
        geom = self.robot.engine("geometry", workspace=a.workspace, refresh=True)
        print(f"Workspace {a.workspace}: ratio {geom['ratio']:.3f}, calibration id {geom['cal_id']}")
        print(f"Bolt crop {self.cam.mm_per_px:.3f} mm/px; {a.color} circle radius {self.radius_px:.1f} px")
        grasp = self.pick_circle(executor)
        pts = []
        try:
            first = self.measure((0.5, 0.5))[0]
            if first is None:
                print("  WARNING: the Bolt cannot see the held circle at the pick point; carrying on, "
                      "but check that the gripper does not hide most of it")
            grid = grid_points(a.grid, a.margin)
            for k, (u, v) in enumerate(grid, 1):
                tgt = self.target(u, v)
                self.travel_to(tgt, tgt.z + a.lift)
                m, note = self.measure((u, v))
                if m is None:
                    m, note = self.measure((u, v))           # one retry
                arm = [tgt.x * 1000, tgt.y * 1000]
                if m is None:
                    print(f"  [{k:2d}/{len(grid)}] ({u:.2f}, {v:.2f})  not measured: {note}")
                    continue
                d_rel = math.hypot(m["rel"][0] - u, m["rel"][1] - v) * geom["ws_short_mm"]
                print(f"  [{k:2d}/{len(grid)}] ({u:.2f}, {v:.2f})  arm ({arm[0]:6.1f}, {arm[1]:6.1f}) mm  "
                      f"seen at ({m['rel'][0]:.4f}, {m['rel'][1]:.4f}), {d_rel:4.1f} mm from the robot's mapping, "
                      f"edge {m['coverage_deg']} deg, spread {m['spread_px']:.1f} px")
                pts.append({"cmd_rel": [u, v], "arm_mm": [round(arm[0], 2), round(arm[1], 2)],
                            "z_mm": round(tgt.z * 1000, 1), "yaw": round(tgt.yaw, 4), **m})
            if len(pts) < 9:
                raise SystemExit(f"Only {len(pts)} points measured (need 9+). Nothing saved.")
            fit = CM.fit_map([p["rel"] for p in pts], [p["arm_mm"] for p in pts])
            yaw_check = None if a.no_yaw_check else self.yaw_check(fit)
        finally:
            if self.holding:
                try:
                    self.put_back(grasp, executor)
                except Exception as e:
                    print(f"Could not put the circle back ({e}). Open the gripper by hand: "
                          "python3 -c \"from execution.connection import connect; connect('10.30.18.12').release_with_tool()\"")
        self.report_and_save(fit, pts, geom, yaw_check)

    def yaw_check(self, fit):
        """The circle seen at the mat centre with the wrist at the circle angle and turned 90 deg: how far the
        held circle sits from the wrist axis (grip point offset + any off-centre hold along the jaws)."""
        out = {}
        try:
            for name, yaw_rel in (("0", 0.0), ("90", math.pi / 2)):
                tgt = self.target(0.5, 0.5, yaw_rel)
                self.travel_to(tgt, tgt.z + self.args.lift)
                m, note = self.measure((0.5, 0.5))
                if m is None:
                    print(f"  wrist check at {name} deg: not measured ({note})")
                    return None
                out[name] = {"arm_mm": [tgt.x * 1000, tgt.y * 1000], "yaw": tgt.yaw,
                             "seen_mm": list(CM.apply_map(fit, *m["rel"]))}
        except Exception as e:
            print(f"  wrist check skipped ({e})")
            return None
        a0, a9 = out["0"], out["90"]
        d = (np.array(a9["seen_mm"]) - np.array(a9["arm_mm"])) - (np.array(a0["seen_mm"]) - np.array(a0["arm_mm"]))
        dpsi = a9["yaw"] - a0["yaw"]
        Rm = np.array([[math.cos(dpsi) - 1, -math.sin(dpsi)], [math.sin(dpsi), math.cos(dpsi) - 1]])
        c = np.linalg.solve(Rm, d)
        out.update(offset_mm=[round(float(c[0]), 2), round(float(c[1]), 2)], offset_len_mm=round(float(np.hypot(*c)), 2),
                   turned_deg=round(math.degrees(dpsi), 1))
        print(f"  wrist check: turned {out['turned_deg']:.0f} deg; the held circle sits {out['offset_len_mm']:.1f} mm "
              f"from the wrist axis (picks of squares at other angles shift by up to "
              f"{2 * out['offset_len_mm'] * math.sin(math.radians(22.5)):.1f} mm)")
        return out

    def report_and_save(self, fit, pts, geom, yaw_check):
        a = self.args
        mc = CM.corners(fit)
        rc = geom.get("corners_mm") or []
        sides = CM.side_lengths(mc)
        print(f"\nCamera map from {len(pts)} points: fit {fit['rms_mm']:.2f} mm rms (max {fit['max_mm']:.2f}), "
              f"leave-one-out {fit['loo_rms_mm']:.2f} mm rms (max {fit['loo_max_mm']:.2f})")
        print("Marker centres in arm coordinates, camera map vs the robot's hand-calibrated workspace:")
        for i, (m_, r_) in enumerate(zip(mc, rc)):
            print(f"  rel corner {i}: map ({m_[0]:6.1f}, {m_[1]:6.1f})  robot ({r_[0]:6.1f}, {r_[1]:6.1f})  "
                  f"differ {math.dist(m_, r_):4.1f} mm")
        print(f"  map side lengths {', '.join(f'{s:.1f}' for s in sides)} mm "
              f"(ratio {(sides[0] + sides[2]) / (sides[1] + sides[3]):.3f})")
        data = {"workspace": a.workspace, "cal_id": geom.get("cal_id"), "ratio_robot": geom.get("ratio"),
                "colour": a.color, "grid": a.grid, "margin": a.margin, "lift_m": a.lift,
                "height_offset_m": a.height_offset, "version": trial_log.version(), "map": fit,
                "map_corners_mm": [[round(x, 2) for x in c] for c in mc], "robot_corners_mm": rc,
                "yaw_check": yaw_check, "points": pts}
        path = CM.save_map(data, a.out)
        trial_log.log_event("camera_map", {k: v for k, v in data.items() if k != "points"})
        print(f"\nSaved {path}. Use it with: runTrials.py / test_local_all.py --xy-map camera")
        if fit["loo_max_mm"] > 1.5:
            print("Note: some points fit poorly (leave-one-out max above 1.5 mm): check the printed points "
                  "for a bad measurement and rerun if needed.")


def main():
    ap = argparse.ArgumentParser(description="Camera calibration: arm holds a circle at a grid, the Bolt measures it")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--color", default="red", choices=["red", "green", "blue"], help="colour of the circle used")
    ap.add_argument("--grid", type=int, default=4, help="points per side (4 = 16 points, about 2 minutes)")
    ap.add_argument("--margin", type=float, default=0.15, help="grid inset from the markers (fraction of the mat)")
    ap.add_argument("--lift", type=float, default=0.002, help="how far above the mat the circle is held (m)")
    ap.add_argument("--travel", type=float, default=0.03, help="clearance for moves between points (m)")
    ap.add_argument("--height-offset", type=float, default=-0.0055, help="grasp height, as in the trials (m)")
    ap.add_argument("--speed", type=int, default=30)
    ap.add_argument("--frames", type=int, default=3, help="Bolt frames per point")
    ap.add_argument("--settle", type=float, default=0.4, help="seconds to wait at each point before measuring")
    ap.add_argument("--no-yaw-check", action="store_true", help="skip the 90 degree wrist check at the centre")
    ap.add_argument("--out", default=str(CM.MAP_FILE))
    args = ap.parse_args()
    print(f"Put ONE {args.color} circle near the middle of the mat and nothing else. The arm will pick it up,")
    print(f"move it to {args.grid * args.grid} points just above the mat, then put it back. Speed {args.speed} %.")
    if input("Mat clear, Bolt tripod and cables out of the arm's way, e-stop in reach? Type 'yes': ").strip().lower() != "yes":
        sys.exit("Stopped. Nothing moved.")
    robot = connect_engine(args.host)
    try:
        Calibrator(robot, args).run()
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()
