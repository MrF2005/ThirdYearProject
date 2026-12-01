#!/usr/bin/env python3
"""Camera-based workspace calibration ('place and observe'), instead of hand-touching the markers.

The arm places one Vision Set piece at a grid of points over the mat, steps back to the
observation pose after each placement, and both cameras (wrist + Femto Bolt) measure where the
piece landed. Every frame of every camera is a vote; the cameras have to agree; a robust affine
fit then gives the robot positions of the four markers, saved as a new workspace. The maths and
the reasoning are in execution/auto_calibration.py.

The commanded positions come from the current (hand-made) workspace, so it only has to be
roughly right; what is measured is where the gripper really puts things, so the gripper's own
offset is calibrated in too (re-check --dy afterwards: it should be close to 0).

Before running:
  * robot_server.py running, robot calibrated, the hand-made workspace saved (recalibrate.py)
  * the Femto Bolt plugged in (or use --cameras wrist)
  * the mat EMPTY: the piece starts in the gripper (you hand it over when asked)
  * e-stop in reach: the arm moves on its own through every grid point

Usage (project root):
    python3 scripts/auto_calibrate.py                         # 3x3 grid, red circle, both cameras -> Test_2_auto
    python3 scripts/auto_calibrate.py --piece green circle --grid 4
    python3 scripts/auto_calibrate.py --measure-only          # error map of the current calibration; saves nothing
    python3 scripts/auto_calibrate.py --save-as Test_2        # replace the hand-made workspace (asks first)
Then pick with it:  runTrials.py / test_local_all.py ... --workspace Test_2_auto

A circle is the best piece. Closing the jaws only centres it ACROSS the jaws, not along them, so
after every measurement the piece is re-centred: picked with the wrist turned 90 degrees, put down,
picked again square (first real run, 1 Dec: without this the piece drifted along the jaws and the
same command landed 4-7 mm apart). The run starts by placing the piece three times at the centre:
if those landings spread more than --max-repeat mm, the method cannot calibrate better than that and
it stops. Positions come from ONE reference camera (--reference, default the Bolt); the other camera
only cross-checks, because the cameras differ by a steady 1-3 mm (each sees the top of the piece from
its own angle). The fit is a rectangle (what the robot stores), and nothing is saved unless the final
check placements land within --verify-mm. Everything goes to logs/auto_calibration/.
"""
import argparse
import json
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

from execution import auto_calibration as AC

OUT_DIR = Path("logs/auto_calibration")
SEARCH_MM = 25.0          # piece must be found within this of where the old calibration expects it


def ask(prompt, choices):
    while True:
        a = input(prompt).strip().lower()
        if a in choices:
            return a


def confirm(prompt):
    if input(f"{prompt} Type 'yes' to continue: ").strip().lower() != "yes":
        sys.exit("Aborted. Nothing saved.")


def pose_xyz(p):
    return [float(p.x), float(p.y), float(p.z)]


class Measurer:
    """Both cameras' votes for where the piece is (workspace-relative)."""

    def __init__(self, cams, colour, shape, frames, mm_scale, args):
        self.cams, self.colour, self.shape, self.frames = cams, colour, shape, frames
        self.mm_scale, self.args = mm_scale, args

    def camera_votes(self, name, p, expect):
        from perception import scoring
        views = p.observe(self.frames)
        tracks = [t for t in scoring.build_tracks(views, p.mm_per_px)
                  if t["color"] == self.colour and t["shape"] == self.shape]
        k = np.array(self.mm_scale)
        best, best_d = None, SEARCH_MM
        for t in tracks:
            med = np.median([[d["x_rel"], d["y_rel"]] for _, d in t["items"]], axis=0)
            dist = float(np.linalg.norm((med - np.array(expect)) * k))
            if dist <= best_d:
                best, best_d = t, dist
        if best is None:
            errs = sorted({v["error"] for v in views if v["error"]})
            v = AC.vote_camera([], len(views), self.mm_scale)
            v["why"] = "; ".join(errs) or (f"no {self.colour.lower()} {self.shape.lower()} within {SEARCH_MM:.0f} mm "
                                           f"({len(tracks)} elsewhere)")
            return v
        sc = scoring.score_track(best, views, p.hsv_table(), p.expected_size, p.tolerance, len(views))
        v = AC.vote_camera([(d["x_rel"], d["y_rel"]) for _, d in best["items"]], len(views), self.mm_scale,
                           self.args.max_spread, self.args.min_seen, score=round(sc["score"], 1))
        v["from_expected_mm"] = round(best_d, 2)
        return v

    def measure(self, expect):
        votes = {}
        for name, p in self.cams.items():
            try:
                votes[name] = self.camera_votes(name, p, expect)
            except Exception as e:
                votes[name] = {"valid": False, "why": f"error: {e}", "seen": 0, "votes": 0}
        return votes, AC.reference_value(votes, self.args.reference, self.mm_scale, self.args.agree_mm)


def describe_votes(votes, cons):
    parts = []
    for n, v in votes.items():
        if v.get("rel"):
            parts.append(f"{n} {v['votes']}/{v['n_frames']} votes, spread {v['spread_mm']:.2f} mm, score {v.get('score')}"
                         + ("" if v["valid"] else f" (not used: {v.get('why')})"))
        else:
            parts.append(f"{n}: {v.get('why', 'no votes')}")
    agree = f", cameras {cons['agree_mm']:.2f} mm apart" if cons.get("agree_mm") is not None else ""
    return f"{cons['status']} (ref {cons.get('reference')}){agree} | " + " | ".join(parts)


class Handler:
    """Arm moves for one point: place, re-centre the piece in the jaws."""

    def __init__(self, robot, executor, ws, ho, settle):
        self.robot, self.executor, self.ws, self.ho, self.settle = robot, executor, ws, ho, settle

    def poses(self, u, v):
        """Pose at (u, v) square to the workspace, and the same point with the wrist turned 90 deg."""
        return (self.robot.get_target_pose_from_rel(self.ws, self.ho, u, v, 0.0),
                self.robot.get_target_pose_from_rel(self.ws, self.ho, u, v, math.pi / 2))

    def place_and_look(self, pose):
        self.robot.place_from_pose(pose)
        self.executor.go_to_observation()
        time.sleep(self.settle)

    def recentre(self, pose, pose90):
        """The piece lies where `pose` put it. Grasp turned 90 deg (centres it along the old jaw axis),
        put it down, grasp square again (centres it across): it is now centred under the gripper."""
        self.robot.pick_from_pose(pose90)
        self.robot.place_from_pose(pose90)
        self.robot.pick_from_pose(pose)


def main():
    ap = argparse.ArgumentParser(description="Camera-based workspace calibration (place and observe)")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2", help="current (hand-made) workspace the grid is laid out with")
    ap.add_argument("--save-as", help="workspace name to save the result as (default <workspace>_auto)")
    ap.add_argument("--measure-only", action="store_true", help="measure and report, save nothing")
    ap.add_argument("--piece", nargs=2, default=["red", "circle"], metavar=("COLOUR", "SHAPE"))
    ap.add_argument("--grid", type=int, default=3, help="grid points per side (default 3 -> 9 points)")
    ap.add_argument("--margin", type=float, default=0.22, help="grid kept this far (0-1) from the marker edges")
    ap.add_argument("--cameras", choices=["both", "wrist", "bolt"], default="both")
    ap.add_argument("--reference", choices=["bolt", "wrist"],
                    help="camera whose positions are used (default bolt if used, else wrist); the other only checks")
    ap.add_argument("--max-repeat", type=float, default=1.5,
                    help="mm: the 3 centre placements must land within this of each other")
    ap.add_argument("--verify-mm", type=float, default=2.0, help="check placements must land within this to save")
    ap.add_argument("--force-save", action="store_true", help="save even if the checks fail (not recommended)")
    ap.add_argument("--frames", type=int, default=8, help="frames (votes) per camera per measurement")
    ap.add_argument("--agree-mm", type=float, default=3.0, help="cameras must agree within this")
    ap.add_argument("--max-spread", type=float, default=1.5, help="mm: a camera's votes must agree within this")
    ap.add_argument("--min-seen", type=float, default=0.6, help="fraction of frames the piece must be found in")
    ap.add_argument("--inlier-mm", type=float, default=2.5, help="RANSAC: points within this of the fit count")
    ap.add_argument("--height-offset", type=float, default=-0.0055, help="same as the pick scripts")
    ap.add_argument("--speed", type=int, default=40)
    ap.add_argument("--settle", type=float, default=0.6, help="seconds at the observation pose before measuring")
    ap.add_argument("--no-verify", action="store_true", help="skip the final check placements with the new fit")
    ap.add_argument("--bolt-res", default="3840x2160")
    ap.add_argument("--bolt-index", type=int)
    args = ap.parse_args()

    colour, shape = args.piece[0].upper(), args.piece[1].upper()
    if args.reference is None:
        args.reference = "wrist" if args.cameras == "wrist" else "bolt"
    if args.cameras != "both" and args.reference != args.cameras:
        sys.exit(f"--reference {args.reference} needs that camera (--cameras {args.cameras})")
    if colour not in ("RED", "GREEN", "BLUE") or shape not in ("SQUARE", "CIRCLE"):
        sys.exit("--piece: colour red/green/blue, shape square/circle")
    save_as = None if args.measure_only else (args.save_as or f"{args.workspace}_auto")
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    targets = AC.grid_points(args.grid, args.margin)

    print(f"Place-and-observe calibration, session {session}")
    print(f"  {len(targets)} grid points on '{args.workspace}', piece {colour.lower()} {shape.lower()}, "
          f"cameras {args.cameras}, {args.frames} frames each"
          + (f", result saved as '{save_as}'" if save_as else ", measure only"))
    if shape == "SQUARE":
        print("  Note: a circle is better (it centres itself in the jaws); a square can sit off-centre.")

    from execution.connection import connect
    from execution import Executor, ensure_ready
    from perception.local_detector import LocalPerception

    robot = connect(args.host)
    camera = None
    log = {"session": session, "started": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
           "piece": f"{colour} {shape}", "points": []}
    try:
        ensure_ready(robot, args.workspace)
        executor = Executor(robot, args.speed)

        # where the current workspace puts the markers, and its size (for mm thresholds only)
        old = [robot.get_target_pose_from_rel(args.workspace, 0.0, u, v, 0.0) for u, v in AC.CORNERS_REL]
        old_xy = np.array([[p.x * 1000, p.y * 1000] for p in old])
        mm_scale = (float(np.linalg.norm(old_xy[1] - old_xy[0])), float(np.linalg.norm(old_xy[3] - old_xy[0])))
        log["old_corners_mm"] = old_xy.round(2).tolist()
        log["old_corner_z_m"] = [p.z for p in old]

        cams = {}
        if args.cameras in ("both", "wrist"):
            cams["wrist"] = LocalPerception(robot, args.workspace, shape.lower(), [colour.lower()],
                                            args.height_offset, tolerance=0.25)
        if args.cameras in ("both", "bolt"):
            from perception.bolt_camera import BoltCamera
            from perception.bolt_perception import BoltPerception
            w, h = (int(v) for v in args.bolt_res.lower().split("x"))
            camera = BoltCamera(index=args.bolt_index, width=w, height=h).start()
            ws_mm = cams["wrist"].ws_short_mm if "wrist" in cams else None
            cams["bolt"] = BoltPerception(robot, args.workspace, camera, shape.lower(), [colour.lower()],
                                          args.height_offset, tolerance=0.25, ws_short_mm=ws_mm)
        measurer = Measurer(cams, colour, shape, args.frames, mm_scale, args)

        print("\nThe arm will place and re-pick the piece at every grid point, returning to the observation "
              "pose in between, at speed", args.speed)
        confirm("Mat empty, calibration tip OFF and gripper fitted, e-stop in reach?")

        hand = Handler(robot, executor, args.workspace, args.height_offset, args.settle)

        # hand the piece over, then centre it in the jaws at the mat centre
        executor.go_to_observation()
        robot.release_with_tool()
        input(f"Hold the {colour.lower()} {shape.lower()} centred between the open jaws, then press Enter "
              "(the gripper closes)... ")
        robot.grasp_with_tool()
        time.sleep(0.5)
        c0, c90 = hand.poses(0.5, 0.5)
        print("\nCentring the piece in the jaws (put down and re-grasp twice)...")
        robot.place_from_pose(c0)
        hand.recentre(c0, c90)

        def one_placement(u, v, label):
            """Place at (u, v) with the current workspace, measure, re-centre. Returns the record."""
            cmd, cmd90 = hand.poses(u, v)
            rec = {"label": label, "target_rel": [u, v], "cmd_mm": [cmd.x * 1000, cmd.y * 1000]}
            a = ""
            while True:
                hand.place_and_look(cmd)
                votes, cons = measurer.measure((u, v))
                print("  " + describe_votes(votes, cons))
                if cons["status"] != "rejected":
                    break
                a = ask("  Not accepted. r = measure again (piece stays), s = skip, q = stop: ", ("r", "s", "q"))
                if a != "r":
                    break
                robot.pick_from_pose(cmd)        # put it back in the jaws before placing again
            rec.update(votes=votes, consensus=cons, stop=(a == "q"))
            if cons["rel"] is not None:
                old_pred = robot.get_target_pose_from_rel(args.workspace, args.height_offset,
                                                          cons["rel"][0], cons["rel"][1], 0.0)
                err = [old_pred.x * 1000 - rec["cmd_mm"][0], old_pred.y * 1000 - rec["cmd_mm"][1]]
                rec["old_calibration_error_mm"] = [round(err[0], 2), round(err[1], 2), round(math.hypot(*err), 2)]
            hand.recentre(cmd, cmd90)
            return rec

        # 1. repeatability gate: three placements at the centre
        print("\n== Repeatability: 3 placements at the centre")
        reps = []
        for k in range(3):
            r = one_placement(0.5, 0.5, f"repeat {k + 1}")
            reps.append(r)
            if r["stop"]:
                raise SystemExit("Stopped.")
        log["repeatability"] = reps
        got = [np.array(r["consensus"]["rel"]) for r in reps if r["consensus"]["rel"] is not None]
        kmm = np.array(mm_scale)
        spread = max((float(np.linalg.norm((a - b) * kmm)) for i, a in enumerate(got) for b in got[i + 1:]),
                     default=float("nan"))
        log["repeat_spread_mm"] = spread
        print(f"Centre placements landed within {spread:.2f} mm of each other (limit {args.max_repeat} mm)")
        if not (spread <= args.max_repeat):
            print("The arm does not put the piece down repeatably enough for this to beat that figure.")
            if ask("c = carry on anyway, q = stop here: ", ("c", "q")) == "q":
                raise SystemExit("Stopped after the repeatability check. Nothing saved.")

        # 2. the grid
        points = []
        for i, (u, v) in enumerate(targets, 1):
            print(f"\n--- point {i}/{len(targets)}: target ({u:.2f}, {v:.2f})")
            rec = one_placement(u, v, f"point {i}")
            rec["i"] = i
            if rec.get("old_calibration_error_mm"):
                print(f"  landed at ({rec['consensus']['rel'][0]:.3f}, {rec['consensus']['rel'][1]:.3f}); the hand "
                      f"calibration would send the gripper {rec['old_calibration_error_mm'][2]:.1f} mm from here")
            points.append(rec)
            log["points"] = points
            if rec["stop"]:
                break

        # 3. the fit: rectangle, reference camera only (centre repeats count as points too)
        good = [p for p in reps + points if p["consensus"]["rel"] is not None]
        print(f"\n{len(good)} placements accepted ({sum(p['consensus']['rel'] is not None for p in points)} of "
              f"{len(points)} grid points + {len(got)} centre repeats)")
        if len(good) < 5:
            raise SystemExit("Fewer than 5 accepted placements: not enough to fit and check. Nothing saved.")
        rel = np.array([p["consensus"]["rel"] for p in good])
        robot_xy = np.array([p["cmd_mm"] for p in good])
        B, inl = AC.ransac_rectangle(rel, robot_xy, args.inlier_mm)
        res = AC.residuals_mm(B, rel, robot_xy)
        loo = AC.leave_one_out_rect_mm(rel, robot_xy, inl)
        new_xy = AC.corners(B)
        summ = AC.fit_summary(B)
        for p, r, l, ok in zip(good, res, loo, inl):
            p.update(residual_mm=round(float(r), 3), loo_mm=None if math.isnan(l) else round(float(l), 3),
                     inlier=bool(ok))
        old_err = [p["old_calibration_error_mm"][2] for p in good]

        print("\n placement   target       landed (rel)     status                       old cal. error  fit residual   LOO")
        for p in good:
            c = p["consensus"]
            agree = "" if c["agree_mm"] is None else "%.1fmm" % c["agree_mm"]
            loo_txt = "-" if p["loo_mm"] is None else "%.2f" % p["loo_mm"]
            print("  %-9s  (%.2f,%.2f)  (%.3f,%.3f)   %-22s%7s   %6.1f mm      %5.2f mm%s   %s" % (
                p["label"], p["target_rel"][0], p["target_rel"][1], c["rel"][0], c["rel"][1], c["status"][:22], agree,
                p["old_calibration_error_mm"][2], p["residual_mm"], "" if p["inlier"] else " OUT", loo_txt))
        rms = math.sqrt(np.mean(res[inl] ** 2))
        print(f"\nHand calibration error at these points: mean {np.mean(old_err):.1f} mm, max {np.max(old_err):.1f} mm")
        print(f"New fit (rectangle, {args.reference} camera): {int(inl.sum())}/{len(good)} placements within "
              f"{args.inlier_mm} mm; RMS {rms:.2f} mm; leave-one-out median {np.nanmedian(loo):.2f} mm, "
              f"max {np.nanmax(loo):.2f} mm")
        print(f"New workspace: {summ['m1_m2_mm']:.1f} x {summ['m4_m1_mm']:.1f} mm, ratio {summ['ratio']:.3f}")
        print("Marker positions (robot frame, mm):   hand-made  ->  camera-based   (moved)")
        for k in range(4):
            d = new_xy[k] - old_xy[k]
            print(f"  marker {k + 1}: ({old_xy[k][0]:6.1f}, {old_xy[k][1]:6.1f}) -> ({new_xy[k][0]:6.1f}, {new_xy[k][1]:6.1f})"
                  f"   ({math.hypot(*d):.1f} mm)")
        # the other camera's own fit, as a check on camera bias
        other = [c for c in cams if c != args.reference]
        cam_fits = {}
        for c in other:
            pts = [(p["votes"][c]["rel"], p["cmd_mm"]) for p in good if p["votes"].get(c, {}).get("valid")]
            if len(pts) >= 5:
                Bc, _ = AC.ransac_rectangle(np.array([q[0] for q in pts]), np.array([q[1] for q in pts]),
                                            args.inlier_mm)
                dif = np.linalg.norm(AC.corners(Bc) - new_xy, axis=1)
                cam_fits[c] = {"corners_mm": AC.corners(Bc).round(2).tolist(), "corner_diff_mm": dif.round(2).tolist()}
                print(f"Fit from the {c} camera alone differs at the corners by " +
                      ", ".join(f"{x:.1f}" for x in dif) + " mm")
        log.update(fit={"model": "rectangle", "reference": args.reference, "B": B.tolist(), "inliers": inl.tolist(),
                        "rms_mm": float(rms), "loo_median_mm": float(np.nanmedian(loo)),
                        "loo_max_mm": float(np.nanmax(loo)), **summ},
                   other_camera_fits=cam_fits, new_corners_mm=new_xy.round(2).tolist(),
                   old_error_mean_mm=float(np.mean(old_err)), old_error_max_mm=float(np.max(old_err)))

        # 4. check placements with the new fit (before anything is saved)
        checks_ok = True
        if not args.no_verify:
            log["verify"] = []
            m = args.margin
            for (u, v) in [(0.5, 0.5), (1 - m, 1 - m), (m, 1 - m)]:
                x, y = AC.apply(B, [(u, v)])[0]
                ref, ref90 = hand.poses(u, v)
                pose = type(ref)(x / 1000.0, y / 1000.0, ref.z, ref.roll, ref.pitch, ref.yaw)
                pose90 = type(ref90)(x / 1000.0, y / 1000.0, ref90.z, ref90.roll, ref90.pitch, ref90.yaw)
                print(f"\nCheck: placing at ({u:.2f}, {v:.2f}) with the NEW fit")
                hand.place_and_look(pose)
                votes, cons = measurer.measure((u, v))
                print("  " + describe_votes(votes, cons))
                miss = float("nan")
                if cons["rel"] is not None:
                    got_xy = AC.apply(B, [cons["rel"]])[0]
                    miss = float(np.linalg.norm(got_xy - np.array([x, y])))
                    print(f"  wanted ({u:.3f}, {v:.3f}), landed ({cons['rel'][0]:.3f}, {cons['rel'][1]:.3f}): "
                          f"{miss:.1f} mm off")
                log["verify"].append({"target_rel": [u, v], "landed_rel": cons["rel"], "miss_mm": round(miss, 2),
                                      "votes": votes, "consensus": cons})
                checks_ok &= miss <= args.verify_mm
                hand.recentre(pose, pose90)
            print(f"\nChecks {'PASSED' if checks_ok else 'FAILED'} (limit {args.verify_mm} mm)")
            log["checks_ok"] = bool(checks_ok)
        if save_as and not checks_ok and not args.force_save:
            print("Not saving: the new fit did not put the piece where it should. The log has every placement.")
            save_as = None
        executor.go_to_observation()

        # hand the piece back
        executor.go_to_observation()
        input("\nHold your hand under the gripper: it opens to release the piece. Enter... ")
        robot.release_with_tool()

        if save_as:
            z = [p.z for p in old]
            pts = [[float(new_xy[k][0]) / 1000.0, float(new_xy[k][1]) / 1000.0, float(z[k])] for k in range(4)]
            existing = robot.get_workspace_list() or []
            print()
            if save_as == args.workspace:
                confirm(f"This REPLACES your hand-made workspace '{save_as}' (its marker positions are in the log).")
            elif save_as in existing:
                confirm(f"Workspace '{save_as}' exists (an earlier camera calibration?). Replace it?")
            else:
                confirm(f"Save the camera-based calibration as a new workspace '{save_as}'?")
            if save_as in existing:
                robot.delete_workspace(save_as)
            robot.save_workspace_from_points(save_as, *pts)
            ratio = float(robot.get_workspace_ratio(save_as))
            # the robot's own mapping with the new workspace must reproduce the fit
            chk, chk_z = [], []
            for p in good:
                q = robot.get_target_pose_from_rel(save_as, args.height_offset, *p["consensus"]["rel"], 0.0)
                q_old = robot.get_target_pose_from_rel(args.workspace, args.height_offset, *p["consensus"]["rel"], 0.0) \
                    if save_as != args.workspace else None
                f = AC.apply(B, [p["consensus"]["rel"]])[0]
                chk.append(math.hypot(q.x * 1000 - f[0], q.y * 1000 - f[1]))
                if q_old is not None:
                    chk_z.append(abs(q.z - q_old.z) * 1000)
            log.update(saved_as=save_as, saved_ratio=ratio, robot_vs_fit_max_mm=float(max(chk)),
                       z_vs_old_max_mm=float(max(chk_z)) if chk_z else None)
            bad = max(chk) >= 1.0 or (chk_z and max(chk_z) >= 1.0)
            print(f"Saved '{save_as}' (ratio {ratio:.3f}). Robot mapping vs fit: max {max(chk):.2f} mm in x/y"
                  + (f", {max(chk_z):.2f} mm in z vs the old workspace" if chk_z else "")
                  + ("  - MISMATCH, do not use it; send me the log" if bad else "  OK"))
            try:
                from recalibrate import LOG_FIELDS, last_ratio, write_log
                prev = last_ratio()
                row = {k: "" for k in LOG_FIELDS}
                row.update(session_id=session, timestamp=datetime.now().isoformat(timespec="seconds"),
                           source="auto_calibrate.py", host=args.host, workspace=save_as, robot_cal_ran=0,
                           ratio=round(ratio, 3), ratio_prev="" if prev is None else prev,
                           ratio_change="" if prev is None else round(ratio - prev, 3),
                           shape=shape.lower(), color=colour.lower(), speed=args.speed,
                           height_offset_m=args.height_offset)
                for k in range(4):
                    row[f"m{k + 1}_x_mm"], row[f"m{k + 1}_y_mm"] = round(new_xy[k][0], 1), round(new_xy[k][1], 1)
                write_log(row, f"camera calibration from {args.workspace}: {int(inl.sum())}/{len(good)} points, "
                               f"RMS {log['fit']['rms_mm']:.2f} mm, LOO max {log['fit']['loo_max_mm']:.2f} mm")
            except Exception as e:
                print(f"(calibration_log.csv not updated: {e})")
            print(f"\nUse it with --workspace {save_as}. Re-check --dy with a test pick: the gripper offset is now "
                  "inside the calibration, so it should be near 0.")
    finally:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"{session}.json"
        path.write_text(json.dumps(log, indent=2, default=str))
        print(f"\nFull record: {path}")
        if camera is not None:
            camera.stop()
        robot.close_connection()


if __name__ == "__main__":
    main()
