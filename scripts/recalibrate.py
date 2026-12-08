#!/usr/bin/env python3
"""
Full recalibration after the mat or the robot has been moved.

Uses the same layers as runTrials.py: execution (motion, poses, calibration),
perception (camera -> Detection) and task_logic (Detection -> PickPlan).

Steps:
  1. Robot auto-calibration (arm moves). Skipped if not needed, or with --skip-robot-cal.
  2. Workspace (mat) calibration from the 4 markers, hand-guided. Tip fitted, not gripper.
  3. Refit gripper. Record the observation and place poses by hand.
  4. Verification: move to observation, detect a test piece, show the planned pick point.
     Optional single test pick (arm moves).
  5. Append one row to logs/calibration_log.csv with every field below.

Usage:
    python3 scripts/recalibrate.py --host 10.30.18.12
    python3 scripts/recalibrate.py --host 10.30.18.12 --skip-robot-cal    # robot not power-cycled or moved

Keep a hand near the e-stop. Clear the workspace before step 1.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import os
import sys
from pathlib import Path

# Run from the project root so the layer packages import and data paths
# (saved_poses.json, results.csv, logs/, data/frames/) resolve the same way.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from execution.connection import connect

from execution import Executor, ensure_ready, record_pose
from execution.calibration import calibrate_robot, calibrate_workspace
from perception_engine.detector import Perception
from task_logic import TaskLogic

LOG_FILE = Path("logs/calibration_log.csv")
LOG_FIELDS = [
    # session
    "session_id", "timestamp", "source", "host", "workspace",
    "mat_moved", "robot_moved", "lighting",
    # robot auto-calibration
    "robot_cal_ran", "robot_cal_s", "tool_id",
    # workspace
    "ratio", "ratio_prev", "ratio_change",
    "m1_x_mm", "m1_y_mm", "m2_x_mm", "m2_y_mm",
    "m3_x_mm", "m3_y_mm", "m4_x_mm", "m4_y_mm",
    # pick settings
    "shape", "color", "speed", "dx_mm", "dy_mm", "height_offset_m",
    # verification
    "verify_found", "verify_x_mm", "verify_y_mm", "verify_yaw_deg",
    "planned_x_mm", "planned_y_mm", "reported_matches_piece", "test_pick",
    "notes",
]


def confirm(prompt):
    if input(f"{prompt} Type 'yes' to continue: ").strip().lower() != "yes":
        sys.exit("Aborted. Nothing further changed.")


def ask_yes_no(prompt):
    while True:
        a = input(f"{prompt} [y/n]: ").strip().lower()
        if a in ("y", "n"):
            return a == "y"


def last_ratio(workspace=None):
    """Most recent logged workspace ratio for this workspace, or None.

    4 Dec 2026: filtered by workspace, so another workspace's line (e.g. auto_calibrate.py's
    Test_2_auto) is no longer reported as the previous ratio."""
    if not LOG_FILE.exists():
        return None
    ratios = [r["ratio"] for r in csv.DictReader(LOG_FILE.open())
              if r.get("ratio") and (workspace is None or r.get("workspace") == workspace)]
    return float(ratios[-1]) if ratios else None


def write_log(log, notes):
    log["notes"] = " ".join(x for x in (log.get("notes", ""), notes) if x).strip()
    LOG_FILE.parent.mkdir(exist_ok=True)
    new_file = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(log)
    print(f"Logged session {log['session_id']} to {LOG_FILE.resolve()}")


def main():
    ap = argparse.ArgumentParser(description="Full Ned2 recalibration (layered)")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--skip-robot-cal", action="store_true",
                    help="skip robot auto-calibration (only if the robot was not power-cycled or moved)")
    ap.add_argument("--force-robot-cal", action="store_true",
                    help="auto-calibrate even if the robot reports it is calibrated")
    ap.add_argument("--shape", default="square", choices=["any", "square", "circle"])
    ap.add_argument("--color", nargs="+", default=["red"], choices=["any", "red", "green", "blue"])
    ap.add_argument("--height-offset", type=float, default=None,
                    help="metres. Given explicitly (e.g. 0.02 for a hover test) it wins over configs/pick_height.json; default -0.0055 when no grasp points are measured")
    ap.add_argument("--dx", type=float, default=0.0, help="pick offset along robot x, mm")
    ap.add_argument("--dy", type=float, default=0.0, help="pick offset along robot y, mm (standing correction; 0 since 1 Dec)")
    ap.add_argument("--speed", type=int, default=50, help="max arm velocity percent")
    ap.add_argument("--notes", default="", help="free-text note stored in the log")
    args = ap.parse_args()
    args.height_offset_given = args.height_offset is not None   # 8 Dec 2026: explicit wins over measured
    if args.height_offset is None:
        args.height_offset = -0.0055

    now = datetime.now()
    prev = last_ratio(args.workspace)
    log = {
        "session_id": now.strftime("%Y%m%d-%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "source": "recalibrate.py",
        "host": args.host, "workspace": args.workspace,
        "shape": args.shape, "color": "+".join(args.color), "speed": args.speed,
        "dx_mm": args.dx, "dy_mm": args.dy, "height_offset_m": args.height_offset,
        "robot_cal_ran": 0, "ratio_prev": "" if prev is None else prev,
    }
    log["mat_moved"] = "y" if ask_yes_no("Has the MAT moved since the last session?") else "n"
    log["robot_moved"] = "y" if ask_yes_no("Has the ROBOT (base) moved or been power-cycled?") else "n"
    log["lighting"] = input("Lighting and conditions (e.g. 'indoor, window light, blinds open'): ").strip()

    robot = connect(args.host)
    try:
        print("\n== 1/5 Robot auto-calibration")
        if args.skip_robot_cal:
            print("Skipped (--skip-robot-cal).")
        elif robot.need_calibration() or args.force_robot_cal:
            confirm("Workspace clear of objects, and e-stop within reach?")
            elapsed = calibrate_robot(robot, force=args.force_robot_cal)
            if elapsed is not None:
                log["robot_cal_ran"], log["robot_cal_s"] = 1, round(elapsed, 1)
        else:
            print("Robot already calibrated.")

        print("\n== 2/5 Workspace (mat) calibration")
        print("Fit the CALIBRATION TIP, not the gripper. Mat taped down, robot base not moved.")
        confirm("Calibration tip fitted and mat taped down?")
        if args.workspace in robot.get_workspace_list():
            confirm(f"Workspace '{args.workspace}' exists and will be replaced.")
        ratio, markers = calibrate_workspace(robot, args.workspace)
        log["ratio"] = round(ratio, 3)
        if prev is not None:
            log["ratio_change"] = round(ratio - prev, 3)
        for i, (mx, my) in enumerate(markers, start=1):
            log[f"m{i}_x_mm"], log[f"m{i}_y_mm"] = mx, my
        print(f"Workspace ratio (width/height): {ratio:.3f}")
        if not 0.95 <= ratio <= 1.05:
            print("WARNING: ratio is far from 1.0 for a square mat. Check the marker order and tip, then redo step 2.")

        print("\n== 3/5 Gripper and poses")
        input("Refit the GRIPPER (not the tip), then press Enter... ")
        print("Observation pose: all 4 markers visible, gripper clear of the camera view.")
        record_pose(robot, "observation")
        print("Place pose: where picked objects should be dropped.")
        record_pose(robot, "place")

        print("\n== 4/5 Verification")
        ensure_ready(robot, args.workspace)
        log["tool_id"] = str(robot.get_current_tool_id())
        executor = Executor(robot, args.speed)
        executor.go_to_observation()
        input(f"Place ONE {' '.join(args.color)} {args.shape} piece at the centre of the mat, then press Enter... ")

        det = Perception(robot, args.workspace, args.shape, args.color, args.height_offset).detect()
        plan = TaskLogic(args.dx, args.dy, height_offset_m=args.height_offset,
                  measured_height=not args.height_offset_given).decide(det)
        log["verify_found"] = int(det.found)
        if plan is None:
            print("Nothing detected. Check lighting and the piece, then rerun this script.")
        else:
            log.update(verify_x_mm=round(det.x * 1000, 1), verify_y_mm=round(det.y * 1000, 1),
                       verify_yaw_deg=round(det.yaw * 57.29578, 1),
                       planned_x_mm=round(plan.x * 1000, 1), planned_y_mm=round(plan.y * 1000, 1))
            print(f"Detected {det.color} {det.shape}. Planned pick after offsets: "
                  f"({plan.x * 1000:.1f}, {plan.y * 1000:.1f}) mm. {plan.note}")
            matches = ask_yes_no("Does the planned pick point sit on the piece's real position (ruler check)?")
            log["reported_matches_piece"] = "y" if matches else "n"
            if not matches:
                print("Do not run trials yet. Redo step 2 (or the poses) and check again.")
            elif ask_yes_no("Run ONE test pick now? (the arm moves)"):
                executor.pick_and_place(plan)
                executor.go_to_observation()
                log["test_pick"] = "y" if ask_yes_no("Did the piece get picked and placed?") else "n"

        print("\n== 5/5 Done. Poses saved to saved_poses.json, workspace on the robot.")
    except KeyboardInterrupt:
        print("\nInterrupted. The arm may be mid-motion, check its state in Niryo Studio.")
    finally:
        try:
            robot.set_learning_mode(False)
        except Exception:
            pass
        write_log(log, args.notes)
        robot.close_connection()


if __name__ == "__main__":
    main()
