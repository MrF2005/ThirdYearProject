#!/usr/bin/env python3
"""
Ned2 diagnostics: replaces ned2_smoke_test.py and ned2_vision_debug.py.

Uses the layers: execution (network, status, pose, motion) and perception
(camera, markers, detection). Never picks anything up.

Usage:
    python3 scripts/diagnose.py                       # read-only: network, status, pose, frame, workspace
    python3 scripts/diagnose.py --vision              # also move to observation pose, save marker and
                                              # crop images, run the detection sweep
    python3 scripts/diagnose.py --vision --no-move    # vision checks from wherever the arm is now
    python3 scripts/diagnose.py --calibrate           # auto-calibrate if needed (arm moves)
    python3 scripts/diagnose.py --wiggle              # tiny joint 6 move and back (arm moves)

For --vision, put ONE Vision Set piece on the mat (or none, to check for false positives).
Images go to data/frames/: raw.png, markers.png, workspace.png.
"""
import argparse
import sys
import time

import os
import sys
from pathlib import Path

# Run from the project root so the layer packages import and data paths
# (saved_poses.json, results.csv, logs/, data/frames/) resolve the same way.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from execution.connection import broker_available, connect

from execution import Executor
from execution.calibration import calibrate_robot
from execution.diagnostics import check_network, check_status, read_pose, wiggle_wrist, warn
from perception_engine.diagnostics import detection_sweep, grab_frame, marker_images, workspace_info


def section(n, title):
    print(f"\n[{n}] {title}\n" + "-" * (len(title) + 4))


def main():
    ap = argparse.ArgumentParser(description="Ned2 diagnostics (layered)")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--vision", action="store_true", help="marker images and detection sweep")
    ap.add_argument("--no-move", action="store_true", help="with --vision, stay where the arm is")
    ap.add_argument("--calibrate", action="store_true", help="auto-calibrate if needed (arm moves)")
    ap.add_argument("--wiggle", action="store_true", help="tiny joint 6 move (arm moves)")
    ap.add_argument("--height-offset", type=float, default=0.0)
    args = ap.parse_args()

    section(1, "Network")
    if broker_available():
        # The robot is held by the perception engine or vision_gui.py: a raw test connection would
        # only queue behind it, so check through the shared connection instead.
        print("  OK   Shared robot connection available (perception engine or vision_gui.py)")
        ip = args.host
    else:
        ip = check_network(args.host)
        if ip is None:
            sys.exit(1)

    robot = connect(ip)
    try:
        try:
            robot.clear_collision_detected()
        except Exception:
            pass

        section(2, "Hardware status")
        check_status(robot)

        section(3, "Calibration")
        calibrated = not robot.need_calibration()
        if calibrated:
            print("  OK   Already calibrated")
        elif args.calibrate:
            calibrate_robot(robot)
            calibrated = True
        else:
            warn("Robot needs calibration. Re-run with --calibrate, or use scripts/recalibrate.py.")

        section(4, "Pose and joints")
        joints = read_pose(robot)

        section(5, "Workspace")
        ratio = workspace_info(robot, args.workspace)

        moved = False
        if args.vision and not args.no_move:
            if not calibrated:
                warn("Not moving to observation pose: robot not calibrated.")
            else:
                print("\n  Moving to observation pose...")
                Executor(robot, speed=40).go_to_observation()
                time.sleep(1.0)
                moved = True

        section(6, "Camera")
        img = grab_frame(robot)

        if args.vision:
            section(7, "Markers and workspace crop")
            if img is not None:
                marker_images(img, ratio)
            section(8, "Detection sweep (perception layer)")
            if ratio is None:
                warn("Skipped: workspace missing.")
            else:
                detection_sweep(robot, args.workspace, args.height_offset)

        if args.wiggle:
            section(9, "Tiny wrist move")
            if not calibrated:
                warn("Skipped: robot not calibrated.")
            elif moved:
                warn("Skipped: arm was moved to the observation pose in this run.")
            else:
                wiggle_wrist(robot, joints)

        print("\nDone.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()
