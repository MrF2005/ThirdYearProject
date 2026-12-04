#!/usr/bin/env python3
"""
Redo step 2 of recalibrate.py on its own: the hand-guided workspace (mat) calibration.

Same calibration as recalibrate.py step 2 (execution.calibration.calibrate_workspace) and
the same log file (logs/calibration_log.csv, source "recalibrate_workspace.py"), but:
  - checks the robot is reachable BEFORE asking any questions,
  - refuses to calibrate on uncalibrated joints (offers auto-calibration first),
  - lets you redo the four marker touches straight away if the ratio is off.

Usage (from the project root, venv active):
    python3 scripts/recalibrate_workspace.py
    python3 scripts/recalibrate_workspace.py --host 10.10.10.10          # robot's hotspot
    python3 scripts/recalibrate_workspace.py --lighting "indoor, ceiling lights, blinds closed"

Fit the CALIBRATION TIP, not the gripper. Afterwards the observation and place poses
must be re-recorded with the gripper refitted (the script prints the commands).
"""
import argparse
import socket
import sys
from datetime import datetime

# recalibrate.py sets up the project root (sys.path + chdir) on import, and owns the
# log format, so this script reuses it rather than duplicating the column list.
from recalibrate import ask_yes_no, confirm, last_ratio, write_log

from execution.calibration import calibrate_robot, calibrate_workspace
from execution.connection import broker_available, connect

PORT = 40001
RATIO_OK = (0.95, 1.05)


def check_reachable(host):
    """Fail fast with a readable message instead of PyNiryo's timeout traceback."""
    if broker_available():
        print("The perception engine (or NedVision) is sharing the robot connection; using it.")
        return
    try:
        socket.create_connection((host, PORT), timeout=3).close()
    except OSError as e:
        sys.exit(
            f"\nCannot reach the robot at {host}:{PORT} ({e}).\n"
            "Nothing was changed. Check, in order:\n"
            "  ipconfig getifaddr en0          -> Mac should be on 10.30.18.x (lab network)\n"
            f"  ping -c 4 {host}\n"
            f"  nc -vz -G 3 {host} {PORT}\n"
            "If ping fails: robot still booting, on its hotspot (use --host 10.10.10.10),\n"
            "or a new IP (Niryo Studio shows it; close Studio again afterwards).\n"
            "If ping works but the port doesn't: Studio or another client holds the robot."
        )


def main():
    ap = argparse.ArgumentParser(description="Redo the workspace (mat) calibration only")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--lighting", default=None, help="lighting/conditions; asked for if omitted")
    ap.add_argument("--notes", default="", help="free-text note stored in the log")
    args = ap.parse_args()

    check_reachable(args.host)
    robot = connect(args.host)

    now = datetime.now()
    prev = last_ratio(args.workspace)
    log = {
        "session_id": now.strftime("%Y%m%d-%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "source": "recalibrate_workspace.py",
        "host": args.host, "workspace": args.workspace,
        "robot_cal_ran": 0, "ratio_prev": "" if prev is None else prev,
    }
    saved = False
    attempts = 0
    try:
        print(f"Connected to {args.host}.")
        log["mat_moved"] = "y" if ask_yes_no("Has the MAT moved since the last session?") else "n"
        log["robot_moved"] = "y" if ask_yes_no("Has the ROBOT (base) moved or been power-cycled?") else "n"
        log["lighting"] = args.lighting or input(
            "Lighting and conditions (e.g. 'indoor, window light, blinds open'): ").strip()

        # Marker poses come from the joint encoders, so they are meaningless until the
        # joints are calibrated (e.g. straight after a power cycle).
        if robot.need_calibration():
            print("\nThe robot needs joint auto-calibration before the mat can be calibrated.")
            confirm("Run auto-calibration now? The arm moves. Workspace clear, e-stop within reach?")
            elapsed = calibrate_robot(robot)
            if elapsed is not None:
                log["robot_cal_ran"], log["robot_cal_s"] = 1, round(elapsed, 1)

        print("\n== Workspace (mat) calibration")
        print("Fit the CALIBRATION TIP, not the gripper. Mat taped down, robot base not moved.")
        confirm("Calibration tip fitted and mat taped down?")
        if args.workspace in robot.get_workspace_list():
            confirm(f"Workspace '{args.workspace}' exists and will be replaced.")

        while True:
            attempts += 1
            ratio, markers = calibrate_workspace(robot, args.workspace)
            saved = True
            log["ratio"] = round(ratio, 3)
            if prev is not None:
                log["ratio_change"] = round(ratio - prev, 3)
            for i, (mx, my) in enumerate(markers, start=1):
                log[f"m{i}_x_mm"], log[f"m{i}_y_mm"] = mx, my
            if attempts > 1:
                log["notes"] = f"workspace calibrated in {attempts} attempts."
            print(f"Workspace ratio (width/height): {ratio:.3f}"
                  + (f"  (previous {prev:.3f}, change {ratio - prev:+.3f})" if prev is not None else ""))
            if RATIO_OK[0] <= ratio <= RATIO_OK[1]:
                break
            print(f"WARNING: ratio outside {RATIO_OK[0]}-{RATIO_OK[1]}. Check the marker order "
                  "(1 bottom-left, 2 top-left, 3 top-right, 4 bottom-right in the camera image) "
                  "and that the tip touched each marker centre.")
            if not ask_yes_no("Redo the four marker touches now?"):
                break

        if not RATIO_OK[0] <= ratio <= RATIO_OK[1]:
            log["notes"] = (log.get("notes", "") + " ratio out of range, not redone.").strip()
            print(f"\n'{args.workspace}' was saved with ratio {ratio:.3f}, outside {RATIO_OK[0]}-{RATIO_OK[1]}.")
            print("Do not run trials on it. Rerun this script and redo the marker touches.")
            return

        print("\nDone. The saved observation and place poses were recorded against the old mat position,")
        print("so refit the GRIPPER and run, in order:")
        print("  python3 scripts/runTrials.py --record observation")
        print("  python3 scripts/runTrials.py --record place")
        print("  python3 scripts/diagnose.py --vision")
        print("  python3 scripts/runTrials.py --trials 1 --condition grip_test --shape square --color red --speed 50")
    except KeyboardInterrupt:
        print("\nInterrupted." + ("" if saved else f" '{args.workspace}' was not changed."))
    finally:
        try:
            robot.set_learning_mode(False)
        except Exception:
            pass
        if saved:
            write_log(log, args.notes)
        else:
            print("Nothing logged (no workspace was saved).")
        robot.close_connection()


if __name__ == "__main__":
    main()