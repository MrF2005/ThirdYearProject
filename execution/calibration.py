"""EXECUTION layer, calibration side: robot auto-calibration and workspace (mat) calibration.

Only auto-calibration moves the arm on its own. Workspace calibration is hand-guided
(learning mode). No detection and no pick decisions live here.
"""
import math
import time

MARKER_LABELS = [
    "marker 1 (BOTTOM-LEFT in the camera image)",
    "marker 2 (TOP-LEFT in the camera image)",
    "marker 3 (TOP-RIGHT in the camera image)",
    "marker 4 (BOTTOM-RIGHT in the camera image)",
]


def calibrate_robot(robot, force=False):
    """Auto-calibrate the joints when needed (or when forced).

    Returns the elapsed seconds if a calibration ran, or None if it was skipped.
    """
    hw = robot.get_hardware_status()
    print(f"Hardware version : {hw.hardware_version}")
    print(f"Calibration need : {hw.calibration_needed}")
    if any(hw.hardware_errors):
        raise SystemExit(f"Motor errors {hw.hardware_errors}. Fix these in Niryo Studio first.")

    needs = robot.need_calibration()
    if not needs and not force:
        print("Robot already calibrated, skipping auto-calibration.")
        return None

    if robot.get_learning_mode():
        robot.set_learning_mode(False)
        time.sleep(0.5)
    if force and not needs:
        # 2 Dec 2026: pyniryo 1.2.5 (TCP) has no request_new_calibration, and calibrate_auto does
        # nothing while the robot reports it is calibrated, so a forced calibration can't be done
        # from here. Carry on with the rest instead of crashing.
        print("Can't force a joint calibration through PyNiryo while the robot reports it is calibrated.")
        print("To force one: Niryo Studio's new-calibration option (close Studio afterwards).")
        print("Skipping the joint calibration and carrying on.")
        return None

    print("Auto-calibrating (the arm moves, about 30-60 s)...")
    t0 = time.time()
    robot.calibrate_auto()
    elapsed = time.time() - t0
    print(f"Robot calibration finished in {elapsed:.0f}s")
    if robot.need_calibration():
        raise SystemExit("Robot still reports it needs calibration.")
    return elapsed


def _read(robot, tag):
    """Read the pose and print it with the tip's pitch and wrist angle (information only)."""
    p = robot.get_pose()
    spin = (math.degrees(p.yaw - p.roll) + 180) % 360 - 180     # rotation about vertical, tip down
    print(f"  {tag:7s} x={p.x:.4f} y={p.y:.4f} z={p.z:.4f}  pitch={math.degrees(p.pitch):+.1f} wrist={spin:+.0f} deg")
    return p


def calibrate_workspace(robot, name):
    """Hand-guided: touch the calibration tip to each of the 4 markers, then save the workspace.

    Replaces any existing workspace with this name (the caller confirms that first).
    Returns (ratio, marker_mm) where marker_mm is a list of 4 (x, y) pairs in mm, robot frame.
    """
    poses = []
    try:
        print(f"Tool: {robot.get_current_tool_id()}")
        print(f"TCP: {robot.get_tcp()}")
    except Exception as e:
        print(f"(TCP state not available: {e})")
    # 7 Dec 2026: removed the 4 Dec "straighten the tip" and "match marker 1's wrist angle" prompts.
    # Each marker is recorded as soon as Enter is pressed; pitch and wrist angle are still printed.
    # 7 Dec 2026: learning mode stays on for the whole marker phase (the arm moves freely and doesn't
    # jolt the mat). It is re-checked before each marker in case something switched it off, and the
    # motors only lock again once the tip is lifted clear, so re-engaging torque can't nudge the mat.
    # On Ctrl+C or an error the finally block still turns it off.
    print("Learning mode ON for all 4 markers: move the arm by hand.")
    robot.set_learning_mode(True)
    try:
        for label in MARKER_LABELS:
            if not robot.get_learning_mode():
                print("  learning mode was off, turning it back on")
                robot.set_learning_mode(True)
            input(f"Move the tip by hand to the centre of {label}, then press Enter... ")
            poses.append(_read(robot, "recorded"))
        input("All 4 recorded. Lift the tip clear of the mat and hold the arm, then press Enter "
              "to turn learning mode off (the motors lock)... ")
    finally:
        robot.set_learning_mode(False)
        print("Learning mode OFF.")

    if name in robot.get_workspace_list():
        robot.delete_workspace(name)
    robot.save_workspace_from_robot_poses(name, *poses)
    print(f"Saved workspace '{name}'. Workspaces on robot: {robot.get_workspace_list()}")
    marker_mm = [(round(p.x * 1000, 1), round(p.y * 1000, 1)) for p in poses]
    return robot.get_workspace_ratio(name), marker_mm
