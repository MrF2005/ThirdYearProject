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


WRIST_TOL_DEG = 30.0         # 1.5 mm off-axis: 30 deg apart moves a corner 0.8 mm (a 3 deg tip lean costs more)


def _read(robot, tag):
    """(x_mm, y_mm, z_mm, wrist_deg, pose) with the tip's tilt printed."""
    p = robot.get_pose()
    spin = (math.degrees(p.yaw - p.roll) + 180) % 360 - 180     # rotation about vertical, tip down
    tilt = 90.0 - abs(math.degrees(p.pitch))
    print(f"  {tag:7s} x={p.x:.4f} y={p.y:.4f} z={p.z:.4f}  pitch={math.degrees(p.pitch):+.1f} wrist={spin:+.0f} deg"
          + (f"  WARNING: tip {tilt:.0f} deg off vertical" if tilt > 3 else ""))
    return p.x * 1000, p.y * 1000, p.z * 1000, spin, p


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
    # 4 Dec 2026: the point the robot reports sits ~1.5 mm off the wrist's rotation axis
    # (scripts/tip_rotation_test.py), so a corner moves with the wrist angle. The wrist can't turn
    # 180 deg with the tip straight down, so the markers are recorded at about the same wrist angle as
    # marker 1 (within 30 deg, <= 0.8 mm); the tip must point straight down (within 3 deg), which
    # matters more: at M4 the wrist can't match marker 1's angle without leaning the tip.
    robot.set_learning_mode(True)
    ref = None
    try:
        for label in MARKER_LABELS:
            input(f"Move the tip by hand to the centre of {label}, then press Enter... ")
            while True:
                x, y, z, spin, p = _read(robot, "now")
                if 90.0 - abs(math.degrees(p.pitch)) > 3:
                    if input("  Straighten the tip (pointing straight down), then Enter (f = record anyway): ").strip().lower() != "f":
                        continue
                if ref is None:
                    break
                diff = (spin - ref + 180) % 360 - 180
                if abs(diff) <= WRIST_TOL_DEG:
                    if abs(diff) > 8:
                        print(f"  wrist {diff:+.0f} deg from marker 1's: about "
                              f"{2 * 1.5 * math.sin(math.radians(abs(diff) / 2)):.1f} mm off-axis error at this corner (fine)")
                    break
                a = input(f"  wrist {diff:+.0f} deg from marker 1's angle (needs to be within +/-{WRIST_TOL_DEG:.0f}). "
                          f"Turn the wrist about {abs(diff):.0f} deg, tip on the dot, then Enter: if the number "
                          f"grows, turn the other way (f = record anyway): ").strip().lower()
                if a == "f":
                    print("  recorded at a different wrist angle: this corner may be off by up to 3 mm")
                    break
            if ref is None:
                ref = spin
                print(f"  wrist angle {ref:+.0f} deg: keep this at the other three markers (within {WRIST_TOL_DEG:.0f} deg)")
            poses.append(p)
    finally:
        robot.set_learning_mode(False)

    if name in robot.get_workspace_list():
        robot.delete_workspace(name)
    robot.save_workspace_from_robot_poses(name, *poses)
    print(f"Saved workspace '{name}'. Workspaces on robot: {robot.get_workspace_list()}")
    marker_mm = [(round(p.x * 1000, 1), round(p.y * 1000, 1)) for p in poses]
    return robot.get_workspace_ratio(name), marker_mm
