#!/usr/bin/env python3
"""
Ned2 smoke test for scc-robot.

Setup:
    pip install pyniryo opencv-python

Usage:
    python ned2_smoke_test.py                 # read-only checks (safe, nothing moves)
    python ned2_smoke_test.py --calibrate     # also run auto calibration if needed
    python ned2_smoke_test.py --move          # also do one tiny wrist joint wiggle
    python ned2_smoke_test.py --host 10.10.10.10   # use an IP instead of hostname

Stages 1-5 are read-only. Only --calibrate and --move make the arm move.
Keep a hand near the e-stop / clear the workspace before using those flags.
"""

import argparse
import socket
import sys
import time
from pathlib import Path

try:
    from pyniryo import NiryoRobot
except ImportError:
    sys.exit("pyniryo not installed. Run: pip install pyniryo opencv-python")

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def decode_frame(raw):
    """Decode the compressed JPEG from get_img_compressed().

    pyniryo's own uncompress_image() breaks on NumPy 2, so decode directly.
    """
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

DEFAULT_HOST = "scc-robot"
ROBOT_PORT = 40001  # Ned2 TCP server used by PyNiryo
OUT_DIR = Path("ned2_test_output")


def stage(n, title):
    print(f"\n[{n}] {title}")
    print("-" * (len(title) + 5))


def ok(msg):
    print(f"  OK   {msg}")


def warn(msg):
    print(f"  WARN {msg}")


def fail(msg):
    print(f"  FAIL {msg}")


def check_network(host):
    stage(1, "Network")
    try:
        ip = socket.gethostbyname(host)
        ok(f"{host} resolves to {ip}")
    except socket.gaierror:
        fail(f"Cannot resolve '{host}'. Try --host <ip>, or check you are on the same network.")
        return None
    try:
        with socket.create_connection((ip, ROBOT_PORT), timeout=5):
            ok(f"TCP port {ROBOT_PORT} reachable")
    except OSError as e:
        fail(f"Port {ROBOT_PORT} not reachable: {e}")
        return None
    return ip


def check_status(robot):
    stage(2, "Hardware status")
    hw = robot.get_hardware_status()
    print(f"  Hardware version : {hw.hardware_version}")
    print(f"  Connection up    : {hw.connection_up}")
    print(f"  Pi temperature   : {hw.rpi_temperature}")
    print(f"  Calibration need : {hw.calibration_needed}")
    shown = {"hardware_version", "connection_up", "rpi_temperature", "calibration_needed"}
    for name in sorted(dir(hw)):
        if name.startswith("_") or name in shown:
            continue
        try:
            val = getattr(hw, name)
        except Exception:
            continue
        if callable(val):
            continue
        print(f"  {name:<17}: {val}")
    if getattr(hw, "error_message", ""):
        warn(f"Error message: {hw.error_message}")
    errs = getattr(hw, "hardware_errors", None)
    if errs and any(errs):
        warn(f"Motor errors: {errs}")
    else:
        ok("No motor errors reported")
    try:
        print(f"  Learning mode    : {robot.get_learning_mode()}")
        print(f"  Current tool id  : {robot.get_current_tool_id()}")
    except Exception as e:
        warn(f"Could not read learning mode / tool: {e}")
    return hw


def maybe_calibrate(robot, allow):
    stage(3, "Calibration")
    if robot.need_calibration():
        if allow:
            print("  Calibrating (arm will move)...")
            robot.calibrate_auto()
            ok("Calibration complete")
        else:
            warn("Robot needs calibration. Re-run with --calibrate.")
            return False
    else:
        ok("Already calibrated")
    return True


def read_pose(robot):
    stage(4, "Pose and joints (read-only)")
    joints = robot.get_joints()
    pose = robot.get_pose()
    print(f"  Joints (rad): {[round(j, 3) for j in joints]}")
    print(f"  Pose        : {pose}")
    ok("Read pose and joints")
    return joints


def test_camera(robot):
    stage(5, "Camera (read-only)")
    OUT_DIR.mkdir(exist_ok=True)
    try:
        t0 = time.time()
        raw = robot.get_img_compressed()
        img = decode_frame(raw)
        if img is None:
            raise RuntimeError("frame could not be decoded")
        dt = time.time() - t0
        h, w = img.shape[:2]
        ok(f"Got frame {w}x{h} in {dt:.2f}s")
        if cv2 is not None:
            path = OUT_DIR / "frame.png"
            cv2.imwrite(str(path), img)
            ok(f"Saved {path}")
        else:
            warn("opencv not installed, frame not saved")
        try:
            mtx, dist = robot.get_camera_intrinsics()
            print(f"  Intrinsics fx={mtx[0][0]:.1f} fy={mtx[1][1]:.1f}")
        except Exception as e:
            warn(f"Could not read intrinsics: {e}")
    except Exception as e:
        fail(f"Camera failed: {e}")
        print("  Check the Vision Set is plugged in and Niryo Studio shows a stream.")

    try:
        spaces = robot.get_workspace_list()
        print(f"  Saved workspaces: {spaces if spaces else 'none'}")
    except Exception as e:
        warn(f"Could not list workspaces: {e}")


def test_move(robot, joints):
    stage(6, "Tiny wrist move (arm moves)")
    # Rotate the last joint by about 6 degrees and back.
    target = list(joints)
    target[5] += 0.1
    robot.set_arm_max_velocity(30)  # percent, keep it slow
    print("  Moving joint 6 +0.1 rad...")
    robot.move_joints(target)
    time.sleep(0.5)
    print("  Returning...")
    robot.move_joints(joints)
    ok("Move and return complete")


def main():
    ap = argparse.ArgumentParser(description="Ned2 smoke test")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--calibrate", action="store_true", help="auto-calibrate if needed")
    ap.add_argument("--move", action="store_true", help="do a tiny wrist move")
    args = ap.parse_args()

    ip = check_network(args.host)
    if ip is None:
        sys.exit(1)

    robot = NiryoRobot(ip)
    try:
        check_status(robot)
        calibrated = maybe_calibrate(robot, args.calibrate)
        joints = read_pose(robot)
        test_camera(robot)
        if args.move:
            if calibrated:
                test_move(robot, joints)
            else:
                warn("Skipping move: robot not calibrated")
        print("\nDone.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()