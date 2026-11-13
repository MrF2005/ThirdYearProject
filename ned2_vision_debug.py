#!/usr/bin/env python3
"""
Vision diagnostic for the Ned2. Never picks anything up.

Usage:
    python ned2_vision_debug.py                 # moves to saved 'observation' pose, then tests
    python ned2_vision_debug.py --no-move       # test from wherever the arm is now
    python ned2_vision_debug.py --workspace test_2

Put ONE Vision Set piece in the middle of the mat first.

Outputs go in ned2_test_output/:
    raw.png        what the camera sees
    markers.png    markers as the library detects them (if available)
    workspace.png  the workspace crop the detection works on (if available)

It also asks the robot to detect each shape/colour combination and prints
what it finds, so you can see whether it finds anything, or finds it wrong.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
    from pyniryo import NiryoRobot, ObjectShape, ObjectColor
except ImportError:
    sys.exit("Run: python -m pip install pyniryo opencv-python")

OUT = Path("ned2_test_output")


def decode(raw):
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def save(name, img):
    if img is not None:
        cv2.imwrite(str(OUT / name), img)
        print(f"  saved {OUT / name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--no-move", action="store_true")
    ap.add_argument("--height-offset", type=float, default=0.0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    robot = NiryoRobot(args.host)
    try:
        try:
            robot.clear_collision_detected()
        except Exception:
            pass
        print(f"Tool: {robot.get_current_tool_id()}")
        print(f"Workspaces: {robot.get_workspace_list()}")
        if args.workspace not in robot.get_workspace_list():
            sys.exit(f"Workspace '{args.workspace}' not found.")

        ratio = None
        try:
            ratio = robot.get_workspace_ratio(args.workspace)
            print(f"Workspace ratio (width/height): {ratio:.3f}  (a square mat should be near 1.0)")
        except Exception as e:
            print(f"Could not read workspace ratio: {e}")

        if not args.no_move:
            poses = json.loads(Path("saved_poses.json").read_text())
            robot.set_arm_max_velocity(40)
            print("Moving to observation pose...")
            robot.move_joints(poses["observation"]["joints"])
            time.sleep(1.0)

        print("\nCamera frame:")
        img = decode(robot.get_img_compressed())
        h, w = img.shape[:2]
        print(f"  {w}x{h}, mean brightness {img.mean():.0f}/255")
        save("raw.png", img)

        try:
            from pyniryo import debug_markers, extract_img_workspace
            res = debug_markers(img, workspace_ratio=ratio or 1.0)
            marked = res[1] if isinstance(res, tuple) else res
            ok = res[0] if isinstance(res, tuple) else None
            print(f"  markers found: {ok}")
            save("markers.png", marked)
            crop = extract_img_workspace(img, workspace_ratio=ratio or 1.0)
            if crop is None:
                print("  workspace crop FAILED: library could not find all 4 markers")
            else:
                save("workspace.png", crop)
        except Exception as e:
            print(f"  (library marker debug unavailable: {e})")

        print("\nRobot detection tests:")
        tests = [("ANY", "ANY")]
        tests += [("ANY", c) for c in ("RED", "GREEN", "BLUE")]
        tests += [(s, "ANY") for s in ("SQUARE", "CIRCLE")]
        for s, c in tests:
            try:
                found, pose, fs, fc = robot.get_target_pose_from_cam(
                    args.workspace, args.height_offset, ObjectShape[s], ObjectColor[c]
                )
                if found:
                    print(f"  {s:<6} {c:<5} -> FOUND {fc} {fs} at "
                          f"({pose.x * 1000:.0f}, {pose.y * 1000:.0f}, {pose.z * 1000:.0f}) mm")
                else:
                    print(f"  {s:<6} {c:<5} -> nothing")
            except Exception as e:
                print(f"  {s:<6} {c:<5} -> error: {e}")
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()