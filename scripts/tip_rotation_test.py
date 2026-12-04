#!/usr/bin/env python3
"""
Does the recorded tip position move when the wrist turns? (4 Dec 2026)

Hand-guided, nothing moves on its own. Hold the calibration tip on ONE marker's centre dot, record,
turn the wrist (joint 6) by about 90 degrees with the tip still on the dot, record, and so on.
If the recorded x/y wander by more than ~1 mm while the tip never left the dot, the point the robot
reports is not on the wrist's rotation axis (an off-centre tip or tool centre point), which shifts
workspace corners and picks by an amount that depends on the wrist angle.

    python3 scripts/tip_rotation_test.py            # engine or robot_server may be running
"""
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from execution.connection import connect


def main():
    host = sys.argv[1] if len(sys.argv) > 1 else "10.30.18.12"
    robot = connect(host)
    pts = []
    try:
        try:
            print(f"Tool: {robot.get_current_tool_id()}   TCP: {robot.get_tcp()}")
        except Exception as e:
            print(f"(TCP state not available: {e})")
        robot.set_learning_mode(True)
        print("Calibration tip fitted. Put the tip on one marker's centre dot (marker 1 is fine).")
        print("Record, then turn the wrist about 90 degrees keeping the tip on the dot, record again.")
        print("Do 4 or 5 wrist angles. Enter = record, q = finish.")
        while True:
            if input(f"  [{len(pts) + 1}] Enter to record, q to finish: ").strip().lower() == "q":
                break
            p = robot.get_pose()
            spin = (math.degrees(p.yaw - p.roll) + 180) % 360 - 180      # rotation about vertical (tip down)
            pts.append((p.x * 1000, p.y * 1000, p.z * 1000, spin, math.degrees(p.pitch)))
            print(f"      x {pts[-1][0]:7.2f}  y {pts[-1][1]:7.2f}  z {pts[-1][2]:6.2f} mm   "
                  f"wrist {spin:+6.1f} deg  pitch {pts[-1][4]:+5.1f}")
    finally:
        try:
            robot.set_learning_mode(False)
        finally:
            robot.close_connection()
    if len(pts) < 2:
        return
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = max(math.hypot(x - cx, y - cy) for x, y in zip(xs, ys))
    print(f"\nWrist angles covered: {min(p[3] for p in pts):+.0f} to {max(p[3] for p in pts):+.0f} deg")
    print(f"x/y spread: {max(xs) - min(xs):.2f} x {max(ys) - min(ys):.2f} mm, furthest from the mean {spread:.2f} mm;"
          f" z spread {max(zs) - min(zs):.2f} mm")
    if spread > 1.0:
        print(f"-> The reported point moves with the wrist: it sits about {spread:.1f} mm off the rotation axis "
              "(if the points lie on a circle). This shifts corners and picks with the wrist angle.")
    else:
        print("-> The reported point stays put when the wrist turns: tip rotation is not the problem.")


if __name__ == "__main__":
    main()
