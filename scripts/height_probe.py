#!/usr/bin/env python3
"""
Grasp height probe (8 Dec 2026): measure the right gripper height at several spots on the mat.

Why: picks used "workspace plane + --height-offset -5.5 mm", a constant tuned on 6 Nov for the old mat
position. After the mat moved onto the raised stand (7 Dec) and the near markers were recorded with some
tip lean, a 10 mm piece was gripped too high/low and slipped. Nothing in that formula knows where the
fingers really close relative to the real mat, so this script measures it with a real piece.

At each spot the arm moves above the mat (motors on, gripper open). You put a piece under the fingers,
jog the gripper down a millimetre at a time until it sits where a good grasp would be (fingertips just
clear of the mat, the whole piece between the pads), close the gripper on the piece to check, optionally
lift it to prove it holds, then record. The recorded value is

    grasp_mm = gripper pose z  -  calibrated workspace plane z at that spot (height offset 0)

which task_logic/planner.py then uses for every pick (a plane through 3+ points, so the whole mat is
covered): grasp z = plane + grasp_mm. Giving --height-offset explicitly (e.g. 0.02 for a hover test)
overrides the points for that run.

    python3 scripts/height_probe.py                        # centre, m1-m4, piece 10 mm
    python3 scripts/height_probe.py --points centre m3     # just two spots
    python3 scripts/height_probe.py --grid 3               # 3 x 3 grid instead
    python3 scripts/height_probe.py --show                 # print the saved points, no robot

Saved to configs/pick_height.json (local, not in git). Redo it after every workspace recalibration or
mat move. The gripper is closed on a real piece rather than to a set percentage: PyNiryo has no
position command for the Ned2 gripper, and closing on the piece gives exactly the real grip width.

Keys at each spot (type then Enter):
    Enter         down 1 mm             d 3 / u 2     down 3 mm / up 2 mm (any number, e.g. d 0.5)
    g             go to the current pick height (plane + --height-offset) as a starting point
    c / o         close the gripper on the piece / open it
    l             lift 15 mm with the gripper closed (check the piece holds), then back down
    r             record this height             s   skip this spot          q   save and quit
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from task_logic.planner import HEIGHT_FILE, fit_grasp, load_height  # noqa: E402

# mat-relative spots, inset from the markers like the trial positions ("about 4-5 cm in")
SPOTS = {"centre": (0.5, 0.5), "m1": (0.2, 0.2), "m2": (0.8, 0.2), "m3": (0.8, 0.8), "m4": (0.2, 0.8)}
HOVER_M = 0.04          # height above the plane for moves between spots
FLOOR_MM = -25.0        # never jog the pose more than this far below the calibrated plane
STEP_MAX_MM = 10.0


def pose_at(p, z):
    from pyniryo import PoseObject
    return PoseObject(p.x, p.y, z, p.roll, p.pitch, p.yaw)


def grid_spots(n, margin=0.2):
    vals = [margin + (1 - 2 * margin) * i / (n - 1) for i in range(n)]
    out = {}
    for j, v in enumerate(vals):
        for i, u in enumerate(vals if j % 2 == 0 else vals[::-1]):
            out[f"g{j}{i if j % 2 == 0 else n - 1 - i}"] = (u, v)
    return out


def show(path=None):
    path = path or HEIGHT_FILE
    h = load_height(path)
    if not h["points"]:
        print(f"No grasp points saved in {path}.")
        return
    print(f"{path}: piece {h.get('piece_height_mm')} mm, measured {h.get('measured', '?')}, cal {h.get('cal_id', '?')}")
    for p_ in h["points"]:
        print(f"  x {p_['x']:6.1f}  y {p_['y']:6.1f}  grasp {p_['grasp_mm']:+6.1f} mm")
    fn, text = fit_grasp(h["points"])
    print(f"Planner uses: {text}")
    gs = [p_["grasp_mm"] for p_ in h["points"]]
    print(f"Spread across the mat: {max(gs) - min(gs):.1f} mm (over ~3 mm points to a tilted calibration)")


class Probe:
    def __init__(self, robot, args):
        self.robot, self.args = robot, args
        self.closed = False

    def plane(self, u, v):
        return self.robot.get_target_pose_from_rel(self.args.workspace, 0.0, u, v, 0.0)

    def move_z(self, base, z):
        self.robot.move_pose(pose_at(base, z))

    def spot(self, name, u, v):
        a = self.args
        base = self.plane(u, v)
        print(f"\n== {name}: robot x {base.x * 1000:.1f}, y {base.y * 1000:.1f} mm, plane z {base.z * 1000:.1f} mm")
        if self.closed:
            self.robot.release_with_tool()
            self.closed = False
        cur = self.robot.get_pose()
        self.robot.move_pose(pose_at(cur, max(cur.z, base.z + HOVER_M)))
        self.move_z(base, base.z + HOVER_M)
        input(f"  Put a {a.piece_height:g} mm piece centred under the open gripper, then press Enter... ")
        off_mm = HOVER_M * 1000.0
        result = None
        while True:
            cmd = input(f"  [{off_mm:+.1f} mm vs plane{', CLOSED' if self.closed else ''}] "
                        "Enter=down 1, d/u N, g, c, o, l, r, s, q: ").strip().lower()
            step = None
            if cmd == "":
                step = -1.0
            elif cmd[0] in "du" and len(cmd) > 1:
                try:
                    step = float(cmd[1:]) * (-1 if cmd[0] == "d" else 1)
                except ValueError:
                    print("  Not a number.")
                    continue
                if abs(step) > STEP_MAX_MM:
                    print(f"  Steps are limited to {STEP_MAX_MM:g} mm.")
                    continue
            elif cmd == "g":
                step = a.height_offset * 1000.0 - off_mm
            elif cmd == "c":
                self.robot.grasp_with_tool()
                self.closed = True
                print("  Closed. Look from the side: pads level with the piece, fingertips clear of the mat?")
                continue
            elif cmd == "o":
                self.robot.release_with_tool()
                self.closed = False
                continue
            elif cmd == "l":
                if not self.closed:
                    print("  Close the gripper on the piece first (c).")
                    continue
                self.move_z(base, base.z + (off_mm + 15.0) / 1000.0)
                held = input("  Lifted 15 mm. Is the piece held straight, not tilted or slipping? [y/n]: ").strip().lower()
                self.move_z(base, base.z + off_mm / 1000.0)
                print("  Back down." + ("" if held == "y" else " Adjust the height and try again."))
                continue
            elif cmd == "r":
                pose = self.robot.get_pose()
                result = {"name": name, "x": round(pose.x * 1000, 1), "y": round(pose.y * 1000, 1),
                          "grasp_mm": round((pose.z - base.z) * 1000, 2), "plane_z_mm": round(base.z * 1000, 1),
                          "pose_z_mm": round(pose.z * 1000, 1), "closed_when_recorded": self.closed}
                print(f"  Recorded {name}: grasp {result['grasp_mm']:+.1f} mm vs plane "
                      f"(the old constant was {a.height_offset * 1000:+.1f})")
                break
            elif cmd in ("s", "q"):
                break
            else:
                print("  Unknown key.")
                continue
            if step is not None:
                new = off_mm + step
                if new < FLOOR_MM:
                    print(f"  Refused: that would be {new:.1f} mm below the plane (limit {FLOOR_MM:g}).")
                    continue
                if self.closed and step < 0:
                    print("  Open the gripper (o) before going down further.")
                    continue
                self.move_z(base, base.z + new / 1000.0)
                off_mm = new
        if self.closed:
            self.robot.release_with_tool()
            self.closed = False
        self.move_z(base, base.z + HOVER_M)
        return result, cmd == "q"


def save(points, args, cal_id):
    data = {"about": "Measured grasp heights (scripts/height_probe.py). grasp_mm = gripper pose z for a good grasp "
                     "minus the calibrated workspace plane z at that spot. Used by task_logic/planner.py; "
                     "redo after a workspace recalibration or mat move.",
            "workspace": args.workspace, "cal_id": cal_id, "piece_height_mm": args.piece_height,
            "measured": datetime.now().isoformat(timespec="seconds"), "points": points}
    HEIGHT_FILE.parent.mkdir(parents=True, exist_ok=True)
    HEIGHT_FILE.write_text(json.dumps(data, indent=2))
    print(f"\nSaved {len(points)} point(s) to {HEIGHT_FILE}.")
    show()


def main():
    ap = argparse.ArgumentParser(description="Measure the right gripper height on a real piece at spots on the mat")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--points", nargs="+", default=list(SPOTS), choices=list(SPOTS), help="spots to measure")
    ap.add_argument("--grid", type=int, default=0, help="measure an N x N grid instead of --points")
    ap.add_argument("--piece-height", type=float, default=10.0, help="height of the piece used (mm)")
    ap.add_argument("--height-offset", type=float, default=-0.0055, help="current pick height, for 'g' (m)")
    ap.add_argument("--speed", type=int, default=30)
    ap.add_argument("--append", action="store_true", help="add to the saved points instead of replacing them")
    ap.add_argument("--show", action="store_true", help="print the saved points and exit (no robot)")
    args = ap.parse_args()
    if args.show:
        show()
        return
    spots = grid_spots(args.grid) if args.grid >= 2 else {k: SPOTS[k] for k in args.points}
    print(f"{len(spots)} spot(s): {', '.join(spots)}. The arm moves on motors at {args.speed} %; you jog it down.")
    if input("Mat clear apart from the piece, Bolt tripod out of the way, e-stop in reach? Type 'yes': ").strip().lower() != "yes":
        sys.exit("Stopped. Nothing moved.")

    import trial_log
    from execution import ensure_ready
    from execution.connection import connect

    robot = connect(args.host)
    points = load_height()["points"] if args.append else []
    try:
        ensure_ready(robot, args.workspace)
        robot.set_arm_max_velocity(args.speed)
        cal_id = trial_log.cal_id_for(robot, args.workspace)
        print(f"Workspace {args.workspace}, calibration id {cal_id}")
        probe = Probe(robot, args)
        robot.release_with_tool()
        for name, (u, v) in spots.items():
            res, quit_ = probe.spot(name, u, v)
            if res:
                points.append(res)
            if quit_:
                break
        if points:
            save(points, args, cal_id)
        else:
            print("Nothing recorded; the saved file is unchanged.")
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()
