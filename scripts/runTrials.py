"""Runner: wires the three layers together and logs results.csv."""
import argparse
import csv
import time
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
from perception import Perception
from task_logic import TaskLogic
from execution import Executor, record_pose, ensure_ready

RESULTS_FILE = Path("results.csv")
FIELDS = ["timestamp", "condition", "workspace", "trial", "shape_filter", "color_filter",
          "found", "found_shape", "found_color", "est_x_mm", "est_y_mm", "est_z_mm",
          "est_yaw_deg", "detect_s", "total_s", "success", "notes"]


def ask_success():
    while True:
        a = input("  Pick successful? [y]es / [n]o / [s]kip: ").strip().lower()
        if a in ("y", "n", "s"):
            return {"y": 1, "n": 0, "s": ""}[a]


def run(robot, args):
    ensure_ready(robot, args.workspace)
    perception = Perception(robot, args.workspace, args.shape, args.color, args.height_offset)
    logic = TaskLogic(args.dx, args.dy)
    execution = Executor(robot, args.speed)

    new_file = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i in range(1, args.trials + 1):
            print(f"\n--- Trial {i}/{args.trials} ({args.condition}) ---")
            if input("Place one object in the workspace, then Enter (q to quit): ").strip().lower() == "q":
                break
            row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                   "condition": args.condition, "workspace": args.workspace, "trial": i,
                   "shape_filter": args.shape, "color_filter": "+".join(args.color),
                   "found": 0, "success": "", "notes": ""}
            t_start = time.time()
            try:
                execution.go_to_observation()          # execution
                det = perception.detect()              # perception
                row["detect_s"] = det.detect_s
                row["found"] = int(det.found)
                plan = logic.decide(det)               # task logic
                if plan is None:
                    print("  No object detected.")
                    row["success"], row["notes"] = 0, "not detected"
                else:
                    row.update(found_shape=det.shape, found_color=det.color,
                               est_x_mm=round(det.x * 1000, 1), est_y_mm=round(det.y * 1000, 1),
                               est_z_mm=round(det.z * 1000, 1), est_yaw_deg=round(det.yaw * 57.29578, 1),
                               notes=plan.note)
                    print(f"  Detected {det.color} {det.shape} at "
                          f"({row['est_x_mm']}, {row['est_y_mm']}, {row['est_z_mm']}) mm")
                    execution.pick_and_place(plan)     # execution
                    execution.go_to_observation()
                    row["success"] = ask_success()
            except KeyboardInterrupt:
                print("\nInterrupted.")
                break
            except Exception as e:
                print(f"  ERROR: {e}")
                row["notes"], row["success"] = f"error: {e}", 0
            finally:
                row["total_s"] = round(time.time() - t_start, 2)
                note = input("  Optional note (Enter to skip): ").strip()
                if note:
                    row["notes"] = (row["notes"] + " " + note).strip()
                writer.writerow(row)
                f.flush()
    rows = [r for r in csv.DictReader(RESULTS_FILE.open())
            if r["condition"] == args.condition and r["success"] != ""]
    if rows:
        ok = sum(int(r["success"]) for r in rows)
        print(f"Condition '{args.condition}': {ok}/{len(rows)} successful ({100*ok/len(rows):.0f}%)")


def main():
    ap = argparse.ArgumentParser(description="Ned2 layered pick-and-place trials")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--record", choices=["observation", "place"])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--condition", default="baseline")
    ap.add_argument("--shape", default="any", choices=["any", "square", "circle"])
    ap.add_argument("--color", nargs="+", default=["any"], choices=["any", "red", "green", "blue"])
    ap.add_argument("--height-offset", type=float, default=-0.006)
    ap.add_argument("--speed", type=int, default=100)
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=-7.5)
    args = ap.parse_args()
    robot = connect(args.host)
    try:
        record_pose(robot, args.record) if args.record else run(robot, args)
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()