"""Runner: wires the three layers together and logs results.csv.

Fixed target (one object type for every trial):
    python3 scripts/runTrials.py --trials 10 --condition baseline --shape square --color red --speed 50

Interactive scene (-i): set up a scene with several pieces, then type the target before each trial,
e.g. "red square", "blue circle", "green" (any shape), "circle" (any colour) or "any".
Enter repeats the last target, q quits. Works with --perception robot or local.
    python3 scripts/runTrials.py -i --condition scene_5pieces --speed 50
    python3 scripts/runTrials.py -i --condition scene_5pieces --speed 50 --perception local

Second camera (Orbbec Femto Bolt above the mat, added 1 Dec 2026):
    --perception bolt   local detection on the Bolt's frames only (BoltPerception)
    --perception dual   both cameras look; each piece gets an accuracy score per camera and the
                        pick uses the camera with the higher score (DualPerception). Scores, both
                        cameras' estimates and the outcome go to logs/dual/<date>.jsonl.
    python3 scripts/runTrials.py --trials 10 --condition dual_baseline --shape square --color red --speed 50 --perception dual
Options: --bolt-res 3840x2160 (default) or 1920x1080, --bolt-index N (default: found by its 4K mode),
--frames 5 (frames per camera per detection), --min-score 0 (dual: refuse to pick below this score).
"""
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
from perception import Perception, LocalPerception
from task_logic import TaskLogic
from execution import Executor, record_pose, ensure_ready
import trial_log

RESULTS_FILE = Path("results.csv")
UNLIMITED = 10 ** 6
# 4 Dec 2026: the 17 old columns plus pipeline, version, session_id, cal_id, bolt_frame, roll_deg,
# pitch_deg and miss_dir (trial_log.py, shared with TempCode so A/B rows line up)
FIELDS = trial_log.RESULT_FIELDS


COLOURS = ("red", "green", "blue")
SHAPES = ("square", "circle")


def parse_target(text):
    """'blue circle' -> ("circle", ["blue"]); 'red' -> ("any", ["red"]); 'any' -> ("any", ["any"]).

    Word order does not matter and plurals are fine ('squares'). Returns None if a word is not a
    colour or shape, or if it names two colours or two shapes.
    """
    colour, shape = None, None
    for word in text.lower().replace(",", " ").split():
        w = word.rstrip("s") if word.rstrip("s") in SHAPES else word
        if w in COLOURS:
            if colour not in (None, w):
                return None
            colour = w
        elif w in SHAPES:
            if shape not in (None, w):
                return None
            shape = w
        elif w not in ("any", "the", "a"):
            return None
    return (shape or "any", [colour or "any"])


def target_label(shape, colour):
    """('square', 'red') -> 'red square'; ('any', 'green') -> 'green'; ('any', 'any') -> 'any'."""
    return " ".join(w for w in (colour, shape) if w != "any") or "any"


def ask_target(last):
    """Prompt for the next target. Returns (shape, colours, text), or None to quit."""
    hint = f"Enter = {last[2]}, " if last else ""
    while True:
        a = input(f"Target, e.g. 'red square', 'blue circle', 'green', 'any' ({hint}q = quit): ").strip()
        if a.lower() == "q":
            return None
        if not a and last:
            return last
        t = parse_target(a) if a else None
        if t:
            shape, colours = t
            return shape, colours, target_label(shape, colours[0])
        print("  Not understood. Use a colour (red, green, blue) and/or a shape (square, circle), or 'any'.")


def ask_success():
    while True:
        a = input("  Pick successful? [y]es / [n]o / [s]kip: ").strip().lower()
        if a in ("y", "n", "s"):
            return {"y": 1, "n": 0, "s": ""}[a]


def matches(det, shape, colours):
    """Did the detection match what was asked for? ('any' matches everything.)"""
    got_shape = str(det.shape).split(".")[-1].lower()
    got_colour = str(det.color).split(".")[-1].lower()
    return (shape == "any" or got_shape == shape) and (colours[0] == "any" or got_colour == colours[0])


def start_bolt(args):
    from perception.bolt_camera import BoltCamera
    w, h = (int(v) for v in args.bolt_res.lower().split("x"))
    return BoltCamera(index=args.bolt_index, width=w, height=h).start()


def log_dual(perception, row, args):
    """One JSON line per trial with everything the dual perception measured, plus the outcome."""
    from perception.dual_perception import log_trial
    log_trial(perception, row, args.perception, args.frames)


def run(robot, args):
    ensure_ready(robot, args.workspace)
    camera = None
    if args.perception == "local":
        perception = LocalPerception(robot, args.workspace, args.shape, args.color, args.height_offset,
                                     tolerance=args.size_tol)
        print(perception.describe())
    elif args.perception in ("bolt", "dual"):
        camera = start_bolt(args)
        args._bolt_cam = camera                    # its actual frame size goes in results.csv
        if args.perception == "bolt":
            from perception.bolt_perception import BoltPerception
            perception = BoltPerception(robot, args.workspace, camera, args.shape, args.color,
                                        args.height_offset, tolerance=args.size_tol)
        else:
            from perception.dual_perception import DualPerception
            perception = DualPerception(robot, args.workspace, camera, args.shape, args.color,
                                        args.height_offset, tolerance=args.size_tol, frames=args.frames,
                                        min_score=args.min_score)
        print(perception.describe())
    else:
        perception = Perception(robot, args.workspace, args.shape, args.color, args.height_offset)
    try:
        trials(robot, args, perception)
    finally:
        if camera is not None:
            camera.stop()


def trials(robot, args, perception):
    logic = TaskLogic(args.dx, args.dy)
    execution = Executor(robot, args.speed)
    # 4 Dec 2026: calibration id (same hash as the perception engine's), read once for the run
    try:
        cal_id = trial_log.cal_id_for(robot, args.workspace)
    except Exception as e:
        print(f"Could not read the calibration id: {e}")
        cal_id = ""
    print(f"Session {trial_log.SESSION_ID}, {trial_log.PIPELINE} pipeline, {trial_log.version()}, calibration id {cal_id}")
    bolt_cam = getattr(args, "_bolt_cam", None)

    trial_log.prepare_results(RESULTS_FILE)
    new_file = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        target = None
        i = 0
        while i < args.trials:
            i += 1
            total = "" if args.interactive and args.trials == UNLIMITED else f"/{args.trials}"
            print(f"\n--- Trial {i}{total} ({args.condition}) ---")
            if args.interactive:
                target = ask_target(target)
                if target is None:
                    break
                shape, colours = target[0], target[1]
                perception.set_target(shape, colours)
            else:
                if input("Place one object in the workspace, then Enter (q to quit): ").strip().lower() == "q":
                    break
                shape, colours = args.shape, args.color
            row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                   "condition": args.condition, "workspace": args.workspace, "trial": i,
                   "shape_filter": shape, "color_filter": "+".join(colours),
                   "found": 0, "success": "", "notes": ""}
            t_start = time.time()
            det = plan = None
            if hasattr(perception, "last_report"):
                perception.last_report = None
            try:
                execution.go_to_observation()          # execution
                det = perception.detect()              # perception
                row["detect_s"] = det.detect_s
                row["found"] = int(det.found)
                plan = logic.decide(det)               # task logic
                if plan is None:
                    print("  No object detected." + (f" ({det.note})" if det.note else ""))
                    row["success"], row["notes"] = 0, ("not detected " + det.note).strip()
                else:
                    row.update(found_shape=det.shape, found_color=det.color,
                               est_x_mm=round(det.x * 1000, 1), est_y_mm=round(det.y * 1000, 1),
                               est_z_mm=round(det.z * 1000, 1), est_yaw_deg=round(det.yaw * 57.29578, 1),
                               notes=(f"[{args.perception}] " + plan.note + (" | " + det.note if det.note else "")).strip())
                    print(f"  Detected {det.color} {det.shape} at "
                          f"({row['est_x_mm']}, {row['est_y_mm']}, {row['est_z_mm']}) mm")
                    if args.interactive and not matches(det, shape, colours):
                        print(f"  WARNING: asked for {colours[0]} {shape}, detected {det.color} {det.shape}")
                        row["notes"] += " | WRONG PIECE"
                    execution.pick_and_place(plan)     # execution
                    execution.go_to_observation()
                    row["success"] = ask_success()
                    if row["success"] == 0:
                        row["miss_dir"] = trial_log.ask_miss_dir()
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
                if cal_id:
                    row["notes"] = (row["notes"] + f" | cal {cal_id}").strip(" |")
                frame = f"{bolt_cam.width}x{bolt_cam.height}" if bolt_cam is not None else ""
                row.update(trial_log.extras(cal_id, frame, plan=plan, det=det if det is not None and det.found else None))
                writer.writerow({k: v for k, v in row.items() if k in FIELDS})
                f.flush()
                log_dual(perception, row, args)
    rows = [r for r in csv.DictReader(RESULTS_FILE.open())
            if r["condition"] == args.condition and r["success"] != ""]
    if rows:
        ok = sum(int(r["success"]) for r in rows)
        print(f"Condition '{args.condition}': {ok}/{len(rows)} successful ({100*ok/len(rows):.0f}%)")
        if args.interactive:   # also per target, across every run of this condition
            by_target = {}
            for r in rows:
                by_target.setdefault(target_label(r["shape_filter"], r["color_filter"]), []).append(int(r["success"]))
            for t, v in sorted(by_target.items()):
                print(f"  {t:14s} {sum(v)}/{len(v)}")


def main():
    ap = argparse.ArgumentParser(description="Ned2 layered pick-and-place trials")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--record", choices=["observation", "place"])
    ap.add_argument("-i", "--interactive", action="store_true",
                    help="scene mode: type the target ('red square', 'blue circle', ...) before each trial")
    ap.add_argument("--trials", type=int, help="number of trials (default 10; unlimited with -i, q to stop)")
    ap.add_argument("--condition", help="label in results.csv (default 'baseline', or 'scene' with -i)")
    # 4 Dec 2026: the piece is required for fixed-target runs (was --shape any --color any), so a
    # forgotten argument fails instead of silently accepting any piece. Pass 'any' to mean any.
    ap.add_argument("--shape", default=None, choices=["any", "square", "circle"])
    ap.add_argument("--color", nargs="+", default=None, choices=["any", "red", "green", "blue"])
    ap.add_argument("--height-offset", type=float, default=-0.0055)
    ap.add_argument("--speed", type=int, default=50, help="percent of the arm's top speed (default 50, as in every comparison run)")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0, help="pick offset y, mm (0 since the 1 Dec hand recalibration)")
    ap.add_argument("--perception", choices=["robot", "local", "bolt", "dual"], default="robot",
                    help="robot: Niryo onboard detection; local: detection on this Mac with the size filter; "
                         "bolt: local detection on the Femto Bolt; dual: both cameras, pick with the higher "
                         "accuracy score")
    ap.add_argument("--size-tol", type=float, default=0.20, help="local/bolt/dual: +/- fraction on piece size")
    ap.add_argument("--bolt-res", default="3840x2160", help="bolt/dual: Bolt capture resolution")
    ap.add_argument("--bolt-index", type=int, help="bolt/dual: camera index (default: found by its 4K mode)")
    ap.add_argument("--frames", type=int, default=5, help="dual: frames per camera for each detection")
    ap.add_argument("--min-score", type=float, default=0.0, help="dual: do not pick below this accuracy score")
    args = ap.parse_args()
    if args.trials is None:
        args.trials = UNLIMITED if args.interactive else 10
    if args.condition is None:
        args.condition = "scene" if args.interactive else "baseline"
    if args.interactive:
        if args.shape is not None or args.color is not None:
            print("Note: --shape/--color are ignored with -i; you type the target before each trial.")
    elif not args.record and (args.shape is None or args.color is None):
        ap.error("give the piece with --shape (square, circle or any) and --color (red, green, blue or any), "
                 "or use -i to type the target each trial")
    args.shape = args.shape or "any"
    args.color = args.color or ["any"]
    robot = connect(args.host)
    try:
        record_pose(robot, args.record) if args.record else run(robot, args)
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()