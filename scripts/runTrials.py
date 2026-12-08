"""Runner: wires the three layers together and logs results.csv.

Perception engine (1 Dec 2026): detection runs in scripts/perception_engine.py, which must be running
(start_ned2.sh starts it). This script only asks it for a detection, then does task logic and
execution as before. Same flags, same results.csv columns. New:
    --wrist-frames tcp|ros  where wrist frames for detection come from (default tcp, as before)
    --recovery clahe+retinex  lighting recovery on the workspace crop (grayworld, retinex, clahe, gammaN)
    --no-repair             do not retry pieces the strict colour mask cut up
    --bolt-dx/--bolt-dy     pick offset for Bolt positions (default: configs/pick_offsets.json)
Every row's notes end with the calibration id and engine version ('cal ab12cd, engine-1'), and every
trial's full report (both cameras' estimates, scores, robot positions) goes to logs/engine/<date>.jsonl.

Fixed target (one object type for every trial):
    python3 scripts/runTrials.py --trials 10 --condition baseline --shape square --color red --speed 50

Interactive scene (-i): set up a scene with several pieces, then type the target before each trial,
e.g. "red square", "blue circle", "green" (any shape), "circle" (any colour) or "any".
Enter repeats the last target, q quits. Works with every --perception mode.
    python3 scripts/runTrials.py -i --condition scene_5pieces --speed 50
    python3 scripts/runTrials.py -i --condition scene_5pieces --speed 50 --perception local

Second camera (Orbbec Femto Bolt above the mat, added 1 Dec 2026):
    --perception bolt   local detection on the Bolt's frames only
    --perception dual   both cameras look; each piece gets an accuracy score per camera and the
                        pick uses the camera with the higher score. Scores, both cameras'
                        estimates and the outcome go to logs/engine/<date>.jsonl.
    python3 scripts/runTrials.py --trials 10 --condition dual_baseline --shape square --color red --speed 50 --perception dual
Options: --frames N (frames per camera per detection; default 5 for dual, 1 for local/bolt, as before),
--min-score 0 (dual: refuse to pick below this score). The Bolt's resolution is set on the engine.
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

from execution.connection import connect, connect_engine
from perception_engine import pipeline
from perception_engine.client import EnginePerception, log_trial, run_tag
from task_logic import TaskLogic
from execution import Executor, record_pose, ensure_ready
import trial_log

RESULTS_FILE = Path("results.csv")
UNLIMITED = 10 ** 6
# 4 Dec 2026: the 17 old columns plus pipeline, version, session_id, cal_id, bolt_frame, roll_deg,
# pitch_deg and miss_dir (trial_log.py, shared with ThirdYearProject so A/B rows line up)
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


def make_logic(args):
    logic = TaskLogic(args.dx, args.dy, height_offset_m=args.height_offset,
                  measured_height=not args.height_offset_given)
    if args.bolt_dx is not None or args.bolt_dy is not None:
        bx, by = logic.offset_for("bolt")
        logic.offsets["bolt"] = (bx if args.bolt_dx is None else args.bolt_dx, by if args.bolt_dy is None else args.bolt_dy)
        logic.correction = None                 # an explicit offset wins over the measured correction
    return logic


def run(robot, args):
    ensure_ready(robot, args.workspace)
    perception = EnginePerception(robot, args.perception, args.workspace, args.shape, args.color,
                                  args.height_offset, tolerance=args.size_tol, frames=args.frames,
                                  min_score=args.min_score, wrist_frames=args.wrist_frames,
                                  recovery=pipeline.parse_recovery(args.recovery, args.recovery_on),
                                  repair=not args.no_repair, xy_model=args.xy_map)
    print(perception.describe())
    trials(robot, args, perception)


def trials(robot, args, perception):
    logic = make_logic(args)
    trial_log.light_settings(args)          # 7 Dec 2026: lights_on / blinds_open for the run
    print(logic.describe())
    execution = Executor(robot, args.speed)
    print(f"Session {trial_log.SESSION_ID}, {trial_log.PIPELINE} pipeline, {trial_log.version()}")
    trial_log.log_event("run_start", {"script": "runTrials.py", "args": vars(args), "version": trial_log.version(),
                                     "pick_offsets_mm": logic.offsets, "pick_height": logic.describe_height(), "engine_describe": perception.describe()})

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
            attempted = False
            det = plan = None
            perception.last_report = None
            try:
                execution.go_to_observation()          # execution
                det = perception.detect()              # perception
                row["detect_s"] = det.detect_s
                row["found"] = int(det.found)
                # 4 Dec 2026: never pick with a Bolt that dropped to 1080p (2 Dec: 18 trials did)
                problem = trial_log.bolt_size_problem(perception.last_report) if args.require_4k else ""
                if problem:
                    print("  STOPPED: " + problem)
                    raise RuntimeError("Bolt not at 4K")
                plan = logic.decide(det)               # task logic
                row["_offset"] = logic.last_offset
                row["_offsets"] = {c: list(v) for c, v in logic.offsets.items()}
                if hasattr(perception, "report_plan"):
                    perception.report_plan(plan, logic.last_offset)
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
                    print(f"  Grasp at ({plan.x * 1000:.1f}, {plan.y * 1000:.1f}, {plan.z * 1000:.1f}) mm")
                    if args.interactive and not matches(det, shape, colours):
                        print(f"  WARNING: asked for {colours[0]} {shape}, detected {det.color} {det.shape}")
                        row["notes"] += " | WRONG PIECE"
                    attempted = True
                    execution.pick_and_place(plan)     # execution
                    execution.go_to_observation()
                    row["success"] = ask_success()
                    if row["success"] == 0:
                        row["miss_dir"] = trial_log.ask_miss_dir()
            except KeyboardInterrupt:
                print("\nInterrupted.")
                break
            except Exception as e:
                # 2 Dec 2026: an error before the pick started is excluded, not a failed pick
                print(f"  ERROR: {e}" + ("" if attempted else "  (no pick attempted: logged as excluded)"))
                row["notes"] = f"error: {e}" + ("" if attempted else " (excluded: no pick attempted)")
                row["success"] = 0 if attempted else ""
            finally:
                row["total_s"] = round(time.time() - t_start, 2)
                note = input("  Optional note (Enter to skip): ").strip()
                if note:
                    row["notes"] = (row["notes"] + " " + note).strip()
                row["notes"] = (row["notes"] + run_tag(perception)).strip(" |")
                cal_id, bolt_frame = trial_log.engine_info(perception)
                row.update(trial_log.extras(cal_id, bolt_frame, plan=plan, det=det if det is not None and det.found else None))
                row.update(trial_log.light_columns(perception))      # 7 Dec 2026: lighting columns
                writer.writerow({k: v for k, v in row.items() if k in FIELDS})
                f.flush()
                log_trial(perception, row, args.perception, args.frames)
                if hasattr(perception, "report_outcome"):
                    perception.report_outcome(row["success"], row["notes"])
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
    ap.add_argument("--height-offset", type=float, default=None,
                    help="metres. Given explicitly (e.g. 0.02 for a hover test) it wins over configs/pick_height.json; default -0.0055 when no grasp points are measured")
    ap.add_argument("--speed", type=int, default=50, help="percent of the arm's top speed (default 50, as in every comparison run)")
    ap.add_argument("--dx", type=float, default=None, help="wrist pick offset x, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--dy", type=float, default=None, help="wrist pick offset y, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--bolt-dx", type=float, default=None, help="Bolt pick offset x, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--bolt-dy", type=float, default=None, help="Bolt pick offset y, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--perception", choices=["robot", "local", "bolt", "dual"], default="robot",
                    help="robot: Niryo onboard detection; local: detection on this Mac with the size filter; "
                         "bolt: local detection on the Femto Bolt; dual: both cameras, pick with the higher "
                         "accuracy score")
    ap.add_argument("--size-tol", type=float, default=0.20, help="local/bolt/dual: +/- fraction on piece size")
    ap.add_argument("--frames", type=int, default=None,
                    help="frames per camera for each detection (default: 5 for dual, 1 for local/bolt)")
    ap.add_argument("--min-score", type=float, default=0.0, help="do not pick below this accuracy score (scored modes)")
    ap.add_argument("--wrist-frames", choices=["tcp", "ros"], default="tcp",
                    help="wrist frames for detection: tcp (robot call, as before) or ros (stream, after settling)")
    ap.add_argument("--recovery", default="none",
                    help="lighting recovery on the workspace crop: none, or e.g. clahe, retinex, grayworld+clahe, gamma1.2")
    ap.add_argument("--recovery-on", choices=pipeline.RECOVERY_PLACES, default="crop",
                    help="where --recovery runs: crop (after the markers, fast), frame (whole frame before the "
                         "markers, as the original pipeline) or auto (crop, and whole frame if the markers are lost)")
    ap.add_argument("--xy-map", choices=["robot", "camera"], default="robot",
                    help="where pick x/y come from: robot (the hand-calibrated workspace) or camera (the map from "
                         "scripts/camera_calibrate.py; height and gripper angle still from the robot)")
    ap.add_argument("--no-require-4k", dest="require_4k", action="store_false",
                    help="pick even if the Bolt delivers smaller frames than the engine asked for")
    ap.add_argument("--no-repair", action="store_true", help="do not retry pieces the strict colour mask cut up")
    trial_log.add_light_args(ap)
    args = ap.parse_args()
    args.height_offset_given = args.height_offset is not None   # 8 Dec 2026: explicit wins over measured
    if args.height_offset is None:
        args.height_offset = -0.0055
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
    pipeline.parse_recovery(args.recovery, args.recovery_on)   # fail early on a typo
    robot = connect(args.host) if args.record else connect_engine(args.host)
    try:
        record_pose(robot, args.record) if args.record else run(robot, args)
    finally:
        robot.close_connection()


if __name__ == "__main__":
    main()