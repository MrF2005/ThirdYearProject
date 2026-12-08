"""Pick test of local perception on every colour and shape (red, green, blue x square, circle).

Works through a test matrix of pieces x positions (x angles for squares, if given), one or more
picks per cell. It uses the same layers as runTrials.py --perception local (LocalPerception ->
TaskLogic -> Executor) and appends to results.csv in the same format, so nothing in runTrials.py
changes. Each row's condition is

    <condition>_<position>_<colour>_<shape>[_a<angle>]      e.g. local_all_m1_red_square

which matches the 20 Nov position check (pos_<position>_<piece>), so cells can be filtered later.

Before each pick it also looks at the scene WITHOUT a colour or shape filter, so a piece that is
picked but would have been read as another colour or shape still shows up. The notes column gets
"seen ok: ...", "seen WRONG: ..." or "seen none: ..." for that check.

Scenes:
  --scene single (default)  only the target piece on the mat: tests detection + grip per piece
  --scene all               all six pieces on the mat: the filter has to pick the right one out

Usage (project root, venv on, perception engine running, recalibrated this session):
    python3 scripts/test_local_all.py                              # 6 pieces x 5 positions, 1 pick each (30)
    python3 scripts/test_local_all.py --positions centre --trials 3   # 6 pieces x 3 at the centre (18)
    python3 scripts/test_local_all.py --angles 0 45                # squares at 0 and 45 degrees too
    python3 scripts/test_local_all.py --scene all --condition local_all6
    python3 scripts/test_local_all.py --order random --seed 1      # randomised order
    python3 scripts/test_local_all.py --resume                     # carry on: skip cells already done
    python3 scripts/test_local_all.py --summary                    # summary from results.csv only, no robot

Perception engine (1 Dec 2026): detection runs in scripts/perception_engine.py, which must be
running. Same options as runTrials.py for it (--wrist-frames, --recovery, --no-repair, --bolt-dx/dy).
Every row's notes end with the calibration id ('cal ab12cd'), the session file records it, and the
full report per trial goes to logs/engine/<date>.jsonl. With one trial per cell a position effect
cannot be told from chance: use --trials 3 (or more) for cells you want to compare.

Second camera (added 1 Dec 2026): --perception bolt runs the same test with the Femto Bolt's
detection, --perception dual with both cameras (pick with the higher accuracy score; scores and
both estimates also go to logs/dual/<date>.jsonl). Give dual runs their own --condition, e.g.
    python3 scripts/test_local_all.py --perception dual --condition dual_all

At each prompt: Enter = go, s = skip this cell, q = quit. After a pick: y / n / s (s = exclude the
trial, e.g. a hand over a marker; it is logged but not counted).
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# Run from the project root so the layer packages import and data paths resolve (as runTrials.py).
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import trial_log

RESULTS_FILE = Path("results.csv")
SESSIONS_DIR = Path("logs/test_local_all")
# Same columns, same order as runTrials.py, so the rows sit in the same results.csv (4 Dec 2026: plus
# pipeline, version, session_id, cal_id, bolt_frame, roll_deg, pitch_deg, miss_dir from trial_log.py).
FIELDS = trial_log.RESULT_FIELDS

COLOURS = ("red", "green", "blue")
SHAPES = ("square", "circle")
ALL_PIECES = [f"{c}_{s}" for s in SHAPES for c in COLOURS]
POSITIONS = {
    "centre": "the centre of the mat",
    "m1": "near marker 1 (about 4-5 cm in from it)",
    "m2": "near marker 2 (about 4-5 cm in from it)",
    "m3": "near marker 3 (about 4-5 cm in from it)",
    "m4": "near marker 4 (about 4-5 cm in from it)",
}
FAIL_CODES = {"d": "detected in the wrong place", "s": "slipped", "o": "gripped off-centre",
              "k": "knocked or pushed", "c": "collision or motion error", "x": "other"}


# ------------------------------------------------------------------------------ the test matrix

def build_cells(pieces, positions, angles):
    """One cell per piece x position (x angle for squares). Circles ignore angles."""
    cells = []
    for piece in pieces:
        colour, shape = piece.split("_")
        for pos in positions:
            for ang in (angles if (angles and shape == "square") else [None]):
                cells.append({"piece": piece, "colour": colour, "shape": shape, "position": pos, "angle": ang})
    return cells


def condition_for(base, cell):
    cond = f"{base}_{cell['position']}_{cell['colour']}_{cell['shape']}"
    return cond + (f"_a{cell['angle']}" if cell["angle"] is not None else "")


def parse_condition(base, cond):
    """Inverse of condition_for: dict with position, colour, shape, angle, or None if not ours."""
    m = re.fullmatch(re.escape(base) + r"_(\w+?)_(red|green|blue)_(square|circle)(?:_a(-?\d+))?", cond)
    if not m:
        return None
    return {"position": m.group(1), "colour": m.group(2), "shape": m.group(3),
            "angle": int(m.group(4)) if m.group(4) is not None else None}


def read_rows():
    if not RESULTS_FILE.exists():
        return []
    with RESULTS_FILE.open(newline="") as f:
        return list(csv.DictReader(f))


def done_counts(base):
    """{condition: number of counted trials (success 0 or 1)} already in results.csv."""
    counts = {}
    for r in read_rows():
        if r.get("condition", "").startswith(base + "_") and r.get("success", "") != "":
            counts[r["condition"]] = counts.get(r["condition"], 0) + 1
    return counts


def check_header():
    """Refuse to append if results.csv has different columns (would corrupt the file)."""
    if not RESULTS_FILE.exists():
        return
    trial_log.prepare_results(RESULTS_FILE)      # 4 Dec 2026: adds the new columns once
    with RESULTS_FILE.open(newline="") as f:
        header = next(csv.reader(f), [])
    if header != FIELDS:
        sys.exit(f"results.csv has different columns from runTrials.py's:\n  {header}\n"
                 f"Not appending. Expected:\n  {FIELDS}")


# ------------------------------------------------------------------------------ prompts

def ask_success():
    while True:
        a = input("  Pick successful? [y]es / [n]o / [s]kip (exclude this trial): ").strip().lower()
        if a in ("y", "n", "s"):
            return {"y": 1, "n": 0, "s": ""}[a]


def ask_fail_code():
    keys = ", ".join(f"{k} = {v}" for k, v in FAIL_CODES.items())
    a = input(f"  What went wrong? ({keys}; Enter to skip): ").strip().lower()
    return FAIL_CODES.get(a[:1], "") if a else ""


def placement_text(cell, scene):
    piece = f"{cell['colour'].upper()} {cell['shape'].upper()}"
    where = POSITIONS.get(cell["position"], cell["position"])
    if cell["shape"] == "square":
        turn = "aligned with the mat edges" if not cell["angle"] else f"turned about {cell['angle']} degrees"
        where += f", {turn}"
    if scene == "all":
        return (f"{piece} at {where}. The other five pieces on the mat, at least 1 cm away from it "
                "and from each other.")
    return f"{piece} at {where}. Nothing else on the mat."


# ------------------------------------------------------------------------------ one trial

def describe_dets(dets):
    return ", ".join(f"{d['color']} {d['shape']} {d['votes']}/3" for d in dets)


def unfiltered_check(lp, cell, scene):
    """Classify the scene with no colour/shape filter. Returns the note text ('seen ok: ...').

    Dual perception: each camera is checked; 'seen ok' if at least one camera classifies the scene
    right (the pick can use either), with each camera's result after it ('wrist wrong: ... / bolt
    right: ...'), so the summary's 'unfiltered ok' still counts one tag per trial."""
    cams = getattr(lp, "cams", None)
    if not cams or len(cams) == 1:
        return _unfiltered_one(next(iter(cams.values())) if cams else lp, cell, scene)
    results = {name: _unfiltered_one(cam, cell, scene) for name, cam in cams.items()}
    if any(r.startswith("seen ok") for r in results.values()):
        tag = "seen ok"
    elif all(r.startswith("seen none") for r in results.values()):
        tag = "seen none"
    else:
        tag = "seen WRONG"
    detail = " / ".join(f"{name} " + r.replace("seen ok", "right").replace("seen WRONG", "wrong")
                        .replace("seen none", "none") for name, r in results.items())
    return f"{tag}: {detail}"


def _unfiltered_one(lp, cell, scene):
    """unfiltered_check() for one camera (an EngineCamera)."""
    lp.set_target("any", ["any"])
    crop, err = lp.grab_crop()
    if crop is None:
        return f"seen none: {err}"
    accepted = [d for d in lp.find(crop) if d["ok"]]
    want = (cell["colour"].upper(), cell["shape"].upper())
    hits = [d for d in accepted if (d["color"], d["shape"]) == want]
    if not accepted:
        return "seen none: no accepted blobs"
    if scene == "single":
        ok = len(accepted) == 1 and len(hits) == 1
    else:
        ok = len(hits) == 1
    tag = "seen ok" if ok else "seen WRONG"
    extra = f" ({len(accepted)} accepted)" if scene == "all" else ""
    return f"{tag}: {describe_dets(hits if (ok and scene == 'all') else accepted)}{extra}"


def run_trial(robot, lp, logic, execution, cell, trial, args, session_id, writer, f):
    from perception_engine.client import log_trial, run_tag
    colour, shape = cell["colour"], cell["shape"]
    cond = condition_for(args.condition, cell)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "condition": cond,
           "workspace": args.workspace, "trial": trial, "shape_filter": shape, "color_filter": colour,
           "found": 0, "success": "", "notes": ""}
    extra = []
    t_start = time.time()
    stop = False
    attempted = False      # True once the arm starts the pick
    det = plan = None
    lp.last_report = None
    try:
        execution.go_to_observation()
        if args.settle:
            time.sleep(args.settle)
        seen = unfiltered_check(lp, cell, args.scene)
        print(f"  Unfiltered: {seen}")
        lp.set_target(shape, [colour])
        det = lp.detect()                       # the same call runTrials.py makes
        row["detect_s"] = det.detect_s
        row["found"] = int(det.found)
        # 4 Dec 2026: never pick with a Bolt that dropped to 1080p (excluded, so --resume reruns it)
        problem = trial_log.bolt_size_problem(lp.last_report) if args.require_4k else ""
        if problem:
            print("  STOPPED: " + problem)
            raise RuntimeError("Bolt not at 4K")
        plan = logic.decide(det)
        row["_offset"] = logic.last_offset
        row["_offsets"] = {c: list(v) for c, v in logic.offsets.items()}
        if hasattr(lp, "report_plan"):
            lp.report_plan(plan, logic.last_offset)
        if plan is None:
            print("  No object detected." + (f" ({det.note})" if det.note else ""))
            row["success"] = 0
            row["notes"] = (f"[{args.perception}] not detected " + det.note).strip()
        else:
            row.update(found_shape=det.shape, found_color=det.color,
                       est_x_mm=round(det.x * 1000, 1), est_y_mm=round(det.y * 1000, 1),
                       est_z_mm=round(det.z * 1000, 1), est_yaw_deg=round(det.yaw * 57.29578, 1),
                       notes=(f"[{args.perception}] " + plan.note + (" | " + det.note if det.note else "")).strip())
            print(f"  Detected {det.color} {det.shape} at "
                  f"({row['est_x_mm']}, {row['est_y_mm']}, {row['est_z_mm']}) mm")
            attempted = True
            execution.pick_and_place(plan)
            execution.go_to_observation()
            row["success"] = ask_success()
            if row["success"] == 0:
                code = ask_fail_code()
                if code:
                    extra.append(f"fail: {code}")
                row["miss_dir"] = trial_log.ask_miss_dir()
        extra.append(seen)
    except KeyboardInterrupt:
        print("\n  Interrupted: this trial is logged as excluded.")
        row["success"], stop = "", True
        extra.append("interrupted")
    except Exception as e:
        # 2 Dec 2026: an error before the arm tried the pick is a software fault, not a failed
        # pick, so the trial is excluded (and --resume runs the cell again); during the pick it counts.
        row["success"] = 0 if attempted else ""
        print(f"  ERROR: {e}" + ("" if attempted else "  (no pick attempted: logged as excluded)"))
        row["notes"] = (row["notes"] + f" error: {e}" + ("" if attempted else " (excluded: no pick attempted)")).strip()
        try:
            robot.clear_collision_detected()    # otherwise the next move is refused
        except Exception:
            pass
    finally:
        row["total_s"] = round(time.time() - t_start, 2)
        try:
            note = "" if stop else input("  Optional note (Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            note, stop = "", True           # Ctrl+C here still logs the trial, then stops
        tail = " | ".join(extra + [f"test_local_all {session_id}"] + ([note] if note else []))
        row["notes"] = (row["notes"] + " | " + tail).strip(" |") + run_tag(lp)
        cal_id, bolt_frame = trial_log.engine_info(lp)
        row.update(trial_log.extras(cal_id, bolt_frame, plan=plan, det=det if det is not None and det.found else None))
        row.update(trial_log.light_columns(lp))      # 7 Dec 2026: lighting columns
        writer.writerow({k: v for k, v in row.items() if k in FIELDS})
        f.flush()
        log_trial(lp, row, args.perception, args.frames)
        if hasattr(lp, "report_outcome"):
            lp.report_outcome(row["success"], " | ".join(extra))
    return stop


# ------------------------------------------------------------------------------ summary

def wilson(k, n, z=1.96):
    """95 % Wilson interval for k successes out of n, as percentages."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


SIZE_RE = re.compile(r"(RED|GREEN|BLUE) (SQUARE|CIRCLE) ([\d.]+)x([\d.]+) mm(?: \(repaired[^)]*\))? ok")
ANGLE_RE = re.compile(r"angle ([+-]?[\d.]+) deg")


def summarise(base, session=None):
    rows = []
    for r in read_rows():
        cell = parse_condition(base, r.get("condition", ""))
        if cell is None or (session and f"test_local_all {session}" not in r.get("notes", "")):
            continue
        r.update(cell)
        rows.append(r)
    title = f"condition '{base}'" + (f", session {session}" if session else ", all sessions")
    if not rows:
        print(f"\nNo rows for {title} in {RESULTS_FILE}.")
        return 0
    counted = [r for r in rows if r["success"] != ""]
    excluded = len(rows) - len(counted)
    print(f"\n{'=' * 78}\nSUMMARY  {title}: {len(counted)} counted trials"
          + (f", {excluded} excluded" if excluded else "") + f"\n{'=' * 78}")

    def line(label, rs):
        n = len(rs)
        k = sum(int(r["success"]) for r in rs)
        found = sum(int(r["found"] or 0) for r in rs)
        seen_ok = sum("seen ok" in r["notes"] for r in rs)
        seen_n = sum(("seen ok" in r["notes"]) or ("seen WRONG" in r["notes"]) or ("seen none" in r["notes"])
                     for r in rs)
        sizes = [((float(m.group(3)) + float(m.group(4))) / 2) for r in rs
                 for m in [SIZE_RE.search(r["notes"])] if m]
        lo, hi = wilson(k, n)
        size = f"{sum(sizes) / len(sizes):5.1f}" if sizes else "    -"
        seen = f"{seen_ok}/{seen_n}" if seen_n else "-"
        print(f"  {label:16s} {k:3d}/{n:<3d} {100 * k / n if n else 0:5.0f}%  [{lo:3.0f}-{hi:3.0f}]"
              f"   found {found}/{n:<3d} unfiltered ok {seen:>7s}   size {size} mm")

    print(f"  {'piece':16s} picked     %   95% CI")
    for piece in ALL_PIECES:
        rs = [r for r in counted if f"{r['colour']}_{r['shape']}" == piece]
        if rs:
            line(piece.replace("_", " "), rs)
    print()
    positions = [p for p in list(POSITIONS) + sorted({r["position"] for r in counted}) if
                 any(r["position"] == p for r in counted)]
    for pos in dict.fromkeys(positions):
        line(f"at {pos}", [r for r in counted if r["position"] == pos])
    angles = sorted({r["angle"] for r in counted if r["angle"] is not None})
    if angles:
        print()
        for a in angles:
            line(f"squares at {a} deg", [r for r in counted if r["angle"] == a])
    print()
    line("TOTAL", counted)

    # piece x position grid
    pos_list = list(dict.fromkeys(positions))
    print(f"\n  {'':14s}" + "".join(f"{p:>9s}" for p in pos_list))
    for piece in ALL_PIECES:
        cells = []
        for p in pos_list:
            rs = [r for r in counted if f"{r['colour']}_{r['shape']}" == piece and r["position"] == p]
            cells.append(f"{sum(int(r['success']) for r in rs)}/{len(rs)}" if rs else "-")
        if any(c != "-" for c in cells):
            print(f"  {piece.replace('_', ' '):14s}" + "".join(f"{c:>9s}" for c in cells))

    fails = {}
    for r in counted:
        m = re.search(r"fail: ([^|]+)", r["notes"])
        if m:
            fails[m.group(1).strip()] = fails.get(m.group(1).strip(), 0) + 1
        elif r["found"] in ("0", 0, ""):
            fails["not detected"] = fails.get("not detected", 0) + 1
        elif "error:" in r["notes"]:
            fails["error"] = fails.get("error", 0) + 1
    if fails:
        print("\n  Failures: " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])))
    wrong = [r for r in counted if "seen WRONG" in r["notes"] or "seen none" in r["notes"]]
    for r in wrong[:10]:
        m = re.search(r"seen (WRONG|none): ([^|]+)", r["notes"])
        print(f"  unfiltered check, {r['colour']} {r['shape']} at {r['position']}: {m.group(0).strip() if m else ''}")
    return len(rows)


# ------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description="Pick test of local perception on every colour and shape")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--condition", default="local_all", help="prefix for the condition labels (default local_all)")
    ap.add_argument("--pieces", nargs="+", default=ALL_PIECES, choices=ALL_PIECES)
    ap.add_argument("--positions", nargs="+", default=list(POSITIONS),
                    help="where to place each piece: centre m1 m2 m3 m4 (default all five)")
    ap.add_argument("--angles", nargs="+", type=int,
                    help="square rotations to test in degrees, e.g. 0 45 (default: aligned only)")
    ap.add_argument("--trials", type=int, default=1, help="picks per cell (default 1)")
    ap.add_argument("--scene", choices=["single", "all"], default="single",
                    help="single: only the target on the mat; all: all six pieces on the mat")
    ap.add_argument("--order", choices=["grouped", "random"], default="grouped",
                    help="grouped: piece by piece (fewest swaps); random: shuffled (use --seed)")
    ap.add_argument("--seed", type=int, help="seed for --order random (logged, so the order can be repeated)")
    ap.add_argument("--resume", action="store_true", help="skip cells that already have --trials counted rows")
    ap.add_argument("--summary", action="store_true", help="print the summary from results.csv and exit")
    ap.add_argument("--speed", type=int, default=50)
    ap.add_argument("--dx", type=float, default=None, help="wrist pick offset x, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--dy", type=float, default=None, help="wrist pick offset y, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--bolt-dx", type=float, default=None, help="Bolt pick offset x, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--bolt-dy", type=float, default=None, help="Bolt pick offset y, mm (default: configs/pick_offsets.json)")
    ap.add_argument("--height-offset", type=float, default=None,
                    help="metres. Given explicitly (e.g. 0.02 for a hover test) it wins over configs/pick_height.json; default -0.0055 when no grasp points are measured")
    ap.add_argument("--size-tol", type=float, default=0.20)
    ap.add_argument("--settle", type=float, default=0.0, help="seconds to wait at the observation pose")
    ap.add_argument("--lighting", help="lighting and conditions (asked for if not given)")
    ap.add_argument("--perception", choices=["local", "bolt", "dual"], default="local",
                    help="local: wrist camera (default); bolt: Femto Bolt; dual: both, higher accuracy score picks")
    ap.add_argument("--frames", type=int, default=None,
                    help="frames per camera for each detection (default: 5 for dual, 1 for local/bolt)")
    ap.add_argument("--wrist-frames", choices=["tcp", "ros"], default="tcp",
                    help="wrist frames for detection: tcp (robot call, as before) or ros (stream, after settling)")
    ap.add_argument("--recovery", default="none",
                    help="lighting recovery on the workspace crop: none, or e.g. clahe, retinex, grayworld+clahe")
    ap.add_argument("--recovery-on", choices=("crop", "frame", "auto"), default="crop",
                    help="where --recovery runs: crop, frame (whole frame, as the original) or auto (crop, whole "
                         "frame if the markers are lost)")
    ap.add_argument("--xy-map", choices=["robot", "camera"], default="robot",
                    help="where pick x/y come from: robot (the hand-calibrated workspace) or camera (the map from "
                         "scripts/camera_calibrate.py; height and gripper angle still from the robot)")
    ap.add_argument("--no-require-4k", dest="require_4k", action="store_false",
                    help="pick even if the Bolt delivers smaller frames than the engine asked for")
    ap.add_argument("--no-repair", action="store_true", help="do not retry pieces the strict colour mask cut up")
    ap.add_argument("--min-score", type=float, default=0.0, help="dual: do not pick below this accuracy score")
    trial_log.add_light_args(ap)
    args = ap.parse_args()
    args.height_offset_given = args.height_offset is not None   # 8 Dec 2026: explicit wins over measured
    if args.height_offset is None:
        args.height_offset = -0.0055

    if args.summary:
        summarise(args.condition)
        return
    unknown = [p for p in args.positions if p not in POSITIONS]
    if unknown:
        print(f"Note: unknown position name(s) {unknown}; they will be shown as typed.")
    check_header()

    cells = build_cells(args.pieces, args.positions, args.angles)
    plan = [(c, t) for c in cells for t in range(1, args.trials + 1)]
    if args.resume:
        done = done_counts(args.condition)
        plan = [(c, t) for c, t in plan if t > done.get(condition_for(args.condition, c), 0)]
    if args.order == "random":
        if args.seed is None:
            args.seed = random.randrange(10 ** 6)
        random.Random(args.seed).shuffle(plan)
    if not plan:
        print(f"Nothing left to run for '{args.condition}' (all cells done).")
        summarise(args.condition)
        return

    session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    trial_log.SESSION_ID = session_id          # the same id in results.csv and logs/test_local_all/
    print(f"Local perception test, session {session_id}: {len(plan)} pick(s) planned "
          f"({len(cells)} cells x {args.trials}{', resumed' if args.resume else ''}), scene '{args.scene}', "
          f"order {args.order}{f' (seed {args.seed})' if args.order == 'random' else ''}.")
    if any(c["colour"] == "red" and c["position"] == "m3" for c, _ in plan):
        print("Note: in daylight with the blinds open, red pieces near marker 3 lose their colour "
              "(reflection, 18 Nov). Record the blinds in the lighting field.")
    lighting = args.lighting if args.lighting is not None else \
        input("Lighting and conditions (e.g. 'ceiling lights, blinds closed, 15:10'): ").strip()
    light = trial_log.light_settings(args)   # 7 Dec 2026: 1/0 columns in results.csv

    from execution.connection import connect_engine
    from execution import Executor, ensure_ready
    from perception_engine import pipeline
    from perception_engine.client import EnginePerception
    from task_logic import TaskLogic

    robot = connect_engine(args.host)
    stopped = False
    try:
        ensure_ready(robot, args.workspace)
        lp = EnginePerception(robot, args.perception, args.workspace, height_offset=args.height_offset,
                              tolerance=args.size_tol, frames=args.frames, min_score=args.min_score,
                              wrist_frames=args.wrist_frames, recovery=pipeline.parse_recovery(args.recovery, args.recovery_on),
                              repair=not args.no_repair, xy_model=args.xy_map)
        print(lp.describe())
        logic = TaskLogic(args.dx, args.dy, height_offset_m=args.height_offset,
                  measured_height=not args.height_offset_given)
        if args.bolt_dx is not None or args.bolt_dy is not None:
            bx, by = logic.offset_for("bolt")
            logic.offsets["bolt"] = (bx if args.bolt_dx is None else args.bolt_dx,
                                     by if args.bolt_dy is None else args.bolt_dy)
            logic.correction = None             # an explicit offset wins over the measured correction
        print(logic.describe())
        execution = Executor(robot, args.speed)

        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        info = {"session_id": session_id, "started": datetime.now().isoformat(timespec="seconds"),
                "args": vars(args), "lighting": lighting, "lighting_01": light, "host": args.host,
                "workspace_ratio": lp.ratio, "ws_short_mm": round(lp.ws_short_mm, 2),
                "mm_per_px": round(lp.mm_per_px, 4), "piece_sizes": lp.sizes,
                "calibration_id": lp.geom.get("cal_id"), "workspace_corners_mm": lp.geom.get("corners_mm"),
                "pick_offsets_mm": logic.offsets, "engine_describe": lp.describe(),
                "planned": [[condition_for(args.condition, c), t] for c, t in plan]}
        info["version"] = trial_log.version()
        (SESSIONS_DIR / f"{session_id}.json").write_text(json.dumps(info, indent=2))
        trial_log.log_event("run_start", {"script": "test_local_all.py", "args": vars(args),
                                         "version": info["version"], "pick_offsets_mm": logic.offsets,
                                         "engine_describe": info["engine_describe"]})

        new_file = not RESULTS_FILE.exists()
        with RESULTS_FILE.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            last_cell, skip_cell = None, None
            for k, (cell, trial) in enumerate(plan, 1):
                key = condition_for(args.condition, cell)
                if key == skip_cell:
                    continue
                print(f"\n--- {k}/{len(plan)}  {cell['colour']} {cell['shape']} at {cell['position']}"
                      + (f", {cell['angle']} deg" if cell["angle"] is not None else "")
                      + f"  (trial {trial}/{args.trials}, {key}) ---")
                if key != last_cell or args.scene == "all":
                    print("  Place: " + placement_text(cell, args.scene))
                else:
                    print("  Put the piece back in the same place.")
                a = input("  Hands clear, then Enter (s = skip this cell, q = quit): ").strip().lower()
                if a == "q":
                    stopped = True
                    break
                if a == "s":
                    skip_cell = key
                    print("  Skipped.")
                    continue
                last_cell = key
                if run_trial(robot, lp, logic, execution, cell, trial, args, session_id, writer, f):
                    stopped = True
                    break
    finally:
        robot.close_connection()
    print("\nStopped early." if stopped else "\nAll planned picks done.")
    n_session = summarise(args.condition, session_id)
    if sum(1 for r in read_rows() if parse_condition(args.condition, r.get("condition", ""))) > n_session:
        summarise(args.condition)       # earlier sessions of this condition too
    print(f"\nSession details: {SESSIONS_DIR / (session_id + '.json')}   (resume with --resume)")


if __name__ == "__main__":
    main()
