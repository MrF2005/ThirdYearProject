#!/usr/bin/env python3
"""
Piece size calibration for the wrist camera's size filter (perception engine, wrist profile).

The camera measures the Vision Set pieces larger than their true 38.5 mm (it sees a side
face, the top face is closer to the camera than the mat, and edges blur). So the size
filter's expected size is measured here, in CLEAN conditions, and then frozen:

  for each piece (colour + shape):
    place it at several positions across the mat (centre, near each corner, edges)
    take a few frames at each position and measure the blob's width and height in mm
  expected size = mean of all width and height samples for that piece

Writes:
  configs/piece_sizes.json      expected size per piece (the engine's wrist profile loads this)
  logs/size_calibration.csv     every raw sample, for the report

The arm only moves to the observation pose. Nothing is picked.

Usage:
    python3 scripts/calibrate_sizes.py                       # all 6 pieces, 5 positions, 3 frames each
    python3 scripts/calibrate_sizes.py --pieces red_square green_square --positions 8
    python3 scripts/calibrate_sizes.py --no-move             # arm already at the observation pose

Run it once after the baseline setup (lighting, camera profile, recalibration), then freeze
configs/piece_sizes.json. Do not rerun it under degraded conditions: that would retune the
filter to the degradation and hide its effect.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from execution import Executor, ensure_ready
from execution.connection import connect_engine
from perception_engine.client import EngineCamera
from perception_engine.profiles import PIECE_SIZE_MM, SIZES_FILE

RAW_FILE = Path("logs/size_calibration.csv")
RAW_FIELDS = ["session_id", "timestamp", "workspace", "piece", "position", "frame",
              "w_mm", "h_mm", "extent", "circularity", "x_rel", "y_rel", "shape_seen", "mm_per_px", "lighting",
              "circle_fill", "solidity", "aspect", "votes"]
SETTLE_S = 1.0   # wait after Enter before the first frame, so hands are out of view
ALL_PIECES = ["red_square", "green_square", "blue_square", "red_circle", "green_circle", "blue_circle"]
POSITION_HINTS = ["centre", "near marker 1", "near marker 2", "near marker 3", "near marker 4",
                  "middle of an edge", "middle of another edge", "anywhere new"]


def upgrade_raw_file():
    """If logs/size_calibration.csv was written with fewer columns, rewrite it with the current
    header (old rows keep their values; the new columns are left empty)."""
    if not RAW_FILE.exists():
        return
    with RAW_FILE.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames == RAW_FIELDS:
            return
        rows = list(reader)
    with RAW_FILE.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Upgraded {RAW_FILE} to the new columns ({len(rows)} earlier rows kept).")


def measure(lp, colour, shape, frames, pause):
    """Measure one placed piece over several frames. Returns (samples, problems)."""
    samples, problems = [], []
    time.sleep(SETTLE_S)
    for f in range(1, frames + 1):
        crop, err = lp.grab_crop()
        if crop is None:
            problems.append(err)
        else:
            cands = [d for d in lp.find(crop) if d["color"] == colour]
            match = [d for d in cands if d["shape"] == shape]
            if match:
                samples.append((f, max(match, key=lambda d: d["area_px"])))
            else:
                seen = ", ".join(f"{d['color']} {d['shape']} {d['w_mm']:.1f}x{d['h_mm']:.1f}"
                                 + ("" if d["ok"] else f" [{d['reason']}]") for d in cands)
                problems.append(f"no {colour} {shape} blob" + (f" (saw: {seen})" if seen else ""))
        time.sleep(pause)
    return samples, problems


def main():
    ap = argparse.ArgumentParser(description="Calibrate the expected piece sizes for the wrist camera")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--pieces", nargs="+", default=ALL_PIECES, choices=ALL_PIECES)
    ap.add_argument("--positions", type=int, default=5, help="placements per piece")
    ap.add_argument("--frames", type=int, default=3, help="frames measured per placement")
    ap.add_argument("--no-move", action="store_true", help="do not move to the observation pose")
    ap.add_argument("--speed", type=int, default=50)
    args = ap.parse_args()

    now = datetime.now()
    session = now.strftime("%Y%m%d-%H%M%S")
    lighting = ""
    while not lighting:   # needed for the report: every size has to be tied to its conditions
        lighting = input("Lighting and conditions, e.g. 'ceiling lights on, blinds down, 14:10' "
                         "(should match the clean baseline): ").strip()

    robot = connect_engine(args.host)
    results = {}
    try:
        ensure_ready(robot, args.workspace)
        if not args.no_move:
            print("Moving to the observation pose...")
            Executor(robot, args.speed).go_to_observation()
            time.sleep(1.0)
        lp = EngineCamera(robot, "wrist", args.workspace)
        print(f"Workspace {args.workspace}: {lp.ws_short_mm:.1f} mm short side, {lp.mm_per_px:.3f} mm/px")
        print("Keep the mat clear apart from the ONE piece being measured, and your hands out of view.\n")

        RAW_FILE.parent.mkdir(exist_ok=True)
        upgrade_raw_file()
        new_file = not RAW_FILE.exists()
        with RAW_FILE.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
            if new_file:
                writer.writeheader()
            for piece in args.pieces:
                colour, shape = (x.upper() for x in piece.split("_"))
                key = f"{colour}_{shape}"
                print(f"== {colour.lower()} {shape.lower()}")
                if input("  Enter to start, s to skip this piece: ").strip().lower() == "s":
                    continue
                values, shape_misses = [], 0
                for pos in range(1, args.positions + 1):
                    hint = POSITION_HINTS[(pos - 1) % len(POSITION_HINTS)]
                    while True:
                        a = input(f"  Position {pos}/{args.positions} ({hint}): place it, Enter "
                                  f"(s = skip position): ").strip().lower()
                        if a == "s":
                            break
                        samples, problems = measure(lp, colour, shape, args.frames, 0.3)
                        for p in problems:
                            print(f"    ! {p}")
                            shape_misses += p.startswith("no ")
                        for f, d in samples:
                            values += [d["w_mm"], d["h_mm"]]
                            writer.writerow({
                                "session_id": session, "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "workspace": args.workspace, "piece": key, "position": pos, "frame": f,
                                "w_mm": round(d["w_mm"], 2), "h_mm": round(d["h_mm"], 2),
                                "extent": round(d["extent"], 3), "circularity": round(d["circularity"], 3),
                                "x_rel": round(d["x_rel"], 4), "y_rel": round(d["y_rel"], 4),
                                "shape_seen": d["shape"], "mm_per_px": round(lp.mm_per_px, 4), "lighting": lighting,
                                "circle_fill": round(d["circle_fill"], 3), "solidity": round(d["solidity"], 3),
                                "aspect": round(d["aspect"], 3), "votes": d["votes"]})
                        fh.flush()
                        if samples:
                            ws = ", ".join(f"{d['w_mm']:.1f}x{d['h_mm']:.1f}" for _, d in samples)
                            print(f"    measured {ws} mm")
                            break
                        if input("    Nothing measured. r = retry, Enter = skip position: ").strip().lower() != "r":
                            break
                if len(values) >= 4:
                    results[key] = {
                        "mean_mm": round(statistics.mean(values), 2),
                        "std_mm": round(statistics.stdev(values), 2),
                        "min_mm": round(min(values), 2), "max_mm": round(max(values), 2),
                        "n": len(values) // 2, "true_mm": PIECE_SIZE_MM[shape],
                        "misses": shape_misses,
                    }
                else:
                    print(f"  Not enough samples for {key}; not saved.")
    except KeyboardInterrupt:
        print("\nInterrupted. Saving what was measured.")
    finally:
        robot.close_connection()

    if not results:
        sys.exit("Nothing measured, configs/piece_sizes.json unchanged.")

    # Merge with any existing calibration, so a re-run of one piece keeps the others.
    data = {}
    if SIZES_FILE.exists():
        try:
            data = json.loads(SIZES_FILE.read_text())
        except ValueError:
            pass
    sizes = data.get("sizes", {})
    for k, v in results.items():
        v.update(session_id=session, lighting=lighting)
        sizes[k] = v
    data.update({"updated": now.isoformat(timespec="seconds"), "workspace": args.workspace,
                 "mm_per_px": round(lp.mm_per_px, 4), "sizes": sizes,
                 "note": "Camera-measured piece sizes in clean conditions (scripts/calibrate_sizes.py). "
                         "Freeze after the baseline; do not recalibrate under degradation."})
    SIZES_FILE.parent.mkdir(exist_ok=True)
    SIZES_FILE.write_text(json.dumps(data, indent=2))

    tol = 0.20
    print(f"\n{'piece':<14}{'mean':>7}{'std':>6}{'min':>7}{'max':>7}{'n':>4}   band at +/-{tol * 100:.0f}%")
    for k, v in sorted(results.items()):
        lo, hi = v["mean_mm"] * (1 - tol), v["mean_mm"] * (1 + tol)
        flag = "" if lo <= v["min_mm"] and v["max_mm"] <= hi else "  <- a sample falls outside the band"
        print(f"{k:<14}{v['mean_mm']:>7.1f}{v['std_mm']:>6.1f}{v['min_mm']:>7.1f}{v['max_mm']:>7.1f}{v['n']:>4}"
              f"   {lo:.1f}-{hi:.1f}{flag}")
    print(f"\nSaved {SIZES_FILE} and raw samples to {RAW_FILE}.")
    print("The perception engine (runTrials.py --perception local/dual) uses these sizes from the next detection.")


if __name__ == "__main__":
    main()
