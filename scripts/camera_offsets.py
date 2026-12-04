#!/usr/bin/env python3
"""
Suggest a pick offset for the Femto Bolt from logged dual trials (no robot needed).

The wrist camera's offset was tuned on picks with wrist detections. In dual trials where both cameras saw the piece, the engine logs each camera's
estimate as a robot position (logs/engine/<date>.jsonl, report.estimates.<camera>.robot_mm). If the
Bolt reads a piece d mm away from the wrist, giving it the wrist's offset plus d puts its picks
where a wrist-camera pick would go:

    bolt offset = wrist offset + median(wrist position - Bolt position)

2 Dec 2026: "wrist offset" is the one the trials actually ran with (--dx/--dy override the config),
read from each trial's log line, else from its test_local_all session file, else the config. Before
this fix it always used configs/pick_offsets.json, so a run with --dy 0 got a suggestion 4 mm out.

It also fits how the disagreement changes across the mat. If it varies a lot with position (e.g.
1 mm near marker 2, 2.6 mm near marker 4 on 1 Dec), one constant offset cannot remove it, and the
likely cause is parallax (both cameras see side faces; the marker warp cannot correct for piece
height), which needs a height-aware correction rather than an offset. Treat the suggestion as a
starting point to confirm with picks, not as ground truth: it aligns the Bolt to the wrist camera,
whose own offset was tuned by hand.

Usage:
    python3 scripts/camera_offsets.py                   # all logs/engine/*.jsonl
    python3 scripts/camera_offsets.py --since 20261202 --successful
    python3 scripts/camera_offsets.py --write           # store the suggestion in configs/pick_offsets.json
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from task_logic.planner import OFFSETS_FILE, load_offsets

LOG_DIR = Path("logs/engine")
SESSION_DIR = Path("logs/test_local_all")
SESSION_RE = re.compile(r"test_local_all (\d{8}-\d{6})")
_sessions = {}


def wrist_offset_used(rec):
    """(dx, dy) the trial's wrist offset actually was, and where that came from; (None, None) if unknown."""
    offs = rec.get("offsets") or {}
    if offs.get("wrist"):
        return tuple(float(v) for v in offs["wrist"]), "trial log"
    m = SESSION_RE.search(rec.get("notes") or "")
    if m:
        sid = m.group(1)
        if sid not in _sessions:
            f = SESSION_DIR / f"{sid}.json"
            try:
                _sessions[sid] = json.loads(f.read_text()).get("pick_offsets_mm") or {}
            except (OSError, ValueError):
                _sessions[sid] = {}
        w = _sessions[sid].get("wrist")
        if w:
            return tuple(float(v) for v in w), f"session {sid}"
    o = rec.get("offset") or {}
    if o.get("camera") == "wrist":
        return (float(o.get("dx", 0.0)), float(o.get("dy", 0.0))), "trial log"
    return None, None


def pairs(since=None, successful=False, cal=None):
    out = []
    for path in sorted(LOG_DIR.glob("*.jsonl")):
        if since and path.stem < since:
            continue
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            rep = rec.get("report") or {}
            est = rep.get("estimates") or {}
            w, b = (est.get("wrist") or {}).get("robot_mm"), (est.get("bolt") or {}).get("robot_mm")
            if not (w and b):
                continue
            if successful and str(rec.get("success")) != "1":
                continue
            if cal and rep.get("cal_id") != cal:
                continue
            wo, _src = wrist_offset_used(rec)
            out.append({"wrist": np.array(w, float), "bolt": np.array(b, float), "cal": rep.get("cal_id"),
                        "condition": rec.get("condition"), "success": rec.get("success"), "wrist_off": wo})
    return out


def main():
    ap = argparse.ArgumentParser(description="Suggest the Bolt's pick offset from logged dual trials")
    ap.add_argument("--since", help="only logs from this date on (YYYYMMDD)")
    ap.add_argument("--successful", action="store_true", help="only trials marked successful")
    ap.add_argument("--cal", help="only trials with this calibration id")
    ap.add_argument("--write", action="store_true", help="save the suggested Bolt offset in configs/pick_offsets.json")
    args = ap.parse_args()

    ps = pairs(args.since, args.successful, args.cal)
    if len(ps) < 3:
        sys.exit(f"Only {len(ps)} dual trial(s) with both cameras' robot positions in {LOG_DIR}/. "
                 "Run some dual trials with the perception engine first (pieces at several positions).")
    d = np.array([p["wrist"] - p["bolt"] for p in ps])          # wrist - bolt, mm, robot frame
    pos = np.array([p["wrist"] for p in ps])
    med = np.median(d, axis=0)
    q1, q3 = np.percentile(d, [25, 75], axis=0)
    cals = sorted({p["cal"] for p in ps if p["cal"]})
    print(f"{len(ps)} dual trials with both cameras (calibration id(s): {', '.join(cals) or '-'})")
    print(f"wrist - Bolt (robot frame): median x {med[0]:+.2f} mm (IQR {q1[0]:+.2f}..{q3[0]:+.2f}), "
          f"y {med[1]:+.2f} mm (IQR {q1[1]:+.2f}..{q3[1]:+.2f}); distance median "
          f"{np.median(np.hypot(d[:, 0], d[:, 1])):.2f} mm")
    if len(cals) > 1:
        print("  Note: more than one calibration id; consider --cal to keep one calibration.")

    # does it depend on where the piece is? d ~ a + B * position
    if len(ps) >= 6:
        X = np.c_[np.ones(len(ps)), pos - pos.mean(axis=0)]
        coef, *_ = np.linalg.lstsq(X, d, rcond=None)
        fit = X @ coef
        resid = d - fit
        span = pos.max(axis=0) - pos.min(axis=0)
        change = np.abs(coef[1:] * span[:, None]).sum(axis=0)       # mm change across the sampled area
        print(f"Position dependence: across the sampled area the difference changes by about "
              f"{change[0]:.1f} mm in x and {change[1]:.1f} mm in y "
              f"(residual after a linear fit {np.sqrt((resid ** 2).sum(axis=1).mean()):.2f} mm RMS).")
        if max(change) > 1.0:
            print("  More than 1 mm across the mat: a constant offset will leave errors at the edges. "
                  "Worth testing a height-aware (parallax) correction for the Bolt.")

    offs = load_offsets()
    cfg_w = offs.get("wrist", (0.0, 0.0))
    used = Counter(p["wrist_off"] for p in ps if p["wrist_off"] is not None)
    unknown = sum(1 for p in ps if p["wrist_off"] is None)
    if used:
        (wx, wy), n_used = used.most_common(1)[0]
        print(f"Wrist offset these trials ran with: dx {wx:+.1f} dy {wy:+.1f} mm ({n_used} of {len(ps)} trials)"
              + (f"; config file says dx {cfg_w[0]:+.1f} dy {cfg_w[1]:+.1f}" if (wx, wy) != tuple(cfg_w) else ""))
        if len(used) > 1:
            print("  Note: the trials used different wrist offsets "
                  + ", ".join(f"({a:+.1f}, {b:+.1f}) x{n}" for (a, b), n in used.items())
                  + "; the most common is used. Consider --since/--cal to keep one setting.")
        if unknown:
            print(f"  ({unknown} trial(s) with no record of their offset)")
    else:
        wx, wy = cfg_w
        print(f"No record of the offsets these trials used: assuming the config's wrist offset "
              f"dx {wx:+.1f} dy {wy:+.1f} mm.")
    bx, by = wx + med[0], wy + med[1]
    cx, cy = offs.get("bolt", (wx, wy))
    print(f"Config Bolt offset: dx {cx:+.1f} dy {cy:+.1f} mm.")
    print(f"Suggested Bolt offset: dx {bx:+.1f} dy {by:+.1f} mm   "
          f"(try: runTrials.py --perception bolt --bolt-dx {bx:.1f} --bolt-dy {by:.1f})")
    if args.write:
        data = json.loads(OFFSETS_FILE.read_text()) if OFFSETS_FILE.exists() else {"offsets_mm": {}}
        data.setdefault("offsets_mm", {})["bolt"] = {
            "dx": round(float(bx), 1), "dy": round(float(by), 1),
            "note": f"camera_offsets.py from {len(ps)} dual trials, wrist offset + median(wrist - bolt)"}
        OFFSETS_FILE.write_text(json.dumps(data, indent=2))
        print(f"Saved to {OFFSETS_FILE}.")


if __name__ == "__main__":
    main()
