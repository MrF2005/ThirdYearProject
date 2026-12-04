#!/usr/bin/env python3
"""
Offline comparison of the perception engine (TempCode, perception_engine/) with the original
pipeline (perception/, now in ../OriginalPipeline: a git worktree at tag original-final). No robot, no cameras. Added 2 Dec 2026.

Both pipelines get the same saved frames, clean and with simulated degradation (the same
vision.degrade() function NedVision's sliders use), and the script records, per frame and pipeline:
markers found, accepted pieces (colour, shape, position on the mat in mm, size), and time.

  original wrist:  pyniryo markers (whole pixels) -> 200 px warp -> detect_objects (x / w)
  original Bolt:   any-scale markers (sub-pixel) -> 400 px warp -> detect_objects, morph 11
  engine (both):   markers (sub-pixel for both) -> warp -> detect_objects (x / (w-1)) + repair
  recovery:        original on the whole frame before the markers; engine on the crop after

There is no hand-labelled ground truth, so the reference for each frame is every piece either
pipeline accepted on the CLEAN frame (same colour and shape within 10 mm = the same piece).
"Found" = a reference piece found again (same colour and shape, within 10 mm of the reference).

Usage (from ThirdYearProject; since the 4 Dec migration the original lives in ../OriginalPipeline):
    python3 scripts/compare_pipelines.py                      # all frames, all conditions
    python3 scripts/compare_pipelines.py --old ../OriginalPipeline --out logs/compare
Writes <out>/compare_<time>.csv (one row per frame x condition x pipeline) and .json (summary).
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from perception_engine import pipeline as P              # noqa: E402
from perception_engine import vision as NV               # noqa: E402
from perception_engine.profiles import bolt_profile, wrist_profile, COLOURS  # noqa: E402

MATCH_MM = 10.0
TRUE_MM = 38.5

CONDITIONS = [  # name, degrade settings (vision.degrade keys), colour gains (B, G, R) or None
    ("clean", {}, None),
    ("dark 0.6", {"deg_brightness": 0.6}, None),
    ("dark 0.8", {"deg_brightness": 0.8}, None),
    ("bright 1.25", {"deg_brightness": 1.25}, None),
    ("bright 1.5", {"deg_brightness": 1.5}, None),
    ("shadow 0.3", {"deg_shadow": 0.3}, None),
    ("shadow 0.45", {"deg_shadow": 0.45}, None),
    ("shadow 0.6", {"deg_shadow": 0.6}, None),
    ("blur 2", {"deg_blur": 2}, None),
    ("blur 4", {"deg_blur": 4}, None),
    ("noise 8", {"deg_noise": 8}, None),
    ("noise 16", {"deg_noise": 16}, None),
    ("cast cyan", {}, (1.15, 1.05, 0.85)),
    ("cast warm", {}, (0.85, 1.0, 1.15)),
]
DEG_DEFAULTS = {"deg_brightness": 1.0, "deg_shadow": 0.0, "deg_shadow_angle": 30, "deg_shadow_pos": 0.5,
                "deg_shadow_soft": 40, "deg_blur": 0, "deg_noise": 0}
RECOVERY_CHECK = [("shadow 0.45", "grayworld+clahe"), ("shadow 0.45", "clahe+retinex"),
                  ("cast cyan", "grayworld"), ("dark 0.6", "clahe")]


def load_old_vision(old_root):
    path = Path(old_root) / "perception" / "vision.py"
    spec = importlib.util.spec_from_file_location("old_vision", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sizes(path):
    try:
        data = json.loads(Path(path).read_text())
        return {k: float(v["mean_mm"]) for k, v in data.get("sizes", {}).items()}
    except (OSError, ValueError, KeyError):
        return {}


def degrade(img, cond):
    name, s, gains = cond
    out = img
    if s:
        out = NV.degrade(img, {**DEG_DEFAULTS, **s}, rng=np.random.default_rng(7))
    if gains:
        out = np.clip(out.astype(np.float32) * np.array(gains, np.float32), 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------------ the two pipelines, offline

class Original:
    """ThirdYearProject 66f6971: LocalPerception.grab_crop/find and BoltPerception.grab_view/find."""
    name = "original"

    def __init__(self, old_root):
        self.V = load_old_vision(old_root)
        self.wrist_sizes = load_sizes(Path(old_root) / "configs/piece_sizes.json")
        self.bolt_sizes = load_sizes(Path(old_root) / "configs/piece_sizes_bolt.json")
        hsv = {c: (list(lo), list(hi), inv) for c, (lo, hi, inv) in self.V.HSV_TUNED.items()}
        try:
            for c, v in json.loads((Path(old_root) / "configs/bolt_hsv.json").read_text()).get("hsv", {}).items():
                hsv[c] = (list(v["min"]), list(v["max"]), bool(v["invert_hue"]))
        except (OSError, ValueError, KeyError):
            pass
        self.bolt_hsv = hsv

    def run(self, img, cam, ratio, ws_short_mm, recovery=None):
        V = self.V
        if recovery:
            img = V.recover(img, recovery)                # whole frame, before the markers
        if cam == "wrist":
            ordered, _ = V.find_workspace(img, ratio)
            if ordered is None:
                return None, []
            crop = V.warp_workspace(img, ordered, ratio)
            mm = ws_short_mm / 200.0
            sizes = self.wrist_sizes
            table = {c: V.HSV_TUNED[c] for c in COLOURS}
            morph = 5
        else:
            ordered, _, _ = V.find_workspace_any_scale(img, ratio)
            if ordered is None:
                return None, []
            crop, _ = V.warp_workspace_px(img, ordered, ratio, 400)
            mm = ws_short_mm / 400.0
            sizes = self.bolt_sizes
            table = {c: self.bolt_hsv[c] for c in COLOURS}
            morph = max(3, int(round(5 * 400 / 200)) | 1)
        expected = lambda colour, shape: sizes.get(f"{colour}_{shape}", TRUE_MM)
        _, dets = V.detect_objects(crop, table, mm_per_px=mm, expected_mm=expected, tolerance=0.20,
                                   shape="ANY", morph=morph)
        return crop, dets


class Engine:
    name = "engine"

    def __init__(self):
        self.prof = {"wrist": wrist_profile(), "bolt": bolt_profile()}

    def run(self, img, cam, ratio, ws_short_mm, recovery=None):
        v = P.make_view(img, self.prof[cam], ratio, ws_short_mm, list(COLOURS), "ANY", 0.20,
                        recovery, True)
        return v["crop"], v["dets"]


# ------------------------------------------------------------------ frames

def frames(old_root):
    """[(name, camera, image, ratio, ws_short_mm)] from the saved snapshots."""
    out = []
    ref = {}
    for d in sorted((ROOT / "data/gui").glob("snap_*")):
        info = json.loads((d / "info.json").read_text())
        img = cv2.imread(str(d / "raw.png"))
        if img is None:
            continue
        # older snapshots have no mm_per_px: the short side measured that day (lab notes: 18 Nov
        # 165.6 mm, 20 Nov 167.1 mm), else 167 mm
        day = d.name[5:13]
        ws = float(info["mm_per_px"]) * 200.0 if info.get("mm_per_px") else \
            {"20261118": 165.6, "20261120": 167.1}.get(day, 167.0)
        ratio = float(info.get("workspace_ratio") or 1.0)
        out.append((d.name, "wrist", img, ratio, ws))
        ref[d.name[5:13]] = (ratio, ws)
    ratio, ws = ref.get("20261201", (1.0146, 167.94))      # the Bolt frames are from 1 Dec
    bolt = sorted((ROOT / "snapshots/bolt_live").glob("*_raw.jpg")) + \
        sorted((ROOT / "snapshots/bolt_probe").glob("bolt_*.jpg"))
    for f in bolt:
        img = cv2.imread(str(f))
        if img is not None:
            out.append((f"{f.parent.name}/{f.stem}", "bolt", img, ratio, ws))
    return out


def summarise_dets(dets, crop, ratio, ws_short_mm):
    """Accepted pieces as {key, x_mm, y_mm, w_mm, h_mm} on the mat (marker to marker = 0..1)."""
    if crop is None:
        return []
    long_mm = ws_short_mm * (ratio if ratio >= 1.0 else 1.0 / ratio)
    w_mm, h_mm = (long_mm, ws_short_mm) if ratio >= 1.0 else (ws_short_mm, long_mm)
    out = []
    for d in dets:
        if not d.get("ok"):
            continue
        out.append({"key": f"{d['color'].lower()} {d['shape'].lower()}", "x_mm": d["x_rel"] * w_mm,
                    "y_mm": d["y_rel"] * h_mm, "w_mm": d.get("w_mm"), "h_mm": d.get("h_mm"),
                    "repaired": bool(d.get("repair"))})
    return out


def match(ref, found):
    """[(ref piece, found piece or None)], greedy nearest within MATCH_MM, same colour and shape."""
    used, pairs = set(), []
    for r in ref:
        best, bd = None, MATCH_MM
        for i, f in enumerate(found):
            if i in used or f["key"] != r["key"]:
                continue
            dd = math.hypot(f["x_mm"] - r["x_mm"], f["y_mm"] - r["y_mm"])
            if dd <= bd:
                best, bd = i, dd
        if best is not None:
            used.add(best)
        pairs.append((r, None if best is None else found[best]))
    extra = [f for i, f in enumerate(found) if i not in used]
    return pairs, extra


def timed(fn, *a, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn(*a)
        dt = (time.perf_counter() - t0) * 1000
        best = dt if best is None else min(best, dt)
    return res, best


def main():
    ap = argparse.ArgumentParser(description="Compare the perception engine with the original pipeline, offline")
    ap.add_argument("--old", default=str(ROOT.parent / "OriginalPipeline"), help="the original project folder")
    ap.add_argument("--out", default="logs/compare")
    ap.add_argument("--reps", type=int, default=3, help="timing repeats per frame (best is kept)")
    args = ap.parse_args()

    pipes = [Original(args.old), Engine()]
    fr = frames(args.old)
    print(f"{len(fr)} frames: {sum(f[1] == 'wrist' for f in fr)} wrist, {sum(f[1] == 'bolt' for f in fr)} Bolt")
    rows, ref_by_frame = [], {}
    clean = {}
    for name, cam, img, ratio, ws in fr:
        h, w = img.shape[:2]
        # clean pass first: the reference is the union of both pipelines' accepted pieces
        res = {}
        for p in pipes:
            (crop, dets), ms = timed(p.run, img, cam, ratio, ws, reps=args.reps)
            res[p.name] = (summarise_dets(dets, crop, ratio, ws), crop is not None, ms)
        ref = list(res["original"][0])
        for f in res["engine"][0]:
            if not any(r["key"] == f["key"] and math.hypot(r["x_mm"] - f["x_mm"], r["y_mm"] - f["y_mm"]) <= MATCH_MM
                       for r in ref):
                ref.append(f)
        ref_by_frame[name] = ref
        clean[name] = res
        for cond in CONDITIONS:
            dimg = img if cond[0] == "clean" else degrade(img, cond)
            for p in pipes:
                if cond[0] == "clean":
                    found, markers, ms = res[p.name]
                else:
                    (crop, dets), ms = timed(p.run, dimg, cam, ratio, ws, reps=1)
                    found, markers = summarise_dets(dets, crop, ratio, ws), crop is not None
                pairs, extra = match(ref, found)
                own_clean = {f["key"]: f for f in clean[name][p.name][0]}
                drift = [math.hypot(f["x_mm"] - own_clean[f["key"]]["x_mm"], f["y_mm"] - own_clean[f["key"]]["y_mm"])
                         for _, f in pairs if f is not None and f["key"] in own_clean]
                rows.append({"frame": name, "camera": cam, "size": f"{w}x{h}", "condition": cond[0], "recovery": "none",
                             "pipeline": p.name, "markers": int(markers), "ref": len(ref),
                             "found": sum(f is not None for _, f in pairs), "extra": len(extra),
                             "drift_mm": round(float(np.mean(drift)), 2) if drift else "",
                             "repaired": sum(1 for f in found if f["repaired"]), "ms": round(ms, 1),
                             "pieces": "; ".join(f"{f['key']} ({f['x_mm']:.1f}, {f['y_mm']:.1f}) "
                                                 f"{(f['w_mm'] or 0):.1f}x{(f['h_mm'] or 0):.1f}" for f in found)})
        # recovery: same degraded frame, original (whole frame) vs engine (crop)
        for cname, rec in RECOVERY_CHECK:
            cond = next(c for c in CONDITIONS if c[0] == cname)
            dimg = degrade(img, cond)
            s = P.parse_recovery(rec)
            for p in pipes:
                (crop, dets), ms = timed(p.run, dimg, cam, ratio, ws, s, reps=1)
                found = summarise_dets(dets, crop, ratio, ws)
                pairs, extra = match(ref, found)
                rows.append({"frame": name, "camera": cam, "size": f"{w}x{h}", "condition": cname, "recovery": rec,
                             "pipeline": p.name, "markers": int(crop is not None), "ref": len(ref),
                             "found": sum(f is not None for _, f in pairs), "extra": len(extra), "drift_mm": "",
                             "repaired": sum(1 for f in found if f["repaired"]), "ms": round(ms, 1), "pieces": ""})
        print(f"  {name:45s} {cam:5s} {w}x{h}: reference {len(ref)} pieces; clean original "
              f"{len(res['original'][0])} ({res['original'][2]:.0f} ms), engine {len(res['engine'][0])} ({res['engine'][2]:.0f} ms)")

    # clean-frame agreement: same piece in both pipelines, position and size differences
    agree = []
    for name, res in clean.items():
        pairs, _ = match(res["original"][0], res["engine"][0])
        for o, e in pairs:
            if e is not None:
                agree.append({"frame": name, "piece": o["key"], "dpos_mm": math.hypot(o["x_mm"] - e["x_mm"], o["y_mm"] - e["y_mm"]),
                              "dx_mm": e["x_mm"] - o["x_mm"], "dy_mm": e["y_mm"] - o["y_mm"],
                              "dsize_mm": ((e["w_mm"] or 0) + (e["h_mm"] or 0) - (o["w_mm"] or 0) - (o["h_mm"] or 0)) / 2})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    with (out / f"compare_{stamp}.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # summary
    def agg(sel):
        ref = sum(r["ref"] for r in sel)
        return {"frames": len(sel), "markers": sum(r["markers"] for r in sel), "ref": ref,
                "found": sum(r["found"] for r in sel), "extra": sum(r["extra"] for r in sel),
                "recall": round(sum(r["found"] for r in sel) / ref, 3) if ref else None,
                "median_ms": round(float(np.median([r["ms"] for r in sel])), 1) if sel else None,
                "drift_mm": round(float(np.mean([r["drift_mm"] for r in sel if r["drift_mm"] != ""])), 2)
                if any(r["drift_mm"] != "" for r in sel) else None}
    summary = {"time": stamp, "frames": [f[0] for f in fr], "by": {}, "recovery": {}, "agreement": agree}
    print("\nRecall against the clean reference (found / reference pieces), markers found, false extras, median ms")
    for cam in ("wrist", "bolt"):
        for cond in [c[0] for c in CONDITIONS]:
            line = f"  {cam:5s} {cond:12s}"
            for p in ("original", "engine"):
                sel = [r for r in rows if r["camera"] == cam and r["condition"] == cond and r["recovery"] == "none" and r["pipeline"] == p]
                a = agg(sel)
                summary["by"][f"{cam}|{cond}|{p}"] = a
                line += f" | {p[:4]} {a['found']:2d}/{a['ref']:2d} mk {a['markers']}/{a['frames']} +{a['extra']} {a['median_ms']:6.1f} ms"
            print(line)
    print("\nRecovery (degraded frame, then recovery): original on the whole frame, engine on the crop")
    for cam in ("wrist", "bolt"):
        for cname, rec in RECOVERY_CHECK:
            line = f"  {cam:5s} {cname:12s} {rec:16s}"
            for p in ("original", "engine"):
                sel = [r for r in rows if r["camera"] == cam and r["condition"] == cname and r["recovery"] == rec and r["pipeline"] == p]
                a = agg(sel)
                summary["recovery"][f"{cam}|{cname}|{rec}|{p}"] = a
                line += f" | {p[:4]} {a['found']:2d}/{a['ref']:2d} {a['median_ms']:7.1f} ms"
            print(line)
    if agree:
        d = np.array([a["dpos_mm"] for a in agree])
        print(f"\nClean frames, same piece in both: {len(agree)} pairs; position difference median {np.median(d):.2f} mm, "
              f"max {d.max():.2f} mm; size difference median {np.median([a['dsize_mm'] for a in agree]):+.2f} mm")
    (out / f"compare_{stamp}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {out / f'compare_{stamp}.csv'} and .json")


if __name__ == "__main__":
    main()
