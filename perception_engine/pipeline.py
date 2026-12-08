"""PERCEPTION ENGINE layer: one image pipeline for both cameras. No robot calls, no camera access.

    frame -> markers (sub-pixel) -> warp to the workspace crop -> recovery (crop only) -> detection

The camera-specific parts come from the profile (perception_engine/profiles.py). Changes from the
1 Dec code it replaces (LocalPerception / BoltPerception):

  * the wrist camera's marker centres are refined to sub-pixel accuracy too (the same refinement
    the Bolt already used); pyniryo rounds them to whole pixels, about +/-0.3 mm on the mat
  * the wrist crop is warped with those sub-pixel centres (vision.warp_workspace_px, same 200 px size)
  * positions use x / (w - 1) (vision._describe): the markers sit on crop pixels 0 and w-1
  * recovery (grey-world, Retinex, CLAHE, gamma) runs on the workspace crop, not the whole frame.
    For the Bolt the whole frame is mostly desk and floor, so whole-frame grey-world and the Retinex
    stretch were set by things that are not the mat, and at 4K they cost 0.1-0.7 s per frame;
    on the crop each step takes a few ms and both cameras are corrected from the same region.
    The Retinex blur is set in mm (RETINEX_SIGMA_MM), so it is the same size on both crops.
  * strict-mask rejects are retried with vision.repair_rejected (the blue square in clean light)

Where recovery runs (4 Dec 2026), set with parse_recovery(text, on):
  crop   after the markers, on the workspace crop (the default above; fast, but cannot help when the
         markers themselves are lost: wrist at shadow 0.45, 15/19 pieces vs 18/19 on the whole frame)
  frame  on the whole frame before the markers, as the original pipeline did (vision.recover)
  auto   crop as usual; if the markers are not found, recover the whole frame and look again
The view records where it ran (view["recovered_on"]: none, crop or frame).
"""
import math
import time

import cv2

from perception_engine import vision

RETINEX_SIGMA_MM = 30.0
RECOVERY_KEYS = ("grayworld", "retinex", "clahe")
RECOVERY_PLACES = ("crop", "frame", "auto")
DEFAULT_RECOVERY = {"rec_grayworld": False, "rec_retinex": False, "rec_clahe": False,
                    "rec_clahe_clip": 2.0, "rec_gamma": 1.0}


def parse_recovery(text, on="crop"):
    """'clahe+retinex' -> vision.recover() settings, or None for '' / 'none'. on: crop, frame or auto."""
    if on not in RECOVERY_PLACES:
        raise ValueError(f"unknown recovery place {on!r} (crop, frame, auto)")
    if not text or text.lower() == "none":
        return None
    s = dict(DEFAULT_RECOVERY)
    s["rec_on"] = on
    for part in text.lower().replace(",", "+").split("+"):
        part = part.strip()
        if part.startswith("gamma"):
            s["rec_gamma"] = float(part[5:].lstrip("=") or 1.0)
        elif part in RECOVERY_KEYS:
            s["rec_" + part] = True
        elif part:
            raise ValueError(f"unknown recovery step {part!r} (grayworld, retinex, clahe, gammaN)")
    return s


def recovery_label(s):
    if not s:
        return "none"
    steps = [k for k in RECOVERY_KEYS if s.get("rec_" + k)]
    if abs(float(s.get("rec_gamma", 1.0)) - 1.0) > 1e-3:
        steps.append(f"gamma{s['rec_gamma']:g}")
    label = "+".join(steps) or "none"
    on = s.get("rec_on", "crop")
    return label if label == "none" or on == "crop" else f"{label}@{on}"


def recover_crop(crop, s, mm_per_px):
    """vision.recover() on the workspace crop, with the Retinex blur fixed in mm."""
    if not s or crop is None:
        return crop
    out = crop
    if s.get("rec_grayworld"):
        out = vision.gray_world(out)
    if s.get("rec_retinex"):
        sigma_px = RETINEX_SIGMA_MM / mm_per_px if mm_per_px else 40
        out = vision.retinex(out, sigma=sigma_px)
    if s.get("rec_clahe"):
        out = vision.clahe(out, s.get("rec_clahe_clip", 2.0))
    if abs(float(s.get("rec_gamma", 1.0)) - 1.0) > 1e-3:
        out = vision.gamma(out, float(s["rec_gamma"]))
    return out


def find_markers(img, prof, ratio, prior=None):
    """(ordered, candidates): the 4 workspace markers with sub-pixel centres, or (None, candidates).

    prior: the fixed camera's last good corners (any_scale only, 8 Dec 2026), see vision.select_workspace."""
    if prof.markers == "any_scale":
        ks = prof.max_keystone if prof.max_keystone is not None else vision.WS_MAX_KEYSTONE
        ordered, cands, _ = vision.find_workspace_any_scale(img, ratio, prior=prior, max_keystone=ks)
        return ordered, cands
    ordered, cands = vision.find_workspace(img, ratio)
    if ordered is None:
        return None, cands
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return [vision._refine_marker(gray, m, 1.0) for m in ordered], cands


def detect(crop, prof, mm_per_px, colours, shape="ANY", tolerance=0.20, repair=True):
    """All candidates (accepted and rejected) on a crop, accepted first, largest first."""
    _, dets = vision.detect_objects(crop, prof.hsv_table(colours), mm_per_px=mm_per_px,
                                    expected_mm=prof.expected_fn(), tolerance=tolerance,
                                    shape=(shape or "ANY").upper(), morph=prof.morph, repair=repair)
    return dets


def make_view(img, prof, ratio, ws_short_mm, colours, shape="ANY", tolerance=0.20, recovery=None,
              repair=True, fixed=None, prior=None):
    """One frame through the whole pipeline.

    Returns {"crop", "ordered", "px_per_mm", "dets", "error", "mm_per_px", "keystone", "markers_src"};
    crop is None on failure. px_per_mm is source-image pixels per mm on the mat (logged; the score's
    tie-break). fixed: 4 marker centres [[x, y], ...] in full-resolution pixels to use instead of
    finding the markers in this frame (MarkerCache, 4 Dec 2026). prior: the last good corners, so a
    set of markers far from them (e.g. keyboard keys) is refused (8 Dec 2026).
    """
    mm = prof.mm_per_px(ws_short_mm)
    view = {"crop": None, "ordered": None, "px_per_mm": None, "dets": [], "error": "", "mm_per_px": mm,
            "keystone": None, "markers_src": None}
    if img is None:
        view["error"] = f"no {prof.name} frame"
        return view
    # 7 Dec 2026: light on the raw frame (before any recovery); replaced by the raw workspace crop below
    # once the markers are found. light_on says which, so frame values are not mistaken for mat values.
    view["light"], view["light_on"] = vision.light_stats(img), "frame"
    on = (recovery or {}).get("rec_on", "crop")
    work = vision.recover(img, recovery) if recovery and on == "frame" else img
    whole = bool(recovery) and on == "frame"
    if fixed is not None:
        ordered = [vision.FullResMarker(x, y, 20, "saved") for x, y in fixed]
        view["markers_src"] = "saved"
    else:
        ordered, _ = find_markers(work, prof, ratio, prior)
        if ordered is None and recovery and on == "auto":
            # markers lost: try again on the recovered whole frame (what the original pipeline did)
            work = vision.recover(img, recovery)
            ordered, _ = find_markers(work, prof, ratio, prior)
            whole = ordered is not None
        view["markers_src"] = "found" if ordered is not None else None
    view["recovered_on"] = "frame" if whole else ("crop" if recovery else "none")
    if ordered is None:
        view["error"] = "workspace not found" + (" (all 4 markers, id-ordered)" if prof.markers == "any_scale" else "")
        return view
    ks = vision.keystone(ordered)
    view["keystone"] = None if ks is None else round(float(ks), 3)
    if fixed is None and prof.max_keystone is not None and ks is not None and ks > prof.max_keystone:
        # 4 Dec 2026: with a marker hidden by the arm the finder took the robot base's ring for it
        view["error"] = (f"markers implausible (keystone {ks:.0%}, limit {prof.max_keystone:.0%}): "
                         f"a marker hidden or something else taken for one")
        view["markers_src"] = "rejected"
        return view
    crop, _ = vision.warp_workspace_px(work, ordered, ratio, prof.crop_short_px)
    raw_crop = crop if work is img else vision.warp_workspace_px(img, ordered, ratio, prof.crop_short_px)[0]
    view["light"], view["light_on"] = vision.light_stats(raw_crop), "mat"
    if not whole:
        crop = recover_crop(crop, recovery, mm)
    view.update(crop=crop, ordered=ordered, px_per_mm=vision.marker_quad_px_per_mm(ordered, ws_short_mm, ratio),
                dets=detect(crop, prof, mm, colours, shape, tolerance, repair))
    return view


def mean_light(views):
    """Mean light_stats over a detection's frames, preferring the mat crop; None if no frame had any.

    7 Dec 2026: {"brightness", "cast", "clipped_pct", "on": "mat" | "frame", "frames": n}."""
    have = [v for v in views if v.get("light")]
    mat = [v for v in have if v.get("light_on") == "mat"]
    use = mat or have
    if not use:
        return None
    out = {k: round(sum(v["light"][k] for v in use) / len(use), 3) for k in ("brightness", "cast", "clipped_pct")}
    out.update(on="mat" if mat else "frame", frames=len(use))
    return out


class MarkerCache:
    """The last good marker centres of a camera that does not move (the Bolt on its tripod), 4 Dec 2026.

    When the arm hides a marker, the frame's own markers fail; the saved ones are used instead, but
    only if the camera has not moved: the markers that are still visible must sit where they were
    (image patches around the saved centres match the reference patches, within max_shift px).
    """

    def __init__(self, half=40, search=12, min_score=0.8, max_shift=3.0, min_matched=2, refresh_s=2.0, path=None):
        self.half, self.search, self.min_score = half, search, min_score
        self.max_shift, self.min_matched, self.refresh_s = max_shift, min_matched, refresh_s
        self.pts, self.shape, self.patches, self.t = None, None, None, 0.0
        self.path = path              # saved here, so an engine restart has them (still checked before use)
        if path is not None:
            self.load()

    def load(self):
        try:
            import numpy as np
            d = np.load(self.path, allow_pickle=False)
            pts, shape = d["pts"].tolist(), tuple(int(v) for v in d["shape"])
            patches = [d[f"p{i}"] if d[f"p{i}"].size else None for i in range(4)]
        except (OSError, KeyError, ValueError):
            return False
        self.pts, self.shape, self.patches, self.t = pts, shape, patches, 0.0
        return True

    def save(self):
        if self.path is None:
            return
        try:
            import numpy as np
            from pathlib import Path
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            arrays = {f"p{i}": (p if p is not None else np.zeros((0, 0), np.uint8)) for i, p in enumerate(self.patches)}
            tmp = str(self.path) + ".tmp.npz"
            np.savez(tmp, pts=np.array(self.pts, float), shape=np.array(self.shape), **arrays)
            import os
            os.replace(tmp, self.path)
        except OSError:
            pass

    def _patch(self, gray, x, y, pad=0):
        h = self.half + pad
        xi, yi = int(round(x)), int(round(y))
        if xi - h < 0 or yi - h < 0 or xi + h + 1 > gray.shape[1] or yi + h + 1 > gray.shape[0]:
            return None
        return gray[yi - h:yi + h + 1, xi - h:xi + h + 1]

    def update(self, img, ordered, now=None):
        now = time.time() if now is None else now
        pts = [list(m.center_f() if hasattr(m, "center_f") else m.get_center()) for m in ordered]
        same = (self.pts is not None and self.shape == img.shape[:2]
                and max(math.dist(a, b) for a, b in zip(pts, self.pts)) < 1.0)
        if same and now - self.t < self.refresh_s:
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.pts, self.shape, self.t = pts, img.shape[:2], now
        self.patches = [self._patch(gray, x, y) for x, y in pts]
        if not same:
            self.save()

    def ready(self, img):
        return self.pts is not None and img is not None and self.shape == img.shape[:2]

    def check(self, img):
        """(ok, {"matched", "scores", "shifts_px"}): has the camera stayed put?"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scores, shifts, matched, moved = [], [], 0, False
        for (x, y), ref in zip(self.pts, self.patches):
            win = self._patch(gray, x, y, self.search)
            if ref is None or win is None:
                scores.append(None)
                shifts.append(None)
                continue
            res = cv2.matchTemplate(win, ref, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(res)
            shift = math.hypot(loc[0] - self.search, loc[1] - self.search)
            scores.append(round(float(best), 3))
            shifts.append(round(shift, 1))
            if best >= self.min_score:
                if shift <= self.max_shift:
                    matched += 1
                else:
                    moved = True
        ok = matched >= self.min_matched and not moved
        return ok, {"matched": matched, "scores": scores, "shifts_px": shifts}


def square_angle(shape, angle_deg):
    """A square's rotation normalised to [-45, 45) degrees as Niryo's vision does; circles 0."""
    return (angle_deg + 45.0) % 90.0 - 45.0 if shape == "SQUARE" else 0.0


def candidate_log(dets):
    return "; ".join(f"{d['color']} {d['shape']} {d['reason']} {'ok' if d['ok'] else 'REJECTED'}"
                     for d in dets) or "no blobs"
