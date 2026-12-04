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


def find_markers(img, prof, ratio):
    """(ordered, candidates): the 4 workspace markers with sub-pixel centres, or (None, candidates)."""
    if prof.markers == "any_scale":
        ordered, cands, _ = vision.find_workspace_any_scale(img, ratio)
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
              repair=True):
    """One frame through the whole pipeline.

    Returns {"crop", "ordered", "px_per_mm", "dets", "error", "mm_per_px"}; crop is None on failure.
    px_per_mm is source-image pixels per mm on the mat (logged; the score's tie-break).
    """
    mm = prof.mm_per_px(ws_short_mm)
    view = {"crop": None, "ordered": None, "px_per_mm": None, "dets": [], "error": "", "mm_per_px": mm}
    if img is None:
        view["error"] = f"no {prof.name} frame"
        return view
    on = (recovery or {}).get("rec_on", "crop")
    work = vision.recover(img, recovery) if recovery and on == "frame" else img
    ordered, _ = find_markers(work, prof, ratio)
    whole = bool(recovery) and on == "frame"
    if ordered is None and recovery and on == "auto":
        # markers lost: try again on the recovered whole frame (what the original pipeline did)
        work = vision.recover(img, recovery)
        ordered, _ = find_markers(work, prof, ratio)
        whole = ordered is not None
    view["recovered_on"] = "frame" if whole else ("crop" if recovery else "none")
    if ordered is None:
        view["error"] = "workspace not found" + (" (all 4 markers, id-ordered)" if prof.markers == "any_scale" else "")
        return view
    crop, _ = vision.warp_workspace_px(work, ordered, ratio, prof.crop_short_px)
    if not whole:
        crop = recover_crop(crop, recovery, mm)
    view.update(crop=crop, ordered=ordered, px_per_mm=vision.marker_quad_px_per_mm(ordered, ws_short_mm, ratio),
                dets=detect(crop, prof, mm, colours, shape, tolerance, repair))
    return view


def square_angle(shape, angle_deg):
    """A square's rotation normalised to [-45, 45) degrees as Niryo's vision does; circles 0."""
    return (angle_deg + 45.0) % 90.0 - 45.0 if shape == "SQUARE" else 0.0


def candidate_log(dets):
    return "; ".join(f"{d['color']} {d['shape']} {d['reason']} {'ok' if d['ok'] else 'REJECTED'}"
                     for d in dets) or "no blobs"
