"""PERCEPTION layer, image side: pure OpenCV functions on camera frames. No robot calls.

Used by vision_gui.py for the live view, and intended as the place where the
degradation (for experiments) and recovery (CLAHE, Retinex, grey-world, ...) steps
live, so the same code can later be plugged into a local Perception class.

Pipeline:  frame -> degrade() -> recover() -> find_workspace() -> warp crop -> detect_local()
"""
import math

import cv2
import numpy as np
from pyniryo.vision.markers_detection import (
    complicated_sort_markers,
    extract_sub_img,
    find_markers_from_img_thresh,
    sort_markers_detection,
)

# Same values as pyniryo.vision.enums.ColorHSV: (min HSV, max HSV, invert hue).
# OpenCV HSV: H 0-179, S 0-255, V 0-255. Invert hue keeps H in [0, min] or [max, 179],
# which is how red wraps round the hue circle.
HSV_PRESETS = {
    "RED": ([15, 80, 75], [170, 255, 255], True),
    "GREEN": ([40, 60, 75], [85, 255, 255], False),
    "BLUE": ([90, 50, 85], [125, 255, 255], False),
    "ANY": ([0, 50, 100], [179, 255, 255], False),
}
CORNER_MARGIN = 0.12  # fraction of the crop treated as 'marker corner' by detect_local()


def decode_jpeg(raw):
    """pyniryo's uncompress_image() breaks on NumPy 2, so decode the JPEG directly."""
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- degradation (simulated)

def degrade(img, s, rng=None):
    """Simulated degradation. s keys: deg_brightness, deg_shadow, deg_shadow_angle,
    deg_shadow_pos, deg_shadow_soft, deg_blur, deg_noise."""
    out = img
    if s["deg_brightness"] != 1.0 or s["deg_shadow"] > 0:
        f = img.astype(np.float32)
        if s["deg_brightness"] != 1.0:
            f *= s["deg_brightness"]
        if s["deg_shadow"] > 0:
            f *= shadow_map(img.shape[:2], s["deg_shadow"], s["deg_shadow_angle"],
                            s["deg_shadow_pos"], s["deg_shadow_soft"])[..., None]
        out = np.clip(f, 0, 255).astype(np.uint8)
    k = int(s["deg_blur"])
    if k > 0:
        out = cv2.GaussianBlur(out, (2 * k + 1, 2 * k + 1), 0)
    n = float(s["deg_noise"])
    if n > 0:
        rng = rng or np.random.default_rng()
        out = np.clip(out.astype(np.float32) + rng.normal(0, n, out.shape), 0, 255).astype(np.uint8)
    return out


def shadow_map(shape, strength, angle_deg, pos, softness):
    """Multiplier image (1 = lit) for a straight cast shadow edge with a soft penumbra."""
    h, w = shape
    a = math.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d = xs * math.cos(a) + ys * math.sin(a)
    lo, hi = float(d.min()), float(d.max())
    edge = lo + (hi - lo) * pos
    inside = 1.0 / (1.0 + np.exp(np.clip((d - edge) / max(1.0, float(softness)), -50, 50)))
    return 1.0 - strength * inside


# ---------------------------------------------------------------- recovery

def gray_world(img):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    return np.clip(f * (means.mean() / means), 0, 255).astype(np.uint8)


def retinex(img, sigma=40):
    """Single-scale Retinex: log(I) - log(blur(I)), stretched per channel (1st-99th percentile)."""
    f = img.astype(np.float32) + 1.0
    small = cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / 4.0), (img.shape[1], img.shape[0]))
    r = np.log(f) - np.log(blur)
    out = np.empty_like(r)
    for c in range(3):
        lo, hi = np.percentile(r[..., c], (1, 99))
        out[..., c] = (r[..., c] - lo) / max(hi - lo, 1e-6) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(img, clip=2.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gamma(img, g):
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / g)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def recover(img, s):
    """Recovery steps in a fixed order. s keys: rec_grayworld, rec_retinex, rec_clahe,
    rec_clahe_clip, rec_gamma."""
    out = img
    if s["rec_grayworld"]:
        out = gray_world(out)
    if s["rec_retinex"]:
        out = retinex(out)
    if s["rec_clahe"]:
        out = clahe(out, s["rec_clahe_clip"])
    if abs(float(s["rec_gamma"]) - 1.0) > 1e-3:
        out = gamma(out, float(s["rec_gamma"]))
    return out


# ---------------------------------------------------------------- workspace markers

def find_workspace(img, ratio=1.0):
    """Same steps as pyniryo extract_img_markers, but also returns the markers for drawing.

    Returns (ordered, candidates): ordered is the 4 corner markers in pyniryo's order
    (or None if the workspace was not found), candidates is every marker-like blob.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 25)
    cands = find_markers_from_img_thresh(thresh) or []
    ordered = None
    if 0 < len(cands) <= 6:
        ordered = sort_markers_detection(cands) if len(cands) == 4 else \
            complicated_sort_markers(cands, workspace_ratio=ratio)
        if ordered is not None and len(ordered) != 4:
            ordered = None
    return (list(ordered) if ordered is not None else None), cands


def warp_workspace(img, ordered, ratio=1.0):
    """Perspective-warp the workspace (200 px on the short side, as pyniryo does)."""
    return extract_sub_img(img, ordered, ratio_w_h=ratio) if ordered else None


# ---------------------------------------------------------------- colour and shape

def hsv_mask(img, hsv_min, hsv_max, invert_hue=False, morph=5):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo = [int(v) for v in hsv_min]
    hi = [int(v) for v in hsv_max]
    if not invert_hue:
        mask = cv2.inRange(hsv, tuple(lo), tuple(hi))
    else:
        h_a, h_b = sorted([lo[0], hi[0]])
        mask = cv2.bitwise_or(cv2.inRange(hsv, (0, lo[1], lo[2]), (h_a, hi[1], hi[2])),
                              cv2.inRange(hsv, (h_b, lo[1], lo[2]), (179, hi[1], hi[2])))
    k = int(morph)
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def classify(contour):
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    n = len(cv2.approxPolyDP(contour, 0.04 * peri, True))
    circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0
    if n == 4:
        return "SQUARE", circ
    if n == 3:
        return "TRIANGLE", circ
    if circ > 0.75:
        return "CIRCLE", circ
    return f"OTHER({n})", circ


def detect_local(crop, s, max_objects=10):
    """Colour threshold + contours on the workspace crop.

    An approximation of the Niryo pipeline (same HSV presets), not the robot's exact code.
    Returns (mask, detections); positions are relative to the crop (0-1), like detect_object().
    """
    mask = hsv_mask(crop, s["hsv_min"], s["hsv_max"], s["invert_hue"], s["morph"])
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    h, w = crop.shape[:2]
    dets = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:max_objects]:
        area = cv2.contourArea(c)
        if area < s["min_area"]:
            break
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        if s.get("ignore_corners", True):
            # The marker rings sit in the crop corners and can pass a dark-blue threshold.
            xr, yr = cx / w, cy / h
            if min(xr, 1 - xr) < CORNER_MARGIN and min(yr, 1 - yr) < CORNER_MARGIN:
                continue
        _, (rw, rh), ang = cv2.minAreaRect(c)
        shape, circ = classify(c)
        dets.append({"id": len(dets) + 1, "shape": shape, "x_rel": cx / w, "y_rel": cy / h,
                     "area_px": area, "angle_deg": ang, "circularity": circ, "w_px": rw, "h_px": rh,
                     "contour": c, "centre_px": (cx, cy)})
    return mask, dets


def image_stats(img, bins=64):
    """Brightness, channel means, green cast index and a normalised RGB histogram."""
    hist = [cv2.calcHist([img], [c], None, [bins], [0, 256]).ravel() for c in (2, 1, 0)]
    peak = max(float(x.max()) for x in hist) or 1.0
    b, g, r = (float(v) for v in img.reshape(-1, 3).mean(axis=0))
    return {
        "brightness": float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()),
        "mean_rgb": [r, g, b],
        "green_cast": g / max((r + b) / 2.0, 1e-6),
        "hist": [[round(float(v) / peak, 4) for v in x] for x in hist],
    }
