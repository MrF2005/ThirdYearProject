#!/usr/bin/env python3
"""Live view of the Femto Bolt's RGB camera, for positioning it over the Test_2 mat.

Run from the project root (opens an OpenCV window; q or Esc quits):
    python3 scripts/bolt_live.py
    python3 scripts/bolt_live.py --res 3840x2160      # full resolution (slower)
    python3 scripts/bolt_live.py --index 0           # skip the camera search

What it shows:
  - centre cross and a thirds grid
  - marker check: whether Niryo's 4 workspace markers are found, using pyniryo's own
    detector, with their outlines drawn on the frame
  - an inset of the warped workspace: what the detector will work on from this view
  - for the mat region: sharpness, brightness, % clipped (washed-out) and % very dark pixels
  - tilt: how far the marker quadrilateral is from a rectangle (0 % = looking straight
    down). Aim low: a tilted camera sees the top of each piece shifted sideways by
    roughly piece height x tan(tilt), which becomes a position error.

Keys: s = save a snapshot (raw + annotated) to snapshots/bolt_live/,
      g = grid on/off, m = marker detection on/off, q / Esc = quit
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:  # pyniryo exposes its vision helpers in pyniryo.vision (and at top level in 1.x)
    from pyniryo.vision import debug_markers, extract_img_workspace
except ImportError:
    try:
        from pyniryo import debug_markers, extract_img_workspace
    except ImportError:
        debug_markers = extract_img_workspace = None

BOLT_SIGNATURE = (3840, 2160)  # only the Bolt delivers this, so it identifies the camera
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, AMBER, WHITE = (60, 200, 60), (60, 60, 230), (0, 190, 255), (240, 240, 240)


def find_bolt(max_index=4):
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, BOLT_SIGNATURE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, BOLT_SIGNATURE[1])
        frame = None
        for _ in range(5):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        cap.release()
        if frame is not None and tuple(frame.shape[1::-1]) == BOLT_SIGNATURE:
            return i
    return None


def open_bolt(index, width, height, timeout=6.0):
    """Open the camera and wait for the first good frame.

    After a resolution change, macOS (AVFoundation) restarts the capture session and the first
    reads can fail for a second or two, so failures are expected here and retried.
    Returns (cap, first_frame) or (None, None).
    """
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame
        time.sleep(0.05)
    cap.release()
    return None, None


def detect_markers(frame, ratio):
    """Return (warped workspace or None, annotated frame or None) using pyniryo."""
    if extract_img_workspace is None:
        return None, None
    try:
        warped = extract_img_workspace(frame, workspace_ratio=ratio)
    except Exception:
        warped = None
    annotated = None
    try:
        res = debug_markers(frame)
        annotated = res[-1] if isinstance(res, tuple) else res
        if not isinstance(annotated, np.ndarray) or annotated.shape != frame.shape:
            annotated = None
    except Exception:
        annotated = None
    return warped, annotated


def marker_quad(annotated, frame):
    """Rough marker centres from the drawing pyniryo adds (pixels that changed).

    Only used for the tilt read-out, so it is deliberately simple: cluster the changed
    pixels into the 4 largest blobs and take their centroids.
    """
    if annotated is None:
        return None
    diff = cv2.absdiff(annotated, frame).max(axis=2)
    mask = (diff > 40).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n < 5:
        return None
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:4] + 1
    pts = cents[order].astype(np.float32)
    # order around the centre so opposite sides can be compared
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def tilt_percent(quad):
    """0 % for a rectangle (camera square-on); grows with keystone distortion."""
    if quad is None:
        return None
    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    a = abs(sides[0] - sides[2]) / max(sides[0], sides[2])
    b = abs(sides[1] - sides[3]) / max(sides[1], sides[3])
    return 100.0 * max(a, b)


def quality(img):
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "sharp": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        "bright": float(grey.mean()),
        "clipped": float((img.max(axis=2) >= 250).mean() * 100),
        "dark": float((grey <= 15).mean() * 100),
    }


def put_lines(img, lines, x, y, scale):
    for text, colour in lines:
        (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
        cv2.rectangle(img, (x - 6, y - 4), (x + w + 6, y + h + base + 4), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y + h), FONT, scale, colour, max(1, int(scale * 2)), cv2.LINE_AA)
        y += h + base + 12
    return y


def draw_grid(img):
    h, w = img.shape[:2]
    for k in (1, 2):
        cv2.line(img, (w * k // 3, 0), (w * k // 3, h), (200, 200, 200), 1)
        cv2.line(img, (0, h * k // 3), (w, h * k // 3), (200, 200, 200), 1)
    cv2.drawMarker(img, (w // 2, h // 2), WHITE, cv2.MARKER_CROSS, max(20, w // 40), 2)


def engine_holding_bolt():
    """4 Dec 2026: the process sharing the robot, if it also holds the Bolt (the perception engine).

    Reads ~/.ned2_owner.json (written by execution/connection.py's RobotBroker). Opening the Bolt here
    while the engine runs takes the camera over at 1080p and the engine loses its frames."""
    import json
    import os
    try:
        o = json.loads((Path.home() / ".ned2_owner.json").read_text())
        os.kill(int(o["pid"]), 0)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return o if o.get("holds_bolt") else None


def main():
    ap = argparse.ArgumentParser(description="Live view for positioning the Femto Bolt.")
    ap.add_argument("--index", type=int, help="camera index (default: find the Bolt by its 4K mode)")
    ap.add_argument("--res", default="1920x1080", help="capture resolution, e.g. 1920x1080 or 3840x2160")
    ap.add_argument("--ratio", type=float, default=1.0, help="workspace ratio for the warp (default 1.0)")
    ap.add_argument("--detect-every", type=int, default=1, help="run marker detection every N frames")
    ap.add_argument("--force", action="store_true", help="open the Bolt even if the perception engine holds it")
    args = ap.parse_args()

    holder = engine_holding_bolt()
    if holder and not args.force:
        print(f"{holder.get('owner')} ({holder.get('folder')}, pid {holder.get('pid')}) is using the Femto Bolt.")
        print("Opening it here would switch it to 1080p and the engine would lose its frames.")
        print("Stop the engine first (Ctrl+C), position the Bolt, then restart the engine. --force to override.")
        return

    width, height = (int(v) for v in args.res.lower().split("x"))
    index = args.index if args.index is not None else find_bolt()
    if index is None:
        print("Femto Bolt not found (no camera delivered 3840x2160). Is it plugged in, and does")
        print("Terminal have Camera permission? Try --index N.")
        return
    if extract_img_workspace is None:
        print("pyniryo vision functions not found: showing the feed without the marker check.")

    cap, first = open_bolt(index, width, height)
    if cap is None:
        print(f"Could not get frames from camera index {index} (waited 6 s).")
        return
    print(f"Capturing at {first.shape[1]}x{first.shape[0]}.")

    out_dir = Path("snapshots/bolt_live")
    win = "Femto Bolt live view (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    show_grid, show_markers = True, extract_img_workspace is not None
    warped = annotated = None
    n, fps, t_prev, det_ms = 0, 0.0, time.perf_counter(), 0.0
    print(f"Bolt on index {index}. Keys: s snapshot, g grid, m markers, q quit.")

    fails, reopened = 0, False
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            # Dropped frames happen (session restarts, USB hiccups): keep the window alive and
            # retry, reopen the camera once after ~2 s, and only give up after ~6 s in total.
            fails += 1
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
            if fails == 60 and not reopened:
                print("No frames for ~2 s: reopening the camera.")
                cap.release()
                cap, _ = open_bolt(index, width, height)
                reopened = True
                if cap is None:
                    print("Could not reopen the camera.")
                    break
            elif fails > 200:
                print("Lost the camera feed (no frames for several seconds).")
                break
            continue
        fails = 0
        n += 1
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now

        if show_markers and n % max(1, args.detect_every) == 0:
            t0 = time.perf_counter()
            warped, annotated = detect_markers(frame, args.ratio)
            det_ms = (time.perf_counter() - t0) * 1000
            fresh = True
        else:
            fresh = False

        view = annotated.copy() if (show_markers and fresh and annotated is not None) else frame.copy()
        fh, fw = view.shape[:2]
        scale = fw / 1920 * 0.8
        if show_grid:
            draw_grid(view)

        found = show_markers and warped is not None
        region = warped if found else frame[fh // 4: 3 * fh // 4, fw // 4: 3 * fw // 4]
        q = quality(region)
        tilt = tilt_percent(marker_quad(annotated, frame)) if (found and fresh) else None

        if not show_markers:
            marker_line = ("Markers: detection off (m)", AMBER)
        elif found:
            marker_line = ("Markers: 4/4 found", GREEN)
        else:
            marker_line = ("Markers: NOT all found", RED)
        lines = [
            marker_line,
            (f"Tilt: {tilt:.0f} % (aim for < 10 %)" if tilt is not None else "Tilt: -",
             GREEN if (tilt is not None and tilt < 10) else AMBER),
            (f"Sharpness {q['sharp']:.0f}   Brightness {q['bright']:.0f}/255", WHITE),
            (f"Clipped {q['clipped']:.1f} %   Very dark {q['dark']:.1f} %",
             RED if q["clipped"] > 2 else WHITE),
            (f"{fw}x{fh}   {fps:.1f} fps   detect {det_ms:.0f} ms", WHITE),
            ("s snapshot   g grid   m markers   q quit", WHITE),
        ]
        put_lines(view, lines, 20, 20, scale)

        if found:
            ih = fh // 3
            iw = int(warped.shape[1] * ih / warped.shape[0])
            inset = cv2.resize(warped, (iw, ih))
            x0 = fw - iw - 20
            view[20:20 + ih, x0:x0 + iw] = inset
            cv2.rectangle(view, (x0, 20), (x0 + iw, 20 + ih), GREEN, 2)
            put_lines(view, [("Warped workspace", GREEN)], x0, 30 + ih, scale)

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("g"):
            show_grid = not show_grid
        if key == ord("m") and extract_img_workspace is not None:
            show_markers = not show_markers
        if key == ord("s"):
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(out_dir / f"bolt_{stamp}_raw.jpg"), frame)
            cv2.imwrite(str(out_dir / f"bolt_{stamp}_view.jpg"), view)
            print(f"Saved snapshots/bolt_live/bolt_{stamp}_raw.jpg (+ _view)")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
