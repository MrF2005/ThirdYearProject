#!/usr/bin/env python3
"""Find the Femto Bolt's RGB camera in OpenCV (macOS, AVFoundation) and test its modes.

Run from the project root:
    python3 scripts/bolt_rgb_probe.py            # probe every camera index
    python3 scripts/bolt_rgb_probe.py --index 1  # test one index directly

The Bolt's colour camera shows up in macOS as a normal UVC webcam, so no Orbbec
SDK is needed for RGB. OpenCV only knows cameras by index, and the order can change
(for example when the iPhone Continuity Camera connects), so this script identifies
the Bolt by the one thing the other cameras can't do: deliver 3840x2160.

It saves one frame per camera to snapshots/bolt_probe/ so you can check by eye, then
reports which resolutions and frame rates the Bolt actually gives through AVFoundation.
The first run may trigger a macOS Camera permission prompt for Terminal; allow it and
run again.
"""
import argparse
import time
from pathlib import Path

import cv2

# Bolt colour modes to try (16:9 first, then 4:3). Not every mode may be exposed over UVC.
RESOLUTIONS = [
    (3840, 2160),
    (2560, 1440),
    (1920, 1080),
    (1280, 720),
    (4096, 3072),
    (2048, 1536),
    (1280, 960),
]
BOLT_SIGNATURE = (3840, 2160)


def open_cam(index):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def grab(cap, width, height, warmup=15):
    """Request a resolution and return the last good frame after a short warm-up."""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frame = None
    for _ in range(warmup):  # lets auto exposure and white balance settle
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    return frame


def measure_fps(cap, n=30):
    t0 = time.perf_counter()
    got = 0
    for _ in range(n):
        ok, _ = cap.read()
        got += int(ok)
    dt = time.perf_counter() - t0
    return got / dt if dt > 0 else 0.0


def probe(max_index, out):
    """Open each index, ask for 4K, save a frame. Returns the index that gave 4K, or None."""
    bolt = None
    for i in range(max_index + 1):
        cap = open_cam(i)
        if cap is None:
            print(f"index {i}: no camera")
            continue
        frame = grab(cap, *BOLT_SIGNATURE)
        cap.release()
        if frame is None:
            print(f"index {i}: opened but no frames (check Camera permission for Terminal)")
            continue
        h, w = frame.shape[:2]
        path = out / f"cam{i}_{w}x{h}.jpg"
        cv2.imwrite(str(path), frame)
        tag = "  <- Femto Bolt" if (w, h) == BOLT_SIGNATURE and bolt is None else ""
        print(f"index {i}: {w}x{h}, saved {path}{tag}")
        if tag:
            bolt = i
    return bolt


def test_modes(index, out):
    cap = open_cam(index)
    if cap is None:
        print(f"index {index}: could not open")
        return
    print(f"\nModes on index {index} (requested -> delivered, measured fps):")
    for w, h in RESOLUTIONS:
        frame = grab(cap, w, h)
        if frame is None:
            print(f"  {w}x{h}: no frames")
            continue
        gh, gw = frame.shape[:2]
        fps = measure_fps(cap)
        ok = "ok" if (gw, gh) == (w, h) else "not offered"
        print(f"  {w}x{h} -> {gw}x{gh}  {fps:5.1f} fps  {ok}")
        if (gw, gh) == (w, h):
            cv2.imwrite(str(out / f"bolt_{gw}x{gh}.jpg"), frame)
    cap.release()
    print("\nNote: auto exposure can cap the frame rate in dim light, so a low fps")
    print("under the lab lights may be exposure, not bandwidth.")


def main():
    ap = argparse.ArgumentParser(description="Find and test the Femto Bolt RGB camera.")
    ap.add_argument("--index", type=int, help="skip probing and test this camera index")
    ap.add_argument("--max-index", type=int, default=4, help="highest index to probe (default 4)")
    ap.add_argument("--out", default="snapshots/bolt_probe", help="folder for test frames")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    index = args.index
    if index is None:
        index = probe(args.max_index, out)
        if index is None:
            print("\nNo camera delivered 3840x2160. Open the saved frames to see which index")
            print("is the Bolt, then rerun with --index N.")
            return
    test_modes(index, out)


if __name__ == "__main__":
    main()
