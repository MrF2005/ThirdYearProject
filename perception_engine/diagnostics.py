"""PERCEPTION ENGINE layer, diagnostics side: camera frame, marker and workspace images, detection sweep.

Never moves the arm. Moving to the observation pose is the runner's job (execution layer).
"""
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import Perception

OUT_DIR = Path("data/frames")

# (shape, colour) combinations tried in the sweep
SWEEP = ([("any", "any")] + [("any", c) for c in ("red", "green", "blue")]
         + [(s, "any") for s in ("square", "circle")])


def ok(msg):
    print(f"  OK   {msg}")


def warn(msg):
    print(f"  WARN {msg}")


def decode(raw):
    """pyniryo's uncompress_image() breaks on NumPy 2, so decode the JPEG directly."""
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def save(name, img):
    if img is not None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / name
        cv2.imwrite(str(path), img)
        ok(f"Saved {path}")


def grab_frame(robot, name="raw.png"):
    """Grab, report and save one camera frame. Returns the image or None."""
    try:
        t0 = time.time()
        img = decode(robot.get_img_compressed())
        if img is None:
            raise RuntimeError("frame could not be decoded")
        h, w = img.shape[:2]
        ok(f"Frame {w}x{h} in {time.time() - t0:.2f}s, mean brightness {img.mean():.0f}/255")
        save(name, img)
    except Exception as e:
        print(f"  FAIL Camera: {e}. Check the Vision Set is plugged in and Studio shows a stream.")
        return None
    try:
        mtx, _ = robot.get_camera_intrinsics()
        print(f"  Intrinsics fx={mtx[0][0]:.1f} fy={mtx[1][1]:.1f}")
    except Exception as e:
        warn(f"Could not read intrinsics: {e}")
    return img


def workspace_info(robot, workspace):
    """List workspaces and return the ratio of the chosen one (None if missing)."""
    spaces = robot.get_workspace_list()
    print(f"  Workspaces on robot: {spaces or 'none'}")
    if workspace not in spaces:
        warn(f"Workspace '{workspace}' not found.")
        return None
    ok(f"'{workspace}' present")
    try:
        ratio = robot.get_workspace_ratio(workspace)
        print(f"  Ratio (width/height): {ratio:.3f}  (a square mat should be near 1.0)")
        return ratio
    except Exception as e:
        warn(f"Could not read ratio: {e}")
        return None


def marker_images(img, ratio):
    """Save the library's marker overlay and the workspace crop. Returns True if all 4 markers found."""
    try:
        from pyniryo import debug_markers, extract_img_workspace
    except ImportError as e:
        warn(f"Library marker debug unavailable: {e}")
        return None
    res = debug_markers(img, workspace_ratio=ratio or 1.0)
    found = res[0] if isinstance(res, tuple) else None
    save("markers.png", res[1] if isinstance(res, tuple) else res)
    print(f"  Markers found: {found}")
    crop = extract_img_workspace(img, workspace_ratio=ratio or 1.0)
    if crop is None:
        warn("Workspace crop FAILED: the library could not find all 4 markers")
        return False
    save("workspace.png", crop)
    return found


def detection_sweep(robot, workspace, height_offset=0.0):
    """Run the perception layer once per shape/colour combination and print each result."""
    for shape, color in SWEEP:
        label = f"{shape.upper():<6} {color.upper():<5}"
        try:
            det = Perception(robot, workspace, shape, (color,), height_offset).detect()
        except Exception as e:
            print(f"  {label} -> error: {e}")
            continue
        if det.found:
            print(f"  {label} -> FOUND {det.color} {det.shape} at "
                  f"({det.x * 1000:.0f}, {det.y * 1000:.0f}, {det.z * 1000:.0f}) mm in {det.detect_s}s")
        else:
            print(f"  {label} -> nothing")
