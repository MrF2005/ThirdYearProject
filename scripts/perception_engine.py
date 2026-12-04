#!/usr/bin/env python3
"""
Perception engine: holds the ONE connection to the Ned2 and BOTH cameras, and shares them on this Mac.

Replaces scripts/robot_server.py (1 Dec 2026). Run it in its own terminal and leave it running.
NedVision (vision_gui.py) shows its frames and live detections; runTrials.py, test_local_all.py and
the calibration scripts get their detections from it, and their robot calls go through it.

Usage:
    python3 scripts/perception_engine.py                       # robot at 10.30.18.12, Bolt found by its 4K mode
    python3 scripts/perception_engine.py --no-bolt             # wrist camera only
    python3 scripts/perception_engine.py --bolt-res 1920x1080  # lighter on the Mac
    python3 scripts/perception_engine.py --fake                # no robot, no cameras: replays snapshots
    python3 scripts/perception_engine.py --status-file ~/.ned2_server_status   # used by start_ned2.sh

Rules (as before): any number of viewers (NedVision) plus ONE controlling script at a time; robot calls
run one after another. Ctrl+C to stop; that closes the robot connection and the cameras.
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from execution.connection import BROKER_ADDR, RobotBroker
from perception_engine.engine import PerceptionEngine, RobotLink
from perception_engine.profiles import CROP_SHORT_PX_BOLT
from perception_engine.sources import BoltSource, WristSource


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def log_start(engine, args):
    """4 Dec 2026: the start-up facts (camera sizes and warnings, calibration, offsets) as an
    'engine_start' line in logs/engine/<date>.jsonl, so every session records its setup."""
    import trial_log
    from perception_engine.engine import VERSION
    from task_logic.planner import load_offsets
    cams = {}
    for k, s in engine.sources.items():
        cam = getattr(s, "cam", None)
        cams[k] = {"label": s.label, "asked_wh": engine.asked_size(k),
                   "size_warning": getattr(cam, "size_warning", "") or None}
    g = None
    try:
        g = {k: engine.geometry()[k] for k in ("workspace", "ratio", "ws_short_mm", "cal_id", "corners_mm")}
    except Exception as e:
        g = {"error": str(e)}
    trial_log.log_event("engine_start", {"engine": VERSION, "version": trial_log.version(), "host": args.host,
                                        "fake": bool(args.fake), "settle_s": args.settle, "bolt_res": args.bolt_res,
                                        "cameras": cams, "geometry": g, "pick_offsets_mm": load_offsets()})
    for k, c in cams.items():
        if c["size_warning"]:
            log(f"WARNING {k}: {c['size_warning']} (trials will refuse to pick: --no-require-4k to allow)")


def main():
    ap = argparse.ArgumentParser(description="Ned2 perception engine: robot connection + both cameras")
    ap.add_argument("--host", default="10.30.18.12")
    ap.add_argument("--workspace", default="Test_2")
    ap.add_argument("--status-file", help="write connecting / ready / failed / stopped here (start_ned2.sh)")
    ap.add_argument("--no-bolt", action="store_true", help="do not open the Femto Bolt")
    ap.add_argument("--bolt-res", default="3840x2160", help="Bolt capture resolution (3840x2160 or 1920x1080)")
    ap.add_argument("--bolt-index", type=int, help="Bolt camera index (default: found by its 4K mode)")
    ap.add_argument("--bolt-crop", type=int, default=CROP_SHORT_PX_BOLT, help="Bolt crop short side in px")
    ap.add_argument("--no-ros", action="store_true", help="no ROS bridge stream (NedVision's wrist view pauses while moving)")
    ap.add_argument("--ros-port", type=int, default=9090)
    ap.add_argument("--settle", type=float, default=0.25,
                    help="seconds after a motion call before frames count for detection (default 0.25)")
    ap.add_argument("--watch-hz", type=float, default=2.0, help="live world-state updates per second (0 = off)")
    ap.add_argument("--fake", action="store_true", help="offline: fake robot, replayed wrist and Bolt images")
    ap.add_argument("--fake-wrist", default=None, help="--fake: wrist image or folder")
    ap.add_argument("--fake-bolt", default=None, help="--fake: Bolt image or folder")
    args = ap.parse_args()

    def status(text):
        if args.status_file:
            try:
                Path(args.status_file).expanduser().write_text(text + "\n")
            except OSError:
                pass

    factory = None
    if args.fake:
        from perception_engine import fake
        factory = lambda host: fake.FakeRobot(host, args.fake_wrist or fake.DEFAULT_WRIST)
        args.no_ros = True
        log("FAKE mode: no robot, replayed images. Nothing moves.")
    link = RobotLink(args.host, factory=factory, log=log)

    wrist = WristSource(args.host, link, args.ros_port, use_ros=not args.no_ros, log=log)
    bolt = None
    if not args.no_bolt:
        try:
            if args.fake:
                from perception_engine import fake
                cam = fake.ReplayCamera(args.fake_bolt or fake.DEFAULT_BOLT)
            else:
                from perception_engine.bolt_camera import BoltCamera
                bw, bh = (int(v) for v in args.bolt_res.lower().split("x"))
                cam = BoltCamera(index=args.bolt_index, width=bw, height=bh, log=log)
            bolt = BoltSource(cam, log=log)
        except Exception as e:
            log(f"Femto Bolt not available: {e}")

    engine = PerceptionEngine(link, wrist, bolt, workspace=args.workspace, settle_s=args.settle,
                              watch_hz=args.watch_hz, bolt_crop_px=args.bolt_crop, log=log)

    def on_client(name):
        link.controller = name
        log(f"In control: {name}" if name else "No script in control")

    broker = RobotBroker(link.get, link.lock, args.host, log=log, on_drop=link.drop, on_client=on_client,
                         owner="perception_engine.py", handlers=engine.handlers(),
                         before_call=link.before_call, after_call=link.after_call)
    broker.holds_bolt = bolt is not None       # 4 Dec 2026: bolt_live.py checks this and refuses to start
    try:
        broker.start()
    except OSError as e:
        status(f"failed: port {BROKER_ADDR[1]} in use")
        sys.exit(f"Cannot share the robot: {e}\nOnly one of perception_engine.py, robot_server.py "
                 "(OriginalPipeline) or a standalone vision_gui.py can hold the robot at a time.")
    status("connecting")
    try:
        link.get()
    except Exception as e:
        broker.stop()
        status(f"failed: {e}")
        sys.exit(f"Could not connect to the robot: {e}\n"
                 "Close Niryo Studio, NedVision and any other script using the robot, then retry.")
    engine.start()
    try:
        engine.geometry(refresh=True)
    except Exception as e:
        log(f"Could not read workspace {args.workspace} yet: {e}")
    log(f"Cameras: {', '.join(f'{k} ({s.label})' for k, s in engine.sources.items())}")
    log_start(engine, args)
    log("Ready. Start vision_gui.py and the scripts in other terminals. Ctrl+C to stop.")
    status("ready")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        log("Stopping...")
    finally:
        broker.stop()
        engine.stop()
        link.drop()
        status("stopped")
        log("Robot connection and cameras closed")


if __name__ == "__main__":
    main()
