#!/usr/bin/env python3
"""
Robot server: holds the ONE connection to the Ned2 and shares it on this Mac.

The Ned2 serves one PyNiryo client at a time. Run this in its own terminal and leave it
running; NedVision (vision_gui.py) and the scripts (runTrials, recalibrate, diagnose) then
connect through it, so the live view and trials can run side by side, and the GUI can be
restarted without dropping the robot.

Usage:
    python3 scripts/robot_server.py                 # robot at 10.30.18.12
    python3 scripts/robot_server.py --host 10.10.10.10

Rules: any number of viewers (vision_gui.py) plus ONE controlling script at a time.
Calls run one after another, so the live view pauses while the arm moves.
Ctrl+C to stop; that closes the robot connection.
"""
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import argparse

from pyniryo import NiryoRobot

from execution.connection import BROKER_ADDR, RobotBroker


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


class Holder:
    """The single NiryoRobot, (re)connected on demand."""

    def __init__(self, host):
        self.host, self.robot, self.lock = host, None, threading.RLock()

    def get(self):
        with self.lock:
            if self.robot is None:
                log(f"Connecting to {self.host}:40001 ...")
                self.robot = NiryoRobot(self.host)
                log("Connected to the robot")
            return self.robot

    def drop(self):
        with self.lock:
            if self.robot is not None:
                log("Robot connection lost; will reconnect on the next call")
                try:
                    self.robot.close_connection()
                except Exception:
                    pass
            self.robot = None


def main():
    ap = argparse.ArgumentParser(description="Share one Ned2 connection between the GUI and scripts")
    ap.add_argument("--host", default="10.30.18.12")
    args = ap.parse_args()

    holder = Holder(args.host)
    broker = RobotBroker(holder.get, holder.lock, args.host, log=log, on_drop=holder.drop,
                         on_client=lambda n: log(f"In control: {n}" if n else "No script in control"),
                         owner="robot_server.py")
    try:
        broker.start()
    except OSError as e:
        sys.exit(f"Port {BROKER_ADDR[1]} is in use ({e}). Is robot_server.py or vision_gui.py already "
                 "running and sharing the robot?")
    try:
        holder.get()
    except Exception as e:
        broker.stop()
        sys.exit(f"Could not connect to the robot: {e}\n"
                 "Close Niryo Studio, NedVision and any other script using the robot, then retry.")
    log("Ready. Start vision_gui.py and the scripts in other terminals. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        log("Stopping...")
    finally:
        broker.stop()
        holder.drop()
        log("Robot connection closed")


if __name__ == "__main__":
    main()
