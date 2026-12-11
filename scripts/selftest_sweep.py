#!/usr/bin/env python3
"""Offline checks for the blanket sweep (runTrials.py --sweep, 11 Dec 2026). No robot, a second or two.

    python3 scripts/selftest_sweep.py

  1. the plan: every piece --per-piece times, same seed -> same plan, spots inside the margin, squares
     get 0-89 deg and circles none, a bad piece name or margin is refused
  2. notes tag round trip, region and angle bins, the summary
  3. runTrials.trials() end to end with the fake robot and a stub perception: one results.csv row per
     trial with the sweep tag and spot_err, skip and quit at the placement prompt, --point hovers
     above the spot (never below --point-height), into a temporary results.csv and log folder
"""
import builtins
import csv
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)

import random_placement as rp

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def test_plan():
    print("1. plan")
    plan = rp.build_plan(rp.ALL_PIECES, 3, seed=42)
    check("18 trials for 6 pieces x 3", len(plan) == 18)
    check("each piece 3 times", all(sum(t["piece"] == p for t in plan) == 3 for p in rp.ALL_PIECES))
    check("same seed, same plan", plan == rp.build_plan(rp.ALL_PIECES, 3, seed=42))
    check("other seed, other plan", plan != rp.build_plan(rp.ALL_PIECES, 3, seed=43))
    big = rp.build_plan(rp.ALL_PIECES, 200, seed=1, margin=0.2)
    check("spots inside the margin", all(0.2 <= t["u"] <= 0.8 and 0.2 <= t["v"] <= 0.8 for t in big))
    check("spots cover the allowed area", min(t["u"] for t in big) < 0.22 and max(t["u"] for t in big) > 0.78)
    check("squares 0-89 deg", all(0 <= t["yaw_deg"] <= 89 for t in big if t["shape"] == "square"))
    check("squares use the whole range", len({t["yaw_deg"] for t in big if t["shape"] == "square"}) > 80)
    check("circles have no angle", all(t["yaw_deg"] is None for t in big if t["shape"] == "circle"))
    check("order is shuffled", [t["piece"] for t in plan] != sorted(t["piece"] for t in plan))
    for bad in (["purple_square"], ["red"], ["red_triangle"]):
        try:
            rp.build_plan(bad, 1, 0)
            check(f"refuses {bad}", False)
        except ValueError:
            check(f"refuses {bad}", True)
    for m in (0.05, 0.5):
        try:
            rp.build_plan(rp.ALL_PIECES, 1, 0, margin=m)
            check(f"refuses margin {m}", False)
        except ValueError:
            check(f"refuses margin {m}", True)
    check("'red square' accepted", rp.parse_piece("red square") == ("red", "square"))


def test_tags():
    print("2. notes, regions, summary")
    t = {"n": 3, "of": 18, "u": 0.365, "v": 0.182, "yaw_deg": 35, "colour": "red", "shape": "square"}
    tag = rp.notes_tag(t, (170, 168))
    back = rp.parse_notes_tag("blah | " + tag + " | spot_err 3.1 mm")
    check("tag round trip", back == {"u": 0.365, "v": 0.182, "yaw_deg": 35, "region": "m1"}, f"{tag} -> {back}")
    c = dict(t, yaw_deg=None, shape="circle")
    check("circle tag round trip", rp.parse_notes_tag(rp.notes_tag(c, (170, 168)))["yaw_deg"] is None)
    check("non-sweep notes -> None", rp.parse_notes_tag("[dual] picked | cal 904e6e") is None)
    check("regions", [rp.region(*uv) for uv in ((.5, .5), (.25, .25), (.75, .25), (.75, .75), (.25, .75))]
          == ["centre", "m1", "m2", "m3", "m4"])
    check("angle bins", [rp.angle_bin(a) for a in (0, 22, 23, 45, 46, 89, None)]
          == ["0-22", "0-22", "23-45", "23-45", "46-67", "68-89", ""])
    check("spot in mm", rp.spot_mm(t, (170, 168)) == (62, 31))
    m = rp.mat_map(0.0, 1.0).splitlines()
    check("map: u=0, v=1 is beside m4", m[-2].strip().startswith("X") and "m4" in m[-1])
    check("instructions mention the turn", "35 deg" in rp.instructions(t, (170, 168)))
    rows = [{"success": "1", "notes": tag, "color_filter": "red", "shape_filter": "square"},
            {"success": "0", "notes": rp.notes_tag(c, (170, 168)), "color_filter": "red", "shape_filter": "circle"},
            {"success": "", "notes": tag, "color_filter": "red", "shape_filter": "square"}]
    s = rp.summarise(rows)
    check("summary counts, excluded left out", "  red square       1/1" in s and "  red circle       0/1" in s
          and "  m1               1/2" in s and "  23-45 deg        1/1" in s, "\n".join(s))


class StubPerception:
    """Detects the asked-for piece 2 mm from the asked-for spot."""

    def __init__(self, robot, workspace):
        self.robot, self.ws, self.last_report, self.target = robot, workspace, None, None
        self.spot = None

    def describe(self):
        return "stub perception"

    def set_target(self, shape, colours):
        self.target = (shape, colours[0])

    def detect(self):
        from messages import Detection
        u, v = self.spot
        p = self.robot.get_target_pose_from_rel(self.ws, 0.0, u, v, 0.0)
        return Detection(found=True, shape=self.target[0].upper(), color=self.target[1].upper(),
                         x=p.x + 0.002, y=p.y, z=p.z, yaw=0.0, roll=0.0, pitch=1.57, detect_s=0.01, note="")


def test_run():
    print("3. runTrials.trials() with the fake robot")
    import trial_log
    import runTrials as RT
    from perception_engine.fake import FakeRobot

    tmp = Path(tempfile.mkdtemp(prefix="sweep_selftest_"))
    RT.RESULTS_FILE = tmp / "results.csv"
    trial_log.LAST_LIGHTING = tmp / "last_lighting.json"
    orig_log_event, orig_log_trial = trial_log.log_event, RT.log_trial
    trial_log.log_event = lambda event, data, log_dir=None: orig_log_event(event, data, tmp / "engine")
    RT.log_trial = lambda *a, **k: None

    robot = FakeRobot(motion_s=0.0)
    moves = []
    real_target = robot.get_target_pose_from_rel
    robot.move_pose = lambda pose: moves.append(pose)
    perception = StubPerception(robot, "Test_2")

    # placement answers: go, skip, go, ... then quit on the 5th; y/n for picks, Enter for notes
    placements = iter(["", "s", "", "", "q"])
    picks = iter(["y", "n", "y"])

    def fake_input(prompt=""):
        if prompt.startswith("Enter when placed"):
            return next(placements)
        if "Pick successful" in prompt:
            return next(picks)
        return ""

    def fake_target(ws, h, u, v, yaw):
        if h > 0:                       # the --point hover: the stub 'sees' the piece placed there
            perception.spot = (u, v)
        return real_target(ws, h, u, v, yaw)

    robot.get_target_pose_from_rel = fake_target
    poses = {"observation": {"joints": [0] * 6, "pose": [0.25, 0, 0.3, 0, 1.57, 0]},
             "place": {"joints": [0] * 6, "pose": [0.2, -0.2, 0.1, 0, 1.57, 0]}}
    import execution.executor as EX
    EX.load_poses = lambda: poses

    args = RT.argparse.Namespace(
        sweep=True, pieces=rp.ALL_PIECES, per_piece=2, seed=5, margin=0.2, point=True, point_height=50.0,
        interactive=False, trials=10, condition="sweep_selftest", workspace="Test_2", speed=50,
        dx=0.0, dy=0.0, bolt_dx=None, bolt_dy=None, perception="dual", frames=None, require_4k=False,
        lights=1, blinds=0, shape="any", color=["any"])
    old_input = builtins.input
    builtins.input = fake_input
    try:
        RT.trials(robot, args, perception)
    finally:
        builtins.input = old_input
    rows = list(csv.DictReader(RT.RESULTS_FILE.open()))
    plan = rp.build_plan(rp.ALL_PIECES, 2, 5)
    check("12-trial plan, 3 logged (1 skipped, quit at 5)", len(rows) == 3, f"{len(rows)} rows")
    check("rows follow the plan (1, 3, 4)", [int(r["trial"]) for r in rows] == [1, 3, 4])
    check("each row's piece is the plan's",
          all(r["color_filter"] == plan[int(r["trial"]) - 1]["colour"]
              and r["shape_filter"] == plan[int(r["trial"]) - 1]["shape"] for r in rows))
    check("sweep tag parses", all(rp.parse_notes_tag(r["notes"]) for r in rows), rows[0]["notes"])
    check("tag spot matches the plan",
          all(abs(rp.parse_notes_tag(r["notes"])["u"] - plan[int(r["trial"]) - 1]["u"]) < 1e-6 for r in rows))
    check("spot_err ~2 mm", all("spot_err 2.0 mm" in r["notes"] for r in rows), rows[0]["notes"])
    check("successes logged", [r["success"] for r in rows] == ["1", "0", "1"])
    check("condition kept", all(r["condition"] == "sweep_selftest" for r in rows))
    check("--point hovered once per placement prompt", len(moves) == 5, f"{len(moves)} hovers")
    check("hover 50 mm above the mat", all(abs(p.z - (0.045 + 0.05)) < 1e-9 for p in moves))
    check("sweep plan logged", "sweep_plan" in "".join(p.read_text() for p in (tmp / "engine").glob("*.jsonl")))
    trial_log.log_event, RT.log_trial = orig_log_event, orig_log_trial


if __name__ == "__main__":
    test_plan()
    test_tags()
    test_run()
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
