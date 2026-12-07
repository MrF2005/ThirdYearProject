"""Shared results.csv columns and prompts for runTrials.py and test_local_all.py (4 Dec 2026).

Both pipelines (the perception engine here, the original in ../OriginalPipeline, a worktree at tag
original-final) write the same columns, so
ABBA blocks from the two can be read as one table:

    pipeline    original | engine
    version     git commit (+dirty) and a fingerprint of the code files, e.g. 'git 66f6971+dirty, code 1a2b3c4d'
                (the fingerprint also catches a stale copy: same fingerprint = same code)
    session_id  when this script was started (YYYYmmdd-HHMMSS), one per run
    cal_id      workspace calibration id, the same hash in both pipelines (corners of the workspace)
    bolt_frame  size of the Bolt frames actually used, e.g. 3840x2160 ('' if the Bolt was not used)
    roll_deg, pitch_deg   gripper roll and pitch of the pick (est_yaw_deg ends up in roll)
    miss_dir    after a failed pick: m1..m4 (gripped off towards that marker), slipped, unsure

Lighting columns (7 Dec 2026; the lighting conditions are the lab's own ceiling lights and window):

    lights_on, blinds_open   1 / 0, set for the run with --lights / --blinds or asked once at the start
                             (Enter keeps the last run's answer, saved in logs/last_lighting.json)
    wrist_brightness, bolt_brightness   mean grey level of the raw workspace crop, 0-255
    wrist_cast, bolt_cast               green cast index G / ((R + B) / 2) of the crop (1.0 = neutral)
    wrist_clipped_pct, bolt_clipped_pct share of crop pixels with a channel >= 250 (washing out), in %

The measured columns are means over the detection's frames, before any recovery, and only from the
workspace crop: they are blank when that camera was not used or did not find the mat (the engine's
logs/engine/<date>.jsonl report still has whole-frame values for those, marked "on": "frame").
The original pipeline fills lights_on / blinds_open only.

An existing results.csv with the old 17 columns is upgraded once (old rows get blanks in the new
columns); a copy of the old file is kept in logs/ first.
"""
import csv
import hashlib
import json
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

PIPELINE = "engine"
ROOT = Path(__file__).resolve().parent
BASE_FIELDS = ["timestamp", "condition", "workspace", "trial", "shape_filter", "color_filter",
               "found", "found_shape", "found_color", "est_x_mm", "est_y_mm", "est_z_mm",
               "est_yaw_deg", "detect_s", "total_s", "success", "notes"]
EXTRA_FIELDS = ["pipeline", "version", "session_id", "cal_id", "bolt_frame", "roll_deg", "pitch_deg", "miss_dir"]
LIGHT_SETTINGS = ["lights_on", "blinds_open"]
LIGHT_MEASURES = ["brightness", "cast", "clipped_pct"]
LIGHT_FIELDS = LIGHT_SETTINGS + [f"{cam}_{m}" for cam in ("wrist", "bolt") for m in LIGHT_MEASURES]
RESULT_FIELDS = BASE_FIELDS + EXTRA_FIELDS + LIGHT_FIELDS
LAST_LIGHTING = ROOT / "logs" / "last_lighting.json"
LIGHTING = {}          # this run's lights_on / blinds_open, set by light_settings()
SESSION_ID = datetime.now().strftime("%Y%m%d-%H%M%S")
MISS_DIRS = {"1": "m1", "2": "m2", "3": "m3", "4": "m4", "s": "slipped", "u": "unsure"}
_version = None


def code_fingerprint():
    """md5 of every .py file in the project (not backups), first 8 hex digits."""
    h = hashlib.md5()
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("_backup", ".git/", "logs/", "data/", "snapshots/")):
            continue
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:8]


def version():
    global _version
    if _version is None:
        bits = []
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                    text=True, timeout=5).stdout.strip()
            if commit:
                dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                       capture_output=True, text=True, timeout=5).stdout.strip()
                bits.append(f"git {commit}{'+dirty' if dirty else ''}")
        except (OSError, subprocess.SubprocessError):
            pass
        bits.append(f"code {code_fingerprint()}")
        _version = ", ".join(bits)
    return _version


def prepare_results(path):
    """Make sure results.csv has RESULT_FIELDS as its header, upgrading the old header once."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0] if rows else []
    if header == RESULT_FIELDS:
        return
    if not set(header) <= set(RESULT_FIELDS):
        raise SystemExit(f"{path} has columns this script does not know: {sorted(set(header) - set(RESULT_FIELDS))}\n"
                         "Not appending. Move it aside or fix the header.")
    backup = Path("logs") / f"{path.stem}_before_{SESSION_ID}{path.suffix}"
    backup.parent.mkdir(exist_ok=True)
    shutil.copy2(path, backup)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        for r in rows[1:]:
            w.writerow(dict(zip(header, r)))
    print(f"results.csv upgraded to {len(RESULT_FIELDS)} columns (old copy: {backup})")


def cal_id_for(robot, workspace):
    """Calibration id from the robot's workspace corners: the same hash as the perception engine's."""
    corners = [robot.get_target_pose_from_rel(workspace, 0.0, u, v, 0.0)
               for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
    corners_mm = [[round(p.x * 1000, 1), round(p.y * 1000, 1)] for p in corners]
    return hashlib.sha1(json.dumps([workspace] + corners_mm).encode()).hexdigest()[:6]


def pose_angles(plan=None, det=None):
    """(roll_deg, pitch_deg) of the pick, or ('', '')."""
    src = plan if plan is not None else det
    try:
        return round(math.degrees(src.roll), 1), round(math.degrees(src.pitch), 1)
    except (AttributeError, TypeError):
        return "", ""


def extras(cal_id="", bolt_frame="", plan=None, det=None):
    roll, pitch = pose_angles(plan, det)
    return {"pipeline": PIPELINE, "version": version(), "session_id": SESSION_ID, "cal_id": cal_id or "",
            "bolt_frame": bolt_frame or "", "roll_deg": roll, "pitch_deg": pitch}


def parse_miss_dir(text):
    """'3', 'm1/m2', 'towards m1 m2', 'slightly towards m3 m4' -> 'm3', 'm1+m2', 'm1+m2 (slight)';
    's'/'slipped' -> 'slipped'; 'u' -> 'unsure'; anything else is kept as typed.

    4 Dec 2026: the first version took only the first character, so typed answers were lost."""
    import re
    t = (text or "").strip().lower()
    if not t:
        return ""
    if t in MISS_DIRS:
        return MISS_DIRS[t]
    marks = sorted(set(re.findall(r"[1-4]", t)))
    if marks:
        return "+".join(f"m{m}" for m in marks) + (" (slight)" if "slight" in t else "")
    if t.startswith("slip"):
        return "slipped"
    if t.startswith("unsure") or t.startswith("don"):
        return "unsure"
    return t[:40]


def ask_miss_dir():
    """After a failed pick: which way the gripper was off. '' if skipped."""
    a = input("  Which way was the grip off? e.g. 3, or m1 m2 (the marker(s) it was off towards), "
              "s = slipped (centred), u = unsure, Enter = skip: ")
    return parse_miss_dir(a)


# ------------------------------------------------------------------ perception engine only

def engine_info(perception):
    """(cal_id, bolt_frame) from the engine's report of the last detection."""
    r = getattr(perception, "last_report", None) or {}
    g = getattr(perception, "geom", None) or {}
    bolt = (r.get("cameras") or {}).get("bolt") or {}
    wh = bolt.get("frame_wh")
    return r.get("cal_id") or g.get("cal_id") or "", (f"{wh[0]}x{wh[1]}" if wh else "")


def bolt_size_problem(report):
    """A message if the Bolt frames used were smaller than the engine asked for, else ''.

    2 Dec 2026: after a USB reconnect AVFoundation delivered 1920x1080 for 18 trials although 3840x2160
    was asked for. With --require-4k (the default) the trial is stopped before the pick and excluded."""
    bolt = ((report or {}).get("cameras") or {}).get("bolt") or {}
    got, asked = bolt.get("frame_wh"), bolt.get("asked_wh")
    if got and asked and (got[0] < asked[0] or got[1] < asked[1]):
        return (f"Femto Bolt frames are {got[0]}x{got[1]}, not the {asked[0]}x{asked[1]} the engine asked for. "
                "Restart the engine (Ctrl+C, start it again) or replug the Bolt, and check its start-up line. "
                "Use --no-require-4k to run anyway.")
    return ""


def log_event(event, data, log_dir=Path("logs/engine")):
    """One JSON line ({"event": ..., ...}) in logs/engine/<date>.jsonl, next to the trial reports."""
    try:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        rec = {"event": event, "time": datetime.now().isoformat(timespec="seconds"), "session_id": SESSION_ID}
        rec.update(data)
        with (Path(log_dir) / f"{datetime.now():%Y%m%d}.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        print(f"(could not write {event} to {log_dir}: {e})")


# ------------------------------------------------------------------ lighting (7 Dec 2026)

def add_light_args(ap):
    ap.add_argument("--lights", type=int, choices=[0, 1], default=None,
                    help="ceiling lights on (1) or off (0) for this run; asked for if not given")
    ap.add_argument("--blinds", type=int, choices=[0, 1], default=None,
                    help="window blinds open (1) or closed (0) for this run; asked for if not given")


def _ask01(question, last):
    hint = f" [{last}]" if last in (0, 1) else ""
    while True:
        a = input(f"{question} 1 = yes, 0 = no{hint}: ").strip().lower()
        if a == "" and last in (0, 1):
            return last
        if a in ("1", "y", "yes", "on", "open"):
            return 1
        if a in ("0", "n", "no", "off", "closed"):
            return 0
        print("  Type 1 or 0.")


def light_settings(args):
    """lights_on / blinds_open for this run, from --lights / --blinds or asked once. Sets LIGHTING."""
    try:
        last = json.loads(LAST_LIGHTING.read_text())
    except (OSError, ValueError):
        last = {}
    lights = args.lights if getattr(args, "lights", None) is not None else \
        _ask01("Ceiling lights on?", last.get("lights_on"))
    blinds = args.blinds if getattr(args, "blinds", None) is not None else \
        _ask01("Blinds open?", last.get("blinds_open"))
    LIGHTING.clear()
    LIGHTING.update(lights_on=int(lights), blinds_open=int(blinds))
    try:
        LAST_LIGHTING.parent.mkdir(exist_ok=True)
        LAST_LIGHTING.write_text(json.dumps(dict(LIGHTING, time=datetime.now().isoformat(timespec="seconds"))))
    except OSError:
        pass
    print(f"Lighting for this run: lights_on {LIGHTING['lights_on']}, blinds_open {LIGHTING['blinds_open']} "
          "(start a new run if you change them)")
    return dict(LIGHTING)


def light_columns(perception=None):
    """The lighting columns for one trial: this run's settings plus, from the engine's report of the
    last detection, each camera's measured light on the mat."""
    row = {k: LIGHTING.get(k, "") for k in LIGHT_SETTINGS}
    r = getattr(perception, "last_report", None) or {}
    for cam in ("wrist", "bolt"):
        light = ((r.get("cameras") or {}).get(cam) or {}).get("light") or {}
        on_mat = light.get("on") == "mat"
        for m in LIGHT_MEASURES:
            row[f"{cam}_{m}"] = light.get(m, "") if on_mat else ""
    return row

