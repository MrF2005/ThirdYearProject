"""PERCEPTION ENGINE layer: a step-by-step account of the last detection, for NedVision's
'Last decision, step by step' panel (added 2 Dec 2026).

The engine builds the first steps from its own report when a trial asks it to detect (request,
capture and perception per camera, matching and scores, which piece, which camera and why, the
pick position). The trial script then adds the task-logic step (pick offset, final coordinates) and
the outcome, and the engine adds every arm motion it relays in between (pick, place, return).

Each step is {"title", "status": ok|warn|bad|info, "items": [[label, text], ...], "table": None or
{"head": [...], "rows": [[...], ...]}}, so the GUI only has to lay them out.
"""
import time
from datetime import datetime

from perception_engine import scoring

MODE_TEXT = {"dual": "dual: both cameras, the higher accuracy score is used",
             "local": "local: wrist camera only", "wrist": "wrist camera only",
             "bolt": "bolt: Femto Bolt only", "robot": "robot: Niryo's onboard detection"}
BOLT_FULL = [3840, 2160]
MAX_MOTIONS = 10


def _num(v, n=1, unit=""):
    return "-" if v is None else f"{float(v):.{n}f}{unit}"


def _step(title, status, items, table=None):
    return {"title": title, "status": status, "items": [[str(k), str(v)] for k, v in items], "table": table}


def _target_text(report):
    t = report.get("target") or {}
    colours = "/".join(str(c).lower() for c in t.get("colors") or []) or "any"
    return f"{colours} {str(t.get('shape', 'any')).lower()}"


def _camera_step(cam, info, n_frames):
    items, status = [], "ok"
    frames = info.get("frames")
    if info.get("note", "").startswith(("error", "no frames")) or frames == 0:
        status = "bad"
    items.append(["frames", f"{frames if frames is not None else 0} of {n_frames}"
                  + (f" in {_num(info.get('look_s'), 2, ' s')}" if info.get("look_s") is not None else "")])
    wh = info.get("frame_wh")
    if wh:
        text = f"{wh[0]}x{wh[1]}"
        if cam == "bolt" and list(wh) != BOLT_FULL:
            text += " (not 4K: restart the engine)"
            status = "warn" if status == "ok" else status
        items.append(["frame size", text])
    ages = info.get("frame_age_s")
    if ages:
        items.append(["frame age at detect", ", ".join(f"{-a:.2f}" if a < 0 else f"{a:.2f}" for a in ages) + " s"])
    if info.get("workspace_frames") is not None and frames:
        wf = info["workspace_frames"]
        items.append(["workspace (4 markers)", f"found in {wf}/{frames} frames"])
        if wf < frames:
            status = "warn" if status == "ok" else status
    if info.get("errors"):
        items.append(["errors", "; ".join(info["errors"])])
    if info.get("candidates"):
        items.append(["candidates (first frame)", info["candidates"]])
    if info.get("pieces") is not None:
        items.append(["target pieces scored", str(info["pieces"])])
    if info.get("repaired"):
        items.append(["repaired (cut-up mask)", f"{info['repaired']} detection(s)"])
    if info.get("note"):
        items.append(["note", info["note"]])
        if frames and not info.get("pieces"):
            status = "warn" if status == "ok" else status
    title = {"wrist": "Wrist camera (Vision Set)", "bolt": "Femto Bolt (overhead)"}.get(cam, cam)
    return _step(f"Capture and perception: {title}", status, items)


def build(report, det, detect_s):
    """The engine's steps for one detect() call."""
    mode = report.get("mode")
    steps = [_step("Request", "info", [
        ["mode", MODE_TEXT.get(mode, mode)],
        ["target", _target_text(report)],
        ["frames per camera", report.get("frames", 1)],
        ["settle after the last motion", f"{_num(report.get('settle_s'), 2, ' s')}, wrist frames via {report.get('wrist_frames')}"],
        ["recovery / repair", f"{report.get('recovery')} / {'on' if report.get('repair') else 'off'}"],
        ["workspace", f"{report.get('workspace')}, short side {_num(report.get('ws_short_mm'), 1, ' mm')}, "
                      f"calibration id {report.get('cal_id')}"],
    ])]
    if mode == "robot":
        steps.append(_step("Niryo onboard detection", "ok" if det.found else "bad",
                           [["result", (report.get("piece") or "found") if det.found else "nothing found"]]))
    for cam, info in (report.get("cameras") or {}).items():
        steps.append(_camera_step(cam, info, report.get("frames", 1)))

    pieces = report.get("pieces")
    if pieces is not None:                       # scored path (dual, or several frames)
        cams = list((report.get("cameras") or {}).keys())
        rows = []
        for p in pieces:
            sc = p.get("scores") or {}
            rows.append([p["piece"]] + [_num(sc.get(c), 0) if c in sc else "-" for c in cams]
                        + [_num(p.get("diff_mm"), 1, " mm") if p.get("diff_mm") is not None else "-", p.get("best") or "-"])
        status = "ok" if pieces else "bad"
        items = [["rule", f"same colour and shape within {scoring.AGREE_MM:g} mm = the same piece in both cameras; "
                          "each camera's score is a prediction from shape, size, solidity, colour, exposure and "
                          "stability over its frames (resolution only breaks ties)"]]
        if not pieces:
            items.append(["result", "no target piece in any camera"])
        steps.append(_step("Matching and accuracy scores", status, items,
                           {"head": ["piece"] + cams + ["apart", "best"], "rows": rows}))
        est = report.get("estimates") or {}
        if est:
            items = []
            for c, v in est.items():
                comp = v.get("components") or {}
                items.append([f"{c} {_num(v.get('score'), 0)}",
                              f"{scoring.short_components(comp)}; seen in {v.get('seen')}/{v.get('frames') or report.get('frames', 1)} frames"
                              + (f", spread {_num(v.get('spread_mm'), 2, ' mm')}" if v.get("spread_mm") is not None else "")
                              + (f", {_num(comp.get('px_per_mm'), 2)} px/mm" if comp.get("px_per_mm") else "")])
            steps.append(_step(f"Score breakdown: {report.get('piece')}", "info", items))
        ch = report.get("choice")
        if ch:
            st = "warn" if report.get("below_min") else "ok"
            steps.append(_step("Which piece and which camera", st, [["piece", ch.get("piece_text", "-")],
                                                                    ["camera", ch.get("camera_text", "-")]]))
    elif mode in ("local", "wrist", "bolt") and report.get("chosen"):
        steps.append(_step("Which piece and which camera", "ok", [
            ["piece", f"{report.get('piece')}: the first accepted candidate (largest first), one frame"],
            ["camera", f"{report.get('chosen')} (the only camera in this mode)"]]))

    if det.found and report.get("pose_mm"):
        chosen = report.get("chosen")
        est = (report.get("estimates") or {}).get(chosen) or {}
        items = []
        if est.get("x_rel") is not None:
            items.append(["on the crop (0-1)", f"x_rel {est['x_rel']:.4f}, y_rel {est['y_rel']:.4f} ({chosen})"])
        if est.get("pos_mm"):
            items.append(["on the mat", f"{_num(est['pos_mm'][0])}, {_num(est['pos_mm'][1])} mm from marker 1's corner"])
        p = report["pose_mm"]
        items.append(["robot frame (workspace mapping)", f"x {_num(p[0])}, y {_num(p[1])}, z {_num(p[2])} mm"
                                                         " (robot's get_target_pose_from_rel, with the height offset)"])
        if est.get("angle_deg") is not None:
            items.append(["gripper angle", f"{est['angle_deg']:+.1f} deg" + (" (circle: 0)" if "circle" in str(report.get("piece")) else "")])
        others = {c: v.get("robot_mm") for c, v in (report.get("estimates") or {}).items() if c != chosen and v.get("robot_mm")}
        for c, rm in others.items():
            mine = est.get("robot_mm")
            gap = "" if not mine else f" ({((mine[0] - rm[0]) ** 2 + (mine[1] - rm[1]) ** 2) ** 0.5:.1f} mm from {chosen}'s)"
            items.append([f"{c} would have said", f"x {_num(rm[0])}, y {_num(rm[1])} mm{gap}"])
        steps.append(_step("Pick position (perception)", "ok", items))
    elif not det.found:
        steps.append(_step("Result", "bad", [["detection", det.note or "nothing found"]]))

    return {"id": None, "time": datetime.now().isoformat(timespec="seconds"), "t": time.time(),
            "mode": mode, "found": bool(det.found), "camera": report.get("chosen"), "piece": report.get("piece"),
            "detect_s": detect_s, "cal_id": report.get("cal_id"), "steps": steps,
            "plan": None, "motions": [], "outcome": None}


def choice_text(row, rows, chosen, min_score=0.0, tie=scoring.TIE_POINTS):
    """{"piece_text", "camera_text"}: why this piece and this camera (mirrors fusion.choose / scoring.best_camera)."""
    cams = row["cams"]
    if len(rows) == 1:
        piece_text = f"{row['piece']}: the only target piece seen"
    else:
        others = ", ".join(f"{r['piece']} {r['cams'][r['best']]['score']:.0f}" for r in rows if r is not row)
        piece_text = f"{row['piece']}: highest best-camera score {cams[chosen]['score']:.0f} (others: {others})"
    if len(cams) == 1:
        other = [c for c in ("wrist", "bolt") if c != chosen]
        camera_text = f"{chosen} {cams[chosen]['score']:.0f}: the only camera that saw this piece" + \
            (f" ({other[0]} did not)" if other else "")
    else:
        top = max(e["score"] for e in cams.values())
        close = [c for c, e in cams.items() if e["score"] >= top - tie]
        scores = ", ".join(f"{c} {e['score']:.0f}" for c, e in cams.items())
        if len(close) > 1:
            res = {c: (cams[c].get("components") or {}).get("px_per_mm") for c in close}
            rtxt = ", ".join(f"{c} {_num(v, 2)} px/mm" for c, v in res.items())
            camera_text = (f"{chosen}: scores {scores} are within {tie:g} points, so it counts as a tie and the "
                           f"higher resolution wins ({rtxt})")
        else:
            camera_text = f"{chosen}: higher score ({scores})"
    if min_score and cams[chosen]["score"] < min_score:
        camera_text += f"; below the minimum score {min_score:.0f}, so no pick"
    return {"piece_text": piece_text, "camera_text": camera_text}


def pose_text(args):
    """'x 300.1, y 2.3, z 43.0 mm, yaw +12 deg' for a PoseObject (or list) passed to a motion call."""
    if not args:
        return ""
    p = args[0]
    try:
        if hasattr(p, "x"):          # PoseObject (pick_from_pose, place_from_pose, move_pose)
            return (f"x {p.x * 1000:.1f}, y {p.y * 1000:.1f}, z {p.z * 1000:.1f} mm, "
                    f"roll {p.roll:+.2f} pitch {p.pitch:+.2f} yaw {p.yaw:+.2f} rad")
        vals = [float(v) for v in p]  # joints (move_joints)
        return "joints " + ", ".join(f"{v:+.2f}" for v in vals) + " rad"
    except Exception:
        return ""
