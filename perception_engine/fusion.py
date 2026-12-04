"""PERCEPTION ENGINE layer: turn each camera's frames into scored pieces, and choose which to pick.

Moved from perception/dual_perception.py (1 Dec 2026), unchanged in method:
  1. per camera, detections of the same piece across its frames form a track; every track gets an
     accuracy score (perception_engine/scoring.py)
  2. pieces are matched across the cameras (same colour and shape, within scoring.AGREE_MM)
  3. the piece whose best camera scores highest is picked, with that camera's median position
Changed: resolution is no longer part of the score (a constant per camera), only a tie-break
(scoring.best_camera), so the choice of camera follows the evidence for each piece.
"""
from perception_engine import scoring

MAX_PIECES = 8          # tracks scored per camera


def score_camera(name, views, prof, mm_per_px, colours, tolerance):
    """(info, entries): one camera's frames -> one scored entry per piece it saw."""
    hsv = prof.hsv_table(colours)
    expected = prof.expected_fn()
    info = {"camera": name, "frames": len(views), "workspace_frames": sum(v["crop"] is not None for v in views),
            "errors": sorted({v["error"] for v in views if v["error"]}),
            "repaired": sum(1 for v in views for d in v["dets"] if d.get("ok") and d.get("repair"))}
    entries = []
    crop_shape = next((v["crop"].shape for v in views if v["crop"] is not None), None)
    for t in scoring.build_tracks(views, mm_per_px)[:MAX_PIECES]:
        sc = scoring.score_track(t, views, hsv, expected, tolerance, len(views))
        s = scoring.track_summary(t, views)
        x_mm = s["x_rel"] * (crop_shape[1] - 1) * mm_per_px
        y_mm = s["y_rel"] * (crop_shape[0] - 1) * mm_per_px
        entries.append({
            "camera": name, "color": s["color"], "shape": s["shape"], "score": round(sc["score"], 1),
            "components": {k: round(v, 3) for k, v in sc["components"].items()},
            "spread_mm": None if sc["spread_mm"] is None else round(sc["spread_mm"], 2),
            "seen": sc["seen"], "x_rel": round(s["x_rel"], 5), "y_rel": round(s["y_rel"], 5),
            "angle_deg": round(s["angle_deg"], 1), "pos_mm": [round(x_mm, 2), round(y_mm, 2)],
            "repaired": sum(1 for _, d in t["items"] if d.get("repair")),
            "area_px_mm2": round(float(sum(d["area_px"] for _, d in t["items"]) / len(t["items"]))
                                 * mm_per_px ** 2, 0)})
    if not entries:
        rejected = [f"{d['color']} {d['shape']} {d['reason']}" for v in views for d in v["dets"] if not d["ok"]]
        info["note"] = "; ".join(info["errors"] + sorted(set(rejected))[:3]) or "no blobs"
    info["pieces"] = len(entries)
    return info, entries


def choose(per_cam):
    """(rows, chosen_row): matched pieces across cameras and the one to pick (or None).

    The piece whose best view scores highest; ties -> the larger piece (the old 'largest first')."""
    rows = scoring.match_cameras(per_cam)
    if not rows:
        return rows, None
    row = max(rows, key=lambda r: (r["cams"][r["best"]]["score"], r["cams"][r["best"]]["area_px_mm2"]))
    return rows, row


def camera_text(name, row, info):
    if name in row["cams"]:
        v = row["cams"][name]
        rep = f", repaired in {v['repaired']} frame(s)" if v.get("repaired") else ""
        return f"{name} {v['score']:.0f} [{scoring.short_components(v['components'])}]{rep}"
    return f"{name} did not see it ({info.get('note') or str(info.get('pieces', 0)) + ' other piece(s)'})"
