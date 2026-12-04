#!/usr/bin/env python3
"""
Merge another copy of the project's results and logs into this one (4 Dec 2026, for the TempCode migration).

    python3 scripts/merge_logs.py --from ../TempCode --dry-run    # show what would change
    python3 scripts/merge_logs.py --from ../TempCode              # do it

Safe to run again: rows and log lines already here are skipped, so it can be rerun after more trials in
the other folder (e.g. the rest of a session started in TempCode, or A/B blocks run in ../OriginalPipeline).

  results.csv              rows not already here (same timestamp, condition and trial) are appended, then the
                           file is sorted by timestamp. Old rows with no 'pipeline' get one: 'original' up to
                           the last original-pipeline row before the engine (2026-12-01T16:38:31), 'engine'
                           after it for rows from the engine folder; a blank cal_id is filled from the notes
                           ('cal ab12cd'). The file is upgraded to the trial_log.py columns first (copy in logs/).
  logs/calibration_log.csv rows not already here (same session_id and timestamp) are appended
  logs/**/*.jsonl          lines not already here are appended (a missing file is copied)
  other files in logs/     copied if missing here; a different file of the same name is left alone and reported
"""
import argparse
import csv
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import trial_log

LAST_ORIGINAL = "2026-12-01T16:38:31"     # last row the original pipeline wrote before the engine took over
CAL_RE = re.compile(r"\bcal ([0-9a-f]{6})\b")


def read_csv(path):
    with Path(path).open(newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def merge_results(src, dst, src_pipeline, dry):
    if not src.exists():
        print(f"results.csv: none in {src.parent}")
        return
    if not dry:
        trial_log.prepare_results(dst)
    _, here = read_csv(dst) if dst.exists() else ([], [])
    _, there = read_csv(src)
    key = lambda r: (r.get("timestamp"), r.get("condition"), str(r.get("trial")))
    seen = {key(r) for r in here}
    new = [r for r in there if key(r) not in seen]
    filled = 0
    for r, origin in [(r, "here") for r in here] + [(r, "there") for r in new]:
        if not r.get("pipeline"):
            ts = r.get("timestamp", "")
            r["pipeline"] = "original" if ts <= LAST_ORIGINAL else (src_pipeline if origin == "there" else trial_log.PIPELINE)
            filled += 1
        if not r.get("cal_id"):
            m = CAL_RE.search(r.get("notes", ""))
            if m:
                r["cal_id"] = m.group(1)
    rows = sorted(here + new, key=lambda r: r.get("timestamp", ""))
    print(f"results.csv: {len(new)} new row(s) from {src.parent.name}, {len(here)} already here; "
          f"pipeline filled in on {filled} row(s)")
    if dry:
        return
    tmp = dst.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=trial_log.RESULT_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in trial_log.RESULT_FIELDS})
    os.replace(tmp, dst)


def merge_calibration_log(src, dst, dry):
    if not src.exists():
        return
    if not dst.exists():
        print(f"{dst}: copied")
        if not dry:
            shutil.copy2(src, dst)
        return
    head, here = read_csv(dst)
    _, there = read_csv(src)
    seen = {(r.get("session_id"), r.get("timestamp")) for r in here}
    new = [r for r in there if (r.get("session_id"), r.get("timestamp")) not in seen]
    print(f"{dst}: {len(new)} new row(s)")
    if new and not dry:
        rows = sorted(here + new, key=lambda r: r.get("timestamp", ""))
        tmp = dst.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=head, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, dst)


def merge_logs(src_root, dry):
    src_logs, copied, appended, conflicts = src_root / "logs", 0, 0, []
    for p in sorted(src_logs.rglob("*")):
        if not p.is_file() or p.name in (".gitkeep", ".DS_Store") or p.name == "calibration_log.csv":
            continue
        rel = p.relative_to(src_logs)
        q = Path("logs") / rel
        if not q.exists():
            copied += 1
            if not dry:
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
        elif p.suffix == ".jsonl":
            have = set(q.read_text().splitlines())
            add = [ln for ln in p.read_text().splitlines() if ln.strip() and ln not in have]
            if add:
                appended += len(add)
                if not dry:
                    with q.open("a") as f:
                        f.write("\n".join(add) + "\n")
        elif p.read_bytes() != q.read_bytes():
            conflicts.append(str(rel))
    print(f"logs/: {copied} file(s) copied, {appended} jsonl line(s) appended")
    for c in conflicts:
        print(f"  left alone (different file of the same name here): logs/{c}")


def main():
    ap = argparse.ArgumentParser(description="Merge another project folder's results.csv and logs into this one")
    ap.add_argument("--from", dest="src", required=True, help="the other folder, e.g. ../TempCode")
    ap.add_argument("--pipeline", default="engine",
                    help="pipeline of that folder's rows after the engine took over, if they have none (default engine)")
    ap.add_argument("--dry-run", action="store_true", help="only report")
    args = ap.parse_args()
    src = Path(args.src).expanduser().resolve()
    if src == ROOT:
        sys.exit("--from is this folder")
    merge_results(src / "results.csv", Path("results.csv"), args.pipeline, args.dry_run)
    merge_calibration_log(src / "logs" / "calibration_log.csv", Path("logs/calibration_log.csv"), args.dry_run)
    merge_logs(src, args.dry_run)
    print("(dry run: nothing changed)" if args.dry_run else "Done.")


if __name__ == "__main__":
    main()
