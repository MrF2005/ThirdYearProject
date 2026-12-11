# Perception engine (built in TempCode from 1 Dec 2026, migrated here 4 Dec 2026)

A complete copy of ThirdYearProject at `66f6971`, restructured into three layers and with the
accuracy and performance fixes from the 1 Dec review. Trial it here; migrate once it works on the robot.

```
perception_engine/   cameras, detection, fusion, robot link   (one process: scripts/perception_engine.py)
task_logic/          Detection -> PickPlan (per-camera pick offsets)
execution/           Executor: observation pose, pick, place (its motion goes through the engine)
```

## What changed

**Architecture**
- `scripts/perception_engine.py` replaces `scripts/robot_server.py`. It holds the one PyNiryo connection
  (same broker, so `diagnose.py`, `recalibrate.py` etc. work unchanged) and owns both cameras.
- `LocalPerception`, `BoltPerception` and `DualPerception` are gone. Both cameras run one pipeline
  (`perception_engine/pipeline.py`) with a camera profile each (`profiles.py`). Fusion moved to `fusion.py`.
- NedVision is a viewer of the engine: its wrist and Bolt frames come from the engine, and the new
  **Perception engine** panel shows the engine's live pieces, the last trial detection and the calibration id.
  Without the engine it still works as before.
- Detection only uses frames that arrived after the last motion call + 0.25 s (`--settle`).

**Accuracy fixes**
1. **Blue square in clean light.** Pieces the strict mask rejects ("not one piece", wrong size) are retried:
   the blob grows into same-hue pixels clearly more saturated than the mat around that piece (background
   measured 0.8-1.3 piece widths out, in the piece's own hue band, other pieces excluded), within 0.75
   piece widths. Accepted pieces are never touched. On the snapshots: the 1 Dec blue square is recovered
   (41.8x41.7 mm, the wrist's calibrated size is 42.0), nothing else changes, and simulated colour casts
   produce no phantom pieces. NedVision has a "Repair cut-up pieces" tick box. `--no-repair` turns it off.
2. **Score.** Resolution weight is 0 (it was a per-camera constant). It is still logged and breaks ties
   within 2 points.
3. **Per-camera pick offsets** in `configs/pick_offsets.json` (Bolt = wrist's -4 until measured).
   `Detection.camera` picks the offset. Dual trials log both cameras' estimates as robot positions, and
   `scripts/camera_offsets.py` suggests a Bolt offset and reports whether the disagreement depends on position.
   Parallax is not confirmed: test it with the plan below.
4. **Crop maths.** Positions divide by `w - 1` (markers sit on pixels 0 and w-1). Wrist marker centres
   are refined to sub-pixel.
5. **Calibration id.** Every results.csv row ends `| cal ab12cd, engine-1`: a hash of where the robot puts
   the four workspace corners, so rows can be split by calibration. Full reports go to `logs/engine/<date>.jsonl`.

**Performance**
- Recovery (`--recovery clahe+retinex`, etc.) runs on the workspace crop, not the full frame: a few ms per
  step instead of 0.1-0.7 s at 4K, and both cameras are corrected from the mat only.

## Before the lab (iMac, 2 minutes)

```bash
cd ".../SCCM6001 - Robotic Systems Project/ThirdYearProject"
source ~/venvs/ned2/bin/activate
python3 scripts/selftest_engine.py          # 23 checks, all offline; should say ALL PASSED
./start_ned2.sh --fake                      # whole stack with a fake robot: engine, NedVision, ready shell
```
In the fake ready shell, try a dual run, then look at NedVision's Perception engine panel. Ctrl+C the
engine window when done. Fake rows land in results.csv with condition `fake_*`: delete them afterwards.

## In the lab

```bash
./start_ned2.sh                             # engine (robot + both cameras), NedVision, ready shell
```
Same commands as before. New options on `runTrials.py` and `test_local_all.py`:
`--wrist-frames tcp|ros`, `--recovery ...`, `--no-repair`, `--bolt-dx/--bolt-dy`, `--frames N`.
`--bolt-res/--bolt-index` moved to the engine (`scripts/perception_engine.py --bolt-res 1920x1080`).

**Suggested plan**, so each fix is measured on its own:
1. `test_local_all.py --perception local --pieces blue_square green_square --positions centre m1 m2 m3 m4 --trials 3 --condition eng_local`
   then the same with `--no-repair --condition eng_local_norepair` (repair effect, blue square).
2. `test_local_all.py --perception dual --trials 3 --condition eng_dual` (do both cameras now each win sometimes?).
3. `python3 scripts/camera_offsets.py --since 20261202`, then rerun 2 with the suggested
   `--bolt-dx/--bolt-dy` as `--condition eng_dual_off` (squares especially).
4. Recovery under real degradation (blinds open / lamp shadow): `--recovery grayworld+clahe` vs none.

Use `--trials 3` or more per cell: with n=1 a position effect can't be told from chance.

## Notes and limits
- New rows are not exactly comparable with the 66f6971 baseline: positions shift by up to ~0.8 mm at the
  far edge (w-1 fix + sub-pixel markers) and repair adds detections. The calibration id and `engine-1`
  tag identify the new rows. The `--dy -4` wrist offset may need a re-check.
- The engine's live world state uses the ROS stream for the wrist camera; with `--no-ros` it shows the Bolt only.
- NedVision gets the Bolt frames shrunk to 1920 px wide (display and HSV tuning only; trials use the
  engine's full-size frames). `--bolt-max-w 0` for full size.
- Not tested on the real robot or cameras yet (no access from here). Everything above was tested with
  the fake robot and the saved snapshots.

## Migrated to ThirdYearProject (4 Dec 2026)
Done on 4 Dec: `perception/` and `scripts/robot_server.py` removed, TempCode's code copied over the repo,
`TEMPCODE_NOTES.md` renamed to this file, TempCode's results.csv rows and logs merged in with
`scripts/merge_logs.py --from ../TempCode` (safe to run again: rows and log lines already present are skipped).
The original pipeline is at tag `original-final` (and `orig-baseline` = 66f6971, before the 4 Dec changes),
checked out for A/B runs as a worktree in `../OriginalPipeline` (run `robot_server.py` there, not the engine).

## Fixes from the first lab session (2 Dec 2026)

Backups of the changed files are in `_backup_20261202_1420/`. Self-test: 29 checks, ALL PASSED.

- **Bolt reconnects** (`perception_engine/bolt_camera.py`): when the feed drops, the engine looks for the
  Bolt again (the camera that delivers 3840x2160) instead of reopening the old index, which can point
  at another camera or nothing after USB devices reconnect (unplugging the monitor from the dock did it).
- **Bolt resolution is checked**: the engine asks for 3840x2160 every time it opens the camera and checks
  the frames that actually arrive. A wrong size is retried twice after 1.5 s; if it persists, the engine
  uses it with a WARNING, and the label (engine log, NedVision, session describe) reads e.g.
  `1920x1080, asked 3840x2160`. Each trial's report also logs `frame_wh` per camera. On 2 Dec the 18
  trials after the restart ran at 1080p (2.19 px/mm instead of 4.38) without any message.
- **Dual with a dead camera**: no frames from one camera no longer crashes the trial ("list index out of
  range"); the other camera is used and the report notes "no frames from the bolt camera".
- **Errors before the pick are excluded**: in `test_local_all.py` and `runTrials.py`, an error before the
  arm starts the pick logs the trial as excluded (empty success, note "excluded: no pick attempted"),
  so `--resume` reruns it. Errors during the pick still count as failures.
- **`camera_offsets.py`** uses the wrist offset the trials actually ran with (trial log, else the
  session file), not `configs/pick_offsets.json`. On the 2 Dec dual trials (`--dy 0`) it now suggests
  Bolt dx +1.4 dy +1.4 (it said +1.4 / -2.6 before).
- `results.csv`: the two 13:52/13:53 `eng_dual` rows (Bolt feed lost, no pick attempted) are marked
  excluded. `eng_dual` is now 20/28.
- Still to do: `configs/pick_offsets.json` says dy -4 for both cameras, so pass `--dy 0 --bolt-dy 0`
  (or the new Bolt offset) until it is updated.

## Added 2 Dec afternoon

- **NedVision "Last decision, step by step" panel** (under the Perception engine panel). The engine builds
  an account of each detect call (`perception_engine/trace.py`): request, capture and perception per camera
  (frame size, markers, candidates), matching and score table, score breakdown, which piece and camera and
  why (incl. the 2-point tie rule), pick position (crop, mat, robot frame, the other camera's estimate).
  The trial scripts add task logic (offset, final pose) and the outcome; the engine adds every arm motion
  it relays. Needs the engine and NedVision restarted. Backups: `_backup_20261202_1505/`.
- **`scripts/compare_pipelines.py`**: offline comparison with ThirdYearProject's pipeline on the saved
  frames, clean and degraded (+ recovery on whole frame vs crop). Writes `logs/compare/`. Results and
  write-up: the doc "Perception engine vs original pipeline".

## Blanket sweep (11 Dec 2026)

`runTrials.py --sweep`: every piece (`--pieces`, default all six) `--per-piece` times (default 3) in a
shuffled order, each trial at a random spot on the mat and, for squares, a random rotation (0-89 deg).
Before each trial it prints where to put the piece (mm from marker 1 along the m1->m2 and m1->m4 edges,
the turn, a small text map); `--point` also hovers the gripper `--point-height` mm (default 50) over the
spot. Spots stay `--margin` (default 0.2 of the mat, ~34 mm) in from the marker lines. The seed is printed
and logged (`sweep_plan` event in `logs/engine/<date>.jsonl`): the same `--seed` repeats the same pieces,
spots and angles, e.g. under other lighting. results.csv columns are unchanged; notes start with
`sweep 3/18 spot 62,31 mm rel 0.365,0.182 yaw 35 m1` and carry `spot_err`, how far the detection was
from the asked-for spot (includes hand placement error). The end of the run prints success by piece,
by region (centre, m1..m4 quarter) and by square angle. Offline check: `python3 scripts/selftest_sweep.py`.
