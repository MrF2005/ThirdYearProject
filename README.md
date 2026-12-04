# Third Year Project

Effect of lighting and shadow degradation on Niryo Ned2 pick-and-place, with software-only recovery (CLAHE, Retinex, shadow suppression, Otsu).

Layers: perception_engine -> task_logic -> execution.

- `perception_engine/` one process (`scripts/perception_engine.py`) that owns the robot connection and both
  cameras (Vision Set on the wrist, Femto Bolt overhead), runs one detection pipeline with a profile per
  camera, scores and fuses the two views, and serves detections, frames and live state.
- `task_logic/` turns a Detection into a PickPlan (per-camera pick offsets, `configs/pick_offsets.json`).
- `execution/` moves the arm (observation pose, pick, place); its calls go through the engine.
- `vision_gui.py` (NedVision) is a viewer of the engine; `scripts/runTrials.py` and `scripts/test_local_all.py` run trials.

Setup:
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Start a session: `./start_ned2.sh` (or `./start_ned2.sh --fake` offline). Checks: `python3 scripts/selftest_engine.py`.
See ENGINE_NOTES.md for the engine's changes (1-4 Dec 2026). The perception engine was built in a separate
TempCode folder and migrated here on 4 Dec 2026. The original pipeline (`perception/`, `scripts/robot_server.py`)
is at tag `original-final`; for comparison runs it is checked out next to this folder as a git worktree:
`git worktree add --detach ../OriginalPipeline original-final`.
