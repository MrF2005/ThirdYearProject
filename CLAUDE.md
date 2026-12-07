# Notes for Claude sessions on this project (Ned2 TYP)

## Workflow between cloud sessions and the real robot

- Cloud sessions CANNOT test on hardware. There is no Ned2, camera or robot
  network here. Never claim robot behaviour is verified.
- At the end of every change, list anything that needs checking on the real
  Ned2 under a heading "Needs testing on the Ned2" (motions, poses, gripper,
  calibration, camera/vision, connection/timing), with what to check and what
  "working" looks like.
- Work on the session's `claude/...` branch. Never commit to or merge into
  `main` - the user merges only after it works on the arm.
- The user's local flow (remind them if relevant):
  1. Commit or stash local changes first.
  2. `git fetch` then `git checkout <cloud branch>` (don't pull straight into main).
  3. Test on the Ned2, then merge.

## Robot-specific config stays out of the repo

- Don't hardcode or commit the robot's IP address, calibration values or
  saved poses. These belong in local, gitignored files so cloud changes can't
  overwrite them.
- Don't edit or regenerate local calibration files (e.g. `saved_poses.json`,
  workspace calibration) unless the user explicitly asks.
- Known spots that still hold robot-specific values in the repo:
  - `scripts/robot_server.py` (and other scripts) - `10.30.18.12` default host
  - `saved_poses.json` - tracked joint/pose calibration
  Prefer reading these from a gitignored local file (with a committed
  `*.example` template) if touching that code.

## Commits

- No Claude watermark in commits: no `Co-Authored-By: Claude`, no
  `Claude-Session` links, no "Generated with Claude Code" lines.

## Style

- No em dashes in docs or messages - use regular hyphens.
