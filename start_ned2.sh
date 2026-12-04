#!/usr/bin/env bash
# One-command start for a Ned2 session (macOS Terminal).
#
#   ./start_ned2.sh                 open 3 Terminal windows: perception engine, NedVision, ready shell
#   ./start_ned2.sh --force-cal     also force a joint auto-calibration even if not needed
#   ./start_ned2.sh --no-vision     skip the vision check (arm stays where it is after calibrating)
#   ./start_ned2.sh --no-gui        do not start NedVision
#   ./start_ned2.sh --no-bolt       engine without the Femto Bolt (wrist camera only)
#   ./start_ned2.sh --fake          no robot, no cameras: fake robot + replayed snapshots (nothing moves)
#   ./start_ned2.sh --host 10.10.10.10
#
# Window 1  scripts/perception_engine.py  holds the one robot connection AND both cameras
#           (leave running; replaced robot_server.py on 1 Dec 2026). A quick connection failure
#           is retried (3 attempts). The launcher waits until the engine reports it is ready
#           (up to SERVER_TIMEOUT s; finding the Bolt can take ~20 s) before opening windows 2
#           and 3; if it never gets there, they are not opened.
# Window 2  vision_gui.py              NedVision at http://localhost:8008 (a viewer of the engine)
# Window 3  checks + auto-calibration, then a shell with the venv active in the project root:
#             ping + port check -> wait for the server -> joint auto-calibration if needed
#             -> diagnose.py --vision (moves to the observation pose, detection sweep, no picks)
#
# NO HUMAN STEPS, BUT: the arm MOVES (auto-calibration and the observation pose). Clear the
# workspace and keep the e-stop in reach before running. Close Niryo Studio first.
#
# Not automated (cannot be): the Test_2 workspace (mat) calibration is hand-guided with the
# calibration tip. If the mat or robot moved, run scripts/recalibrate.py yourself afterwards.

set -u
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$PROJECT/$(basename "${BASH_SOURCE[0]}")"
VENV="$HOME/venvs/ned2/bin/activate"
HOST="10.30.18.12"
FORCE_CAL=0
VISION=1
GUI=1
ROLE="launch"
SERVER_TIMEOUT=60  # seconds the launcher waits for the engine (robot + cameras) to be ready
BOLT=1
FAKE=0
SERVER_TRIES=3     # server window: attempts when the connection fails within 10 s
STATUS_FILE="$HOME/.ned2_server_status"   # written by perception_engine.py --status-file

while [ $# -gt 0 ]; do
  case "$1" in
    server|gui|ready) ROLE="$1" ;;
    --host) HOST="$2"; shift ;;
    --force-cal) FORCE_CAL=1 ;;
    --no-vision) VISION=0 ;;
    --no-gui) GUI=0 ;;
    --no-bolt) BOLT=0 ;;
    --fake) FAKE=1 ;;
    -h|--help) sed -n 2,26p "$SELF"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 2 ;;
  esac
  shift
done

setup_env() {
  if [ ! -f "$VENV" ]; then echo "venv not found at $VENV"; exit 1; fi
  # shellcheck disable=SC1090
  source "$VENV"
  cd "$PROJECT" || exit 1
}

broker_up() {
  python3 -c "from execution.connection import broker_available as b; import sys; sys.exit(0 if b() else 1)" 2>/dev/null
}

# Open a new Terminal window running this script in the given role.
open_window() {
  local args="$1"
  osascript >/dev/null <<EOF
tell application "Terminal"
  activate
  do script "'$SELF' $args"
end tell
EOF
}

case "$ROLE" in
  server)
    setup_env
    printf '\033]0;Ned2 engine\007'
    echo "== Perception engine ($HOST). Leave this window open; Ctrl+C ends the session."
    ENGINE_ARGS=()
    [ "$BOLT" = 0 ] && ENGINE_ARGS+=(--no-bolt)
    [ "$FAKE" = 1 ] && ENGINE_ARGS+=(--fake)
    for attempt in $(seq 1 "$SERVER_TRIES"); do
      t0=$SECONDS
      python3 scripts/perception_engine.py --host "$HOST" --status-file "$STATUS_FILE" ${ENGINE_ARGS[@]+"${ENGINE_ARGS[@]}"} && break
      # A failure within 10 s (e.g. a one-off "No route to host" just after Terminal starts)
      # is retried; a server that ran for a while and then stopped is not restarted.
      if [ $((SECONDS - t0)) -lt 10 ] && [ "$attempt" -lt "$SERVER_TRIES" ]; then
        echo "retrying" > "$STATUS_FILE"
        echo "== Retrying in 3 s (attempt $((attempt + 1))/$SERVER_TRIES)..."
        sleep 3
      else
        grep -q '^failed' "$STATUS_FILE" 2>/dev/null && echo "gave up: $(cat "$STATUS_FILE")" > "$STATUS_FILE"
        break
      fi
    done
    ;;

  gui)
    setup_env
    printf '\033]0;NedVision\007'
    echo "== Waiting for the perception engine..."
    for _ in $(seq 1 60); do broker_up && break; sleep 1; done
    echo "== NedVision (http://localhost:8008). Reset the camera stream sliders to 1.0 before leaving."
    python3 vision_gui.py --host "$HOST"
    ;;

  ready)
    setup_env
    printf '\033]0;Ned2 ready\007'
    fail() { echo; echo "!! $1"; echo "!! Stopped before moving the arm."; exec "${SHELL:-/bin/zsh}" -i; }

    if [ "$FAKE" = 1 ]; then
      echo "== FAKE session: no robot, nothing moves. Network, calibration and the vision sweep are skipped."
      for _ in $(seq 1 60); do broker_up && break; sleep 1; done
      broker_up || fail "Perception engine not available after 60 s. Check the 'Ned2 engine' window."
      echo "   Try:  python3 scripts/runTrials.py --perception dual --trials 3 --condition fake_test --shape square --color blue"
      exec "${SHELL:-/bin/zsh}" -i
    fi

    echo "== 1/4 Network"
    ping -c 3 -t 5 "$HOST" >/dev/null 2>&1 || fail "No ping reply from $HOST. Is the robot on and on the lab network?"
    nc -z -G 3 "$HOST" 40001 >/dev/null 2>&1 || fail "Port 40001 closed on $HOST. Is the robot fully booted?"
    echo "   OK  $HOST reachable, port 40001 open"

    echo "== 2/4 Waiting for the perception engine"
    for _ in $(seq 1 60); do broker_up && break; sleep 1; done
    broker_up || fail "Perception engine not available after 60 s. Check the 'Ned2 engine' window (Niryo Studio open?)."
    echo "   OK  shared connection up"

    echo "== 3/4 Joint auto-calibration (arm moves if needed)"
    if [ "$FORCE_CAL" = 1 ]; then
      python3 - "$HOST" <<'PY' || fail "Forced calibration failed."
import sys
from execution.connection import connect
from execution.calibration import calibrate_robot
r = connect(sys.argv[1])
try:
    calibrate_robot(r, force=True)
finally:
    r.close_connection()
PY
    fi
    if [ "$VISION" = 1 ]; then
      echo "== 4/4 Diagnostics + observation pose + detection sweep (no picks)"
      python3 scripts/diagnose.py --host "$HOST" --calibrate --vision || fail "diagnose.py reported a problem (see above)."
    else
      python3 scripts/diagnose.py --host "$HOST" --calibrate || fail "diagnose.py reported a problem (see above)."
      echo "== 4/4 Vision check skipped (--no-vision)"
    fi

    echo
    echo "== Ready. Venv active, in the project root."
    echo "   Robot calibrated. Test_2 was NOT recalibrated (hand-guided)."
    echo "   If the mat or robot moved since last session: python3 scripts/recalibrate.py --skip-robot-cal"
    echo "   Trials:  python3 scripts/runTrials.py --perception local --trials 10 --condition baseline --shape square"
    echo "            python3 scripts/runTrials.py --perception dual --trials 10 --condition engine_dual --shape square --color blue"
    exec "${SHELL:-/bin/zsh}" -i
    ;;

  launch)
    [ "$(uname)" = "Darwin" ] || { echo "This launcher opens macOS Terminal windows; run it on the Mac."; exit 1; }
    cd "$PROJECT" && source "$VENV" 2>/dev/null
    if broker_up; then
      echo "Perception engine (or an old robot server) already running, not starting another."
    else
      rm -f "$STATUS_FILE"
      sargs="--host $HOST"
      [ "$BOLT" = 0 ] && sargs="$sargs --no-bolt"
      [ "$FAKE" = 1 ] && sargs="$sargs --fake"
      open_window "server $sargs"
      # Open NedVision and the ready shell only once the engine has the robot and cameras.
      echo "Started the perception engine; waiting for it to connect to the robot and cameras (up to ${SERVER_TIMEOUT} s)..."
      ok=0; st=""
      for _ in $(seq 1 "$SERVER_TIMEOUT"); do
        st="$(cat "$STATUS_FILE" 2>/dev/null)"
        case "$st" in
          ready*) ok=1; break ;;
          "gave up"*|stopped*) break ;;
        esac
        sleep 1
      done
      if [ "$ok" != 1 ]; then
        echo "!! The perception engine did not get ready (${st:-no status after ${SERVER_TIMEOUT} s})."
        echo "!! See the 'Ned2 engine' window. NedVision and the ready shell were not opened."
        echo "!! Fix the problem, then run ./start_ned2.sh again."
        exit 1
      fi
      echo "Perception engine ready. Opening NedVision and the ready shell."
    fi
    if [ "$GUI" = 1 ]; then
      if lsof -iTCP:8008 -sTCP:LISTEN >/dev/null 2>&1; then
        echo "NedVision already running on port 8008, not starting another."
      else
        open_window "gui --host $HOST"
      fi
    fi
    extra="--host $HOST"
    [ "$FORCE_CAL" = 1 ] && extra="$extra --force-cal"
    [ "$VISION" = 0 ] && extra="$extra --no-vision"
    [ "$FAKE" = 1 ] && extra="$extra --fake"
    open_window "ready $extra"
    if [ "$FAKE" = 1 ]; then
      echo "Opened the session windows (FAKE: nothing moves)."
    else
      echo "Opened the session windows. The arm will move during calibration and the vision check."
    fi
    ;;
esac
