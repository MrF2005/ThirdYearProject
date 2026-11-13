"""EXECUTION layer, diagnostics side: network, hardware status, pose, and an optional tiny move.

Read-only except wiggle_wrist(), which moves joint 6 slightly and back.
"""
import socket
import time

ROBOT_PORT = 40001  # Ned2 TCP server used by PyNiryo


def ok(msg):
    print(f"  OK   {msg}")


def warn(msg):
    print(f"  WARN {msg}")


def fail(msg):
    print(f"  FAIL {msg}")


def check_network(host):
    """Resolve the host and open the PyNiryo port. Returns the IP, or None on failure."""
    try:
        ip = socket.gethostbyname(host)
        ok(f"{host} resolves to {ip}")
    except socket.gaierror:
        fail(f"Cannot resolve '{host}'. Use --host 10.30.18.12, or check the network.")
        return None
    try:
        with socket.create_connection((ip, ROBOT_PORT), timeout=5):
            ok(f"TCP port {ROBOT_PORT} reachable")
    except OSError as e:
        fail(f"Port {ROBOT_PORT} not reachable: {e}")
        return None
    return ip


def check_status(robot):
    """Print hardware status, learning mode and tool. Returns the status object."""
    hw = robot.get_hardware_status()
    shown = ["hardware_version", "connection_up", "rpi_temperature", "calibration_needed"]
    for name in shown:
        print(f"  {name:<19}: {getattr(hw, name, 'n/a')}")
    for name in sorted(dir(hw)):
        if name.startswith("_") or name in shown:
            continue
        try:
            val = getattr(hw, name)
        except Exception:
            continue
        if not callable(val):
            print(f"  {name:<19}: {val}")
    if getattr(hw, "error_message", ""):
        warn(f"Error message: {hw.error_message}")
    errs = getattr(hw, "hardware_errors", None)
    if errs and any(errs):
        warn(f"Motor errors: {errs}")
    else:
        ok("No motor errors reported")
    try:
        print(f"  {'learning_mode':<19}: {robot.get_learning_mode()}")
        print(f"  {'tool_id':<19}: {robot.get_current_tool_id()}")
    except Exception as e:
        warn(f"Could not read learning mode or tool: {e}")
    return hw


def read_pose(robot):
    """Print and return the current joints (list, radians)."""
    joints = robot.get_joints()
    joints = joints.to_list() if hasattr(joints, "to_list") else list(joints)
    print(f"  Joints (rad): {[round(j, 3) for j in joints]}")
    print(f"  Pose        : {robot.get_pose()}")
    ok("Read pose and joints")
    return joints


def wiggle_wrist(robot, joints, delta=0.1):
    """Rotate joint 6 by about 6 degrees and back, slowly. The arm moves."""
    target = list(joints)
    target[5] += delta
    robot.set_arm_max_velocity(30)
    print(f"  Moving joint 6 +{delta} rad...")
    robot.move_joints(target)
    time.sleep(0.5)
    print("  Returning...")
    robot.move_joints(joints)
    ok("Move and return complete")
