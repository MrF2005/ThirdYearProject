"""EXECUTION layer: all arm motion and pose storage. No detection, no decisions."""
import json
import time
from pathlib import Path
from messages import PickPlan
from pyniryo import PoseObject

POSES_FILE = Path("saved_poses.json")


def load_poses():
    return json.loads(POSES_FILE.read_text()) if POSES_FILE.exists() else {}


class Executor:
    def __init__(self, robot, speed=100):
        self.robot = robot
        poses = load_poses()
        for key in ("observation", "place"):
            if key not in poses:
                raise SystemExit(f"No '{key}' pose saved. Run with --record {key} first.")
        self.observe_joints = poses["observation"]["joints"]
        self.place_pose = PoseObject(*poses["place"]["pose"])
        robot.set_arm_max_velocity(speed)

    def go_to_observation(self):
        self.robot.move_joints(self.observe_joints)

    def pick_and_place(self, plan: PickPlan):
        pose = PoseObject(plan.x, plan.y, plan.z, plan.roll, plan.pitch, plan.yaw)
        self.robot.pick_from_pose(pose)
        self.robot.place_from_pose(self.place_pose)


def record_pose(robot, name):
    """Hand-guided pose recording (--record observation / place)."""
    poses = load_poses()
    print("Turning learning mode ON. Move the arm by hand, then press Enter.")
    robot.set_learning_mode(True)
    input(f"Position the arm for '{name}' and press Enter... ")
    joints = robot.get_joints()
    joints = joints.to_list() if hasattr(joints, "to_list") else list(joints)
    poses[name] = {"joints": [float(j) for j in joints], "pose": robot.get_pose().to_list()}
    POSES_FILE.write_text(json.dumps(poses, indent=2))
    robot.set_learning_mode(False)
    print(f"Saved '{name}' to {POSES_FILE}")


def ensure_ready(robot, workspace):
    if robot.need_calibration():
        raise SystemExit("Robot needs calibration. Run: python3 scripts/diagnose.py --calibrate (or scripts/recalibrate.py if the mat moved).")
    if workspace not in robot.get_workspace_list():
        raise SystemExit(f"Workspace '{workspace}' not on the robot: {robot.get_workspace_list()}")
    try:
        robot.clear_collision_detected()
    except Exception:
        pass
    if robot.get_learning_mode():
        robot.set_learning_mode(False)
        time.sleep(0.5)
    robot.update_tool()
    print(f"Tool id: {robot.get_current_tool_id()}")
