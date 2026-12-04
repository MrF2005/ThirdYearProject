"""PERCEPTION ENGINE layer: Niryo's onboard detection (the baseline), used by diagnose.py,
recalibrate.py and NedVision's 'Robot detect'. Trials use the engine's 'robot' mode, which makes the
same calls (perception_engine/engine.py _detect_onboard). Never moves the arm.
"""
import time
from messages import Detection
from pyniryo import ObjectShape, ObjectColor


class Perception:
    def __init__(self, robot, workspace, shape="any", colors=("any",), height_offset=0.0):
        self.robot = robot
        self.workspace = workspace
        self.height_offset = height_offset
        self.set_target(shape, colors)

    def set_target(self, shape="any", colors=("any",)):
        """What to look for next, e.g. ("circle", ["blue"]). Used between trials in runTrials -i."""
        self.shape = ObjectShape[shape.upper()]
        self.colors = [ObjectColor[c.upper()] for c in colors]  # tried in order

    def detect(self) -> Detection:
        t0 = time.time()
        for c in self.colors:
            found, pose, f_shape, f_color = self.robot.get_target_pose_from_cam(
                self.workspace, self.height_offset, self.shape, c
            )
            if found:
                return Detection(True, pose.x, pose.y, pose.z, pose.roll, pose.pitch,
                                 pose.yaw, str(f_shape), str(f_color), round(time.time() - t0, 2))
        return Detection(False, detect_s=round(time.time() - t0, 2))

