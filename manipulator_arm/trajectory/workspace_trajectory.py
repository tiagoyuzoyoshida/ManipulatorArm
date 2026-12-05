import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

from manipulator_arm.kinematics import inverse_kinematics_position


def append_cartesian_segment(waypoints: list, p_start: np.ndarray, p_end: np.ndarray, theta4: float, s_profile: np.ndarray, skip_first: bool):
    poses = rtb.ctraj(SE3(p_start), SE3(p_end), s_profile)
    start_idx = 1 if skip_first else 0
    for pose in poses[start_idx:]:
        waypoints.append(inverse_kinematics_position(pose.t, theta4=theta4))
