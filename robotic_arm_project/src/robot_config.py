"""
robot_config.py
================
Physical and kinematic description of the simulated 6-axis robotic arm.

The manipulator is described using the standard Denavit-Hartenberg (DH)
convention. The dimensions below are loosely based on a UR5-class
industrial arm (units: meters, radians) but can be swapped for any
6-DOF serial manipulator by editing DH_PARAMS.

DH row format: (a, alpha, d, theta_offset)
    a            - link length            (m)
    alpha        - link twist             (rad)
    d            - link offset            (m)
    theta_offset - joint angle offset applied to the variable joint angle
"""

import numpy as np

# ---------------------------------------------------------------------------
# Denavit-Hartenberg parameters (one row per joint, base -> end-effector)
# ---------------------------------------------------------------------------
DH_PARAMS = [
    # a       alpha        d        theta_offset
    (0.0000,  np.pi / 2,  0.1625,   0.0),   # Joint 1 - base yaw
    (-0.4250, 0.0,        0.0000,   0.0),   # Joint 2 - shoulder
    (-0.3922, 0.0,        0.0000,   0.0),   # Joint 3 - elbow
    (0.0000,  np.pi / 2,  0.1333,   0.0),   # Joint 4 - wrist 1
    (0.0000, -np.pi / 2,  0.0997,   0.0),   # Joint 5 - wrist 2
    (0.0000,  0.0,        0.0996,   0.0),   # Joint 6 - wrist 3 / flange
]

NUM_JOINTS = len(DH_PARAMS)

# Joint limits (radians) - symmetric +-350 deg for main joints, +-360 wrist
JOINT_LIMITS = np.array([
    [-2.0 * np.pi, 2.0 * np.pi],   # J1
    [-np.pi,       np.pi],         # J2 (avoid full flip through ground)
    [-np.pi,       np.pi],         # J3
    [-2.0 * np.pi, 2.0 * np.pi],   # J4
    [-2.0 * np.pi, 2.0 * np.pi],   # J5
    [-2.0 * np.pi, 2.0 * np.pi],   # J6
])

# Maximum joint velocity (rad/s) and acceleration (rad/s^2) - used by the
# trajectory time-scaling module to respect actuator dynamics.
JOINT_VEL_LIMIT = np.deg2rad([180, 180, 180, 200, 200, 200])   # rad/s
JOINT_ACC_LIMIT = np.deg2rad([400, 400, 400, 500, 500, 500])   # rad/s^2

# Approximate link "radius" (m) used for capsule-based collision checking.
# Each entry corresponds to the cylindrical envelope around the link that
# connects joint i to joint i+1.
LINK_COLLISION_RADIUS = [0.08, 0.07, 0.06, 0.05, 0.05, 0.05]

# Default home configuration (radians)
HOME_POSITION = np.zeros(NUM_JOINTS)

# Comfortable "ready" pose used as an IK seed - avoids singular elbow-locked
# configurations and helps the numerical IK solver converge quickly.
READY_POSE = np.array([0.0, -np.pi / 3, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
