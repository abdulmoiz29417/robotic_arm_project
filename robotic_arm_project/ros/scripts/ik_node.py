#!/usr/bin/env python3
"""
ik_node.py
==========
ROS node that exposes the numerical Inverse Kinematics solver
(src/kinematics.py) as a ROS service, so any other ROS node (a task
planner, an MoveIt front-end, a teach-pendant GUI, etc.) can request
"what joint angles reach this XYZ point" without re-implementing the math.

Service:
    /robotic_arm/solve_ik   (robotic_arm_project/SolveIK)
        request:  geometry_msgs/Point target_position
                  bool       use_orientation
                  geometry_msgs/Quaternion target_orientation
        response: float64[]  joint_angles
                  bool        success
                  float64     position_error

NOTE ON RUNNING THIS NODE
--------------------------
This script requires a working ROS 1 (Noetic) environment with rospy,
geometry_msgs, and a catkin workspace containing this package (so the
custom SolveIK.srv is generated). It cannot run inside this sandbox,
which has no ROS installation - it is provided as the deployable ROS
integration layer for use on a machine / Docker image with ROS installed.
Build/run instructions are in ros/README_ROS.md.
"""

import os
import sys

import rospy
from geometry_msgs.msg import Point, Quaternion
from std_msgs.msg import Float64MultiArray

# Make the pure-python planning stack importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from kinematics import inverse_kinematics_multi_start  # noqa: E402

try:
    # Custom service message: define in srv/SolveIK.srv (see ros/srv/)
    from robotic_arm_project.srv import SolveIK, SolveIKResponse
except ImportError:
    SolveIK = None  # Allows `--check-syntax` style linting without a full build


def quaternion_to_matrix(q: Quaternion):
    import numpy as np
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def handle_solve_ik(req):
    import numpy as np
    target_pos = np.array([req.target_position.x,
                            req.target_position.y,
                            req.target_position.z])

    target_rot = None
    if req.use_orientation:
        target_rot = quaternion_to_matrix(req.target_orientation)

    result = inverse_kinematics_multi_start(target_pos, target_rot)

    rospy.loginfo(
        "[ik_node] target=%s success=%s pos_err=%.5f",
        target_pos.tolist(), result.success, result.position_error
    )

    resp = SolveIKResponse()
    resp.joint_angles = result.q.tolist()
    resp.success = bool(result.success)
    resp.position_error = float(result.position_error)
    return resp


def main():
    rospy.init_node("ik_node")
    rospy.Service("/robotic_arm/solve_ik", SolveIK, handle_solve_ik)
    rospy.loginfo("[ik_node] Ready to solve IK requests on /robotic_arm/solve_ik")
    rospy.spin()


if __name__ == "__main__":
    main()
