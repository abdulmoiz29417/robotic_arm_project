#!/usr/bin/env python3
"""
trajectory_publisher.py
========================
ROS node that ties the full pipeline together for real deployment:

    Point A, Point B  --(kinematics.py)-->  joint targets
                      --(planner.py)-->      collision-free waypoints
                      --(trajectory.py)-->   smooth, time-scaled trajectory
                      --(this node)-->       trajectory_msgs/JointTrajectory
                                              published to the ros_control
                                              joint position controllers,
                                              plus visualization_msgs/Marker
                                              for the planned end-effector
                                              path in RViz.

Also exposes an action-style topic interface:
    /robotic_arm/move_to_point   (geometry_msgs/Point)  -- goal input
    /robotic_arm/trajectory_status (std_msgs/String)     -- status output

Obstacles are read from the ROS parameter server (~obstacles) so they can
be populated by a perception node (e.g. from Gazebo model poses or a real
depth-camera pipeline) instead of being hardcoded, unlike the offline
main.py demo.

NOTE: Requires a full ROS 1 (Noetic) + this catkin package. See
ros/README_ROS.md for build instructions. Not runnable in this sandbox.
"""

import os
import sys

import rospy
from geometry_msgs.msg import Point
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from kinematics import inverse_kinematics_multi_start          # noqa: E402
from collision import Environment, CollisionChecker             # noqa: E402
from planner import plan_path                                   # noqa: E402
from trajectory import build_trajectory                         # noqa: E402
from robot_config import READY_POSE                             # noqa: E402

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


class TrajectoryPublisherNode:
    def __init__(self):
        self.traj_pub = rospy.Publisher(
            "/robotic_arm/joint_trajectory_controller/command",
            JointTrajectory, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher(
            "/robotic_arm/planned_path_marker", Marker, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher(
            "/robotic_arm/trajectory_status", String, queue_size=1)

        self.current_q = READY_POSE.copy()
        rospy.Subscriber("/robotic_arm/move_to_point", Point, self.on_goal_point)

    def _load_environment(self) -> Environment:
        """Populate obstacles from the ROS parameter server."""
        import numpy as np
        env = Environment(
            ground_z=rospy.get_param("~ground_z", 0.0),
            safety_margin=rospy.get_param("~safety_margin", 0.02),
        )
        spheres = rospy.get_param("~obstacles/spheres", [])
        for s in spheres:
            env.add_sphere(center=s["center"], radius=s["radius"])
        boxes = rospy.get_param("~obstacles/boxes", [])
        for b in boxes:
            env.add_box(center=b["center"], half_extents=b["half_extents"])
        return env

    def on_goal_point(self, msg: Point):
        import numpy as np
        self.status_pub.publish(String(data="PLANNING"))
        target = np.array([msg.x, msg.y, msg.z])

        ik_result = inverse_kinematics_multi_start(target)
        if not ik_result.success:
            self.status_pub.publish(String(data="IK_FAILED"))
            rospy.logwarn("[trajectory_publisher] IK did not converge for %s", target)
            return

        env = self._load_environment()
        checker = CollisionChecker(env)
        plan = plan_path(self.current_q, ik_result.q, checker)

        if not plan.success:
            self.status_pub.publish(String(data="PLANNING_FAILED"))
            rospy.logwarn("[trajectory_publisher] No collision-free path found")
            return

        trajectory = build_trajectory(plan.path)
        self._publish_joint_trajectory(trajectory)
        self._publish_path_marker(plan.path)
        self.current_q = ik_result.q
        self.status_pub.publish(String(data="EXECUTING"))

    def _publish_joint_trajectory(self, trajectory):
        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES
        for sample in trajectory.sample_dense(n=50):
            pt = JointTrajectoryPoint()
            pt.positions = sample.q.tolist()
            pt.velocities = sample.qd.tolist()
            pt.accelerations = sample.qdd.tolist()
            pt.time_from_start = rospy.Duration(sample.t)
            msg.points.append(pt)
        self.traj_pub.publish(msg)
        rospy.loginfo("[trajectory_publisher] Published %d-point trajectory "
                       "over %.2fs", len(msg.points), trajectory.duration)

    def _publish_path_marker(self, path):
        from kinematics import forward_kinematics
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "planned_ee_path"
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.01
        marker.color.g = 1.0
        marker.color.a = 1.0
        for q in path:
            p = forward_kinematics(q).ee_pose[:3, 3]
            pt = Point(x=p[0], y=p[1], z=p[2])
            marker.points.append(pt)
        self.marker_pub.publish(marker)


def main():
    rospy.init_node("trajectory_publisher")
    TrajectoryPublisherNode()
    rospy.loginfo("[trajectory_publisher] Listening on /robotic_arm/move_to_point")
    rospy.spin()


if __name__ == "__main__":
    main()
