# ROS Integration Layer

This directory contains the **deployable ROS 1 (Noetic) package** that
wraps the pure-Python planning stack in `src/` with real ROS nodes,
a URDF model, Gazebo physics, ros_control joint controllers, and RViz
visualization.

> The pure-Python core (`src/kinematics.py`, `planner.py`, `trajectory.py`,
> `collision.py`) has **no ROS dependency** and is fully tested standalone
> (see `tests/`). This `ros/` package is a thin integration layer around
> it — the same code that produced `outputs/scene_overview.png` in the
> offline demo is what runs inside `ik_node.py` and
> `trajectory_publisher.py` here.

## Prerequisites

- Ubuntu 20.04 + ROS Noetic (`sudo apt install ros-noetic-desktop-full`)
- `ros-noetic-gazebo-ros-pkgs`, `ros-noetic-gazebo-ros-control`
- `ros-noetic-joint-state-controller`, `ros-noetic-position-controllers`
- `ros-noetic-xacro`, `ros-noetic-robot-state-publisher`
- Python 3 with `numpy` and `scipy` on the ROS Python path

## Building

```bash
mkdir -p ~/catkin_ws/src
cp -r robotic_arm_project ~/catkin_ws/src/
# The src/ planning modules must be importable by the ROS scripts:
ln -s ~/catkin_ws/src/robotic_arm_project/src \
      ~/catkin_ws/src/robotic_arm_project/ros/python_src   # optional convenience symlink

cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

## Running the full simulation

```bash
roslaunch robotic_arm_project robot_simulation.launch
```

This will:
1. Start Gazebo with the arm spawned at the origin.
2. Start `robot_state_publisher` broadcasting TF from `/joint_states`.
3. Start `ik_node.py`, exposing `/robotic_arm/solve_ik`.
4. Start `trajectory_publisher.py`, listening on `/robotic_arm/move_to_point`.
5. Open RViz with the robot model, TF tree, and planned-path marker preloaded.

## Commanding a motion

Publish a target point and the pipeline (IK -> RRT/direct planning ->
quintic-scaled trajectory) runs automatically and streams a
`trajectory_msgs/JointTrajectory` to the Gazebo joint controllers:

```bash
rostopic pub /robotic_arm/move_to_point geometry_msgs/Point "{x: -0.35, y: 0.35, z: 0.55}"
```

Watch status updates:

```bash
rostopic echo /robotic_arm/trajectory_status
```

## Calling the IK service directly

```bash
rosservice call /robotic_arm/solve_ik "{target_position: {x: 0.45, y: -0.3, z: 0.35}, use_orientation: false}"
```

## Adding obstacles for the planner

Obstacles are read from the parameter server (typically loaded from a
YAML file or set by a perception node) rather than hardcoded, so the
planner reacts to whatever the world actually contains:

```yaml
# example: ros/config/obstacles.yaml
obstacles:
  spheres:
    - {center: [-0.10, -0.20, 0.45], radius: 0.08}
  boxes:
    - {center: [0.3, 0.3, 0.2], half_extents: [0.05, 0.05, 0.2]}
```

```bash
rosparam load ros/config/obstacles.yaml /trajectory_publisher
```

## Why matplotlib *and* RViz/Gazebo?

The offline `src/main.py` demo (matplotlib) requires no ROS installation
at all and is what was used to validate the kinematics, planner, and
trajectory logic in this sandbox (see `outputs/`). The `ros/` package
here is the production integration path: identical math, running as real
ROS nodes, with physics-accurate collision/gravity in Gazebo and
standard RViz tooling for a robotics team's normal workflow.
