# 6-Axis Robotic Arm — Kinematics & Collision-Free Path Planning

Move a simulated 6-DOF robotic arm's end effector from **Point A** to
**Point B**, computing the required joint angles via Inverse Kinematics
and generating a smooth, collision-free trajectory around obstacles.

```
Point A (XYZ) ──► Inverse Kinematics ──► Joint-Space Planner ──► Quintic
                       (DLS/Jacobian)     (Direct / RRT +          Trajectory
Point B (XYZ) ──►                          shortcut smoothing)   (spline + time-law)
                                                                         │
                                                                         ▼
                                                        RViz / Gazebo execution (ROS)
                                                        or matplotlib visualization
```

## What's implemented

| Requirement | Implementation |
|---|---|
| Forward Kinematics | Standard Denavit-Hartenberg (DH) chain, `src/kinematics.py` |
| Inverse Kinematics | Damped Least-Squares (Levenberg-Marquardt) Jacobian solver with multi-start restarts, `src/kinematics.py` |
| 3D Coordinate Geometry | DH transforms, Jacobian, axis-angle orientation error, capsule/sphere/box distance geometry |
| Collision-free trajectory | RRT sampling-based planner + randomized shortcut smoothing, `src/planner.py` |
| Smooth spline motion | Per-joint cubic spline + quintic (5th-order) time-scaling law (zero velocity/acceleration at endpoints), `src/trajectory.py` |
| Physics simulation | ROS 1 (Noetic) package: URDF, Gazebo `gazebo_ros_control` plugin, ros_control position controllers — see `ros/` |
| RViz visualization | RViz config + TF broadcasting + path markers, `ros/rviz/arm_view.rviz` |
| Python | Entire planning stack (`src/`) is pure Python 3 (NumPy/SciPy), framework-independent and unit-tested |

## Project layout

```
robotic_arm_project/
├── src/                      # Pure-Python planning stack (no ROS dependency)
│   ├── robot_config.py       #   DH parameters, joint/velocity/accel limits
│   ├── kinematics.py         #   Forward + Inverse Kinematics, Jacobian
│   ├── collision.py          #   Capsule/sphere/box collision checking
│   ├── planner.py            #   Direct interpolation + RRT + shortcutting
│   ├── trajectory.py         #   Cubic spline + quintic time-scaling
│   ├── visualize.py          #   matplotlib 3D scene / animation rendering
│   └── main.py                #   End-to-end demo (Point A → Point B)
├── tests/
│   └── test_kinematics.py    # FK/IK/Jacobian/planner/trajectory unit tests
├── ros/                      # Deployable ROS 1 package (URDF, Gazebo, RViz)
│   ├── urdf/robotic_arm.urdf.xacro
│   ├── launch/robot_simulation.launch
│   ├── config/joint_controllers.yaml
│   ├── rviz/arm_view.rviz
│   ├── srv/SolveIK.srv
│   ├── scripts/ik_node.py            # ROS service wrapping kinematics.py
│   ├── scripts/trajectory_publisher.py  # ROS node wrapping planner.py + trajectory.py
│   ├── package.xml / CMakeLists.txt
│   └── README_ROS.md         # ROS-specific build/run instructions
├── outputs/                  # Generated visuals (scene image, animation)
├── requirements.txt
└── README.md                  # (this file)
```

## Quick start (no ROS required)

The core algorithms run standalone with just NumPy/SciPy/Matplotlib —
useful for development, grading, or CI, without needing a ROS install.

```bash
pip install -r requirements.txt
cd src
python3 main.py
```

This will:
1. Solve IK for Point A `(0.45, -0.30, 0.35)` and Point B `(-0.35, 0.35, 0.55)`.
2. Verify `FK(IK(target)) ≈ target` to sub-millimeter accuracy.
3. Plan a collision-free joint-space path around a spherical obstacle
   (direct interpolation first; RRT + shortcut smoothing as fallback).
4. Generate a jerk-limited, quintic-time-scaled trajectory and confirm it
   respects joint velocity/acceleration limits.
5. Render `outputs/scene_overview.png` (static 3D scene) and
   `outputs/trajectory_animation.gif` (arm executing the motion).

Run the test suite:

```bash
cd tests
python3 -m pytest test_kinematics.py -v
# or: python3 test_kinematics.py
```

## Running in ROS / RViz / Gazebo

See [`ros/README_ROS.md`](ros/README_ROS.md) for full build and launch
instructions. In short:

```bash
# inside a catkin workspace with ROS Noetic installed
roslaunch robotic_arm_project robot_simulation.launch
rostopic pub /robotic_arm/move_to_point geometry_msgs/Point "{x: -0.35, y: 0.35, z: 0.55}"
```

The ROS nodes (`ik_node.py`, `trajectory_publisher.py`) import and call
the exact same `src/kinematics.py`, `planner.py`, and `trajectory.py`
modules used in the standalone demo — there is one planning
implementation, used two ways (offline visualization here, and live ROS
execution in a full workspace).

## Method notes

**Inverse Kinematics.** Rather than deriving a closed-form solution
specific to one arm geometry, `inverse_kinematics()` uses a Damped
Least-Squares Jacobian iteration (a standard Levenberg-Marquardt-style
approach in robotics), with `inverse_kinematics_multi_start()` retrying
from randomized joint-space seeds to avoid local minima near
singularities. This generalizes to any DH table dropped into
`robot_config.py`, and typically converges to sub-millimeter position
error in under 50 iterations for reachable targets.

**Path planning.** The planner first tries the cheap option — direct
linear interpolation in joint space — and only invokes RRT when that
path is actually blocked. RRT output is jagged by construction, so
randomized shortcut smoothing is applied afterward to remove unnecessary
detours before handing the path to the trajectory generator.

**Trajectory smoothing.** A natural cubic spline gives a C²-continuous
geometric path through the waypoints; a quintic polynomial time-law then
maps path parameter `s ∈ [0,1]` to time so that velocity and
acceleration are exactly zero at the start and end of the motion — this
is the standard way to avoid jerky starts/stops on real actuators. The
trajectory duration is chosen automatically as the minimum time that
keeps every joint within the velocity/acceleration limits defined in
`robot_config.py`.

**Collision checking.** Each link is approximated as a capsule (a
line segment between consecutive joint origins, thickened by a per-link
radius); obstacles are spheres or axis-aligned boxes. This is
appropriate fidelity for *planning-time* collision checks; the ROS/Gazebo
side additionally runs full rigid-body contact physics for
simulation-time validation.

## Example result

For Point A `(0.45, -0.30, 0.35)` m → Point B `(-0.35, 0.35, 0.55)` m with
a spherical obstacle at `(-0.10, -0.20, 0.45)` m (radius 0.08 m):

```
IK success: True / True   (position error < 0.02 mm)
Planning method: rrt+shortcut   (direct path was blocked)
Collision check on final path: PASSED
Trajectory duration: 7.50 s
Peak joint velocity / acceleration: within limits
```

See `outputs/scene_overview.png` for the rendered scene.
