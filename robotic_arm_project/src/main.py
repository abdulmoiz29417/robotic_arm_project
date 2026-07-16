"""
main.py
=======
End-to-end demo: move the 6-axis arm's end effector from Point A to
Point B, avoiding an obstacle placed in the workspace, and produce:

  1. Console report of IK solutions, planning method, and trajectory limits.
  2. A static 3D scene image (start pose, goal pose, obstacle, EE path).
  3. An animated GIF of the arm executing the smooth trajectory.

Run:
    python3 main.py
"""

import os
import numpy as np

from kinematics import inverse_kinematics_multi_start, forward_kinematics
from collision import Environment, CollisionChecker
from planner import plan_path
from trajectory import build_trajectory
from visualize import plot_static_scene, animate_trajectory
from robot_config import READY_POSE

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Define Point A and Point B (Cartesian XYZ targets, meters)
    # ------------------------------------------------------------------
    point_a = np.array([0.45, -0.30, 0.35])
    point_b = np.array([-0.35, 0.35, 0.55])

    # ------------------------------------------------------------------
    # 2. Environment: obstacle roughly between A and B
    # ------------------------------------------------------------------
    env = Environment(ground_z=0.0, safety_margin=0.015)
    env.add_sphere(center=[-0.10, -0.20, 0.45], radius=0.08)

    checker = CollisionChecker(env)

    # ------------------------------------------------------------------
    # 3. Inverse Kinematics for both target points
    # ------------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Inverse Kinematics")
    print("=" * 70)

    ik_a = inverse_kinematics_multi_start(point_a)
    ik_b = inverse_kinematics_multi_start(point_b)

    print(f"Point A target : {point_a}")
    print(f"  IK success   : {ik_a.success}  (pos error = {ik_a.position_error:.6f} m)")
    print(f"  Joint angles : {np.round(np.rad2deg(ik_a.q), 2)} deg")

    print(f"Point B target : {point_b}")
    print(f"  IK success   : {ik_b.success}  (pos error = {ik_b.position_error:.6f} m)")
    print(f"  Joint angles : {np.round(np.rad2deg(ik_b.q), 2)} deg")

    if not (ik_a.success and ik_b.success):
        print("\n[WARNING] One or more IK solutions did not fully converge; "
              "continuing with the best available solution.")

    # Sanity-check FK(IK(target)) ~= target
    fk_check_a = forward_kinematics(ik_a.q).ee_pose[:3, 3]
    fk_check_b = forward_kinematics(ik_b.q).ee_pose[:3, 3]
    print(f"\nFK verification A: {np.round(fk_check_a, 4)} (target {point_a})")
    print(f"FK verification B: {np.round(fk_check_b, 4)} (target {point_b})")

    # ------------------------------------------------------------------
    # 4. Collision-free path planning (joint space)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Collision-Free Path Planning")
    print("=" * 70)

    plan = plan_path(ik_a.q, ik_b.q, checker)
    print(f"Planning method used : {plan.method}")
    print(f"Planning success      : {plan.success}")
    if plan.method != "direct":
        print(f"RRT nodes explored    : {plan.nodes_explored}")
        print(f"Waypoints after smoothing: {len(plan.path)}")

    if not plan.success:
        print("[ERROR] No collision-free path found. Exiting.")
        return

    assert checker.path_is_collision_free(plan.path), "Sanity check failed!"
    print("Collision check on final path: PASSED (no collisions)")

    # ------------------------------------------------------------------
    # 5. Smooth trajectory generation (quintic time-scaling + spline)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Smooth Trajectory Generation")
    print("=" * 70)

    trajectory = build_trajectory(plan.path)
    limits_report = trajectory.check_limits()

    print(f"Trajectory duration        : {trajectory.duration:.2f} s")
    print(f"Peak joint velocity (deg/s): "
          f"{np.round(np.rad2deg(limits_report['peak_velocity']), 1)}")
    print(f"Peak joint accel (deg/s^2) : "
          f"{np.round(np.rad2deg(limits_report['peak_acceleration']), 1)}")
    print(f"Within actuator limits      : {limits_report['within_limits']}")

    # ------------------------------------------------------------------
    # 6. Visualization
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: Visualization")
    print("=" * 70)

    static_path = os.path.join(OUTPUT_DIR, "scene_overview.png")
    plot_static_scene(ik_a.q, ik_b.q, env, path=plan.path, save_path=static_path)
    print(f"Static scene saved to : {static_path}")

    anim_path = os.path.join(OUTPUT_DIR, "trajectory_animation.gif")
    animate_trajectory(trajectory, env, n_frames=60, save_path=anim_path)
    print(f"Animation saved to    : {anim_path}")

    print("\nDone. See the outputs/ directory for rendered visuals.")


if __name__ == "__main__":
    main()
