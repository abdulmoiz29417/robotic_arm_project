"""
test_kinematics.py
===================
Unit tests validating forward/inverse kinematics correctness, Jacobian
consistency, collision detection, and trajectory limit compliance.

Run with:
    cd robotic_arm_project/tests && python3 -m pytest test_kinematics.py -v
or simply:
    python3 test_kinematics.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kinematics import (
    forward_kinematics, inverse_kinematics, inverse_kinematics_multi_start,
    jacobian,
)
from robot_config import NUM_JOINTS, HOME_POSITION, JOINT_LIMITS
from collision import Environment, CollisionChecker
from planner import plan_direct, plan_path
from trajectory import build_trajectory


def test_fk_home_position_is_finite():
    fk = forward_kinematics(HOME_POSITION)
    assert np.all(np.isfinite(fk.ee_pose))
    assert fk.joint_positions.shape == (NUM_JOINTS + 1, 3)


def test_fk_ik_roundtrip_random_configs():
    """For random reachable joint configs, IK should recover a config whose
    FK matches the original target position within tolerance."""
    rng = np.random.default_rng(0)
    n_trials = 15
    successes = 0
    for _ in range(n_trials):
        q_true = rng.uniform(JOINT_LIMITS[:, 0] * 0.5, JOINT_LIMITS[:, 1] * 0.5)
        target = forward_kinematics(q_true).ee_pose[:3, 3]
        result = inverse_kinematics_multi_start(target, n_starts=8)
        recovered = forward_kinematics(result.q).ee_pose[:3, 3]
        if np.linalg.norm(recovered - target) < 1e-3:
            successes += 1
    # Not every random target need converge (singularities, joint limits),
    # but the large majority should.
    assert successes >= n_trials * 0.8, f"Only {successes}/{n_trials} converged"


def test_jacobian_matches_finite_difference():
    q = np.array([0.3, -0.6, 0.9, -0.4, 0.5, 0.1])
    J = jacobian(q)
    eps = 1e-6
    J_numeric = np.zeros((3, NUM_JOINTS))
    for i in range(NUM_JOINTS):
        dq = np.zeros(NUM_JOINTS)
        dq[i] = eps
        p_plus = forward_kinematics(q + dq).ee_pose[:3, 3]
        p_minus = forward_kinematics(q - dq).ee_pose[:3, 3]
        J_numeric[:, i] = (p_plus - p_minus) / (2 * eps)
    assert np.allclose(J[:3, :], J_numeric, atol=1e-4)


def test_direct_path_when_unobstructed():
    from robot_config import READY_POSE
    env = Environment()
    checker = CollisionChecker(env)
    # READY_POSE keeps the arm well clear of the ground plane, isolating
    # this test to "does the direct interpolation succeed with zero
    # obstacles" rather than incidentally testing ground clearance.
    q_start = READY_POSE
    q_goal = READY_POSE + np.array([0.5, -0.3, 0.2, 0.1, 0.1, 0.0])
    result = plan_direct(q_start, q_goal, checker)
    assert result.success
    assert result.method == "direct"


def test_planner_avoids_obstacle():
    from kinematics import inverse_kinematics_multi_start
    point_a = np.array([0.45, -0.30, 0.35])
    point_b = np.array([-0.35, 0.35, 0.55])
    ik_a = inverse_kinematics_multi_start(point_a)
    ik_b = inverse_kinematics_multi_start(point_b)

    env = Environment(ground_z=0.0, safety_margin=0.015)
    env.add_sphere(center=[-0.10, -0.20, 0.45], radius=0.08)
    checker = CollisionChecker(env)

    result = plan_path(ik_a.q, ik_b.q, checker)
    assert result.success
    assert checker.path_is_collision_free(result.path)


def test_trajectory_respects_limits():
    q_start = np.zeros(NUM_JOINTS)
    q_goal = np.array([0.8, -0.5, 0.6, 0.3, -0.4, 0.2])
    waypoints = np.linspace(q_start, q_goal, 5)
    traj = build_trajectory(waypoints)
    report = traj.check_limits()
    assert report["within_limits"]


def test_collision_checker_detects_ground_penetration():
    env = Environment(ground_z=0.0, safety_margin=0.01)
    checker = CollisionChecker(env)
    # A configuration that drives the elbow below the ground plane
    q_bad = np.array([0.0, 1.5, 1.5, 0.0, 0.0, 0.0])
    fk = forward_kinematics(q_bad)
    if np.any(fk.joint_positions[1:, 2] < 0):
        assert checker.is_colliding(q_bad)


if __name__ == "__main__":
    tests = [
        test_fk_home_position_is_finite,
        test_fk_ik_roundtrip_random_configs,
        test_jacobian_matches_finite_difference,
        test_direct_path_when_unobstructed,
        test_planner_avoids_obstacle,
        test_trajectory_respects_limits,
        test_collision_checker_detects_ground_penetration,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__} -> {e}")
        except Exception as e:
            print(f"ERROR: {t.__name__} -> {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
