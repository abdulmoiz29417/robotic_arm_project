"""
kinematics.py
=============
Forward and Inverse Kinematics for a 6-axis serial manipulator using the
Denavit-Hartenberg (DH) convention.

Forward Kinematics (FK)
------------------------
Given joint angles q = [q1..q6], compute the homogeneous transform of every
link and the final end-effector pose (position + orientation).

Inverse Kinematics (IK)
------------------------
Given a target end-effector pose, compute the joint angles that achieve it.
A numerical Damped Least-Squares (DLS) / Levenberg-Marquardt scheme is used,
driven by the manipulator Jacobian. This is robust to the kinematic
redundancy/singularity issues that closed-form solutions struggle with, and
generalizes to any DH configuration defined in robot_config.py.

All angles are in radians, all lengths in meters.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from robot_config import DH_PARAMS, NUM_JOINTS, JOINT_LIMITS


# ---------------------------------------------------------------------------
# Basic DH transform
# ---------------------------------------------------------------------------
def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Return the 4x4 homogeneous transform for one DH row."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,        sa,       ca,      d],
        [0,         0,        0,      1],
    ])


@dataclass
class FKResult:
    joint_transforms: list          # list of 4x4 np arrays, base -> each joint
    ee_pose: np.ndarray             # 4x4 homogeneous transform of end effector
    joint_positions: np.ndarray     # (N+1, 3) xyz of base + each joint origin


def forward_kinematics(q: np.ndarray) -> FKResult:
    """
    Compute forward kinematics for joint vector q (len == NUM_JOINTS).
    Returns every intermediate transform (needed for the Jacobian and for
    collision checking) plus the final end-effector pose.
    """
    q = np.asarray(q, dtype=float)
    assert q.shape[0] == NUM_JOINTS, f"Expected {NUM_JOINTS} joint angles"

    T = np.eye(4)
    transforms = [T.copy()]
    positions = [T[:3, 3].copy()]

    for i, (a, alpha, d, theta_off) in enumerate(DH_PARAMS):
        Ti = dh_transform(a, alpha, d, q[i] + theta_off)
        T = T @ Ti
        transforms.append(T.copy())
        positions.append(T[:3, 3].copy())

    return FKResult(
        joint_transforms=transforms,
        ee_pose=T,
        joint_positions=np.array(positions),
    )


def ee_position(q: np.ndarray) -> np.ndarray:
    """Convenience: just the XYZ position of the end effector."""
    return forward_kinematics(q).ee_pose[:3, 3]


# ---------------------------------------------------------------------------
# Geometric Jacobian (linear + angular velocity mapping)
# ---------------------------------------------------------------------------
def jacobian(q: np.ndarray) -> np.ndarray:
    """
    Compute the 6xN geometric Jacobian at configuration q.
    Rows 0-2: linear velocity component per joint.
    Rows 3-5: angular velocity component per joint.
    """
    fk = forward_kinematics(q)
    o_n = fk.ee_pose[:3, 3]

    J = np.zeros((6, NUM_JOINTS))
    for i in range(NUM_JOINTS):
        T_i = fk.joint_transforms[i]        # transform up to joint i (revolute axis frame)
        z_i = T_i[:3, 2]                    # joint i rotation axis (z of frame i-1)
        o_i = T_i[:3, 3]
        J[:3, i] = np.cross(z_i, (o_n - o_i))
        J[3:, i] = z_i
    return J


# ---------------------------------------------------------------------------
# Orientation error helper (rotation matrix -> axis-angle error vector)
# ---------------------------------------------------------------------------
def _orientation_error(R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    R_err = R_target @ R_current.T
    # Axis-angle (small-angle) approximation via the skew-symmetric part
    angle = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-8:
        return np.zeros(3)
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) / (2.0 * np.sin(angle))
    return axis * angle


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int
    position_error: float
    orientation_error: float


def inverse_kinematics(
    target_position: np.ndarray,
    target_orientation: np.ndarray | None = None,
    q_seed: np.ndarray | None = None,
    max_iters: int = 200,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
    damping: float = 0.02,
) -> IKResult:
    """
    Numerical IK using Damped Least-Squares (Levenberg-Marquardt style).

    target_position    : (3,) desired XYZ of end effector
    target_orientation : (3,3) desired rotation matrix, or None to solve
                          position-only (wrist orientation free)
    q_seed              : initial guess for joint angles (defaults to
                          robot_config.READY_POSE for good conditioning)
    """
    from robot_config import READY_POSE

    q = np.array(READY_POSE if q_seed is None else q_seed, dtype=float)
    target_position = np.asarray(target_position, dtype=float)
    position_only = target_orientation is None

    for it in range(max_iters):
        fk = forward_kinematics(q)
        pos_err = target_position - fk.ee_pose[:3, 3]

        if position_only:
            err = pos_err
            J = jacobian(q)[:3, :]
        else:
            rot_err = _orientation_error(fk.ee_pose[:3, :3], target_orientation)
            err = np.concatenate([pos_err, rot_err])
            J = jacobian(q)

        pos_error_norm = np.linalg.norm(pos_err)
        rot_error_norm = (
            0.0 if position_only else np.linalg.norm(err[3:])
        )

        if pos_error_norm < pos_tol and rot_error_norm < rot_tol:
            return IKResult(q=_wrap_and_clip(q), success=True, iterations=it,
                             position_error=pos_error_norm,
                             orientation_error=rot_error_norm)

        # Damped least squares update: dq = J^T (J J^T + lambda^2 I)^-1 * err
        JJt = J @ J.T
        lam2 = damping ** 2
        dq = J.T @ np.linalg.solve(JJt + lam2 * np.eye(JJt.shape[0]), err)

        # step-size limiting for numerical stability
        step_norm = np.linalg.norm(dq)
        max_step = 0.3
        if step_norm > max_step:
            dq *= max_step / step_norm

        q = q + dq
        q = _clip_to_limits(q)

    fk = forward_kinematics(q)
    pos_error_norm = np.linalg.norm(target_position - fk.ee_pose[:3, 3])
    return IKResult(q=_wrap_and_clip(q), success=False, iterations=max_iters,
                     position_error=pos_error_norm, orientation_error=-1.0)


def _clip_to_limits(q: np.ndarray) -> np.ndarray:
    return np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


def _wrap_and_clip(q: np.ndarray) -> np.ndarray:
    q = np.array([np.arctan2(np.sin(a), np.cos(a)) for a in q])
    return _clip_to_limits(q)


def inverse_kinematics_multi_start(
    target_position: np.ndarray,
    target_orientation: np.ndarray | None = None,
    n_starts: int = 12,
    seed: int = 42,
) -> IKResult:
    """
    Run DLS-IK from multiple random seeds and return the best converged
    solution. Improves robustness against local minima / singularities
    compared to a single seed.
    """
    rng = np.random.default_rng(seed)
    best: IKResult | None = None

    seeds = [None]  # first try the default READY_POSE seed
    for _ in range(n_starts - 1):
        rand_q = rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        seeds.append(rand_q)

    for s in seeds:
        result = inverse_kinematics(target_position, target_orientation, q_seed=s)
        if result.success:
            return result
        if best is None or result.position_error < best.position_error:
            best = result

    return best
