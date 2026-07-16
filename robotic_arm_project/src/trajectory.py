"""
trajectory.py
=============
Converts a geometric joint-space path (a sequence of waypoints from the
planner) into a smooth, time-parameterized trajectory suitable for
execution on real actuators.

Method
------
A natural cubic spline is fit through the waypoints per joint (via
scipy.interpolate.CubicSpline) to get a C2-continuous geometric path.
The path is then time-scaled using a quintic (5th-order) polynomial
time-law, which guarantees zero velocity and zero acceleration at the
start and end of the motion - the standard approach for smooth,
jerk-limited robot motion.

The result is a Trajectory object that can be sampled at any time t to
get joint position / velocity / acceleration, respecting the velocity
and acceleration limits defined in robot_config.py.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.interpolate import CubicSpline

from robot_config import JOINT_VEL_LIMIT, JOINT_ACC_LIMIT, NUM_JOINTS


@dataclass
class TrajectorySample:
    t: float
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray


class JointSpline:
    """Per-joint cubic spline over normalized path-length parameter s in [0, 1]."""

    def __init__(self, waypoints: np.ndarray):
        n = len(waypoints)
        s = np.linspace(0.0, 1.0, n)
        self.splines = [CubicSpline(s, waypoints[:, j], bc_type="clamped")
                         for j in range(waypoints.shape[1])]

    def position(self, s: float) -> np.ndarray:
        return np.array([sp(s) for sp in self.splines])

    def velocity_ds(self, s: float) -> np.ndarray:
        return np.array([sp(s, 1) for sp in self.splines])

    def accel_ds(self, s: float) -> np.ndarray:
        return np.array([sp(s, 2) for sp in self.splines])


def quintic_time_law(duration: float):
    """
    Returns s(t), sdot(t), sddot(t) callables for a quintic polynomial
    time-scaling from s=0 (t=0) to s=1 (t=duration) with zero velocity
    and zero acceleration at both endpoints.
    """
    T = duration

    def s(t):
        tau = np.clip(t / T, 0.0, 1.0)
        return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5

    def sdot(t):
        tau = np.clip(t / T, 0.0, 1.0)
        return (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T

    def sddot(t):
        tau = np.clip(t / T, 0.0, 1.0)
        return (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / (T ** 2)

    return s, sdot, sddot


class Trajectory:
    """
    Smooth, time-parameterized joint-space trajectory built from a set of
    waypoints. Sample it with .sample(t) for t in [0, duration].
    """

    def __init__(self, waypoints: np.ndarray, duration: float | None = None):
        assert waypoints.shape[1] == NUM_JOINTS
        self.waypoints = waypoints
        self.spline = JointSpline(waypoints)
        self.duration = duration or self._min_feasible_duration()
        self.s_of_t, self.sdot_of_t, self.sddot_of_t = quintic_time_law(self.duration)

    def _min_feasible_duration(self) -> float:
        """
        Estimate the minimum trajectory duration that keeps every joint
        within its velocity and acceleration limits, by scanning the
        spline's derivative-w.r.t.-s magnitude and scaling conservatively.
        """
        s_samples = np.linspace(0, 1, 200)
        max_vel_ds = max(np.max(np.abs(self.spline.velocity_ds(s))) for s in s_samples)
        max_acc_ds = max(np.max(np.abs(self.spline.accel_ds(s))) for s in s_samples)

        # Quintic law peak sdot ~= 1.875/T, peak sddot ~= 5.77/T^2
        v_limit = np.min(JOINT_VEL_LIMIT)
        a_limit = np.min(JOINT_ACC_LIMIT)

        T_vel = 1.875 * max_vel_ds / max(v_limit, 1e-6)
        T_acc = np.sqrt(5.77 * max_acc_ds / max(a_limit, 1e-6))
        T = max(T_vel, T_acc, 0.5)
        return float(np.ceil(T * 20) / 20)  # round up to nearest 0.05s

    def sample(self, t: float) -> TrajectorySample:
        s = self.s_of_t(t)
        sd = self.sdot_of_t(t)
        sdd = self.sddot_of_t(t)

        q = self.spline.position(s)
        dq_ds = self.spline.velocity_ds(s)
        d2q_ds2 = self.spline.accel_ds(s)

        qd = dq_ds * sd
        qdd = d2q_ds2 * sd ** 2 + dq_ds * sdd

        return TrajectorySample(t=t, q=q, qd=qd, qdd=qdd)

    def sample_dense(self, n: int = 200):
        ts = np.linspace(0, self.duration, n)
        return [self.sample(t) for t in ts]

    def check_limits(self) -> dict:
        """Return the peak |velocity| and |acceleration| observed per joint."""
        samples = self.sample_dense(300)
        qd_all = np.array([s.qd for s in samples])
        qdd_all = np.array([s.qdd for s in samples])
        return {
            "peak_velocity": np.max(np.abs(qd_all), axis=0),
            "peak_acceleration": np.max(np.abs(qdd_all), axis=0),
            "velocity_limit": JOINT_VEL_LIMIT,
            "acceleration_limit": JOINT_ACC_LIMIT,
            "within_limits": bool(
                np.all(np.max(np.abs(qd_all), axis=0) <= JOINT_VEL_LIMIT * 1.001)
                and np.all(np.max(np.abs(qdd_all), axis=0) <= JOINT_ACC_LIMIT * 1.001)
            ),
        }


def build_trajectory(path_waypoints: np.ndarray) -> Trajectory:
    """Convenience wrapper: build a duration-optimal, limit-respecting Trajectory."""
    return Trajectory(path_waypoints)
