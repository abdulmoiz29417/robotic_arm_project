"""
collision.py
============
Lightweight collision checking for the manipulator against environment
obstacles. Each robot link is approximated as a capsule (a line segment
between two consecutive joint origins, thickened by a radius). Obstacles
are approximated as spheres or axis-aligned boxes, which is sufficient
fidelity for path-planning-level collision checks (as opposed to
high-fidelity physics, which is delegated to Gazebo in the ROS pipeline).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List

from robot_config import LINK_COLLISION_RADIUS
from kinematics import forward_kinematics


# ---------------------------------------------------------------------------
# Obstacles
# ---------------------------------------------------------------------------
@dataclass
class SphereObstacle:
    center: np.ndarray
    radius: float

    def distance_to_segment(self, p0: np.ndarray, p1: np.ndarray) -> float:
        """Shortest distance between this sphere's surface and a segment."""
        d = _point_segment_distance(self.center, p0, p1)
        return d - self.radius


@dataclass
class BoxObstacle:
    center: np.ndarray
    half_extents: np.ndarray  # (hx, hy, hz)

    def distance_to_segment(self, p0: np.ndarray, p1: np.ndarray) -> float:
        # Sample the segment finely and take the min signed distance to the
        # box. Simple and robust for planning-resolution collision checks.
        n_samples = 12
        ts = np.linspace(0.0, 1.0, n_samples)
        min_d = np.inf
        for t in ts:
            p = p0 + t * (p1 - p0)
            d = _point_box_distance(p, self.center, self.half_extents)
            min_d = min(min_d, d)
        return min_d


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    ab_len2 = np.dot(ab, ab)
    if ab_len2 < 1e-12:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / ab_len2, 0.0, 1.0)
    closest = a + t * ab
    return np.linalg.norm(p - closest)


def _point_box_distance(p: np.ndarray, center: np.ndarray, half_extents: np.ndarray) -> float:
    local = p - center
    outside = np.maximum(np.abs(local) - half_extents, 0.0)
    if np.all(np.abs(local) <= half_extents):
        # point is inside the box -> negative distance = penetration depth
        return -np.min(half_extents - np.abs(local))
    return np.linalg.norm(outside)


Obstacle = "SphereObstacle | BoxObstacle"


@dataclass
class Environment:
    obstacles: List = field(default_factory=list)
    ground_z: float = 0.0          # simple ground-plane collision
    safety_margin: float = 0.02    # extra clearance (m) required beyond geometry

    def add_sphere(self, center, radius):
        self.obstacles.append(SphereObstacle(np.asarray(center, dtype=float), radius))

    def add_box(self, center, half_extents):
        self.obstacles.append(BoxObstacle(np.asarray(center, dtype=float), np.asarray(half_extents, dtype=float)))


class CollisionChecker:
    """
    Checks a robot configuration q against the Environment's obstacles and
    the ground plane, using capsule (segment + radius) approximations of
    each link.
    """

    def __init__(self, environment: Environment):
        self.env = environment

    def is_colliding(self, q: np.ndarray) -> bool:
        return self.min_clearance(q) < self.env.safety_margin

    def min_clearance(self, q: np.ndarray) -> float:
        """
        Return the minimum clearance (m) between the robot and any obstacle
        or the ground plane at configuration q. Negative => penetration.
        """
        fk = forward_kinematics(q)
        pts = fk.joint_positions
        min_clear = np.inf

        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            radius = LINK_COLLISION_RADIUS[min(i, len(LINK_COLLISION_RADIUS) - 1)]

            # Ground plane clearance (skip the fixed base riser, segment 0 -
            # it is bolted to the mounting plate at the ground by design,
            # so it is not a free-moving link that can "collide" with it).
            if i > 0:
                ground_clear = min(p0[2], p1[2]) - self.env.ground_z - radius
                min_clear = min(min_clear, ground_clear)

            for obs in self.env.obstacles:
                d = obs.distance_to_segment(p0, p1) - radius
                min_clear = min(min_clear, d)

        return min_clear

    def path_is_collision_free(self, q_path: np.ndarray, samples_between: int = 5) -> bool:
        """
        Check an entire joint-space path (array of waypoints, shape (M, N))
        for collisions, including densely-sampled points *between*
        waypoints so fast link motion can't "tunnel" through obstacles.
        """
        for i in range(len(q_path) - 1):
            for t in np.linspace(0.0, 1.0, samples_between + 2):
                q_interp = q_path[i] * (1 - t) + q_path[i + 1] * t
                if self.is_colliding(q_interp):
                    return False
        return True
