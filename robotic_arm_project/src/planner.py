"""
planner.py
==========
Collision-free path planning in joint space.

Strategy
--------
1. Try the direct route first: linear interpolation between start and goal
   joint configurations. If that is already collision-free (common case,
   no obstacles in the way), we skip straight to trajectory smoothing -
   this keeps motion efficient instead of always taking a detour.
2. If the direct route collides, fall back to RRT (Rapidly-exploring
   Random Tree) to find *some* collision-free path through joint space.
3. Post-process the RRT path with shortcutting (random shortcut
   smoothing) to remove unnecessary detours before handing off to the
   quintic-time-scaling trajectory generator.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional, List

from robot_config import JOINT_LIMITS, NUM_JOINTS
from collision import CollisionChecker


@dataclass
class PlanResult:
    path: Optional[np.ndarray]      # (M, N) waypoints in joint space, or None
    success: bool
    method: str                     # "direct" or "rrt"
    nodes_explored: int = 0


def _random_config(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


def _steer(q_from: np.ndarray, q_to: np.ndarray, step_size: float) -> np.ndarray:
    delta = q_to - q_from
    dist = np.linalg.norm(delta)
    if dist <= step_size:
        return q_to
    return q_from + delta / dist * step_size


def plan_direct(q_start, q_goal, checker: CollisionChecker, n_waypoints=40) -> PlanResult:
    path = np.linspace(q_start, q_goal, n_waypoints)
    if checker.path_is_collision_free(path):
        return PlanResult(path=path, success=True, method="direct")
    return PlanResult(path=None, success=False, method="direct")


def plan_rrt(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    checker: CollisionChecker,
    max_iters: int = 3000,
    step_size: float = 0.25,
    goal_bias: float = 0.1,
    goal_tol: float = 0.15,
    seed: int = 7,
) -> PlanResult:
    """
    Basic RRT planner operating directly in 6-D joint space. Returns a
    (possibly jagged) collision-free path from q_start to q_goal.
    """
    rng = np.random.default_rng(seed)

    nodes: List[np.ndarray] = [np.array(q_start, dtype=float)]
    parents: List[int] = [-1]

    if checker.is_colliding(q_start):
        return PlanResult(path=None, success=False, method="rrt", nodes_explored=0)

    for it in range(max_iters):
        if rng.random() < goal_bias:
            q_rand = q_goal
        else:
            q_rand = _random_config(rng)

        # nearest node
        dists = [np.linalg.norm(q_rand - n) for n in nodes]
        nearest_idx = int(np.argmin(dists))
        q_near = nodes[nearest_idx]

        q_new = _steer(q_near, q_rand, step_size)

        # check the local motion (near -> new) is collision free
        local_path = np.linspace(q_near, q_new, 5)
        if not checker.path_is_collision_free(local_path, samples_between=2):
            continue

        nodes.append(q_new)
        parents.append(nearest_idx)

        if np.linalg.norm(q_new - q_goal) < goal_tol:
            # attempt direct connection to goal
            final_path = np.linspace(q_new, q_goal, 5)
            if checker.path_is_collision_free(final_path, samples_between=2):
                nodes.append(q_goal)
                parents.append(len(nodes) - 2)

                # backtrack to build the path
                path_idx = len(nodes) - 1
                indices = []
                while path_idx != -1:
                    indices.append(path_idx)
                    path_idx = parents[path_idx]
                indices.reverse()
                path = np.array([nodes[i] for i in indices])
                return PlanResult(path=path, success=True, method="rrt",
                                   nodes_explored=len(nodes))

    return PlanResult(path=None, success=False, method="rrt", nodes_explored=len(nodes))


def shortcut_smooth(
    path: np.ndarray,
    checker: CollisionChecker,
    iterations: int = 150,
    seed: int = 3,
) -> np.ndarray:
    """
    Randomized shortcutting: repeatedly pick two waypoints on the path and,
    if the direct segment between them is collision-free, replace the
    intermediate detour with the straight segment. Produces much shorter,
    smoother paths than raw RRT output.
    """
    rng = np.random.default_rng(seed)
    path = list(path)

    for _ in range(iterations):
        if len(path) <= 2:
            break
        i, j = sorted(rng.integers(0, len(path), size=2))
        if j - i < 2:
            continue
        candidate = np.linspace(path[i], path[j], 10)
        if checker.path_is_collision_free(candidate, samples_between=2):
            path = path[: i + 1] + path[j:]

    return np.array(path)


def plan_path(q_start, q_goal, checker: CollisionChecker) -> PlanResult:
    """
    High-level entry point: try the direct path first, fall back to RRT +
    shortcut smoothing if the direct path is blocked.
    """
    direct = plan_direct(q_start, q_goal, checker)
    if direct.success:
        return direct

    rrt_result = plan_rrt(q_start, q_goal, checker)
    if not rrt_result.success:
        return rrt_result

    smoothed = shortcut_smooth(rrt_result.path, checker)
    return PlanResult(path=smoothed, success=True, method="rrt+shortcut",
                       nodes_explored=rrt_result.nodes_explored)
