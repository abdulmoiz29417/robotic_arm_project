"""
visualize.py
============
Matplotlib-based 3D visualization of the manipulator, its planned path,
and environment obstacles. This provides an RViz-equivalent view for
offline analysis / grading of the simulation when a full ROS + RViz
desktop session isn't available; the same trajectory data is also
published as real RViz/Gazebo-compatible messages by the ROS nodes in
ros/scripts/.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)

from kinematics import forward_kinematics
from collision import Environment, SphereObstacle, BoxObstacle


def _draw_sphere(ax, center, radius, color="red", alpha=0.25):
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)


def _draw_box(ax, center, half_extents, color="orange", alpha=0.25):
    cx, cy, cz = center
    hx, hy, hz = half_extents
    xs = [cx - hx, cx + hx]
    ys = [cy - hy, cy + hy]
    zs = [cz - hz, cz + hz]
    for s, e in [
        ((xs[0], ys[0], zs[0]), (xs[1], ys[0], zs[0])),
        ((xs[0], ys[1], zs[0]), (xs[1], ys[1], zs[0])),
        ((xs[0], ys[0], zs[1]), (xs[1], ys[0], zs[1])),
        ((xs[0], ys[1], zs[1]), (xs[1], ys[1], zs[1])),
        ((xs[0], ys[0], zs[0]), (xs[0], ys[1], zs[0])),
        ((xs[1], ys[0], zs[0]), (xs[1], ys[1], zs[0])),
        ((xs[0], ys[0], zs[1]), (xs[0], ys[1], zs[1])),
        ((xs[1], ys[0], zs[1]), (xs[1], ys[1], zs[1])),
        ((xs[0], ys[0], zs[0]), (xs[0], ys[0], zs[1])),
        ((xs[1], ys[0], zs[0]), (xs[1], ys[0], zs[1])),
        ((xs[0], ys[1], zs[0]), (xs[0], ys[1], zs[1])),
        ((xs[1], ys[1], zs[0]), (xs[1], ys[1], zs[1])),
    ]:
        seg = np.array([s, e])
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, alpha=0.6)


def draw_environment(ax, env: Environment):
    for obs in env.obstacles:
        if isinstance(obs, SphereObstacle):
            _draw_sphere(ax, obs.center, obs.radius)
        elif isinstance(obs, BoxObstacle):
            _draw_box(ax, obs.center, obs.half_extents)
    # ground plane
    xx, yy = np.meshgrid(np.linspace(-0.8, 0.8, 2), np.linspace(-0.8, 0.8, 2))
    zz = np.full_like(xx, env.ground_z)
    ax.plot_surface(xx, yy, zz, color="gray", alpha=0.15)


def draw_arm(ax, q, color="royalblue", linewidth=4, label=None):
    fk = forward_kinematics(q)
    pts = fk.joint_positions
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color=color,
            linewidth=linewidth, markersize=5, label=label)
    ax.scatter(*pts[-1], color="green", s=60, marker="*")  # end effector


def plot_static_scene(q_start, q_goal, env: Environment, path=None,
                       title="Robotic Arm - Path Planning", save_path=None):
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    draw_environment(ax, env)
    draw_arm(ax, q_start, color="royalblue", label="Start (Point A)")
    draw_arm(ax, q_goal, color="crimson", label="Goal (Point B)")

    if path is not None:
        ee_pts = np.array([forward_kinematics(q).ee_pose[:3, 3] for q in path])
        ax.plot(ee_pts[:, 0], ee_pts[:, 1], ee_pts[:, 2], "--",
                color="darkgreen", linewidth=2, label="End-effector trajectory")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.set_box_aspect([1, 1, 1])
    _set_equal_bounds(ax)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def _set_equal_bounds(ax, limit=0.9):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(0, limit * 1.4)


def animate_trajectory(trajectory, env: Environment, n_frames=60, save_path=None):
    """
    Render a GIF/MP4 of the arm executing the planned trajectory. Requires
    pillow (for GIF) - falls back gracefully if unavailable.
    """
    import matplotlib.animation as animation

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    ts = np.linspace(0, trajectory.duration, n_frames)
    ee_history = []

    def update(frame_idx):
        ax.cla()
        draw_environment(ax, env)
        sample = trajectory.sample(ts[frame_idx])
        draw_arm(ax, sample.q, color="royalblue")
        ee_history.append(forward_kinematics(sample.q).ee_pose[:3, 3])
        hist = np.array(ee_history)
        ax.plot(hist[:, 0], hist[:, 1], hist[:, 2], "--", color="darkgreen", linewidth=1.5)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.set_title(f"t = {ts[frame_idx]:.2f}s / {trajectory.duration:.2f}s")
        ax.set_box_aspect([1, 1, 1])
        _set_equal_bounds(ax)
        return ax,

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=60, blit=False)

    if save_path:
        try:
            anim.save(save_path, writer="pillow", fps=15)
        except Exception as e:
            print(f"[visualize] Could not save animation ({e}); "
                  f"showing final frame only.")
    return anim
