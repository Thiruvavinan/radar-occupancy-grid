"""BEV figure: annotations, raw returns, grid cells and detections together."""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import MultipleLocator

from radar.occupancy_grid import MOVING_SPEED

MOVING_COLOR = "#d1495b"
STATIC_COLOR = "#2a9d8f"
GT_COLOR = "#e9c46a"
EGO_COLOR = "#264653"
RANGE_COLOR = "0.45"

#: Radius of the grid's active window and of the nuScenes evaluation range for
#: cars. Drawn for reference only; nothing here reads the grid config.
GRID_RANGE = 50.0


def _bev(x, y):
    """Ego frame (x forward, y left) -> plot data coordinates.

    The horizontal data axis is ego y itself and the vertical one is ego x.
    "Left is left" comes from inverting the horizontal axis once, in
    `plot_cycle` (`set_xlim(+y_range, -y_range)`), not from negating y here.
    Doing both flips y twice and mirrors the scene left-right.

    This is a presentation convention, not a correction -- the underlying data
    is ISO 8855 throughout and verified as such (`--verify`).
    """
    return np.asarray(y), np.asarray(x)


def _short(name):
    parts = name.split(".")
    return parts[1] if len(parts) > 1 else parts[0]


def _yaw_of_quaternion(q):
    """Yaw (rotation about +z) of a [w, x, y, z] quaternion."""
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _ego_yaw(detection, global_to_ego):
    """A detection's heading in the ego frame.

    Detections carry their rotation in the global frame, which is what the
    submission format needs. Drawn in the ego frame it has to be turned by the
    ego's own yaw, i.e. the yaw of the global -> ego rotation.
    """
    rotation = np.asarray(global_to_ego)[:2, :2]
    return (_yaw_of_quaternion(detection.rotation)
            + float(np.arctan2(rotation[1, 0], rotation[0, 0])))


def _box_corners_ego(x, y, length, width, yaw):
    """(4, 2) footprint corners in the ego frame; length runs along the heading."""
    local = np.array([[+length / 2, +width / 2], [+length / 2, -width / 2],
                      [-length / 2, -width / 2], [-length / 2, +width / 2]])
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def _label(ax, text, x, y, dx=4, dy=4, **kwargs):
    """Text next to an ego-frame point, offset in points and clipped to the axes.

    Offsetting in points rather than metres keeps the label beside its marker
    whatever the plot range is, and is unaffected by the inverted axis.
    """
    sx, sy = _bev(x, y)
    ax.annotate(text, xy=(float(sx), float(sy)), xytext=(dx, dy),
                textcoords="offset points", annotation_clip=True, clip_on=True,
                **kwargs)


def _title(cycle, cells, detections, masked_out):
    moving_count = sum(1 for d in detections if d.is_moving)
    mask_note = f"  |  road mask dropped {masked_out}" if masked_out else ""
    return (f"{cycle.scene_name}  frame {cycle.frame_index:03d}\n"
            f"{cycle.num_points} returns (5 radars, "
            f"{cycle.timestamp_spread_ms:.0f} ms spread)  ->  {len(cells)} cells\n"
            f"->  {len(detections)} detections ({moving_count} moving){mask_note}")


def plot_cycle(cycle, grid, cells, detections, gt_boxes=None, x_range=150.0,
               y_range=50.0, out_path=None, masked_out=0):
    """One keyframe, everything overlaid, in the ego frame (ISO 8855).

    Origin at the ego. Ego x (longitudinal) is vertical, forward up, over
    +/- `x_range`. Ego y (lateral) is horizontal, +`y_range` on the left to
    -`y_range` on the right. Equal aspect, so metres are square.
    """
    fig, ax = plt.subplots(figsize=(7.5, 16))
    ax.set_xlim(y_range, -y_range)           # the one inversion: +y (left) on the left
    ax.set_ylim(-x_range, x_range)           # forward up
    ax.set_aspect("equal")
    ax.set_xlabel("ego y (m)   + left  |  right -")
    ax.set_ylabel("ego x (m)   + forward")

    # Labels every 50 m along x and 10 m along y; grid lines every 10 m in both.
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax.grid(True, which="minor", alpha=0.25, linewidth=0.6)
    ax.tick_params(labelsize=8)

    # Grid / evaluation range, for reference.
    ax.add_patch(Circle((0.0, 0.0), GRID_RANGE, fill=False, edgecolor=RANGE_COLOR,
                        linewidth=0.8, linestyle=(0, (4, 3)), zorder=1))
    ax.annotate("grid / evaluation range", xy=(0.0, GRID_RANGE), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=7, color=RANGE_COLOR, zorder=1)

    if not cells.is_empty:
        ax.scatter(*_bev(cells.centers_ego[:, 0], cells.centers_ego[:, 1]),
                   c="0.78", s=8, marker="s", edgecolors="none", zorder=2)

    for box in gt_boxes or []:
        corners = np.column_stack(_bev(box["corners"][:, 0], box["corners"][:, 1]))
        ax.add_patch(Polygon(corners, closed=True, fill=False,
                             edgecolor=GT_COLOR, linewidth=1.3,
                             linestyle="--", zorder=3))
        cx, cy = box["center"]
        _label(ax, _short(box["name"]), cx, cy, dx=0, dy=5, fontsize=6,
               color="#b08900", ha="center", zorder=3)

    if cycle.num_points:
        moving = cycle.speed >= MOVING_SPEED
        ax.scatter(*_bev(cycle.points_ego[~moving, 0], cycle.points_ego[~moving, 1]),
                   facecolors="none", edgecolors="0.35", s=10, linewidths=0.6,
                   zorder=4)
        ax.scatter(*_bev(cycle.points_ego[moving, 0], cycle.points_ego[moving, 1]),
                   c=MOVING_COLOR, s=12, marker="^", edgecolors="none", zorder=5)

    for detection in detections:
        color = MOVING_COLOR if detection.is_moving else STATIC_COLOR
        x, y = detection.position_ego
        width, length = detection.size[0], detection.size[1]
        corners = _box_corners_ego(x, y, length, width,
                                   _ego_yaw(detection, cycle.global_to_ego))
        ax.add_patch(Polygon(np.column_stack(_bev(corners[:, 0], corners[:, 1])),
                             closed=True, fill=False, edgecolor=color,
                             linewidth=1.4, zorder=6))
        sx, sy = _bev(x, y)
        ax.plot(sx, sy, marker="o", color=color, markersize=3,
                markeredgecolor="white", markeredgewidth=0.5, zorder=8)
        if detection.is_moving:
            vx, vy = detection.velocity_ego
            tip_x, tip_y = _bev(x + vx, y + vy)       # one second of travel
            ax.annotate("", xy=(float(tip_x), float(tip_y)),
                        xytext=(float(sx), float(sy)),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2,
                                        mutation_scale=8, shrinkA=0, shrinkB=0),
                        annotation_clip=True, zorder=7)
            _label(ax, f"{detection.speed:.1f}", x, y, dx=4, dy=4, fontsize=6.5,
                   color=color, fontweight="bold", zorder=9)

    # Ego vehicle: 4.7 m along x (forward), 1.9 m across y, rear axle near origin.
    ax.add_patch(Rectangle((-0.95, -1.4), 1.9, 4.7, facecolor=EGO_COLOR,
                           edgecolor="none", zorder=10))

    ax.legend(handles=[
        plt.Line2D([], [], color="0.35", marker="o", linestyle="none",
                   markerfacecolor="none", markersize=5, label="radar return (static)"),
        plt.Line2D([], [], color=MOVING_COLOR, marker="^", linestyle="none",
                   markersize=5, label="radar return (moving)"),
        plt.Line2D([], [], color="0.78", marker="s", linestyle="none",
                   markersize=6, label="grid cell (filtered)"),
        plt.Line2D([], [], color=GT_COLOR, linewidth=1.3, linestyle="--",
                   label="nuScenes annotation"),
        plt.Line2D([], [], color=STATIC_COLOR, linewidth=1.4, label="detection: static"),
        plt.Line2D([], [], color=MOVING_COLOR, linewidth=1.4,
                   label="detection: moving\n(arrow = 1 s of travel)"),
        plt.Line2D([], [], color=RANGE_COLOR, linewidth=0.8, linestyle=(0, (4, 3)),
                   label=f"grid / evaluation range\n({GRID_RANGE:.0f} m)"),
    ], loc="upper left", bbox_to_anchor=(1.03, 1.0), borderaxespad=0.0,
        fontsize=7.5, framealpha=0.95)

    ax.set_title(_title(cycle, cells, detections, masked_out), fontsize=9, pad=10)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig
