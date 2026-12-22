"""BEV orientation checks: left is left, and boxes keep their real heading.

Runs under pytest, or standalone:  python tests/test_bev_plot.py
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from radar.occupancy_grid import _empty_snapshot  # noqa: E402
from viz.bev_plot import MOVING_COLOR, STATIC_COLOR, plot_cycle  # noqa: E402


def _cycle(points_ego=np.zeros((0, 3)), global_to_ego=np.eye(4)):
    points_ego = np.asarray(points_ego, dtype=float).reshape(-1, 3)
    return SimpleNamespace(
        num_points=points_ego.shape[0], points_ego=points_ego,
        speed=np.zeros(points_ego.shape[0]), global_to_ego=global_to_ego,
        scene_name="test", frame_index=0, timestamp_spread_ms=0.0)


def _detection(x, y, yaw_global=0.0, velocity_ego=(0.0, 0.0), size=(2.0, 5.0)):
    speed = float(np.hypot(*velocity_ego))
    return SimpleNamespace(
        position_ego=(x, y), size=[size[0], size[1], 1.5],
        rotation=[np.cos(yaw_global / 2), 0.0, 0.0, np.sin(yaw_global / 2)],
        velocity_ego=velocity_ego, speed=speed, is_moving=speed > 0.5)


def _yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def _render(cycle, detections=()):
    fig = plot_cycle(cycle, grid=None, cells=_empty_snapshot(),
                     detections=list(detections))
    fig.canvas.draw()
    ax = fig.axes[0]
    return fig, ax, (ax.bbox.x0 + ax.bbox.x1) / 2


def _display(ax, xy):
    return ax.transData.transform(np.asarray(xy, dtype=float).reshape(-1, 2))


def _detection_polygon(ax, color):
    return next(p for p in ax.patches
                if isinstance(p, Polygon) and np.allclose(p.get_edgecolor(), to_rgba(color)))


def test_point_on_the_left_is_drawn_left_of_centre():
    """ISO 8855: +y is left. A return at y = +10 m must land left of centre."""
    fig, ax, centre = _render(_cycle([[20.0, +10.0, 0.0], [20.0, -10.0, 0.0]]))
    offsets = next(c.get_offsets() for c in ax.collections if len(c.get_offsets()))
    left, right = _display(ax, offsets)[:, 0]
    plt.close(fig)
    assert left < centre, "y = +10 m (left) was drawn right of centre: mirrored"
    assert right > centre, "y = -10 m (right) was drawn left of centre: mirrored"


def test_detection_box_and_arrow_follow_the_same_mirror():
    """A box at y = +10 moving further left: box left of centre, arrow pointing left."""
    detection = _detection(20.0, +10.0, yaw_global=np.pi / 2, velocity_ego=(0.0, 5.0))
    fig, ax, centre = _render(_cycle(), [detection])
    box = _display(ax, _detection_polygon(ax, MOVING_COLOR).get_xy())
    arrow = next(t for t in ax.texts if getattr(t, "arrow_patch", None) is not None)
    tip, tail = _display(ax, [arrow.xy, arrow.xyann])
    plt.close(fig)
    assert box[:, 0].mean() < centre, "detection at y = +10 m drawn right of centre"
    assert tip[0] < tail[0], "velocity toward +y (left) drawn pointing right"


def test_box_heading_is_converted_from_global_to_ego():
    """Long side follows the ego-frame heading, not the global one or the axes."""
    def extent(global_to_ego, yaw_global):
        fig, ax, _ = _render(_cycle(global_to_ego=global_to_ego),
                             [_detection(20.0, 0.0, yaw_global=yaw_global)])
        box = _display(ax, _detection_polygon(ax, STATIC_COLOR).get_xy())
        plt.close(fig)
        return np.ptp(box[:, 0]), np.ptp(box[:, 1])      # screen width, height

    # Ego aligned with the map; box heading +90 deg global = pointing left in ego.
    width, height = extent(np.eye(4), np.pi / 2)
    assert width > 2 * height, "box heading along ego y should be drawn horizontal"

    # Ego itself yawed +90 deg, so the same global heading is straight ahead.
    width, height = extent(_yaw_matrix(-np.pi / 2), np.pi / 2)
    assert height > 2 * width, "global heading not converted into the ego frame"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
