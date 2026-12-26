import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from fusion import REALSENSE as CAM, colorize, frustum_box, match_nearest, project, visible_surface


def wall(x, y0, y1, z0, z1, n=40):
    y, z = np.meshgrid(np.linspace(y0, y1, n), np.linspace(z0, z1, n))
    return np.column_stack([np.full(y.size, x), y.ravel(), z.ravel()])


def test_point_on_camera_axis_lands_on_image_center():
    p = CAM.T_lidar_cam[:3, 3] + [5, 0, 0]
    uv, depth, ok = project(p[None], CAM)
    assert ok[0]
    np.testing.assert_allclose(uv[0], CAM.K[:2, 2], atol=1e-6)
    np.testing.assert_allclose(depth[0], 5)


def test_left_is_left_and_up_is_up():
    c = CAM.T_lidar_cam[:3, 3]
    uv, _, ok = project(np.array([c + [5, 1, 0], c + [5, 0, 1]]), CAM)
    assert ok.all()
    assert uv[0, 0] < CAM.K[0, 2]
    assert uv[1, 1] < CAM.K[1, 2]


def test_points_behind_or_far_to_the_side_are_not_visible():
    _, _, ok = project(np.array([[-5.0, 0, 0], [1.0, 50, 0], [0.30456, 0, 0]]), CAM)
    assert not ok.any()


def test_sync_picks_nearest_and_respects_slop():
    assert match_nearest([1.0, 2.0], [0.98, 1.3, 2.4], 0.05) == [(0, 0, np.float64(0.98) - 1.0)]
    assert len(match_nearest([1.0, 2.0], [0.98, 1.3, 2.4], 0.5)) == 2
    assert match_nearest([1.0], [], 0.1) == []


def test_colors_come_from_the_right_side_of_the_image():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, :320] = (0, 0, 255)   # BGR red on the left
    img[:, 320:] = (255, 0, 0)   # blue on the right
    pts, rgb = colorize(np.array([[5.0, 1, 0.6], [5.0, -1, 0.6]]), img, CAM)
    assert len(pts) == 2
    np.testing.assert_array_equal(rgb, [[255, 0, 0], [0, 0, 255]])


def test_hidden_points_are_removed():
    near, far = wall(3, -0.5, 0.5, 0.2, 1.2), wall(8, -0.5, 0.5, 0.4, 0.9)
    pts = np.vstack([near, far])
    uv, depth, ok = project(pts, CAM)
    vis = visible_surface(uv, depth, ok, CAM)
    assert vis[:len(near)].mean() > 0.99
    assert vis[len(near):].mean() < 0.05


def test_frustum_box_finds_object_not_background():
    person, back = wall(4, -0.3, 0.3, -0.4, 1.2), wall(9, -4, 4, -0.5, 2.5, 90)
    pts = np.vstack([person, back])
    uv, depth, ok = project(pts, CAM)
    p = uv[:len(person)][ok[:len(person)]]
    box = frustum_box(pts, uv, depth, ok, (*p.min(0), *p.max(0)))
    assert abs(box["center"][0] - 4) < 0.1
    assert abs(box["distance"] - 4) < 0.1


def test_frustum_box_needs_enough_points():
    pts = np.array([[5.0, 0, 0.6]])
    uv, depth, ok = project(pts, CAM)
    assert frustum_box(pts, uv, depth, ok, (0, 0, 640, 480)) is None
