import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from view import ChaseView, box_lines, chase_pose, display_colors
from voxelmap import VoxelMap


def test_same_place_merges_and_color_averages():
    m = VoxelMap(0.1)
    m.add(np.array([[1.01, 0.02, 0.03]]), np.array([[100, 0, 0]]))
    m.add(np.array([[1.05, 0.06, 0.07]]), np.array([[200, 0, 0]]))
    assert len(m) == 1
    np.testing.assert_allclose(m.rgb[0], [150, 0, 0])
    np.testing.assert_allclose(m.pos[0], [1.03, 0.04, 0.05], atol=1e-6)


def test_uncolored_scan_keeps_existing_color():
    m = VoxelMap(0.1)
    p = np.array([[-3.05, 2.05, 0.05]])
    m.add(p, np.array([[10, 20, 30]]))
    m.add(p)
    np.testing.assert_allclose(m.rgb[0], [10, 20, 30])
    assert m.seen[0] == 2 and m.colored[0] == 1


def test_matches_a_plain_dictionary():
    rng = np.random.default_rng(0)
    m, want = VoxelMap(0.5), set()
    for _ in range(5):
        p = rng.uniform(-10, 10, (2000, 3))
        m.add(p)
        want |= set(map(tuple, np.floor(p / 0.5).astype(int)))
    assert len(m) == len(want)
    assert (np.diff(m.keys) > 0).all()


def test_view_draws_a_point_where_it_should_be():
    v = ChaseView(320, 180)
    img = v.render(np.array([[5.0, 0, 0]]), np.array([[1.0, 0, 0]]), [0, 0, 0], [1, 0, 0])
    assert img[90, 160, 0] > 150 and img[90, 160, 1] < 60
    left = v.render(np.array([[5.0, 1, 0]]), np.array([[1.0, 0, 0]]), [0, 0, 0], [1, 0, 0])
    assert np.argwhere(left[..., 0] > 150)[:, 1].mean() < 150


def test_scene_renders():
    m = VoxelMap(0.1)
    m.add(np.random.default_rng(1).uniform([-5, -5, -1], [5, 5, 3], (5000, 3)))
    T = np.eye(4)
    seg = box_lines(np.array([3.0, 0, 0]), np.array([1.0, 1, 2]), T)
    assert seg.shape == (24, 3)
    img = ChaseView(320, 180).render(m.pos, display_colors(m), *chase_pose(T), seg, np.ones_like(seg))
    assert img.std() > 5
