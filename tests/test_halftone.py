"""halftone_img: dot grid and dot sizes."""
import math

import numpy as np
import pytest

from vpype_flow_imager import halftone as ht


@pytest.mark.parametrize("grid", ["square", "hex"])
@pytest.mark.parametrize("angle", [0, 30, 45])
def test_grid_spacing_and_coverage(grid, angle):
    pts = ht.grid_points(200, 150, 10, angle=angle, grid=grid)
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 199
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 149
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=2)
    assert np.allclose(d[:, 1], 10)  # nearest neighbour one pitch away
    cell = 100 if grid == "square" else 100 * math.sqrt(3) / 2
    assert len(pts) == pytest.approx(200 * 150 / cell, rel=0.1)


def test_dot_area_follows_darkness():
    for grid in ("square", "hex"):
        cell = 64 if grid == "square" else 64 * math.sqrt(3) / 2
        for d in (0.1, 0.5, 1.0):
            r = ht.dot_radius(d, 8, style="spiral", grid=grid)
            assert math.pi * r * r == pytest.approx(d * cell)
    assert ht.dot_radius(0.5, 8, style="circle") == pytest.approx(2)


def test_white_image_has_no_dots_and_black_has_full_ones():
    assert ht.circle_halftone(np.zeros((40, 40)), pitch=8) == []
    dots = ht.circle_halftone(np.ones((81, 81)), pitch=8, angle=0)
    r_full = ht.dot_radius(1.0, 8)
    inner = [dot for dot in dots if np.all((dot > 8) & (dot < 72))]
    assert inner
    for dot in inner:
        centre = (dot.max(axis=0) + dot.min(axis=0)) / 2
        assert np.allclose(np.hypot(*(dot[-1] - centre)), r_full, rtol=0.02)
        # the spiral starts at the dot centre: the dot is filled
        assert np.hypot(*(dot[0] - centre)) < 0.5


def test_spiral_fill_spacing():
    dot = ht._spiral_dot(0.0, 0.0, 4.0, 1.0, 0.25)
    r = np.hypot(dot[:, 0], dot[:, 1])
    assert r[0] == 0 and np.allclose(r[-60:], 4.0)  # ends on the outer circle
    theta = np.unwrap(np.arctan2(dot[:, 1], dot[:, 0]))
    spiral = r < 4.0 - 1e-9
    # r grows by fill_pitch per turn
    turns = (theta[spiral] - theta[0]) / (2 * math.pi)
    assert np.allclose(r[spiral][1:], turns[1:] * 1.0, atol=1e-6)


def test_darker_means_more_ink():
    def ink(v):
        return sum(np.hypot(*np.diff(d, axis=0).T).sum()
                   for d in ht.circle_halftone(np.full((80, 80), v), pitch=8))
    assert ink(0.2) < ink(0.5) < ink(0.9)


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.zeros((80, 120, 3), np.uint8)
    img[:, :, 1] = np.linspace(0, 255, 120, dtype=np.uint8)  # green ramp (BGR)
    path = tmp_path / "ramp.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"halftone_img -p 6 --max_size 120 '{path}'")
    assert len(doc.layers[1]) > 50
    doc = vpype_cli.execute(f"halftone_img -p 6 --style circle --grid hex --max_size 120 '{path}'")
    assert len(doc.layers[1]) > 50
    doc = vpype_cli.execute(f"halftone_img -p 6 --cmyk --max_size 120 '{path}'")
    assert sorted(doc.layers) == [1, 2, 3, 4]
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
