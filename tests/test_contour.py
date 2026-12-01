"""contour_img: marching squares, chaining and the command."""
import numpy as np
import pytest

from vpype_flow_imager import contour as ct


def _disc(n=41, r=12.0):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    return np.hypot(xx - c, yy - c), c, r


def test_cone_gives_one_closed_circle_per_level():
    dist, c, _ = _disc()
    cone = np.clip(1 - dist / 20, 0, 1)  # darkest in the middle
    for level in (0.25, 0.5, 0.75):
        (line,) = ct.contour_lines(cone, level)
        assert np.allclose(line[0], line[-1])  # closed
        r = np.hypot(line[:, 0] - c, line[:, 1] - c)
        assert r == pytest.approx(np.full(len(r), 20 * (1 - level)), abs=0.05)


def test_crossings_are_interpolated_between_pixels():
    ramp = np.tile(np.linspace(0, 1, 11), (5, 1))  # 0.1 per pixel, left to right
    (line,) = ct.contour_lines(ramp, 0.43)
    assert np.allclose(line[:, 0], 4.3)  # a vertical line between pixels 4 and 5
    assert sorted(line[[0, -1], 1]) == [0, 4]  # open, from border to border


def test_lines_never_branch_or_cross():
    rng = np.random.default_rng(1)
    f = rng.uniform(0, 1, (30, 40))  # many saddles
    seg, _ = ct._segments(f, 0.5)
    _, counts = np.unique(seg, return_counts=True)
    assert counts.max() <= 2  # every crossing joins at most two segments
    lines = ct.contour_lines(f, 0.5)
    assert sum(len(ln) - 1 for ln in lines) == len(seg)  # every segment used once
    for ln in lines:  # a closed line repeats only its first point
        closed = np.allclose(ln[0], ln[-1])
        pts = ln[:-1] if closed else ln
        assert len(np.unique(np.round(pts, 9), axis=0)) == len(pts)


def test_saddle_follows_the_centre_value():
    # dark top-left and bottom-right corners
    f = np.array([[1.0, 0.0], [0.0, 1.0]])
    joined = ct.contour_lines(f, 0.4)  # centre 0.5 is above: dark corners joined
    split = ct.contour_lines(f, 0.6)  # centre below: dark corners cut off
    corners_cut = lambda lines: sorted(  # noqa: E731
        tuple(np.round(ln.mean(axis=0))) for ln in lines)
    assert corners_cut(joined) == [(0.0, 1.0), (1.0, 0.0)]  # around the light corners
    assert corners_cut(split) == [(0.0, 0.0), (1.0, 1.0)]  # around the dark corners


def test_flat_image_has_no_lines():
    assert ct.contours(np.full((20, 20), 0.5), levels=1) == []
    assert ct.contours(np.zeros((20, 20)), levels=8) == []


def test_levels_and_min_length():
    dist, c, _ = _disc()
    cone = np.clip(1 - dist / 20, 0, 1)
    assert len(ct.contours(cone, levels=3, min_length=0)) == 3
    # the innermost circle (radius 5, length ~31) is dropped
    assert len(ct.contours(cone, levels=3, min_length=40)) == 2
    with pytest.raises(ValueError):
        ct.contours(cone, levels=0)


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.full((80, 120), 255, np.uint8)
    cv2.circle(img, (60, 40), 20, 0, -1)
    path = tmp_path / "disc.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"contour_img -n 3 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 3  # one ring per level around the disc
    xmin, ymin, xmax, ymax = doc.bounds()
    assert xmin > 30 and xmax < 90 and ymin > 10 and ymax < 70
    for bad in ("-n 0", "-b -1"):
        with pytest.raises(Exception):
            vpype_cli.execute(f"contour_img {bad} '{path}'")
