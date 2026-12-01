"""contour_img: marching squares, chaining and the command."""
import numpy as np
import pytest

from vpype_flow_imager import contour as ct
from vpype_flow_imager.imaging import sample_bilinear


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
    doc = vpype_cli.execute(f"contour_img -n 3 -s 0 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 3  # one ring per level around the disc
    # the disc's edge is sharp: by default, the rings too close together are dropped
    thinned = vpype_cli.execute(f"contour_img -n 3 --max_size 120 '{path}'")
    assert 1 <= len(thinned.layers[1]) < 3
    xmin, ymin, xmax, ymax = doc.bounds()
    assert xmin > 30 and xmax < 90 and ymin > 10 and ymax < 70
    for bad in ("-n 0", "-b -1", "-s -1"):
        with pytest.raises(Exception):
            vpype_cli.execute(f"contour_img {bad} '{path}'")


def _edge_and_ramp():
    """A sharp edge on the left half, a gentle ramp on the right."""
    f = np.zeros((40, 120))
    f[:, 15:60] = 1.0
    f[:, 60:] = np.linspace(1, 0, 60)
    return f


def test_min_sep_thins_out_lines_at_edges_only():
    f = _edge_and_ramp()
    all_lines = ct.contours(f, levels=8, min_length=0)
    kept = ct.contours(f, levels=8, min_length=0, min_sep=3)
    x_of = lambda lines: sorted(ln[:, 0].mean() for ln in lines)  # noqa: E731
    # the 8 lines of the sharp edge at x 14..15 collapse to one; the ramp's lines,
    # 60 / 9 px apart, all stay
    assert sum(x < 20 for x in x_of(all_lines)) == 8
    assert sum(x < 20 for x in x_of(kept)) == 1
    assert [x for x in x_of(kept) if x > 50] == [x for x in x_of(all_lines) if x > 50]


def test_kept_lines_respect_min_sep():
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(3)
    f = np.clip(rng.uniform(0, 1, (12, 16)).repeat(5, 0).repeat(5, 1), 0, 1)
    lines = ct.contours(f, levels=10, min_length=0, min_sep=2.0)
    # each line's level, read off the darkness under it (exact at the vertices)
    level = [round(float(np.median(sample_bilinear(f, ln[:, 0], ln[:, 1]))) * 11)
             for ln in lines]
    assert len(set(level)) > 3
    for i, ln in enumerate(lines):
        others = [ct.densify(o, 0.05) for j, o in enumerate(lines) if level[j] != level[i]]
        d, _ = cKDTree(np.concatenate(others)).query(ln)
        # vertices only: a segment between two kept vertices may cut a corner
        # (min_sep is checked against lighter lines densified to min_sep / 4)
        assert d.min() > 2.0 - 0.5


def test_cut_loop_keeps_the_piece_across_its_start_joined():
    t = np.linspace(0, 2 * np.pi, 13)
    loop = np.stack((np.cos(t), np.sin(t)), axis=1)
    loop[-1] = loop[0]
    keep = np.ones(13, bool)
    keep[5:8] = False
    (run,) = ct._kept_runs(loop, keep)
    assert len(run) == 13 - 3 - 1  # the repeated start point once
    assert np.allclose(run[0], loop[8]) and np.allclose(run[-1], loop[4])


def test_densify():
    path = np.array([[0.0, 0], [10, 0], [10, 1]])
    d = ct.densify(path, 2.0)
    assert np.allclose(d[[0, -1]], path[[0, -1]])
    assert np.hypot(*np.diff(d, axis=0).T).max() <= 2.0
    assert len(d) == 5 + 1 + 1
