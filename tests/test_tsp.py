"""tsp_img: stippling and the TSP path."""
import numpy as np
import pytest

from vpype_flow_imager import tsp


def _crossings(path):
    """Number of pairs of non-adjacent segments of an open path that cross."""
    a, b = path[:-1], path[1:]
    n = len(a)

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    count = 0
    for i in range(n):
        j = np.arange(i + 2, n)
        if len(j) == 0:
            continue
        o1 = orient(a[i], b[i], a[j]) * orient(a[i], b[i], b[j])
        o2 = orient(a[j], b[j], a[i]) * orient(a[j], b[j], b[i])
        count += int(np.sum((o1 < 0) & (o2 < 0)))
    return count


def test_hilbert_order_visits_neighbouring_cells():
    g = np.stack(np.meshgrid(np.arange(16), np.arange(16)), -1).reshape(-1, 2)
    order = tsp.hilbert_order(g.astype(float), order=4)
    steps = np.abs(np.diff(g[order], axis=0)).sum(axis=1)
    assert sorted(order.tolist()) == list(range(256))
    assert np.all(steps == 1)  # a Hilbert curve moves to an adjacent cell


@pytest.mark.parametrize("use_jit", [False, pytest.param(True, marks=pytest.mark.skipif(
    not tsp.HAVE_NUMBA, reason="numba not installed"))])
def test_tour_is_short_and_has_no_crossings(use_jit):
    pts = np.random.default_rng(3).uniform(0, 100, (300, 2))
    order = tsp.solve_tsp(pts, use_jit=use_jit)
    assert sorted(order.tolist()) == list(range(len(pts)))
    path = pts[order]
    hilbert = pts[tsp.hilbert_order(pts)]
    assert tsp.tour_length(path) < tsp.tour_length(hilbert)
    assert _crossings(path) == 0


@pytest.mark.skipif(not tsp.HAVE_NUMBA, reason="numba not installed")
def test_jit_and_python_give_the_same_tour():
    pts = np.random.default_rng(7).uniform(0, 50, (500, 2))
    assert np.array_equal(tsp.solve_tsp(pts, use_jit=True), tsp.solve_tsp(pts, use_jit=False))


def test_stipple_density_follows_darkness():
    darkness = np.zeros((60, 120))
    darkness[:, 60:] = 1.0  # right half black, left half white
    pts = tsp.stipple(darkness, 500, iterations=10, rng=np.random.default_rng(0))
    assert pts.shape == (500, 2)
    assert np.all(pts[:, 0] > 58)  # no points in the white half
    darkness[:, :60] = 0.25
    pts = tsp.stipple(darkness, 2000, iterations=10, rng=np.random.default_rng(0))
    n_dark = np.sum(pts[:, 0] >= 60)
    assert 3.2 * (2000 - n_dark) < n_dark < 4.8 * (2000 - n_dark)  # density 1 : 0.25


def test_ink_follows_darkness():
    """Path length per area ~ darkness (squared density, see tsp_art)."""
    darkness = np.full((80, 160), 1.0)
    darkness[:, :80] = 0.25
    path = tsp.tsp_art(darkness, 3000, iterations=15, rng=np.random.default_rng(1))
    seg_mid = (path[1:] + path[:-1]) / 2
    seg_len = np.hypot(*np.diff(path, axis=0).T)
    left = seg_len[seg_mid[:, 0] < 80].sum()
    right = seg_len[seg_mid[:, 0] >= 80].sum()
    assert 2.5 < right / left < 6  # ideally 4


def test_white_image_gives_no_line():
    assert len(tsp.tsp_art(np.zeros((20, 20)), 100)) == 0


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (80, 1))
    path = tmp_path / "grad.png"
    cv2.imwrite(str(path), img)
    cmd = f"tsp_img -n 400 -i 5 -s 3 --max_size 120 '{path}'"
    doc = vpype_cli.execute(cmd)
    lines = list(doc.layers[1])
    assert len(lines) == 1 and len(lines[0]) == 400  # one line through every point
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 120 and 0 <= ymin and ymax <= 80
    assert np.array_equal(vpype_cli.execute(cmd).layers[1][0], lines[0])  # seeded
