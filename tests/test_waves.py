"""waves_img: wave lines and their occlusion."""
import numpy as np
import pytest

from vpype_flow_imager import waves as wv


def _crossings(lines, eps=1e-7):
    """Number of proper crossings between segments of different lines (touching
    at an end point does not count)."""
    segs = np.concatenate([np.stack((ln[:-1], ln[1:]), axis=1) for ln in lines])
    owner = np.concatenate([np.full(len(ln) - 1, i) for i, ln in enumerate(lines)])
    p, q = segs[:, 0], segs[:, 1]

    def orient(a, b, c):
        return ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))

    count = 0
    for i in range(len(segs)):
        j = np.flatnonzero(owner > owner[i])
        if len(j) == 0:
            continue
        o1 = orient(p[i], q[i], p[j]) * orient(p[i], q[i], q[j])
        o2 = orient(p[j], q[j], p[i]) * orient(p[j], q[j], q[i])
        count += int(np.sum((o1 < -eps) & (o2 < -eps)))
    return count


def test_white_image_gives_flat_evenly_spaced_lines():
    lines = wv.waves(np.zeros((61, 100)), pitch=5, height=2)
    ys = [ln[0, 1] for ln in lines]
    for ln in lines:
        assert np.ptp(ln[:, 1]) == 0  # flat
        assert ln[0, 0] == 0 and ln[-1, 0] == 99  # full width
    assert ys[0] == 60  # front line at the bottom of the image
    assert np.allclose(np.diff(ys), -5)
    assert min(ys) >= 10  # room left for peaks of 2 * pitch


def test_rise_follows_darkness():
    darkness = np.zeros((61, 100))
    darkness[:, 50:] = 1.0
    lines = wv.waves(darkness, pitch=5, height=2, occlude=False)
    front = lines[0]
    assert front[0, 1] == 60  # white: on the baseline
    assert front[-1, 1] == pytest.approx(60 - 10)  # black: risen by height * pitch


def test_occlusion_hides_lines_behind_peaks():
    darkness = np.zeros((61, 60))
    darkness[45:, 20:40] = 1.0  # a block near the front: tall peaks there
    all_lines = wv.waves(darkness, pitch=4, height=5, step=2, occlude=False)
    visible = wv.waves(darkness, pitch=4, height=5, step=2, occlude=True)
    assert len(visible) > len(all_lines)  # lines behind the peaks are split
    # the peaks cross the lines behind them; once those are hidden, no visible
    # lines cross
    assert _crossings(all_lines) > 0
    assert _crossings(visible) == 0


def test_visible_runs_cut_at_the_crossing():
    x = np.array([0.0, 1, 2, 3])
    y = np.array([5.0, 5, 1, 1])  # rises above a horizon of 3 between x=1 and x=2
    (run,) = wv._visible_runs(x, y, np.full(4, 3.0))
    assert run[0].tolist() == [1.5, 3.0]  # starts exactly at the crossing
    assert run[-1].tolist() == [3.0, 1.0]


def test_drawing_stays_inside_the_image():
    darkness = np.random.default_rng(0).uniform(0, 1, (50, 80))
    pts = np.concatenate(wv.waves(darkness, pitch=3, height=4))
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 79
    assert pts[:, 1].min() >= 0 - 1e-9 and pts[:, 1].max() <= 49


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.full((80, 120), 255, np.uint8)
    cv2.circle(img, (60, 55), 15, 0, -1)  # a black disc: a mountain
    path = tmp_path / "disc.png"
    cv2.imwrite(str(path), img)
    flat = vpype_cli.execute(f"waves_img --no_occlude --max_size 120 '{path}'")
    solid = vpype_cli.execute(f"waves_img --max_size 120 '{path}'")
    assert len(solid.layers[1]) > len(flat.layers[1])
    inverted = vpype_cli.execute(f"waves_img -i --no_occlude --max_size 120 '{path}'")
    assert len(inverted.layers[1]) == len(flat.layers[1])
    xmin, ymin, xmax, ymax = solid.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
