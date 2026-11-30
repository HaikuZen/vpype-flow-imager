"""hilbert_img: the adaptive Hilbert curve."""
import numpy as np
import pytest

from vpype_flow_imager import hilbert as hb


def _ink(path):
    return np.hypot(*np.diff(path, axis=0).T).sum()


def test_black_square_is_a_plain_hilbert_curve():
    pts = hb.adaptive_hilbert(np.ones((64, 64)), pitch=2)
    assert len(pts) == 32 * 32
    steps = np.diff(pts, axis=0)
    assert np.allclose(np.abs(steps).sum(axis=1), 2)  # one cell, axis-aligned
    cells = {tuple(p) for p in np.round((pts + 0.5) / 2 - 0.5).astype(int).tolist()}
    assert cells == {(i, j) for i in range(32) for j in range(32)}  # each cell once


@pytest.mark.parametrize("shape", [(40, 100), (100, 40), (53, 80), (70, 70)])
def test_one_continuous_line_inside_any_image(shape):
    darkness = np.random.default_rng(0).uniform(0, 1, shape)
    pts = hb.adaptive_hilbert(darkness, pitch=2, max_cell=16)
    H, W = shape
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= W - 1
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= H - 1
    # consecutive cells share an edge: a step is at most one cell, across or along
    steps = np.abs(np.diff(pts, axis=0))
    assert steps.max() <= 16 * 1.6
    assert len(hb.hilbert_halftone(darkness, pitch=2, max_cell=16)) == 1


def test_white_areas_use_the_largest_cells():
    pts = hb.adaptive_hilbert(np.zeros((64, 64)), pitch=1, max_cell=16)
    assert len(pts) == 16  # 4 x 4 cells of 16 px
    assert len(hb.adaptive_hilbert(np.zeros((64, 64)), pitch=1, max_cell=8)) == 64


@pytest.mark.parametrize("darkness", [0.2, 0.3, 0.45, 0.7, 0.9])
def test_line_density_follows_darkness(darkness):
    """Error diffusion: the average line spacing is pitch / darkness, also between
    the power-of-2 cell sizes."""
    pitch = 2.0
    pts = hb.adaptive_hilbert(np.full((128, 128), darkness), pitch=pitch, max_cell=64)
    ink_per_area = _ink(pts) / (128 * 128)
    assert ink_per_area == pytest.approx(darkness / pitch, rel=0.12)


def test_darker_means_more_ink():
    inks = [_ink(hb.adaptive_hilbert(np.full((64, 64), v), pitch=1.5)) for v in (0.1, 0.4, 0.8)]
    assert inks[0] < inks[1] < inks[2]


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (80, 1))
    path = tmp_path / "grad.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"hilbert_img -p 2 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 1
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
