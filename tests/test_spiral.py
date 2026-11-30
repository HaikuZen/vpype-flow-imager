"""spiral_img: geometry of the spiral halftone."""
import math

import numpy as np
import pytest

from vpype_flow_imager import spiral as sp


def _radii(pts, shape):
    H, W = shape
    return np.hypot(pts[:, 0] - (W - 1) / 2, pts[:, 1] - (H - 1) / 2)


def test_arc_length_inverse():
    b = 5 / (2 * math.pi)
    s = np.linspace(0, 5000, 1001)
    theta = sp._theta_at_arc_length(s, b)
    assert np.allclose(sp._arc_length(theta, b), s, atol=1e-6)


def test_white_image_is_plain_spiral():
    darkness = np.zeros((100, 140))
    (pts,) = sp.spiral_halftone(darkness, pitch=4, wavelength=2)
    # no displacement: every point is on r = b * theta, so successive points are
    # one arc-length step apart and the radius grows monotonically
    # (chords are a little shorter than the arc where the spiral curves tightly)
    steps = np.hypot(*np.diff(pts, axis=0).T)
    assert np.all(steps <= 2 / 8 + 1e-9)
    assert np.allclose(steps[200:], 2 / 8, rtol=2e-3)
    assert np.all(np.diff(_radii(pts, darkness.shape)) >= -1e-9)
    assert _radii(pts, darkness.shape).max() == pytest.approx(49.5 - 0.9 * 2, abs=0.3)


def test_black_image_squiggles_by_amplitude():
    darkness = np.ones((100, 100))
    plain = sp.spiral_halftone(np.zeros_like(darkness), pitch=4, wavelength=2)[0]
    (pts,) = sp.spiral_halftone(darkness, pitch=4, amplitude=0.9, wavelength=2)
    disp = np.hypot(*(pts - plain).T)
    inner = _radii(plain, darkness.shape) < 45  # away from the border fall-off
    assert disp[inner].max() == pytest.approx(0.9 * 4 / 2, rel=1e-3)
    assert np.abs(_radii(pts, darkness.shape)[inner]
                  - _radii(plain, darkness.shape)[inner]).max() < 0.9 * 2 + 1e-9


def test_darker_means_more_ink():
    lengths = []
    for value in (0.0, 0.5, 1.0):
        (pts,) = sp.spiral_halftone(np.full((80, 80), value), pitch=4)
        lengths.append(np.hypot(*np.diff(pts, axis=0).T).sum())
    assert lengths[0] < lengths[1] < lengths[2]
    assert lengths[2] > 3 * lengths[0]


def test_cover_stays_inside_and_reaches_corners():
    darkness = np.full((60, 200), 0.5)
    paths = sp.spiral_halftone(darkness, pitch=3, cover=True)
    assert len(paths) > 1
    allpts = np.concatenate(paths)
    plain = np.concatenate(sp.spiral_halftone(np.zeros_like(darkness), pitch=3, cover=True))
    assert plain[:, 0].min() >= 0 and plain[:, 0].max() <= 199
    assert plain[:, 1].min() >= 0 and plain[:, 1].max() <= 59
    assert allpts[:, 0].max() > 195 and allpts[:, 0].min() < 4
    assert allpts.min() >= 0 and allpts[:, 0].max() <= 199 and allpts[:, 1].max() <= 59


def test_transparent_pixels_get_no_ink():
    gray = np.zeros((50, 50), np.uint8)  # black
    alpha = np.zeros((50, 50), np.uint8)  # fully transparent
    assert sp.darkness_map(gray, 4, alpha=alpha).max() == 0


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (80, 1))
    path = tmp_path / "grad.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"spiral_img -p 4 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 1  # a single line
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
