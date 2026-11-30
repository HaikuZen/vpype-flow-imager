"""circles_img: geometry of the concentric squiggle rings."""
import numpy as np
import pytest

from vpype_flow_imager import circles as ci


def _ink(lines):
    return sum(np.hypot(*np.diff(ln, axis=0).T).sum() for ln in lines)


def test_white_image_gives_exact_closed_circles():
    darkness = np.zeros((61, 81))  # centre (40, 30)
    rings = ci.concentric_circles(darkness, pitch=5)
    # whole rings only: radius + squiggle allowance must fit (30 - 0.9 * 2.5 = 27.75)
    assert len(rings) == 5
    for k, ring in enumerate(rings, start=1):
        r = np.hypot(ring[:, 0] - 40, ring[:, 1] - 30)
        assert np.allclose(r, 5 * k)
        assert np.array_equal(ring[0], ring[-1])  # closed


def test_black_image_squiggles_radially_by_amplitude():
    darkness = np.ones((61, 81))
    plain = ci.concentric_circles(np.zeros_like(darkness), pitch=4, wavelength=2)
    rings = ci.concentric_circles(darkness, pitch=4, amplitude=0.9, wavelength=2)
    for ring, p in zip(rings, plain):
        r = np.hypot(ring[:, 0] - 40, ring[:, 1] - 30)
        r0 = np.hypot(p[:, 0] - 40, p[:, 1] - 30)
        assert np.abs(r - r0).max() == pytest.approx(1.8, rel=1e-3)
        assert np.array_equal(ring[0], ring[-1])  # whole number of waves: no seam


def test_darker_means_more_ink():
    ink = [_ink(ci.concentric_circles(np.full((60, 60), v), pitch=4)) for v in (0.0, 0.5, 1.0)]
    assert ink[0] < ink[1] < ink[2]
    assert ink[2] > 3 * ink[0]


def test_center_moves_the_rings():
    rings = ci.concentric_circles(np.zeros((101, 201)), pitch=5, center=(0.25, 0.5))
    ring = rings[0]
    assert np.allclose(np.hypot(ring[:, 0] - 50, ring[:, 1] - 50), 5)
    # whole rings around (50, 50) only reach to the nearest edge (50 - 2.25)
    assert np.hypot(rings[-1][:, 0] - 50, rings[-1][:, 1] - 50).max() <= 50


def test_cover_fills_the_image_with_arcs_inside_it():
    darkness = np.full((60, 200), 0.5)
    pieces = ci.concentric_circles(darkness, pitch=4, cover=True, center=(0.3, 0.5))
    pts = np.concatenate(pieces)
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 199
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 59
    assert pts[:, 0].max() > 196  # reaches the far side
    n_whole = len(ci.concentric_circles(darkness, pitch=4, center=(0.3, 0.5)))
    assert len(pieces) > n_whole


def test_split_closed_joins_the_piece_over_the_start():
    pts = np.arange(9.0)[:, None].repeat(2, axis=1)  # stand-in ring, pts[0] "==" pts[-1]
    inside = np.array([1, 1, 0, 0, 1, 1, 0, 1, 1], bool)
    pieces = ci._split_closed(pts, inside)
    assert [p[:, 0].tolist() for p in pieces] == [[7, 8, 1], [4, 5]]


def test_connect_makes_one_line_with_short_steps():
    darkness = np.full((61, 81), 0.5)
    rings = ci.concentric_circles(darkness, pitch=5)
    (line,) = ci.concentric_circles(darkness, pitch=5, connect=True)
    assert len(line) == sum(len(r) for r in rings)
    steps = np.hypot(*np.diff(line, axis=0).T)
    assert steps.max() <= 5 + 1e-9  # the joins are one pitch long
    with pytest.raises(ValueError):
        ci.concentric_circles(darkness, pitch=5, connect=True, cover=True)


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (80, 1))
    path = tmp_path / "grad.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"circles_img -p 4 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 9  # (39.5 - 1.8) / 4
    doc = vpype_cli.execute(f"circles_img -p 4 -c --center 0.4 0.5 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 1
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
