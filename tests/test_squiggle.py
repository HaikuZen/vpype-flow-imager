"""squiggle_img: geometry of the squiggle lines."""
import math

import numpy as np
import pytest

from vpype_flow_imager import squiggle as sq


def _ink(lines):
    return sum(np.hypot(*np.diff(ln, axis=0).T).sum() for ln in lines)


def test_white_image_gives_straight_horizontal_lines():
    lines = sq.squiggle_lines(np.zeros((50, 100)), pitch=5)
    assert len(lines) == 9  # offsets -20..20 around the centre row 24.5
    for ln in lines:
        assert np.ptp(ln[:, 1]) < 1e-9  # straight, horizontal
        assert ln[0, 0] == pytest.approx(0, abs=0.32) and ln[-1, 0] == pytest.approx(99, abs=0.32)
    ys = sorted(ln[0, 1] for ln in lines)
    assert np.allclose(np.diff(ys), 5)


@pytest.mark.parametrize("angle", [0, 30, 90, 135])
def test_lines_follow_the_angle(angle):
    lines = sq.squiggle_lines(np.zeros((80, 120)), pitch=4, angle=angle)
    a = math.radians(angle)
    for ln in lines:
        d = ln[-1] - ln[0]
        # counterclockwise on paper, whose y axis points down
        assert abs(d[0] * -math.sin(a) - d[1] * math.cos(a)) < 1e-6 * np.hypot(*d) + 1e-9


def test_black_image_squiggles_by_amplitude():
    darkness = np.ones((60, 100))
    plain = sq.squiggle_lines(np.zeros_like(darkness), pitch=4, wavelength=2)
    lines = sq.squiggle_lines(darkness, pitch=4, amplitude=0.9, wavelength=2)
    assert len(lines) == len(plain)
    inner = [ln for ln, p in zip(lines, plain) if 5 < p[0, 1] < 55]
    for ln, p in zip(lines, plain):
        if 5 < p[0, 1] < 55:
            assert np.allclose(ln[:, 0], p[:, 0])  # displaced across the line only
            assert np.abs(ln[:, 1] - p[:, 1]).max() == pytest.approx(1.8, rel=1e-3)
    assert inner


def test_darker_means_more_ink():
    ink = [_ink(sq.squiggle_lines(np.full((60, 60), v), pitch=4)) for v in (0.0, 0.5, 1.0)]
    assert ink[0] < ink[1] < ink[2]
    assert ink[2] > 3 * ink[0]


def test_connect_makes_one_line_through_all_lines():
    darkness = np.full((40, 70), 0.5)
    lines = sq.squiggle_lines(darkness, pitch=5, angle=20)
    (joined,) = sq.squiggle_lines(darkness, pitch=5, angle=20, connect=True)
    assert len(joined) == sum(len(ln) for ln in lines)
    # every second line is reversed, so each jump is to the near end of the next line
    jumps = [np.hypot(*(b[0] - a[-1])) for a, b in zip(
        [ln if i % 2 == 0 else ln[::-1] for i, ln in enumerate(lines)][:-1],
        [ln if i % 2 == 0 else ln[::-1] for i, ln in enumerate(lines)][1:])]
    assert max(jumps) < 5 * 4


@pytest.mark.parametrize("angle", [0, 45, 100])
def test_points_stay_inside_the_image(angle):
    lines = sq.squiggle_lines(np.ones((30, 50)), pitch=3, angle=angle)
    pts = np.concatenate(lines)
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 49
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 29


def test_cli(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vpype_cli = pytest.importorskip("vpype_cli")
    img = np.zeros((80, 120, 3), np.uint8)
    img[:, :, 2] = np.linspace(0, 255, 120, dtype=np.uint8)  # red ramp (BGR)
    path = tmp_path / "ramp.png"
    cv2.imwrite(str(path), img)
    doc = vpype_cli.execute(f"squiggle_img -p 4 --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 19
    doc = vpype_cli.execute(f"squiggle_img -p 4 -c --max_size 120 '{path}'")
    assert len(doc.layers[1]) == 1
    doc = vpype_cli.execute(f"squiggle_img -p 4 --cmyk --max_size 120 '{path}'")
    assert sorted(doc.layers) == [1, 2, 3, 4]
    xmin, ymin, xmax, ymax = doc.bounds()
    assert 0 <= xmin and xmax <= 119 and 0 <= ymin and ymax <= 79
