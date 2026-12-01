"""--cmyk for spiral_img, circles_img, hilbert_img, tsp_img and contour_img."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
vp = pytest.importorskip("vpype")
vpype_cli = pytest.importorskip("vpype_cli")

from scipy.spatial import cKDTree  # noqa: E402

from vpype_flow_imager import circles as ci  # noqa: E402
from vpype_flow_imager import hilbert as hb  # noqa: E402
from vpype_flow_imager import spiral as sp  # noqa: E402

MM = 96 / 25.4
INKS = ["#00ffff", "#ff00ff", "#ffff00", "#000000"]


@pytest.fixture
def colour_image(tmp_path):
    """Four colour blocks (BGR) on white: cyan, magenta, yellow and dark gray."""
    img = np.full((80, 120, 3), 255, np.uint8)
    img[:40, :60] = (255, 255, 0)
    img[:40, 60:] = (255, 0, 255)
    img[40:, :60] = (0, 255, 255)
    img[40:, 60:] = (60, 60, 60)
    path = tmp_path / "blocks.png"
    cv2.imwrite(str(path), img)
    return str(path)


@pytest.mark.parametrize("command", ["spiral_img", "circles_img", "hilbert_img", "contour_img",
                                     "tsp_img -s 2 -n 400 -i 5"])
def test_cmyk_gives_four_coloured_layers(command, colour_image):
    doc = vpype_cli.execute(f"{command} --cmyk --max_size 120 '{colour_image}'")
    assert sorted(doc.layers) == [1, 2, 3, 4]
    colours = [str(doc.layers[i].property(vp.METADATA_FIELD_COLOR)) for i in (1, 2, 3, 4)]
    assert colours == INKS
    assert all(len(doc.layers[i]) > 0 for i in (1, 2, 3, 4))
    xmin, ymin, xmax, ymax = doc.bounds()
    eps = 1e-9  # scaling back to image pixels may round by an ulp
    assert -eps <= xmin and xmax <= 119 + eps and -eps <= ymin and ymax <= 79 + eps


def test_rotated_spirals_interleave():
    white = np.zeros((201, 201))
    base = sp.spiral_halftone(white, pitch=8)[0]
    quarter = sp.spiral_halftone(white, pitch=8, rotation=math.pi / 2)[0]
    r = np.hypot(quarter[:, 0] - 100, quarter[:, 1] - 100)
    d, _ = cKDTree(base).query(quarter[r > 20])
    # a quarter turn moves the turns a quarter pitch out: 2 px from the other spiral
    assert d.min() > 1.8 and d.max() < 6.2 + 0.2


def test_ring_offset_moves_the_rings_out():
    white = np.zeros((101, 101))
    for off in (0.0, 0.25, 0.5):
        rings = ci.concentric_circles(white, pitch=8, ring_offset=off)
        radii = [np.hypot(r[0, 0] - 50, r[0, 1] - 50) for r in rings]
        assert np.allclose(radii, [(k + off) * 8 for k in range(1, len(rings) + 1)])


def test_hilbert_offset_stays_one_line_inside_the_image():
    darkness = np.random.default_rng(1).uniform(0, 1, (60, 90))
    plain = hb.adaptive_hilbert(darkness, pitch=2)
    for offset in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]:
        paths = hb.hilbert_halftone(darkness, pitch=2, offset=offset)
        assert len(paths) == 1
        pts = paths[0]
        assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 89
        assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 59
        assert not np.array_equal(pts[:len(plain)], plain[:len(pts)])  # it moved


def test_tsp_inks_use_their_own_seeds(colour_image):
    cmd = f"tsp_img -s 5 -n 300 -i 3 --cmyk --max_size 120 '{colour_image}'"
    a, b = vpype_cli.execute(cmd), vpype_cli.execute(cmd)
    for i in (1, 2, 3, 4):
        assert np.array_equal(a.layers[i][0], b.layers[i][0])  # reproducible
    other = vpype_cli.execute(cmd.replace("-s 5", "-s 6"))
    # a different seed gives a different stipple pattern
    assert not np.array_equal(a.layers[1][0], other.layers[1][0])


def test_cmyk_pen_spacing_for_interleaved_tracks(colour_image):
    # 120 px at max_size 120 drawn 12 cm wide: 1 px = 1 mm; pen 0.5 mm
    plain = vpype_cli.execute(f"circles_img --max_size 120 --width 12cm --pen 0.5mm "
                              f"'{colour_image}'")
    cmyk = vpype_cli.execute(f"circles_img --cmyk --max_size 120 --width 12cm --pen 0.5mm "
                             f"'{colour_image}'")

    def ring_step(lc):
        radii = sorted(np.hypot(line[0].real - 59.5 * MM, line[0].imag - 39.5 * MM)
                       for line in lc)
        return np.diff(radii).mean() / MM  # in mm

    assert ring_step(plain.layers[1]) == pytest.approx(4 * 0.5, rel=1e-6)  # 4 pens
    assert ring_step(cmyk.layers[1]) == pytest.approx(8 * 0.5, rel=1e-6)  # 8 per ink
