"""--width and --pen: final size and pen-aware spacing, for all commands."""
import logging

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
vpype_cli = pytest.importorskip("vpype_cli")

from vpype_flow_imager import tsp  # noqa: E402
from vpype_flow_imager.imaging import SourceImage  # noqa: E402
from vpype_flow_imager.vpype_flow_imager import resolve_size  # noqa: E402

CM = 96 / 2.54  # vpype px per cm
COMMANDS = ["flow_img", "spiral_img", "tsp_img", "squiggle_img", "circles_img",
            "waves_img", "halftone_img", "hilbert_img", "contour_img"]


@pytest.fixture
def ramp(tmp_path):
    """A 120 x 80 px gray ramp image."""
    img = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (80, 1))
    path = tmp_path / "ramp.png"
    cv2.imwrite(str(path), img)
    return str(path)


def test_spacing_value_pen_default(ramp, caplog):
    src = SourceImage(ramp, 120, width=12 * CM, pen=0.1 * CM)  # 1 px = 0.1 cm
    assert src.scale == pytest.approx(0.1 * CM)
    assert src.pen_px() == pytest.approx(1.0)
    assert src.spacing(None, 4, 5.0) == pytest.approx(4.0)  # 4 pen widths
    with caplog.at_level(logging.WARNING):
        assert src.spacing(3.0, 4, 5.0) == 3.0  # an explicit value wins
        assert not caplog.records
        assert src.spacing(1.5, 4, 5.0) == 1.5  # ... with a warning below 2 pens
        assert "pen widths" in caplog.text
    plain = SourceImage(ramp, 120)
    assert plain.pen_px() is None and plain.spacing(None, 4, 5.0) == 5.0


@pytest.mark.parametrize("command", COMMANDS)
def test_width_sets_the_output_size(command, ramp):
    seed = "-s 1 " if command in ("flow_img", "tsp_img") else ""  # same random drawing
    plain = vpype_cli.execute(f"{command} {seed}--max_size 60 '{ramp}'")
    sized = vpype_cli.execute(f"{command} {seed}--max_size 60 --width 10cm '{ramp}'")
    assert plain.page_size == pytest.approx((120, 80))
    assert sized.page_size == pytest.approx((10 * CM, 10 * CM * 80 / 120))
    # the same drawing, scaled
    f = 10 * CM / 120
    assert sized.bounds() == pytest.approx(tuple(f * b for b in plain.bounds()), rel=1e-6)


# contour_img's line spacing follows the image; --pen only thins out lines at edges
@pytest.mark.parametrize("command", [c for c in COMMANDS if c != "contour_img"])
def test_pen_changes_the_spacing(command, ramp):
    seed = "-s 1 " if command in ("flow_img", "tsp_img") else ""
    fine = vpype_cli.execute(f"{command} {seed}--max_size 60 --width 10cm --pen 0.2mm '{ramp}'")
    thick = vpype_cli.execute(f"{command} {seed}--max_size 60 --width 10cm --pen 1mm '{ramp}'")
    # a thinner pen packs more line into the same area
    assert fine.length() > 1.5 * thick.length()


def test_pen_sets_squiggle_line_spacing(ramp):
    # 10 cm over 120 px: 1 px = 1/12 cm; pen 0.25 cm = 3 px; pitch 4 pens = 12 px
    doc = vpype_cli.execute(f"squiggle_img --max_size 120 --width 10cm --pen 2.5mm '{ramp}'")
    # measured at the white (right) end of the ramp, where the lines are straight
    ys = sorted(line[-1].imag for line in doc.layers[1])
    assert np.allclose(np.diff(ys), 12 * 10 * CM / 120)


def test_explicit_pitch_wins_over_pen(ramp):
    with_pen = vpype_cli.execute(f"spiral_img -p 5 --pen 1mm '{ramp}'")
    without = vpype_cli.execute(f"spiral_img -p 5 '{ramp}'")
    assert np.array_equal(with_pen.layers[1][0], without.layers[1][0])


def test_tsp_points_for_spacing():
    black = np.ones((100, 100))
    assert tsp.points_for_spacing(black, 2.0) == 2500  # 10000 px2 / (2 px)2
    assert tsp.points_for_spacing(black * 0.5, 2.0) == 625  # density ~ darkness ** 2
    assert tsp.points_for_spacing(np.zeros((10, 10)), 2.0) == 100  # at least 100


def test_flow_resolve_size():
    # 800 x 400 image at max_size 400: 1 resized px = 2 input px
    assert resolve_size(400, 800, 400, None, None, None, None) == (0.8, 10, None)
    min_sep, max_sep, f = resolve_size(400, 800, 400, None, None, 800.0, 4.0)
    assert f == 1.0
    assert min_sep == pytest.approx(1.5 * 4.0 / 2) and max_sep == pytest.approx(12.5 * min_sep)
    assert resolve_size(400, 800, 400, 2.0, None, None, 4.0)[:2] == (2.0, 25.0)
