"""pen_preview: rendering with real pen widths and ink colours."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
vp = pytest.importorskip("vpype")
vpype_cli = pytest.importorskip("vpype_cli")

from vpype_flow_imager import preview  # noqa: E402

MM = preview.PX_PER_MM


def _doc(lines_by_layer, page=(100 * MM, 50 * MM)):
    doc = vp.Document()
    for lid, lines in lines_by_layer.items():
        doc.add(vp.LineCollection(lines), lid)
    doc.page_size = page
    return doc


def test_coverage_matches_pen_width():
    # a 80 mm line drawn with a 0.5 mm pen on a 100 x 50 mm page: 40 mm2 of 5000 mm2
    doc = _doc({1: [np.array([10 * MM + 25 * MM * 1j, 90 * MM + 25 * MM * 1j])]})
    img, info = preview.render(doc, dpi=300, pen=0.5 * MM)
    assert img.shape == (int(round(50 / 25.4 * 300)), int(round(100 / 25.4 * 300)), 3)
    (_, pen_w, rgb, cov), = info
    assert pen_w == pytest.approx(0.5 * MM) and rgb == (0, 0, 0)
    assert cov == pytest.approx(40 / 5000, rel=0.05)


def test_thin_pens_are_supersampled():
    # 0.1 mm at 100 dpi is 0.4 px: without supersampling it would be drawn 1 px wide
    doc = _doc({1: [np.array([10 * MM + 25 * MM * 1j, 90 * MM + 25 * MM * 1j])]})
    _, info = preview.render(doc, dpi=100, pen=0.1 * MM)
    assert info[0][3] == pytest.approx(80 * 0.1 / 5000, rel=0.05)


@pytest.mark.parametrize("pen_mm", [0.1, 0.2, 0.3, 0.5, 0.8, 1.5])
@pytest.mark.parametrize("dpi", [100, 200, 300])
def test_coverage_accurate_for_any_pen_and_dpi(pen_mm, dpi):
    doc = _doc({1: [np.array([10 * MM + 25 * MM * 1j, 90 * MM + 20 * MM * 1j])]})
    _, info = preview.render(doc, dpi=dpi, pen=pen_mm * MM)
    length = np.hypot(80, 5)
    assert info[0][3] == pytest.approx(length * pen_mm / 5000, rel=0.05)


def test_layer_properties_win_and_inks_multiply():
    line = [np.array([10 * MM + 25 * MM * 1j, 90 * MM + 25 * MM * 1j])]
    doc = _doc({1: line, 2: line})
    doc.layers[1].set_property(vp.METADATA_FIELD_COLOR, vp.Color("cyan"))
    doc.layers[2].set_property(vp.METADATA_FIELD_COLOR, vp.Color("magenta"))
    doc.layers[2].set_property(vp.METADATA_FIELD_PEN_WIDTH, 2 * MM)
    img, info = preview.render(doc, dpi=200, pen=1 * MM)
    assert info[0][1] == pytest.approx(1 * MM) and info[1][1] == pytest.approx(2 * MM)
    y, x = img.shape[0] // 2, img.shape[1] // 2
    assert tuple(img[y, x]) == (0, 0, 255)  # cyan over magenta: blue
    assert tuple(img[5, 5]) == (255, 255, 255)  # paper


def test_empty_document():
    with pytest.raises(ValueError):
        preview.render(vp.Document(), dpi=100)


@pytest.fixture
def ramp(tmp_path):
    img = np.zeros((80, 120, 3), np.uint8)
    img[:, :, 0] = np.linspace(0, 255, 120, dtype=np.uint8)  # blue ramp (BGR)
    path = tmp_path / "ramp.png"
    cv2.imwrite(str(path), img)
    return str(path)


def test_cli_writes_the_image_and_passes_the_drawing_on(ramp, tmp_path):
    out = tmp_path / "preview.png"
    doc = vpype_cli.execute(f"spiral_img --max_size 120 '{ramp}' pen_preview --dpi 96 '{out}'")
    assert len(doc.layers[1]) == 1  # unchanged
    img = cv2.imread(str(out))
    assert img.shape[:2] == (80, 120)
    assert img.min() < 128  # something was drawn


@pytest.mark.parametrize("command", ["flow_img -s 1", "spiral_img", "tsp_img -s 1",
                                     "squiggle_img", "circles_img", "waves_img",
                                     "halftone_img", "hilbert_img", "contour_img"])
def test_drawing_commands_record_the_pen(command, ramp):
    doc = vpype_cli.execute(f"{command} --max_size 60 --pen 0.4mm '{ramp}'")
    for lc in doc.layers.values():
        assert lc.property(vp.METADATA_FIELD_PEN_WIDTH) == pytest.approx(0.4 * MM)
    plain = vpype_cli.execute(f"{command} --max_size 60 '{ramp}'")
    assert all(lc.property(vp.METADATA_FIELD_PEN_WIDTH) is None for lc in plain.layers.values())


@pytest.mark.parametrize("command", ["flow_img -s 1", "squiggle_img", "halftone_img"])
def test_cmyk_layers_get_ink_colours(command, ramp):
    doc = vpype_cli.execute(f"{command} --cmyk --max_size 60 '{ramp}'")
    colours = [doc.layers[lid].property(vp.METADATA_FIELD_COLOR) for lid in sorted(doc.layers)]
    assert [str(c) for c in colours] == ["#00ffff", "#ff00ff", "#ffff00", "#000000"]
