"""imager_gui: parameter forms, command lines and the pipeline hand-over."""
import os
import time

import pytest

vp = pytest.importorskip("vpype")
vpype_cli = pytest.importorskip("vpype_cli")

from vpype_flow_imager import gui  # noqa: E402

IMAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "examples", "coffee.jpg")


def test_every_drawing_command_gets_a_form():
    specs = gui.command_specs()
    assert set(specs) == set(gui.COMMANDS)
    for name, form in specs.items():
        names = [s.name for s in form]
        assert "layer" not in names  # imager_gui's own --layer decides
        assert {"width", "pen", "max_size"} <= set(names), name
        assert all(s.opt.startswith("--") for s in form)
    kinds = {s.name: s.kind for s in specs["halftone_img"]}
    assert kinds["style"] == kinds["grid"] == "choice" and kinds["cmyk"] == "flag"
    field_type = next(s for s in specs["flow_img"] if s.name == "field_type")
    assert field_type.choices == ["noise", "curl_noise"]  # vpype's own ChoiceType


def test_command_line_keeps_only_changed_values():
    specs = gui.command_specs()
    sp = specs["spiral_img"]
    defaults = {s.name: s.default for s in sp}
    assert gui.command_line("spiral_img", sp, defaults, "a.jpg") == "spiral_img a.jpg"
    changed = dict(defaults, pitch="6", cover=True, gamma="1.0", width=" 20cm ")
    assert gui.command_line("spiral_img", sp, changed, "my photo.jpg") == \
        "spiral_img --pitch 6 --cover --width 20cm 'my photo.jpg'"


def test_command_line_special_options():
    specs = gui.command_specs()
    # the preview seed is always passed, so redraws stay comparable
    assert gui.command_line("tsp_img", specs["tsp_img"], {}, "a.jpg") == "tsp_img --seed 1 a.jpg"
    # --occlude/--no_occlude: turning the flag off gives the negative option
    assert gui.command_line("waves_img", specs["waves_img"], {"occlude": False}, "a.jpg") == \
        "waves_img --no_occlude a.jpg"
    # two-value options become two arguments
    assert gui.command_line("circles_img", specs["circles_img"], {"center": "0.6 0.4"},
                            "a.jpg") == "circles_img --center 0.6 0.4 a.jpg"


@pytest.mark.parametrize("name", list(gui.COMMANDS))
def test_default_command_lines_run(name):
    specs = gui.command_specs()[name]
    values = {s.name: s.default for s in specs}
    values["max_size"] = "80"  # keep it quick
    doc = vpype_cli.execute(gui.command_line(name, specs, values, IMAGE))
    assert doc.length() > 0


def _fake_window(result, cmdline):
    def run_window(filename, command):
        # a nested pipeline, as the window runs, leaves vpype's state unset
        vpype_cli.execute("rect 0 0 1 1")
        return result, cmdline
    return run_window


def test_ok_adds_the_drawing_and_the_pipeline_goes_on(monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("vpype_viewer")
    from vpype_flow_imager import gui_window
    drawn = vpype_cli.execute(f"spiral_img --max_size 80 --cmyk '{IMAGE}'")
    monkeypatch.setattr(gui_window, "run_window", _fake_window(drawn, "spiral_img ..."))
    # `translate` after imager_gui needs the pipeline's state to have survived
    doc = vpype_cli.execute(f"imager_gui -l 3 '{IMAGE}' translate 1 0")
    assert sorted(doc.layers) == [3, 4, 5, 6]
    assert str(doc.layers[3].property(vp.METADATA_FIELD_COLOR)) == "#00ffff"  # kept
    assert doc.page_size == drawn.page_size


def test_cancel_leaves_the_pipeline_unchanged(monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("vpype_viewer")
    from vpype_flow_imager import gui_window
    monkeypatch.setattr(gui_window, "run_window", _fake_window(None, ""))
    doc = vpype_cli.execute(f"rect 0 0 10 10 imager_gui '{IMAGE}' translate 1 0")
    assert list(doc.layers) == [1] and len(doc.layers[1]) == 1


def test_window_redraws_offscreen():
    """The window itself, without a display (no OpenGL: the viewer stays blank)."""
    pytest.importorskip("PySide6")
    pytest.importorskip("vpype_viewer")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(["vpype"])
    from vpype_flow_imager.gui_window import ImagerWindow

    def wait(cond, timeout=60):
        t = time.time()
        while not cond() and time.time() - t < timeout:
            app.processEvents()
            time.sleep(0.02)
        return cond()

    w = ImagerWindow(IMAGE, "spiral_img")
    w.widgets["max_size"].setText("100")
    assert wait(lambda: w.result is not None and "--max_size 100" in w.result_cmd)
    w.widgets["pitch"].setText("8")
    assert wait(lambda: "--pitch 8" in w.result_cmd and not w._busy)
    w.widgets["amplitude"].setText("abc")
    assert wait(lambda: w.status.text().startswith("Error"))
    assert "--pitch 8" in w.result_cmd  # the last good drawing is kept
    w.cmd_box.setCurrentText("waves_img")
    assert wait(lambda: w.result_cmd.startswith("waves_img"))
    w.close()
