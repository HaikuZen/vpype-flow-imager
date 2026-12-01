"""The imager_gui window: a parameter form next to vpype's viewer.

Needs PySide6 and vpype_viewer (`pip install 'vpype[all]'`, as for `vpype show`).
"""
import threading
import time

import vpype_cli
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialogButtonBox,
                               QFormLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
                               QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)
from vpype_viewer import QtViewer

from .gui import COMMANDS, command_line, command_specs

DEBOUNCE_MS = 400  # wait this long after the last change before redrawing


def _stats(document):
    n_paths = sum(len(lc) for lc in document.layers.values())
    n_segments = sum(int(len(line)) - 1 for lc in document.layers.values() for line in lc)
    return f"{len(document.layers)} layer(s), {n_paths} path(s), {n_segments} segments"


class ImagerWindow(QMainWindow):
    # (generation, document or None, error message or "", seconds)
    rendered = Signal(int, object, str, float)

    def __init__(self, filename, command="flow_img"):
        super().__init__()
        self.filename = filename
        self.specs = command_specs()
        self.values = {name: {s.name: s.default for s in specs}
                       for name, specs in self.specs.items()}
        self.result = None       # the last drawing that rendered without error
        self.result_cmd = ""     # ... and its command line
        self._gen = 0            # numbers the renders, to drop stale results
        self._busy = False
        self._pending = False

        self.setWindowTitle(f"imager_gui - {filename}")

        # --- left: command, its parameters, command line, status, OK/Cancel
        left = QWidget()
        lay = QVBoxLayout(left)
        self.cmd_box = QComboBox()
        self.cmd_box.addItems(list(COMMANDS))
        lay.addWidget(QLabel("Command"))
        lay.addWidget(self.cmd_box)
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)
        lay.addWidget(self.form_area, 1)
        reset = QPushButton("Reset to defaults")
        reset.clicked.connect(self._reset)
        lay.addWidget(reset)
        lay.addWidget(QLabel("Command line"))
        self.cmdline = QPlainTextEdit(readOnly=True)
        self.cmdline.setFont(QFont("monospace"))
        self.cmdline.setMaximumHeight(64)
        lay.addWidget(self.cmdline)
        self.status = QLabel(wordWrap=True)
        lay.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.close)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        lay.addWidget(buttons)

        # --- right: vpype's viewer, as in `vpype show`
        self.viewer = QtViewer()
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 900])
        self.setCentralWidget(splitter)

        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self._render)
        self.rendered.connect(self._on_rendered)
        self.cmd_box.currentTextChanged.connect(self._command_changed)
        if command in COMMANDS:
            self.cmd_box.setCurrentText(command)
        self._command_changed(self.cmd_box.currentText())

    # ---- the form
    def _command_changed(self, name):
        form_widget = QWidget()
        form = QFormLayout(form_widget)
        self.widgets = {}
        for spec in self.specs[name]:
            value = self.values[name][spec.name]
            if spec.kind == "flag":
                w = QCheckBox()
                w.setChecked(bool(value))
                w.toggled.connect(self._changed)
            elif spec.kind == "choice":
                w = QComboBox()
                w.addItems(spec.choices)
                w.setCurrentText(str(value))
                w.currentTextChanged.connect(self._changed)
            else:
                w = QLineEdit(str(value))
                w.setPlaceholderText("default")
                w.textChanged.connect(self._changed)
            w.setToolTip(spec.help)
            label = QLabel(spec.opt)
            label.setToolTip(spec.help)
            form.addRow(label, w)
            self.widgets[spec.name] = w
        self.form_area.setWidget(form_widget)
        self._changed()

    def _read_form(self):
        name = self.cmd_box.currentText()
        for spec in self.specs[name]:
            w = self.widgets[spec.name]
            if isinstance(w, QCheckBox):
                self.values[name][spec.name] = w.isChecked()
            elif isinstance(w, QComboBox):
                self.values[name][spec.name] = w.currentText()
            else:
                self.values[name][spec.name] = w.text()

    def _current_command_line(self):
        name = self.cmd_box.currentText()
        return command_line(name, self.specs[name], self.values[name], self.filename)

    def _changed(self, *_):
        self._read_form()
        self.cmdline.setPlainText(self._current_command_line())
        self._timer.start()

    def _reset(self):
        name = self.cmd_box.currentText()
        self.values[name] = {s.name: s.default for s in self.specs[name]}
        self._command_changed(name)

    # ---- rendering, in a worker thread
    def _render(self):
        if self._busy:
            self._pending = True  # render again with the latest values when done
            return
        self._busy = True
        self._gen += 1
        cmd = self._current_command_line()
        self.status.setText("Drawing...")
        self.status.setStyleSheet("")
        threading.Thread(target=self._work, args=(self._gen, cmd), daemon=True).start()

    def _work(self, gen, cmd):
        t0 = time.perf_counter()
        try:
            doc, err = vpype_cli.execute(cmd), ""
        except Exception as e:  # click errors carry a readable message
            fmt = getattr(e, "format_message", None)
            doc, err = None, (fmt() if fmt else f"{type(e).__name__}: {e}")
        self.rendered.emit(gen, (doc, cmd), err, time.perf_counter() - t0)

    def _on_rendered(self, gen, payload, err, seconds):
        self._busy = False
        doc, cmd = payload
        if err:
            self.status.setText(f"Error: {err}")
            self.status.setStyleSheet("color: #c00")
        elif gen == self._gen:
            self.result, self.result_cmd = doc, cmd
            self.viewer.set_document(doc)
            self.status.setText(f"{_stats(doc)} - drawn in {seconds:.1f} s")
            self.status.setStyleSheet("")
        if self._pending:
            self._pending = False
            self._render()

    # ---- closing
    def _ok(self):
        self.accepted = True
        self.close()

    accepted = False


def run_window(filename, command="flow_img"):
    """Show the window until it is closed. Returns (document, command line) after
    OK, or (None, "") when cancelled (or when nothing could be drawn)."""
    app = QApplication.instance()
    if not app or not isinstance(app, QApplication):
        app = QApplication(["vpype"])
        # vpype's viewer keeps its settings (units, pen width...) under these names
        app.setOrganizationName("abey79")
        app.setOrganizationDomain("abey79.github.io")
        app.setApplicationName("vpype")
    window = ImagerWindow(filename, command)
    sz = app.primaryScreen().availableSize()
    window.resize(int(sz.width() * 0.85), int(sz.height() * 0.8))
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    window.show()
    app.exec()
    if window.accepted and window.result is not None:
        return window.result, window.result_cmd
    return None, ""
