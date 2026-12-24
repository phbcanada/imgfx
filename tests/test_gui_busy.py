"""Busy feedback (spinner, Run button) and the O shortcut that marks the output stage."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from imgfx.graph import Evaluator, Pipeline, StageCache  # noqa: E402
from imgfx.gui import spinner as spinner_mod  # noqa: E402
from imgfx.gui.preview import PreviewController  # noqa: E402
from imgfx.gui.spinner import Spinner  # noqa: E402
from imgfx.gui.stage_panel import StagePanel  # noqa: E402
from tests.test_graph import algos  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_spinner_appears_only_for_slow_work(app):
    s = Spinner()
    s.set_busy(True)
    s.set_busy(False)  # quick work: never shown
    QTest.qWait(spinner_mod.SHOW_AFTER_MS + 100)
    assert not s.spinning
    s.set_busy(True)
    QTest.qWait(spinner_mod.SHOW_AFTER_MS + 100)
    assert s.spinning
    s.set_busy(False)
    assert not s.spinning


def test_run_button_shows_running(app, tmp_path):
    found, _ = algos()
    from tests.test_graph import make_alg
    found["slow"] = make_alg("slow", lambda image, ctx: image.copy(), ["image"], ["image"], live=False)
    p = Pipeline()
    p.add_file(tmp_path / "a.png")
    sid = p.add_algorithm(found["slow"], found)
    panel = StagePanel()
    panel.show_stage(p, sid, found)
    run = next(b for b in panel.findChildren(QtWidgets.QPushButton) if b.text() == "Run")
    panel.set_running(True)
    assert not run.isEnabled() and run.text() == "Running…"
    panel.set_running(False)
    assert run.isEnabled() and run.text() == "Run"


def test_preview_reports_busy_while_evaluating(app, tmp_path, write_img):
    found, _ = algos()
    p = Pipeline()
    p.add_file(write_img(tmp_path / "a.png", np.full((20, 30, 3), 100, np.uint8)))
    e = p.add_algorithm(found["edges"], found)
    ctrl = PreviewController(Evaluator(found, StageCache(), cache_dir=tmp_path))
    states, results = [], []
    ctrl.busy.connect(states.append)
    ctrl.rendered.connect(lambda r, t: results.append(r))
    ctrl.failed.connect(lambda e, t: results.append(e))
    ctrl.request(p.snapshot(), e)
    end = time.monotonic() + 5
    while time.monotonic() < end and not (results and states and states[-1] is False):
        app.processEvents()  # QTest.qWait doesn't deliver the worker's queued signals here
        time.sleep(0.01)
    assert results and states[0] is True and states[-1] is False


@pytest.fixture
def isolated_settings(app, monkeypatch):
    from imgfx.gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "_ask_save", lambda self, name: QtWidgets.QMessageBox.StandardButton.Discard)
    org, name = QCoreApplication.organizationName(), QCoreApplication.applicationName()
    QCoreApplication.setOrganizationName("imgfx-pytest")
    QCoreApplication.setApplicationName("imgfx-pytest")
    QSettings().clear()
    yield
    QSettings().clear()
    QCoreApplication.setOrganizationName(org)
    QCoreApplication.setApplicationName(name)


def test_o_marks_the_selected_stage_as_output(isolated_settings, tmp_path, write_img):
    from PySide6.QtGui import QAction

    from imgfx.gui.main_window import MainWindow
    w = MainWindow(max_long_side=64)
    try:
        w.add_file(str(write_img(tmp_path / "a.png", np.full((20, 30, 3), 100, np.uint8))))
        w.add_algorithm("edges")
        first, last = w.pipeline.stages[0].id, w.pipeline.stages[-1].id
        assert w.pipeline.output_id() == last
        w.node_view.refresh(w.pipeline, w.algorithms, {}, {}, first)
        assert w._viewed() == last  # the viewer shows the output, whichever stage is selected
        act = next(a for a in w.findChildren(QAction) if a.text() == "Make &Output Stage")
        assert act.shortcut().toString() == "O"
        assert w._feeds_output(first) and w._feeds_output(last)
        act.trigger()
        assert w.pipeline.output_id() == first and w._viewed() == first
        assert not w._feeds_output(last)  # Run on it now evaluates it on the side
        assert not any("Always Show" in a.text() for a in w.findChildren(QAction))
    finally:
        w.close()


def test_slow_stages_wait_for_run_only_when_asked(isolated_settings, app, tmp_path, write_img):
    from imgfx.gui.main_window import MainWindow
    from tests.test_graph import make_alg

    def wait(done):
        end = time.monotonic() + 5
        while time.monotonic() < end and not done():
            app.processEvents()
            time.sleep(0.01)
        assert done()

    calls = []

    def slow(image, amount, ctx):
        calls.append(amount)
        return image * amount

    w = MainWindow(max_long_side=64)
    try:
        assert not w._on_request_act.isChecked()  # off by default
        w.algorithms["slow"] = make_alg("slow", slow, ["image"], ["image"], live=False,
                                        params={"amount": {"type": "float", "default": 1.0}})
        w.add_file(str(write_img(tmp_path / "a.png", np.full((20, 30, 3), 100, np.uint8))))
        w.add_algorithm("slow")
        sid = w.pipeline.stages[-1].id
        wait(lambda: sid in w._thumbs)
        assert calls == [1.0] and w.stage_panel._run.isHidden()

        w._on_request_act.setChecked(True)
        assert not w.stage_panel._run.isHidden()
        w._on_value_changed("amount", 2.0)
        wait(lambda: w._notes.get(sid) == "needs Run")
        assert calls == [1.0]

        w._on_request_act.setChecked(False)
        assert sid not in w._notes and w.stage_panel._run.isHidden()
        wait(lambda: sid in w._thumbs)
        assert calls == [1.0, 2.0]
        w._on_request_act.setChecked(True)
    finally:
        w.close()
    again = MainWindow(max_long_side=64)
    try:
        assert again._on_request_act.isChecked()  # remembered
    finally:
        again.close()
