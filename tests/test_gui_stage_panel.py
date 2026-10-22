"""The stage panel must not delete an input drop-down while that drop-down's signal runs."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from imgfx.graph import Pipeline  # noqa: E402
from imgfx.gui.stage_panel import StagePanel  # noqa: E402
from tests.test_graph import algos  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_changing_an_input_rebuilds_without_deleting_the_sender(app, tmp_path):
    found, _ = algos()
    p = Pipeline()
    f = p.add_file(tmp_path / "a.png")
    e = p.add_algorithm(found["edges"], found)
    u = p.add_algorithm(found["push"], found)
    panel = StagePanel()
    panel.show_stage(p, u, found)
    combo = panel.findChildren(QtWidgets.QComboBox)[0]
    seen = []

    def rebuild(index, source):  # what the main window does: edit, then show the stage again
        p.set_input(u, index, source)
        panel.show_stage(p, u, found)
        seen.append(combo.objectName())  # raises if the combo was already deleted

    panel.input_changed.connect(rebuild)
    combo.setCurrentIndex(0)  # "—"
    assert seen == [""] and p.stage(u).inputs[0] is None
    app.processEvents()
