"""Parameter editors: the seed spin box with its dice button, and the color swatch."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from imgfx.algorithms import _parse_param  # noqa: E402
from imgfx.gui.param_panel import _ParamEditor  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_dice_picks_a_new_seed(app):
    spec = _parse_param("seed", {"type": "seed", "default": 3}, [])
    editor = _ParamEditor(spec)
    editor.set_value(3)
    seen = []
    editor.changed.connect(seen.append)
    spin = editor.findChild(QtWidgets.QSpinBox)
    assert spin.value() == 3 and spin.maximum() == 2**31 - 1
    for _ in range(3):
        editor.findChild(QtWidgets.QToolButton).click()
    assert seen and all(isinstance(v, int) for v in seen) and seen[-1] == spin.value()


def test_color_editor_shows_picks_and_resets(app):
    from PySide6.QtGui import QColor

    spec = _parse_param("tint", {"type": "color", "default": [1.0, 0.5, 0.0]}, [])
    editor = _ParamEditor(spec)
    editor.set_value([1.0, 0.5, 0.0])
    labels = [w.text() for w in editor.findChildren(QtWidgets.QLabel)]
    assert "#ff8000" in labels
    seen = []
    editor.changed.connect(seen.append)
    editor.pick(QColor("#0000ff"))
    assert seen[-1] == (0.0, 0.0, 1.0)
    assert "#0000ff" in [w.text() for w in editor.findChildren(QtWidgets.QLabel)]
    reset = [b for b in editor.findChildren(QtWidgets.QToolButton) if b.text() == "↺"][0]
    reset.click()
    assert seen[-1] == (1.0, 0.5, 0.0)
