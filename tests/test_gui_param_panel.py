"""Parameter editors: the seed spin box with its dice button, the color swatch, and the range slider."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from imgfx.algorithms import _parse_param  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from imgfx.gui.param_panel import RangeSlider, _ParamEditor  # noqa: E402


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


def _range_editor(**extra):
    spec = _parse_param("band", {"type": "range", "default": [20.0, 80.0], "min": 0.0, "max": 100.0,
                                 "step": 1.0, **extra}, [])
    editor = _ParamEditor(spec)
    editor.resize(300, 60)
    editor.set_value([20.0, 80.0])
    return editor, editor.findChild(RangeSlider)


def test_range_editor_shows_both_ends_and_emits_tuples(app):
    editor, slider = _range_editor()
    assert slider.values() == (20, 80)
    assert "20 – 80" in [w.text() for w in editor.findChildren(QtWidgets.QLabel)]
    seen = []
    editor.changed.connect(seen.append)
    slider._move(0, 35)
    slider._move(1, 60)
    assert seen == [(35.0, 80.0), (35.0, 60.0)]
    assert "35 – 60" in [w.text() for w in editor.findChildren(QtWidgets.QLabel)]


def test_range_thumbs_cannot_cross_and_double_click_resets(app):
    editor, slider = _range_editor()
    seen = []
    editor.changed.connect(seen.append)
    slider._move(0, 95)               # the low thumb stops at the high one
    assert slider.values() == (80, 80) and seen[-1] == (80.0, 80.0)
    slider._move(1, 10)               # and the high one at the low one
    assert slider.values() == (80, 80)
    slider.double_clicked.emit()
    assert seen[-1] == (20.0, 80.0) and slider.values() == (20, 80)


def test_range_slider_drags_the_nearer_thumb(app):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    editor, slider = _range_editor()
    editor.show()
    y = slider.height() // 2
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider._x(10)), y))
    assert slider.values() == (10, 80)     # nearer the low thumb
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider._x(70)), y))
    assert slider.values() == (10, 70)     # nearer the high thumb
    editor.hide()
