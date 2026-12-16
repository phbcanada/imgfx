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


def _wheel(widget):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    pos = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(pos, QPointF(widget.mapToGlobal(pos.toPoint())), QPoint(0, -120), QPoint(0, -120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(widget, event)


def test_the_wheel_scrolls_past_sliders_and_unfocused_spin_boxes(app):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(box)
    slider = _ParamEditor(_parse_param("a", {"type": "float", "default": 0.5, "min": 0, "max": 1}, []))
    spin = _ParamEditor(_parse_param("b", {"type": "float", "default": 0.5}, []))
    for e in (slider, spin):
        e.set_value(0.5)
        lay.addWidget(e)
    lay.addSpacing(3000)
    area = QtWidgets.QScrollArea()
    area.setWidget(box)
    area.resize(300, 200)
    area.show()
    app.processEvents()
    s, sp = slider.findChild(QtWidgets.QSlider), spin.findChild(QtWidgets.QDoubleSpinBox)
    before = s.value(), sp.value()
    for w in (s, sp):
        _wheel(w)
    assert (s.value(), sp.value()) == before
    assert area.verticalScrollBar().value() > 0
    sp.setFocus()  # a focused spin box takes the wheel
    if sp.hasFocus():
        _wheel(sp)
        assert sp.value() != before[1]
    area.close()


def test_angle_dial_points_where_it_is_dragged_and_wraps(app):
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest
    from imgfx.gui.param_panel import AngleDial

    dial = AngleDial(-180, 180, 1.0)
    seen = []
    dial.value_changed.connect(seen.append)
    c = dial.SIZE / 2
    QTest.mouseClick(dial, Qt.MouseButton.LeftButton, pos=QPointF(c, c - 20).toPoint())   # straight up
    assert seen[-1] == 90
    QTest.mouseClick(dial, Qt.MouseButton.LeftButton, pos=QPointF(c + 20, c + 20).toPoint())  # down right
    assert seen[-1] == -45
    QTest.keyClick(dial, Qt.Key.Key_Up)
    assert seen[-1] == -44
    half = AngleDial(-90, 90, 1.0)                 # part of a turn: stops at the nearer end
    half.value_changed.connect(seen.append)
    QTest.mouseClick(half, Qt.MouseButton.LeftButton, pos=QPointF(c - 20, c - 2).toPoint())  # left, a bit up
    assert seen[-1] == 90


def test_angles_share_a_row_and_points_have_a_pick_button(app):
    from imgfx.algorithms import Algorithm, discover
    from imgfx.gui.param_panel import AngleDial, ParamPanel

    alg = next(a for a in discover() if isinstance(a, Algorithm) and a.id == "wrap_solid")
    panel = ParamPanel()
    panel.build(alg, alg.defaults())
    dials = panel.findChildren(AngleDial)
    assert len(dials) == 5                         # yaw, pitch, roll; light direction, elevation
    rows = {d.parentWidget().parentWidget() for d in dials}
    assert len(rows) == 2                           # two rows: three, then two
    seen, picks = [], []
    panel.value_changed.connect(lambda n, v: seen.append((n, v)))
    panel.point_pick_toggled.connect(lambda n, on: picks.append((n, on)))
    pick = next(b for b in panel.findChildren(QtWidgets.QToolButton) if "Pick" in b.text())
    pick.click()
    assert picks == [("center", True)]
    panel.set_point_picking(None)
    assert not pick.isChecked() and picks == [("center", True)]   # shown off, no signal
    spin = panel._editors["center"]._xy[0]
    spin.setValue(0.25)
    assert seen[-1] == ("center", (0.25, 0.5))
    panel.set_value("center", (0.75, 0.125))
    assert spin.value() == 0.75 and seen[-1] == ("center", (0.25, 0.5))


@pytest.mark.parametrize("typed, expected", [("-0.2", -0.2), ("-1", -0.5), ("-0.6", -0.5), ("3", 1.5), ("0.25", 0.25)])
def test_point_boxes_take_any_typed_number_and_clamp_it(app, typed, expected):
    # Qt's spin boxes drop a keystroke that leaves the range: with bounds of −0.5 to
    # 1.5, typing "-1" left "-" and nothing could be entered.
    from PySide6.QtTest import QTest

    spec = _parse_param("center", {"type": "point", "default": [0.5, 0.5]}, [])
    ed = _ParamEditor(spec)
    seen = []
    ed.changed.connect(seen.append)
    spin = ed._xy[0]
    spin.show()
    spin.selectAll()
    QTest.keyClicks(spin, typed)
    assert spin.lineEdit().text() == typed            # every keystroke kept
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert spin.value() == pytest.approx(expected)
    assert seen and seen[-1][0] == pytest.approx(expected)


def test_number_boxes_clamp_typed_values_with_a_suffix(app):
    from PySide6.QtTest import QTest

    from imgfx.gui.param_panel import ClampingSpinBox

    spin = ClampingSpinBox()
    spin.setRange(1, 64)
    spin.setSuffix(" px")
    spin.setValue(10)
    spin.show()
    spin.selectAll()
    QTest.keyClicks(spin, "100")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert spin.value() == 64
