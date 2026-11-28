"""The result viewer's zoom: between the fit size and 100 %, double-click toggling them."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from imgfx.gui.viewer import Viewer  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def viewer(app, w, h):
    v = Viewer()
    v.resize(400, 300)
    v.show()
    app.processEvents()
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(0x808080)
    v.set_image(image)
    return v


def test_zoom_stays_between_fit_and_100_percent(app):
    v = viewer(app, 2000, 1000)
    fitted = v.zoom()
    assert fitted == pytest.approx(v.fit_zoom()) and fitted < 1
    v._zoom_by(100, QPointF(200, 150))
    assert v.zoom() == pytest.approx(1.0)
    v._zoom_by(0.001, QPointF(200, 150))
    assert v.zoom() == pytest.approx(fitted) and v._fit_mode
    v.close()


def test_a_small_image_is_shown_at_100_percent(app):
    v = viewer(app, 50, 40)
    assert v.zoom() == pytest.approx(1.0)
    v._zoom_by(0.5)
    assert v.zoom() == pytest.approx(1.0)
    v.close()


def test_double_click_zooms_to_100_percent_at_the_click_and_back_to_fit(app):
    v = viewer(app, 2000, 1000)
    fitted = v.zoom()
    click = QPoint(300, 150)
    under = v.mapToScene(click)
    QTest.mouseDClick(v.viewport(), Qt.MouseButton.LeftButton, pos=click)
    assert v.zoom() == pytest.approx(1.0)
    after = v.mapToScene(click)
    assert abs(after.x() - under.x()) < 2 and abs(after.y() - under.y()) < 2
    QTest.mouseDClick(v.viewport(), Qt.MouseButton.LeftButton, pos=click)
    assert v.zoom() == pytest.approx(fitted)
    v.close()


def test_zoom_steps_go_to_multiples_of_10_percent_within_the_limits(app):
    v = viewer(app, 2000, 1000)
    fitted = v.zoom()  # 400 / 2000 = 20 %, times the device pixel ratio
    seen = []
    for _ in range(12):
        v.zoom_step(1)
        seen.append(round(v.zoom() * 100, 3))
    assert seen[-1] == 100 and all(z % 10 == 0 for z in seen) and seen == sorted(seen)
    v.zoom_step(-1)
    assert v.zoom() == pytest.approx(0.9)
    for _ in range(12):
        v.zoom_step(-1)
    assert v.zoom() == pytest.approx(fitted) and v._fit_mode
    v.close()
