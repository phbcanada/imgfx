"""The colour picker: clicks on the viewer set a stage's values through its pick()."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    from imgfx.gui import main_window
    org, name = QCoreApplication.organizationName(), QCoreApplication.applicationName()
    QCoreApplication.setOrganizationName("imgfx-pytest")
    QCoreApplication.setApplicationName("imgfx-pytest")
    QSettings().clear()
    monkeypatch.setenv("IMGFX_TEMPLATES_DIR", str(tmp_path / "templates"))
    monkeypatch.setenv("IMGFX_CACHE_DIR", str(tmp_path / "cache"))
    w = main_window.MainWindow(max_long_side=64)
    yield w
    w._modified = False
    w.close()
    QSettings().clear()
    QCoreApplication.setOrganizationName(org)
    QCoreApplication.setApplicationName(name)


def wait_for(cond, seconds=30):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture
def red_green(tmp_path, write_img):
    img = np.zeros((32, 48, 3), np.uint8)
    img[:, :24] = (200, 30, 30)     # red on the left
    img[:, 24:] = (40, 170, 60)     # green on the right
    return str(write_img(tmp_path / "rg.png", img))


def test_picking_sets_and_extends_range_mask(window, red_green):
    w = window
    w.add_file(red_green)
    w.add_algorithm("range_mask")
    sid = w._selected()
    assert w.pipeline.stage(sid).algorithm == "range_mask"
    assert w.stage_panel.can_pick()

    w.set_picking(True)
    assert w.viewer.is_picking() and w._pick_act.isChecked()
    wait_for(lambda: w._pick_view is not None)        # the viewer shows the file, not the mask
    assert "picking for stage 2" in w.viewing_label.text()

    w.viewer.picked.emit(0.2, 0.5, False)             # red
    v = w.pipeline.stage(sid).values
    assert v["hue_width"] == 30 and (v["hue"] < 50 or v["hue"] > 340)
    red_light = v["lightness"]

    w.viewer.picked.emit(0.8, 0.5, True)              # Shift: add the green
    v = w.pipeline.stage(sid).values
    assert v["hue_width"] > 90                        # the shorter arc from red to green
    assert v["lightness"][0] <= red_light[0] and v["lightness"][1] >= red_light[1]

    w.set_picking(False)
    assert not w.viewer.is_picking() and not w._pick_act.isChecked()


def test_selecting_another_stage_stops_picking(window, red_green):
    w = window
    w.add_file(red_green)
    w.add_algorithm("range_mask")
    w.set_picking(True)
    assert w._picking is not None
    file_id = w.pipeline.stages[0].id
    w.stage_list.refresh(w.pipeline, w.algorithms, w._thumbs, w._notes, file_id)
    w._on_selected(file_id)
    assert w._picking is None and not w.viewer.is_picking()


def test_no_picker_for_algorithms_without_pick(window, red_green):
    w = window
    w.add_file(red_green)
    w.add_algorithm("edges")
    assert not w.stage_panel.can_pick()
    w.set_picking(True)
    assert w._picking is None and not w.viewer.is_picking()
