"""The seed editor: a spin box and a dice button that picks a new seed."""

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
