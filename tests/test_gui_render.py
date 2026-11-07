"""Full render from the main window: the subprocess runner, progress and sidecars."""

import json
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QCoreApplication  # noqa: E402

from tests.test_gui_documents import app, photo, window  # noqa: F401,E402


def wait_for(cond, seconds=60):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.01)


def test_render_writes_files_and_sidecar_reopens(window, photo, tmp_path):
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    progress, outcomes = [], []
    w.renderer.progress.connect(lambda d, t, label: progress.append(label))
    w.renderer.finished.connect(lambda outcome, event: outcomes.append(outcome))
    out = tmp_path / "out" / "render.exr"
    out.parent.mkdir()
    w.start_render(out, out.with_suffix(".png"))
    assert w.renderer.running() and w.render_bar._stack.currentIndex() == 1
    wait_for(lambda: outcomes)
    assert outcomes == ["done"], w.prompts["warnings"]
    assert "Stage 2 · Edges" in progress
    assert w.render_bar._stack.currentIndex() == 0
    assert out.exists() and out.with_suffix(".png").exists()
    sidecar = out.with_name("render.exr.json")
    assert json.loads(sidecar.read_text())["kind"] == "render"

    w.open_document(sidecar)
    assert w._doc_path is None and w._modified  # an untitled copy: Save asks where
    assert [s.id for s in w.pipeline.stages] == [1, 2]


def test_render_refuses_an_incomplete_pipeline(window):
    w = window()
    w.render_dialog()
    assert w.prompts["warnings"] and "no stages" in w.prompts["warnings"][-1]
    assert not w.renderer.running()


def test_render_failure_is_reported(window, photo, tmp_path):
    w = window()
    w.add_file(photo)
    outcomes = []
    w.renderer.finished.connect(lambda outcome, event: outcomes.append(event))
    w.start_render(tmp_path / "missing-folder" / "x" / "out.png")  # not EXR or TIFF
    wait_for(lambda: outcomes)
    assert outcomes[0]["event"] == "error" and "EXR" in outcomes[0]["message"]
    assert "EXR" in w.prompts["warnings"][-1]
