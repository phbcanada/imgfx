"""Every built-in template in templates/ is valid and evaluates."""

import numpy as np
import pytest

from imgfx import document
from imgfx.algorithms import Algorithm, discover
from imgfx.graph import AlgoStage, Evaluator, FileStage, StageCache
from tests.test_ml import weights_cached

ALGORITHMS = {a.id: a for a in discover() if isinstance(a, Algorithm)}
TEMPLATES = document.list_templates([(document.builtin_templates_dir(), True)])


def test_there_are_built_in_templates():
    assert len(TEMPLATES) >= 10
    assert len({t.name for t in TEMPLATES}) == len(TEMPLATES)


@pytest.mark.parametrize("info", TEMPLATES, ids=lambda t: t.name)
def test_template_is_valid(info):
    doc = document.load(info.path)
    assert doc.kind == "template" and doc.name and doc.description
    p = doc.pipeline
    assert p.update_algorithms(ALGORITHMS) == []  # every algorithm exists and every value is valid as saved
    for s in p.stages:
        if isinstance(s, FileStage):
            assert s.path is None and s.slot
            continue
        alg = ALGORITHMS[s.algorithm]
        for k, src in enumerate(s.inputs):
            assert src is not None, f"{alg.name}: input {alg.inputs[k]!r} not connected"
            assert p.compatible(alg.types[k], src, ALGORITHMS), f"{alg.name}: input {alg.inputs[k]!r}"
    assert "abs_path" not in info.path.read_text()


def _models(p):
    """Model names the template's algorithms load (their MODEL constant)."""
    return {ALGORITHMS[s.algorithm].run.__globals__.get("MODEL") for s in p.stages if isinstance(s, AlgoStage)} - {None}


@pytest.mark.parametrize("info", TEMPLATES, ids=lambda t: t.name)
def test_template_evaluates(info, tmp_path, write_img):
    p = document.apply_template(document.load(info.path))
    p.update_algorithms(ALGORITHMS)
    missing = [m for m in _models(p) if not weights_cached(m)]
    if missing:
        pytest.skip(f"needs the ml extra and cached weights for {missing}")
    rng = np.random.default_rng(0)
    for i, sid in enumerate(p.empty_slots()):
        y, x = np.mgrid[0:48, 0:64]
        img = np.stack([x * 4, y * 5, (x + y) * 2], -1) + rng.integers(0, 40, (48, 64, 3))
        p.set_path(sid, write_img(tmp_path / f"slot{i}.png", np.clip(img, 0, 255).astype(np.uint8)))
    p.set_canvas_size(240, 240)  # without files; keeps slow generators quick
    snap = p.snapshot()
    run = frozenset(s.id for s in snap.stages if isinstance(s, AlgoStage) and not ALGORITHMS[s.algorithm].live)
    result = Evaluator(ALGORITHMS, StageCache(), max_long_side=64, cache_dir=tmp_path / "proxies").evaluate(
        snap, p.output_id(), run)
    assert np.isfinite(result.array).all()
    assert result.array.shape[:2] == ((48, 64) if p.snapshot().canvas_file() else (64, 64))
