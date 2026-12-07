"""Thin Edges: crest lines of a scalar, non-maximum suppression and hysteresis."""

import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


def load(name):
    a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


@pytest.fixture(scope="module")
def thin():
    return load("thin_edges")


DEFAULTS = dict(find="ridges", smooth=2.0, thresholds=(0.05, 0.2), min_length=0.0, width=2.0, softness=0.0, strength=False)


def run(alg, field, at=1.0, **values):
    return evaluate(alg, [field], {**DEFAULTS, **values}, at)


def ridge(x0, amplitude=1.0, size=(40, 160), sigma=4.0):
    """A vertical Gaussian ridge centred at x0 (pixel-index coordinates)."""
    x = np.arange(size[1], dtype=np.float32)
    return np.tile(amplitude * np.exp(-0.5 * ((x - x0) / sigma) ** 2), (size[0], 1)).astype(np.float32)


def centroid(row):
    x = np.arange(row.size)
    return float((row * x).sum() / row.sum())


def test_line_on_crest_at_subpixel_position(thin):
    for x0 in (60.0, 60.3, 80.7):
        out = run(thin, ridge(x0), width=4.0)
        assert out.dtype == np.float32 and out.shape == (40, 160)
        assert 0 <= out.min() and out.max() <= 1
        row = out[20]
        assert abs(centroid(row) - x0) < 0.15
        assert abs(row.sum() - 4.0) < 0.3      # as wide as asked
        assert row[: int(x0) - 4].max() == 0 and row[int(x0) + 5 :].max() == 0


def test_valleys(thin):
    x = np.arange(160, dtype=np.float32)
    v = np.tile(np.clip(np.abs(x - 70.4) / 40, 0, 1), (40, 1)).astype(np.float32)
    out = run(thin, v, find="valleys")
    assert abs(centroid(out[20]) - 70.4) < 0.2
    assert run(thin, v, find="ridges").max() == 0  # a V has no crest


def test_hysteresis(thin):
    # A strong ridge, a separate weak one, and a ridge that fades from strong to weak.
    f = np.zeros((120, 200), np.float32)
    f[:, :] = ridge(40, 0.5, (120, 200))
    f += ridge(150, 0.1, (120, 200))
    out = run(thin, f)
    assert out[:, 35:46].max() == 1 and out[:, 145:156].max() == 0
    fading = ridge(100, 1.0, (120, 200)) * np.linspace(0.5, 0.1, 120, dtype=np.float32)[:, None]
    out = run(thin, fading)
    assert (out[:, 95:106].max(axis=1) == 1)[4:-4].all()   # the weak end stays, joined to the strong one
    out = run(thin, fading, thresholds=(0.25, 0.4))
    assert out[100:, 95:106].max() == 0 and out[:40, 95:106].max() == 1


def test_min_length(thin):
    f = np.zeros((200, 120), np.float32)
    x = np.arange(120, dtype=np.float32)
    profile = np.exp(-0.5 * ((x - 60) / 4) ** 2)
    f[20:40] = profile        # 20 px long
    f[80:190] = profile       # 110 px long
    kept = run(thin, f, min_length=50.0)
    assert kept[25:35].max() == 0 and kept[100:170].max() == 1
    assert run(thin, f)[25:35].max() == 1


def test_flat_and_strength(thin):
    assert run(thin, np.full((30, 30), 0.7, np.float32)).max() == 0
    assert run(thin, np.zeros((30, 30), np.float32)).max() == 0
    out = run(thin, ridge(60, 0.4), strength=True, width=4.0)
    assert abs(out.max() - 0.4) < 0.02


def test_edges_of_soft_step_same_at_every_scale(thin):
    """Edges → Thin Edges puts the line at the same place on the canvas at full and half scale."""
    edges = load("edges")
    positions = []
    for size, at in ((400, 1.0), (200, 0.5)):
        x = np.arange(size, dtype=np.float32) + 0.5           # pixel centres
        ramp = np.clip((x - size / 2) / (8 * at) + 0.5, 0, 1)  # a soft step 8 px (at full scale) wide
        img = np.ascontiguousarray(np.broadcast_to(ramp[None, :, None], (40, size, 3)), dtype=np.float32)
        e = evaluate(edges, [img], dict(blur=4.0, strength=2.0, threshold=0.0), at)
        row = run(thin, e, at, width=4.0)[20]
        assert abs(row.sum() - max(4.0 * at, 1.0)) < 0.3
        positions.append((centroid(row) + 0.5) / size)       # fraction of the canvas width
        assert abs(positions[-1] - 0.5) < 8 / 400              # within the soft step
    assert abs(positions[0] - positions[1]) < 0.3 / 400


def test_softness(thin):
    solid = run(thin, ridge(60.0), width=8.0)[20]
    soft = run(thin, ridge(60.0), width=8.0, softness=1.0)[20]
    half = run(thin, ridge(60.0), width=8.0, softness=0.5)[20]
    assert solid[57:64].min() == 1                            # solid core
    assert soft[60] > 0.97 and soft[57] < 0.75 and soft[63] < 0.75
    assert np.all(np.diff(soft[60:68]) <= 0) and np.all(np.diff(soft[52:61]) >= 0)  # rolls off from the centre
    assert abs(centroid(soft) - 60.0) < 0.1
    assert soft.sum() < half.sum() < solid.sum()
    assert abs(soft.sum() - (8.0 / 2 + 0.5)) < 0.3            # about half as heavy
