"""Distortions applied to fields: vector fields and labels moved by Displace, Advect,
Transform, Polar Remap, Tunnel and Fractal Fold, with their Vectors setting."""

import numpy as np
import pytest

from imgfx import algorithms, fields, warp
from imgfx.graph import Pipeline
from imgfx.pipeline import evaluate

DISTORTIONS = ["displace", "advect", "transform", "polar", "tunnel", "fractal_fold"]


def load(name):
    a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def swirl(h, w):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([np.sin(ys / 5) * 2, np.cos(xs / 7) * 2], axis=-1).astype(np.float32)


def segments(h, w):
    ys, xs = np.mgrid[0:h, 0:w]
    return (1 + xs // 8 + 10 * (ys // 8)).astype(np.int32)


def inputs_for(alg, image):
    h, w = image.shape[:2]
    return [image] + [swirl(h, w)] * (len(alg.inputs) - 1)


@pytest.mark.parametrize("name", DISTORTIONS)
@pytest.mark.parametrize("vectors", warp.VECTORS)
def test_vector_fields_stay_vector_fields(name, vectors):
    alg = load(name)
    field = swirl(40, 50)
    out = evaluate(alg, inputs_for(alg, field), {"vectors": vectors}, 1.0)
    assert fields.data_type(out) == "vector"
    assert np.isfinite(out).all()


@pytest.mark.parametrize("name", DISTORTIONS)
def test_labels_are_moved_whole(name):
    alg = load(name)
    labels = segments(40, 50)
    values = {"edges": "transparent"} if name in ("transform", "fractal_fold") else {}
    out = evaluate(alg, inputs_for(alg, labels), values, 1.0)
    assert fields.data_type(out) == "labels"
    assert set(np.unique(out)) <= set(np.unique(labels)) | {0}  # ids, never blends of them


def test_transform_turns_vectors_only_when_asked():
    alg = load("transform")
    field = np.zeros((40, 40, 2), np.float32)
    field[..., 0] = 1  # pointing right
    kept = evaluate(alg, [field], {"rotate": 90, "edges": "clamp"}, 1.0)
    turned = evaluate(alg, [field], {"rotate": 90, "edges": "clamp", "vectors": "turned"}, 1.0)
    np.testing.assert_allclose(kept[20, 20], [1, 0], atol=1e-4)
    np.testing.assert_allclose(turned[20, 20], [0, -1], atol=1e-4)  # counter-clockwise on screen: up


def test_transform_scales_vectors_only_when_asked():
    alg = load("transform")
    field = np.zeros((40, 40, 2), np.float32)
    field[..., 1] = 1
    scaled = evaluate(alg, [field], {"scale": 0.5, "edges": "clamp", "vectors": "scaled"}, 1.0)
    turned = evaluate(alg, [field], {"scale": 0.5, "rotate": 90, "edges": "clamp", "vectors": "turned"}, 1.0)
    np.testing.assert_allclose(scaled[20, 20], [0, 0.5], atol=1e-3)
    np.testing.assert_allclose(np.hypot(*turned[20, 20]), 1, atol=1e-3)  # turned keeps lengths


def test_flip_mirrors_turned_vectors():
    alg = load("transform")
    field = np.zeros((20, 20, 2), np.float32)
    field[..., 0] = 1
    out = evaluate(alg, [field], {"flip_h": True, "edges": "clamp", "vectors": "turned"}, 1.0)
    np.testing.assert_allclose(out[10, 10], [-1, 0], atol=1e-4)


def test_carry_vectors_full_map_matches_the_inverse_jacobian():
    rng = np.random.default_rng(1)
    j = rng.normal(size=(5, 2, 2)).astype(np.float32) + 2 * np.eye(2, dtype=np.float32)
    v = rng.normal(size=(5, 2)).astype(np.float32)
    du, dv = j[:, :, 0], j[:, :, 1]  # columns: movement per output pixel right, down
    out = warp.carry_vectors(v, du, dv, "turned and scaled")
    expect = np.einsum("nij,nj->ni", np.linalg.inv(j), v)
    np.testing.assert_allclose(out, expect, rtol=1e-4, atol=1e-4)


def test_mirror_edges_flip_turned_vectors():
    field = np.zeros((10, 10, 2), np.float32)
    field[..., 0] = 1
    xs, ys = warp.grid(10, 10)
    out = warp.sample_any(field, 18 - xs, ys, "mirror", "turned")  # reading the mirror image beyond the right edge
    np.testing.assert_allclose(out[5, 5], [1, 0], atol=1e-4)  # mirrored lookup of a mirrored map: unchanged


def test_jacobian_ignores_a_wrapping_seam():
    xs, ys = warp.grid(4, 8)
    du, dv = warp.jacobian(np.mod(xs + 5, 8), ys)
    np.testing.assert_allclose(du[..., 0], 1)
    np.testing.assert_allclose(dv[..., 1], 1)


def test_displace_still_wires_its_image_to_an_image(tmp_path, write_img):
    found = {a.id: a for a in algorithms.discover() if isinstance(a, algorithms.Algorithm)}
    p = Pipeline()
    f = p.add_file(write_img(tmp_path / "a.png", np.full((20, 30, 3), 100, np.uint8)))
    e = p.add_algorithm(found["edges"], found)
    g = p.add_algorithm(found["gradient_field"], found)
    d = p.add_algorithm(found["displace"], found)
    assert p.stage(d).inputs == (f, g)  # not the field as the image, nor the edges as grey
    t = p.add_algorithm(found["transform"], found)
    assert p.stage(t).inputs[0] != g  # images and scalars before fields
