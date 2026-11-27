from pathlib import Path

import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import AlgorithmError, Context, evaluate, resolve_params


def make_alg(run, inputs=("image",), output="rgb", params=None, input_types=(), analysis_size=None, aligns=False):
    parsed = {}
    for name, spec in (params or {}).items():
        errors = []
        parsed[name] = algorithms._parse_param(name, spec, errors)
        assert not errors
    return algorithms.Algorithm(
        id="t", path=Path("t.py"), name="T", description="", inputs=tuple(inputs),
        output=output, params=parsed, run=run, input_types=tuple(input_types), analysis_size=analysis_size,
        aligns=aligns,
    )


IMG = np.full((4, 6, 3), 0.5, np.float32)


def test_resolve_params_scales_spatial_and_fills_defaults():
    alg = make_alg(
        lambda **k: None,
        params={
            "radius": {"type": "float", "default": 20.0, "spatial": True},
            "taps": {"type": "int", "default": 9, "spatial": True},
            "amount": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    )
    r = resolve_params(alg, {"radius": 100.0, "amount": 3}, scale=0.25)
    assert r == {"radius": 25.0, "taps": 2, "amount": 1.0}
    assert resolve_params(alg, {}, scale=1.0) == {"radius": 20.0, "taps": 9, "amount": 0.5}


def test_evaluate_passes_inputs_params_and_ctx():
    seen = {}

    def run(image, gain, ctx):
        seen.update(ctx=ctx, gain=gain)
        return image * gain

    alg = make_alg(run, params={"gain": {"type": "float", "default": 2.0}})
    out = evaluate(alg, [IMG], {}, scale=0.5)
    np.testing.assert_allclose(out, 1.0)
    ctx = seen["ctx"]
    assert isinstance(ctx, Context) and (ctx.width, ctx.height, ctx.scale) == (6, 4, 0.5)
    np.testing.assert_allclose(ctx.luminance(IMG), 0.5, rtol=1e-6)


def test_inputs_are_read_only_and_original_stays_writable():
    def run(image, ctx):
        image[0, 0, 0] = 9.0
        return image

    img = IMG.copy()
    with pytest.raises(AlgorithmError, match="read-only"):
        evaluate(make_alg(run), [img], {}, 1.0)
    assert img.flags.writeable and img[0, 0, 0] == 0.5


def test_exception_in_run_becomes_algorithm_error_with_traceback():
    def run(image, ctx):
        raise ZeroDivisionError("oops")

    with pytest.raises(AlgorithmError) as info:
        evaluate(make_alg(run), [IMG], {}, 1.0)
    assert "ZeroDivisionError: oops" in str(info.value)
    assert "Traceback" in info.value.details


@pytest.mark.parametrize(
    "output, result, fragment",
    [
        ("rgb", None, "returned NoneType"),
        ("rgb", np.zeros((4, 6, 3), np.uint8), "dtype uint8"),
        ("rgb", np.zeros((4, 6, 4), np.float32), "expected shape (4, 6, 3)"),
        ("rgba", np.zeros((4, 6, 3), np.float32), "expected shape (4, 6, 4)"),
        ("scalar", np.zeros((4, 6, 1), np.float32), "expected shape (4, 6)"),
        ("rgb", np.zeros((6, 4, 3), np.float32), "got (6, 4, 3)"),
    ],
)
def test_output_validation(output, result, fragment):
    alg = make_alg(lambda image, ctx: result, output=output)
    with pytest.raises(AlgorithmError) as info:
        evaluate(alg, [IMG], {}, 1.0)
    assert fragment in str(info.value)


@pytest.mark.parametrize("shape, kind", [((4, 6, 3), "image"), ((4, 6, 4), "image"), ((4, 6), "scalar"), ((4, 6, 2), "vector")])
def test_output_same_follows_first_input(shape, kind):
    img = np.zeros(shape, np.float32)
    alg = make_alg(lambda image, ctx: image.copy(), output="same", input_types=(kind,))
    assert evaluate(alg, [img], {}, 1.0).shape == shape


def test_output_same_rejects_a_different_layout():
    alg = make_alg(lambda image, ctx: image[..., :3].copy(), output="same")
    with pytest.raises(AlgorithmError, match=r"expected shape \(4, 6, 4\)"):
        evaluate(alg, [np.zeros((4, 6, 4), np.float32)], {}, 1.0)


def test_float64_output_is_converted():
    alg = make_alg(lambda image, ctx: image.astype(np.float64))
    assert evaluate(alg, [IMG], {}, 1.0).dtype == np.float32


def test_wrong_number_of_inputs():
    with pytest.raises(AlgorithmError, match="needs 1 input"):
        evaluate(make_alg(lambda image, ctx: image), [IMG, IMG], {}, 1.0)


def test_source_info_reaches_ctx():
    from imgfx.pipeline import SourceInfo

    seen = {}

    def run(image, ctx):
        seen["sources"] = ctx.sources
        return image.copy()

    evaluate(make_alg(run), [IMG], {}, 1.0, [SourceInfo(referred="display")])
    assert seen["sources"] == (SourceInfo(referred="display"),)
    evaluate(make_alg(run), [IMG], {}, 1.0)
    assert seen["sources"] == ()


# --- types, canvas and ANALYSIS_SIZE ---------------------------------------------

def test_input_type_is_checked():
    alg = make_alg(lambda image, field, ctx: image.copy(), inputs=("image", "field"), output="same",
                   input_types=("image", "vector"))
    with pytest.raises(AlgorithmError, match="input 'field' expects vector, got scalar"):
        evaluate(alg, [IMG, np.zeros((4, 6), np.float32)], {}, 1.0)
    out = evaluate(alg, [IMG, np.zeros((4, 6, 2), np.float32)], {}, 1.0)
    assert out.shape == IMG.shape


@pytest.mark.parametrize("declared, arr", [
    ("any", np.zeros((4, 6), np.int32)),
    ("image", np.zeros((4, 6, 4), np.float32)),
    ("labels", np.zeros((4, 6), np.int64)),
])
def test_accepted_input_types(declared, arr):
    alg = make_alg(lambda image, ctx: np.zeros((4, 6), np.float32), output="scalar", input_types=(declared,))
    assert evaluate(alg, [arr], {}, 1.0).shape == (4, 6)


def test_vector_and_label_outputs_are_validated():
    vec = make_alg(lambda image, ctx: np.zeros((4, 6, 2), np.float64), output="vector")
    assert evaluate(vec, [IMG], {}, 1.0).dtype == np.float32
    lab = make_alg(lambda image, ctx: np.zeros((4, 6), np.int64), output="labels")
    assert evaluate(lab, [IMG], {}, 1.0).dtype == np.int32
    bad = make_alg(lambda image, ctx: np.zeros((4, 6), np.float32), output="labels")
    with pytest.raises(AlgorithmError, match="integer array"):
        evaluate(bad, [IMG], {}, 1.0)


def test_inputs_of_another_size_are_fitted_to_the_canvas():
    seen = {}

    def run(base, other, ctx):
        seen["sizes"] = (base.shape, other.shape, ctx.width, ctx.height)
        seen["other"] = other.copy()
        return np.zeros((ctx.height, ctx.width, 3), np.float32)

    other = np.zeros((10, 20, 3), np.float32)
    other[:, 5:15] = 1.0  # the middle half: what fill keeps of a wider image
    alg = make_alg(run, inputs=("base", "other"))
    out = evaluate(alg, [IMG, other], {}, 1.0, canvas=(6, 4))
    assert out.shape == (4, 6, 3) and seen["sizes"] == ((4, 6, 3), (4, 6, 3), 6, 4)
    assert seen["other"][:, 2:4].min() > 0.9 and seen["other"][:, 0].max() < 0.1


def test_an_algorithm_that_aligns_gets_its_inputs_unchanged():
    seen = {}

    def run(base, other, ctx):
        seen["sizes"] = (base.shape, other.shape, ctx.width, ctx.height)
        return np.zeros((ctx.height, ctx.width, 3), np.float32)

    alg = make_alg(run, inputs=("base", "other"), aligns=True)
    out = evaluate(alg, [IMG, np.zeros((10, 20, 3), np.float32)], {}, 1.0, canvas=(6, 4))
    assert out.shape == (4, 6, 3) and seen["sizes"] == ((4, 6, 3), (10, 20, 3), 6, 4)


def test_a_single_input_of_another_size_gives_a_canvas_sized_result():
    """An extractor on a secondary file (e.g. Subject Matte on a second photo)."""
    alg = make_alg(lambda image, ctx: image[..., 0].copy(), output="scalar")
    out = evaluate(alg, [np.zeros((30, 30, 3), np.float32)], {}, 1.0, canvas=(60, 40))
    assert out.shape == (40, 60)
    small = make_alg(lambda image, ctx: image[..., 0].copy(), output="scalar", analysis_size=20)
    out = evaluate(small, [np.zeros((50, 50, 3), np.float32)], {}, 1.0, canvas=(60, 40))
    assert out.shape == (40, 60)


def test_a_fitted_vector_field_is_scaled():
    alg = make_alg(lambda field, ctx: field.copy(), inputs=("field",), input_types=("vector",), output="same")
    field = np.ones((10, 10, 2), np.float32)  # 1 px offsets
    out = evaluate(alg, [field], {}, 1.0, canvas=(20, 20))
    np.testing.assert_allclose(out, 2.0, rtol=1e-5)


def test_analysis_size_runs_small_and_resizes_to_the_canvas():
    seen = {}

    def run(image, radius, ctx):
        seen.update(shape=image.shape, scale=ctx.scale, size=(ctx.width, ctx.height), radius=radius)
        return np.full((ctx.height, ctx.width, 2), 1.0, np.float32)  # offsets of 1 px at that size

    alg = make_alg(run, output="vector", analysis_size=50,
                   params={"radius": {"type": "float", "default": 40.0, "spatial": True}})
    img = np.zeros((100, 200, 3), np.float32)
    out = evaluate(alg, [img], {}, scale=0.5)
    assert seen["shape"] == (25, 50, 3) and seen["size"] == (50, 25)
    assert seen["scale"] == pytest.approx(0.125) and seen["radius"] == pytest.approx(5.0)
    assert out.shape == (100, 200, 2)
    np.testing.assert_allclose(out, 4.0, rtol=1e-5)  # 1 px at a quarter of the size is 4 px here


def test_analysis_size_does_not_enlarge_small_canvases():
    seen = {}

    def run(image, ctx):
        seen["shape"] = image.shape
        return image.copy()

    alg = make_alg(run, output="same", analysis_size=1000)
    evaluate(alg, [IMG], {}, 1.0)
    assert seen["shape"] == IMG.shape


def test_color_params_reach_run_as_linear():
    alg = make_alg(lambda **k: None, params={"tint": {"type": "color", "default": [1.0, 0.5, 0.0]}})
    r = resolve_params(alg, {}, scale=0.5)["tint"]
    assert isinstance(r, tuple) and r[0] == pytest.approx(1.0) and r[2] == 0.0
    assert r[1] == pytest.approx(0.214, abs=1e-3)  # sRGB 0.5 decoded
    assert resolve_params(alg, {"tint": [0, 0, 2]}, scale=1.0)["tint"] == pytest.approx((0, 0, 1))


def test_range_params_reach_run_as_tuples_and_scale_when_spatial():
    alg = make_alg(lambda **k: None, params={
        "band": {"type": "range", "default": [0.25, 0.75], "min": 0, "max": 1},
        "sizes": {"type": "range", "default": [10, 40], "min": 0, "max": 100, "spatial": True}})
    r = resolve_params(alg, {"band": [0.9, 0.1]}, scale=0.5)
    assert r["band"] == (0.1, 0.9)
    assert r["sizes"] == (5.0, 20.0)


def test_output_may_be_one_of_a_list():
    def run(image, ctx):
        return image[..., 0].copy() if image.shape[2] == 3 else image.copy()
    alg = make_alg(run, output="rgba|scalar")
    assert evaluate(alg, [IMG], {}, 1.0).shape == IMG.shape[:2]
    assert evaluate(alg, [np.zeros((*IMG.shape[:2], 4), np.float32)], {}, 1.0).shape[2] == 4
    bad = make_alg(lambda image, ctx: np.zeros((*IMG.shape[:2], 2), np.float32), output="rgba|scalar")
    with pytest.raises(AlgorithmError, match=r"OUTPUT is one of \['rgba', 'scalar'\], got vector"):
        evaluate(bad, [IMG], {}, 1.0)


# --- picking ---

def test_sample_colour_averages_unpremultiplied_colour():
    from imgfx.pipeline import sample_colour
    img = np.zeros((10, 10, 4), np.float32)
    img[..., 0] = 0.25       # premultiplied red 0.5 at alpha 0.5
    img[..., 3] = 0.5
    assert sample_colour(img, 0.5, 0.5) == pytest.approx((0.5, 0.0, 0.0))
    img[:, :, 3] = 0
    img[..., :3] = 0
    assert sample_colour(img, 0.5, 0.5) is None                 # all transparent
    assert sample_colour(np.full((4, 4), 0.5, np.float32), 0.1, 0.9)[0] == pytest.approx(0.214, abs=1e-3)  # grey
    assert sample_colour(np.zeros((4, 4, 2), np.float32), 0.5, 0.5) is None   # a vector field
    rgb = np.zeros((10, 20, 3), np.float32)
    rgb[:, 10:] = 1
    assert sample_colour(rgb, 0.99, 0.0) == pytest.approx((1, 1, 1))          # the right edge
    assert sample_colour(rgb, 0.0, 0.0) == pytest.approx((0, 0, 0))


def test_apply_pick_coerces_and_checks_the_result():
    import dataclasses
    from imgfx.pipeline import apply_pick
    params = {"band": {"type": "range", "default": [0.0, 1.0], "min": 0, "max": 1},
              "n": {"type": "int", "default": 3, "min": 0, "max": 5}}
    base = make_alg(lambda **k: None, params=params)
    seen = {}

    def pick(colour, values, extend):
        seen.update(colour=colour, values=values, extend=extend)
        return {"band": [colour[0] + 0.5, -1]}
    alg = dataclasses.replace(base, pick=pick)
    out = apply_pick(alg, (0.2, 0.3, 0.4), {"n": 9}, True)
    assert out == {"band": (0.0, 0.7), "n": 5}                  # coerced: ordered, clamped
    assert seen == {"colour": (0.2, 0.3, 0.4), "values": {"band": (0.0, 1.0), "n": 5}, "extend": True}
    for bad in (lambda **k: 1 / 0, lambda **k: [1], lambda **k: {"nope": 1}, lambda **k: {"n": "x"}):
        with pytest.raises(AlgorithmError):
            apply_pick(dataclasses.replace(base, pick=bad), (0, 0, 0), {}, False)
