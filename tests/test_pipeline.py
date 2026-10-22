from pathlib import Path

import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import AlgorithmError, Context, evaluate, resolve_params


def make_alg(run, inputs=("image",), output="rgb", params=None):
    parsed = {}
    for name, spec in (params or {}).items():
        errors = []
        parsed[name] = algorithms._parse_param(name, spec, errors)
        assert not errors
    return algorithms.Algorithm(
        id="t", path=Path("t.py"), name="T", description="", inputs=tuple(inputs),
        output=output, params=parsed, run=run,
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


@pytest.mark.parametrize("shape", [(4, 6, 3), (4, 6, 4), (4, 6)])
def test_output_same_follows_first_input(shape):
    img = np.zeros(shape, np.float32)
    alg = make_alg(lambda image, ctx: image.copy(), output="same")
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
