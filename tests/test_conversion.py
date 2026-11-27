"""Type conversions between stages: an rgba image as a scalar (its alpha), a scalar as
an image (opaque grey, as the viewer shows it)."""

import numpy as np
import pytest

from imgfx import fields
from imgfx.color import srgb_to_linear
from imgfx.graph import Pipeline
from imgfx.pipeline import AlgorithmError, evaluate
from test_graph import algos, make_alg


@pytest.mark.parametrize("declared, actual, how", [
    ("scalar", "scalar", ""),
    ("scalar", "rgba", fields.ALPHA),
    ("scalar", "rgb", None),                 # no alpha
    ("image", "scalar", fields.GREY),
    ("image|scalar", "scalar", ""),           # takes it as it is: no conversion
    ("image|scalar", "rgba", ""),
    ("rgba", "scalar", fields.GREY),
    ("vector", "scalar", None),
    ("scalar", "labels", None),
    ("image", "vector", None),
])
def test_conversion_table(declared, actual, how):
    assert fields.conversion(declared, actual) == how


def test_convert_rgba_to_its_alpha():
    rgba = np.random.default_rng(0).random((5, 6, 4)).astype(np.float32)
    np.testing.assert_array_equal(fields.convert(rgba, "scalar"), rgba[..., 3])


def test_convert_a_scalar_to_opaque_grey_as_shown():
    s = np.array([[0.0, 0.5, 1.0, 2.0]], np.float32)
    rgb = fields.convert(s, "image")
    assert rgb.shape == (1, 4, 3)
    np.testing.assert_allclose(rgb[..., 1], srgb_to_linear(s), rtol=1e-6)
    np.testing.assert_allclose(fields.visualize(np.clip(s, 0, 1)), np.clip(rgb, 0, 1), atol=1e-6)
    rgba = fields.convert(s, "rgba")
    assert rgba.shape == (1, 4, 4) and (rgba[..., 3] == 1).all()


def test_evaluate_converts_inputs():
    found, _ = algos()
    rgba = np.full((4, 5, 4), 0.25, np.float32)
    rgba[..., 3] = 0.5
    mask_seen = {}

    def keep(image, mask, ctx):
        mask_seen["mask"] = np.array(mask)
        return np.array(image)

    alg = make_alg("keep", keep, ["image", "mask"], ["image", "scalar"])
    out = evaluate(alg, [np.zeros((4, 5), np.float32), rgba], {}, 1.0)
    assert out.shape == (4, 5, 3)                        # "same" as the converted first input
    np.testing.assert_array_equal(mask_seen["mask"], 0.5)
    with pytest.raises(AlgorithmError, match="got rgb .only an rgba image"):
        evaluate(alg, [np.zeros((4, 5, 3), np.float32)] * 2, {}, 1.0)


def test_graph_wiring_prefers_exact_types_and_never_guesses_a_file_has_alpha(tmp_path, write_img):
    found, _ = algos()
    found["ink"] = make_alg("ink", lambda image, ctx: np.zeros((*image.shape[:2], 4), np.float32),
                            ["image"], ["image"], output="rgba")
    photo = write_img(tmp_path / "p.png", np.full((8, 8, 3), 128, np.uint8))
    p = Pipeline()
    f = p.add_file(photo)
    u = p.add_algorithm(found["push"], found)
    assert p.stage(u).inputs == (f, None)                # a file may have no alpha
    assert p.connection("scalar", f, found) == fields.ALPHA   # but it can be chosen
    i = p.add_algorithm(found["ink"], found)
    u2 = p.add_algorithm(found["push"], found)
    assert p.stage(u2).inputs == (i, i)                  # rgba, and its alpha as the mask
    e = p.add_algorithm(found["edges"], found, after=i)
    u3 = p.add_algorithm(found["push"], found)
    assert p.stage(u3).inputs[1] == e                    # a real scalar wins over alpha


def test_produces_follows_a_converted_first_input(tmp_path):
    found, _ = algos()
    found["noise"] = make_alg("noise", lambda ctx: np.zeros((ctx.height, ctx.width), np.float32),
                              [], [], output="scalar")
    p = Pipeline()
    p.set_canvas_size(10, 10)
    n = p.add_algorithm(found["noise"], found)
    g = p.add_algorithm(found["gain"], found)
    assert p.stage(g).inputs == (n,)
    assert p.connection("image", n, found) == fields.GREY
    assert p.produces(g, found) == "rgb"
