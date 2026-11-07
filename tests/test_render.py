import numpy as np
import pytest

from imgfx import render
from imgfx.graph import Evaluator, Pipeline, StageCache, StageError

from tests.test_graph import algos, chain, make_alg


@pytest.fixture
def big_photo(tmp_path, write_img):
    """A 120 × 80 photo with a horizontal ramp, so proxies differ from the full image."""
    ramp = np.tile(np.linspace(0, 255, 120).astype(np.uint8)[None, :, None], (80, 1, 3))
    return write_img(tmp_path / "photo.png", ramp)


# --- evaluation ----------------------------------------------------------------------

def test_renders_output_at_full_resolution(big_photo):
    p, found, _, (f, e, u) = chain(big_photo)
    r = render.render_snapshot(p.snapshot(), found)
    assert r.stage_id == u
    assert r.result.array.shape == (80, 120, 3)
    assert (r.canvas.width, r.canvas.height, r.canvas.scale) == (120, 80, 1.0)
    assert r.result.referred == "display"


def test_full_render_matches_preview_at_scale_1(big_photo, tmp_path):
    p, found, _, (f, e, u) = chain(big_photo)
    preview = Evaluator(found, StageCache(), max_long_side=1000, cache_dir=tmp_path / "cache")
    expected = preview.evaluate(p.snapshot(), u).array
    np.testing.assert_allclose(render.render_snapshot(p.snapshot(), found).result.array, expected, atol=1e-6)


def test_only_needed_stages_run_and_results_are_freed(big_photo):
    found, counts = algos()
    p = Pipeline()
    f = p.add_file(big_photo)
    g1 = p.add_algorithm(found["gain"], found)
    p.add_algorithm(found["edges"], found)        # not used by the output
    g2 = p.add_algorithm(found["gain"], found, after=g1)
    p.set_input(g2, 0, g1)
    p.set_output(g2)
    alive = []

    def progress(done, total, label):
        alive.append(done)

    r = render.render_snapshot(p.snapshot(), found, progress=progress)
    assert counts["edges"].calls == 0 and counts["gain"].calls == 2
    assert alive == [0, 1, 2, 3]  # file, gain, gain, then "Done"
    np.testing.assert_allclose(r.result.array.max(), 4.0, atol=1e-6)
    assert render.needed_stages(p.snapshot(), g2) == [f, g1, g2]


def test_freeing_keeps_results_still_needed(big_photo):
    """The file feeds both edges and push: it must survive until push has run."""
    p, found, counts, (f, e, u) = chain(big_photo)
    r = render.render_snapshot(p.snapshot(), found)
    assert counts["push"].calls == 1 and r.result.array.shape == (80, 120, 3)


def test_live_false_stages_run(big_photo):
    found, _ = algos()
    found["slow"] = make_alg("slow", lambda image, ctx: image * 0.5, ["image"], ["image"], live=False)
    p = Pipeline()
    p.add_file(big_photo)
    p.add_algorithm(found["slow"], found)
    assert render.render_snapshot(p.snapshot(), found).result.array.shape == (80, 120, 3)


def test_generator_canvas_and_spatial_scale():
    seen = {}

    def gen(size, ctx):
        seen.update(scale=ctx.scale, size=size)
        return np.zeros((ctx.height, ctx.width), np.float32)

    found = {"gen": make_alg("gen", gen, output="scalar",
                             params={"size": {"type": "float", "default": 10, "min": 0, "max": 100, "spatial": True}})}
    p = Pipeline()
    p.set_canvas_size(300, 200)
    p.add_algorithm(found["gen"], found)
    r = render.render_snapshot(p.snapshot(), found)
    assert r.result.array.shape == (200, 300) and seen == {"scale": 1.0, "size": 10}


def test_canvas_file_sets_size_even_when_output_ignores_it(big_photo):
    def gen(ctx):
        return np.zeros((ctx.height, ctx.width), np.float32)

    found = {"gen": make_alg("gen", gen, output="scalar")}
    p = Pipeline()
    p.add_algorithm(found["gen"], found)
    p.add_file(big_photo)  # after the generator, but still the canvas file
    p.set_output(1)
    assert render.render_snapshot(p.snapshot(), found).result.array.shape == (80, 120)


def test_errors_and_cancel(big_photo):
    found, _ = algos()
    found["bad"] = make_alg("bad", lambda image, ctx: 1 / 0, ["image"], ["image"])
    p = Pipeline()
    p.add_file(big_photo)
    bad = p.add_algorithm(found["bad"], found)
    with pytest.raises(StageError) as e:
        render.render_snapshot(p.snapshot(), found)
    assert e.value.stage_id == bad and "ZeroDivisionError" in str(e.value)
    with pytest.raises(render.RenderCancelled):
        render.render_snapshot(p.snapshot(), found, cancelled=lambda: True)


def test_check_renderable(big_photo, tmp_path):
    p, found, _, (f, e, u) = chain(big_photo)
    assert render.check_renderable(p.snapshot(), found) == []
    p.set_input(u, 1, None)
    p.set_path(f, tmp_path / "gone.png")
    problems = render.check_renderable(p.snapshot(), found)
    assert any("not found" in m for m in problems) and any("not connected" in m for m in problems)
    assert render.check_renderable(Pipeline().snapshot(), found) == ["The pipeline has no stages"]
