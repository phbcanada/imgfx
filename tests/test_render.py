from pathlib import Path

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
    # Spatial values are pixels at a 4000 px long side: 10 of them on a 300 px canvas.
    assert r.result.array.shape == (200, 300) and seen == {"scale": 1.0, "size": pytest.approx(0.75)}


def test_canvas_file_sets_size_even_when_output_ignores_it(big_photo):
    def gen(ctx):
        return np.zeros((ctx.height, ctx.width), np.float32)

    found = {"gen": make_alg("gen", gen, output="scalar")}
    p = Pipeline()
    p.add_algorithm(found["gen"], found)
    p.add_file(big_photo)  # after the generator, but still the canvas file
    p.set_output(1)
    assert render.render_snapshot(p.snapshot(), found).result.array.shape == (80, 120)



def test_missing_canvas_file_the_output_doesnt_need(big_photo, tmp_path):
    def gen(ctx):
        return np.zeros((ctx.height, ctx.width), np.float32)

    found = {"gen": make_alg("gen", gen, output="scalar")}
    p = Pipeline()
    p.set_canvas_size(30, 20)
    p.add_file(tmp_path / "gone.png")
    g = p.add_algorithm(found["gen"], found)
    p.set_output(g)
    assert render.check_renderable(p.snapshot(), found) == []
    assert render.render_snapshot(p.snapshot(), found).result.array.shape == (20, 30)
    p.add_file(big_photo)  # the next file stands in for the canvas, as in the preview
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
    assert render.check_renderable(Pipeline().snapshot(), found) == ["The network has no stages"]


# --- jobs, sidecars and the subprocess ------------------------------------------------

import json
import os
import signal
import subprocess
import sys
import time

from imgfx import document, io
from imgfx.algorithms import Algorithm, discover

GAIN = '''
NAME = "Gain"
INPUTS = ["image"]
OUTPUT = "same"
PARAMS = {"amount": {"type": "float", "default": 0.5, "min": 0, "max": 10}}

def run(image, amount, ctx):
    print("printed by an algorithm")
    return image * amount
'''

SLOW = '''
import time
NAME = "Slow"
INPUTS = ["image"]
OUTPUT = "same"
PARAMS = {}

def run(image, ctx):
    time.sleep(30)
    return image.copy()
'''


@pytest.fixture
def algo_dir(tmp_path):
    d = tmp_path / "algorithms"
    d.mkdir()
    (d / "gain.py").write_text(GAIN)
    (d / "slow.py").write_text(SLOW)
    return d


def _job(big_photo, algo_dir, tmp_path, algorithm="gain", extra=True):
    found = {a.id: a for a in discover(algo_dir) if isinstance(a, Algorithm)}
    p = Pipeline()
    p.add_file(big_photo)
    p.add_algorithm(found[algorithm], found)
    out = tmp_path / "renders" / "out.exr"
    return render.RenderJob.make(p, found, out, tmp_path / "renders" / "out.png" if extra else None,
                                 algorithms_dir=algo_dir), p, found


def test_render_job_writes_images_and_sidecar(big_photo, algo_dir, tmp_path):
    job, p, found = _job(big_photo, algo_dir, tmp_path)
    done = render.render_job(job)
    out = tmp_path / "renders" / "out.exr"
    assert done["outputs"] == [str(out), str(out.with_suffix(".png"))]
    image, _ = io.load_image(out)
    assert image.shape == (80, 120, 3)
    assert done["sidecar"] == str(tmp_path / "renders" / "out.exr.json")

    data = json.loads(Path(done["sidecar"]).read_text())
    assert data["kind"] == "render" and data["format"] == "imgfx-pipeline"
    assert data["stages"][0]["path"] == "../photo.png"   # relative to the sidecar's folder
    assert data["stages"][1]["hash"] == found["gain"].file_hash
    info = data["render"]
    assert info["canvas"] == [120, 80] and info["stage"] == 2
    assert [o["format"] for o in info["outputs"]] == ["exr", "png"] and info["outputs"][0]["precision"] == "half"
    assert info["inputs"][0]["sha256"] == render.file_sha256(big_photo)
    assert info["models"] == [] and "timestamp" in info and "version" in info["imgfx"]

    doc = document.load(done["sidecar"])  # re-creates the pipeline
    assert doc.kind == "render" and doc.pipeline.stages == p.stages and doc.render == info


def test_render_job_rejects_formats(big_photo, algo_dir, tmp_path):
    job, _, _ = _job(big_photo, algo_dir, tmp_path)
    job.output = tmp_path / "out.png"
    with pytest.raises(io.ImageSaveError):
        render.render_job(job)


def test_render_job_notes_changed_algorithms(big_photo, algo_dir, tmp_path):
    job, _, _ = _job(big_photo, algo_dir, tmp_path, extra=False)
    (algo_dir / "gain.py").write_text(GAIN.replace("0.5", "0.25"))
    render.render_job(job)
    info = json.loads((tmp_path / "renders" / "out.exr.json").read_text())["render"]
    assert any("gain.py changed" in w for w in info["warnings"])


def _run(job, tmp_path):
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps(job.to_json()))
    return subprocess.Popen(render.command(job_file), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _events(proc):
    out, err = proc.communicate(timeout=120)
    return [json.loads(line) for line in out.splitlines()], err


def test_subprocess_reports_progress_and_done(big_photo, algo_dir, tmp_path):
    job, _, _ = _job(big_photo, algo_dir, tmp_path)
    proc = _run(job, tmp_path)
    events, err = _events(proc)
    assert proc.returncode == 0, err
    kinds = [e["event"] for e in events]
    assert kinds[-1] == "done" and "progress" in kinds and "log" in kinds
    assert [e["label"] for e in events if e["event"] == "progress"] == ["Stage 1 · photo.png", "Stage 2 · Gain", "Done"]
    assert "printed by an algorithm" in err   # not mixed into the events
    assert Path(events[-1]["sidecar"]).exists()


def test_subprocess_reports_stage_errors(big_photo, algo_dir, tmp_path):
    (algo_dir / "gain.py").write_text(GAIN.replace("return image * amount", "return 1 / 0"))
    job, _, _ = _job(big_photo, algo_dir, tmp_path)
    proc = _run(job, tmp_path)
    events, _ = _events(proc)
    assert proc.returncode == 1
    assert events[-1]["event"] == "error" and events[-1]["stage"] == 2
    assert "ZeroDivisionError" in events[-1]["message"] and events[-1]["details"]
    assert not (tmp_path / "renders" / "out.exr").exists()


def test_subprocess_cancels_on_sigterm(big_photo, algo_dir, tmp_path):
    job, _, _ = _job(big_photo, algo_dir, tmp_path, algorithm="slow")
    proc = _run(job, tmp_path)
    for line in proc.stdout:  # wait until the slow stage has started
        if json.loads(line).get("label") == "Stage 2 · Slow":
            break
    time.sleep(0.2)
    proc.send_signal(signal.SIGTERM)
    events, _ = _events(proc)
    assert proc.returncode == 2 and events[-1]["event"] == "cancelled"
    assert not (tmp_path / "renders").exists() or not any((tmp_path / "renders").iterdir())


def test_cli(big_photo, algo_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("IMGFX_ALGORITHMS_DIR", str(algo_dir))
    job, p, found = _job(big_photo, algo_dir, tmp_path)
    document.save(tmp_path / "a.imgfx", document.Document(p), found)
    from imgfx.app import main
    assert main(["render", str(tmp_path / "a.imgfx"), str(tmp_path / "cli.tif"), "--also", str(tmp_path / "cli.jpg")]) == 0
    assert (tmp_path / "cli.tif").exists() and (tmp_path / "cli.jpg").exists() and (tmp_path / "cli.tif.json").exists()
    assert main(["render", str(tmp_path / "a.imgfx"), str(tmp_path / "cli.png")]) == 1


def test_sidecar_records_models_used_during_the_render(monkeypatch):
    from imgfx import ml
    monkeypatch.setattr(ml, "_requested", ["depth-anything-v2-small"])  # used before the render
    start = ml.requests()
    ml._requested.append("birefnet-lite")
    assert ml.requested_since(start) == ["birefnet-lite"]


def test_render_bypasses_disabled_stages(big_photo):
    found, counts = algos()
    p = Pipeline()
    f = p.add_file(big_photo)
    g1 = p.add_algorithm(found["gain"], found)
    g2 = p.add_algorithm(found["gain"], found)
    p.set_enabled(g2, False)
    assert render.needed_stages(p.snapshot(), g2) == [f, g1, g2]
    r = render.render_snapshot(p.snapshot(), found)
    assert counts["gain"].calls == 1
    np.testing.assert_allclose(r.result.array.max(), 2.0, atol=1e-6)


def test_a_disabled_stage_needs_only_its_first_input(big_photo):
    p, found, counts, (f, e, u) = chain(big_photo)
    p.set_enabled(u, False)
    assert render.needed_stages(p.snapshot(), u) == [f, u]
    render.render_snapshot(p.snapshot(), found)
    assert counts["edges"].calls == 0 and counts["push"].calls == 0


def test_check_renderable_lists_disabled_stages_with_nothing_to_pass(big_photo):
    found, _ = algos()
    p = Pipeline()
    f = p.add_file(big_photo)
    p.add_algorithm(found["gain"], found)
    p.set_enabled(f, False)
    assert render.check_renderable(p.snapshot(), found) == [
        "Stage 1 · photo.png: the stage is disabled and has no input to pass through"]
    with pytest.raises(StageError, match="no input to pass through"):
        render.render_snapshot(p.snapshot(), found)
