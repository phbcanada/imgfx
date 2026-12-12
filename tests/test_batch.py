from pathlib import Path

import numpy as np
import pytest

from imgfx import batch, document
from imgfx.graph import Pipeline, PipelineError
from tests.test_render import algo_dir  # noqa: F401  (fixture)


def _photo(tmp_path, write_img, name, w=64, h=48):
    path = tmp_path / "in" / name
    path.parent.mkdir(exist_ok=True)
    write_img(path, np.full((h, w, 3), 0.25, np.float32))
    return path


def test_find_stage_by_default_number_slot_and_name(tmp_path):
    p = Pipeline()
    a = p.add_file(tmp_path / "a.jpg")
    b = p.add_file(tmp_path / "b.jpg")
    p.set_canvas_file(b)
    assert batch.find_stage(p, None).id == b
    assert batch.find_stage(p, "1").id == a
    assert batch.find_stage(p, "A.JPG").id == a
    with pytest.raises(PipelineError):
        batch.find_stage(p, "c.jpg")


def test_collect_inputs_expands_folders_and_lists(tmp_path):
    (tmp_path / "d").mkdir()
    for n in ["b.png", "a.jpg", "notes.txt", ".hidden.png"]:
        (tmp_path / "d" / n).write_bytes(b"")
    (tmp_path / "list.txt").write_text("# comment\n\nd/a.jpg\nother.tif\n")
    got = batch.collect_inputs([str(tmp_path / "d")], [str(tmp_path / "list.txt")])
    assert got == [tmp_path / "d" / "a.jpg", tmp_path / "d" / "b.png", tmp_path / "other.tif"]


def test_output_name():
    assert batch.output_path(Path("/out"), Path("/x/photo.jpg"), Path("n/ink.imgfx")) == Path("/out/photo-ink.exr")


def test_batch_renders_each_input(tmp_path, write_img, algo_dir, monkeypatch):  # noqa: F811
    monkeypatch.setenv("IMGFX_ALGORITHMS_DIR", str(algo_dir))
    from imgfx.render import load_algorithms
    found = load_algorithms(algo_dir)
    first = _photo(tmp_path, write_img, "one.png")
    second = _photo(tmp_path, write_img, "two.png", 32, 80)
    p = Pipeline()
    p.add_file(first)
    p.add_algorithm(found["gain"], found)
    document.save(tmp_path / "net.imgfx", document.Document(p), found)
    out = str(tmp_path / "out")
    from imgfx.app import main
    assert main(["batch", str(tmp_path / "net.imgfx"), str(tmp_path / "in"), "--out", out]) == 0
    assert (tmp_path / "out" / "one-net.exr.json").exists() and (tmp_path / "out" / "two-net.exr").exists()
    side = document.load(tmp_path / "out" / "two-net.exr.json", found)
    assert side.pipeline.stages[0].path == second
    # A missing input fails without stopping the others; same outputs are refused.
    assert main(["batch", str(tmp_path / "net.imgfx"), str(tmp_path / "nope.png"), str(first),
                 "--out", str(tmp_path / "o2")]) == 1
    assert (tmp_path / "o2" / "one-net.exr").exists()
    # Inputs with the same name in different folders would overwrite each other: refused.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "one.png").write_bytes(first.read_bytes())
    assert main(["batch", str(tmp_path / "net.imgfx"), str(first), str(tmp_path / "other" / "one.png"),
                 "--out", str(tmp_path / "o3")]) == 1
    assert not (tmp_path / "o3").exists()


def test_app_help_includes_subcommands(capsys):
    from imgfx.app import main
    assert main(["-h"]) == 0
    out = capsys.readouterr().out
    assert "--proxy-size" in out and "usage: imgfx render" in out and "usage: imgfx batch" in out
    assert "--skip-existing" in out and "--float" in out
