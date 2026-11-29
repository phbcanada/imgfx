import json
import shutil

import numpy as np
import pytest

from imgfx import document
from imgfx.document import Document
from imgfx.graph import FileStage, Pipeline, PipelineError

from tests.test_graph import algos, make_alg


@pytest.fixture
def project(tmp_path, write_img):
    """A project folder: images/photo.png and pipelines/, with photo -> edges -> push(photo, edges)."""
    (tmp_path / "proj" / "images").mkdir(parents=True)
    photo = write_img(tmp_path / "proj" / "images" / "photo.png", np.full((30, 40, 3), 128, np.uint8))
    (tmp_path / "proj" / "pipelines").mkdir()
    found, _ = algos()
    p = Pipeline()
    p.add_file(photo)
    p.add_algorithm(found["edges"], found)
    p.add_algorithm(found["push"], found)
    p.set_output(2)
    return tmp_path / "proj", p, found


def test_round_trip(project):
    root, p, found = project
    path = root / "pipelines" / "a.imgfx"
    document.save(path, Document(p, name="Mine", description="test"), found)
    data = json.loads(path.read_text())
    assert data["kind"] == "pipeline" and data["format"] == "imgfx-pipeline" and data["version"] == 3
    assert data["stages"][0]["path"] == "../images/photo.png"
    assert data["stages"][0]["abs_path"] == str(root / "images" / "photo.png")
    doc = document.load(path)
    assert doc.pipeline.stages == p.stages and doc.pipeline.output == 2
    assert (doc.name, doc.description, doc.missing_files) == ("Mine", "test", [])
    assert not list(path.parent.glob(".*.tmp"))


def test_moving_the_project_folder_uses_the_relative_path(project, tmp_path):
    root, p, found = project
    document.save(root / "pipelines" / "a.imgfx", Document(p), found)
    shutil.move(root, tmp_path / "moved")
    doc = document.load(tmp_path / "moved" / "pipelines" / "a.imgfx")
    assert doc.pipeline.stages[0].path == tmp_path / "moved" / "images" / "photo.png"
    assert doc.missing_files == []


def test_moving_only_the_document_uses_the_absolute_path(project, tmp_path):
    root, p, found = project
    document.save(root / "pipelines" / "a.imgfx", Document(p), found)
    (tmp_path / "elsewhere" / "deeper").mkdir(parents=True)
    shutil.move(root / "pipelines" / "a.imgfx", tmp_path / "elsewhere" / "deeper" / "a.imgfx")
    doc = document.load(tmp_path / "elsewhere" / "deeper" / "a.imgfx")
    assert doc.pipeline.stages[0].path == root / "images" / "photo.png" and doc.missing_files == []


def test_missing_files_are_reported_and_kept(project):
    root, p, found = project
    document.save(root / "pipelines" / "a.imgfx", Document(p), found)
    (root / "images" / "photo.png").unlink()
    doc = document.load(root / "pipelines" / "a.imgfx")
    assert doc.missing_files == [root / "images" / "photo.png"]
    assert doc.pipeline.stages[0].path == root / "images" / "photo.png" and len(doc.pipeline.stages) == 3


def test_unusable_files_are_refused(tmp_path):
    bad = tmp_path / "bad.imgfx"
    bad.write_text("{ not json")
    with pytest.raises(PipelineError, match="not a pipeline file"):
        document.load(bad)
    bad.write_text(json.dumps({"format": "imgfx-pipeline", "version": 2, "kind": "poster", "stages": []}))
    with pytest.raises(PipelineError, match="kind"):
        document.load(bad)


def test_an_old_autosave_loads_as_a_document(tmp_path):
    data = {"version": 1, "output": None, "stages": [{"id": 1, "kind": "file", "path": "/x/y.png"}]}
    doc = document.from_json(data, None)
    assert doc.kind == "pipeline" and doc.pipeline.stages[0].path.as_posix() == "/x/y.png"


def test_a_template_has_slots_and_no_paths(project, tmp_path):
    root, p, found = project
    t = document.make_template(p, "  Edge push ", "Push edges", {1: ("Photo", "any photo")})
    assert t.kind == "template" and t.name == "Edge push"
    assert t.pipeline.stage(1) == FileStage(1, None, "Photo", "any photo")
    assert t.pipeline.stages[1:] == p.stages[1:] and t.pipeline.output == 2
    assert p.stage(1).path is not None  # the pipeline itself is unchanged
    path = document.save_template(t, tmp_path / "mine", found)
    assert path == tmp_path / "mine" / "Edge push.imgfx"
    assert "abs_path" not in path.read_text() and str(root) not in path.read_text()

    new = document.apply_template(document.load(path))
    assert new.empty_slots() == [1] and new.stage(1).slot == "Photo"
    new.set_path(1, root / "images" / "photo.png")
    assert new.empty_slots() == [] and new.stages[1:] == p.stages[1:]
    assert new.stage(1).slot == "Photo"  # kept, so it can be saved as a template again
    with pytest.raises(PipelineError):
        document.make_template(p, " ")


def test_default_slot_names(project):
    root, p, found = project
    p.add_file(root / "images" / "photo.png")
    t = document.make_template(p, "Two")
    assert [s.slot for s in t.pipeline.stages if isinstance(s, FileStage)] == ["Image 1", "Image 2"]
    again = document.make_template(t.pipeline, "Again")  # slot names carry over
    assert [s.slot for s in again.pipeline.stages if isinstance(s, FileStage)] == ["Image 1", "Image 2"]


def test_list_templates(project, tmp_path):
    root, p, found = project
    builtin, mine = tmp_path / "builtin", tmp_path / "mine"
    document.save_template(document.make_template(p, "Zeta"), builtin)
    document.save_template(document.make_template(p, "alpha", "first"), builtin)
    document.save_template(document.make_template(p, "Mine"), mine)
    document.save(mine / "not a template.imgfx", Document(p))
    (mine / "broken.imgfx").write_text("{")
    found_templates = document.list_templates([(builtin, True), (mine, False), (tmp_path / "none", False)])
    assert [(t.name, t.builtin) for t in found_templates] == [("alpha", True), ("Zeta", True), ("Mine", False)]
    assert found_templates[0].description == "first"


def test_template_categories_round_trip_and_group_the_menu(project, tmp_path):
    root, p, found = project
    builtin, mine = tmp_path / "builtin", tmp_path / "mine"
    document.save_template(document.make_template(p, "Sphere", category="3D Objects"), builtin)
    document.save_template(document.make_template(p, "Sketch", category=" Paint & Draw "), builtin)
    document.save_template(document.make_template(p, "Loose"), builtin)
    document.save_template(document.make_template(p, "My Ball", category="3D Objects"), mine)
    document.save_template(document.make_template(p, "Odd", category="Experiments"), mine)
    assert document.load(builtin / "Sketch.imgfx").category == "Paint & Draw"
    assert "category" not in json.loads((builtin / "Loose.imgfx").read_text())
    menu = document.template_menu(document.list_templates([(builtin, True), (mine, False)]))
    # Known categories in their order, then new ones alphabetically, then Other.
    assert [(c, [(t.name, t.builtin) for t in g]) for c, g in menu] == [
        ("Paint & Draw", [("Sketch", True)]),
        ("3D Objects", [("Sphere", True), ("My Ball", False)]),
        ("Experiments", [("Odd", False)]),
        ("Other", [("Loose", True)]),
    ]


def test_every_builtin_template_has_a_known_category():
    for t in document.list_templates([(document.builtin_templates_dir(), True)]):
        assert t.category in document.CATEGORIES, t.name


def test_user_templates_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("IMGFX_TEMPLATES_DIR", raising=False)
    assert document.user_templates_dir() == document.Path.home() / ".imgfx" / "templates"
    monkeypatch.setenv("IMGFX_TEMPLATES_DIR", str(tmp_path))
    assert document.user_templates_dir() == tmp_path


def _sized():
    """blur: a spatial float on an image; dots: a spatial int range generator."""
    return {
        "blur": make_alg("blur", lambda image, radius, ctx: image, ["image"], ["image"],
                         params={"radius": {"type": "float", "default": 2.0, "min": 0, "max": 50, "spatial": True},
                                 "gain": {"type": "float", "default": 1.0, "min": 0, "max": 10}}),
        "dots": make_alg("dots", lambda size, ctx: None, output="scalar",
                         params={"size": {"type": "range", "default": [1, 2], "min": 0, "max": 1000,
                                          "spatial": True}}),
    }


def _v2(stages, canvas=(2000, 2000)):
    return {"format": "imgfx-pipeline", "version": 2, "kind": "pipeline", "canvas": list(canvas),
            "output": None, "stages": stages}


def test_version_2_sizes_are_converted_from_the_canvas_file(tmp_path, write_img):
    found = _sized()
    photo = write_img(tmp_path / "photo.png", np.zeros((600, 800, 3), np.uint8))  # long side 800: × 5
    data = _v2([{"id": 1, "kind": "file", "path": str(photo)},
                {"id": 2, "kind": "algorithm", "algorithm": "blur", "values": {"radius": 3.0, "gain": 2.0},
                 "inputs": [1]},
                {"id": 3, "kind": "algorithm", "algorithm": "blur", "values": {"radius": 20.0}, "inputs": [2]}])
    doc = document.from_json(data, tmp_path, found)
    assert doc.pipeline.stage(2).values == {"radius": 15.0, "gain": 2.0}  # gain isn't spatial
    assert doc.pipeline.stage(3).values == {"radius": 50.0}  # 100 clamped to the maximum
    assert any("800 px canvas" in n for n in doc.notes) and any("clamped" in n for n in doc.notes)
    # Saved again it is version 3 and loads unchanged.
    again = document.from_json(document.to_json(doc, tmp_path, found), tmp_path, found)
    assert again.pipeline.stages == doc.pipeline.stages and again.notes == []


def test_version_2_without_files_uses_the_canvas_size(tmp_path):
    data = _v2([{"id": 1, "kind": "algorithm", "algorithm": "dots", "values": {"size": [10, 30]}, "inputs": []}])
    doc = document.from_json(data, tmp_path, _sized())
    assert doc.pipeline.stage(1).values == {"size": (20.0, 60.0)}


def test_version_2_templates_and_missing_files_keep_their_sizes(tmp_path):
    stages = [{"id": 1, "kind": "file", "path": None, "slot": "Photo"},
              {"id": 2, "kind": "algorithm", "algorithm": "blur", "values": {"radius": 3.0}, "inputs": [1]}]
    template = document.from_json({**_v2(stages), "kind": "template", "name": "T"}, tmp_path, _sized())
    assert template.pipeline.stage(2).values == {"radius": 3.0} and template.notes == []
    stages[0] = {"id": 1, "kind": "file", "path": str(tmp_path / "gone.png")}
    doc = document.from_json(_v2(stages), tmp_path, _sized())
    assert doc.pipeline.stage(2).values == {"radius": 3.0}
    assert doc.notes and "not converted" in doc.notes[0]
