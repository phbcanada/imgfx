"""File menu: open, save, unsaved changes, recent files and templates in the main window."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402

from imgfx import document  # noqa: E402

Button = QtWidgets.QMessageBox.StandardButton


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    """A main window with its own settings, templates folder, and recorded prompts."""
    from imgfx.gui import main_window
    org, name = QCoreApplication.organizationName(), QCoreApplication.applicationName()
    QCoreApplication.setOrganizationName("imgfx-pytest")
    QCoreApplication.setApplicationName("imgfx-pytest")
    QSettings().clear()
    monkeypatch.setenv("IMGFX_TEMPLATES_DIR", str(tmp_path / "templates"))
    prompts = {"answer": Button.Discard, "asked": [], "warnings": []}

    def ask(self, name):
        prompts["asked"].append(name)
        return prompts["answer"]
    monkeypatch.setattr(main_window.MainWindow, "_ask_save", ask)
    monkeypatch.setattr(main_window.QMessageBox, "warning", lambda *a: prompts["warnings"].append(a[2]))
    windows = []

    def make():
        w = main_window.MainWindow(max_long_side=64)
        w.prompts = prompts
        windows.append(w)
        return w
    yield make
    prompts["answer"] = Button.Discard
    for w in windows:
        w.close()
    QSettings().clear()
    QCoreApplication.setOrganizationName(org)
    QCoreApplication.setApplicationName(name)


@pytest.fixture
def photo(tmp_path, write_img):
    return str(write_img(tmp_path / "photo.png", np.full((20, 30, 3), 100, np.uint8)))


def save_to(monkeypatch, path):
    from imgfx.gui import main_window
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))


def test_save_as_sets_the_title_and_recent_files(window, photo, tmp_path, monkeypatch):
    w = window()
    assert w.windowTitle() == "Untitled[*] — imgfx" and not w.isWindowModified()
    w.add_file(photo)
    w.add_algorithm("edges")
    assert w.isWindowModified()
    save_to(monkeypatch, tmp_path / "mine")  # the extension is added
    assert w.save()
    assert (tmp_path / "mine.imgfx").exists() and not w.isWindowModified()
    assert w.windowTitle() == "mine.imgfx[*] — imgfx" and w._recent() == [str(tmp_path / "mine.imgfx")]
    doc = document.load(tmp_path / "mine.imgfx")
    assert doc.pipeline.stages == w.pipeline.stages


def test_unsaved_changes_are_asked_about(window, photo, tmp_path, monkeypatch):
    w = window()
    w.new_pipeline()  # nothing to lose
    assert w.prompts["asked"] == []
    w.add_file(photo)
    w.prompts["answer"] = Button.Cancel
    w.new_pipeline()
    assert w.prompts["asked"] == ["this network"] and len(w.pipeline.stages) == 1
    w.prompts["answer"] = Button.Save
    save_to(monkeypatch, tmp_path / "kept.imgfx")
    w.new_pipeline()
    assert (tmp_path / "kept.imgfx").exists() and w.pipeline.stages == [] and w.windowTitle() == "Untitled[*] — imgfx"
    w.open_document(tmp_path / "kept.imgfx")
    assert len(w.pipeline.stages) == 1 and not w.isWindowModified()
    w.add_algorithm("edges")
    w.prompts["answer"] = Button.Discard
    w.open_document(tmp_path / "kept.imgfx")  # the edit is discarded
    assert len(w.pipeline.stages) == 1 and w.prompts["asked"][-1] == "kept.imgfx"


def test_open_reports_missing_files(window, photo, tmp_path):
    w = window()
    w.add_file(photo)
    document.save(tmp_path / "a.imgfx", document.Document(w.pipeline))
    os.remove(photo)
    w.open_document(tmp_path / "a.imgfx")
    assert len(w.pipeline.stages) == 1 and "1 file(s) not found" in w.prompts["warnings"][-1]
    w.open_document(tmp_path / "nowhere.imgfx")
    assert "Could not open nowhere.imgfx" in w.prompts["warnings"][-1]


def test_a_new_window_starts_with_an_empty_untitled_pipeline(window, photo, tmp_path, monkeypatch):
    w = window()
    w.add_file(photo)
    save_to(monkeypatch, tmp_path / "a.imgfx")
    w.save()
    w.add_algorithm("edges")
    again = window()  # nothing is kept from the last session
    assert again.pipeline.stages == [] and again._doc_path is None and not again.isWindowModified()


def test_a_template_opens_with_empty_slots_that_dropped_images_fill(window, photo, tmp_path):
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    t = document.make_template(w.pipeline, "Edges", "edges of a photo", {w.pipeline.stages[0].id: ("Photo", "")})
    path = document.save_template(t)
    assert path.parent == tmp_path / "templates"
    assert [x.name for x in document.list_templates() if not x.builtin] == ["Edges"]
    w.open_document(path)
    slot = w.pipeline.stages[0].id
    assert w.pipeline.empty_slots() == [slot] and w._doc_path is None and w.node_view.current_id() == slot
    assert w.windowTitle() == "Untitled[*] — imgfx" and not w.isWindowModified()
    w.add_file(photo)  # fills the slot instead of adding a stage
    assert w.pipeline.empty_slots() == [] and len(w.pipeline.stages) == 2 and w.isWindowModified()


def test_template_menus_have_a_submenu_per_category(window, photo):
    w = window()
    w.add_file(photo)
    document.save_template(document.make_template(w.pipeline, "Mine", category="3D Objects"))
    for menu in (w._template_menu, w._append_menu):
        menu.aboutToShow.emit()
        subs = {a.text(): a.menu() for a in menu.actions() if a.menu() is not None}
        assert list(subs)[:2] == ["Paint & Draw", "Warp"]
        names = [a.text() for a in subs["3D Objects"].actions()]
        assert names[0] == "Photo Sphere" or "Photo Sphere" in names
        assert names[-1] == "Mine" and names[-2] == ""  # the user's after a separator
        assert all(a.toolTip() for a in subs["Warp"].actions())


def test_append_template_adds_its_stages_after_the_output(window, photo):
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    path = document.save_template(document.make_template(w.pipeline, "Edges"))
    w.add_algorithm("light")  # after the edges stage, now the output
    out = w.pipeline.output_id()
    before = len(w.pipeline.stages)
    w.append_template(path)
    stages = w.pipeline.stages
    assert len(stages) == before + 1 and stages[-1].algorithm == "edges" and stages[-1].inputs == (out,)
    assert w.pipeline.output_id() == stages[-1].id and w.node_view.current_id() == stages[-1].id
    assert not w.prompts["warnings"]


def test_x_disables_and_enables_the_selected_stage(window, photo):
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    sid = w.node_view.current_id()
    assert w._enable_act.text() == "&Disable Stage" and w._enable_act.shortcut().toString() == "X"
    w._enable_act.trigger()
    assert not w.pipeline.stage(sid).enabled and w._enable_act.text() == "&Enable Stage"
    assert w.node_view.cards[sid].opacity() < 1  # drawn faded
    assert w.node_view.current_id() == sid
    w._enable_act.trigger()
    assert w.pipeline.stage(sid).enabled and w.node_view.cards[sid].opacity() == 1


def test_each_file_dialog_remembers_its_own_folder(window, tmp_path, write_img, monkeypatch):
    from imgfx.gui import main_window
    images, others, projects, nets = (tmp_path / n for n in ("images", "others", "projects", "nets"))
    for d in (images, others, projects, nets):
        d.mkdir()
    photo = str(write_img(images / "photo.png", np.full((20, 30, 3), 100, np.uint8)))
    other = str(write_img(others / "other.png", np.full((20, 30, 3), 50, np.uint8)))
    starts, answers = {}, {}

    def dialog(kind):
        def run(parent, title, start, filters):
            starts[kind] = start
            return answers.get(kind, ""), ""
        return run

    def open_dialog(parent, title, start, filters):
        kind = {"Open network": "open", "Import network": "import"}.get(title, "replace_image")
        starts[kind] = start
        return answers.get(kind, ""), ""

    def open_images(parent, title, start, filters):
        starts["add_image"] = start
        return answers.get("add_image", []), ""
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", dialog("save"))
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", open_dialog)
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileNames", open_images)

    w = window()
    answers["add_image"] = [photo]
    w.add_file_dialog()
    answers["save"] = str(projects / "mine.imgfx")
    assert w.save()
    assert starts["save"].startswith(main_window.MainWindow._folder("open"))  # not the images folder
    answers["open"] = str(projects / "mine.imgfx")
    w.open_dialog()
    w.add_file(other)  # a dropped image moves no dialog's folder
    w.node_view.select(w.pipeline.stages[0].id)
    answers["replace_image"] = other
    w.replace_file_dialog()
    assert starts["replace_image"] == ""          # nothing chosen there yet
    w.new_pipeline()
    w.save_as()
    assert starts["save"] == str(projects / "Untitled.imgfx")   # where the last network was saved
    w2 = window()                                                # every folder survives a restart
    w2.add_file_dialog()
    assert starts["add_image"] == str(images)
    w2.replace_file_dialog()  # nothing selected: no dialog
    assert w2._folder("replace_image") == str(others)
    assert w2._folder("save") == str(projects) and w2._folder("open") == str(projects)
    assert w2._folder("import") != str(projects)  # Import Network hasn't been used


def test_opening_a_template_does_not_move_where_save_as_starts(window, photo, tmp_path, monkeypatch):
    from imgfx.gui import main_window
    projects = tmp_path / "projects"
    projects.mkdir()
    starts = {}

    def save_dialog(parent, title, start, filters):
        starts["save"] = start
        return "", ""
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", save_dialog)
    w = window()
    w.add_file(photo)
    path = document.save_template(document.make_template(w.pipeline, "Plain"))
    w._remember_folder("save", projects / "x.imgfx")
    w.open_document(path)  # New from Template
    w.save_as()
    assert starts["save"] == str(projects / "Untitled.imgfx")
    # A saved folder (or one from older versions) inside a templates folder is passed over.
    QSettings().setValue("dirs/save", str(path.parent))
    QSettings().setValue("dirs/pipelines", str(path.parent))
    assert not main_window.MainWindow._folder("save").startswith(str(path.parent))


def test_network_edits_in_the_window(window, photo, tmp_path, write_img):
    w = window()
    w.add_file(photo)
    f = w.pipeline.stages[0].id
    w.add_algorithm("edges", f, (500, 80))
    e = w.pipeline.stages[-1].id
    assert w.pipeline.stage(e).inputs == (f,) and w.pipeline.positions[e] == (500, 80)
    w.add_algorithm("displace")
    d = w._selected()
    w.add_algorithm("gradient_field", e)  # a vector field from the edges, wired to them
    gf = w._selected()
    assert w.pipeline.stage(gf).inputs[0] == e
    w.connect_inputs([(d, 1, gf)])         # gf comes after d in the list: re-sorted
    ids = [s.id for s in w.pipeline.stages]
    assert ids.index(gf) < ids.index(d) and w.pipeline.stage(d).inputs[1] == gf
    w.connect_inputs([(e, 0, d)])          # a cycle: refused, nothing changes
    assert w.pipeline.stage(e).inputs == (f,)
    other = str(write_img(tmp_path / "big.png", np.full((40, 60, 3), 50, np.uint8)))
    w.add_file(other, (0, 400))
    g = w._selected()
    assert w.pipeline.positions[g] == (0, 400)
    w.set_canvas_file(g)
    assert w.pipeline.snapshot().canvas_file().id == g
    w.node_view.moved.emit({f: (-50.0, 10.0)})
    assert w.pipeline.positions[f] == (-50.0, 10.0) and w.isWindowModified()


def test_import_network_adds_a_selected_block_below(window, photo, tmp_path, write_img):
    from imgfx.graph import FileStage
    w = window()
    other = str(write_img(tmp_path / "other.png", np.full((20, 30, 3), 30, np.uint8)))
    w.add_file(photo)
    w.add_algorithm("edges")
    w.add_algorithm("distance")
    saved = tmp_path / "borrowed.imgfx"
    document.save(saved, document.Document(w.pipeline), w.algorithms)
    w.new_pipeline()
    w.add_file(photo)
    w.add_file(other)
    w.add_algorithm("edges")
    w.set_canvas_file(w.pipeline.stages[1].id)
    out, canvas = w.pipeline.output_id(), w.pipeline.canvas_id
    before = {s.id for s in w.pipeline.stages}
    bottom = max(y for _, y in w.pipeline.positions.values())
    w.import_network(saved)
    added = [s.id for s in w.pipeline.stages if s.id not in before]
    assert len(added) == 2  # the photo is already here: reused, not added again
    assert not any(isinstance(w.pipeline.stage(i), FileStage) for i in added)
    photo_id = next(s.id for s in w.pipeline.stages if isinstance(s, FileStage) and s.path.name == "photo.png")
    assert w.pipeline.stage(added[0]).inputs == (photo_id,)
    assert w.pipeline.output_id() == out and w.pipeline.canvas_id == canvas
    assert all(w.pipeline.positions[i][1] > bottom for i in added)
    assert w.node_view.selected_ids() == added and w.isWindowModified()
    assert not w.prompts["warnings"]


def test_actions_on_several_selected_stages(window, photo):
    w = window()
    w.add_file(photo)
    f = w.pipeline.stages[0].id
    w.add_algorithm("kuwahara")
    e = w._selected()
    w.add_algorithm("kuwahara")
    t = w._selected()
    w.add_algorithm("light")
    i = w._selected()
    w.node_view.select_many([e, t], primary=t)
    assert w.stage_panel._title.text().endswith("+ 1 more selected")
    w._enable_act.trigger()  # both follow the stage shown
    assert not w.pipeline.stage(e).enabled and not w.pipeline.stage(t).enabled
    assert w.node_view.selected_ids() == [e, t]  # still both selected
    w.pipeline.positions[e] = (1000.0, 1000.0)
    w.arrange()  # only the selected ones, from their top-left corner
    assert w.pipeline.positions[e][0] == min(w.pipeline.positions[x][0] for x in (e, t))
    w.remove_stage()
    assert [s.id for s in w.pipeline.stages] == [f, i]
    assert w.pipeline.stage(i).inputs[0] == f  # reconnected past the removed chain


def test_duplicate_puts_selected_copies_below_the_originals(window, photo):
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    w.add_algorithm("distance")
    e, d = w.pipeline.stages[1].id, w.pipeline.stages[2].id
    w.node_view.select_many([e, d], primary=d)
    before = dict(w.pipeline.positions)
    w.duplicate_stages()
    ce, cd = w.pipeline.stages[-2].id, w.pipeline.stages[-1].id
    assert w.pipeline.stage(cd).inputs == (ce,)
    assert w.node_view.selected_ids() == [ce, cd] and w.node_view.current_id() == cd
    (ex, ey), (dx, dy) = before[e], before[d]
    shift = w.pipeline.positions[ce][1] - ey
    assert shift > 0 and w.pipeline.positions[ce][0] == ex
    assert w.pipeline.positions[cd] == (dx, dy + shift) and w.isWindowModified()


def test_render_starts_beside_the_saved_network(window, photo, tmp_path, monkeypatch):
    elsewhere = tmp_path / "renders"
    elsewhere.mkdir()
    QSettings().setValue("render/dir", str(elsewhere))  # an earlier render went here
    w = window()
    w.add_file(photo)
    assert w._default_render_path() == elsewhere / "photo.exr"  # untitled: the last render's folder
    project = tmp_path / "project"
    project.mkdir()
    save_to(monkeypatch, project / "net.imgfx")
    w.save_as()
    assert w._default_render_path() == project / "net.exr"
