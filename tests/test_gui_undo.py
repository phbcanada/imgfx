"""Edit → Undo and Redo in the main window."""

from test_gui_documents import app, photo, save_to, window  # noqa: F401 (fixtures)


def test_undo_and_redo_an_added_stage(window, photo):  # noqa: F811
    w = window()
    assert not w._undo_act.isEnabled() and not w._redo_act.isEnabled()
    w.add_file(photo)
    w.add_algorithm("edges")
    edges = w.pipeline.stages[-1].id
    assert w._undo_act.text() == "&Undo Add Edges"
    w.undo()
    assert len(w.pipeline.stages) == 1 and edges not in w.node_view.cards
    assert w._redo_act.text() == "&Redo Add Edges"
    w.redo()
    assert w.pipeline.stages[-1].id == edges and edges in w.node_view.cards
    assert w.node_view.current_id() == edges
    w.undo()
    w.undo()
    assert not w.pipeline.stages and not w._undo_act.isEnabled()
    assert not w.isWindowModified()  # back to the empty network it started with


def test_slider_changes_of_one_parameter_are_one_step(window, photo):  # noqa: F811
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    edges = w.pipeline.stages[-1].id
    for v in (3.0, 4.0, 5.0):
        w._on_value_changed("strength", v)
    assert w._undo_act.text() == "&Undo Change Strength"
    w._on_value_changed("blur", 4.0)
    w.undo()
    assert w.pipeline.stage(edges).values["blur"] == 2.0
    assert w.pipeline.stage(edges).values["strength"] == 5.0
    w.undo()
    assert w.pipeline.stage(edges).values["strength"] == 2.0
    assert w.node_view.current_id() == edges


def test_undo_back_to_the_saved_network_clears_the_edited_marker(window, photo, tmp_path, monkeypatch):  # noqa: F811
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    save_to(monkeypatch, tmp_path / "net.imgfx")
    assert w.save() and not w.isWindowModified()
    w.remove_stage()
    assert w.isWindowModified()
    w.undo()
    assert not w.isWindowModified() and w._undo_act.text() == "&Undo Add Edges"
    w.undo()
    assert w.isWindowModified()
    w.redo()
    assert not w.isWindowModified()


def test_card_moves_are_steps(window, photo):  # noqa: F811
    w = window()
    w.add_file(photo)
    sid = w.pipeline.stages[0].id
    before = w.pipeline.positions[sid]
    w._on_moved({sid: (500.0, 300.0)})
    assert w._undo_act.text() == "&Undo Move photo.png"
    w.undo()
    assert w.pipeline.positions[sid] == before


def test_new_network_and_reload_start_afresh(window, photo):  # noqa: F811
    w = window()
    w.add_file(photo)
    w.add_algorithm("edges")
    w.reload_algorithms()  # not a step
    assert w._undo_act.text() == "&Undo Add Edges"
    w.new_pipeline()
    assert not w._undo_act.isEnabled() and not w._redo_act.isEnabled()
