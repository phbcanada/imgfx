"""The network view: cards, edges, selection and moves."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from imgfx import fields  # noqa: E402
from imgfx.graph import Pipeline  # noqa: E402
from imgfx.gui.node_view import Edge, NodeView  # noqa: E402
from tests.test_graph import algos, make_alg  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pipeline():
    found, _ = algos()
    found["over"] = make_alg("over", lambda image, ctx: image, ["image"], ["image"])
    p = Pipeline()
    f = p.add_file("a.png")
    e = p.add_algorithm(found["edges"], found)
    u = p.add_algorithm(found["push"], found)
    g = p.add_algorithm(found["over"], found)
    p.set_input(g, 0, e)  # a scalar into an image input: converted to grey
    return p, found, (f, e, u, g)


def edges(view):
    return [i for i in view.view.scene().items() if isinstance(i, Edge)]


def test_cards_and_edges(app):
    p, found, (f, e, u, g) = pipeline()
    v = NodeView()
    v.refresh(p, found, {}, {}, select=e)
    assert set(v.cards) == {f, e, u, g}
    assert v.current_id() == e
    hows = {(x.source.stage_id, x.target.stage_id, x.k): x.how for x in edges(v)}
    assert hows == {(f, e, 0): "", (f, u, 0): "", (e, u, 1): "", (e, g, 0): fields.GREY}
    # Without saved positions the cards are laid out left to right.
    assert v.cards[f].pos().x() < v.cards[e].pos().x() < v.cards[u].pos().x()
    assert v.cards[u].is_output is False and v.cards[g].is_output is True


def test_saved_positions_are_used_and_moves_reported(app):
    p, found, (f, e, u, g) = pipeline()
    p.set_position(e, (500, 40))
    v = NodeView()
    v.refresh(p, found, {}, {})
    assert (v.cards[e].pos().x(), v.cards[e].pos().y()) == (500, 40)
    seen = []
    v.moved.connect(seen.append)
    v.select(u)
    v.cards[u].setPos(900, 300)
    v.view.cards_moved()
    assert seen == [{u: (900.0, 300.0)}]
    edge = next(x for x in edges(v) if x.target is v.cards[u] and x.k == 1)
    assert edge.path().elementAt(edge.path().elementCount() - 1).x == v.cards[u].in_port(1).x()


def test_selection_signal_and_types(app):
    p, found, (f, e, u, g) = pipeline()
    v = NodeView()
    v.refresh(p, found, {}, {})
    seen = []
    v.selected.connect(seen.append)
    v.select(u)
    v.select(None)
    assert seen[-2:] == [u, None]
    v.set_types({f: "rgba"})
    assert v.cards[f].out_kind == "rgba"


def test_a_click_on_the_background_keeps_the_selection(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    p, found, (f, e, u, g) = pipeline()
    v = NodeView()
    v.resize(800, 400)
    v.show()
    v.refresh(p, found, {}, {}, select=e)
    corner = v.view.mapFromScene(v.view.sceneRect().topLeft()) + QPoint(5, 5)
    QTest.mouseClick(v.view.viewport(), Qt.MouseButton.LeftButton, pos=corner)
    assert v.current_id() == e
    card = v.cards[u]
    QTest.mouseClick(v.view.viewport(), Qt.MouseButton.LeftButton,
                     pos=v.view.mapFromScene(card.mapToScene(card.boundingRect().center())))
    assert v.current_id() == u
    v.close()


# --- editing ---------------------------------------------------------------------

def shown(p, found, select=None):
    v = NodeView()
    v.resize(1200, 500)
    v.show()
    v.refresh(p, found, {}, {}, select=select)
    return v


def drag(v, a, b):
    """Press at scene point `a`, move and release at scene point `b`."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    vp = v.view.viewport()
    pa, pb = v.view.mapFromScene(a), v.view.mapFromScene(b)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, pos=pa)
    QTest.mouseMove(vp, pb)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=pb)


def test_link_status_checks_types_conversions_and_cycles(app):
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found)
    assert v.link_status(f, e, 0) == "fit"
    assert v.link_status(e, g, 0) == "convert"   # scalar into an image input
    assert v.link_status(f, u, 1) == "convert"   # a file may be rgba: its alpha as the scalar
    assert v.link_status(u, e, 0) == "no"        # u depends on e: a cycle
    assert v.link_status(e, e, 0) == "no"
    v.close()


def test_dragging_from_an_output_to_an_input_connects(app):
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found)
    seen = []
    v.connect_requested.connect(seen.append)
    drag(v, v.cards[f].out_port(), v.cards[g].in_port(0))
    assert seen == [[(g, 0, f)]]
    # Hints are cleared and the temporary line removed afterwards.
    assert all(not c.hints and c.out_hint is None for c in v.cards.values())
    drag(v, v.cards[u].out_port(), v.cards[e].in_port(0))  # a cycle: nothing happens
    assert len(seen) == 1
    v.close()


def test_dragging_from_an_empty_input_to_an_output_connects(app):
    p, found, (f, e, u, g) = pipeline()
    p.set_input(g, 0, None)
    v = shown(p, found)
    seen = []
    v.connect_requested.connect(seen.append)
    drag(v, v.cards[g].in_port(0), v.cards[u].out_port())
    assert seen == [[(g, 0, u)]]
    v.close()


def test_dragging_a_connected_input_reroutes_or_disconnects(app):
    from PySide6.QtCore import QPointF
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found)
    seen = []
    v.connect_requested.connect(seen.append)
    drag(v, v.cards[g].in_port(0), v.cards[u].in_port(0))   # e's edge into g moves to u's image input
    assert seen[-1] == [(g, 0, None), (u, 0, e)]
    drag(v, v.cards[g].in_port(0), v.cards[g].in_port(0))   # dropped back: no change
    assert len(seen) == 1
    empty = v.cards[g].out_port() + QPointF(300, 300)
    drag(v, v.cards[g].in_port(0), empty)                    # dropped on the canvas: disconnected
    assert seen[-1] == [(g, 0, None)]
    v.close()


def test_add_menu_offers_only_algorithms_that_take_the_source(app):
    from PySide6.QtCore import QPointF
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found)
    from imgfx.algorithms import LoadError
    from pathlib import Path
    found["flow"] = make_alg("flow", lambda field, ctx: field, ["field"], ["vector"])
    v.set_algorithms(list(found.values()) + [LoadError("bad", Path("bad.py"), "broken")])

    def names(menu):
        out = []
        for a in menu.actions():
            out += names(a.menu()) if a.menu() else [a.text()]
        return out
    # A scalar fits every input but a vector one (into an image input it becomes grey).
    assert set(names(v.add_menu(QPointF(0, 0), e))) == {"Gain", "Edges", "Push", "Over"}
    everything = names(v.add_menu(QPointF(0, 0), None))
    assert "+ File…" in everything and "Gain" in everything and any("bad.py" in n for n in everything)
    added = []
    v.add_algorithm_at.connect(lambda *a: added.append(a))
    menu = v.add_menu(QPointF(100, 200), e)
    next(a for m in menu.actions() if m.menu() for a in m.menu().actions() if a.text() == "Push").trigger()
    assert added[0][:2] == ("push", e) and added[0][2][0] == 100
    v.close()


def test_home_scrolls_to_the_cards_without_zooming(app):
    p, found, _ = pipeline()
    v = NodeView()
    v.resize(300, 200)
    v.show()
    v.refresh(p, found, {}, {})
    app.processEvents()
    v.view.centerOn(5000, 5000)
    v.fit()
    assert v.view.transform().m11() == 1.0
    port = v.view.viewport().rect()
    seen = v.view.mapToScene(port).boundingRect()
    rect = v.view.cards_rect()
    assert seen.left() <= rect.left() + 1 and seen.top() <= rect.top() + 1  # the first cards show
    v.close()


def test_bar_has_one_drop_down_per_category(app):
    from pathlib import Path
    from imgfx.algorithms import LoadError
    p, found, _ = pipeline()
    v = shown(p, found)
    v.set_algorithms(list(found.values()) + [LoadError("bad", Path("bad.py"), "broken")])
    titles = [b.property("category") for b in v._category_buttons]
    assert titles[-1] == "⚠" and len(set(titles)) == len(titles)
    for b in v._category_buttons:  # one level deep: no submenus
        assert all(a.menu() is None for a in b.menu().actions())
    added = []
    v.add_algorithm_requested.connect(added.append)
    alg = next(iter(found.values()))
    b = next(b for b in v._category_buttons if b.property("category") == alg.category)
    next(a for a in b.menu().actions() if a.text() == alg.name).trigger()
    assert added == [alg.id]
    v.set_algorithms(list(found.values()))  # rebuilt, not appended
    assert "⚠" not in [b.property("category") for b in v._category_buttons]
    v.close()


# --- selecting several cards ------------------------------------------------------

def click_card(v, card, modifier=None):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    pos = v.view.mapFromScene(card.mapToScene(card.boundingRect().center()))
    QTest.mouseClick(v.view.viewport(), Qt.MouseButton.LeftButton,
                     modifier or Qt.KeyboardModifier.NoModifier, pos)


def test_shift_and_cmd_click_add_and_remove_cards(app):
    from PySide6.QtCore import Qt
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found, select=e)
    click_card(v, v.cards[u], Qt.KeyboardModifier.ShiftModifier)
    assert v.selected_ids() == [e, u] and v.current_id() == u  # the one clicked last is shown
    click_card(v, v.cards[g], Qt.KeyboardModifier.ControlModifier)
    assert v.selected_ids() == [e, u, g]
    click_card(v, v.cards[u], Qt.KeyboardModifier.ShiftModifier)  # out again
    assert v.selected_ids() == [e, g] and v.current_id() in (e, g)
    click_card(v, v.cards[f])  # a plain click selects one
    assert v.selected_ids() == [f]
    v.close()


def test_shift_drag_on_the_background_selects_a_box(app):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    p, found, (f, e, u, g) = pipeline()
    for sid, pos in zip((f, e, u, g), [(0, 0), (300, 0), (600, 0), (600, 400)]):
        p.set_position(sid, pos)
    v = shown(p, found, select=f)
    a, b = v.cards[e].sceneBoundingRect(), v.cards[u].sceneBoundingRect()
    vp = v.view.viewport()
    start = v.view.mapFromScene(QPointF(a.left() - 10, min(a.top(), b.top()) - 10))
    end = v.view.mapFromScene(QPointF(b.left() + 20, max(a.bottom(), b.bottom()) + 10))
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, start)
    QTest.mouseMove(vp, end)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, end)
    assert set(v.selected_ids()) == {e, u}
    assert v.view.dragMode() == v.view.DragMode.ScrollHandDrag  # panning again afterwards
    v.close()


def test_several_cards_move_together_and_survive_a_refresh(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    p, found, (f, e, u, g) = pipeline()
    v = shown(p, found)
    v.select_many([e, g], primary=g)
    assert v.current_id() == g
    seen = []
    v.moved.connect(seen.append)
    start = {sid: v.cards[sid].pos() for sid in (e, g)}
    card = v.cards[e]
    centre = card.mapToScene(card.boundingRect().center())
    drag(v, centre, centre + type(centre)(60, 40))
    assert set(seen[-1]) == {e, g}
    for sid in (e, g):
        assert v.cards[sid].pos() == start[sid] + type(centre)(60, 40)
    v.refresh(p, found, {}, {})
    assert v.selected_ids() == [e, g] and v.current_id() == e  # the card dragged
    QTest.keyClick(v.view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)  # Select All
    assert v.selected_ids() == [f, e, u, g]
    v.close()


def test_power_button_toggles_its_own_card_and_not_the_output(app):
    p, found, (f, e, u, g) = pipeline()
    p.set_enabled(u, False)
    v = shown(p, found, select=e)
    assert v.cards[g].power is None  # the output stage has no button
    toggled = []
    v.toggle_requested.connect(toggled.append)
    for sid in (f, u):
        button = v.cards[sid].power
        assert button is not None
        click_card(v, button)
        assert toggled[-1] == sid
    assert v.selected_ids() == [e]  # the button doesn't change the selection
    # Drawn at full strength on a faded (disabled) card.
    assert v.cards[u].opacity() < 1 and v.cards[u].power.effectiveOpacity() == 1
    v.close()
