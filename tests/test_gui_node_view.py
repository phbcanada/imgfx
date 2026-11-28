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


def test_zoom_stays_between_the_limits_and_shows_its_percentage(app):
    from imgfx.gui.node_view import MAX_ZOOM, MIN_ZOOM
    p, found, _ = pipeline()
    v = NodeView()
    v.resize(800, 400)
    v.show()
    v.refresh(p, found, {}, {})
    app.processEvents()
    v.fit()
    assert MIN_ZOOM <= v.view.zoom() <= MAX_ZOOM
    for _ in range(20):
        v.view.zoom_by(2.0, centred=True)
    assert v.view.zoom() == pytest.approx(MAX_ZOOM) and v._zoom_label.text() == "100 %"
    for _ in range(20):
        v.view.zoom_by(0.5, centred=True)
    fitted = v.view.fit_zoom()  # never below the size that shows every card
    assert MIN_ZOOM <= fitted < MAX_ZOOM and v.view.zoom() == pytest.approx(fitted)
    assert v._zoom_label.text() == f"{fitted * 100:.0f} %"
    v._zoom_label.click()  # back to 100 %
    assert v.view.zoom() == pytest.approx(1.0)
    v.close()


def test_double_click_on_the_background_toggles_100_percent_and_fit(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    p, found, _ = pipeline()
    v = NodeView()
    v.resize(400, 250)
    v.show()
    v.refresh(p, found, {}, {})
    app.processEvents()
    v.fit()
    fitted = v.view.zoom()
    assert fitted < 1.0
    corner = QPoint(3, 3)  # empty canvas
    assert v.view.itemAt(corner) is None
    QTest.mouseDClick(v.view.viewport(), Qt.MouseButton.LeftButton, pos=corner)
    assert v.view.zoom() == pytest.approx(1.0)
    QTest.mouseDClick(v.view.viewport(), Qt.MouseButton.LeftButton, pos=corner)
    assert v.view.zoom() == pytest.approx(fitted)
    v.close()
