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
