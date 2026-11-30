"""Automatic layout of the network view."""

import pytest

from imgfx import document, layout
from imgfx.graph import AlgoStage, Pipeline
from imgfx.layout import CARD_WIDTH, COLUMN_GAP, card_height, n_inputs
from tests.test_graph import algos

TEMPLATES = document.list_templates([(document.builtin_templates_dir(), True)])
STEP = CARD_WIDTH + COLUMN_GAP


def boxes_overlap(p: Pipeline) -> list[tuple[int, int]]:
    out = []
    items = [(s.id, p.positions[s.id], card_height(n_inputs(s))) for s in p.stages]
    for k, (a, (ax, ay), ah) in enumerate(items):
        for b, (bx, by), bh in items[k + 1:]:
            if abs(ax - bx) < CARD_WIDTH and ay < by + bh and by < ay + ah:
                out.append((a, b))
    return out


def edges_flow_right(p: Pipeline) -> bool:
    return all(p.positions[i][0] < p.positions[s.id][0] for s in p.stages if isinstance(s, AlgoStage)
               for i in s.inputs if i is not None)


def chain():
    """f -> e -> u(f, e), plus a second file g feeding a late stage."""
    found, _ = algos()
    p = Pipeline()
    f = p.add_file("a.png")
    e = p.add_algorithm(found["edges"], found)
    u = p.add_algorithm(found["push"], found)
    g = p.add_file("b.png")
    v = p.add_algorithm(found["push"], found)
    p.set_input(v, 0, g)
    p.set_input(v, 1, e)
    return p, found, (f, e, u, g, v)


def test_columns_follow_the_longest_path_and_sources_sit_by_their_users():
    p, _, (f, e, u, g, v) = chain()
    col = layout.columns(p.stages)
    assert col == {f: 0, e: 1, u: 2, g: 1, v: 2}


def test_arrange_flows_right_without_overlaps():
    p, _, ids = chain()
    p.positions = layout.arrange(p.stages)
    assert set(p.positions) == set(ids)
    assert edges_flow_right(p) and boxes_overlap(p) == []
    assert min(x for x, _ in p.positions.values()) == 0 and min(y for _, y in p.positions.values()) == 0


def test_arrange_aligns_a_simple_chain():
    found, _ = algos()
    p = Pipeline()
    f = p.add_file("a.png")
    g1 = p.add_algorithm(found["gain"], found)
    g2 = p.add_algorithm(found["gain"], found)
    pos = layout.arrange(p.stages)
    assert pos == {f: (0, 0), g1: (STEP, 0), g2: (2 * STEP, 0)}


def test_place_new_goes_right_of_its_input_and_avoids_cards():
    found, _ = algos()
    p = Pipeline()
    f = p.add_file("a.png")
    g1 = p.add_algorithm(found["gain"], found)
    layout.fill_missing(p)
    g2 = p.add_algorithm(found["gain"], found)
    p.set_input(g2, 0, f)  # a second user of f: g1's spot is taken
    pos = layout.place_new(p, g2)
    assert pos[0] == p.positions[g1][0] and pos[1] > p.positions[g1][1]
    p.set_position(g2, pos)
    assert boxes_overlap(p) == []


def test_fill_missing_arranges_all_or_places_the_new_ones():
    p, found, ids = chain()
    assert layout.fill_missing(p) == list(s.id for s in p.stages)
    before = dict(p.positions)
    w = p.add_algorithm(found["gain"], found)
    assert layout.fill_missing(p) == [w]
    assert {k: v for k, v in p.positions.items() if k != w} == before
    assert layout.fill_missing(p) == []


def test_place_block_puts_appended_stages_to_the_right():
    p, found, ids = chain()
    layout.fill_missing(p)
    other, _, _ = chain()
    added = p.append(other, found, feed=ids[-1])
    right = max(x for x, _ in p.positions.values())
    block = layout.place_block(p, added)
    assert set(block) == set(added) and min(x for x, _ in block.values()) > right
    p.positions.update(block)
    assert edges_flow_right(p) and boxes_overlap(p) == []


@pytest.mark.parametrize("info", TEMPLATES, ids=lambda t: t.name)
def test_templates_lay_out_cleanly(info):
    p = document.load(info.path).pipeline
    p.positions.clear()
    layout.fill_missing(p)
    assert edges_flow_right(p), info.name
    assert boxes_overlap(p) == [], info.name


def test_place_block_keeps_a_saved_arrangement():
    p, found, ids = chain()
    layout.fill_missing(p)
    other, _, (of, oe, ou, og, ov) = chain()
    other.positions = {of: (0, 0), oe: (300, 50), ou: (600, 0), og: (300, 400), ov: (600, 400)}
    added = p.append(other, found, feed=ids[-1])  # `of` is replaced by the feed
    block = layout.place_block(p, added)
    right = max(x for x, _ in (p.positions[i] for i in ids))
    xs = sorted({x for x, _ in block.values()})
    assert xs[0] > right and [x - xs[0] for x in xs] == [0, 300]
    rel = {sid: (x - xs[0], y) for sid, (x, y) in block.items()}
    assert rel[added[2]][1] - rel[added[0]][1] == 350  # og is 350 below oe, as saved


def test_templates_keep_positions():
    from imgfx import document as doc_mod
    p, found, ids = chain()
    layout.fill_missing(p)
    t = doc_mod.make_template(p, "T", "", {ids[0]: ("Photo", ""), ids[3]: ("Other", "")})
    q = doc_mod.apply_template(doc_mod.from_json(doc_mod.to_json(t, None), None))
    assert q.positions == {k: (round(x, 1), round(y, 1)) for k, (x, y) in p.positions.items()}


def test_place_below_puts_an_imported_network_under_the_rest():
    p, found, ids = chain()
    layout.fill_missing(p)
    bottom = max(y + card_height(n_inputs(p.stage(i))) for i, (_, y) in p.positions.items())
    left = min(x for x, _ in p.positions.values())
    other, _, _ = chain()
    added = p.import_network(other, found)
    block = layout.place_below(p, added)
    assert set(block) == set(added)
    assert min(x for x, _ in block.values()) >= left and min(y for _, y in block.values()) > bottom
    p.positions.update(block)
    assert edges_flow_right(p) and boxes_overlap(p) == []


def test_arrange_in_place_keeps_the_top_left_corner():
    p, found, ids = chain()
    p.positions = {i: (1000 + 37 * k, 500 - 11 * k) for k, i in enumerate(ids)}
    chosen = ids[:3]
    block = layout.arrange_in_place(p, chosen)
    assert set(block) == set(chosen)
    assert min(x for x, _ in block.values()) == 1000 and min(y for _, y in block.values()) == 478
