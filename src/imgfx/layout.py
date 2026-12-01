"""Automatic layout of the network view: stages in columns, flowing left to right.

Pure geometry on the stage graph (no Qt), so it is tested on its own and the GUI
only draws what it is given. Coordinates are scene units (pixels at 100 % zoom);
a position is the top-left corner of a stage's card.

`arrange` lays out a whole graph:
- each stage's column is one more than its furthest input's ("longest path"), and a
  stage without inputs (a file, a generator) sits just left of its first user, so a
  second file used late in the chain doesn't stretch an edge across the whole view;
- within a column, stages are ordered to follow their neighbours (a few barycentre
  sweeps, starting from the list order) and placed level with their inputs where there
  is room.
`place_new` finds a free spot for one added stage, `place_block` lays out stages added
together (an appended template) to the right of the rest, and `fill_missing` gives a
position to every stage that has none (all of them for a pipeline saved before the
network view, or a template).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from imgfx.graph import AlgoStage, Pipeline, Stage

# Card geometry, shared with the GUI so the layout leaves the right gaps.
CARD_WIDTH = 190.0
HEADER_HEIGHT = 22.0
PORT_SPACING = 20.0
THUMB_HEIGHT = 64.0
COLUMN_GAP = 70.0
ROW_GAP = 28.0

Pos = tuple[float, float]


def n_inputs(stage: Stage) -> int:
    return len(stage.inputs) if isinstance(stage, AlgoStage) else 0


def card_height(inputs: int) -> float:
    """A card: a header, then a body tall enough for the thumbnail and one row per input."""
    return HEADER_HEIGHT + max(THUMB_HEIGHT + 8, PORT_SPACING * inputs + 10)


def _inputs(stage: Stage, ids: set[int]) -> list[int]:
    return [i for i in stage.inputs if i is not None and i in ids] if isinstance(stage, AlgoStage) else []


def columns(stages: Sequence[Stage]) -> dict[int, int]:
    """Each stage's column. `stages` must be in evaluation order (inputs first);
    inputs outside `stages` are ignored."""
    ids = {s.id for s in stages}
    col: dict[int, int] = {}
    for s in stages:
        ins = _inputs(s, ids)
        col[s.id] = 1 + max(col[i] for i in ins) if ins else 0
    # Sources sit just left of their nearest user (never right of column 0's other content).
    users: dict[int, list[int]] = {s.id: [] for s in stages}
    for s in stages:
        for i in _inputs(s, ids):
            users[i].append(s.id)
    for s in stages:
        if not _inputs(s, ids) and users[s.id]:
            col[s.id] = max(0, min(col[u] for u in users[s.id]) - 1)
    return col


def arrange(stages: Sequence[Stage], origin: Pos = (0.0, 0.0)) -> dict[int, Pos]:
    """Positions for every stage, laid out from `origin` (top-left of the layout)."""
    if not stages:
        return {}
    ids = {s.id for s in stages}
    by_id = {s.id: s for s in stages}
    col = columns(stages)
    order = {s.id: k for k, s in enumerate(stages)}
    n = max(col.values()) + 1
    cols: list[list[int]] = [[] for _ in range(n)]
    for s in stages:
        cols[col[s.id]].append(s.id)

    neighbours: dict[int, list[int]] = {s.id: [] for s in stages}
    for s in stages:
        for i in _inputs(s, ids):
            neighbours[s.id].append(i)
            neighbours[i].append(s.id)

    # Barycentre sweeps: order each column by the mean rank of its neighbours.
    rank = {sid: k for c in cols for k, sid in enumerate(c)}
    for sweep in range(4):
        sequence = range(n) if sweep % 2 == 0 else range(n - 1, -1, -1)
        for c in sequence:
            def key(sid: int) -> tuple[float, int]:
                ns = neighbours[sid]
                return (sum(rank[x] for x in ns) / len(ns) if ns else rank[sid], order[sid])
            cols[c].sort(key=key)
            for k, sid in enumerate(cols[c]):
                rank[sid] = k

    height = {sid: card_height(n_inputs(by_id[sid])) for sid in ids}
    y: dict[int, float] = {}
    # Stack each column, then twice pull cards level with their neighbours where there is room.
    for c in cols:
        top = 0.0
        for sid in c:
            y[sid] = top
            top += height[sid] + ROW_GAP
    for _ in range(2):
        for c in cols:
            top = 0.0
            for sid in c:
                ns = neighbours[sid]
                want = sum(y[x] for x in ns) / len(ns) if ns else y[sid]
                y[sid] = max(top, want)
                top = y[sid] + height[sid] + ROW_GAP
    low = min(y.values())
    ox, oy = origin
    return {sid: (ox + col[sid] * (CARD_WIDTH + COLUMN_GAP), oy + y[sid] - low) for sid in ids}


def _overlaps(pos: Pos, h: float, placed: Iterable[tuple[Pos, float]]) -> bool:
    x, y = pos
    for (px, py), ph in placed:
        if abs(px - x) < CARD_WIDTH + COLUMN_GAP / 2 and y < py + ph + ROW_GAP and py < y + h + ROW_GAP:
            return True
    return False


def _boxes(pipeline: Pipeline, skip: set[int]) -> list[tuple[Pos, float]]:
    return [(pipeline.positions[s.id], card_height(n_inputs(s))) for s in pipeline.stages
            if s.id in pipeline.positions and s.id not in skip]


def place_new(pipeline: Pipeline, stage_id: int) -> Pos:
    """A free spot for one stage: right of its first placed input, level with it, moved
    down past any card in the way. Without a placed input: below everything."""
    stage = pipeline.stage(stage_id)
    placed = _boxes(pipeline, {stage_id})
    h = card_height(n_inputs(stage))
    sources = [i for i in (stage.inputs if isinstance(stage, AlgoStage) else ())
               if i is not None and i in pipeline.positions]
    if sources:
        sx, sy = pipeline.positions[sources[0]]
        x, y = sx + CARD_WIDTH + COLUMN_GAP, sy
    elif placed:
        x = min(p[0] for p, _ in placed)
        y = max(p[1] + ph for p, ph in placed) + ROW_GAP
    else:
        x = y = 0.0
    while _overlaps((x, y), h, placed):
        y += PORT_SPACING
    return (x, y)


def place_block(pipeline: Pipeline, ids: Sequence[int]) -> dict[int, Pos]:
    """Positions for stages added together (an appended template): to the right of every
    other placed stage, top-aligned with the highest stage that feeds them. If they all
    have positions already (a template saved with its layout), that arrangement is kept
    and moved; otherwise they are laid out among themselves."""
    chosen = set(ids)
    stages = [s for s in pipeline.stages if s.id in chosen]
    others = _boxes(pipeline, chosen)
    if not others:
        x, y = 0.0, 0.0
    else:
        x = max(p[0] for p, _ in others) + CARD_WIDTH + COLUMN_GAP
        feeds = [pipeline.positions[i][1] for s in stages if isinstance(s, AlgoStage)
                 for i in s.inputs if i is not None and i not in chosen and i in pipeline.positions]
        y = min(feeds) if feeds else min(p[1] for p, _ in others)
    if stages and all(s.id in pipeline.positions for s in stages):
        own = {s.id: pipeline.positions[s.id] for s in stages}
        left, top = min(px for px, _ in own.values()), min(py for _, py in own.values())
        return {sid: (x + px - left, y + py - top) for sid, (px, py) in own.items()}
    return arrange(stages, (x, y))


def place_below(pipeline: Pipeline, ids: Sequence[int]) -> dict[int, Pos]:
    """Positions for an imported network: below every other placed stage, left-aligned
    with them, a few rows down. Its saved arrangement is kept if every stage has a
    position; otherwise it is laid out among itself."""
    chosen = set(ids)
    stages = [s for s in pipeline.stages if s.id in chosen]
    others = _boxes(pipeline, chosen)
    if not others:
        x, y = 0.0, 0.0
    else:
        x = min(p[0] for p, _ in others)
        y = max(p[1] + h for p, h in others) + 3 * ROW_GAP
    if stages and all(s.id in pipeline.positions for s in stages):
        own = {s.id: pipeline.positions[s.id] for s in stages}
        left, top = min(px for px, _ in own.values()), min(py for _, py in own.values())
        block = {sid: (x + px - left, y + py - top) for sid, (px, py) in own.items()}
    else:
        block = arrange(stages, (x, y))
    # Stages fed from outside the block (a file it shares with the rest) go right of their
    # inputs, so those edges still flow left to right.
    shift = 0.0
    for s in stages:
        if isinstance(s, AlgoStage):
            for i in s.inputs:
                if i is not None and i not in chosen and i in pipeline.positions:
                    shift = max(shift, pipeline.positions[i][0] + CARD_WIDTH + COLUMN_GAP - block[s.id][0])
    return {sid: (px + shift, py) for sid, (px, py) in block.items()}


def place_copies(pipeline: Pipeline, copies: dict[int, int]) -> dict[int, Pos]:
    """Positions for duplicated stages ({original: copy}): the originals' arrangement,
    moved straight down until no copy overlaps another card."""
    own = {c: pipeline.positions[o] for o, c in copies.items() if o in pipeline.positions}
    missing = [c for c in copies.values() if c not in own]
    if not own:
        return {c: place_new(pipeline, c) for c in missing}
    placed = _boxes(pipeline, set(copies.values()))
    heights = {c: card_height(n_inputs(pipeline.stage(c))) for c in own}
    top = min(y for _, y in own.values())
    dy = max(y + heights[c] for c, (_, y) in own.items()) - top + ROW_GAP
    while any(_overlaps((x, y + dy), heights[c], placed) for c, (x, y) in own.items()):
        dy += PORT_SPACING
    result = {c: (x, y + dy) for c, (x, y) in own.items()}
    for c in missing:  # a stage that had no position: placed like a new one
        pipeline.positions.update(result)
        result[c] = place_new(pipeline, c)
    return result


def arrange_in_place(pipeline: Pipeline, ids: Sequence[int]) -> dict[int, Pos]:
    """Lay out some stages among themselves (Arrange with several cards selected), with
    the top-left corner where their top-left one was."""
    chosen = set(ids)
    stages = [s for s in pipeline.stages if s.id in chosen]
    placed = [pipeline.positions[s.id] for s in stages if s.id in pipeline.positions]
    origin = (min(p[0] for p in placed), min(p[1] for p in placed)) if placed else (0.0, 0.0)
    return arrange(stages, origin)


def fill_missing(pipeline: Pipeline) -> list[int]:
    """Give every stage without a position one: the whole graph is arranged if no stage
    has a position, otherwise each missing stage is placed like a new one. Returns the
    ids that were placed."""
    missing = [s.id for s in pipeline.stages if s.id not in pipeline.positions]
    if not missing:
        return []
    if len(missing) == len(pipeline.stages):
        pipeline.positions.update(arrange(pipeline.stages))
    else:
        for sid in missing:
            pipeline.set_position(sid, place_new(pipeline, sid))
    return missing
