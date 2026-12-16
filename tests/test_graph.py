from pathlib import Path

import numpy as np
import pytest

from imgfx import algorithms
from imgfx.graph import (
    AlgoStage, Evaluator, FileStage, NeedsRun, Pipeline, PipelineError, StageCache, StageError,
)


def make_alg(alg_id, run, inputs=(), types=(), output="same", params=None, live=True, aligns=False):
    parsed = {}
    for name, spec in (params or {}).items():
        errors = []
        parsed[name] = algorithms._parse_param(name, spec, errors)
        assert not errors
    return algorithms.Algorithm(
        id=alg_id, path=Path(f"{alg_id}.py"), name=alg_id.title(), description="", inputs=tuple(inputs),
        output=output, params=parsed, run=run, input_types=tuple(types), file_hash=alg_id, live=live,
        aligns=aligns,
    )


class Counter:
    def __init__(self):
        self.calls = 0


def algos():
    """gain: image -> same; edges: image -> scalar; push: image + scalar -> same."""
    counts = {"gain": Counter(), "edges": Counter(), "push": Counter()}

    def gain(image, amount, ctx):
        counts["gain"].calls += 1
        return image * np.float32(amount)

    def edges(image, ctx):
        counts["edges"].calls += 1
        return image[..., 0].copy()

    def push(image, mask, ctx):
        counts["push"].calls += 1
        return image + mask[..., None]

    found = {
        "gain": make_alg("gain", gain, ["image"], ["image"],
                         params={"amount": {"type": "float", "default": 2.0, "min": 0, "max": 10}}),
        "edges": make_alg("edges", edges, ["image"], ["image"], output="scalar"),
        "push": make_alg("push", push, ["image", "mask"], ["image", "scalar"]),
    }
    return found, counts


@pytest.fixture
def photo(tmp_path, write_img):
    return write_img(tmp_path / "photo.png", np.full((30, 40, 3), 128, np.uint8))


def chain(photo):
    """photo -> edges -> push(photo, edges)"""
    found, counts = algos()
    p = Pipeline()
    f = p.add_file(photo)
    e = p.add_algorithm(found["edges"], found)
    u = p.add_algorithm(found["push"], found)
    return p, found, counts, (f, e, u)


# --- editing -------------------------------------------------------------------------

def test_add_algorithm_wires_nearest_compatible_inputs(photo):
    p, found, _, (f, e, u) = chain(photo)
    assert p.stage(e).inputs == (f,)
    assert p.stage(u).inputs == (f, e)  # image from the file, mask from the scalar stage
    assert p.output_id() == u


def test_first_input_prefers_the_canvas_chain_over_a_second_file(photo, tmp_path, write_img):
    found, _ = algos()
    found["mix"] = make_alg("mix", lambda a, b, ctx: a, ["a", "b"], ["image", "image"])
    p = Pipeline()
    f1 = p.add_file(photo)
    f2 = p.add_file(write_img(tmp_path / "b.png", np.zeros((5, 5, 3), np.uint8)))
    m = p.add_algorithm(found["mix"], found)
    assert p.stage(m).inputs == (f1, f2)


def test_add_after_a_stage_inserts_there(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found, after=f)
    assert [s.id for s in p.stages] == [f, g, e, u]
    assert p.stage(g).inputs == (f,)


def test_unconnectable_input_is_none():
    found, _ = algos()
    p = Pipeline()
    s = p.add_algorithm(found["edges"], found)
    assert p.stage(s).inputs == (None,)


def test_remove_reconnects_users(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found, after=f)  # f, g, e, u
    p.set_input(e, 0, g)
    p.set_input(u, 0, g)
    p.remove(g, found)
    assert [s.id for s in p.stages] == [f, e, u]
    assert p.stage(e).inputs == (f,) and p.stage(u).inputs == (f, e)


def test_remove_leaves_incompatible_inputs_unconnected(photo):
    p, found, _, (f, e, u) = chain(photo)
    p.set_output(e)
    p.remove(e, found)  # edges' input is an image; push wants a scalar there
    assert [s.id for s in p.stages] == [f, u]
    assert p.stage(u).inputs == (f, None)
    assert p.output is None
    p.remove(f, found)
    assert p.stage(u).inputs == (None, None)


def test_move_keeps_inputs_before_users(photo):
    p, found, _, (f, e, u) = chain(photo)
    assert not p.can_move(e, 0) and not p.can_move(u, 1)
    g = p.add_algorithm(found["gain"], found, after=f)  # f, g, e, u; g is unused
    assert p.can_move(g, 3)
    p.move(g, 3)
    assert [s.id for s in p.stages] == [f, e, u, g]
    with pytest.raises(PipelineError):
        p.move(f, 3)


def test_set_input_refuses_cycles(photo):
    p, _, _, (f, e, u) = chain(photo)
    with pytest.raises(PipelineError, match="cycle"):
        p.set_input(e, 0, u)
    with pytest.raises(PipelineError, match="cycle"):
        p.set_input(e, 0, e)
    assert not p.can_connect(e, u) and p.can_connect(u, f)
    p.set_input(u, 1, None)
    assert p.stage(u).inputs == (f, None)


def test_set_input_from_a_later_stage_resorts_the_list(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found)  # f, e, u, g(u)
    p.set_input(g, 0, f)                        # g now independent of u
    p.set_input(e, 0, g)                        # e uses g, which comes later
    assert [s.id for s in p.stages] == [f, g, e, u]
    assert p.stage(e).inputs == (g,) and p.stage(u).inputs == (f, e)
    before = [s.id for s in p.stages]
    p.set_input(u, 0, g)                        # already in order: nothing moves
    assert [s.id for s in p.stages] == before


def test_resort_moves_dependents_along(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found)  # f, e, u, g
    p.set_input(g, 0, f)
    p.set_input(e, 0, g)                        # e and u (which uses e) follow g
    order = [s.id for s in p.stages]
    assert order.index(g) < order.index(e) < order.index(u)


def test_canvas_file_can_be_marked(photo, tmp_path, write_img):
    other = write_img(tmp_path / "big.png", np.full((60, 80, 3), 10, np.uint8))
    p = Pipeline()
    f = p.add_file(photo)
    g = p.add_file(other)
    assert p.snapshot().canvas_file().id == f
    p.set_canvas_file(g)
    assert p.snapshot().canvas_file().id == g
    c = Evaluator({}, StageCache(), max_long_side=200, cache_dir=tmp_path).canvas(p.snapshot())
    assert (c.full_width, c.full_height) == (80, 60)
    q = Pipeline.loads(p.dumps())
    assert q.canvas_id == g and q.snapshot().canvas_file().id == g
    p.remove(g, {})
    assert p.canvas_id is None and p.snapshot().canvas_file().id == f
    found, _ = algos()
    e = p.add_algorithm(found["edges"], found)
    with pytest.raises(PipelineError, match="not a file"):
        p.set_canvas_file(e)


def test_positions_round_trip_and_are_optional(photo):
    p, found, _, (f, e, u) = chain(photo)
    p.set_position(e, (120.04, -30))
    data = p.to_json()
    assert [d.get("pos") for d in data["stages"]] == [None, [120.0, -30.0], None]
    q = Pipeline.from_json(data)
    assert q.positions == {e: (120.0, -30.0)}
    p.remove(e, found)
    assert p.positions == {}
    assert "canvas_file" not in data


def test_append_copies_positions(photo):
    p, found, _, (f, e, u) = chain(photo)
    other, ofound, _, (of, oe, ou) = chain(photo)
    other.set_position(oe, (5, 6))
    added = p.append(other, found, feed=u)
    assert [p.positions.get(i) for i in added] == [(5.0, 6.0), None]


def test_duplicate_copies_stages_and_keeps_a_copied_chain_together(photo):
    p, found, _, (f, e, u) = chain(photo)
    p.set_enabled(e, False)
    out = p.output_id()
    copies = p.duplicate([e, u])
    ce, cu = copies[e], copies[u]
    assert [s.id for s in p.stages] == [f, e, u, ce, cu]
    assert p.stage(ce).inputs == (f,) and not p.stage(ce).enabled
    assert p.stage(cu).inputs == (f, ce)  # the copied edges, not the original
    assert p.stage(u).inputs == (f, e) and p.output_id() == out
    one = p.duplicate([u])[u]
    assert p.stage(one).inputs == (f, e) and p.stage(one).values == p.stage(u).values
    assert p.stage(one).values is not p.stage(u).values
    cf = p.duplicate([f])[f]
    assert p.stage(cf).path == p.stage(f).path and p.users(cf) == []


def test_edits_replace_stages_so_snapshots_stay_unchanged(photo):
    p, _, _, (f, e, u) = chain(photo)
    snap = p.snapshot()
    p.set_input(u, 1, None)
    assert snap.stage(u).inputs == (f, e)


def test_restoring_a_state_undoes_edits_with_side_effects(photo, tmp_path, write_img):
    p, found, _, (f, e, u) = chain(photo)
    p.set_position(f, (0, 0))
    p.set_canvas_file(f)
    p.set_output(e)
    doc, state = p.to_json(found), p.state()
    assert p.state() == state  # states compare by value

    def edits():
        yield lambda: p.remove(e, found)  # reconnects users
        yield lambda: p.set_value(u, "x", 1)
        yield lambda: p.duplicate([e, u])
        yield lambda: p.set_input(e, 0, p.add_file(photo))  # re-sorts the list
        yield lambda: p.set_position(u, (5, 6))
        other = Pipeline()
        other.add_file(write_img(tmp_path / "other.png", np.zeros((10, 10, 3), np.uint8)))
        other.add_algorithm(found["edges"], found)
        yield lambda: p.import_network(other, found)
        yield lambda: (p.set_output(None), p.set_canvas_size(10, 20), p.set_enabled(e, False))

    for edit in edits():
        edit()
        assert p.state() != state
        p.restore(state)
        assert p.to_json(found) == doc and p.state() == state


def test_restore_never_reuses_stage_ids(photo):
    p, found, _, _ = chain(photo)
    state = p.state()
    added = p.add_algorithm(found["edges"], found)
    p.restore(state)
    assert p.add_algorithm(found["edges"], found) != added
    redo = Pipeline()
    redo.restore(p.state())  # a fresh pipeline picks up ids above the restored ones
    assert redo.add_file("x.png") > max(s.id for s in p.stages)


def test_output_is_the_marked_stage_or_the_last(photo):
    p, _, _, (f, e, u) = chain(photo)
    p.set_output(e)
    assert p.output_id() == e
    p.set_output(None)
    assert p.output_id() == u


def test_update_algorithms_keeps_values_and_fits_inputs(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found)
    p.set_value(g, "amount", 50)
    p.update_algorithms(found)
    assert p.stage(g).values == {"amount": 10.0}  # re-coerced to max
    found["push"] = make_alg("push", lambda image, ctx: image, ["image"], ["image"])
    p.update_algorithms(found)
    assert p.stage(u).inputs == (f,)


def test_json_round_trip(photo):
    p, found, _, (f, e, u) = chain(photo)
    p.set_output(e)
    q = Pipeline.loads(p.dumps())
    assert q.stages == p.stages and q.output == e
    assert q.add_file(photo) == max(f, e, u) + 1


def test_json_rejects_bad_order():
    data = {"version": 1, "output": None, "stages": [
        {"id": 1, "kind": "algorithm", "algorithm": "gain", "values": {}, "inputs": [2]},
        {"id": 2, "kind": "file", "path": "x.png"},
    ]}
    with pytest.raises(PipelineError):
        Pipeline.from_json(data)


def test_json_version_3_records_names_hashes_and_slots(photo):
    p, found, _, (f, e, u) = chain(photo)
    data = p.to_json(found)
    assert data["format"] == "imgfx-pipeline" and data["version"] == 3
    assert data["stages"][1]["name"] == "Edges" and data["stages"][1]["hash"] == "edges"
    q = Pipeline.loads(Pipeline.from_json(data).dumps())  # ids, values and wiring survive
    assert q.stages == Pipeline.from_json(data).stages
    slot = Pipeline.from_json({**data, "stages": [{"id": 1, "kind": "file", "path": None, "slot": "Photo",
                                                    "hint": "any photo"}]})
    assert slot.stage(1).path is None and slot.stage(1).slot == "Photo" and slot.empty_slots() == [1]
    assert Pipeline.loads(slot.dumps()).stage(1) == slot.stage(1)


def test_json_versions_and_formats():
    stages = [{"id": 1, "kind": "file", "path": "x.png"}]
    assert Pipeline.from_json({"version": 1, "output": 1, "stages": stages}).output == 1  # an old autosave
    with pytest.raises(PipelineError, match="newer"):
        Pipeline.from_json({"format": "imgfx-pipeline", "version": 4, "stages": stages})
    with pytest.raises(PipelineError, match="not an imgfx network"):
        Pipeline.from_json({"format": "something-else", "version": 2, "stages": stages})
    with pytest.raises(PipelineError, match="same id"):
        Pipeline.from_json({"version": 2, "stages": stages * 2})
    assert Pipeline.from_json({"version": 2, "output": 9, "stages": stages}).output is None


def test_colours_are_saved_as_lists():
    p = Pipeline()
    found = {"tint": make_alg("tint", lambda color, ctx: None, output="rgb",
                              params={"color": {"type": "color", "default": [1, 0, 0]}})}
    t = p.add_algorithm(found["tint"], found)
    p.set_value(t, "color", (0.5, 0.25, 1.0))
    assert p.to_json()["stages"][0]["values"] == {"color": [0.5, 0.25, 1.0]}
    q = Pipeline.loads(p.dumps())
    assert q.update_algorithms(found) == [] and q.stage(t).values == {"color": (0.5, 0.25, 1.0)}


def test_update_algorithms_reports_what_changed(photo):
    p, found, _, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found)
    p.set_values(g, {"amount": 50, "old": 1})
    data = p.to_json(found)
    data["stages"][2]["algorithm"] = "gone"
    q = Pipeline.from_json(data)
    notes = q.update_algorithms(found)
    assert any("Stage 3 · Push: algorithm 'gone' is not loaded" == n for n in notes)
    assert q.stage(u).values == p.stage(u).values and q.stage(u).name == "Push"  # left as saved
    assert any("amount = 50 changed to 10.0" in n for n in notes)
    assert any("unknown parameter 'old' dropped" in n for n in notes)
    assert q.stage(g).values == {"amount": 10.0}
    q.set_values(g, {})
    assert any("new parameter 'amount'" in n for n in q.update_algorithms(found))
    assert q.update_algorithms(found) == ["Stage 3 · Push: algorithm 'gone' is not loaded"]


# --- evaluation and cache --------------------------------------------------------------

def evaluator(found, tmp_path, **kw):
    return Evaluator(found, StageCache(), max_long_side=kw.pop("max_long_side", 20), cache_dir=tmp_path / "proxies")


def test_evaluate_a_chain_at_proxy_scale(photo, tmp_path):
    p, found, counts, (f, e, u) = chain(photo)
    ev = evaluator(found, tmp_path)
    canvas = ev.canvas(p.snapshot())
    assert (canvas.width, canvas.height, canvas.full_width) == (20, 15, 40) and canvas.scale == 0.5
    r = ev.evaluate(p.snapshot(), u)
    assert r.array.shape == (15, 20, 3) and r.referred == "display"
    assert counts["edges"].calls == 1 and counts["push"].calls == 1


def test_changing_a_value_reruns_only_that_stage_and_later(photo, tmp_path):
    p, found, counts, (f, e, u) = chain(photo)
    g = p.add_algorithm(found["gain"], found)  # gain(push)
    ev = evaluator(found, tmp_path)
    ev.evaluate(p.snapshot(), g)
    ev.evaluate(p.snapshot(), g)
    assert (counts["edges"].calls, counts["push"].calls, counts["gain"].calls) == (1, 1, 1)
    p.set_value(g, "amount", 3.0)
    out = ev.evaluate(p.snapshot(), g)
    assert (counts["edges"].calls, counts["push"].calls, counts["gain"].calls) == (1, 1, 2)
    first = ev.evaluate(p.snapshot(), u).array
    np.testing.assert_allclose(out.array, first * 3, rtol=1e-6)


def test_rewiring_an_input_reruns_the_stage(photo, tmp_path):
    p, found, counts, (f, e, u) = chain(photo)
    ev = evaluator(found, tmp_path)
    ev.evaluate(p.snapshot(), u)
    g = p.add_algorithm(found["gain"], found, after=f)
    p.set_input(u, 0, g)
    ev.evaluate(p.snapshot(), u)
    assert counts["push"].calls == 2 and counts["edges"].calls == 1


def test_results_are_read_only(photo, tmp_path):
    p, found, _, (f, e, u) = chain(photo)
    r = evaluator(found, tmp_path).evaluate(p.snapshot(), u)
    assert not r.array.flags.writeable


def test_cached_lookup_never_runs_anything(photo, tmp_path):
    p, found, counts, (f, e, u) = chain(photo)
    ev = evaluator(found, tmp_path)
    assert ev.cached(p.snapshot(), u) is None
    ev.evaluate(p.snapshot(), u)
    assert ev.cached(p.snapshot(), u) is not None and ev.cached(p.snapshot(), e) is not None
    p.set_input(u, 1, None)
    assert ev.cached(p.snapshot(), u) is None
    assert counts["push"].calls == 1


def test_second_file_is_proxied_at_the_canvas_scale(photo, tmp_path, write_img):
    found, _ = algos()
    seen = {}

    def mix(a, b, ctx):
        seen["b"] = b.shape
        return a.copy()

    found["mix"] = make_alg("mix", mix, ["a", "b"], ["image", "image"], aligns=True)
    p = Pipeline()
    f1 = p.add_file(photo)
    f2 = p.add_file(write_img(tmp_path / "big.png", np.zeros((60, 100, 3), np.uint8)))
    m = p.add_algorithm(found["mix"], found)
    p.set_input(m, 0, f1)
    p.set_input(m, 1, f2)
    evaluator(found, tmp_path).evaluate(p.snapshot(), m)
    assert seen["b"] == (30, 50, 3)  # same scale (0.5) as the canvas file, not fitted to 20 px


def test_errors_name_the_stage(photo, tmp_path):
    p, found, _, (f, e, u) = chain(photo)
    p.set_input(u, 1, None)
    with pytest.raises(StageError, match="input 'mask' is not connected") as info:
        evaluator(found, tmp_path).evaluate(p.snapshot(), u)
    assert info.value.stage_id == u


def test_algorithm_errors_become_stage_errors(photo, tmp_path):
    found, _ = algos()
    found["bad"] = make_alg("bad", lambda image, ctx: 1 / 0, ["image"], ["image"])
    p = Pipeline()
    p.add_file(photo)
    b = p.add_algorithm(found["bad"], found)
    with pytest.raises(StageError, match="ZeroDivisionError") as info:
        evaluator(found, tmp_path).evaluate(p.snapshot(), b)
    assert info.value.stage_id == b and "Traceback" in info.value.details


def test_missing_algorithm(photo, tmp_path):
    found, _ = algos()
    p = Pipeline()
    p.add_file(photo)
    p.stages.append(AlgoStage(99, "gone", {}, (p.stages[0].id,)))
    with pytest.raises(StageError, match="not loaded"):
        evaluator(found, tmp_path).evaluate(p.snapshot(), 99)


def test_slow_stages_run_only_on_request(photo, tmp_path):
    found, counts = algos()
    found["slow"] = make_alg("slow", lambda image, ctx: image.copy(), ["image"], ["image"], live=False)
    p = Pipeline()
    p.add_file(photo)
    s = p.add_algorithm(found["slow"], found)
    g = p.add_algorithm(found["gain"], found)
    ev = evaluator(found, tmp_path)
    with pytest.raises(NeedsRun) as info:
        ev.evaluate(p.snapshot(), g)
    assert info.value.stage_id == s
    ev.evaluate(p.snapshot(), g, run=frozenset({s}))
    p.set_value(g, "amount", 5.0)
    ev.evaluate(p.snapshot(), g)  # the slow stage is cached now
    assert counts["gain"].calls == 2


def test_cache_drops_least_recently_used_beyond_budget():
    from imgfx.graph import StageResult
    cache = StageCache(max_bytes=250)
    for k in "abc":
        cache.put(k, StageResult(np.zeros(100, np.uint8), "unknown"))
        if k == "b":
            cache.get("a")  # a is now more recent than b
    assert cache.get("b") is None and cache.get("a") is not None and cache.get("c") is not None


# --- canvas without file stages -------------------------------------------------------

def test_generator_canvas_without_files(tmp_path):
    def ramp(ctx):
        return np.tile(np.linspace(0, 1, ctx.width, dtype=np.float32), (ctx.height, 1))

    found = {"ramp": make_alg("ramp", ramp, output="scalar")}
    p = Pipeline()
    p.set_canvas_size(4000, 1000)
    g = p.add_algorithm(found["ramp"], found)
    ev = Evaluator(found, StageCache(), max_long_side=200, cache_dir=tmp_path)
    c = ev.canvas(p.snapshot())
    assert (c.full_width, c.full_height, c.width, c.height) == (4000, 1000, 200, 50) and c.scale == 0.05
    r = ev.evaluate(p.snapshot(), g)
    assert r.array.shape == (50, 200) and r.referred == "unknown"


def test_small_canvas_is_not_enlarged(tmp_path):
    p = Pipeline()
    p.set_canvas_size(100, 80)
    c = Evaluator({}, StageCache(), max_long_side=200, cache_dir=tmp_path).canvas(p.snapshot())
    assert (c.width, c.height, c.scale) == (100, 80, 1.0)


def test_file_overrides_canvas_size(photo, tmp_path):
    p = Pipeline()
    p.set_canvas_size(500, 500)
    p.add_file(photo)
    c = Evaluator({}, StageCache(), max_long_side=200, cache_dir=tmp_path).canvas(p.snapshot())
    assert (c.full_width, c.full_height) == (40, 30)



def test_missing_canvas_file_does_not_block_other_stages(photo, tmp_path, write_img):
    """A network opened with its canvas file missing: stages that don't use that file
    still evaluate (on the next readable file's canvas, else the canvas size), and the
    ones that do fail naming it."""
    def ramp(ctx):
        return np.zeros((ctx.height, ctx.width), np.float32)

    found, _ = algos()
    found["ramp"] = make_alg("ramp", ramp, output="scalar")
    p = Pipeline()
    p.set_canvas_size(400, 100)
    missing = p.add_file(tmp_path / "gone.png")
    g = p.add_algorithm(found["gain"], found)
    r = p.add_algorithm(found["ramp"], found)
    ev = Evaluator(found, StageCache(), max_long_side=200, cache_dir=tmp_path)
    c = ev.canvas(p.snapshot())
    assert (c.full_width, c.full_height, c.source, c.unreadable) == (400, 100, None, missing)
    assert ev.evaluate(p.snapshot(), r).array.shape == (50, 200)
    assert ev.cached(p.snapshot(), r) is not None  # thumbnails find it
    with pytest.raises(StageError, match="gone.png") as info:
        ev.evaluate(p.snapshot(), g)
    assert info.value.stage_id == missing

    second = p.add_file(write_img(tmp_path / "other.png", np.zeros((60, 100, 3), np.uint8)))
    c = ev.canvas(p.snapshot())
    assert (c.full_width, c.full_height, c.source, c.unreadable) == (100, 60, second, missing)
    assert ev.evaluate(p.snapshot(), r).array.shape == (60, 100)

    p.set_path(missing, photo)  # Replace File…: the canvas file sets the canvas again
    c = ev.canvas(p.snapshot())
    assert (c.full_width, c.full_height, c.source, c.unreadable) == (40, 30, missing, None)
    assert ev.evaluate(p.snapshot(), g).array.shape == (30, 40, 3)


def test_unreadable_canvas_file_falls_back_in_cached_lookups_too(tmp_path):
    def ramp(ctx):
        return np.zeros((ctx.height, ctx.width), np.float32)

    found = {"ramp": make_alg("ramp", ramp, output="scalar")}
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    p = Pipeline()
    p.add_file(bad)
    r = p.add_algorithm(found["ramp"], found)
    ev = Evaluator(found, StageCache(), max_long_side=200, cache_dir=tmp_path)
    ev.evaluate(p.snapshot(), r)
    assert ev.cached(p.snapshot(), r) is not None


def test_canvas_size_round_trip_and_default():
    p = Pipeline()
    p.set_canvas_size(1234, 567)
    assert Pipeline.loads(p.dumps()).canvas_size == (1234, 567)
    old = {"version": 1, "output": None, "stages": []}  # saved before canvas sizes existed
    assert Pipeline.from_json(old).canvas_size == (2000, 2000)
    with pytest.raises(PipelineError):
        p.set_canvas_size(0, 10)


def test_saved_over_stages_become_composite():
    data = {"version": 1, "output": 4, "stages": [
        {"id": 1, "kind": "file", "path": "bg.png"},
        {"id": 2, "kind": "file", "path": "fg.png"},
        {"id": 4, "kind": "algorithm", "algorithm": "over", "values": {"align": "fit"}, "inputs": [1, 2]},
    ]}
    stage = Pipeline.from_json(data).stage(4)
    assert stage.algorithm == "composite" and stage.inputs == (2, 1) and stage.values == {"align": "fit"}


def test_saved_lighting_stages_become_light():
    data = {"version": 3, "output": 2, "stages": [
        {"id": 1, "kind": "file", "path": "photo.jpg"},
        {"id": 2, "kind": "algorithm", "algorithm": "lighting", "inputs": [1],
         "values": {"exposure": 0.5, "contrast": 20, "tone_map": "display"}},
        {"id": 3, "kind": "algorithm", "algorithm": "lighting", "inputs": [1], "values": {"tone_map": "scene"}},
    ]}
    p = Pipeline.from_json(data)
    stage = p.stage(2)
    assert stage.algorithm == "light" and stage.inputs == (1,)
    assert stage.values == {"exposure": 0.5, "contrast": 20, "tone_curve": "none"}
    assert p.stage(3).values == {"tone_curve": "adobe raw"}


def test_a_choice_of_output_types_feeds_any_input_that_takes_one_of_them(photo):
    found, _ = algos()
    found["mix"] = make_alg("mix", lambda image, ctx: image, ["image"], ["image"], output="rgba|scalar")
    found["vec"] = make_alg("vec", lambda field, ctx: field, ["field"], ["vector"], output="vector")
    p = Pipeline()
    f = p.add_file(photo)
    m = p.add_algorithm(found["mix"], found)
    assert p.produces(m, found) == "rgba|scalar"
    assert p.compatible("scalar", m, found) and p.compatible("image", m, found)
    assert p.compatible("image|scalar", m, found) and p.compatible("image|scalar", f, found)
    assert not p.compatible("vector", m, found)


def test_an_empty_slot_names_itself(photo, tmp_path):
    p, found, _, (f, e, u) = chain(photo)
    p.stages[0] = FileStage(f, None, "Photo", "any photo")
    with pytest.raises(StageError, match="Slot 'Photo' is empty: choose a file \\(any photo\\)") as err:
        evaluator(found, tmp_path).evaluate(p.snapshot(), u)
    assert err.value.stage_id == f
    assert evaluator(found, tmp_path).cached(p.snapshot(), u) is None


# --- appending (Append Template) ------------------------------------------------------

def test_append_feeds_the_first_file_with_the_given_stage(photo):
    p, found, _, (f, e, u) = chain(photo)
    other, _, _, (f2, e2, u2) = chain(photo)
    other.set_path(f2, None)
    added = p.append(other, found, feed=u)
    assert len(added) == 2 and p.stages[-2:] == [p.stage(i) for i in added]
    new_e, new_u = (p.stage(i) for i in added)
    assert new_e.algorithm == "edges" and new_e.inputs == (u,)
    assert new_u.algorithm == "push" and new_u.inputs == (u, new_e.id)
    assert len({s.id for s in p.stages}) == len(p.stages) and p.output_id() == new_u.id
    assert other.stage(e2).inputs == (f2,)  # the template itself is unchanged


def test_append_keeps_other_files_and_a_file_the_feed_does_not_fit(photo):
    found, _ = algos()
    p = Pipeline()
    f = p.add_file(photo)
    m = p.add_algorithm(found["edges"], found)  # a scalar: feeds an image input as grey
    p.set_output(f)
    t = Pipeline()
    a = t.add_file(photo)
    b = t.add_file(photo)
    t.add_algorithm(found["gain"], found)
    added = p.append(t, found, feed=m)
    assert [type(p.stage(i)) for i in added] == [FileStage, AlgoStage]  # second file kept, first fed
    assert p.stage(added[1]).inputs == (m,) and p.output is None  # the template's output: its last
    p2 = Pipeline()
    f = p2.add_file(photo)
    added = p2.append(t, found, feed=f)
    assert [type(p2.stage(i)) for i in added] == [FileStage, AlgoStage]
    # A file may be rgb, which has no alpha, so it never replaces a file used as a mask.
    t2 = Pipeline()
    a = t2.add_file(photo)
    b = t2.add_file(photo)
    u = t2.add_algorithm(found["push"], found)
    t2.set_input(u, 0, b)
    t2.set_input(u, 1, a)
    added = p2.append(t2, found, feed=f)
    assert [type(p2.stage(i)) for i in added] == [FileStage, FileStage, AlgoStage]


def test_append_without_a_feed_or_files(photo):
    found, _ = algos()
    p = Pipeline()
    t, _, _, _ = chain(photo)
    assert len(p.append(t, found)) == 3 and isinstance(p.stages[0], FileStage)
    gen = Pipeline()
    gen.set_canvas_size(50, 60)
    gen.stages.append(AlgoStage(7, "edges", {}, (None,)))
    gen._next_id = 8
    before = p.canvas_size
    added = p.append(gen, found, feed=p.output_id())
    assert p.stage(added[0]).inputs == (None,) and p.canvas_size == before


# --- disabled stages ------------------------------------------------------------------

def test_a_disabled_stage_passes_its_first_input_through_without_running(photo, tmp_path):
    found, counts = algos()
    p = Pipeline()
    f = p.add_file(photo)
    g = p.add_algorithm(found["gain"], found)
    ev = evaluator(found, tmp_path)
    on = ev.evaluate(p.snapshot(), g).array
    p.set_enabled(g, False)
    off = ev.evaluate(p.snapshot(), g).array
    np.testing.assert_array_equal(off, ev.evaluate(p.snapshot(), f).array)
    p.set_enabled(g, True)
    np.testing.assert_array_equal(ev.evaluate(p.snapshot(), g).array, on)
    assert counts["gain"].calls == 1  # toggling back is a cache hit


def test_a_disabled_stage_produces_its_first_inputs_type(photo):
    p, found, _, (f, e, u) = chain(photo)
    assert p.produces(e, found) == "scalar"
    p.set_enabled(e, False)
    assert p.produces(e, found) == "image"


def test_a_bypass_of_the_wrong_type_names_the_disabled_stage(photo, tmp_path):
    p, found, _, (f, e, u) = chain(photo)
    p.set_enabled(e, False)  # push's mask now gets the rgb photo
    with pytest.raises(StageError, match="disabled stage 2 passes rgb through") as info:
        evaluator(found, tmp_path).evaluate(p.snapshot(), u)
    assert info.value.stage_id == u


def test_disabled_files_and_generators_have_nothing_to_pass(photo, tmp_path):
    found, _ = algos()
    p = Pipeline()
    f = p.add_file(photo)
    g = p.add_algorithm(found["gain"], found)
    p.set_enabled(f, False)
    with pytest.raises(StageError, match="no input to pass through") as info:
        evaluator(found, tmp_path).evaluate(p.snapshot(), g)
    assert info.value.stage_id == f
    p.set_enabled(f, True)
    p.set_input(g, 0, None)
    p.set_enabled(g, False)
    with pytest.raises(StageError, match="first input is not connected"):
        evaluator(found, tmp_path).evaluate(p.snapshot(), g)


def test_enabled_is_saved_only_when_false(photo):
    p, found, _, (f, e, u) = chain(photo)
    p.set_enabled(f, False)
    p.set_enabled(e, False)
    data = p.to_json(found)
    assert [d.get("enabled") for d in data["stages"]] == [False, False, None]
    q = Pipeline.from_json(data)
    assert [s.enabled for s in q.stages] == [False, False, True]


# --- importing a network (File → Import Network…) --------------------------------------

def test_import_network_adds_an_unconnected_copy(photo, tmp_path, write_img):
    p, found, _, (f, e, u) = chain(photo)
    p.set_output(e)
    p.set_canvas_file(f)
    other = Pipeline()
    g = other.add_file(write_img(tmp_path / "other.png", np.zeros((10, 10, 3), np.uint8)))
    ge = other.add_algorithm(found["edges"], found)
    other.set_output(ge)
    before = list(p.stages)
    added = p.import_network(other, found)
    assert p.stages[:3] == before and len(added) == 2
    new_g, new_e = (p.stage(i) for i in added)
    assert isinstance(new_g, FileStage) and new_e.inputs == (new_g.id,)
    assert p.output_id() == e and p.canvas_id == f  # output and canvas unchanged
    assert other.stage(ge).inputs == (g,)  # the imported pipeline itself is unchanged


def test_import_network_reuses_a_file_already_there(photo):
    p, found, _, (f, e, u) = chain(photo)
    other, _, _, (of, oe, ou) = chain(Path(str(photo).replace("photo.png", "./photo.png")))
    other.set_position(of, (1, 2))
    added = p.import_network(other, found)
    assert len(added) == 2 and all(isinstance(p.stage(i), AlgoStage) for i in added)
    new_e, new_u = (p.stage(i) for i in added)
    assert new_e.inputs == (f,) and new_u.inputs == (f, new_e.id)
    assert sum(isinstance(s, FileStage) for s in p.stages) == 1
    assert set(p.positions) <= {s.id for s in p.stages}
