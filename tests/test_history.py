import pytest

from imgfx.graph import Pipeline
from imgfx.history import Change, History, describe

from test_graph import chain, photo  # noqa: F401 (fixture)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def states(n):
    """n distinct states of an empty pipeline (by canvas size)."""
    out = []
    p = Pipeline()
    for k in range(n):
        p.set_canvas_size(100 + k, 100)
        out.append(p.state())
    return out


VALUE = Change("Change Amount", (1,), ("value", 1, "amount"))


def test_undo_and_redo_walk_the_steps():
    a, b, c = states(3)
    h = History()
    assert not h.can_undo() and not h.can_redo() and h.undo(a) is None and h.redo(a) is None
    h.record(a, b, Change("One"))
    h.record(b, c, Change("Two"))
    assert h.undo_label() == "Two"
    assert h.undo(c) == (b, Change("Two"))
    assert h.redo_label() == "Two" and h.undo_label() == "One"
    assert h.undo(b) == (a, Change("One"))
    assert not h.can_undo()
    assert h.redo(a) == (b, Change("One"))
    assert h.redo(b) == (c, Change("Two"))
    assert not h.can_redo()


def test_a_new_edit_clears_redo():
    a, b, c = states(3)
    h = History()
    h.record(a, b, Change("One"))
    h.undo(b)
    h.record(a, c, Change("Other"))
    assert not h.can_redo() and h.undo(c) == (a, Change("Other"))


def test_the_oldest_steps_go_beyond_the_limit():
    s = states(5)
    h = History(limit=3)
    for k in range(4):
        h.record(s[k], s[k + 1], Change(str(k)))
    assert [h.undo(s[4 - k])[1].label for k in range(3)] == ["3", "2", "1"]
    assert not h.can_undo()


def test_quick_changes_of_one_parameter_merge():
    s = states(6)
    clock = Clock()
    h = History(clock=clock)
    h.record(s[0], s[1], VALUE)
    clock.t = 0.5
    h.record(s[1], s[2], VALUE)
    clock.t = 1.2  # within a second of the last change: a long drag stays one step
    h.record(s[2], s[3], VALUE)
    assert h.undo(s[3]) == (s[0], VALUE) and not h.can_undo()
    h.redo(s[0])
    clock.t = 1.3  # right after Redo: a new step
    h.record(s[3], s[4], VALUE)
    clock.t = 5  # a pause: a new step
    h.record(s[4], s[5], VALUE)
    assert h.undo(s[5])[0] == s[4] and h.undo(s[4])[0] == s[3]


def test_different_parameters_or_unkeyed_changes_do_not_merge():
    s = states(4)
    h = History(clock=Clock())
    h.record(s[0], s[1], VALUE)
    h.record(s[1], s[2], Change("Change Size", (1,), ("value", 1, "size")))
    h.record(s[2], s[3], Change("Connect"))
    assert [h.undo(st)[0] for st in (s[3], s[2], s[1])] == [s[2], s[1], s[0]]


def test_a_drag_back_to_the_start_leaves_nothing_to_undo():
    a, b = states(2)
    h = History(clock=Clock())
    h.record(a, b, VALUE)
    h.record(b, a, VALUE)
    assert not h.can_undo()


def test_the_saved_point():
    s = states(4)
    h = History(clock=Clock())
    assert h.at_saved
    h.record(s[0], s[1], VALUE)
    assert not h.at_saved
    h.mark_saved()
    assert h.at_saved
    h.record(s[1], s[2], VALUE)  # never merges across the save
    assert not h.at_saved and h.undo(s[2])[0] == s[1] and h.at_saved
    assert h.undo(s[1])[0] == s[0] and not h.at_saved
    h.redo(s[0])
    assert h.at_saved
    h.undo(s[1])
    h.record(s[0], s[3], Change("Other"))  # the saved state is out of reach now
    assert not h.at_saved
    h.undo(s[3])  # back to s[0], which is not what was saved
    assert not h.at_saved
    h.clear()
    assert h.at_saved and not h.can_undo()


def test_the_saved_point_is_lost_when_its_step_is_dropped():
    s = states(4)
    h = History(limit=2, clock=Clock())
    h.record(s[0], s[1], Change("1"))
    h.mark_saved()  # saved: s[1]
    h.record(s[1], s[2], Change("2"))
    h.record(s[2], s[3], Change("3"))  # drops step 1; s[1] is still two undos away
    h.undo(s[3])
    h.undo(s[2])
    assert h.at_saved
    h.redo(s[1])
    h.redo(s[2])
    h.record(s[3], s[0], Change("4"))  # drops step 2, which led back to s[1]
    h.undo(s[0])
    h.undo(s[3])
    assert not h.can_undo() and not h.at_saved


def test_describe_names_edits(photo):  # noqa: F811
    p, found, _, (f, e, u) = chain(photo)

    def check(edit, label, touched=None, key=None):
        before = p.state()
        edit()
        change = describe(before, p.state(), found)
        assert change.label == label
        if touched is not None:
            assert set(change.touched) == set(touched)
        assert change.key == key

    g = None

    def add():
        nonlocal g
        g = p.add_algorithm(found["gain"], found)

    check(add, "Add Gain")
    check(lambda: p.set_value(g, "amount", 3.0), "Change Amount", [g], ("value", g, "amount"))
    check(lambda: p.set_values(g, {"amount": 1.0, "other": 2}), "Change Gain", [g])
    check(lambda: p.set_enabled(g, False), "Disable Gain", [g])
    check(lambda: p.set_input(u, 1, None), "Connect Push", [u])
    check(lambda: p.set_output(e), "Set Output", [e])
    check(lambda: p.set_canvas_size(10, 10), "Canvas Size")
    check(lambda: p.set_position(e, (1, 2)), "Move Edges", [e])
    check(lambda: (p.set_position(e, (3, 4)), p.set_position(u, (3, 4))), "Move Stages", [e, u])
    check(lambda: p.duplicate([e, u]), "Add 2 Stages")
    check(lambda: p.remove(g, found), "Remove Gain")


def test_describe_a_replaced_file(photo, tmp_path):  # noqa: F811
    p, found, _, (f, e, u) = chain(photo)
    before = p.state()
    p.set_path(f, tmp_path / "other.png")
    assert describe(before, p.state(), found) == Change("Replace File", (f,))


if __name__ == "__main__":
    pytest.main([__file__])
