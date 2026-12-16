"""Undo and Redo of network edits (Edit → Undo, Redo).

The history keeps whole states of the network (`graph.PipelineState`), not commands
that know how to reverse themselves: an edit's side effects (removing a stage
reconnects its users, connecting may re-sort the list, Duplicate and Import add many
stages) are undone by putting the earlier state back. States share their frozen stage
objects, so a long history costs little.

The GUI compares the network with the last state it saw after every edit and records
a step when they differ (`History.record`); `describe` names the step from the
difference ("Change Amount", "Remove Edges"). Consecutive changes of one parameter of
one stage merge into one step while they come quickly (a slider drag), and never across
the point where the network was saved, which `at_saved` reports so that undoing back
to it clears the edited marker.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from imgfx.algorithms import Algorithm
from imgfx.graph import AlgoStage, FileStage, PipelineState, Stage

LIMIT = 200          # steps kept; the oldest go first
MERGE_SECONDS = 1.0  # changes of one parameter closer than this merge into one step


@dataclass(frozen=True)
class Change:
    """What an edit did: a label for the Edit menu, the ids of the stages it added,
    removed or changed (to select after Undo or Redo), and a merge key: changes with
    the same key (one parameter of one stage) merge while they come quickly."""
    label: str
    touched: tuple[int, ...] = ()
    key: tuple | None = None


def _title(stage: Stage, algorithms: dict[str, Algorithm]) -> str:
    if isinstance(stage, FileStage):
        return stage.title
    alg = algorithms.get(stage.algorithm)
    return alg.name if alg is not None else stage.name or stage.algorithm


def _differs(a: Stage, b: Stage) -> set[str]:
    """The fields in which two versions of a stage differ."""
    if type(a) is not type(b):
        return {"kind"}
    names = ("path", "slot", "hint", "enabled") if isinstance(a, FileStage) else \
        ("algorithm", "values", "inputs", "enabled")
    return {n for n in names if getattr(a, n) != getattr(b, n)}


def _counted(verb: str, ids: list[int], stages: dict[int, Stage], algorithms: dict[str, Algorithm]) -> str:
    if len(ids) == 1:
        return f"{verb} {_title(stages[ids[0]], algorithms)}"
    return f"{verb} {len(ids)} Stages"


def describe(before: PipelineState, after: PipelineState, algorithms: dict[str, Algorithm]) -> Change:
    """Name the edit that turned `before` into `after`."""
    old = {s.id: s for s in before.stages}
    new = {s.id: s for s in after.stages}
    added = [i for i in new if i not in old]
    removed = [i for i in old if i not in new]
    changed = [i for i in new if i in old and new[i] != old[i]]
    touched = tuple(added + removed + changed)
    if added and not removed:
        return Change(_counted("Add", added, new, algorithms), touched)
    if removed and not added:
        return Change(_counted("Remove", removed, old, algorithms), touched)
    if added or removed:
        return Change("Edit", touched)
    if changed:
        diffs = {i: _differs(old[i], new[i]) for i in changed}
        kinds = set().union(*diffs.values())
        if kinds == {"enabled"}:
            verb = "Enable" if new[changed[0]].enabled else "Disable"
            return Change(_counted(verb, changed, new, algorithms), touched)
        if kinds == {"inputs"}:
            return Change(_counted("Connect", changed, new, algorithms), touched)
        if kinds == {"path"}:
            return Change("Replace File" if len(changed) == 1 else "Replace Files", touched)
        if kinds == {"values"} and len(changed) == 1:
            sid = changed[0]
            a, b = old[sid], new[sid]
            assert isinstance(a, AlgoStage) and isinstance(b, AlgoStage)
            names = [n for n in a.values.keys() | b.values.keys() if a.values.get(n) != b.values.get(n)]
            if len(names) == 1:
                alg = algorithms.get(b.algorithm)
                spec = alg.params.get(names[0]) if alg is not None else None
                label = spec.display_label if spec is not None else names[0]
                return Change(f"Change {label}", touched, ("value", sid, names[0]))
            return Change(f"Change {_title(b, algorithms)}", touched)
        return Change(_counted("Edit", changed, new, algorithms), touched)
    if [s.id for s in before.stages] != [s.id for s in after.stages]:
        return Change("Reorder Stages")
    if before.output != after.output:
        return Change("Set Output", tuple(i for i in (after.output,) if i is not None))
    if before.canvas_id != after.canvas_id:
        return Change("Use as Canvas", tuple(i for i in (after.canvas_id,) if i is not None))
    if before.canvas_size != after.canvas_size:
        return Change("Canvas Size")
    if before.positions != after.positions:
        moved = sorted({i for i, _ in set(before.positions) ^ set(after.positions)} & new.keys())
        if len(moved) == 1:
            return Change(f"Move {_title(new[moved[0]], algorithms)}", tuple(moved))
        return Change("Move Stages", tuple(moved))
    return Change("Edit")


@dataclass(frozen=True)
class _Step:
    state: PipelineState  # the state to go back to (Undo) or forward to (Redo)
    change: Change
    time: float


class History:
    """Undo and Redo stacks of network states, with merging and a saved point."""

    def __init__(self, limit: int = LIMIT, merge_seconds: float = MERGE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.merge_seconds = merge_seconds
        self._clock = clock
        self.clear()

    def clear(self) -> None:
        """Forget every step; the current state counts as saved (New, Open)."""
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._saved: int | None = 0  # len(_undo) when the network was saved; None: unreachable
        self._mergeable = False      # the top step may take the next change

    # --- reading ---

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_label(self) -> str | None:
        return self._undo[-1].change.label if self._undo else None

    def redo_label(self) -> str | None:
        return self._redo[-1].change.label if self._redo else None

    @property
    def at_saved(self) -> bool:
        """The network is as it was when last saved (or opened)."""
        return self._saved == len(self._undo)

    # --- changing ---

    def mark_saved(self) -> None:
        self._saved = len(self._undo)
        self._mergeable = False

    def forget_saved(self) -> None:
        """No state in the history is saved (a render sidecar opened as an untitled copy)."""
        self._saved = None
        self._mergeable = False

    def record(self, before: PipelineState, after: PipelineState, change: Change) -> None:
        """An edit turned `before` into `after`. Merges into the previous step when both
        change the same parameter of the same stage within `merge_seconds`."""
        now = self._clock()
        self._redo.clear()
        if self._saved is not None and self._saved > len(self._undo):
            self._saved = None  # the saved state was undone and is now out of reach
        top = self._undo[-1] if self._undo else None
        if (self._mergeable and top is not None and change.key is not None and change.key == top.change.key
                and now - top.time <= self.merge_seconds):
            if after == top.state:
                self._undo.pop()  # dragged back to where it started: nothing to undo
                self._mergeable = False
            else:
                self._undo[-1] = _Step(top.state, top.change, now)
            return
        self._undo.append(_Step(before, change, now))
        self._mergeable = True
        if len(self._undo) > self.limit:
            del self._undo[0]
            if self._saved is not None:
                self._saved = self._saved - 1 if self._saved > 0 else None

    def undo(self, current: PipelineState) -> tuple[PipelineState, Change] | None:
        """The state to go back to and the change undone; `current` is kept for Redo."""
        if not self._undo:
            return None
        step = self._undo.pop()
        self._redo.append(_Step(current, step.change, step.time))
        self._mergeable = False
        return step.state, step.change

    def redo(self, current: PipelineState) -> tuple[PipelineState, Change] | None:
        """The state to go forward to and the change redone; `current` is kept for Undo."""
        if not self._redo:
            return None
        step = self._redo.pop()
        self._undo.append(_Step(current, step.change, step.time))
        self._mergeable = False
        return step.state, step.change
