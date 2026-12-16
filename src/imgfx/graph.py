"""The stage graph: an ordered list of stages, their evaluation, and a result cache.

A stage is a file or an algorithm whose inputs are other stages (see CLAUDE.md,
"Stages"). The stages form a graph without cycles; the list keeps them in an
evaluation order (inputs before the stages that use them), which edits restore
by re-sorting when a connection needs it (`Pipeline.set_input`). Each stage may
have a position in the network view (`Pipeline.positions`), which evaluation ignores.

`Pipeline` is the editable list. Stages are frozen dataclasses that edits replace,
so `Pipeline.snapshot()` is a cheap, immutable copy a worker thread can evaluate
while the GUI keeps editing. `Evaluator` evaluates a stage of a snapshot, reusing
`StageCache` results: a stage is re-run only when its algorithm file, its values,
the scale or one of its inputs changed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from imgfx import fields
from imgfx.algorithms import Algorithm
from imgfx.pipeline import AlgorithmError, SourceInfo, evaluate, spatial_factor
from imgfx.proxy import DEFAULT_MAX_LONG_SIDE, get_proxy

log = logging.getLogger(__name__)

# The pipeline document (see CLAUDE.md, "Pipeline files"): the same JSON is autosaved,
# written to .imgfx files, used for templates and, later, render sidecars.
PIPELINE_FORMAT = "imgfx-pipeline"
PIPELINE_VERSION = 3  # 1: autosaves before pipeline files (no "format", no slots)
# 2: spatial values in pixels of the canvas file; 3: in pixels at REFERENCE_LONG_SIDE
# (imgfx.document converts version 2 on load)
# Algorithms renamed since pipelines were saved: old id -> (new id, old input index per new
# input, and optionally {old parameter: (new parameter, {old value: new value})}).
_RENAMED = {
    "over": ("composite", (1, 0)),  # Over(background, foreground) became Composite(foreground, background)
    # Lighting and Light were merged into Light; Lighting's tone maps map to Light's tone curves.
    "lighting": ("light", (0,), {"tone_map": ("tone_curve", {"adobe": "adobe raw", "scene": "adobe raw",
                                                             "display": "none"})}),
}

# Parameters added with a default that would change saved stages: the value a stage saved
# without them loads with, so it looks as before. algorithm id -> {parameter: value}.
_ADDED = {
    "gradient_map": {"interpolation": "linear"},  # smooth (the default) came later
}


def _renamed_values(values: dict, mapping: dict) -> dict:
    """Saved values of a renamed algorithm, with renamed parameters and options."""
    out = {}
    for key, value in values.items():
        new_key, options = mapping.get(key, (key, {}))
        out[new_key] = options.get(value, value) if isinstance(value, str) else value
    return out
# The canvas of a pipeline without file stages, until the user sets one.
DEFAULT_CANVAS_SIZE = (2000, 2000)



def _options(produced: str) -> list[str]:
    """The data types a `Pipeline.produces` answer may stand for ("image": rgb or rgba)."""
    return [t for p in produced.split("|") for t in (("rgb", "rgba") if p == "image" else (p,))]


# One tiny array of each type, to find a conversion's result type.
_EXAMPLES = {"rgb": np.zeros((1, 1, 3), np.float32), "rgba": np.zeros((1, 1, 4), np.float32),
             "scalar": np.zeros((1, 1), np.float32), "vector": np.zeros((1, 1, 2), np.float32),
             "labels": np.zeros((1, 1), np.int32)}

class PipelineError(Exception):
    """An edit that would break the stage order (or refers to a missing stage)."""


class StageError(Exception):
    """Evaluating a stage failed. `stage_id` is the stage at fault; `details` a traceback."""

    def __init__(self, stage_id: int, message: str, details: str = ""):
        super().__init__(message)
        self.stage_id = stage_id
        self.details = details


class NeedsRun(Exception):
    """A stage declared LIVE = False has no cached result and wasn't asked to run."""

    def __init__(self, stage_id: int):
        super().__init__(f"stage {stage_id} needs Run")
        self.stage_id = stage_id


@dataclass(frozen=True)
class FileStage:
    id: int
    path: Path | None                                 # None: an empty template slot
    slot: str | None = None                           # a template's name for this file ("Photo")
    hint: str = ""                                    # what the slot expects, shown while it is empty
    enabled: bool = True                              # disabled: nothing to pass through (users fail)

    @property
    def title(self) -> str:
        """The file name, or the slot's name while it is empty."""
        return self.path.name if self.path is not None else f"{self.slot or 'File'} (empty)"


@dataclass(frozen=True)
class AlgoStage:
    id: int
    algorithm: str                                    # algorithm id (file stem)
    values: dict[str, Any] = field(default_factory=dict, hash=False)  # replaced, never mutated
    inputs: tuple[int | None, ...] = ()               # source stage id per input; None: not connected
    name: str = field(default="", compare=False)      # NAME as saved, shown if the algorithm is missing
    enabled: bool = True                              # disabled: passes its first input through


Stage = FileStage | AlgoStage


@dataclass(frozen=True)
class Snapshot:
    stages: tuple[Stage, ...]
    output: int | None
    canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE  # used only when there is no file stage
    canvas_id: int | None = None                        # the file stage marked as the canvas, if any

    def index(self, stage_id: int) -> int:
        for i, s in enumerate(self.stages):
            if s.id == stage_id:
                return i
        raise PipelineError(f"no stage {stage_id}")

    def stage(self, stage_id: int) -> Stage:
        return self.stages[self.index(stage_id)]

    def canvas_file(self) -> FileStage | None:
        """The file stage that sets the canvas size and the proxy scale: the one marked
        as the canvas, or else the first file stage."""
        files = [s for s in self.stages if isinstance(s, FileStage)]
        return next((s for s in files if s.id == self.canvas_id), files[0] if files else None)

    def canvas_candidates(self) -> list[FileStage]:
        """The canvas file, then the other file stages in list order: when the canvas
        file can't be read (missing, empty slot), the first readable one stands in, so
        stages that don't use the unreadable file still evaluate."""
        first = self.canvas_file()
        if first is None:
            return []
        return [first] + [s for s in self.stages if isinstance(s, FileStage) and s.id != first.id]


@dataclass(frozen=True)
class PipelineState:
    """Everything an edit can change, for Undo (`Pipeline.state`, `Pipeline.restore`).
    Cheap to take: the stages are the pipeline's own frozen objects, shared between
    states. Positions are a sorted tuple so that states compare by value."""
    stages: tuple[Stage, ...]
    output: int | None
    canvas_size: tuple[int, int]
    canvas_id: int | None
    positions: tuple[tuple[int, tuple[float, float]], ...]


class Pipeline:
    """The editable stage list. Every edit keeps inputs pointing at earlier stages."""

    def __init__(self) -> None:
        self.stages: list[Stage] = []
        self.output: int | None = None
        self.canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE  # full-res size without file stages
        self.canvas_id: int | None = None  # the canvas file stage; None: the first file stage
        self.positions: dict[int, tuple[float, float]] = {}  # stage id -> network view position
        self._next_id = 1

    # --- reading ---

    def snapshot(self) -> Snapshot:
        canvas = self.canvas_id if any(s.id == self.canvas_id and isinstance(s, FileStage)
                                       for s in self.stages) else None
        return Snapshot(tuple(self.stages), self.output_id(), self.canvas_size, canvas)

    def state(self) -> PipelineState:
        """The pipeline as it is now, to restore later (Undo)."""
        return PipelineState(tuple(self.stages), self.output, self.canvas_size, self.canvas_id,
                             tuple(sorted(self.positions.items())))

    def restore(self, state: PipelineState) -> None:
        """Put back a state taken with `state`. Stage ids are never handed out twice in a
        session, so the next new stage still gets an id no earlier state has used."""
        self.stages = list(state.stages)
        self.output = state.output
        self.canvas_size = state.canvas_size
        self.canvas_id = state.canvas_id
        self.positions = dict(state.positions)
        self._next_id = max(self._next_id, max((s.id for s in self.stages), default=0) + 1)

    def index(self, stage_id: int) -> int:
        return self.snapshot().index(stage_id)

    def stage(self, stage_id: int) -> Stage:
        return self.stages[self.index(stage_id)]

    def output_id(self) -> int | None:
        """The output stage: the one marked, or else the last."""
        if self.output is not None and any(s.id == self.output for s in self.stages):
            return self.output
        return self.stages[-1].id if self.stages else None

    def upstream(self, stage_id: int) -> set[int]:
        """The stage and every stage it depends on, directly or indirectly."""
        found, todo = set(), [stage_id]
        while todo:
            sid = todo.pop()
            if sid in found:
                continue
            found.add(sid)
            s = self.stage(sid)
            if isinstance(s, AlgoStage):
                todo += [i for i in s.inputs if i is not None]
        return found

    def users(self, stage_id: int) -> list[int]:
        """Stages that take `stage_id` as an input."""
        return [s.id for s in self.stages if isinstance(s, AlgoStage) and stage_id in s.inputs]

    def produces(self, stage_id: int, algorithms: dict[str, Algorithm]) -> str:
        """What a stage outputs, as far as is known without running it: a data type,
        "image" (rgb or rgba, not known until loaded), several types joined by "|" (an
        OUTPUT list: one of them, not known until run) or "unknown"."""
        s = self.stage(stage_id)
        if isinstance(s, FileStage):
            return "image"
        if not s.enabled:
            return self.produces(s.inputs[0], algorithms) if s.inputs and s.inputs[0] is not None else "unknown"
        alg = algorithms.get(s.algorithm)
        if alg is None:
            return "unknown"
        if alg.output != "same":
            return alg.output
        if s.inputs and s.inputs[0] is not None:
            produced = self.produces(s.inputs[0], algorithms)
            if produced == "unknown" or not alg.types:
                return produced
            # The first input's layout as the stage receives it (a scalar may arrive as grey).
            received = []
            for t in _options(produced):
                how = fields.conversion(alg.types[0], t)
                t = t if how in ("", None) else fields.data_type(fields.convert(_EXAMPLES[t], alg.types[0]))
                if t not in received:
                    received.append(t)
            return "image" if received == ["rgb", "rgba"] else "|".join(received)
        return alg.types[0] if alg.types else "unknown"

    def connection(self, declared: str, stage_id: int, algorithms: dict[str, Algorithm],
                   certain: bool = False) -> str | None:
        """How stage `stage_id` can feed an input declared as `declared`: "" as it is,
        fields.ALPHA or fields.GREY through a conversion, None not at all. A stage whose
        type isn't known yet fits as it is. With `certain`, a conversion counts only if
        every type the stage may produce fits (a file may be rgb, which has no alpha)."""
        produced = self.produces(stage_id, algorithms)
        if produced == "unknown":
            return ""
        hows = [fields.conversion(declared, t) for t in _options(produced)]
        if "" in hows:
            return ""
        found = [h for h in hows if h is not None]
        if not found or (certain and len(found) < len(hows)):
            return None
        return found[0]

    def _field_only(self, stage_id: int, algorithms: dict[str, Algorithm]) -> bool:
        """Whether a stage is known to produce a vector field or labels, never an image
        or a scalar."""
        produced = self.produces(stage_id, algorithms)
        return produced != "unknown" and all(t in ("vector", "labels") for t in _options(produced))

    def compatible(self, declared: str, stage_id: int, algorithms: dict[str, Algorithm]) -> bool:
        """Whether stage `stage_id` can feed an input declared as `declared`, as it is
        or through a conversion (an rgba image as a scalar, a scalar as an image)."""
        return self.connection(declared, stage_id, algorithms) is not None

    # --- editing ---

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def add_file(self, path: str | Path, after: int | None = None) -> int:
        """Add a file stage after stage `after` (default: at the end). Returns its id."""
        stage = FileStage(self._new_id(), Path(path))
        self.stages.insert(self._insert_at(after), stage)
        return stage.id

    def add_algorithm(
        self,
        alg: Algorithm,
        algorithms: dict[str, Algorithm],
        after: int | None = None,
        values: dict[str, Any] | None = None,
    ) -> int:
        """Add an algorithm stage after stage `after` (default: at the end), wiring each
        input to the nearest compatible earlier stage not already used by another input
        (or, failing that, the nearest compatible one). Stages that fit as they are are
        preferred to conversions (an rgba image as a scalar, a scalar as an image), and a
        file is never connected to a scalar input automatically (it may have no alpha). The first input passes over
        secondary files (any file but the canvas file) if something else fits: a second
        image is usually meant for a later input, as in "merge this into my photo"."""
        at = self._insert_at(after)
        earlier = [s.id for s in reversed(self.stages[:at])]
        canvas = self.snapshot().canvas_file()
        secondary = {s.id for s in self.stages if isinstance(s, FileStage) and s.id != (canvas.id if canvas else None)}
        inputs: list[int | None] = []
        for k, declared in enumerate(alg.types):
            how = {sid: self.connection(declared, sid, algorithms, certain=True) for sid in earlier}
            fits = [sid for sid in earlier if how[sid] is not None]
            # Stages that fit as they are come before conversions (stable: nearest first
            # within each group); fields (vectors, labels) come after images and scalars
            # for an input that takes both (a distortion's image), and the first input
            # also passes over secondary files.
            takes_picture = any(fields.accepts(declared, t) for t in ("rgb", "rgba", "scalar"))
            fits.sort(key=lambda sid: (how[sid] != "", takes_picture and self._field_only(sid, algorithms),
                                       k == 0 and sid in secondary))
            unused = [sid for sid in fits if sid not in inputs]
            inputs.append(unused[0] if unused else fits[0] if fits else None)
        stage = AlgoStage(self._new_id(), alg.id, dict(values if values is not None else alg.defaults()), tuple(inputs))
        self.stages.insert(at, stage)
        return stage.id

    def append(self, other: Pipeline, algorithms: dict[str, Algorithm], feed: int | None = None) -> list[int]:
        """Add a copy of `other`'s stages at the end, with new ids. With `feed` (a stage of
        this pipeline), `other`'s first file stage is replaced by it: every input that used
        that file uses `feed` instead, where the type fits (if one doesn't, the file stays,
        so nothing is left unconnected). Other file stages are kept, empty slots included.
        `other`'s canvas size is ignored. The output becomes `other`'s output (or the last
        stage). Returns the ids of the added stages, in order."""
        first = next((s.id for s in other.stages if isinstance(s, FileStage)), None)
        if feed is not None and first is not None:
            self.index(feed)  # must exist
            for s in other.stages:
                if isinstance(s, AlgoStage) and first in s.inputs:
                    alg = algorithms.get(s.algorithm)
                    for k, source in enumerate(s.inputs):
                        declared = alg.types[k] if alg is not None and k < len(alg.types) else "any"
                        if source == first and self.connection(declared, feed, algorithms, certain=True) is None:
                            first = None  # keep the file: the current result doesn't fit
                            break
                if first is None:
                    break
        else:
            first = None
        ids = {first: feed} if first is not None else {}
        added = []
        for s in other.stages:
            if s.id == first:
                continue
            old_id = s.id
            ids[s.id] = self._new_id()
            if isinstance(s, AlgoStage):
                s = dataclasses.replace(s, id=ids[s.id], values=dict(s.values),
                                        inputs=tuple(None if i is None else ids[i] for i in s.inputs))
            else:
                s = dataclasses.replace(s, id=ids[s.id])
            self.stages.append(s)
            added.append(s.id)
            if old_id in other.positions:
                self.positions[s.id] = other.positions[old_id]
        if added:
            self.output = ids.get(other.output) if other.output is not None else None
        return added

    def import_network(self, other: Pipeline, algorithms: dict[str, Algorithm]) -> list[int]:
        """Add a copy of `other`'s stages at the end, unconnected to this pipeline's, to
        borrow its effects. A file stage of `other` showing the same image as a file stage
        already here is not copied: its users use the existing one. The canvas, the canvas
        size and the output stay as they are. Returns the ids of the added stages, in order."""
        output, before = self.output_id(), len(self.stages)
        existing = {_same_file(s.path): s.id for s in self.stages
                    if isinstance(s, FileStage) and s.path is not None}
        added = self.append(other, algorithms)
        if before:  # the output stays the one shown (marked or, until now, the last)
            self.output = output
        reuse = {}
        for s in self.stages[before:]:
            if isinstance(s, FileStage) and s.path is not None and _same_file(s.path) in existing:
                reuse[s.id] = existing[_same_file(s.path)]
        if reuse:
            self.stages = [s for s in self.stages if s.id not in reuse]
            self.stages = [dataclasses.replace(s, inputs=tuple(reuse.get(i, i) for i in s.inputs))
                           if isinstance(s, AlgoStage) else s for s in self.stages]
            for sid in reuse:
                self.positions.pop(sid, None)
        return [sid for sid in added if sid not in reuse]

    def duplicate(self, ids: Sequence[int]) -> dict[int, int]:
        """Copy stages (values, inputs, disabled state; file stages with their file or
        slot). A copy takes the same inputs as its original, except that inputs from
        another copied stage use that stage's copy, so a copied chain stays a chain.
        The copies go after the last original in the list; nothing uses them yet, and the
        output stays as it is. Returns {original id: copy id}."""
        chosen = set(ids)
        originals = [s for s in self.stages if s.id in chosen]
        if not originals:
            return {}
        self.output = self.output_id()  # stays the one shown, even if it was the last
        copies = {s.id: self._new_id() for s in originals}
        at = max(self.index(s.id) for s in originals) + 1
        new = []
        for s in originals:
            if isinstance(s, AlgoStage):
                new.append(dataclasses.replace(s, id=copies[s.id], values=dict(s.values),
                                               inputs=tuple(copies.get(i, i) for i in s.inputs)))
            else:
                new.append(dataclasses.replace(s, id=copies[s.id]))
        self.stages[at:at] = new
        return copies

    def _insert_at(self, after: int | None) -> int:
        return len(self.stages) if after is None else self.index(after) + 1

    def remove(self, stage_id: int, algorithms: dict[str, Algorithm]) -> None:
        """Remove a stage. Inputs that used it are reconnected to its first input where
        that fits, as if the stage were bypassed, and are otherwise left unconnected."""
        removed = self.stage(stage_id)
        bypass = removed.inputs[0] if isinstance(removed, AlgoStage) and removed.inputs else None
        for uid in self.users(stage_id):
            s = self._algo(uid)
            alg = algorithms.get(s.algorithm)
            inputs = []
            for k, source in enumerate(s.inputs):
                if source == stage_id:
                    declared = alg.types[k] if alg is not None and k < len(alg.types) else "any"
                    fits = bypass is not None and self.connection(declared, bypass, algorithms, certain=True) is not None
                    source = bypass if fits else None
                inputs.append(source)
            self._replace(dataclasses.replace(s, inputs=tuple(inputs)))
        del self.stages[self.index(stage_id)]
        self.positions.pop(stage_id, None)
        if self.output == stage_id:
            self.output = None
        if self.canvas_id == stage_id:
            self.canvas_id = None

    def can_move(self, stage_id: int, new_index: int) -> bool:
        """Whether the stage can move to `new_index` (inputs stay earlier, users later)."""
        if not 0 <= new_index < len(self.stages):
            return False
        order = [s for s in self.stages if s.id != stage_id]
        order.insert(new_index, self.stage(stage_id))
        return _valid_order(order)

    def move(self, stage_id: int, new_index: int) -> None:
        if not self.can_move(stage_id, new_index):
            raise PipelineError("a stage must come after its inputs and before the stages that use it")
        stage = self.stage(stage_id)
        self.stages.remove(stage)
        self.stages.insert(new_index, stage)

    def can_connect(self, stage_id: int, source: int) -> bool:
        """Whether `source` can feed an input of `stage_id` without making a cycle."""
        return stage_id not in self.upstream(source)

    def set_input(self, stage_id: int, input_index: int, source: int | None) -> None:
        """Connect an input to any stage that doesn't depend on this one (or disconnect it
        with None). If the source comes later in the list, the list is re-sorted."""
        s = self._algo(stage_id)
        if source is not None and not self.can_connect(stage_id, source):
            raise PipelineError("the connection would make a cycle")
        inputs = list(s.inputs)
        inputs[input_index] = source
        self._replace(dataclasses.replace(s, inputs=tuple(inputs)))
        if source is not None and self.index(source) > self.index(stage_id):
            self._resort()

    def _resort(self) -> None:
        """Restore inputs-before-users order, moving as little as possible: repeatedly
        take the earliest stage in the current order whose inputs are all placed."""
        placed: set[int] = set()
        todo = list(self.stages)
        order = []
        while todo:
            k = next(k for k, s in enumerate(todo)
                     if not isinstance(s, AlgoStage) or all(i is None or i in placed for i in s.inputs))
            placed.add(todo[k].id)
            order.append(todo.pop(k))
        self.stages = order

    def set_position(self, stage_id: int, pos: tuple[float, float] | None) -> None:
        """A stage's position in the network view (None: not placed yet)."""
        self.index(stage_id)  # must exist
        if pos is None:
            self.positions.pop(stage_id, None)
        else:
            self.positions[stage_id] = (float(pos[0]), float(pos[1]))

    def set_canvas_file(self, stage_id: int | None) -> None:
        """Mark a file stage as the canvas (None: the first file stage is)."""
        if stage_id is not None and not isinstance(self.stage(stage_id), FileStage):
            raise PipelineError(f"stage {self.index(stage_id) + 1} is not a file")
        self.canvas_id = stage_id

    def set_value(self, stage_id: int, name: str, value: Any) -> None:
        s = self._algo(stage_id)
        self._replace(dataclasses.replace(s, values={**s.values, name: value}))

    def set_values(self, stage_id: int, values: dict[str, Any]) -> None:
        self._replace(dataclasses.replace(self._algo(stage_id), values=dict(values)))

    def set_enabled(self, stage_id: int, enabled: bool) -> None:
        """Enable or disable a stage. A disabled algorithm stage passes its first input
        through unchanged (a bypass); a disabled file or generator has nothing to pass, so
        the stages that use it fail with an error naming it."""
        self._replace(dataclasses.replace(self.stage(stage_id), enabled=bool(enabled)))

    def set_path(self, stage_id: int, path: str | Path | None) -> None:
        s = self.stage(stage_id)
        if not isinstance(s, FileStage):
            raise PipelineError(f"stage {self.index(stage_id) + 1} is not a file")
        self._replace(dataclasses.replace(s, path=None if path is None else Path(path)))

    def empty_slots(self) -> list[int]:
        """File stages still waiting for a file (from a template), in order."""
        return [s.id for s in self.stages if isinstance(s, FileStage) and s.path is None]

    def set_canvas_size(self, width: int, height: int) -> None:
        """The full-resolution canvas when there is no file stage (a file sets it otherwise)."""
        if width < 1 or height < 1:
            raise PipelineError(f"canvas size must be positive, got {width} × {height}")
        self.canvas_size = (int(width), int(height))

    def set_output(self, stage_id: int | None) -> None:
        if stage_id is not None:
            self.index(stage_id)  # must exist
        self.output = stage_id

    def update_algorithms(self, algorithms: dict[str, Algorithm]) -> list[str]:
        """After loading or a reload: keep each stage's values for parameters that still exist
        (re-coerced to the new spec), add defaults for new ones, and fit the inputs to the new
        INPUTS. Stages whose algorithm is missing are left exactly as they are. Returns what
        had to change, one message per change ("Stage 3 · Edges: ...")."""
        notes = []
        for i, s in enumerate(list(self.stages)):
            if not isinstance(s, AlgoStage):
                continue
            alg = algorithms.get(s.algorithm)
            where = f"Stage {i + 1} · {alg.name if alg else s.name or s.algorithm}"
            if alg is None:
                notes.append(f"{where}: algorithm {s.algorithm!r} is not loaded")
                continue
            values = {}
            merged = set()
            for name, spec in alg.params.items():
                pair = (f"{name}_min", f"{name}_max")
                if name not in s.values and spec.type == "range" and all(k in s.values for k in pair):
                    # A range that replaced a pair of numbers (Range Mask's lightness_min/max).
                    try:
                        values[name] = spec.coerce([s.values[k] for k in pair])
                        merged.update(pair)
                        notes.append(f"{where}: {pair[0]} and {pair[1]} became the range {name} {list(values[name])}")
                        continue
                    except (ValueError, TypeError):
                        pass
                pair = (f"{name}_x", f"{name}_y")
                if name not in s.values and spec.type == "point" and all(k in s.values for k in pair):
                    # A point that replaced a pair of numbers (center_x and center_y).
                    try:
                        values[name] = spec.coerce([s.values[k] for k in pair])
                        merged.update(pair)
                        notes.append(f"{where}: {pair[0]} and {pair[1]} became the point {name} {list(values[name])}")
                        continue
                    except (ValueError, TypeError):
                        pass
                if name not in s.values:
                    values[name] = spec.default
                    notes.append(f"{where}: new parameter {name!r} set to its default {spec.default!r}")
                    continue
                old = s.values[name]
                try:
                    values[name] = spec.coerce(old)
                except (ValueError, TypeError):
                    values[name] = spec.default
                    notes.append(f"{where}: {name} = {old!r} is not valid, reset to {spec.default!r}")
                    continue
                if _jsonable({name: values[name]}) != _jsonable({name: old}):
                    notes.append(f"{where}: {name} = {old!r} changed to {values[name]!r}")
            notes += [f"{where}: unknown parameter {name!r} dropped" for name in s.values
                      if name not in alg.params and name not in merged]
            n = len(alg.inputs)
            if len(s.inputs) != n:
                notes.append(f"{where}: had {len(s.inputs)} input(s), now takes {n}")
            inputs = (s.inputs + (None,) * n)[:n]
            self._replace(dataclasses.replace(s, values=values, inputs=inputs, name=alg.name))
        return notes

    def _algo(self, stage_id: int) -> AlgoStage:
        s = self.stage(stage_id)
        if not isinstance(s, AlgoStage):
            raise PipelineError(f"stage {self.index(stage_id) + 1} is not an algorithm")
        return s

    def _replace(self, stage: Stage) -> None:
        self.stages[self.index(stage.id)] = stage

    # --- saving ---

    def to_json(self, algorithms: dict[str, Algorithm] | None = None) -> dict:
        """The pipeline document. With `algorithms`, each algorithm stage also records the
        algorithm's NAME and file hash (informational: the id is what is loaded)."""
        def one(s: Stage) -> dict:
            d = _one(s)
            if s.id in self.positions:
                d["pos"] = [round(v, 1) for v in self.positions[s.id]]
            return d

        def _one(s: Stage) -> dict:
            if isinstance(s, FileStage):
                d = {"id": s.id, "kind": "file", "path": None if s.path is None else str(s.path)}
                if s.slot is not None:
                    d.update(slot=s.slot, hint=s.hint)
                if not s.enabled:
                    d["enabled"] = False
                return d
            d = {"id": s.id, "kind": "algorithm", "algorithm": s.algorithm}
            alg = (algorithms or {}).get(s.algorithm)
            if alg is not None:
                d.update(name=alg.name, hash=alg.file_hash)
            elif s.name:
                d["name"] = s.name
            d.update(values=_jsonable(s.values), inputs=list(s.inputs))
            if not s.enabled:
                d["enabled"] = False
            return d
        doc = {"format": PIPELINE_FORMAT, "version": PIPELINE_VERSION, "canvas": list(self.canvas_size),
               "output": self.output, "stages": [one(s) for s in self.stages]}
        if self.canvas_id is not None and any(s.id == self.canvas_id for s in self.stages):
            doc["canvas_file"] = self.canvas_id
        return doc

    @classmethod
    def from_json(cls, data: dict) -> Pipeline:
        """A pipeline from its document (any version up to PIPELINE_VERSION). Values are
        taken as saved; `update_algorithms` fits them to the loaded algorithms."""
        if not isinstance(data, dict) or data.get("format", PIPELINE_FORMAT) != PIPELINE_FORMAT:
            raise PipelineError("not an imgfx network")
        version = data.get("version")
        if not isinstance(version, int) or version < 1:
            raise PipelineError(f"unsupported network file version {version!r}")
        if version > PIPELINE_VERSION:
            raise PipelineError(f"the network was saved by a newer imgfx (version {version})")
        p = cls()
        for d in data["stages"]:
            if d["kind"] == "file":
                path = d.get("path")
                slot = d.get("slot")
                p.stages.append(FileStage(int(d["id"]), None if path is None else Path(path),
                                          None if slot is None else str(slot), str(d.get("hint", "")),
                                          bool(d.get("enabled", True))))
            elif d["kind"] == "algorithm":
                algorithm = str(d["algorithm"])
                inputs = tuple(None if i is None else int(i) for i in d.get("inputs", []))
                values = dict(d.get("values", {}))
                if algorithm in _RENAMED:
                    algorithm, order, *mapping = _RENAMED[algorithm]
                    inputs = tuple(inputs[i] if i < len(inputs) else None for i in order)
                    if mapping:
                        values = _renamed_values(values, mapping[0])
                for key, value in _ADDED.get(algorithm, {}).items():
                    values.setdefault(key, value)
                p.stages.append(AlgoStage(int(d["id"]), algorithm, values, inputs,
                                          str(d.get("name", "")), bool(d.get("enabled", True))))
            else:
                raise PipelineError(f"unknown stage kind {d['kind']!r}")
            pos = d.get("pos")
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                p.positions[int(d["id"])] = (float(pos[0]), float(pos[1]))
        if len({s.id for s in p.stages}) != len(p.stages):
            raise PipelineError("two stages have the same id")
        if not _valid_order(p.stages):
            raise PipelineError("stages refer to later or missing stages")
        output = data.get("output")
        p.output = output if any(s.id == output for s in p.stages) else None
        if "canvas" in data:
            p.set_canvas_size(*(int(v) for v in data["canvas"]))
        canvas_file = data.get("canvas_file")
        if any(s.id == canvas_file and isinstance(s, FileStage) for s in p.stages):
            p.canvas_id = canvas_file
        p._next_id = max((s.id for s in p.stages), default=0) + 1
        return p

    def dumps(self, algorithms: dict[str, Algorithm] | None = None) -> str:
        return json.dumps(self.to_json(algorithms), indent=1)

    @classmethod
    def loads(cls, text: str) -> Pipeline:
        return cls.from_json(json.loads(text))


def _same_file(path: Path) -> str:
    """A key that is equal for two paths to the same file (symlinks and .. resolved)."""
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(Path(path).absolute())


def _jsonable(values: dict[str, Any]) -> dict[str, Any]:
    """Values as JSON writes them (colours are tuples in memory, lists in JSON)."""
    return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


def _valid_order(stages: list[Stage]) -> bool:
    seen: set[int] = set()
    for s in stages:
        if isinstance(s, AlgoStage) and any(i is not None and i not in seen for i in s.inputs):
            return False
        seen.add(s.id)
    return True


# --- cache -----------------------------------------------------------------------

@dataclass(frozen=True)
class StageResult:
    array: np.ndarray        # read-only
    referred: str            # "display", "scene" or "unknown" (see SourceInfo)
    full_size: tuple[int, int] | None = None  # files: full-resolution (width, height)


class StageCache:
    """Results by key, least recently used dropped first beyond `max_bytes`. Thread-safe."""

    def __init__(self, max_bytes: int = 3 << 30):
        self.max_bytes = max_bytes
        self._items: OrderedDict[str, StageResult] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> StageResult | None:
        with self._lock:
            r = self._items.get(key)
            if r is not None:
                self._items.move_to_end(key)
            return r

    def put(self, key: str, result: StageResult) -> None:
        result.array.flags.writeable = False  # shared between stages and threads
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old.array.nbytes
            self._items[key] = result
            self._bytes += result.array.nbytes
            while self._bytes > self.max_bytes and len(self._items) > 1:
                _, dropped = self._items.popitem(last=False)
                self._bytes -= dropped.array.nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def __len__(self) -> int:
        return len(self._items)


# --- evaluation ------------------------------------------------------------------

@dataclass(frozen=True)
class Canvas:
    width: int               # at this scale
    height: int
    scale: float
    full_width: int
    full_height: int
    source: int | None = None      # the file stage that set it; None: the network's canvas size
    unreadable: int | None = None  # the canvas file, when it couldn't be read and another stood in


class Evaluator:
    """Evaluates stages of a snapshot at proxy scale, through the cache.

    The canvas file (`Snapshot.canvas_file`) sets the canvas and the scale (its proxy fits `max_long_side`);
    every other file's proxy is made at that same scale. Without file stages the canvas
    is the snapshot's `canvas_size`, at the scale that fits `max_long_side`.
    """

    def __init__(
        self,
        algorithms: dict[str, Algorithm],
        cache: StageCache,
        max_long_side: int = DEFAULT_MAX_LONG_SIDE,
        cache_dir: Path | None = None,
    ):
        self.algorithms = algorithms
        self.cache = cache
        self.max_long_side = max_long_side
        self.cache_dir = cache_dir
        self._unreadable: dict[str, str] = {}  # file key -> why it failed to load

    def canvas(self, snap: Snapshot, cached_only: bool = False) -> Canvas:
        """The canvas set by the canvas file; if that can't be read, by the first readable
        file stage after it (`Snapshot.canvas_candidates`), else by the network's canvas
        size. Stages that use the unreadable file still fail, naming it."""
        unreadable = None
        for f in snap.canvas_candidates():
            try:
                _, r = self._file(f, None, cached_only)
            except StageError:
                if unreadable is None:
                    unreadable = f.id
                continue
            h, w = r.array.shape[:2]
            fw, fh = r.full_size
            return Canvas(w, h, w / fw if fw else 1.0, fw, fh, f.id, unreadable)
        fw, fh = snap.canvas_size
        scale = min(1.0, self.max_long_side / max(fw, fh))
        return Canvas(max(1, round(fw * scale)), max(1, round(fh * scale)), scale, fw, fh, None, unreadable)

    def evaluate(self, snap: Snapshot, stage_id: int, run: frozenset[int] = frozenset()) -> StageResult:
        """The result of `stage_id`. Stages with LIVE = False run only if listed in `run`
        (otherwise NeedsRun, unless cached)."""
        canvas = self.canvas(snap)
        return self._eval(snap, stage_id, canvas, run, {}, cached_only=False)[1]

    def cached(self, snap: Snapshot, stage_id: int) -> StageResult | None:
        """The cached result of a stage, without running or loading anything."""
        entry = self.cached_entry(snap, stage_id)
        return entry[1] if entry else None

    def cached_entry(self, snap: Snapshot, stage_id: int) -> tuple[str, StageResult] | None:
        """(cache key, result) of a stage if cached; the key identifies the result exactly."""
        try:
            canvas = self.canvas(snap, cached_only=True)
            return self._eval(snap, stage_id, canvas, frozenset(), {}, cached_only=True)
        except (StageError, NeedsRun, _NotCached):
            return None

    def _file(self, stage: FileStage, scale: float | None, cached_only: bool) -> tuple[str, StageResult]:
        """A file's proxy: the canvas file's at `max_long_side` (scale None), others at `scale`."""
        if stage.path is None:
            hint = f" ({stage.hint})" if stage.hint else ""
            raise StageError(stage.id, f"Slot {stage.slot or 'File'!r} is empty: choose a file{hint} with Replace File…")
        try:
            st = stage.path.stat()
        except OSError as e:
            raise StageError(stage.id, f"Cannot open {stage.path}: {e.strerror}") from e
        key = _key("file", str(stage.path.resolve()), st.st_mtime_ns, st.st_size, self.max_long_side,
                   None if scale is None else f"{scale:.6f}")
        hit = self.cache.get(key)
        if hit is not None:
            return key, hit
        if key in self._unreadable:  # (so cached-only lookups fail the same way)
            raise StageError(stage.id, self._unreadable[key])
        if cached_only:
            raise _NotCached()
        try:
            proxy = get_proxy(stage.path, self.max_long_side, self.cache_dir, scale=scale)
        except Exception as e:
            self._unreadable[key] = str(e)
            raise StageError(stage.id, str(e)) from e
        result = StageResult(proxy.image, proxy.referred, (proxy.full_width, proxy.full_height))
        self.cache.put(key, result)
        return key, result

    def _eval(self, snap, stage_id, canvas, run, memo, cached_only) -> tuple[str, StageResult]:
        if stage_id in memo:
            return memo[stage_id]
        stage = snap.stage(stage_id)
        if not stage.enabled:
            # Bypass: the first input's result under its own key, so toggling never re-runs.
            memo[stage_id] = self._eval(snap, bypass_source(snap, stage), canvas, run, memo, cached_only)
            return memo[stage_id]
        if isinstance(stage, FileStage):
            is_canvas = stage.id == canvas.source
            memo[stage_id] = self._file(stage, None if is_canvas else canvas.scale, cached_only)
            return memo[stage_id]

        alg = stage_algorithm(stage, self.algorithms)
        sources = stage_inputs(stage, alg)
        inputs = [self._eval(snap, src, canvas, run, memo, cached_only) for src in sources]
        check_bypassed_inputs(snap, stage, alg, sources, [r for _, r in inputs])
        key = _key("algo", alg.id, alg.file_hash, sorted(stage.values.items(), key=lambda kv: kv[0]),
                   canvas.scale, canvas.width, canvas.height, [k for k, _ in inputs])
        hit = self.cache.get(key)
        if hit is None:
            if cached_only:
                raise _NotCached()
            if not alg.live and stage.id not in run:
                raise NeedsRun(stage.id)
            hit = run_stage(stage, alg, [r for _, r in inputs], canvas)
            self.cache.put(key, hit)
        memo[stage_id] = (key, hit)
        return memo[stage_id]


def stage_algorithm(stage: AlgoStage, algorithms: dict[str, Algorithm]) -> Algorithm:
    """The stage's algorithm, or StageError if it isn't loaded."""
    alg = algorithms.get(stage.algorithm)
    if alg is None:
        raise StageError(stage.id, f"Algorithm {stage.algorithm!r} is not loaded (see the console)")
    return alg


def stage_inputs(stage: AlgoStage, alg: Algorithm) -> list[int]:
    """The stage ids feeding each input, or StageError if one isn't connected."""
    out = []
    for name, src in zip(alg.inputs, stage.inputs):
        if src is None:
            raise StageError(stage.id, f"{alg.name}: input {name!r} is not connected")
        out.append(src)
    return out


def bypass_source(snap: Snapshot, stage: Stage) -> int:
    """The stage a disabled stage passes through (its first input), or StageError."""
    if isinstance(stage, AlgoStage) and stage.inputs and stage.inputs[0] is not None:
        return stage.inputs[0]
    if isinstance(stage, AlgoStage) and stage.inputs:
        raise StageError(stage.id, "The stage is disabled and its first input is not connected")
    raise StageError(stage.id, "The stage is disabled and has no input to pass through")


def check_bypassed_inputs(snap: Snapshot, stage: AlgoStage, alg: Algorithm, sources: list[int],
                          inputs: list[StageResult]) -> None:
    """StageError naming the disabled stage when one passes through a type an input doesn't take."""
    for name, declared, src, r in zip(alg.inputs, alg.types, sources, inputs):
        if not snap.stage(src).enabled:
            actual = fields.data_type(r.array)
            if fields.conversion(declared, actual) is None:
                raise StageError(stage.id, f"{alg.name}: input {name!r} expects {declared}, but disabled "
                                           f"stage {snap.index(src) + 1} passes {actual} through")


def run_stage(stage: AlgoStage, alg: Algorithm, inputs: list[StageResult], canvas: Canvas) -> StageResult:
    """Run one algorithm stage on its input results (shared by the preview and the full render)."""
    sources = [SourceInfo(referred=r.referred) for r in inputs]
    try:
        array = evaluate(alg, [r.array for r in inputs], stage.values, canvas.scale, sources,
                         (canvas.width, canvas.height),
                         spatial_factor(canvas.full_width, canvas.full_height, canvas.scale))
    except AlgorithmError as e:
        raise StageError(stage.id, str(e), e.details) from e
    return StageResult(array, inputs[0].referred if inputs else "unknown")


class _NotCached(Exception):
    pass


def _key(*parts: Any) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()
