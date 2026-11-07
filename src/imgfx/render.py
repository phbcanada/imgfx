"""Full-resolution render: evaluation, the render subprocess and its sidecar JSON.

`render_snapshot` evaluates the output stage of a snapshot at scale 1.0, in list
order, loading files at full size and freeing each stage's result as soon as no
later stage needs it (there is no stage cache here: at 10k × 10k one RGBA image is
1.6 GB). It runs in the same process; the GUI runs it in a separate one through
`python -m imgfx.render <job.json>` (see `main`) so that a crash or a memory blowup in
experimental code doesn't take down the session.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from imgfx import io
from imgfx.algorithms import Algorithm
from imgfx.graph import (
    AlgoStage, Canvas, FileStage, Snapshot, StageError, StageResult, run_stage, stage_algorithm, stage_inputs,
)

log = logging.getLogger(__name__)

# progress(done, total, label): `done` stages finished of `total`, `label` the one starting now.
Progress = Callable[[int, int, str], None]


class RenderCancelled(Exception):
    pass


@dataclass(frozen=True)
class RenderResult:
    result: StageResult
    canvas: Canvas
    stage_id: int


def stage_label(snap: Snapshot, stage_id: int, algorithms: dict[str, Algorithm]) -> str:
    """"Stage 3 · Edges", as the stage list numbers and names it."""
    s = snap.stage(stage_id)
    if isinstance(s, FileStage):
        name = s.title
    else:
        alg = algorithms.get(s.algorithm)
        name = alg.name if alg else s.name or s.algorithm
    return f"Stage {snap.index(stage_id) + 1} · {name}"


def needed_stages(snap: Snapshot, stage_id: int) -> list[int]:
    """The stages `stage_id` depends on (itself included), in evaluation order."""
    needed = {stage_id}
    for s in reversed(snap.stages):
        if s.id in needed and isinstance(s, AlgoStage):
            needed.update(i for i in s.inputs if i is not None)
    return [s.id for s in snap.stages if s.id in needed]


def check_renderable(snap: Snapshot, algorithms: dict[str, Algorithm]) -> list[str]:
    """Problems that would stop a render of the output stage, before starting one."""
    if snap.output is None:
        return ["The pipeline has no stages"]
    problems = []
    for sid in needed_stages(snap, snap.output):
        s = snap.stage(sid)
        where = stage_label(snap, sid, algorithms)
        if isinstance(s, FileStage):
            if s.path is None:
                problems.append(f"{where}: the slot is empty")
            elif not s.path.exists():
                problems.append(f"{where}: {s.path} not found")
            continue
        alg = algorithms.get(s.algorithm)
        if alg is None:
            problems.append(f"{where}: algorithm {s.algorithm!r} is not loaded")
        elif any(src is None for src in s.inputs[:len(alg.inputs)]):
            problems.append(f"{where}: an input is not connected")
    return problems


def render_snapshot(
    snap: Snapshot,
    algorithms: dict[str, Algorithm],
    stage_id: int | None = None,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RenderResult:
    """The full-resolution result of `stage_id` (default: the output stage).

    Stages with LIVE = False always run. Raises StageError for the stage at fault, or
    RenderCancelled when `cancelled()` becomes true (checked between stages).
    """
    stage_id = snap.output if stage_id is None else stage_id
    if stage_id is None:
        raise StageError(0, "The pipeline has no stages")
    order = needed_stages(snap, stage_id)
    first = snap.canvas_file()
    if first is not None:
        # The canvas file sets the canvas size, so it loads first (it has no inputs), even
        # when the output doesn't use its pixels.
        order = [first.id] + [sid for sid in order if sid != first.id]
    # How many later stages still need each result; a result is dropped at zero.
    uses = dict.fromkeys(order, 0)
    for sid in order:
        s = snap.stage(sid)
        if isinstance(s, AlgoStage):
            for src in {i for i in s.inputs if i is not None}:
                uses[src] += 1
    results: dict[int, StageResult] = {}
    canvas = _canvas(snap)

    for done, sid in enumerate(order):
        if cancelled is not None and cancelled():
            raise RenderCancelled()
        label = stage_label(snap, sid, algorithms)
        if progress is not None:
            progress(done, len(order), label)
        log.info("%s …", label)
        s = snap.stage(sid)
        if isinstance(s, FileStage):
            result = _load(s)
            if first is not None and s.id == first.id:
                h, w = result.array.shape[:2]
                canvas = Canvas(w, h, 1.0, w, h)
        else:
            alg = stage_algorithm(s, algorithms)
            sources = stage_inputs(s, alg)
            result = run_stage(s, alg, [results[i] for i in sources], canvas)
            for src in set(sources):
                uses[src] -= 1
                if uses[src] == 0 and src != stage_id:
                    del results[src]
        result.array.flags.writeable = False
        if uses[sid] > 0 or sid == stage_id:
            results[sid] = result
    if progress is not None:
        progress(len(order), len(order), "Done")
    return RenderResult(results[stage_id], canvas, stage_id)


def _canvas(snap: Snapshot) -> Canvas:
    """The canvas without a file stage (with one, it is set when that file loads)."""
    w, h = snap.canvas_size
    return Canvas(w, h, 1.0, w, h)


def _load(stage: FileStage) -> StageResult:
    if stage.path is None:
        hint = f" ({stage.hint})" if stage.hint else ""
        raise StageError(stage.id, f"Slot {stage.slot or 'File'!r} is empty: choose a file{hint}")
    try:
        image, info = io.load_image(stage.path)
    except Exception as e:  # ImageLoadError, OSError, ...
        raise StageError(stage.id, str(e)) from e
    return StageResult(image, info.referred, (info.width, info.height))
