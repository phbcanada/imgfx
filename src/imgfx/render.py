"""Full-resolution render: evaluation, the render subprocess and its sidecar JSON.

`render_snapshot` evaluates the output stage of a snapshot at scale 1.0, in list
order, loading files at full size and freeing each stage's result as soon as no
later stage needs it (there is no stage cache here: at 10k × 10k one RGBA image is
1.6 GB). It runs in the same process; the GUI runs it in a separate one through
`python -m imgfx.render <job.json>` (see `main`) so that a crash or a memory blowup in
experimental code doesn't take down the session.

`render_job` does a whole render as the subprocess does it: evaluate, write the image
(and an optional 8-bit copy), then the sidecar `<image file name>.json`, a pipeline
document with `kind: "render"` whose `render` block records what was written, when,
how long it took, the input files' hashes, the models used and the imgfx commit
(see `render_info`). Seeds are parameters, so they are in the stage values.

The subprocess reads a job file (`RenderJob`) and reports on stdout, one JSON object
per line: {"event": "progress", "done", "total", "label"}, {"event": "log", "level",
"name", "message"}, {"event": "error", "stage", "message", "details"}, {"event":
"cancelled"} or {"event": "done", "outputs", "sidecar", "seconds"}. Anything the
algorithms print goes to stderr. SIGTERM cancels it; images are written under a
temporary name and renamed, so a cancelled render leaves no partial files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from imgfx import document, io
from imgfx.algorithms import Algorithm, default_algorithms_dir, discover
from imgfx.document import Document
from imgfx.graph import (
    AlgoStage, Canvas, FileStage, Pipeline, PipelineError, Snapshot, Stage, StageError, StageResult, bypass_source,
    check_bypassed_inputs, run_stage, stage_algorithm, stage_inputs,
)

log = logging.getLogger(__name__)

# progress(done, total, label): `done` stages finished of `total`, `label` the one starting now.
Progress = Callable[[int, int, str], None]


class RenderCancelled(BaseException):
    """The render was cancelled. A BaseException, like KeyboardInterrupt, so that the
    `except Exception` around an algorithm's run doesn't turn it into a stage error."""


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


def _sources(s: Stage) -> list[int]:
    """The stages a stage reads: a disabled one only its first input (the bypass)."""
    if not isinstance(s, AlgoStage):
        return []
    inputs = s.inputs if s.enabled else s.inputs[:1]
    return [i for i in inputs if i is not None]


def needed_stages(snap: Snapshot, stage_id: int) -> list[int]:
    """The stages `stage_id` depends on (itself included), in evaluation order."""
    needed = {stage_id}
    for s in reversed(snap.stages):
        if s.id in needed:
            needed.update(_sources(s))
    return [s.id for s in snap.stages if s.id in needed]


def check_renderable(snap: Snapshot, algorithms: dict[str, Algorithm]) -> list[str]:
    """Problems that would stop a render of the output stage, before starting one."""
    if snap.output is None:
        return ["The network has no stages"]
    problems = []
    for sid in needed_stages(snap, snap.output):
        s = snap.stage(sid)
        where = stage_label(snap, sid, algorithms)
        if not s.enabled:
            try:
                bypass_source(snap, s)
            except StageError as e:
                problems.append(f"{where}: {str(e)[0].lower()}{str(e)[1:]}")
            continue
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
        raise StageError(0, "The network has no stages")
    order = needed_stages(snap, stage_id)
    needed = set(order)
    # The canvas file sets the canvas size, so it loads first (it has no inputs), even
    # when the output doesn't use its pixels. If it is missing (and the output doesn't
    # need it, see check_renderable), the next file stands in, as in the preview.
    first = next((f for f in snap.canvas_candidates() if f.path is not None and f.path.exists()), None)
    if first is not None:
        order = [first.id] + [sid for sid in order if sid != first.id]
    # How many later stages still need each result; a result is dropped at zero.
    uses = dict.fromkeys(order, 0)
    for sid in order:
        for src in set(_sources(snap.stage(sid))):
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
        if isinstance(s, FileStage) and (s.enabled or sid not in needed):
            # (a disabled canvas file still sets the canvas)
            result = _load(s)
            if first is not None and s.id == first.id:
                h, w = result.array.shape[:2]
                canvas = Canvas(w, h, 1.0, w, h)
        else:
            if not s.enabled:
                sources = [bypass_source(snap, s)]
                result = results[sources[0]]
            else:
                alg = stage_algorithm(s, algorithms)
                sources = stage_inputs(s, alg)
                check_bypassed_inputs(snap, s, alg, sources, [results[i] for i in sources])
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


# --- sidecar -------------------------------------------------------------------------

def sidecar_path(image: str | Path) -> Path:
    """`render.exr` -> `render.exr.json`."""
    image = Path(image)
    return image.with_name(image.name + ".json")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    """The imgfx checkout's commit and whether it has uncommitted changes (empty if not a checkout)."""
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True,
                               timeout=5, check=True).stdout.strip() != ""
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"commit": commit, "dirty": dirty}


def peak_memory_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1 << 20) if sys.platform == "darwin" else rss / 1024, 1)  # bytes on macOS, KiB on Linux


def render_info(snap: Snapshot, rendered: RenderResult, outputs: list[dict], started: float, seconds: float,
                models: list[str] = (), warnings: list[str] | None = None) -> dict:
    """The sidecar's `render` block. `models`: the names of the models used (see imgfx.ml)."""
    from imgfx import __version__, ml

    inputs = []
    for sid in needed_stages(snap, rendered.stage_id):
        s = snap.stage(sid)
        if isinstance(s, FileStage) and s.path is not None:
            st = s.path.stat()
            inputs.append({"stage": sid, "path": str(s.path.absolute()), "bytes": st.st_size,
                           "modified": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
                           "sha256": file_sha256(s.path)})
    info = {
        "timestamp": datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds"),
        "seconds": round(seconds, 2),
        "stage": rendered.stage_id,
        "canvas": [rendered.canvas.full_width, rendered.canvas.full_height],
        "outputs": outputs,
        "inputs": inputs,
        "models": [ml.describe(name) for name in models],
        "imgfx": {"version": __version__, **git_state()},
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    mem = peak_memory_mb()
    if mem is not None:
        info["peak_memory_mb"] = mem
    if warnings:
        info["warnings"] = list(warnings)
    return info


# --- jobs ----------------------------------------------------------------------------

JOB_FORMAT = "imgfx-render-job"


@dataclass
class RenderJob:
    """What to render: the pipeline document (absolute paths), the image to write, an
    optional 8-bit copy (.png or .jpg) and the EXR precision."""
    pipeline: dict
    output: Path
    extra: Path | None = None
    half: bool = True
    algorithms_dir: Path | None = None
    warnings: list[str] = field(default_factory=list)  # noted when the job was made

    @classmethod
    def make(cls, pipeline: Pipeline, algorithms: dict[str, Algorithm], output: str | Path,
             extra: str | Path | None = None, half: bool = True, algorithms_dir: Path | None = None) -> RenderJob:
        data = document.to_json(Document(pipeline, "render"), None, algorithms)
        return cls(data, Path(output).absolute(), None if extra is None else Path(extra).absolute(), half,
                   algorithms_dir)

    def to_json(self) -> dict:
        return {"format": JOB_FORMAT, "version": 1, "pipeline": self.pipeline, "output": str(self.output),
                "extra": None if self.extra is None else str(self.extra), "half": self.half,
                "algorithms_dir": None if self.algorithms_dir is None else str(self.algorithms_dir)}

    @classmethod
    def from_json(cls, data: dict) -> RenderJob:
        if data.get("format") != JOB_FORMAT:
            raise ValueError("not an imgfx render job")
        return cls(data["pipeline"], Path(data["output"]), None if data.get("extra") is None else Path(data["extra"]),
                   bool(data.get("half", True)),
                   None if data.get("algorithms_dir") is None else Path(data["algorithms_dir"]))


def check_outputs(output: Path, extra: Path | None) -> None:
    """Raise ImageSaveError unless the image is EXR or TIFF and the copy PNG or JPEG."""
    if io.export_format(output) not in ("exr", "tiff"):
        raise io.ImageSaveError(f"{output.name}: the render is written as EXR or 16-bit TIFF (.exr, .tif)")
    if extra is not None and io.export_format(extra) not in ("png", "jpeg"):
        raise io.ImageSaveError(f"{extra.name}: the 8-bit copy is PNG or JPEG (.png, .jpg)")


def load_algorithms(directory: Path | None = None) -> dict[str, Algorithm]:
    return {a.id: a for a in discover(directory or default_algorithms_dir()) if isinstance(a, Algorithm)}


def render_job(job: RenderJob, algorithms: dict[str, Algorithm] | None = None,
               progress: Progress | None = None, cancelled: Callable[[], bool] | None = None) -> dict:
    """Render a job and write its files. Returns {"outputs": [...], "sidecar": path, "seconds": s}."""
    started = time.time()
    t0 = time.perf_counter()
    check_outputs(job.output, job.extra)
    algorithms = load_algorithms(job.algorithms_dir) if algorithms is None else algorithms
    doc = document.from_json(job.pipeline, None, algorithms)
    warnings = list(job.warnings)
    for d in job.pipeline.get("stages", []):
        alg = algorithms.get(d.get("algorithm", ""))
        if alg is not None and d.get("hash") and d["hash"] != alg.file_hash:
            warnings.append(f"{alg.path.name} changed since the render was started; rendered with the version on disk")
    warnings += doc.pipeline.update_algorithms(algorithms)
    for w in warnings:
        log.warning("%s", w)
    snap = doc.pipeline.snapshot()
    problems = check_renderable(snap, algorithms)
    if problems:
        raise StageError(0, "Cannot render: " + "; ".join(problems))

    from imgfx import ml
    model_requests = ml.requests()
    rendered = render_snapshot(snap, algorithms, progress=progress, cancelled=cancelled)
    models = ml.requested_since(model_requests)
    outputs = []
    for path, half in [(job.output, job.half), (job.extra, True)]:
        if path is None:
            continue
        if cancelled is not None and cancelled():
            raise RenderCancelled()
        path.parent.mkdir(parents=True, exist_ok=True)
        io.save_image(path, rendered.result.array, half=half)
        out = {"path": path.name, "abs_path": str(path), "format": io.export_format(path)}
        if out["format"] == "exr":
            out["precision"] = "half" if half else "float"
        outputs.append(out)
    seconds = time.perf_counter() - t0
    sidecar = sidecar_path(job.output)
    info = render_info(snap, rendered, outputs, started, seconds, models, warnings)
    document.save(sidecar, Document(doc.pipeline, "render", render=info), algorithms)
    log.info("Rendered %s in %.1f s", job.output.name, seconds)
    return {"outputs": [o["abs_path"] for o in outputs], "sidecar": str(sidecar), "seconds": round(seconds, 2)}


# --- the subprocess ------------------------------------------------------------------

def command(job_file: Path) -> list[str]:
    """The command line that runs a job file in a new process."""
    return [sys.executable, "-m", "imgfx.render", str(job_file)]


class _EventHandler(logging.Handler):
    def __init__(self, emit_event):
        super().__init__(logging.DEBUG)
        self.emit_event = emit_event

    def emit(self, record):
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + logging.Formatter().formatException(record.exc_info)
            self.emit_event({"event": "log", "level": record.levelname, "name": record.name, "message": message})
        except Exception:
            self.handleError(record)


def _cancel_on_sigterm() -> None:
    def handler(signum, frame):
        raise RenderCancelled()
    signal.signal(signal.SIGTERM, handler)


def run_job_process(job_file: Path) -> int:
    """The subprocess: run a job file, reporting JSON events on stdout (see the module docstring)."""
    # Keep the real stdout for events; everything else printed goes to stderr.
    events = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(event: dict) -> None:
        events.write(json.dumps(event) + "\n")
        events.flush()

    root = logging.getLogger()
    root.handlers[:] = [_EventHandler(emit)]
    root.setLevel(logging.INFO)
    logging.getLogger("imgfx").setLevel(logging.DEBUG)
    _cancel_on_sigterm()
    try:
        job = RenderJob.from_json(json.loads(Path(job_file).read_text(encoding="utf-8")))
        done = render_job(job, progress=lambda d, t, label: emit(
            {"event": "progress", "done": d, "total": t, "label": label}))
    except RenderCancelled:
        emit({"event": "cancelled"})
        return 2
    except StageError as e:
        emit({"event": "error", "stage": e.stage_id or None, "message": str(e), "details": e.details})
        return 1
    except Exception as e:
        import traceback
        emit({"event": "error", "stage": None, "message": f"{type(e).__name__}: {e}",
              "details": traceback.format_exc()})
        return 1
    emit({"event": "done", **done})
    return 0


def cli(argv: list[str] | None = None) -> int:
    """`imgfx render pipeline.imgfx out.exr [--also out.png] [--float]`: render without the GUI."""
    parser = make_parser()
    args = parser.parse_args(argv)
    return _cli(args)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imgfx render", description="Render a network at full resolution.")
    parser.add_argument("pipeline", metavar="NETWORK", help="a network file (.imgfx) or render sidecar (.json)")
    parser.add_argument("output", metavar="OUTPUT", help="the image to write (.exr or .tif); its sidecar is <output>.json")
    parser.add_argument("--also", metavar="FILE", help="also write an 8-bit copy (.png or .jpg)")
    parser.add_argument("--float", action="store_true", help="write EXR as float32 instead of half")
    return parser


def _cli(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        algorithms = load_algorithms()
        doc = document.load(args.pipeline, algorithms)
        for note in doc.notes:
            log.info("%s", note)
        job = RenderJob.make(doc.pipeline, algorithms, args.output, args.also, not args.float)
        done = render_job(job, algorithms, progress=lambda d, t, label: print(f"[{d}/{t}] {label}", file=sys.stderr))
    except (StageError, PipelineError, io.ImageSaveError, OSError, ValueError) as e:
        print(f"imgfx render: {e}", file=sys.stderr)
        if isinstance(e, StageError) and e.details:
            print(e.details, file=sys.stderr)
        return 1
    print(done["sidecar"])
    return 0


if __name__ == "__main__":
    # Run the imported module's function, so there is one RenderCancelled class, not two.
    from imgfx.render import run_job_process as _run
    sys.exit(_run(Path(sys.argv[1])))
