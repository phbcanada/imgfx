"""Preview loop: debounced stage evaluation on a worker thread.

A request starts a short timer; when it fires the latest request is evaluated.
Only one evaluation runs at a time. Requests that arrive meanwhile collapse into
one follow-up, and results from outdated requests are dropped (the stages they
finished stay in the cache, so the follow-up reuses them).
"""

import logging
import time
import traceback
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage

from imgfx import fields
from imgfx.graph import Canvas, Evaluator, NeedsRun, Snapshot, StageError, StageResult
from imgfx.gui.display import to_qimage, to_qimage_and_histogram

log = logging.getLogger(__name__)

DEBOUNCE_MS = 150
THUMB_SIZE = 160  # long side of stage thumbnails, in pixels
MAX_THUMBS = 256


def emit_if_alive(signal, *args) -> None:
    """Emit from a worker thread; if the window was closed while the work ran, the
    signal's QObject is gone and there is nobody to tell, so drop it quietly."""
    try:
        signal.emit(*args)
    except RuntimeError:  # "Signal source has been deleted"
        pass


def display_image(array: np.ndarray) -> tuple[QImage, np.ndarray | None]:
    """A stage result as a QImage, plus its histogram for images (None for fields)."""
    if fields.data_type(array) in ("rgb", "rgba"):
        return to_qimage_and_histogram(array)
    return to_qimage(fields.visualize(array)), None


@dataclass(frozen=True)
class Rendered:
    stage_id: int
    result: StageResult
    image: QImage
    histogram: np.ndarray | None
    canvas: Canvas


@dataclass(frozen=True)
class _Request:
    generation: int
    snapshot: Snapshot
    stage_id: int
    run: frozenset[int]


class _Signals(QObject):
    done = Signal(int, object, object, float)       # generation, Rendered, thumbnails, seconds
    failed = Signal(int, object, object)            # generation, StageError | NeedsRun, thumbnails


class _RenderTask(QRunnable):
    def __init__(self, request: _Request, evaluator: Evaluator, thumbs: dict, signals: _Signals):
        super().__init__()
        self.request = request
        self.evaluator = evaluator
        self.thumbs = thumbs
        self.signals = signals

    def run(self):
        r = self.request
        t0 = time.perf_counter()
        try:
            result = self.evaluator.evaluate(r.snapshot, r.stage_id, r.run)
            image, hist = display_image(result.array)
            rendered = Rendered(r.stage_id, result, image, hist, self.evaluator.canvas(r.snapshot))
        except (StageError, NeedsRun) as e:
            emit_if_alive(self.signals.failed, r.generation, e, self._thumbnails())
        except Exception as e:
            err = StageError(r.stage_id, f"{type(e).__name__}: {e}", traceback.format_exc())
            emit_if_alive(self.signals.failed, r.generation, err, self._thumbnails())
        else:
            emit_if_alive(self.signals.done, r.generation, rendered, self._thumbnails(), time.perf_counter() - t0)

    def _thumbnails(self) -> dict[int, QImage]:
        """Thumbnails of every stage with a cached result (made once per result)."""
        out = {}
        for stage in self.request.snapshot.stages:
            entry = self.evaluator.cached_entry(self.request.snapshot, stage.id)
            if entry is None:
                continue
            key, cached = entry
            if key not in self.thumbs:
                a = cached.array
                step = max(1, max(a.shape[:2]) // THUMB_SIZE)
                self.thumbs[key] = display_image(np.ascontiguousarray(a[::step, ::step]))[0]
            out[stage.id] = self.thumbs[key]
        while len(self.thumbs) > MAX_THUMBS:  # oldest first
            del self.thumbs[next(iter(self.thumbs))]
        return out


class PreviewController(QObject):
    rendered = Signal(object, object)    # Rendered, thumbnails {stage id: QImage}
    failed = Signal(object, object)      # StageError | NeedsRun, thumbnails
    busy = Signal(bool)                  # True while an evaluation runs on the worker

    def __init__(self, evaluator: Evaluator, parent=None):
        super().__init__(parent)
        self.evaluator = evaluator
        self._generation = 0
        self._pending: _Request | None = None
        self._running = False
        self._thumbs: dict[str, QImage] = {}  # by stage cache key; used by one worker at a time
        self._signals = _Signals()
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self._start)

    def request(self, snapshot: Snapshot, stage_id: int, run: frozenset[int] = frozenset()) -> None:
        self._generation += 1
        self._pending = _Request(self._generation, snapshot, stage_id, run)
        self._timer.start()

    def _start(self) -> None:
        if self._running or self._pending is None:
            return
        request, self._pending = self._pending, None
        self._running = True
        self.busy.emit(True)
        QThreadPool.globalInstance().start(_RenderTask(request, self.evaluator, self._thumbs, self._signals))

    def _finish(self) -> None:
        self._running = False
        if self._pending is not None and not self._timer.isActive():
            self._start()
        if not self._running:
            self.busy.emit(False)

    def _on_done(self, generation: int, rendered: Rendered, thumbs: dict, seconds: float) -> None:
        self._finish()
        if generation != self._generation:
            log.debug("Dropped outdated preview (%.0f ms)", seconds * 1000)
            return
        log.debug("Stage rendered in %.0f ms", seconds * 1000)
        self.rendered.emit(rendered, thumbs)

    def _on_failed(self, generation: int, error, thumbs: dict) -> None:
        self._finish()
        if generation != self._generation:
            return
        if isinstance(error, StageError):
            log.error("%s", error.details.rstrip() or str(error))
        self.failed.emit(error, thumbs)
