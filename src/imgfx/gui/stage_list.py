"""Left column: the stage list, top to bottom in evaluation order, with its buttons."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu, QPushButton, QSizePolicy, QToolButton,
    QVBoxLayout, QWidget,
)

from imgfx.algorithms import Algorithm, LoadError
from imgfx.graph import AlgoStage, FileStage, Pipeline

THUMB_W, THUMB_H = 72, 54
DISABLED_OPACITY = 0.35  # disabled stages are drawn faded
BADGE_W = 18  # width of the output-type badge, in points; it is as tall as a thumbnail

TYPE_TIPS = {
    "rgb": "Output: rgb (colour)",
    "rgba": "Output: rgba (colour with alpha)",
    "image": "Output: image (rgb or rgba; known once loaded)",
    "scalar": "Output: scalar (mask, depth, distance)",
    "vector": "Output: vector field (offsets in pixels)",
    "labels": "Output: labels (segments)",
    "unknown": "Output: not known yet",
}


class TypeBadge(QWidget):
    """A tall strip showing a stage's output type: R, G, B bands from top to bottom for
    rgb (plus a grey alpha band for rgba), a white-to-black ramp for scalar, an arrow for vector, a patchwork
    for labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(BADGE_W, THUMB_H)
        self.kind = "unknown"
        self.set_type("unknown")

    def set_type(self, kind: str) -> None:
        parts = kind.split("|")
        if len(parts) > 1 and all(t in TYPE_TIPS for t in parts):
            # One of several types (an OUTPUT list), decided when the stage runs.
            self.kind = kind
            self.setToolTip(f"Output: {' or '.join(parts)} (known once it has run)")
        else:
            self.kind = kind if kind in TYPE_TIPS else "unknown"
            self.setToolTip(TYPE_TIPS[self.kind])
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0.5, 0.5, BADGE_W - 1, THUMB_H - 1)
        clip = QPainterPath()
        clip.addRoundedRect(r, 3, 3)
        p.setClipPath(clip)
        p.fillRect(r, QColor("#262626"))
        inner = r.adjusted(3, 3, -3, -3)
        parts = self.kind.split("|")
        if len(parts) > 1:
            # Undecided: each possible type in its own section, top to bottom, dimmed.
            h = inner.height() / len(parts)
            for i, part in enumerate(parts):
                self._draw(p, part, QRectF(inner.left(), inner.top() + i * h, inner.width(), h - 2), r, dim=True)
        else:
            self._draw(p, self.kind, inner, r)
        p.end()

    @staticmethod
    def _draw(p: QPainter, k: str, inner: QRectF, r: QRectF, dim: bool = False) -> None:
        p.save()
        if dim:
            p.setOpacity(0.6)
        if k in ("rgb", "rgba", "image"):
            colors = ["#e5484d", "#46a758", "#3e7bfa"] + (["#b0b0b0"] if k == "rgba" else [])
            h = inner.height() / len(colors)
            for i, c in enumerate(colors):
                color = QColor(c)
                if k == "image":
                    color.setAlpha(150)
                p.fillRect(QRectF(inner.left(), inner.top() + i * h, inner.width(), h), color)
        elif k == "scalar":
            g = QLinearGradient(inner.topLeft(), inner.bottomLeft())
            g.setColorAt(0, QColor("white"))
            g.setColorAt(1, QColor("black"))
            p.fillRect(inner, g)
        elif k == "vector":
            inner = QRectF(inner.left(), inner.center().y() - inner.width() / 2, inner.width(), inner.width())
            pen = QPen(QColor("#5ccfe6"), 1.6)
            p.setPen(pen)
            a, b = QPointF(inner.left(), inner.bottom()), QPointF(inner.right(), inner.top())
            p.drawLine(a, b - QPointF(1.5, -1.5))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#5ccfe6"))
            p.drawPolygon(QPolygonF([b, b + QPointF(-6, 1), b + QPointF(-1, 6)]))
        elif k == "labels":
            colors = ("#f2a03d", "#8e6ad8", "#3fb6a8", "#d9568a")
            rows = 6
            w, h = inner.width() / 2, inner.height() / rows
            for j in range(rows):
                for i in range(2):
                    c = colors[(j * 2 + i + j // 2) % len(colors)]
                    p.fillRect(QRectF(inner.left() + i * w, inner.top() + j * h, w, h), QColor(c))
        else:
            p.setPen(QColor("#999"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "?")
        p.restore()


class _Row(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumb = QLabel()
        self.thumb.setFixedSize(THUMB_W, THUMB_H)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setStyleSheet("background: #262626; color: #777; font-size: 10px;")
        self.title = QLabel()
        self.title.setStyleSheet("font-weight: bold;")
        self.detail = QLabel()
        self.detail.setStyleSheet("font-size: 11px;")
        self.detail.setWordWrap(True)
        text = QVBoxLayout()
        text.setSpacing(1)
        text.addWidget(self.title)
        text.addWidget(self.detail)
        text.addStretch(1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.badge = TypeBadge()
        layout.addWidget(self.thumb)
        layout.addLayout(text, 1)
        layout.addWidget(self.badge)

    def set_thumbnail(self, image: QImage | None, note: str) -> None:
        if image is None:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText(note)
            return
        dpr = self.devicePixelRatioF()
        pm = QPixmap.fromImage(image).scaled(
            QSize(THUMB_W, THUMB_H) * dpr, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        pm.setDevicePixelRatio(dpr)
        self.thumb.setPixmap(pm)


class StageList(QWidget):
    """Shows the pipeline's stages. Emits requests; the main window edits the pipeline."""

    selected = Signal(object)              # stage id, or None
    add_file_requested = Signal()
    add_algorithm_requested = Signal(str)  # algorithm id
    remove_requested = Signal()
    move_requested = Signal(int)           # -1 up, +1 down
    output_requested = Signal()
    file_dropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._list = QListWidget()
        self._list.setSpacing(1)
        self._list.currentItemChanged.connect(self._on_current)
        self._rows: dict[int, _Row] = {}

        add_file = QPushButton("+ File…")
        add_file.setToolTip("Add an image file as a stage (or drop files on the list)")
        add_file.clicked.connect(self.add_file_requested)
        self._add_alg = QToolButton()
        self._add_alg.setText("+ Algorithm")
        self._add_alg.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._add_alg.setToolTip("Add an algorithm stage after the selected one")
        self._add_alg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._menu = QMenu(self)
        self._add_alg.setMenu(self._menu)
        top = QHBoxLayout()
        top.addWidget(add_file)
        top.addWidget(self._add_alg)

        def tool(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            return b

        self._up = tool("▲", "Move the stage up", lambda: self.move_requested.emit(-1))
        self._down = tool("▼", "Move the stage down", lambda: self.move_requested.emit(1))
        self._output = tool("★", "Make this the output stage (O)", self.output_requested)
        self._remove = tool("🗑", "Remove the stage (Delete)", self.remove_requested)
        bottom = QHBoxLayout()
        for b in (self._up, self._down, self._output):
            bottom.addWidget(b)
        bottom.addStretch(1)
        bottom.addWidget(self._remove)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self._list, 1)
        layout.addLayout(bottom)
        self._update_buttons()

    # --- contents ---

    def set_algorithms(self, results: list[Algorithm | LoadError]) -> None:
        """Fill the add menu, grouped by CATEGORY (broken files listed, disabled)."""
        self._menu.clear()
        groups: dict[str, list[Algorithm]] = {}
        for r in results:
            if isinstance(r, Algorithm):
                groups.setdefault(r.category, []).append(r)
        for category in sorted(groups, key=lambda c: (c == "Finishing", c == "Other", c.lower())):
            sub = self._menu.addMenu(category)
            for alg in sorted(groups[category], key=lambda a: a.name.lower()):
                act = QAction(alg.name, self)
                act.setToolTip(alg.description)
                act.triggered.connect(lambda _=False, i=alg.id: self.add_algorithm_requested.emit(i))
                sub.addAction(act)
            sub.setToolTipsVisible(True)
        broken = [r for r in results if isinstance(r, LoadError)]
        if broken:
            self._menu.addSeparator()
            for r in broken:
                act = QAction(f"⚠ {r.path.name} (failed to load)", self)
                act.setEnabled(False)
                act.setToolTip(r.message)
                self._menu.addAction(act)
        self._menu.setToolTipsVisible(True)

    def refresh(
        self,
        pipeline: Pipeline,
        algorithms: dict[str, Algorithm],
        thumbs: dict[int, QImage],
        notes: dict[int, str],
        select: int | None = None,
    ) -> None:
        """Rebuild the rows. `notes` holds short markers for stages without a picture
        ("error", "needs Run", ...). Keeps the selection unless `select` is given."""
        current = select if select is not None else self.current_id()
        self._list.blockSignals(True)
        self._list.clear()
        self._rows.clear()
        output = pipeline.output_id()
        for n, stage in enumerate(pipeline.stages, start=1):
            row = _Row()
            star = "  ★" if stage.id == output else ""
            if isinstance(stage, FileStage):
                row.title.setText(f"{n} · {stage.title}{star}")
                row.detail.setText("File" if stage.slot is None else f"Slot: {stage.slot}")
            else:
                alg = algorithms.get(stage.algorithm)
                name = alg.name if alg else f"⚠ {stage.name or stage.algorithm} (missing)"
                row.title.setText(f"{n} · {name}{star}")
                row.detail.setText(_input_summary(pipeline, stage, alg))
            if not stage.enabled:
                row.detail.setText(f"Disabled · {row.detail.text()}")
                row.setToolTip("Disabled: passes its first input through (X enables it)"
                               if isinstance(stage, AlgoStage) else "Disabled (X enables it)")
                fade = QGraphicsOpacityEffect(row)
                fade.setOpacity(DISABLED_OPACITY)
                row.setGraphicsEffect(fade)
            row.set_thumbnail(thumbs.get(stage.id), notes.get(stage.id, ""))
            row.badge.set_type(pipeline.produces(stage.id, algorithms))
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, stage.id)
            item.setSizeHint(QSize(0, THUMB_H + 10))
            self._list.addItem(item)
            self._list.setItemWidget(item, row)
            self._rows[stage.id] = row
            if stage.id == current:
                self._list.setCurrentItem(item)
        self._list.blockSignals(False)
        self._update_buttons(pipeline)

    def set_thumbnails(self, thumbs: dict[int, QImage], notes: dict[int, str]) -> None:
        for sid, row in self._rows.items():
            row.set_thumbnail(thumbs.get(sid), notes.get(sid, ""))

    def set_types(self, types: dict[int, str]) -> None:
        """Actual output types of evaluated stages (refresh shows the declared ones)."""
        for sid, kind in types.items():
            if sid in self._rows:
                self._rows[sid].badge.set_type(kind)

    def current_id(self) -> int | None:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _update_buttons(self, pipeline: Pipeline | None = None) -> None:
        sid = self.current_id()
        has = sid is not None and pipeline is not None
        i = pipeline.index(sid) if has else -1
        self._up.setEnabled(has and pipeline.can_move(sid, i - 1))
        self._down.setEnabled(has and pipeline.can_move(sid, i + 1))
        self._remove.setEnabled(has)
        self._output.setEnabled(has)
        self._pipeline = pipeline

    # --- events ---

    def _on_current(self, *_):
        self._update_buttons(getattr(self, "_pipeline", None))
        self.selected.emit(self.current_id())

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._remove.isEnabled():
            self.remove_requested.emit()
        else:
            super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and all(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            self.file_dropped.emit(url.toLocalFile())


def _input_summary(pipeline: Pipeline, stage: AlgoStage, alg: Algorithm | None) -> str:
    """e.g. "Distort · image ← 1, field ← 4" (inputs by stage number)."""
    if alg is None:
        return "not loaded"
    parts = []
    for name, src in zip(alg.inputs, stage.inputs):
        parts.append(f"{name} ← {pipeline.index(src) + 1}" if src is not None else f"{name} ← ?")
    return " · ".join([alg.category, ", ".join(parts)] if parts else [alg.category])
