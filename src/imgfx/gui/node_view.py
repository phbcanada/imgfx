"""The network view: stages as cards on a canvas, flowing left to right.

Each card has its inputs on the left (one port per input, coloured by the type it
takes), its output on the right (coloured by what it produces), a thumbnail and its
output-type badge. Edges run from an output to the inputs it feeds; an edge through a
conversion (an rgba image as a scalar, a scalar as grey) is dashed and marked.

Like the stage list before it, the view only emits requests; the main window edits the
pipeline and calls `refresh`. Card positions come from `Pipeline.positions` (stages
without one are laid out automatically for display), and moving a card emits `moved`.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QAction, QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap,
)
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout,
    QMenu, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from imgfx import fields, layout
from imgfx.algorithms import Algorithm, LoadError
from imgfx.graph import AlgoStage, FileStage, Pipeline
from imgfx.gui.type_badge import TYPE_TIPS, draw_badge, type_color
from imgfx.layout import CARD_WIDTH, HEADER_HEIGHT, PORT_SPACING

THUMB_W, THUMB_H = 72, 54
BADGE_W = 10
PORT_R = 5.0
DISABLED_OPACITY = 0.35
GRID = 20
MIN_ZOOM, MAX_ZOOM = 0.15, 2.5

BACKGROUND = QColor("#1c1c1c")
GRID_DOT = QColor("#2c2c2c")
CARD_FILL = QColor("#303030")
HEADER_FILL = QColor("#424242")
OUTPUT_HEADER = QColor("#5a4a1e")
SELECTED = QColor("#5aa0ff")
ERROR = QColor("#e5484d")
TEXT = QColor("#e6e6e6")
DIM_TEXT = QColor("#a8a8a8")
STAR = QColor("#f5c542")
MARKS = {fields.ALPHA: "α", fields.GREY: "grey"}


def _badge_kind(kind: str) -> str:
    parts = kind.split("|")
    if len(parts) > 1 and all(t in TYPE_TIPS for t in parts):
        return kind
    return kind if kind in TYPE_TIPS else "unknown"


class Card(QGraphicsItem):
    """One stage. Ports are drawn by the card; `in_port`/`out_port` give their scene positions."""

    def __init__(self, view: _View, stage_id: int, number: int, title: str, detail: str,
                 inputs: list[tuple[str, str]], out_kind: str, is_output: bool, enabled: bool, tip: str):
        super().__init__()
        self.view = view
        self.stage_id = stage_id
        self.number = number
        self.title = title
        self.detail = detail
        self.inputs = inputs          # (name, declared type) per input
        self.out_kind = out_kind
        self.is_output = is_output
        self.enabled = enabled
        self.height = layout.card_height(len(inputs))
        self.pixmap: QPixmap | None = None
        self.note = ""
        self.edges: list[Edge] = []
        self._press_pos: QPointF | None = None
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setZValue(1)
        self.setToolTip(tip)
        if not enabled:
            self.setOpacity(DISABLED_OPACITY)

    # --- geometry ---

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_R - 1, -1, CARD_WIDTH + 2 * PORT_R + 2, self.height + 2)

    def in_port_local(self, k: int) -> QPointF:
        return QPointF(0, HEADER_HEIGHT + 5 + PORT_SPACING * (k + 0.5))

    def out_port_local(self) -> QPointF:
        return QPointF(CARD_WIDTH, HEADER_HEIGHT + (self.height - HEADER_HEIGHT) / 2)

    def in_port(self, k: int) -> QPointF:
        return self.mapToScene(self.in_port_local(k))

    def out_port(self) -> QPointF:
        return self.mapToScene(self.out_port_local())

    # --- state ---

    def set_thumbnail(self, image: QImage | None, note: str) -> None:
        self.pixmap = None if image is None else QPixmap.fromImage(image)
        self.note = note
        self.update()

    def set_out_kind(self, kind: str) -> None:
        self.out_kind = kind
        self.update()
        for e in self.edges:
            if e.source is self:
                e.refresh()

    # --- painting ---

    def paint(self, p: QPainter, option, widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QRectF(0, 0, CARD_WIDTH, self.height)
        path = QPainterPath()
        path.addRoundedRect(body, 6, 6)
        p.fillPath(path, CARD_FILL)
        p.save()
        p.setClipPath(path)
        p.fillRect(QRectF(0, 0, CARD_WIDTH, HEADER_HEIGHT), OUTPUT_HEADER if self.is_output else HEADER_FILL)
        p.restore()

        font = QFont(p.font())
        font.setPointSizeF(11)
        font.setBold(True)
        p.setFont(font)
        p.setPen(TEXT)
        star_w = 16 if self.is_output else 0
        text = QFontMetrics(font).elidedText(f"{self.number} · {self.title}", Qt.TextElideMode.ElideRight,
                                             int(CARD_WIDTH - 14 - star_w))
        p.drawText(QRectF(8, 0, CARD_WIDTH - 12 - star_w, HEADER_HEIGHT),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        if self.is_output:
            p.setPen(STAR)
            p.drawText(QRectF(CARD_WIDTH - 20, 0, 16, HEADER_HEIGHT), Qt.AlignmentFlag.AlignCenter, "★")

        # Thumbnail and type badge, right-aligned in the body.
        top = HEADER_HEIGHT + 5
        badge = QRectF(CARD_WIDTH - 4 - BADGE_W, top, BADGE_W, self.height - top - 5)
        thumb = QRectF(badge.left() - 4 - THUMB_W, top, THUMB_W, THUMB_H)
        p.fillRect(thumb, QColor("#262626"))
        if self.pixmap is not None and not self.pixmap.isNull():
            size = self.pixmap.size().scaled(QSize(THUMB_W, THUMB_H), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, size.width(), size.height())
            target.moveCenter(thumb.center())
            p.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))
        elif self.note:
            small = QFont(p.font())
            small.setPointSizeF(9)
            small.setBold(False)
            p.setFont(small)
            p.setPen(DIM_TEXT)
            p.drawText(thumb, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.note)
        draw_badge(p, _badge_kind(self.out_kind), badge)

        # Input names (or, without inputs, a short description) left of the thumbnail.
        small = QFont(p.font())
        small.setPointSizeF(9.5)
        small.setBold(False)
        p.setFont(small)
        fm = QFontMetrics(small)
        room = int(thumb.left() - 12 - 4)
        p.setPen(DIM_TEXT)
        if self.inputs:
            for k, (name, _) in enumerate(self.inputs):
                y = self.in_port_local(k).y()
                p.drawText(QRectF(10, y - 8, room, 16), Qt.AlignmentFlag.AlignVCenter,
                           fm.elidedText(name, Qt.TextElideMode.ElideRight, room))
        elif self.detail:
            p.drawText(QRectF(8, top, room + 2, self.height - top - 4),
                       Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.detail)

        # Ports.
        p.setPen(QPen(QColor("#151515"), 1.2))
        for k, (_, declared) in enumerate(self.inputs):
            p.setBrush(type_color(declared))
            p.drawEllipse(self.in_port_local(k), PORT_R, PORT_R)
        p.setBrush(type_color(self.out_kind))
        p.drawEllipse(self.out_port_local(), PORT_R, PORT_R)

        # Outline: selection, or an error.
        if self.isSelected() or self.note == "error":
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(SELECTED if self.isSelected() else ERROR, 2))
            p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)

    # --- interaction ---

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for e in self.edges:
                e.refresh()
        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        self._press_pos = QPointF(self.pos())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._press_pos is not None and self.pos() != self._press_pos:
            self.view.cards_moved()
        self._press_pos = None


class Edge(QGraphicsPathItem):
    """A connection from a card's output to an input of another card."""

    def __init__(self, source: Card, target: Card, k: int, how: str | None):
        super().__init__()
        self.source, self.target, self.k, self.how = source, target, k, how
        self.setZValue(0)
        self.mark = QGraphicsSimpleTextItem(MARKS.get(how, "") if how else "", self)
        font = QFont()
        font.setPointSizeF(9)
        self.mark.setFont(font)
        self.mark.setBrush(QBrush(TEXT))
        source.edges.append(self)
        target.edges.append(self)
        tips = {fields.ALPHA: "its alpha (coverage) as the scalar", fields.GREY: "the scalar as an opaque grey image"}
        if how in tips:
            self.setToolTip(f"Converted: {tips[how]}")
        elif how is None:
            self.setToolTip("This input doesn't take what the stage produces")
        self.refresh()

    def refresh(self) -> None:
        a, b = self.source.out_port(), self.target.in_port(self.k)
        dx = max(40.0, abs(b.x() - a.x()) / 2)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
        self.setPath(path)
        color = ERROR if self.how is None else type_color(self.source.out_kind)
        pen = QPen(color, 2)
        if self.how != "":
            pen.setStyle(Qt.PenStyle.DashLine)
        self.setPen(pen)
        mid = path.pointAtPercent(0.5)
        r = self.mark.boundingRect()
        self.mark.setPos(mid.x() - r.width() / 2, mid.y() - r.height() - 2)


class _Scene(QGraphicsScene):
    def mousePressEvent(self, event):
        # A press on the background pans the view and keeps the selection (the settings
        # stay on screen); only a press on a card changes it.
        if self.itemAt(event.scenePos(), self.views()[0].transform()) is None:
            event.ignore()
            return
        super().mousePressEvent(event)


class _View(QGraphicsView):
    def __init__(self, owner: NodeView):
        super().__init__()
        self.owner = owner
        self.setScene(_Scene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setAcceptDrops(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def cards_moved(self) -> None:
        self.owner.moved.emit({c.stage_id: (c.pos().x(), c.pos().y())
                               for c in self.owner.cards.values() if c.isSelected()})

    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        p.fillRect(rect, BACKGROUND)
        if self.transform().m11() < 0.4:
            return
        p.setPen(QPen(GRID_DOT, 1.5))
        left = int(rect.left()) - int(rect.left()) % GRID
        top = int(rect.top()) - int(rect.top()) % GRID
        points = [QPointF(x, y) for x in range(left, int(rect.right()) + 1, GRID)
                  for y in range(top, int(rect.bottom()) + 1, GRID)]
        p.drawPoints(points)

    def zoom_by(self, factor: float) -> None:
        current = self.transform().m11()
        factor = max(MIN_ZOOM / current, min(MAX_ZOOM / current, factor))
        self.scale(factor, factor)

    def wheelEvent(self, event):
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            self.zoom_by(1.0015 ** event.angleDelta().y())
        else:
            super().wheelEvent(event)

    def viewportEvent(self, event):
        if event.type() == event.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_by(1 + event.value())
            return True
        return super().viewportEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.owner.current_id() is not None:
            self.owner.remove_requested.emit()
        else:
            super().keyPressEvent(event)

    def mouseReleaseEvent(self, event):
        # ScrollHandDrag clears the selection after a click on the background; keep it.
        kept = self.owner.current_id()
        background = self.itemAt(event.position().toPoint()) is None
        self.scene().blockSignals(background)
        try:
            super().mouseReleaseEvent(event)
            if background and kept is not None and self.owner.current_id() is None:
                self.owner.select(kept)
        finally:
            self.scene().blockSignals(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.owner._fit_pending:
            self.owner.fit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and all(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            self.owner.file_dropped.emit(url.toLocalFile())


class NodeView(QWidget):
    """Shows the pipeline as a network. Emits requests; the main window edits the pipeline."""

    selected = Signal(object)              # stage id, or None
    add_file_requested = Signal()
    add_algorithm_requested = Signal(str)  # algorithm id
    remove_requested = Signal()
    output_requested = Signal()
    file_dropped = Signal(str)
    moved = Signal(object)                 # {stage id: (x, y)} of the cards just moved
    arrange_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cards: dict[int, Card] = {}
        self._fit_pending = False  # fit once the view has its size
        self.view = _View(self)
        self.view.scene().selectionChanged.connect(self._on_selection)

        add_file = QPushButton("+ File…")
        add_file.setToolTip("Add an image file as a stage (or drop files on the network)")
        add_file.clicked.connect(self.add_file_requested)
        self._add_alg = QToolButton()
        self._add_alg.setText("+ Algorithm")
        self._add_alg.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._add_alg.setToolTip("Add an algorithm stage, fed by the selected one")
        self._menu = QMenu(self)
        self._add_alg.setMenu(self._menu)

        def tool(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            return b

        self._output = tool("★", "Make this the output stage (O)", self.output_requested)
        self._remove = tool("🗑", "Remove the stage (Delete)", self.remove_requested)
        arrange = tool("Arrange", "Lay out all stages automatically (L)", self.arrange_requested)
        fit = tool("Fit", "Show all stages (Shift+F)", self.fit)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        for w in (add_file, self._add_alg, self._output, self._remove):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(arrange)
        bar.addWidget(fit)

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(bar)
        box.addWidget(self.view, 1)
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
        """Rebuild the cards and edges. `notes` holds short markers for stages without a
        picture ("error", "needs Run", ...). Keeps the selection unless `select` is given."""
        current = select if select is not None else self.current_id()
        scene = self.view.scene()
        was_empty = not self.cards
        scene.blockSignals(True)
        scene.clear()
        self.cards.clear()
        positions = dict(pipeline.positions)
        if any(s.id not in positions for s in pipeline.stages):
            auto = layout.arrange(pipeline.stages)
            positions = {sid: positions.get(sid, auto[sid]) for sid in auto}
        output = pipeline.output_id()
        canvas = pipeline.snapshot().canvas_file()
        canvas_id = canvas.id if canvas else None
        n_files = sum(isinstance(s, FileStage) for s in pipeline.stages)
        for n, stage in enumerate(pipeline.stages, start=1):
            if isinstance(stage, FileStage):
                title, inputs = stage.title, []
                detail = "File" if stage.slot is None else f"Slot: {stage.slot}"
                if stage.id == canvas_id and n_files > 1:
                    detail += "\nCanvas"
                tip = "\n".join(t for t in (str(stage.path) if stage.path else "", stage.hint) if t)
            else:
                alg = algorithms.get(stage.algorithm)
                title = alg.name if alg else f"⚠ {stage.name or stage.algorithm} (missing)"
                if alg is not None:
                    inputs = list(zip(alg.inputs, alg.types))
                else:
                    inputs = [(f"input {k + 1}", "any") for k in range(len(stage.inputs))]
                detail = alg.category if alg else "not loaded"
                tip = f"{alg.category} · {alg.description}" if alg else "The algorithm is not loaded"
            if not stage.enabled:
                tip = ("Disabled: passes its first input through (X enables it)"
                       if isinstance(stage, AlgoStage) else "Disabled (X enables it)") + f"\n{tip}"
            card = Card(self.view, stage.id, n, title, detail, inputs, pipeline.produces(stage.id, algorithms),
                        stage.id == output, stage.enabled, tip)
            card.setPos(*positions[stage.id])
            card.set_thumbnail(thumbs.get(stage.id), notes.get(stage.id, ""))
            scene.addItem(card)
            self.cards[stage.id] = card
        for stage in pipeline.stages:
            if not isinstance(stage, AlgoStage):
                continue
            alg = algorithms.get(stage.algorithm)
            for k, src in enumerate(stage.inputs):
                if src is None or src not in self.cards:
                    continue
                declared = alg.types[k] if alg is not None and k < len(alg.types) else "any"
                how = pipeline.connection(declared, src, algorithms)
                scene.addItem(Edge(self.cards[src], self.cards[stage.id], k, how))
        if current in self.cards:
            self.cards[current].setSelected(True)
        scene.blockSignals(False)
        self._grow_scene()
        self._update_buttons()
        if was_empty and self.cards:
            self.fit()

    def set_thumbnails(self, thumbs: dict[int, QImage], notes: dict[int, str]) -> None:
        for sid, card in self.cards.items():
            card.set_thumbnail(thumbs.get(sid), notes.get(sid, ""))

    def set_types(self, types: dict[int, str]) -> None:
        """Actual output types of evaluated stages (refresh shows the declared ones)."""
        for sid, kind in types.items():
            if sid in self.cards:
                self.cards[sid].set_out_kind(kind)

    def current_id(self) -> int | None:
        chosen = [c for c in self.cards.values() if c.isSelected()]
        return chosen[0].stage_id if chosen else None

    def select(self, stage_id: int | None) -> None:
        scene = self.view.scene()
        scene.clearSelection()
        if stage_id in self.cards:
            self.cards[stage_id].setSelected(True)

    def clear(self) -> None:
        """Forget the cards (before showing another pipeline, whose ids may repeat)."""
        self.view.scene().clear()
        self.cards.clear()

    def fit(self) -> None:
        """Show every card, at most at 100 % (once the view is on screen)."""
        if not self.cards:
            return
        self._fit_pending = not self.view.isVisible() or self.view.viewport().height() < 50
        if self._fit_pending:
            return
        rect = self.view.scene().itemsBoundingRect().adjusted(-40, -40, 40, 40)
        self.view.resetTransform()
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        if self.view.transform().m11() > 1.0:
            self.view.resetTransform()
            self.view.centerOn(rect.center())

    def _grow_scene(self) -> None:
        """A scene rect with room around the cards, so they can be dragged anywhere near."""
        rect = self.view.scene().itemsBoundingRect()
        self.view.setSceneRect(rect.adjusted(-2000, -2000, 2000, 2000))

    def _update_buttons(self) -> None:
        has = self.current_id() is not None
        self._remove.setEnabled(has)
        self._output.setEnabled(has)

    # --- events ---

    def _on_selection(self) -> None:
        self._update_buttons()
        self.selected.emit(self.current_id())
