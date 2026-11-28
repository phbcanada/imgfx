"""The network view: stages as cards on a canvas, flowing left to right.

Each card has its inputs on the left (one port per input, coloured by the type it
takes), its output on the right (coloured by what it produces), a thumbnail and its
output-type badge. Edges run from an output to the inputs it feeds; an edge through a
conversion (an rgba image as a scalar, a scalar as grey) is dashed and marked.

Like the stage list before it, the view only emits requests; the main window edits the
pipeline and calls `refresh`. Card positions come from `Pipeline.positions` (stages
without one are laid out automatically for display), and moving a card emits `moved`.

Editing: drag from an output to an input (or from an empty input to an output) to
connect; while dragging, inputs that take the type as it is are ringed, those that
take it through a conversion get a dashed ring, and the rest (wrong type, or a cycle)
are dimmed. Dragging a connected input's end re-routes that edge, or disconnects it
when dropped on empty canvas. Dropping a new edge on empty canvas offers the
algorithms that can take it. Right-click (or Tab) on the canvas adds a stage there;
right-click on a card offers its commands.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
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
# Zoom never goes above 100 % (cards are drawn for it), nor below the size that fits every
# card (Fit), which is itself never below MIN_ZOOM.
MIN_ZOOM, MAX_ZOOM = 0.15, 1.0
FIT_MARGIN = 40
ZOOM_STEP = 1.25  # the zoom buttons and keys
SNAP = 12  # how near a port (in view pixels) a press or a drop must be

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
        self.is_file = False          # a file stage (offers Use as Canvas)
        self.hints: dict[int, str] = {}   # while dragging an edge: "fit", "convert" or "no" per input
        self.out_hint: str | None = None  # the same for the output, when dragging from an input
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
        return QRectF(-PORT_R - 6, -1, CARD_WIDTH + 2 * PORT_R + 12, self.height + 2)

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
                p.drawText(QRectF(14, y - 8, room - 4, 16), Qt.AlignmentFlag.AlignVCenter,
                           fm.elidedText(name, Qt.TextElideMode.ElideRight, room - 4))
        elif self.detail:
            p.drawText(QRectF(8, top, room + 2, self.height - top - 4),
                       Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.detail)

        # Ports.
        for k, (_, declared) in enumerate(self.inputs):
            self._port(p, self.in_port_local(k), type_color(declared), self.hints.get(k))
        self._port(p, self.out_port_local(), type_color(self.out_kind), self.out_hint)

        # Outline: selection, or an error.
        if self.isSelected() or self.note == "error":
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(SELECTED if self.isSelected() else ERROR, 2))
            p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)

    @staticmethod
    def _port(p: QPainter, c: QPointF, color: QColor, hint: str | None) -> None:
        p.save()
        if hint == "no":
            p.setOpacity(0.25)
        r = PORT_R + (1.5 if hint in ("fit", "convert") else 0)
        p.setPen(QPen(QColor("#151515"), 1.2))
        p.setBrush(color)
        p.drawEllipse(c, r, r)
        if hint in ("fit", "convert"):
            pen = QPen(QColor("white"), 1.5)
            if hint == "convert":
                pen.setStyle(Qt.PenStyle.DotLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r + 3, r + 3)
        p.restore()

    def set_hints(self, hints: dict[int, str], out_hint: str | None) -> None:
        self.hints, self.out_hint = hints, out_hint
        self.update()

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
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._drag: dict | None = None  # an edge being dragged (see _start_drag)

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

    def zoom(self) -> float:
        return self.transform().m11()

    def cards_rect(self) -> QRectF:
        rect = QRectF()
        for card in self.owner.cards.values():
            rect = rect.united(card.sceneBoundingRect())
        return rect.adjusted(-FIT_MARGIN, -FIT_MARGIN, FIT_MARGIN, FIT_MARGIN)

    def fit_zoom(self) -> float:
        """The zoom that shows every card, within MIN_ZOOM to MAX_ZOOM: the lowest zoom."""
        rect, port = self.cards_rect(), self.viewport().rect()
        if not self.owner.cards or rect.width() <= 0 or rect.height() <= 0:
            return MAX_ZOOM
        z = min(port.width() / rect.width(), port.height() / rect.height())
        return min(MAX_ZOOM, max(MIN_ZOOM, z))

    def zoom_by(self, factor: float, centred: bool = False, at: QPointF | None = None) -> None:
        """Zoom around the mouse (wheel, pinch), the view's centre (buttons, keys) or the
        view point `at` (a double-click), kept between the fit zoom and MAX_ZOOM."""
        current = self.zoom()
        factor = max(self.fit_zoom() / current, min(MAX_ZOOM / current, factor))
        if abs(factor - 1) < 1e-6:
            return
        if at is not None:
            before = self.mapToScene(at.toPoint())
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
            self.scale(factor, factor)
            centre = self.mapToScene(self.viewport().rect().center())
            self.centerOn(centre + before - self.mapToScene(at.toPoint()))
        else:
            if centred:
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            self.scale(factor, factor)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.owner._show_zoom()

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
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(ZOOM_STEP, centred=True)
        elif event.key() == Qt.Key.Key_Minus:
            self.zoom_by(1 / ZOOM_STEP, centred=True)
        elif event.key() == Qt.Key.Key_0:
            self.zoom_by(MAX_ZOOM / self.zoom(), centred=True)
        elif event.key() == Qt.Key.Key_Tab and not event.modifiers():
            pos = self.mapFromGlobal(self.cursor().pos())
            if not self.viewport().rect().contains(pos):
                pos = self.viewport().rect().center()
            self.owner.show_add_menu(pos, None)
        else:
            super().keyPressEvent(event)

    def focusNextPrevChild(self, forward: bool) -> bool:
        return False  # Tab opens the add menu instead of moving the focus

    # --- ports and edges ---

    def port_at(self, vpos) -> tuple[Card, str, int] | None:
        """The port nearest a view position, within SNAP pixels: (card, "in", k) or (card, "out", -1)."""
        best, best_d = None, float(SNAP)
        point = QPointF(vpos)
        for card in self.owner.cards.values():
            ports = [("out", -1, card.out_port())] + [("in", k, card.in_port(k)) for k in range(len(card.inputs))]
            for side, k, sp in ports:
                d = (QPointF(self.mapFromScene(sp)) - point).manhattanLength()
                if d < best_d:
                    best, best_d = (card, side, k), d
        return best

    def _start_drag(self, hit: tuple[Card, str, int]) -> None:
        card, side, k = hit
        line = QGraphicsPathItem()
        line.setZValue(2)
        self.scene().addItem(line)
        drag = {"source": None, "target": None, "rerouted": None, "edge": None, "line": line}
        if side == "out":
            drag["source"] = card
        else:
            edge = next((e for e in card.edges if e.target is card and e.k == k), None)
            if edge is not None:  # pick up the edge's end: re-route or disconnect it
                edge.setVisible(False)
                drag.update(source=edge.source, rerouted=(card, k), edge=edge)
            else:
                drag["target"] = (card, k)
        self._drag = drag
        owner = self.owner
        for c in owner.cards.values():
            if drag["source"] is not None:
                src = drag["source"].stage_id
                c.set_hints({j: owner.link_status(src, c.stage_id, j) for j in range(len(c.inputs))}, None)
            else:
                tc, tk = drag["target"]
                c.set_hints({}, owner.link_status(c.stage_id, tc.stage_id, tk))
        self._draw_drag(self.mapToScene(self.mapFromGlobal(self.cursor().pos())))

    def _draw_drag(self, end: QPointF) -> None:
        d = self._drag
        if d["source"] is not None:
            a, b = d["source"].out_port(), end
            color = type_color(d["source"].out_kind)
        else:
            tc, tk = d["target"]
            a, b = end, tc.in_port(tk)
            color = type_color(tc.inputs[tk][1])
        dx = max(40.0, abs(b.x() - a.x()) / 2)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
        d["line"].setPath(path)
        d["line"].setPen(QPen(color, 2))

    def _valid(self, hit: tuple[Card, str, int] | None) -> bool:
        if hit is None or self._drag is None:
            return False
        card, side, k = hit
        if self._drag["source"] is not None:
            return side == "in" and card.hints.get(k) in ("fit", "convert")
        return side == "out" and card.out_hint in ("fit", "convert")

    def _finish_drag(self, vpos) -> None:
        d, self._drag = self._drag, None
        hit = self.port_at(vpos)
        valid = self._valid_for(d, hit)
        self.scene().removeItem(d["line"])
        for c in self.owner.cards.values():
            c.set_hints({}, None)
        if d["edge"] is not None:
            d["edge"].setVisible(True)
        changes: list[tuple[int, int, int | None]] = []
        if d["source"] is not None:
            src = d["source"].stage_id
            if valid:
                card, _, k = hit
                if d["rerouted"] is not None and (d["rerouted"][0] is card and d["rerouted"][1] == k):
                    return  # dropped back where it was
                if d["rerouted"] is not None:
                    changes.append((d["rerouted"][0].stage_id, d["rerouted"][1], None))
                changes.append((card.stage_id, k, src))
            elif hit is None and d["rerouted"] is not None:
                changes.append((d["rerouted"][0].stage_id, d["rerouted"][1], None))
            elif hit is None:
                self.owner.show_add_menu(QPoint(int(vpos.x()), int(vpos.y())), src)
        elif valid:
            tc, tk = d["target"]
            changes.append((tc.stage_id, tk, hit[0].stage_id))
        if changes:
            self.owner.connect_requested.emit(changes)

    def _valid_for(self, d: dict, hit) -> bool:
        saved, self._drag = self._drag, d
        try:
            return self._valid(hit)
        finally:
            self._drag = saved

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self.port_at(event.position())
            if hit is not None:
                self._start_drag(hit)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        """On the background: zoom to 100 % around the click, or back to Fit from there."""
        if event.button() == Qt.MouseButton.LeftButton and self.itemAt(event.position().toPoint()) is None:
            if self.zoom() < MAX_ZOOM - 1e-3:
                self.zoom_by(MAX_ZOOM / self.zoom(), at=event.position())
            else:
                self.owner.fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            hit = self.port_at(event.position())
            if self._valid(hit):  # snap to the port under the cursor
                card, side, k = hit
                end = card.out_port() if side == "out" else card.in_port(k)
            else:
                end = self.mapToScene(event.position().toPoint())
            self._draw_drag(end)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def contextMenuEvent(self, event):
        item = self.itemAt(event.pos())
        while item is not None and not isinstance(item, Card):
            item = item.parentItem()
        if isinstance(item, Card):
            self.owner.select(item.stage_id)
            self.owner.card_menu(item).exec(event.globalPos())
        else:
            self.owner.show_add_menu(event.pos(), None)

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._finish_drag(event.position())
            event.accept()
            return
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
        at = self.mapToScene(event.position().toPoint())
        for n, url in enumerate(event.mimeData().urls()):
            self.owner.file_dropped.emit(url.toLocalFile(), (at.x(), at.y() + n * 110))


class NodeView(QWidget):
    """Shows the pipeline as a network. Emits requests; the main window edits the pipeline."""

    selected = Signal(object)              # stage id, or None
    add_file_requested = Signal()
    add_algorithm_requested = Signal(str)  # algorithm id
    remove_requested = Signal()
    output_requested = Signal()
    file_dropped = Signal(str, object)     # path, scene position (x, y) or None
    moved = Signal(object)                 # {stage id: (x, y)} of the cards just moved
    arrange_requested = Signal()
    connect_requested = Signal(object)     # [(stage id, input index, source id or None), ...]
    add_algorithm_at = Signal(str, object, object)  # algorithm id, source stage id or None, (x, y)
    enable_requested = Signal()            # toggle the selected stage
    canvas_requested = Signal(int)         # use this file stage as the canvas

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cards: dict[int, Card] = {}
        self._results: list[Algorithm | LoadError] = []
        self._pipeline: Pipeline | None = None
        self._algorithms: dict[str, Algorithm] = {}
        self._n_files = 0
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
        zoom_out = tool("−", "Zoom out (−; or pinch, or Ctrl/⌘-scroll)",
                        lambda: self.view.zoom_by(1 / ZOOM_STEP, centred=True))
        zoom_in = tool("+", "Zoom in, up to 100 % (+)", lambda: self.view.zoom_by(ZOOM_STEP, centred=True))
        self._zoom_label = tool("100 %", "Zoom to 100 % (0)",
                                lambda: self.view.zoom_by(MAX_ZOOM / self.view.zoom(), centred=True))
        self._zoom_label.setMinimumWidth(48)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        for w in (add_file, self._add_alg, self._output, self._remove):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(arrange)
        bar.addWidget(fit)
        bar.addSpacing(8)
        for w in (zoom_out, self._zoom_label, zoom_in):
            bar.addWidget(w)

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(bar)
        box.addWidget(self.view, 1)
        self._update_buttons()

    # --- contents ---

    def set_algorithms(self, results: list[Algorithm | LoadError]) -> None:
        """Fill the add menu, grouped by CATEGORY (broken files listed, disabled)."""
        self._results = list(results)
        self._menu.clear()
        self.fill_algorithm_menu(self._menu, lambda i: self.add_algorithm_requested.emit(i))

    def fill_algorithm_menu(self, menu: QMenu, chosen: Callable[[str], None],
                            accepts: Callable[[Algorithm], bool] | None = None) -> None:
        """Algorithms by CATEGORY; with `accepts`, only those it accepts (and no broken files)."""
        groups: dict[str, list[Algorithm]] = {}
        for r in self._results:
            if isinstance(r, Algorithm) and (accepts is None or accepts(r)):
                groups.setdefault(r.category, []).append(r)
        for category in sorted(groups, key=lambda c: (c == "Finishing", c == "Other", c.lower())):
            sub = menu.addMenu(category)
            for alg in sorted(groups[category], key=lambda a: a.name.lower()):
                act = QAction(alg.name, menu)
                act.setToolTip(alg.description)
                act.triggered.connect(lambda _=False, i=alg.id: chosen(i))
                sub.addAction(act)
            sub.setToolTipsVisible(True)
        broken = [r for r in self._results if isinstance(r, LoadError)]
        if broken and accepts is None:
            menu.addSeparator()
            for r in broken:
                act = QAction(f"⚠ {r.path.name} (failed to load)", menu)
                act.setEnabled(False)
                act.setToolTip(r.message)
                menu.addAction(act)
        menu.setToolTipsVisible(True)

    def add_menu(self, scene_pos: QPointF, source: int | None) -> QMenu:
        """The menu for adding a stage at `scene_pos`: fed by `source` (only algorithms
        with an input that takes it), or wired automatically (and + File…)."""
        menu = QMenu(self)
        at = (scene_pos.x(), scene_pos.y() - HEADER_HEIGHT - 5 - PORT_SPACING / 2)
        accepts = None
        if source is not None and self._pipeline is not None:
            p, algs = self._pipeline, self._algorithms
            accepts = lambda alg: any(p.connection(t, source, algs) is not None for t in alg.types)  # noqa: E731
        else:
            menu.addAction("+ File…", self.add_file_requested.emit)
            menu.addSeparator()
        self.fill_algorithm_menu(menu, lambda i: self.add_algorithm_at.emit(i, source, at), accepts)
        return menu

    def show_add_menu(self, view_pos: QPoint, source: int | None) -> None:
        menu = self.add_menu(self.view.mapToScene(view_pos), source)
        menu.exec(self.view.viewport().mapToGlobal(view_pos))

    def card_menu(self, card: Card) -> QMenu:
        menu = QMenu(self)
        menu.addAction("Make Output Stage", self.output_requested.emit).setEnabled(not card.is_output)
        menu.addAction("Enable Stage" if not card.enabled else "Disable Stage", self.enable_requested.emit)
        if card.is_file and self._n_files > 1:
            menu.addAction("Use as Canvas", lambda: self.canvas_requested.emit(card.stage_id))
        menu.addSeparator()
        menu.addAction("Remove Stage", self.remove_requested.emit)
        return menu

    def link_status(self, source: int, target: int, k: int) -> str:
        """Whether `source` can feed input `k` of `target`: "fit" as it is, "convert"
        through a conversion, "no" (wrong type, or it would make a cycle)."""
        p = self._pipeline
        if p is None or source == target or not p.can_connect(target, source):
            return "no"
        stage = p.stage(target)
        if not isinstance(stage, AlgoStage):
            return "no"
        alg = self._algorithms.get(stage.algorithm)
        declared = alg.types[k] if alg is not None and k < len(alg.types) else "any"
        how = p.connection(declared, source, self._algorithms)
        return "no" if how is None else "fit" if how == "" else "convert"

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
        self._pipeline, self._algorithms = pipeline, algorithms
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
        n_files = self._n_files = sum(isinstance(s, FileStage) for s in pipeline.stages)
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
            card.is_file = isinstance(stage, FileStage)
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
        z = self.view.fit_zoom()
        self.view.resetTransform()
        self.view.scale(z, z)
        self.view.centerOn(self.view.cards_rect().center())
        self._show_zoom()

    def _show_zoom(self) -> None:
        self._zoom_label.setText(f"{self.view.zoom() * 100:.0f} %")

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
