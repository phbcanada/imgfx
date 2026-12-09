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

import shiboken6
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QAction, QBrush, QKeySequence, QColor, QFont, QFontDatabase, QFontMetrics, QImage, QPainter, QPainterPath, QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout,
    QFrame, QLabel, QMenu, QPlainTextEdit, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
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
HOME_MARGIN = 40  # around the cards when scrolling to them (Home); the view is never zoomed
SNAP = 12  # how near a port (in view pixels) a press or a drop must be

BACKGROUND = QColor("#1c1c1c")
GRID_DOT = QColor("#2c2c2c")
CARD_FILL = QColor("#303030")
UNKNOWN_MARK = QColor("#555555")  # the "?" on a card that has not been evaluated
HEADER_FILL = QColor("#424242")
OUTPUT_HEADER = QColor("#5a4a1e")
SELECTED = QColor("#5aa0ff")
ERROR = QColor("#e5484d")
TEXT = QColor("#e6e6e6")
DIM_TEXT = QColor("#a8a8a8")
STAR = QColor("#f5c542")
POWER_ON = QColor("#7ccf6e")   # the enable/disable button of an enabled stage
POWER_OFF = QColor("#8a8a8a")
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
        # The output stage can't be disabled from its card, so it has no button.
        self.power = None if is_output else _PowerButton(self)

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
        star_w = 16 if self.is_output else 18 if self.power is not None else 0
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
        else:  # not evaluated: the output stage doesn't use it (or it hasn't run yet)
            big = QFont(p.font())
            big.setPointSizeF(30)
            big.setBold(True)
            p.setFont(big)
            p.setPen(UNKNOWN_MARK)
            p.drawText(thumb, Qt.AlignmentFlag.AlignCenter, "?")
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
        _shift_toggles(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.view.owner._primary = self.stage_id
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        _shift_toggles(event)
        super().mouseReleaseEvent(event)
        if self._press_pos is not None and self.pos() != self._press_pos:
            self.view.cards_moved()
        self._press_pos = None


class _PowerButton(QGraphicsItem):
    """A power symbol at the right of a card's header: click to disable the stage or
    enable it again. Drawn at full opacity on faded (disabled) cards, so it stays easy
    to find; it acts on its own card only, whatever is selected."""

    SIZE = 16.0

    def __init__(self, card: Card):
        super().__init__(card)
        self.card = card
        self._hover = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresParentOpacity)
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setPos(CARD_WIDTH - 5 - self.SIZE, (HEADER_HEIGHT - self.SIZE) / 2)
        self.setToolTip("Disable the stage (X)" if card.enabled else "Enable the stage (X)")

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, self.SIZE, self.SIZE)

    def paint(self, p: QPainter, option, widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.boundingRect()
        if self._hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 40))
            p.drawRoundedRect(r, 3, 3)
        color = POWER_ON if self.card.enabled else POWER_OFF
        if self._hover:
            color = color.lighter(130)
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        ring = r.adjusted(3.5, 3.5, -3.5, -3.5)
        p.drawArc(ring, 120 * 16, 300 * 16)  # open at the top
        c = r.center()
        p.drawLine(QPointF(c.x(), r.top() + 2.5), QPointF(c.x(), c.y()))

    def hoverEnterEvent(self, event):
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, event):
        self._hover = False
        self.update()

    def mousePressEvent(self, event):
        event.accept()  # not a press on the card: no selection, no drag

    def mouseReleaseEvent(self, event):
        if self.boundingRect().contains(event.pos()):
            self.card.view.owner.toggle_requested.emit(self.card.stage_id)


def _shift_toggles(event) -> None:
    """Shift-click adds a card to the selection or takes it out, like Cmd-click (which Qt
    handles as Control)."""
    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
        event.setModifiers(event.modifiers() | Qt.KeyboardModifier.ControlModifier)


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
        p.setPen(QPen(GRID_DOT, 1.5))
        left = int(rect.left()) - int(rect.left()) % GRID
        top = int(rect.top()) - int(rect.top()) % GRID
        points = [QPointF(x, y) for x in range(left, int(rect.right()) + 1, GRID)
                  for y in range(top, int(rect.bottom()) + 1, GRID)]
        p.drawPoints(points)

    def cards_rect(self) -> QRectF:
        rect = QRectF()
        for card in self.owner.cards.values():
            rect = rect.united(card.sceneBoundingRect())
        return rect.adjusted(-HOME_MARGIN, -HOME_MARGIN, HOME_MARGIN, HOME_MARGIN)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.owner.current_id() is not None:
            self.owner.remove_requested.emit()
        elif event.matches(QKeySequence.StandardKey.SelectAll):
            self.owner.select_many([c.stage_id for c in self.owner.cards.values()])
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
            if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                    and self.itemAt(event.position().toPoint()) is None):
                # A selection box; with Cmd too it adds to the selection (Qt: Control).
                self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
                self.setRubberBandSelectionMode(Qt.ItemSelectionMode.IntersectsItemShape)
        super().mousePressEvent(event)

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
            if item.isSelected():
                self.owner._primary = item.stage_id
                self.owner._on_selection()
            else:
                self.owner.select(item.stage_id)
            self.owner.card_menu(item).exec(event.globalPos())
        else:
            self.owner.show_add_menu(event.pos(), None)

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._finish_drag(event.position())
            event.accept()
            return
        if self.dragMode() == QGraphicsView.DragMode.RubberBandDrag:
            super().mouseReleaseEvent(event)
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            return
        # ScrollHandDrag clears the selection after a click on the background; keep it.
        kept, primary = self.owner.selected_ids(), self.owner.current_id()
        background = self.itemAt(event.position().toPoint()) is None
        self.scene().blockSignals(background)
        try:
            super().mouseReleaseEvent(event)
            if background and kept and not self.owner.selected_ids():
                self.owner.select_many(kept, primary)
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
        merge = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        for n, url in enumerate(event.mimeData().urls()):
            path = url.toLocalFile()
            if merge and path.lower().endswith((".imgfx", ".json")):
                self.owner.import_requested.emit(path)  # ⌥-drop: import, not open
            else:
                self.owner.file_dropped.emit(path, (at.x(), at.y() + n * 110))


class _ElidedLabel(QLabel):
    """A one-line label that shortens its text with … to fit, and emits clicked."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_full_text(self, text: str) -> None:
        self._full = text
        self._elide()

    def is_elided(self) -> bool:
        return self.text() != " ".join(self._full.split())

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        else:
            super().mousePressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        m = self.contentsMargins()
        width = self.width() - m.left() - m.right()
        one_line = " ".join(self._full.split())
        self.setText(self.fontMetrics().elidedText(one_line, Qt.TextElideMode.ElideRight, max(width, 0)))

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        m = self.contentsMargins()
        return QSize(self.fontMetrics().horizontalAdvance(" ".join(self._full.split())) + m.left() + m.right() + 2,
                     hint.height())

    def minimumSizeHint(self) -> QSize:
        return QSize(40, super().minimumSizeHint().height())


class _MessageDetails(QFrame):
    """The whole message and its traceback, in a popup under the bar's message; it
    closes when clicked away from (or Esc). The text can be selected and copied."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.addWidget(self._text)

    def show_text(self, text: str, under: QWidget) -> None:
        self._text.setPlainText(text)
        width = 760
        lines = text.count("\n") + 2
        height = min(420, max(80, lines * self._text.fontMetrics().lineSpacing() + 24))
        self.resize(width, height)
        at = under.mapToGlobal(QPoint(0, under.height() + 2))
        screen = under.screen().availableGeometry()
        at.setX(max(screen.left(), min(at.x(), screen.right() - width)))
        self.move(at)
        self.show()
        self._text.setFocus()


class _MessageArea(QWidget):
    """The bar's left half: the current error or note, right-aligned beside + File…,
    with a Run It button when the note is a slow stage waiting to be run. Clicking the
    message selects its stage and, when there's more than fits, shows all of it."""

    run_requested = Signal(int)
    stage_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stage: int | None = None
        self._run_stage = False
        self._details = ""
        self._label = _ElidedLabel()
        self._label.setStyleSheet("color: #c0392b; background: #fbeaea; padding: 2px 6px; border-radius: 4px;")
        self._label.clicked.connect(self._on_clicked)
        self._popup: _MessageDetails | None = None
        self._run = QPushButton("Run It")
        self._run.setToolTip("Run the slow stage now")
        self._run.clicked.connect(self._on_run)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 8, 0)
        row.addStretch(1)
        row.addWidget(self._label)
        row.addWidget(self._run)
        self.clear()

    def show_message(self, text: str, stage: int | None, details: str, run: bool) -> None:
        self._stage, self._details, self._run_stage = stage, details, run
        self._label.set_full_text(text)
        self._label.updateGeometry()
        self._label.show()
        self._run.setVisible(run and stage is not None)
        tips = []
        if stage is not None:
            tips.append("Click to select the stage")
        if details:
            tips.append("see the whole message and traceback" if tips else "Click to see the whole message")
        self._label.setToolTip(" and ".join(tips) + "." if tips else text)

    def clear(self) -> None:
        self._stage = None
        self._details = ""
        self._label.hide()
        self._run.hide()

    def _on_clicked(self) -> None:
        if self._stage is not None:
            self.stage_clicked.emit(self._stage)
        if self._details or self._label.is_elided():
            if self._popup is None:
                self._popup = _MessageDetails(self)
            text = self._label._full
            if self._details and self._details.strip() != text.strip():
                text += "\n\n" + self._details.rstrip()
            self._popup.show_text(text, self._label)

    def _on_run(self) -> None:
        if self._stage is not None:
            self.run_requested.emit(self._stage)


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
    toggle_requested = Signal(int)         # toggle this stage (its card's power button)
    duplicate_requested = Signal()         # copy the selected stages
    canvas_requested = Signal(int)         # use this file stage as the canvas
    import_requested = Signal(str)         # a network file dropped with ⌥: add its stages
    run_requested = Signal(int)            # run this slow stage (the message's Run It)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cards: dict[int, Card] = {}
        self._primary: int | None = None  # the card clicked last: the settings show it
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
        # One drop-down per CATEGORY, centred on the bar (filled by set_algorithms).
        self._categories = QWidget()
        self._category_bar = QHBoxLayout(self._categories)
        self._category_bar.setContentsMargins(0, 0, 0, 0)
        self._category_bar.setSpacing(2)
        self._category_buttons: list[QToolButton] = []

        def tool(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            return b

        self._output = tool("★", "Make this the output stage (O)", self.output_requested)
        self._remove = tool("🗑", "Remove the stage (Delete)", self.remove_requested)
        arrange = tool("Arrange", "Lay out all stages automatically (L)", self.arrange_requested)
        fit = tool("Home", "Scroll to the stages: centred if they all fit, else from the first ones (Shift+F)",
                   self.fit)
        # The bar: the message area (left half), then + File…, the category menus, ★ and
        # 🗑, then Render… (set_render_bar) midway to Arrange and Home (right half). The
        # two halves are equally wide whatever they hold, so the middle stays centred.
        centre = QWidget()
        row = QHBoxLayout(centre)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(add_file)
        row.addWidget(self._categories)
        row.addWidget(self._output)
        row.addWidget(self._remove)
        self._message = _MessageArea()
        self._message.run_requested.connect(self.run_requested)
        self._message.stage_clicked.connect(self._on_message_clicked)
        self._right = QWidget()
        self._right_row = row = QHBoxLayout(self._right)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addStretch(1)
        row.addWidget(arrange)
        row.addWidget(fit)
        for half in (self._message, self._right):
            half.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self._message, 1)
        bar.addWidget(centre)
        bar.addWidget(self._right, 1)

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(bar)
        box.addWidget(self.view, 1)
        self._update_buttons()

    def set_render_bar(self, widget: QWidget) -> None:
        """Put the Render… button midway between 🗑 and Arrange."""
        self._right_row.insertWidget(1, widget)  # between the two stretches

    def show_message(self, text: str, stage: int | None = None, details: str = "", run: bool = False) -> None:
        """An error or note at the left of the bar, about `stage` (clicking it selects the
        stage and shows the whole text with `details`); with `run`, a Run It button beside
        it that emits run_requested(stage)."""
        self._message.show_message(text, stage, details, run)

    def clear_message(self) -> None:
        self._message.clear()

    def _on_message_clicked(self, stage_id: int) -> None:
        if stage_id in self.cards:
            if self.current_id() != stage_id or len(self.selected_ids()) > 1:
                self.select(stage_id)
            self.show_stages([stage_id])

    # --- contents ---

    def set_algorithms(self, results: list[Algorithm | LoadError]) -> None:
        """One drop-down per CATEGORY on the bar (broken files under a ⚠ one, disabled)."""
        self._results = list(results)
        # Destroy the old buttons (and their menus) now, on this thread. Left to
        # deleteLater or to Python, their wrappers (in reference cycles through the
        # actions' lambdas) could be collected on a worker thread, and PySide's deferred
        # deletion then segfaulted the main thread.
        for b in self._category_buttons:
            self._category_bar.removeWidget(b)
            shiboken6.delete(b)
        self._category_buttons = []
        chosen = lambda i: self.add_algorithm_requested.emit(i)  # noqa: E731
        groups = self._grouped()
        broken = [r for r in self._results if isinstance(r, LoadError)]
        for title, algs in groups + ([("⚠", None)] if broken else []):
            b = QToolButton()
            b.setText(f"{title} ▾")
            b.setProperty("category", title)
            b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            b.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0; }")
            menu = QMenu(b)
            if algs is None:
                b.setToolTip("Algorithm files that failed to load")
                self._add_broken(menu)
            else:
                b.setToolTip(f"Add a {title} stage, fed by the selected one")
                self._category_menu(algs, chosen, menu)
            b.setMenu(menu)
            self._category_bar.addWidget(b)
            self._category_buttons.append(b)

    def _grouped(self, accepts: Callable[[Algorithm], bool] | None = None) -> list[tuple[str, list[Algorithm]]]:
        """Algorithms by CATEGORY, in menu order; with `accepts`, only those it accepts."""
        groups: dict[str, list[Algorithm]] = {}
        for r in self._results:
            if isinstance(r, Algorithm) and (accepts is None or accepts(r)):
                groups.setdefault(r.category, []).append(r)
        order = sorted(groups, key=lambda c: (c == "Finishing", c == "Other", c.lower()))
        return [(c, sorted(groups[c], key=lambda a: a.name.lower())) for c in order]

    def _category_menu(self, algs: list[Algorithm], chosen: Callable[[str], None], menu: QMenu) -> None:
        for alg in algs:
            act = QAction(alg.name, menu)
            act.setToolTip(alg.description)
            act.triggered.connect(lambda _=False, i=alg.id: chosen(i))
            menu.addAction(act)
        menu.setToolTipsVisible(True)

    def _add_broken(self, menu: QMenu) -> None:
        """List the algorithm files that failed to load, disabled."""
        for r in self._results:
            if isinstance(r, LoadError):
                act = QAction(f"⚠ {r.path.name} (failed to load)", menu)
                act.setEnabled(False)
                act.setToolTip(r.message)
                menu.addAction(act)
        menu.setToolTipsVisible(True)

    def fill_algorithm_menu(self, menu: QMenu, chosen: Callable[[str], None],
                            accepts: Callable[[Algorithm], bool] | None = None) -> None:
        """Algorithms by CATEGORY as submenus of `menu` (the canvas's add menu); with
        `accepts`, only those it accepts (and no broken files)."""
        for category, algs in self._grouped(accepts):
            self._category_menu(algs, chosen, menu.addMenu(category))
        if accepts is None and any(isinstance(r, LoadError) for r in self._results):
            menu.addSeparator()
            self._add_broken(menu)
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
        n = len(self.selected_ids())
        stages = f"{n} Stages" if n > 1 else "Stage"
        menu.addAction(f"Enable {stages}" if not card.enabled else f"Disable {stages}", self.enable_requested.emit)
        if card.is_file and self._n_files > 1:
            menu.addAction("Use as Canvas", lambda: self.canvas_requested.emit(card.stage_id))
        menu.addAction(f"Duplicate {stages}", self.duplicate_requested.emit)
        menu.addSeparator()
        menu.addAction(f"Remove {stages}", self.remove_requested.emit)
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
        chosen = [select] if select is not None else self.selected_ids()
        if select is not None:
            self._primary = select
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
        for sid in chosen:
            if sid in self.cards:
                self.cards[sid].setSelected(True)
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
        """The stage the settings show: the selected card clicked last, else the first
        selected one."""
        chosen = self.selected_ids()
        if self._primary in chosen:
            return self._primary
        return chosen[0] if chosen else None

    def selected_ids(self) -> list[int]:
        """Every selected stage, in list order."""
        return [sid for sid, c in self.cards.items() if shiboken6.isValid(c) and c.isSelected()]

    def select(self, stage_id: int | None) -> None:
        self.select_many([] if stage_id is None else [stage_id])

    def select_many(self, ids, primary: int | None = None) -> None:
        """Select these stages only; `primary` (default: the first) is the one shown."""
        ids = [sid for sid in ids if sid in self.cards]
        scene = self.view.scene()
        self._primary = primary if primary in ids else (ids[0] if ids else None)
        scene.blockSignals(True)
        scene.clearSelection()
        for sid in ids:
            self.cards[sid].setSelected(True)
        scene.blockSignals(False)
        self._on_selection()

    def show_stages(self, ids) -> None:
        """Scroll so these cards are in view (their top-left ones, if they don't all fit)."""
        rect = QRectF()
        for sid in ids:
            if sid in self.cards:
                rect = rect.united(self.cards[sid].sceneBoundingRect())
        if rect.isNull():
            return
        port = self.view.viewport().rect()
        x = rect.center().x() if rect.width() <= port.width() else rect.left() + port.width() / 2 - HOME_MARGIN
        y = rect.center().y() if rect.height() <= port.height() else rect.top() + port.height() / 2 - HOME_MARGIN
        self.view.centerOn(x, y)

    def clear(self) -> None:
        """Forget the cards (before showing another pipeline, whose ids may repeat)."""
        self.cards.clear()
        scene = self.view.scene()
        scene.blockSignals(True)
        scene.clear()
        scene.blockSignals(False)
        self._on_selection()

    def fit(self) -> None:
        """Scroll to the cards: centred if they fit in the view, else showing the top-left
        ones (once the view is on screen)."""
        if not self.cards:
            return
        self._fit_pending = not self.view.isVisible() or self.view.viewport().height() < 50
        if self._fit_pending:
            return
        rect, port = self.view.cards_rect(), self.view.viewport().rect()
        x = rect.center().x() if rect.width() <= port.width() else rect.left() + port.width() / 2
        y = rect.center().y() if rect.height() <= port.height() else rect.top() + port.height() / 2
        self.view.centerOn(x, y)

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
