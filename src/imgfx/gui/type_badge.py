"""Output-type pictures shared by the stage views: R, G, B bands for colour (plus a
grey alpha band for rgba), a white-to-black ramp for scalar, an arrow for vector, a
patchwork for labels, and a colour per type for ports and edges."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

BADGE_W, BADGE_H = 18, 54  # the list's badge: as tall as a thumbnail

# One colour per type, for ports and edges.
TYPE_COLORS = {
    "rgb": "#e8c547", "rgba": "#f0d878", "image": "#e8c547",
    "scalar": "#c8c8c8", "vector": "#5ccfe6", "labels": "#d9568a",
    "any": "#9a9a9a", "unknown": "#7a7a7a",
}


def type_color(kind: str) -> QColor:
    """The colour of a type ("rgb", "image|scalar", ...): the first one listed."""
    return QColor(TYPE_COLORS.get(kind.split("|")[0], TYPE_COLORS["unknown"]))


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
        self.setFixedSize(BADGE_W, BADGE_H)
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
        draw_badge(p, self.kind, QRectF(0.5, 0.5, BADGE_W - 1, BADGE_H - 1))
        p.end()


def draw_badge(p: QPainter, kind: str, r: QRectF) -> None:
    """Draw the type picture of `kind` in `r` (an OUTPUT list: each type in its own
    section, top to bottom, dimmed, until the stage has run)."""
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(r, 3, 3)
    p.setClipPath(clip)
    p.fillRect(r, QColor("#262626"))
    inner = r.adjusted(3, 3, -3, -3)
    parts = kind.split("|")
    if len(parts) > 1:
        h = inner.height() / len(parts)
        for i, part in enumerate(parts):
            _draw(p, part, QRectF(inner.left(), inner.top() + i * h, inner.width(), h - 2), r, dim=True)
    else:
        _draw(p, kind, inner, r)
    p.restore()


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
