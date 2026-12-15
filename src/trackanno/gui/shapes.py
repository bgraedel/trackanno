"""Drawn shapes: their painter, and the tool symbols shown over the clip."""

from __future__ import annotations

import math

import numpy as np
from qtpy.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QPainter, QPen, QPolygonF
from qtpy.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QSlider, QToolTip, QVBoxLayout, QWidget,
)

from .theme import tokens

__all__ = ["ShapeTools", "ToolPopup", "paint_shape", "paint_selection", "distance_to",
           "to_movie", "to_cache", "HOW_TO_DRAW", "SETTINGS"]

HALO = QColor(0, 0, 0, 150)

HOW_TO_DRAW = {
    "point": "click",
    "line": "drag, or click both ends",
    "freehand": "drag",
}

# The settings a tool of each kind has in the window.
SETTINGS = {"point": (), "line": ("arrow",), "freehand": ("smoothing",)}


def to_movie(xy, origin, scale: float) -> list[list[float]]:
    """Cache pixels of one frame to movie pixels, given that frame's crop origin."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return (np.asarray(origin, dtype=float) + xy / float(scale)).tolist()


def to_cache(xy, origin, scale: float) -> np.ndarray:
    """Movie pixels to cache pixels of one frame, given that frame's crop origin."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return (xy - np.asarray(origin, dtype=float)) * float(scale)


def _pen(colour: QColor, width: float) -> QPen:
    pen = QPen(colour, width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def paint_shape(painter: QPainter, kind: str, colour: QColor, points: list[QPointF],
                arrow: bool = False) -> None:
    """One shape in screen space, over a dark halo so it shows on any pixels.

    ``arrow`` puts an arrowhead on a line's last point."""
    if not points:
        return
    painter.setBrush(Qt.NoBrush)
    if kind == "point" or len(points) == 1:
        for pen in (_pen(HALO, 3.5), _pen(colour, 1.6)):
            painter.setPen(pen)
            painter.drawEllipse(points[0], 4.5, 4.5)
        return
    line = QPolygonF(points)
    for pen in (_pen(HALO, 4.0), _pen(colour, 1.6)):
        painter.setPen(pen)
        painter.drawPolyline(line)
    if kind != "line":
        return
    head = _arrowhead(points[-2], points[-1]) if arrow else None
    if head is not None:
        painter.setPen(_pen(HALO, 2.0))
        painter.setBrush(colour)
        painter.drawPolygon(head)
    painter.setPen(Qt.NoPen)
    painter.setBrush(colour)
    for end in (points[0],) if head is not None else (points[0], points[-1]):
        painter.drawEllipse(end, 2.4, 2.4)
    painter.setBrush(Qt.NoBrush)


def paint_selection(painter: QPainter, kind: str, points: list[QPointF]) -> None:
    """A light band under a selected shape."""
    if not points:
        return
    band = _pen(QColor(255, 255, 255, 150), 8.0)
    painter.setPen(band)
    painter.setBrush(Qt.NoBrush)
    if kind == "point" or len(points) == 1:
        painter.drawEllipse(points[0], 4.5, 4.5)
    else:
        painter.drawPolyline(QPolygonF(points))


def distance_to(points: list[QPointF], pos: QPointF) -> float:
    """Screen distance from ``pos`` to a shape drawn through ``points``."""
    if not points:
        return math.inf
    if len(points) == 1:
        return math.hypot(pos.x() - points[0].x(), pos.y() - points[0].y())
    best = math.inf
    for a, b in zip(points[:-1], points[1:]):
        dx, dy = b.x() - a.x(), b.y() - a.y()
        span = dx * dx + dy * dy
        f = 0.0 if span == 0 else ((pos.x() - a.x()) * dx + (pos.y() - a.y()) * dy) / span
        f = min(max(f, 0.0), 1.0)
        best = min(best, math.hypot(pos.x() - a.x() - f * dx, pos.y() - a.y() - f * dy))
    return best


def _arrowhead(tail: QPointF, tip: QPointF, length: float = 9.0,
               half_width: float = 4.5) -> QPolygonF | None:
    """A triangle with its point at ``tip``, along ``tail`` to ``tip``."""
    dx, dy = tip.x() - tail.x(), tip.y() - tail.y()
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return None
    ux, uy = dx / norm, dy / norm
    base = QPointF(tip.x() - ux * length, tip.y() - uy * length)
    return QPolygonF([tip, QPointF(base.x() - uy * half_width, base.y() + ux * half_width),
                      QPointF(base.x() + uy * half_width, base.y() - ux * half_width)])


def _symbol(kind: str, rect: QRectF) -> list[QPointF]:
    """The points that draw a tool's symbol inside ``rect``."""
    c, r = rect.center(), rect.width() * 0.3
    if kind == "point":
        return [c]
    if kind == "line":
        return [QPointF(c.x() - r, c.y() + r), QPointF(c.x() + r, c.y() - r)]
    return [QPointF(c.x() - r + 2 * r * i / 16, c.y() - 0.6 * r * math.sin(i / 16 * 2 * math.pi))
            for i in range(17)]


def describe(kind: str, settings: dict) -> str:
    """A tool's settings in words, for its tooltip and the status bar."""
    if kind == "freehand":
        value = settings.get("smoothing", 0.0)
        return f"smoothing {value:.0f} px" if value else "no smoothing"
    if kind == "line":
        return "arrow at the end" if settings.get("arrow") else "no arrow"
    return ""


class ToolPopup(QFrame):
    """A tool's settings: the smoothing of a freehand tool, the arrow of a line."""

    changed = Signal(str, object)           # setting, value

    MAX_SMOOTHING = 40

    def __init__(self, tool, settings: dict, parent=None):
        super().__init__(parent, Qt.Popup)
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.addWidget(QLabel(tool.name))
        self.slider = self.arrow = None
        if tool.kind == "freehand":
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setRange(0, self.MAX_SMOOTHING)
            self.slider.setValue(int(round(settings.get("smoothing", 0.0))))
            self.slider.setMinimumWidth(160)
            self.slider.setToolTip("Screen pixels the pen trails the pointer by.")
            self.value = QLabel()
            self.value.setMinimumWidth(40)
            self._show(self.slider.value())
            self.slider.valueChanged.connect(self._on_smoothing)
            row = QHBoxLayout()
            row.addWidget(QLabel("smoothing"))
            row.addWidget(self.slider, 1)
            row.addWidget(self.value)
            layout.addLayout(row)
        if tool.kind == "line":
            self.arrow = QCheckBox("arrow at the end")
            self.arrow.setToolTip("Point the line from where it was started to where it ended.")
            self.arrow.setChecked(bool(settings.get("arrow")))
            self.arrow.toggled.connect(lambda on: self.changed.emit("arrow", bool(on)))
            layout.addWidget(self.arrow)

    def _show(self, value: int) -> None:
        self.value.setText(f"{value} px" if value else "off")

    def _on_smoothing(self, value: int) -> None:
        self._show(value)
        self.changed.emit("smoothing", float(value))


class ShapeTools(QWidget):
    """The drawing tools as a column of symbols; a click picks one, a second click stops.

    Holding or right clicking a line or freehand symbol opens its settings."""

    picked = Signal(int)                        # tool index, -1 for none
    setting_changed = Signal(int, str, object)  # tool index, setting, value

    CELL = 30
    PAD = 4
    HOLD_MS = 400

    def __init__(self, tools, parent=None):
        super().__init__(parent)
        self._tools = list(tools)
        self._settings = [{"smoothing": float(t.smoothing), "arrow": bool(t.arrow)}
                          for t in self._tools]
        self._active = -1
        self._hover = -1
        self._pressed = -1
        self._held = False
        self.popup: ToolPopup | None = None
        self._hold = QTimer(self)
        self._hold.setSingleShot(True)
        self._hold.setInterval(self.HOLD_MS)
        self._hold.timeout.connect(self._on_hold)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.ArrowCursor)
        self.setFixedSize(self.CELL + 2 * self.PAD,
                          self.CELL * max(1, len(self._tools)) + 2 * self.PAD)

    def set_active(self, index: int) -> None:
        self._active = int(index)
        self.update()

    def set_settings(self, index: int, settings: dict) -> None:
        self._settings[index].update(settings)
        self.update()

    def _has_settings(self, index: int) -> bool:
        return index >= 0 and bool(SETTINGS[self._tools[index].kind])

    def open_settings(self, index: int) -> None:
        """Show the settings of tool ``index`` beside its symbol."""
        if self.popup is not None:
            self.popup.close()
        self.popup = ToolPopup(self._tools[index], self._settings[index], self)
        self.popup.changed.connect(
            lambda name, value, i=index: self._on_setting(i, name, value))
        self.popup.adjustSize()
        cell = self._cell(index)
        corner = self.mapToGlobal(QPoint(0, int(cell.top())))
        self.popup.move(corner.x() - self.popup.width() - 6, corner.y())
        self.popup.show()

    def _on_setting(self, index: int, name: str, value) -> None:
        self._settings[index][name] = value
        self.update()
        self.setting_changed.emit(index, name, value)

    def _on_hold(self) -> None:
        i, self._held = self._pressed, True
        if i < 0:
            return
        if i != self._active:
            self.picked.emit(i)
        self.open_settings(i)

    def _cell(self, i: int) -> QRectF:
        return QRectF(self.PAD, self.PAD + i * self.CELL, self.CELL, self.CELL)

    def _index_at(self, event) -> int:
        pos = QPointF(event.position()) if hasattr(event, "position") else QPointF(event.pos())
        for i in range(len(self._tools)):
            if self._cell(i).contains(pos):
                return i
        return -1

    def paintEvent(self, event):  # noqa: N802 (Qt naming)
        t = tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(16, 18, 22, 190))
        painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        for i, tool in enumerate(self._tools):
            cell = self._cell(i).adjusted(1, 1, -1, -1)
            if i == self._active:
                painter.setPen(QPen(QColor(t["accent"]), 1.5))
                painter.setBrush(QColor(t["accent_soft"]))
                painter.drawRoundedRect(cell, 4, 4)
            elif i == self._hover:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(255, 255, 255, 28))
                painter.drawRoundedRect(cell, 4, 4)
            paint_shape(painter, tool.kind, QColor(tool.color), _symbol(tool.kind, cell),
                        arrow=self._settings[i]["arrow"])
        painter.end()

    def mousePressEvent(self, event):  # noqa: N802 (Qt naming)
        i = self._index_at(event)
        if event.button() == Qt.RightButton and self._has_settings(i):
            self.open_settings(i)
        elif event.button() == Qt.LeftButton and i >= 0:
            self._pressed, self._held = i, False
            if self._has_settings(i):
                self._hold.start()
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt naming)
        self._hold.stop()
        i = self._index_at(event)
        if (event.button() == Qt.LeftButton and i >= 0 and i == self._pressed
                and not self._held):
            self.picked.emit(-1 if i == self._active else i)
        self._pressed = -1
        event.accept()

    def mouseMoveEvent(self, event):  # noqa: N802 (Qt naming)
        i = self._index_at(event)
        if i != self._hover:
            self._hover = i
            self.update()
        event.accept()

    def leaveEvent(self, event):  # noqa: N802 (Qt naming)
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    def event(self, event):
        if event.type() == QEvent.ToolTip:
            i = self._index_at(event)
            if i >= 0:
                tool = self._tools[i]
                text = f"{tool.name}: {tool.kind}, {HOW_TO_DRAW[tool.kind]}"
                if self._has_settings(i):
                    text += (f"; {describe(tool.kind, self._settings[i])}"
                             " (hold or right click to change)")
                QToolTip.showText(event.globalPos(), text, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)
