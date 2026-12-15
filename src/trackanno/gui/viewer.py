"""The clip player: grayscale frames with a vector marker on top.

Centring and zoom are display-time transforms of a :class:`~trackanno.view.overlay.ClipView`;
contrast is a display-time mapping of the cached pixels.
"""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
    QVBoxLayout, QWidget,
)

from ..view.overlay import CONTEXT_RGB, FOLLOW_LABELS, FOLLOW_MODES, TARGET_RGB, ClipView
from .shapes import ShapeTools, distance_to, paint_selection, paint_shape
from .theme import tokens

__all__ = ["ClipViewer", "SimpleViewer", "ClipCanvas", "choice_combo", "follow_combo"]


def choice_combo(choices: dict[str, tuple[str, str]], current: str) -> QComboBox:
    """A selector that takes no focus; ``choices`` maps each value to (label, tooltip)."""
    combo = QComboBox()
    for i, (value, (label, tip)) in enumerate(choices.items()):
        combo.addItem(label, value)
        combo.setItemData(i, tip, Qt.ToolTipRole)
    values = list(choices)
    combo.setCurrentIndex(values.index(current) if current in values else 0)
    combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    combo.setFocusPolicy(Qt.NoFocus)
    combo.setToolTip("\n".join(tip for _, tip in choices.values()))
    return combo


def follow_combo(mode: str = "centred") -> QComboBox:
    """The shared "view follows" selector for the annotation and review screens."""
    return choice_combo({m: (m, FOLLOW_LABELS[m]) for m in FOLLOW_MODES}, mode)


def _background() -> QColor:
    """Canvas background, darker than the window."""
    return QColor(tokens()["canvas"])


def _event_xy(event) -> QPointF:
    """The event's position in widget coordinates (Qt5 and Qt6)."""
    return QPointF(event.position()) if hasattr(event, "position") else QPointF(event.pos())


def _to_qimage(frame: np.ndarray) -> QImage:
    frame = np.ascontiguousarray(frame)
    if not frame.flags.writeable:
        # QImage needs a writable buffer; cache views are read-only.
        frame = frame.copy()
    if frame.ndim == 2:
        h, w = frame.shape
        return QImage(frame.data, w, h, w, QImage.Format_Grayscale8).copy()
    h, w, _ = frame.shape
    return QImage(frame.data, w, h, w * 3, QImage.Format_RGB888).copy()


class ClipViewer(QWidget):
    """Viewer interface."""

    frame_changed = Signal(int)

    def set_clip(self, array: np.ndarray, view: ClipView | None = None) -> None:  # pragma: no cover
        raise NotImplementedError

    def set_overlay(self, show: bool, context: bool = False, skeleton: bool = False) -> None:
        raise NotImplementedError  # pragma: no cover - interface

    def set_fps(self, fps: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def play(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def pause(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def toggle_play(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def is_playing(self) -> bool:  # pragma: no cover - interface
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# canvas
# --------------------------------------------------------------------------- #
class ClipCanvas(QWidget):
    """Draws one frame: the pixels through a view transform, the marker on top.

    With a tool set, the mouse draws a shape on the frame on screen."""

    shape_drawn = Signal(int, object)   # clip frame, (N, 2) cache pixels
    stroke_started = Signal()
    tool_dropped = Signal()             # right click with nothing being drawn
    shape_clicked = Signal(int)         # key of the shape clicked without a tool, -1 for none

    # Display pixels between freehand points, the drag that makes a line, and how near a
    # click must be to pick a shape.
    FREEHAND_STEP = 2.0
    LINE_DRAG = 4.0
    PICK_RADIUS = 6.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAutoFillBackground(False)
        # Clicking the video returns keyboard focus after typing a note.
        self.setFocusPolicy(Qt.ClickFocus)

        self._array: np.ndarray | None = None
        self._view: ClipView | None = None
        self._pixmaps: list[QPixmap | None] = []
        # (frame, t) -> uint8; None shows the pixels as they are.
        self._display = None
        self._frame = 0
        self._edges: list[tuple[int, int]] = []
        self.show_overlay = True
        self.show_context = False
        self.show_skeleton = False
        self.marks: frozenset[int] = frozenset()        # marked frames of the clip
        # Clip frame -> [(kind, colour, (N, 2) cache px, arrow, key)].
        self.shapes: dict[int, list] = {}
        self.selected: int | None = None    # key of the selected shape
        self.show_shapes = False
        self.tools: ShapeTools | None = None
        self._tool: tuple[str, QColor] | None = None
        self._stroke: list[tuple[float, float]] = []
        self._stroke_frame = 0
        self._hover: tuple[float, float] | None = None
        self._dragged = False
        # Freehand: the pen trails the pointer on a string this many display px long.
        self._smoothing = 0.0
        self._arrow = False
        self._pen: tuple[float, float] | None = None

    # -- content ------------------------------------------------------------ #
    def set_clip(self, array: np.ndarray, view: ClipView | None) -> None:
        self._array = array
        self._view = view
        self._pixmaps = [None] * int(array.shape[0])
        self._frame = 0
        self._stroke = []
        self.update()

    def set_frame(self, t: int) -> None:
        self._frame = int(t)
        if self._stroke and self._frame != self._stroke_frame:
            self._stroke = []
        self.update()

    def set_display(self, display) -> None:
        """Map each frame with ``display(frame, t)`` before it is painted."""
        self._display = display
        self._pixmaps = [None] * len(self._pixmaps)
        self.update()

    def set_edges(self, edges) -> None:
        self._edges = list(edges or [])

    # -- geometry ----------------------------------------------------------- #
    def _mapping(self):
        """(origin_x, origin_y, k, source_x, source_y); ``k`` is display px per cache px."""
        if self._array is None:
            return None
        size = float(self._array.shape[1])
        if self._view is not None:
            sx, sy, side, _ = self._view.source_rect(self._frame)
        else:
            sx, sy, side = 0.0, 0.0, size
        extent = min(self.width(), self.height()) - 4
        if extent <= 0 or side <= 0:
            return None
        k = extent / side
        ox = (self.width() - extent) / 2.0
        oy = (self.height() - extent) / 2.0
        return ox, oy, k, sx, sy

    def _pixmap(self, t: int) -> QPixmap | None:
        if self._array is None or not 0 <= t < len(self._pixmaps):
            return None
        pix = self._pixmaps[t]
        if pix is None:
            frame = self._array[t]
            if self._display is not None:
                frame = self._display(frame, t)
            # Cached unscaled; scaling happens at draw time.
            pix = QPixmap.fromImage(_to_qimage(frame))
            self._pixmaps[t] = pix
        return pix

    # -- painting ----------------------------------------------------------- #
    def paintEvent(self, event):  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.fillRect(self.rect(), _background())
        mapping = self._mapping()
        if mapping is None:
            painter.end()
            return
        ox, oy, k, sx, sy = mapping
        t = min(self._frame, self._array.shape[0] - 1)
        pix = self._pixmap(t)
        if pix is None:
            painter.end()
            return

        extent = min(self.width(), self.height()) - 4
        painter.setClipRect(QRectF(ox, oy, extent, extent))
        # Nearest neighbour: smoothing would invent detail.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawPixmap(
            QRectF(ox - sx * k, oy - sy * k, pix.width() * k, pix.height() * k),
            pix,
            QRectF(0, 0, pix.width(), pix.height()),
        )

        if self.show_overlay and self._view is not None:
            painter.setRenderHint(QPainter.Antialiasing, True)
            self._paint_overlay(painter, t, ox, oy, k, sx, sy)
        if self.show_shapes:
            painter.setRenderHint(QPainter.Antialiasing, True)
            self._paint_shapes(painter, t, ox, oy, k, sx, sy)
        if t in self.marks:
            self._paint_mark(painter, QRectF(ox, oy, extent, extent))
        painter.end()

    def _paint_shapes(self, painter, t, ox, oy, k, sx, sy) -> None:
        def to_screen(xy):
            return [QPointF(ox + (float(x) - sx) * k, oy + (float(y) - sy) * k) for x, y in xy]

        for kind, colour, xy, arrow, key in self.shapes.get(t, []):
            points = to_screen(xy)
            if key == self.selected:
                paint_selection(painter, kind, points)
            paint_shape(painter, kind, colour, points, arrow)
        if self._stroke and self._tool is not None and self._stroke_frame == t:
            kind, colour = self._tool
            if kind == "line":
                points = self._stroke + ([self._hover] if self._hover else [])
            else:
                points = self._stroke + ([self._pen] if self._pen != self._stroke[-1] else [])
            paint_shape(painter, kind, colour, to_screen(points), self._arrow)
            if kind == "freehand" and self._smoothing and self._hover and self._pen:
                pen, pointer = to_screen([self._pen, self._hover])
                string = QColor(colour)
                string.setAlpha(170)
                painter.setPen(QPen(string, 1.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawLine(pen, pointer)
                painter.drawEllipse(pointer, 2.5, 2.5)

    # -- drawing ------------------------------------------------------------ #
    def set_tools(self, tools) -> ShapeTools:
        """Show ``tools`` as symbols in the top right corner (hidden until shown)."""
        if self.tools is not None:
            self.tools.setParent(None)
        self.tools = ShapeTools(tools, self)
        self.tools.setVisible(False)
        self._place_tools()
        return self.tools

    def set_tool(self, kind: str | None, colour: str = "", smoothing: float = 0.0,
                 arrow: bool = False) -> None:
        """Draw ``kind`` shapes in ``colour`` with the mouse; ``None`` stops drawing.

        A freehand pen trails the pointer on a string ``smoothing`` display px long;
        ``arrow`` draws a line with an arrowhead at its end."""
        self._tool = (kind, QColor(colour)) if kind else None
        self._smoothing = max(0.0, float(smoothing))
        self._arrow = bool(arrow)
        self._stroke = []
        self._hover = None
        self.setMouseTracking(self._tool is not None)
        if self._tool is None:
            self.unsetCursor()
        else:
            self.setCursor(Qt.CrossCursor)
        self.update()

    def _place_tools(self) -> None:
        if self.tools is not None:
            self.tools.move(self.width() - self.tools.width() - 8, 8)

    def resizeEvent(self, event):  # noqa: N802 (Qt naming)
        self._place_tools()
        super().resizeEvent(event)

    def _to_cache(self, pos: QPointF, clamp: bool = False) -> tuple[float, float] | None:
        """A widget position as cache pixels of the frame on screen; None off the picture."""
        mapping = self._mapping()
        if mapping is None:
            return None
        ox, oy, k, sx, sy = mapping
        extent = min(self.width(), self.height()) - 4
        x, y = pos.x() - ox, pos.y() - oy
        if clamp:
            x, y = min(max(x, 0.0), extent), min(max(y, 0.0), extent)
        elif not (0.0 <= x <= extent and 0.0 <= y <= extent):
            return None
        return sx + x / k, sy + y / k

    def _display_distance(self, a, b) -> float:
        mapping = self._mapping()
        k = mapping[2] if mapping else 1.0
        return float(np.hypot(a[0] - b[0], a[1] - b[1])) * k

    def _pull(self, pointer: tuple[float, float]) -> tuple[float, float]:
        """Move the pen to within the string's length of ``pointer``."""
        pen = self._pen
        gap = self._display_distance(pen, pointer)
        if gap <= self._smoothing:
            return pen
        f = (gap - self._smoothing) / gap
        return pen[0] + (pointer[0] - pen[0]) * f, pen[1] + (pointer[1] - pen[1]) * f

    def _finish(self) -> None:
        stroke, self._stroke, self._hover, self._pen = self._stroke, [], None, None
        kind = self._tool[0] if self._tool else None
        if kind == "freehand" and len(stroke) < 2:
            self.update()
            return
        self.shape_drawn.emit(self._stroke_frame, np.asarray(stroke, dtype=float))
        self.update()

    def _shape_at(self, pos: QPointF) -> int:
        """Key of the shape on screen nearest ``pos`` within the pick radius, else -1."""
        mapping = self._mapping()
        if mapping is None or not self.show_shapes:
            return -1
        ox, oy, k, sx, sy = mapping
        t = min(self._frame, len(self._pixmaps) - 1)
        best, key = self.PICK_RADIUS, -1
        for _, _, xy, _, item in self.shapes.get(t, []):
            points = [QPointF(ox + (float(x) - sx) * k, oy + (float(y) - sy) * k) for x, y in xy]
            gap = distance_to(points, pos)
            if gap <= best:
                best, key = gap, item
        return key

    def mousePressEvent(self, event):  # noqa: N802 (Qt naming)
        if self._tool is None:
            if event.button() == Qt.LeftButton and self.show_shapes:
                self.shape_clicked.emit(self._shape_at(_event_xy(event)))
            super().mousePressEvent(event)
            return
        if event.button() == Qt.RightButton:
            if self._stroke:
                self._stroke, self._hover = [], None
                self.update()
            else:
                self.tool_dropped.emit()
            return
        if event.button() != Qt.LeftButton:
            return
        xy = self._to_cache(_event_xy(event))
        if xy is None:
            return
        kind = self._tool[0]
        if self._stroke and kind == "line":
            self._stroke.append(xy)
            self._finish()
            return
        self.stroke_started.emit()
        self._stroke_frame = self._frame
        self._stroke, self._hover, self._dragged, self._pen = [xy], None, False, xy
        if kind == "point":
            self._finish()
            return
        self.update()

    def mouseMoveEvent(self, event):  # noqa: N802 (Qt naming)
        if self._tool is None or not self._stroke:
            super().mouseMoveEvent(event)
            return
        xy = self._to_cache(_event_xy(event), clamp=True)
        if xy is None:
            return
        kind = self._tool[0]
        held = bool(event.buttons() & Qt.LeftButton)
        if kind == "freehand" and held:
            self._hover = xy
            self._pen = self._pull(xy)
            if self._display_distance(self._pen, self._stroke[-1]) >= self.FREEHAND_STEP:
                self._stroke.append(self._pen)
        elif kind == "line":
            self._hover = xy
            if held and self._display_distance(xy, self._stroke[0]) >= self.LINE_DRAG:
                self._dragged = True
        self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt naming)
        if self._tool is None or not self._stroke or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        kind = self._tool[0]
        if kind == "freehand":
            # Catch up: the pen, then the pointer where it was let go.
            end = self._to_cache(_event_xy(event), clamp=True)
            for xy in (self._pen, end):
                if xy is not None and self._display_distance(xy, self._stroke[-1]) >= 0.5:
                    self._stroke.append(xy)
            self._finish()
        elif kind == "line" and self._dragged and self._hover is not None:
            self._stroke.append(self._hover)
            self._finish()

    def _paint_mark(self, painter, rect: QRectF) -> None:
        """An accent frame round the picture and "marked" in its corner."""
        accent = QColor(tokens()["accent"])
        painter.setPen(QPen(accent, 3.0))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect.adjusted(1.5, 1.5, -1.5, -1.5))
        metrics = painter.fontMetrics()
        chip = QRectF(rect.left() + 8, rect.top() + 8,
                      metrics.horizontalAdvance("marked") + 14, metrics.height() + 6)
        painter.setPen(Qt.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(chip, 4, 4)
        painter.setPen(QColor(tokens()["on_accent"]))
        painter.drawText(chip, Qt.AlignCenter, "marked")
        painter.setBrush(Qt.NoBrush)

    def _paint_overlay(self, painter, t, ox, oy, k, sx, sy) -> None:
        view = self._view

        def to_screen(x, y):
            return QPointF(ox + (float(x) - sx) * k, oy + (float(y) - sy) * k)

        if self.show_context:
            pen = QPen(QColor(*CONTEXT_RGB, 150), 1.0)
            painter.setPen(pen)
            for b in view.context_for(t):
                a, c = to_screen(b[0], b[1]), to_screen(b[2], b[3])
                painter.drawRect(QRectF(a, c))

        box, dim = view.box(t), False
        if box is None:
            box, dim = view.held_box(t), True
        if box is None:
            return
        a, c = to_screen(box[0], box[1]), to_screen(box[2], box[3])
        self._paint_reticle(painter, QRectF(a, c).normalized(), dim)

        if self.show_skeleton and view.kpts is not None:
            self._paint_skeleton(painter, view.kpts[t], to_screen, dim)

    def _paint_reticle(self, painter, rect: QRectF, dim: bool) -> None:
        """Corner brackets and a faint box, drawn in screen space at a fixed pen width."""
        arm = max(5.0, min(rect.width(), rect.height()) * 0.26)
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        corners = [
            ((x1, y1), (arm, arm)), ((x2, y1), (-arm, arm)),
            ((x1, y2), (arm, -arm)), ((x2, y2), (-arm, -arm)),
        ]
        alpha = 110 if dim else 255
        colour = QColor(*TARGET_RGB, alpha)

        def strokes(pen):
            painter.setPen(pen)
            for (cx, cy), (dx, dy) in corners:
                painter.drawLine(QPointF(cx, cy), QPointF(cx + dx, cy))
                painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy))

        # Dark halo first, so the marker shows on bright and dark pixels.
        halo = QPen(QColor(0, 0, 0, 140), 4.0)
        halo.setCapStyle(Qt.RoundCap)
        strokes(halo)

        pen = QPen(colour, 1.6)
        pen.setCapStyle(Qt.RoundCap)
        if dim:
            pen.setStyle(Qt.DashLine)
        strokes(pen)

        painter.setPen(QPen(QColor(*TARGET_RGB, 38 if dim else 60), 1.0))
        painter.drawRect(rect)

    def _paint_skeleton(self, painter, xy, to_screen, dim: bool) -> None:
        if xy is None:
            return
        alpha = 110 if dim else 220
        pts = [
            None if not np.isfinite(p).all() else to_screen(p[0], p[1])
            for p in np.asarray(xy)
        ]
        painter.setPen(QPen(QColor(*TARGET_RGB, alpha), 1.2))
        for ia, ib in self._edges:
            if ia < len(pts) and ib < len(pts) and pts[ia] and pts[ib]:
                painter.drawLine(pts[ia], pts[ib])
        painter.setBrush(QColor(*TARGET_RGB, alpha))
        painter.setPen(Qt.NoPen)
        for p in pts:
            if p is not None:
                painter.drawEllipse(p, 1.8, 1.8)
        painter.setBrush(Qt.NoBrush)


# --------------------------------------------------------------------------- #
# built-in player
# --------------------------------------------------------------------------- #
class SimpleViewer(ClipViewer):
    def __init__(self, fps: int = 30, loop: bool = True, parent=None):
        super().__init__(parent)
        self._array: np.ndarray | None = None
        self._frame = 0
        self._loop = loop

        self.canvas = ClipCanvas()
        self.canvas.stroke_started.connect(self.pause)

        self._play_btn = QPushButton("Play")
        self._play_btn.setFixedWidth(70)
        self._play_btn.clicked.connect(self.toggle_play)
        self._play_btn.setFocusPolicy(Qt.NoFocus)

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setFocusPolicy(Qt.NoFocus)
        self._slider.valueChanged.connect(self._on_slider)

        self._counter = QLabel("0 / 0")
        self._counter.setFixedWidth(70)
        self._counter.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self._play_btn)
        controls.addWidget(self._slider, 1)
        controls.addWidget(self._counter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(controls)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self.set_fps(fps)

    # -- interface ---------------------------------------------------------- #
    def set_clip(self, array: np.ndarray, view: ClipView | None = None,
                 frame: int = 0) -> None:
        """Show ``array``, starting on ``frame``."""
        self._array = array
        self.canvas.set_clip(array, view)
        n = int(array.shape[0])
        frame = int(min(max(int(frame), 0), max(0, n - 1)))
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, n - 1))
        self._slider.setValue(frame)
        self._slider.blockSignals(False)
        self._frame = frame
        self.canvas.set_frame(frame)
        self._counter.setText(f"{frame + 1} / {n}")

    def set_marks(self, frames) -> None:
        """Frame the picture on the clip frames in ``frames``."""
        self.canvas.marks = frozenset(int(f) for f in frames)
        self.canvas.update()

    def set_shapes(self, shapes: dict, shown: bool, selected: int | None = None) -> None:
        """``{clip frame: [(kind, colour, (N, 2) cache px, arrow, key)]}``, drawn when
        ``shown``; the shape with key ``selected`` is highlighted."""
        self.canvas.shapes = {
            int(t): [(kind, QColor(colour), xy, arrow, key)
                     for kind, colour, xy, arrow, key in items]
            for t, items in shapes.items()}
        self.canvas.selected = selected
        self.canvas.show_shapes = bool(shown)
        self.canvas.update()

    def set_scrubber(self, visible: bool) -> None:
        """Show or hide the slider and counter under the picture."""
        self._slider.setVisible(bool(visible))
        self._counter.setVisible(bool(visible))

    def clear(self) -> None:
        """Drop the clip so nothing keeps the cache's memory map alive."""
        self._array = None
        self.canvas.set_clip(np.zeros((0, 1, 1), np.uint8), None)

    def set_display(self, display) -> None:
        """Map each frame with ``display(frame, t)`` (see :mod:`.contrast`)."""
        self.canvas.set_display(display)

    def set_view(self, view: ClipView | None) -> None:
        """Re-centre or re-zoom without touching the pixels or the pixmap cache."""
        self.canvas._view = view
        self.canvas.update()

    def set_overlay(self, show: bool, context: bool = False, skeleton: bool = False) -> None:
        self.canvas.show_overlay = show
        self.canvas.show_context = context
        self.canvas.show_skeleton = skeleton
        self.canvas.update()

    def set_edges(self, edges) -> None:
        self.canvas.set_edges(edges)

    def set_fps(self, fps: int) -> None:
        self._timer.setInterval(max(10, int(1000 / max(1, fps))))

    def play(self) -> None:
        self._timer.start()
        self._play_btn.setText("Pause")

    def pause(self) -> None:
        self._timer.stop()
        self._play_btn.setText("Play")

    def toggle_play(self) -> None:
        self.pause() if self._timer.isActive() else self.play()

    @property
    def is_playing(self) -> bool:
        return self._timer.isActive()

    def seek(self, frame: int) -> None:
        """Jump to a frame (via the slider, so the counter and signal follow)."""
        if self._array is None:
            return
        self._slider.setValue(max(0, min(int(frame), self._array.shape[0] - 1)))

    def step(self, delta: int) -> None:
        """Pause and move ``delta`` frames."""
        self.pause()
        self.seek(self._frame + int(delta))

    @property
    def frame(self) -> int:
        return self._frame

    # -- internals ---------------------------------------------------------- #
    def _advance(self) -> None:
        if self._array is None:
            return
        n = self._array.shape[0]
        nxt = self._frame + 1
        if nxt >= n:
            if not self._loop:
                self.pause()
                return
            nxt = 0
        self._slider.setValue(nxt)

    def _on_slider(self, value: int) -> None:
        self._frame = int(value)
        self.canvas.set_frame(self._frame)
        if self._array is not None:
            self._counter.setText(f"{self._frame + 1} / {self._array.shape[0]}")
        self.frame_changed.emit(self._frame)
