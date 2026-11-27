"""The plot under the clip: a feature column per frame, or the wavelet power behind the beat."""

from __future__ import annotations

import math

import numpy as np
from qtpy.QtCore import QPointF, QRectF, QSize, Qt, Signal
from qtpy.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QPushButton, QSizePolicy, QWidget

from .kymograph import MARGIN_BOTTOM, MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP
from .theme import current, tokens
from .viewer import _event_xy

__all__ = ["SeriesView", "curve_icon"]

# Matplotlib's inferno at 17 even steps; linear between them it is within 7 of 255 levels.
INFERNO = (
    "#000004", "#0B0724", "#210C4A", "#3D0965", "#57106E", "#71196E", "#8A226A", "#A32C61",
    "#BC3754", "#D24644", "#E45A31", "#F1731D", "#F98E09", "#FCAC11", "#F9CB35", "#F2EA69",
    "#FCFFA4",
)
LOG_TICKS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def power_ramp(steps: int = 256) -> np.ndarray:
    """(steps, 3) uint8 inferno ramp, black through red to pale yellow, the same in both themes."""
    knots = np.array([[QColor(c).red(), QColor(c).green(), QColor(c).blue()] for c in INFERNO],
                     dtype=float)
    at = np.linspace(0.0, 1.0, knots.shape[0])
    t = np.linspace(0.0, 1.0, steps)
    return np.round(np.column_stack(
        [np.interp(t, at, knots[:, c]) for c in range(3)])).astype(np.uint8)


def curve_icon(colour: str, scale: int = 2) -> QPixmap:
    """A small wave, the mark of a row with a curve."""
    pixmap = QPixmap(16 * scale, 10 * scale)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.scale(scale, scale)
    painter.setPen(QPen(QColor(colour), 1.4))
    points = [QPointF(1 + i * 0.5, 5 - 3.2 * math.sin(i * 0.5 * 2 * math.pi / 9))
              for i in range(29)]
    painter.drawPolyline(points)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def _ticks(lo: float, hi: float, n: int = 3) -> list[float]:
    """Round values between ``lo`` and ``hi``, about ``n`` of them."""
    raw = (hi - lo) / n
    if not raw > 0:
        return [lo]
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    return [first + i * step for i in range(int((hi - first) / step + 1e-9) + 1)]


def _fmt(value: float) -> str:
    return f"{value + 0.0:.3g}"


class SeriesView(QWidget):
    """Paints the picked column over the clip's frames, with a cursor on the current frame."""

    frame_picked = Signal(int)
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.column = ""
        self.curve = None          # measure.clipseries.Curve
        self.power = None          # measure.instantaneous.BeatPower, for the spectrogram
        self.clip_value = math.nan
        self.message = ""
        self.frame = 0
        self._image: QImage | None = None
        self._image_key = None
        self._range = (0.0, 1.0)            # of the values
        self._key_range = (0.0, 1.0)        # of the log power
        self.back = QPushButton("back to kymograph", self)
        self.back.setFocusPolicy(Qt.NoFocus)
        self.back.setCursor(Qt.PointingHandCursor)
        self.back.clicked.connect(self.closed)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._style_back()

    # -- data ---------------------------------------------------------------- #
    @property
    def mode(self) -> str:
        """One of "spectrogram", "curve" or "message"."""
        if self.message:
            return "message"
        return "spectrogram" if self.power is not None else "curve"

    def set_plot(self, column: str, curve=None, power=None, clip_value: float = math.nan,
                 message: str = "") -> None:
        """Show ``curve`` (over ``power`` for the spectrogram), or ``message`` when there is none."""
        self.column, self.curve, self.power = column, curve, power
        self.clip_value = float(clip_value) if clip_value is not None else math.nan
        if not message and (curve is None or not np.isfinite(curve.values).any()) \
                and (power is None or not np.isfinite(power.power).any()):
            message = "no value on any frame of this clip"
        self.message = message
        self._image = None
        self._style_back()
        self.update()

    def set_frame(self, t: int) -> None:
        t = int(t)
        if t != self.frame:
            self.frame = t
            self.update()

    def set_back_text(self, text: str) -> None:
        self.back.setText(text)
        self.back.adjustSize()
        self._place_back()

    def clear(self) -> None:
        self.set_plot(self.column, message="no clip")

    @property
    def n_frames(self) -> int:
        if self.curve is not None:
            return int(self.curve.frames.size)
        return 0 if self.power is None else int(self.power.frames.size)

    # -- geometry ------------------------------------------------------------ #
    def _plot_rect(self) -> QRectF:
        return QRectF(
            MARGIN_LEFT, MARGIN_TOP,
            max(10.0, self.width() - MARGIN_LEFT - MARGIN_RIGHT),
            max(10.0, self.height() - MARGIN_TOP - MARGIN_BOTTOM),
        )

    def sizeHint(self) -> QSize:
        return QSize(420, 190)

    def _x(self, plot: QRectF, frame: float) -> float:
        return plot.left() + (frame + 0.5) / max(1, self.n_frames) * plot.width()

    def _y(self, plot: QRectF, value: float) -> float:
        """Height of ``value``: linear, or log frequency over the power's rows."""
        if self.power is not None:
            if not value > 0:
                return plot.bottom() + 10.0          # below the axis, outside the plot
            f = self.power.freqs
            k = (math.log(value) - math.log(f[0])) / (math.log(f[-1]) - math.log(f[0])) * (f.size - 1)
            return plot.top() + (f.size - 1 - k + 0.5) / f.size * plot.height()
        lo, hi = self._range
        return plot.bottom() - (value - lo) / (hi - lo) * plot.height()

    def _frame_at(self, plot: QRectF, x: float) -> int:
        n = self.n_frames
        return min(n - 1, max(0, int((x - plot.left()) / plot.width() * n)))

    def resizeEvent(self, event):  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._place_back()

    def _place_back(self) -> None:
        self.back.move(self.width() - self.back.width() - 4, 1)

    def _style_back(self) -> None:
        t = tokens()
        self.back.setStyleSheet(
            f"QPushButton{{background:transparent;border:none;color:{t['muted']};"
            f"padding:1px 4px;font-size:11px;}}"
            f"QPushButton:hover{{color:{t['text']};text-decoration:underline;}}")
        self.back.adjustSize()
        self._place_back()

    # -- painting ------------------------------------------------------------ #
    def _small(self, smaller: float = 2.0) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - smaller))
        return font

    def paintEvent(self, event):  # noqa: N802 (Qt naming)
        t = tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        plot = self._plot_rect()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(t["surface"]))
        painter.drawRect(self.rect())
        self._draw_title(painter, plot, t)

        if self.mode == "message":
            painter.setPen(QColor(t["faint"]))
            painter.drawText(self.rect(), Qt.AlignCenter, self.message)
            return

        painter.setBrush(QColor(t["raised"]))
        painter.drawRect(plot)
        if self.power is not None:
            key = (current(), id(self.power))
            if self._image is None or self._image_key != key:
                self._image = self._build_image()
                self._image_key = key
            if self._image is not None:
                painter.drawImage(plot, self._image)
        else:
            self._range = self._value_range()
        painter.setPen(QPen(QColor(t["border"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(plot)

        self._draw_axes(painter, plot, t)
        painter.save()
        painter.setClipRect(plot)
        painter.setRenderHint(QPainter.Antialiasing, True)
        self._draw_values(painter, plot, t)
        painter.restore()
        self._draw_cursor(painter, plot, t)
        self._draw_labels(painter, plot, t)
        painter.end()

    def _draw_title(self, painter, plot, t) -> None:
        painter.setFont(self._small(1.5))
        if self.curve is not None and self.power is None:
            about = self.curve.about
        elif self.power is not None:
            about = "wavelet power along the flagellum (log10); white line: inst_freq_hz"
        else:
            about = ""
        text = f"{self.column}   {about}" if about else self.column
        rect = QRectF(plot.left(), 2, self.back.x() - plot.left() - 6, MARGIN_TOP - 4)
        painter.setPen(QColor(t["muted"]))
        painter.drawText(rect, int(Qt.AlignLeft | Qt.AlignVCenter),
                         painter.fontMetrics().elidedText(text, Qt.ElideRight, int(rect.width())))

    def _value_range(self) -> tuple[float, float]:
        """The y range: the values and the clip value, with a margin."""
        values = [self.curve.values[np.isfinite(self.curve.values)]]
        if math.isfinite(self.clip_value):
            values.append(np.array([self.clip_value]))
        values = np.concatenate(values)
        lo, hi = float(values.min()), float(values.max())
        pad = 0.06 * (hi - lo) if hi > lo else max(abs(lo) * 0.1, 1e-3)
        return lo - pad, hi + pad

    def _draw_axes(self, painter, plot, t) -> None:
        painter.setFont(self._small())
        painter.setPen(QColor(t["muted"]))
        if self.power is not None:
            f = self.power.freqs
            ticks = [v for v in LOG_TICKS if f[0] <= v <= f[-1]]
            unit = "Hz"
        else:
            ticks = _ticks(*self._range)
            unit = self.curve.unit
        for value in ticks:
            y = self._y(plot, value)
            painter.drawLine(QPointF(plot.left() - 3, y), QPointF(plot.left(), y))
            painter.drawText(QRectF(0, y - 7, plot.left() - 5, 14),
                             int(Qt.AlignRight | Qt.AlignVCenter) | int(Qt.TextDontClip), _fmt(value))
        if unit:
            painter.save()
            painter.translate(9, plot.center().y())
            painter.rotate(-90)
            painter.drawText(QRectF(-60, -7, 120, 14), int(Qt.AlignCenter), unit)
            painter.restore()
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 4, plot.width(), 14),
            int(Qt.AlignCenter), f"time  (frame 1 to {self.n_frames})",
        )

    def _polyline(self, painter, plot, values, used, pen, faint_pen) -> None:
        """Lines between neighbouring frames with values, faint where the clip value skips them."""
        for i in range(values.size - 1):
            if np.isfinite(values[i]) and np.isfinite(values[i + 1]):
                painter.setPen(pen if used[i] and used[i + 1] else faint_pen)
                painter.drawLine(QPointF(self._x(plot, i), self._y(plot, values[i])),
                                 QPointF(self._x(plot, i + 1), self._y(plot, values[i + 1])))
        for i in np.flatnonzero(np.isfinite(values)):
            painter.setPen(Qt.NoPen)
            painter.setBrush(pen.color() if used[i] else faint_pen.color())
            painter.drawEllipse(QPointF(self._x(plot, i), self._y(plot, values[i])), 1.8, 1.8)

    def _draw_cone(self, painter, plot, t) -> None:
        """The edge of the cone of influence: below it each frame's low frequencies are outside."""
        power, n = self.power, self.n_frames
        rows = power.freqs.size
        colour = QColor(t["text"])
        colour.setAlphaF(0.7)
        painter.setPen(QPen(colour, 1))
        last = None
        for i in range(n):
            if not np.isfinite(power.power[i]).any():
                last = None
                continue
            y = plot.top() + (rows - (~power.cone[i]).sum()) / rows * plot.height()
            x0, x1 = plot.left() + i / n * plot.width(), plot.left() + (i + 1) / n * plot.width()
            if last is not None and last != y:
                painter.drawLine(QPointF(x0, last), QPointF(x0, y))
            painter.drawLine(QPointF(x0, y), QPointF(x1, y))
            last = y

    def _draw_values(self, painter, plot, t) -> None:
        if self.power is not None:
            self._draw_cone(painter, plot, t)
        if math.isfinite(self.clip_value):
            pen = QPen(QColor(t["text"]), 1, Qt.DashLine)
            painter.setPen(pen)
            y = self._y(plot, self.clip_value)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        curve = self.curve
        if curve is not None:
            if self.power is not None:
                halo = QPen(QColor(0, 0, 0, 150), 3.5)
                halo.setCapStyle(Qt.RoundCap)
                self._polyline(painter, plot, curve.values, np.ones(curve.values.size, bool),
                               halo, halo)
                line = QColor("#FFFFFF")
            else:
                line = QColor(t["accent"])
            faint = QColor(t["faint"])
            if self.power is not None:
                faint = QColor(line)
                faint.setAlphaF(0.45)
            self._polyline(painter, plot, curve.values, curve.used, QPen(line, 1.6), QPen(faint, 1.6))

    def _draw_cursor(self, painter, plot, t) -> None:
        n = self.n_frames
        if n <= 0:
            return
        x = self._x(plot, min(max(self.frame, 0), n - 1))
        painter.setPen(QPen(QColor(t["text"]), 1))
        painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        painter.setPen(QPen(QColor(t["text"]), 2))
        painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 3))

    def _draw_labels(self, painter, plot, t) -> None:
        """The colour key for the power, or the clip value beside its line."""
        painter.setFont(self._small(2.5))
        if self.power is not None:
            self._draw_key(painter, plot, t)
            return
        if not math.isfinite(self.clip_value):
            return
        y = min(max(self._y(plot, self.clip_value), plot.top() + 6), plot.bottom() - 6)
        painter.setPen(QColor(t["muted"]))
        painter.drawText(QRectF(plot.right() + 4, y - 7, MARGIN_RIGHT - 6, 14),
                         int(Qt.AlignLeft | Qt.AlignVCenter), _fmt(self.clip_value))

    def _draw_key(self, painter, plot, t) -> None:
        bar = QRectF(plot.right() + 12, plot.top(), 10, plot.height())
        ramp = power_ramp(128)
        step = bar.height() / len(ramp)
        painter.setPen(Qt.NoPen)
        for i, (r, g, b) in enumerate(ramp[::-1]):        # high power at the top
            painter.setBrush(QColor(int(r), int(g), int(b)))
            painter.drawRect(QRectF(bar.left(), bar.top() + i * step, bar.width(), step + 0.6))
        painter.setPen(QPen(QColor(t["border"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(bar)
        painter.setPen(QColor(t["muted"]))
        lo, hi = self._key_range
        for text, y in ((f"{hi:.1f}", bar.top() - 1), (f"{lo:.1f}", bar.bottom() - 11)):
            painter.drawText(QRectF(bar.right() + 3, y, MARGIN_RIGHT - 26, 12),
                             int(Qt.AlignLeft | Qt.AlignVCenter), text)
        painter.drawText(QRectF(bar.right() + 3, bar.center().y() - 6, MARGIN_RIGHT - 26, 12),
                         int(Qt.AlignLeft | Qt.AlignVCenter), "log P")

    def _build_image(self) -> QImage | None:
        """Log power as (frequency rows, high at the top; frame columns), grey outside the cone.

        The colours span the power inside the cone of influence (all of it if none is inside);
        outside it a cell keeps its brightness and loses its colour.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.log10(self.power.power).T[::-1]
        finite = np.isfinite(logp)
        if not finite.any():
            return None
        outside = ~self.power.cone.T[::-1]
        trusted = finite & ~outside
        basis = logp[trusted] if trusted.any() else logp[finite]
        lo, hi = float(basis.min()), float(basis.max())
        self._key_range = (lo, hi)
        ramp = power_ramp(256)
        scaled = (np.nan_to_num(logp, nan=lo) - lo) / (hi - lo) if hi > lo else np.zeros(logp.shape)
        rgb = ramp[np.clip((scaled * 255).astype(np.int32), 0, 255)].astype(float)
        rgb[outside] = (rgb[outside] @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
        height, width = logp.shape
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., 0] = rgb[..., 2]                       # QImage wants BGRA
        rgba[..., 1] = rgb[..., 1]
        rgba[..., 2] = rgb[..., 0]
        rgba[..., 3] = np.where(finite, 255, 0)          # no transform: left blank
        buffer = np.ascontiguousarray(rgba)
        return QImage(buffer.data, width, height, 4 * width, QImage.Format_ARGB32).copy()

    # -- interaction --------------------------------------------------------- #
    def mouseMoveEvent(self, event):  # noqa: N802 (Qt naming)
        plot = self._plot_rect()
        pos = _event_xy(event)
        if self.mode == "message" or not plot.contains(pos):
            return
        frame = self._frame_at(plot, pos.x())
        text = f"frame {frame + 1}"
        if self.curve is not None:
            value = self.curve.values[frame]
            unit = self.curve.unit
            text += f"   {_fmt(value)} {unit}".rstrip() if np.isfinite(value) else "   no value"
        if self.power is not None:
            f = self.power.freqs
            row = (plot.bottom() - pos.y()) / plot.height() * f.size
            j = min(f.size - 1, max(0, int(row)))
            p = self.power.power[frame, j]
            inside = "" if self.power.cone[frame, j] else ", outside the cone"
            text += (f"\n{f[j]:.1f} Hz: log P {math.log10(p):.2f}{inside}"
                     if np.isfinite(p) and p > 0 else f"\n{f[j]:.1f} Hz: no transform")
        self.setToolTip(text)

    def mousePressEvent(self, event):  # noqa: N802 (Qt naming)
        """Click to move the clip to that frame."""
        plot = self._plot_rect()
        pos = _event_xy(event)
        if self.mode == "message" or not self.n_frames or not plot.contains(pos):
            return
        frame = self._frame_at(plot, pos.x())
        self.set_frame(frame)
        self.frame_picked.emit(frame)
