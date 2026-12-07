"""The metrics window: the feature table's values for the clip on screen."""

from __future__ import annotations

import html
import math

from qtpy.QtCore import QEvent, Qt, QTimer, Signal
from qtpy.QtGui import QBrush, QColor, QIcon
from qtpy.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QLineEdit, QMenu, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..measure.clipfeatures import (
    CLIP_FEATURES_FILE, CLIP_FEATURES_KEY_FILE, META_COLUMNS, cached_clip_features,
)
from ..measure.clipseries import has_series, series_columns
from ..measure.glossary import describe
from .clipfilter import (
    NO_TABLE_TIP, Condition, ConditionPanel, matching_ids, offered_ops, starting_value,
)
from .series import curve_icon
from .theme import tokens

__all__ = ["MetricsWindow"]

NO_TABLE = ("No current feature table: train the model on the Model page to compute one. "
            "The per-frame curves still open.")
NO_ROW = "This clip has no row in the feature table. The per-frame curves still open."
CURVE_TIP = "Click to plot it per frame under the clip; click again to go back."


def _tooltip(*paragraphs: str) -> str:
    """Rich text kept to a readable width, one paragraph per non-empty argument."""
    body = "<br><br>".join(html.escape(p) for p in paragraphs if p)
    return f'<table width="300"><tr><td>{body}</td></tr></table>' if body else ""


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _table_stamp(cfg) -> tuple:
    """Size and time of the feature table's files, to see when they change."""
    out = []
    for name in (CLIP_FEATURES_FILE, CLIP_FEATURES_KEY_FILE):
        try:
            st = (cfg.paths.work_dir / name).stat()
            out.append((st.st_size, st.st_mtime_ns))
        except OSError:
            out.append(None)
    return tuple(out)


class MetricsWindow(QWidget):
    """A tool window that follows the clip on the annotation page; ``home`` gets focus back."""

    closed = Signal()
    series_picked = Signal(str)    # a column to plot under the clip, or "" for none

    def __init__(self, cfg, home: QWidget):
        super().__init__(home, Qt.Tool)
        self.cfg = cfg
        self.home = home
        self.setWindowTitle("metrics")
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.resize(420, 640)
        self._features = None
        self._stamp = None              # the table files' stamp when last read
        self._placed = False
        self.clip_id = ""
        self._table_clip = None
        self.picked = ""

        self.clip_label = QLabel("")
        self.clip_label.setStyleSheet("font-family:Consolas,monospace;")

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setProperty("role", "warning")

        self.filter = QLineEdit()
        self.filter.setPlaceholderText("filter, e.g. wave_")
        self.filter.setFocusPolicy(Qt.ClickFocus)
        self.filter.textChanged.connect(self._apply_filter)
        self.filter.installEventFilter(self)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["column", "value"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_menu)

        # Conditions on these values that narrow the annotation queue.
        self.conditions = ConditionPanel()
        self.conditions.done.connect(lambda: QTimer.singleShot(0, self.give_focus_back))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addWidget(self.clip_label)
        layout.addWidget(self.message)
        layout.addWidget(self.conditions)
        layout.addWidget(self.filter)
        layout.addWidget(self.table, 1)

        for widget in [self, *self.findChildren(QWidget)]:
            if widget is not self.filter:
                widget.installEventFilter(self)

    # -- focus -------------------------------------------------------------- #
    def eventFilter(self, obj, event):  # noqa: N802 (Qt naming)
        kind = event.type()
        if obj is self.filter:
            if kind == QEvent.KeyPress and event.key() in (
                    Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
                self.give_focus_back()
                return True
        elif kind == QEvent.MouseButtonRelease and event.button() != Qt.RightButton:
            QTimer.singleShot(0, self.give_focus_back)
        return super().eventFilter(obj, event)

    def give_focus_back(self) -> None:
        """Return keyboard focus to the annotation page."""
        window = self.home.window()
        window.activateWindow()
        self.home.setFocus(Qt.OtherFocusReason)

    def closeEvent(self, event):  # noqa: N802 (Qt naming)
        super().closeEvent(event)
        self.closed.emit()

    def open(self) -> None:
        """Show beside the annotation window without taking focus."""
        if not self._placed:
            frame = self.home.window().frameGeometry()
            self.move(max(0, frame.right() - self.width() - 24), frame.top() + 80)
            self._placed = True
        self.show()
        self._refresh()
        self.give_focus_back()

    # -- content ------------------------------------------------------------ #
    def set_config(self, cfg) -> None:
        """Adopt a reloaded config; the feature table is read again."""
        self.cfg = cfg
        self._stamp = None
        if self.isVisible():
            self._refresh()

    def _load(self) -> None:
        """Read the feature table, again whenever its files change (a retrain writes them)."""
        stamp = _table_stamp(self.cfg)
        if stamp == self._stamp:
            return
        self._stamp = stamp
        self._features = None
        self._table_clip = None
        try:
            table = cached_clip_features(self.cfg)
        except Exception as exc:                     # noqa: BLE001
            print(f"[trackanno] the feature table could not be read: {exc}")
            table = None
        if table is not None and "clip_id" in table.columns:
            table = table.assign(clip_id=table["clip_id"].astype(str))
            self._features = table.drop_duplicates("clip_id", keep="last").set_index("clip_id")

    def set_clip(self, clip_id: str) -> None:
        """The clip on screen."""
        self.clip_id = str(clip_id)
        if self.isVisible():
            self._refresh()

    def _row(self):
        if self._features is None or self.clip_id not in self._features.index:
            return None
        return self._features.loc[self.clip_id]

    def value(self, column: str) -> float:
        """The clip's value of ``column`` in the feature table, NaN without one."""
        row = self._row()
        return _number(row.get(column)) if row is not None else math.nan

    # -- the curve under the clip ------------------------------------------- #
    def pick(self, column: str) -> None:
        """Ask for ``column``'s plot, or for none when it is already shown."""
        column = "" if column == self.picked else column
        self.set_picked(column)
        self.series_picked.emit(column)

    def set_picked(self, column: str) -> None:
        """Highlight the row of the column plotted under the clip."""
        self.picked = column
        soft = tokens()["accent_soft"]
        for i in range(self.table.rowCount()):
            brush = QBrush(QColor(soft)) if self.table.item(i, 0).text() == column else QBrush()
            for j in range(2):
                self.table.item(i, j).setBackground(brush)

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        column = self.table.item(row, 0).text()
        if has_series(self.cfg, column):
            self.pick(column)

    def _refresh(self) -> None:
        self._load()
        self.clip_label.setText(self.clip_id)
        row = self._row()
        self.message.setText(NO_TABLE if self._features is None else
                             NO_ROW if row is None else "")
        self.message.setVisible(bool(self.message.text()))
        self.conditions.set_available(self._features is not None)
        if self._table_clip != self.clip_id:
            self._fill_table(row)
            self._table_clip = self.clip_id

    def _fill_table(self, row) -> None:
        if row is None:                 # no values, but the curves are computed on demand
            items = [(c, math.nan) for c in series_columns(self.cfg)]
        else:
            items = [(c, row[c]) for c in row.index if c not in META_COLUMNS]
        self.table.setRowCount(len(items))
        icon = QIcon(curve_icon(tokens()["muted"]))
        for i, (column, value) in enumerate(items):
            number = _number(value)
            text = (f"{number:.4g}" if math.isfinite(number) else "-") \
                if not isinstance(value, str) else value
            name = QTableWidgetItem(str(column))
            cell = QTableWidgetItem(text)
            cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            curve = has_series(self.cfg, str(column))
            tip = _tooltip(describe(str(column), self._context_frames()), CURVE_TIP if curve else "")
            name.setToolTip(tip)
            cell.setToolTip(tip)
            if curve:
                name.setIcon(icon)
            self.table.setItem(i, 0, name)
            self.table.setItem(i, 1, cell)
        self._apply_filter(self.filter.text())
        self.set_picked(self.picked)

    def _context_frames(self) -> int:
        try:
            return int(self.cfg.suggest.context_frames)
        except (AttributeError, TypeError, ValueError):
            return 0

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self.table.rowCount()):
            name = self.table.item(i, 0).text().lower()
            self.table.setRowHidden(i, bool(needle) and needle not in name)

    def metric_rows(self) -> dict[str, str]:
        """``{column: value}`` as the table shows them."""
        return {self.table.item(i, 0).text(): self.table.item(i, 1).text()
                for i in range(self.table.rowCount())}

    # -- conditions that narrow the queue ------------------------------------ #
    def condition_menu(self, column: str) -> QMenu:
        """The menu that adds a condition on ``column``, starting from the clip's value."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        features = self._features
        values = None
        if features is not None and column in features.columns:
            values = features[column]
        clip_value = self.value(column)
        start = starting_value(clip_value, values)
        reason = (NO_TABLE_TIP if features is None else
                  "This column has no values to filter by." if not math.isfinite(start) else "")
        if reason:
            action = menu.addAction(f"filter the queue by {column}")
            action.setEnabled(False)
            action.setToolTip(reason)
            return menu
        note = "" if math.isfinite(clip_value) else " (median)"
        for op in offered_ops(start):
            condition = Condition(column, op, start)
            action = menu.addAction(f"only clips with {condition.label}{note}")
            action.triggered.connect(lambda _=False, c=condition: self.conditions.add(c))
        return menu

    def _on_table_menu(self, pos) -> None:
        item = self.table.itemAt(pos)
        if item is None:
            return
        menu = self.condition_menu(self.table.item(item.row(), 0).text())
        menu.exec(self.table.viewport().mapToGlobal(pos))
        menu.deleteLater()
        self.give_focus_back()

    def queue_ids(self) -> set[str] | None:
        """The clips that meet every condition, or None without conditions."""
        if not self.conditions.conditions:
            return None
        self._load()
        return matching_ids(self._features, self.conditions.conditions)
