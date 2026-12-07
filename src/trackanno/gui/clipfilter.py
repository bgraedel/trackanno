"""Conditions on the feature table that narrow the annotation queue, and their panel."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from qtpy.QtCore import QEvent, Qt, Signal
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .theme import compact_button, set_role

__all__ = [
    "OPS", "Condition", "ConditionPanel", "matching_ids", "offered_ops", "starting_value",
]

OPS = (">=", "<=", "==")

HINT = "Right-click a row to show only the clips above, below or at its value."
NO_TABLE_TIP = "No current feature table: train the model on the Model page to filter by a value."


@dataclass(frozen=True)
class Condition:
    """Keep the clips whose ``column`` value is ``op`` ``value``."""

    column: str
    op: str
    value: float

    @property
    def label(self) -> str:
        return f"{self.column} {self.op} {self.value:g}"


def _compare(values: np.ndarray, op: str, value: float) -> np.ndarray:
    """``values op value``; NaN is False."""
    with np.errstate(invalid="ignore"):
        if op == ">=":
            return values >= value
        if op == "<=":
            return values <= value
        if op == "==":
            return values == value
    raise ValueError(f"unknown comparison {op!r}")


def _numbers(column: pd.Series) -> np.ndarray:
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def matching_ids(features: pd.DataFrame | None, conditions) -> set[str]:
    """The clip ids of ``features`` (indexed by clip id) that meet every condition.

    A clip without a row, without the column or with NaN in it fails.
    """
    if features is None:
        return set()
    keep = np.ones(len(features), dtype=bool)
    for condition in conditions:
        if condition.column not in features.columns:
            return set()
        keep &= _compare(_numbers(features[condition.column]), condition.op, condition.value)
    return set(features.index[keep].astype(str))


def starting_value(clip_value: float, column: pd.Series | None) -> float:
    """The clip's value, or the column's median when the clip has none; NaN without either."""
    if math.isfinite(clip_value):
        return float(clip_value)
    if column is None:
        return math.nan
    values = _numbers(column)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else math.nan


def offered_ops(value: float) -> tuple[str, ...]:
    """``==`` only for a whole number, such as a flag or a direction."""
    return OPS if math.isfinite(value) and float(value).is_integer() else OPS[:2]


class ConditionPanel(QWidget):
    """The active conditions, each with an editable comparison and value, and clear all."""

    changed = Signal()      # the conditions changed
    done = Signal()         # an edit is over: the annotation page takes the keys back

    def __init__(self, parent=None):
        super().__init__(parent)
        self.conditions: list[Condition] = []
        self._edits: list[QLineEdit] = []

        self.title = QLabel("only clips with")
        self.title.setStyleSheet("font-weight:600;")
        self.clear_button = QPushButton("clear all")
        self.clear_button.setFocusPolicy(Qt.NoFocus)
        self.clear_button.setToolTip("Remove every condition.")
        self.clear_button.clicked.connect(self.clear)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.clear_button)

        self.rows = QVBoxLayout()
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(4)

        self.count = QLabel("")
        self.count.setProperty("role", "muted")
        self.hint = QLabel(HINT)
        self.hint.setWordWrap(True)
        self.hint.setProperty("role", "muted")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(head)
        layout.addLayout(self.rows)
        layout.addWidget(self.count)
        layout.addWidget(self.hint)
        self._sync()

    # -- the list ------------------------------------------------------------- #
    def add(self, condition: Condition) -> None:
        """Add ``condition``; one on the same column and comparison is replaced."""
        same = [i for i, c in enumerate(self.conditions)
                if (c.column, c.op) == (condition.column, condition.op)]
        if same:
            self.conditions[same[0]] = condition
        else:
            self.conditions.append(condition)
        self._rebuild()
        self.changed.emit()

    def remove(self, index: int) -> None:
        del self.conditions[index]
        self._rebuild()
        self.changed.emit()
        self.done.emit()

    def clear(self) -> None:
        if self.conditions:
            self.conditions = []
            self._rebuild()
            self.changed.emit()
        self.done.emit()

    def set_count(self, n: int, total: int) -> None:
        """How many of the ``total`` clips in the queue meet every condition."""
        if n:
            self.count.setText(f"{n} of {total} clips meet every condition")
        else:
            self.count.setText(f"none of the {total} clips meets every condition")
        set_role(self.count, "muted" if n else "warning")

    def set_available(self, available: bool) -> None:
        """Without a feature table no condition can be added."""
        self.hint.setEnabled(available)
        self.hint.setToolTip("" if available else NO_TABLE_TIP)

    # -- the rows ------------------------------------------------------------- #
    def _sync(self) -> None:
        active = bool(self.conditions)
        for widget in (self.title, self.clear_button, self.count):
            widget.setVisible(active)
        self.hint.setVisible(not active)

    def _rebuild(self) -> None:
        while self.rows.count():
            widget = self.rows.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._edits = []
        for i, condition in enumerate(self.conditions):
            self.rows.addWidget(self._row(i, condition))
        self._sync()

    def _row(self, index: int, condition: Condition) -> QWidget:
        name = QLabel(condition.column)
        name.setStyleSheet("font-family:Consolas,monospace;")
        op = compact_button(condition.op, 34, "Click to change the comparison.")
        op.clicked.connect(lambda: self._cycle(index, op))
        edit = QLineEdit(f"{condition.value:g}")
        edit.setFixedWidth(96)
        edit.setFocusPolicy(Qt.ClickFocus)
        edit.setToolTip("Type a value; Enter applies it, Esc goes back.")
        edit.installEventFilter(self)
        edit.editingFinished.connect(lambda: self._edited(edit))
        self._edits.append(edit)
        remove = compact_button("x", 26, "Remove this condition.", danger=True)
        remove.clicked.connect(lambda: self.remove(index))

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(name, 1)
        layout.addWidget(op)
        layout.addWidget(edit)
        layout.addWidget(remove)
        for widget in (row, name):          # a click beside the controls returns the keys
            widget.installEventFilter(self)
        return row

    def _cycle(self, index: int, button: QPushButton) -> None:
        condition = self.conditions[index]
        op = OPS[(OPS.index(condition.op) + 1) % len(OPS)]
        self.conditions[index] = replace(condition, op=op)
        button.setText(op)
        self.changed.emit()
        self.done.emit()

    def _edited(self, edit: QLineEdit) -> None:
        """Apply a typed value; text that is not a number is put back."""
        if edit not in self._edits:                 # a row being removed
            return
        index = self._edits.index(edit)
        condition = self.conditions[index]
        text = edit.text().strip()
        if text == f"{condition.value:g}":
            return
        try:
            value = float(text.replace(",", "."))
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            edit.setText(f"{condition.value:g}")
            return
        self.conditions[index] = replace(condition, value=value)
        edit.setText(f"{value:g}")
        self.changed.emit()

    def eventFilter(self, obj, event):
        if obj not in self._edits:
            if event.type() == QEvent.MouseButtonRelease:
                self.done.emit()
        elif event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self._edited(obj)
                self.done.emit()
                return True
            if event.key() == Qt.Key_Escape:
                index = self._edits.index(obj)
                obj.setText(f"{self.conditions[index].value:g}")
                self.done.emit()
                return True
        return super().eventFilter(obj, event)
