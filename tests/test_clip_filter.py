"""Feature conditions on the annotation queue: the logic, and the metrics window that sets them."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from trackanno.annotate.clips import ClipStore
from trackanno.annotate.store import AnnotationStore
from trackanno.config import load_config
from trackanno.gui.clipfilter import (
    OPS,
    Condition,
    matching_ids,
    offered_ops,
    starting_value,
)


# --------------------------------------------------------------------------- #
# the logic
# --------------------------------------------------------------------------- #
def _table() -> pd.DataFrame:
    return pd.DataFrame({
        "inst_freq_hz": [9.0, 16.0, np.nan, 20.0],
        "inst_direction": [1.0, -1.0, -1.0, np.nan],
        "speed_mean": [4.0, 5.0, 12.0, 25.0],
        "inst_uncertain": [False, True, False, False],
        "note": ["a", "b", "c", "d"],
    }, index=pd.Index(["a", "b", "c", "d"], name="clip_id"))


def test_a_clip_passes_when_it_meets_every_condition() -> None:
    table = _table()
    assert matching_ids(table, [Condition("inst_freq_hz", ">=", 15)]) == {"b", "d"}
    assert matching_ids(table, [Condition("inst_direction", "==", -1)]) == {"b", "c"}
    between = [Condition("speed_mean", ">=", 5), Condition("speed_mean", "<=", 20)]
    assert matching_ids(table, between) == {"b", "c"}
    both = [Condition("inst_freq_hz", ">=", 15), Condition("inst_direction", "==", -1)]
    assert matching_ids(table, both) == {"b"}
    assert matching_ids(table, [Condition("inst_uncertain", "==", 1)]) == {"b"}
    assert matching_ids(table, []) == {"a", "b", "c", "d"}


def test_nan_a_missing_column_or_no_table_fails() -> None:
    table = _table()
    assert matching_ids(table, [Condition("inst_freq_hz", "<=", 100)]) == {"a", "b", "d"}
    assert matching_ids(table, [Condition("inst_direction", "<=", 100)]) == {"a", "b", "c"}
    assert matching_ids(table, [Condition("no_such_column", ">=", 0)]) == set()
    assert matching_ids(table, [Condition("note", ">=", 0)]) == set(), "text is not a number"
    assert matching_ids(None, [Condition("speed_mean", ">=", 0)]) == set()
    counts = table.assign(n=pd.array([1, None, 2, 3], dtype="Int64"))
    assert matching_ids(counts, [Condition("n", ">=", 2)]) == {"c", "d"}


def test_the_starting_value_and_the_comparisons_offered() -> None:
    assert starting_value(9.1, None) == 9.1
    assert starting_value(math.nan, pd.Series([1.0, 3.0, np.nan, 10.0])) == 3.0, "the median"
    assert math.isnan(starting_value(math.nan, pd.Series([np.nan])))
    assert math.isnan(starting_value(math.nan, None))
    assert offered_ops(-1.0) == (">=", "<=", "==")
    assert offered_ops(9.1) == (">=", "<=")
    assert offered_ops(math.nan) == (">=", "<=")
    assert Condition("inst_direction", "==", -1.0).label == "inst_direction == -1"
    assert Condition("inst_freq_hz", ">=", 9.0999999).label == "inst_freq_hz >= 9.1"


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def cfg(root):
    from fixtures import make_project

    return load_config(make_project(root))


@pytest.fixture(scope="module")
def store(cfg):
    store = ClipStore(cfg.paths.work_dir)
    yield store
    store.close()


@pytest.fixture
def window(app, cfg, store, tmp_path, monkeypatch):
    """A shown annotation window writing to a fresh CSV."""
    from fixtures import suggester_for
    from trackanno.gui.app import AnnotationWidget

    monkeypatch.setattr(cfg.paths, "csv", tmp_path / "annotations.csv")
    window = AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg), suggester_for(cfg))
    window.messages = []
    window.status_message.connect(lambda text, _timeout: window.messages.append(text))
    window.resize(1200, 820)
    window.show()
    window.viewer.pause()
    app.processEvents()
    yield window
    window.shutdown()
    window.close()


def _clip_id(window) -> str:
    return window._clip_ids[window.order[window.position]]


def _queue(window) -> set[str]:
    return {window._clip_ids[i] for i in window.order}


@pytest.fixture
def ids(window) -> list[str]:
    """The four clips in queue order; the first three have a row in the feature table."""
    assert len(window.order) == 4 and window.position == 0
    return [window._clip_ids[i] for i in window.order]


@pytest.fixture
def metrics(app, window, ids, monkeypatch):
    """The metrics window over a feature table without a row for the last clip."""
    table = pd.DataFrame({
        "clip_id": ids[:3], "movie_id": "synthetic", "f_start": 0,
        "inst_freq_hz": [9.1, 16.0, np.nan],
        "inst_direction": [1.0, -1.0, -1.0],
        "speed_mean": [150.0, 4.0, 12.0],
    })
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: table)
    window.metrics_box.setChecked(True)
    app.processEvents()
    return window.metrics_window


def _menu(app, metrics, column: str, pick: int | None = None) -> list[str]:
    """Right-click ``column``'s row; return the menu's entries and trigger entry ``pick``."""
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication

    table = metrics.table
    row = next(i for i in range(table.rowCount()) if table.item(i, 0).text() == column)
    seen: list[str] = []

    def answer() -> None:
        menu = QApplication.activePopupWidget()
        actions = [a for a in menu.actions() if not a.isSeparator()]
        seen.extend(a.text() for a in actions)
        if pick is not None:
            actions[pick].trigger()
        menu.close()

    QTimer.singleShot(0, answer)
    table.customContextMenuRequested.emit(table.visualItemRect(table.item(row, 0)).center())
    app.processEvents()
    return seen


def _op_button(panel, index: int):
    from qtpy.QtWidgets import QPushButton

    row = panel.rows.itemAt(index).widget()
    return next(b for b in row.findChildren(QPushButton) if b.text() in OPS)


def test_a_condition_from_the_menu_narrows_the_queue(app, window, metrics, ids) -> None:
    entries = _menu(app, metrics, "inst_freq_hz", pick=1)
    assert entries == ["pin to top", "only clips with inst_freq_hz >= 9.1",
                       "only clips with inst_freq_hz <= 9.1"]
    assert _queue(window) == {ids[0], ids[1]}, "NaN and no row fail"
    assert _clip_id(window) == ids[0], "the clip on screen meets it and stays"
    assert window.conditions_button.isVisible()
    assert window.conditions_button.text() == "where inst_freq_hz >= 9.1"
    panel = metrics.conditions
    assert panel.count.text() == "2 of 4 clips meet every condition"
    assert not panel.hint.isVisible() and panel.clear_button.isVisible()
    assert window.messages[-1] == "2 clips meet the feature conditions"
    assert _menu(app, metrics, "inst_direction")[-1] == "only clips with inst_direction == 1"

    panel._edits[0].setText("10")
    panel._edits[0].editingFinished.emit()
    app.processEvents()
    assert panel.conditions == [Condition("inst_freq_hz", ">=", 10.0)]
    assert _queue(window) == {ids[1]}
    assert _clip_id(window) == ids[1] and metrics.clip_id == ids[1], "the window follows"

    panel.add(Condition("inst_direction", "==", -1))
    app.processEvents()
    assert _queue(window) == {ids[1]}
    assert window.conditions_button.text() == "where 2 conditions"
    assert "inst_direction == -1" in window.conditions_button.toolTip()

    panel.remove(0)
    app.processEvents()
    assert _queue(window) == {ids[1], ids[2]}
    panel.clear()
    app.processEvents()
    assert _queue(window) == set(ids) and not window.conditions_button.isVisible()
    assert panel.hint.isVisible() and window.messages[-1] == "feature conditions cleared"


def test_two_conditions_on_one_column_make_a_range(app, window, metrics, ids) -> None:
    panel = metrics.conditions
    panel.add(Condition("speed_mean", ">=", 5))
    panel.add(Condition("speed_mean", "<=", 200))
    app.processEvents()
    assert _queue(window) == {ids[0], ids[2]}
    panel.add(Condition("speed_mean", "<=", 100))
    app.processEvents()
    assert len(panel.conditions) == 2, "the same comparison is replaced"
    assert _queue(window) == {ids[2]}

    _op_button(panel, 1).click()
    app.processEvents()
    assert panel.conditions[1] == Condition("speed_mean", "==", 100)
    assert window.order == [], "no clip has speed_mean == 100"


def test_an_empty_queue_says_why(app, window, metrics, ids) -> None:
    metrics.conditions.add(Condition("inst_freq_hz", ">=", 1000))
    app.processEvents()
    assert window.order == []
    assert window.counter.text() == "no clip meets the feature conditions"
    assert window.messages[-1] == "no clip meets the feature conditions"
    assert metrics.conditions.count.text() == "none of the 4 clips meets every condition"
    assert metrics.conditions.count.property("role") == "warning"
    window.next_clip()                              # nothing to move to, and no error
    metrics.conditions.remove(0)
    app.processEvents()
    assert _queue(window) == set(ids) and "clip 1 / 4" in window.counter.text()


def test_the_conditions_combine_with_the_movie_and_the_mode(app, window, metrics, ids) -> None:
    group = window.cfg.categories[0]
    for _ in range(2):                              # a pick labels the clip and moves on
        window.categories.toggle(group.name, group.options[0].name)
        app.processEvents()
    assert window.annotations.done_ids == {ids[0], ids[1]}

    metrics.conditions.add(Condition("inst_direction", "==", -1))
    window.movie_combo.setCurrentIndex(1)
    app.processEvents()
    assert _queue(window) == {ids[1], ids[2]}
    window.mode_combo.setCurrentIndex(window.mode_combo.findData("review"))
    app.processEvents()
    assert _queue(window) == {ids[1]}, "labelled and meeting the condition"
    metrics.conditions.add(Condition("inst_direction", "==", 1))
    app.processEvents()
    assert _queue(window) == {ids[0]}
    metrics.conditions.add(Condition("inst_freq_hz", ">=", 1000))
    app.processEvents()
    assert window.order == []
    assert window.counter.text() == "no clip meets the feature conditions"


def test_a_typed_value_takes_the_keys_until_enter(app, window, metrics, ids) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    metrics.conditions.add(Condition("speed_mean", ">=", 5))
    app.processEvents()
    edit = metrics.conditions._edits[0]
    metrics.activateWindow()                # a real click activates the window first
    QTest.mouseClick(edit, Qt.LeftButton)
    app.processEvents()
    assert edit.hasFocus(), "the value keeps the focus to be typed in"
    edit.selectAll()
    QTest.keyClicks(edit, "x")
    QTest.keyClick(edit, Qt.Key_Escape)
    app.processEvents()
    assert edit.text() == "5" and metrics.conditions.conditions[0].value == 5

    metrics.activateWindow()
    QTest.mouseClick(edit, Qt.LeftButton)
    app.processEvents()
    assert edit.hasFocus()
    edit.selectAll()
    QTest.keyClicks(edit, "100")
    QTest.keyClick(edit, Qt.Key_Return)
    app.processEvents()
    assert metrics.conditions.conditions[0].value == 100
    assert _queue(window) == {ids[0]}
    assert not edit.hasFocus() and window.hasFocus(), "the annotation page has the keys again"


def test_a_clip_without_a_row_starts_from_the_median(app, window, metrics, ids) -> None:
    window.position = 3
    window._load()
    app.processEvents()
    assert metrics.clip_id == ids[3]
    assert _menu(app, metrics, "speed_mean") == [
        "pin to top",
        "only clips with speed_mean >= 12 (median)",
        "only clips with speed_mean <= 12 (median)",
        "only clips with speed_mean == 12 (median)",
    ]


def test_a_right_click_does_not_plot_the_curve(app, window, metrics) -> None:
    from qtpy.QtCore import Qt, QTimer
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    def close_menu() -> None:
        popup = QApplication.activePopupWidget()
        if popup is not None:
            popup.close()

    table = metrics.table
    row = next(i for i in range(table.rowCount()) if table.item(i, 0).text() == "speed_mean")
    point = table.visualItemRect(table.item(row, 0)).center()
    QTimer.singleShot(0, close_menu)
    QTest.mouseClick(table.viewport(), Qt.RightButton, Qt.NoModifier, point)
    app.processEvents()
    assert metrics.picked == "" and not window.series_view.isVisible()


def test_without_a_feature_table_no_condition_can_be_added(app, window, monkeypatch) -> None:
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: None)
    window.metrics_box.setChecked(True)
    app.processEvents()
    metrics = window.metrics_window
    [action] = metrics.condition_menu("speed_mean").actions()
    assert not action.isEnabled() and "train the model" in action.toolTip()
    assert not metrics.conditions.hint.isEnabled()
    assert "train the model" in metrics.conditions.hint.toolTip()
    assert window._condition_ids() is None and not window.conditions_button.isVisible()
