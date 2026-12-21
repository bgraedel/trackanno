"""The metrics window and the plot under the clip, built offscreen on a pose project."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from trackanno.annotate.clips import ClipStore
from trackanno.annotate.store import AnnotationStore
from trackanno.config import load_config
from trackanno.measure import instantaneous as inst


@pytest.fixture(scope="module")
def cfg(root):
    from fixtures import make_project

    return load_config(make_project(root, pose=True))


@pytest.fixture(scope="module")
def store(cfg):
    store = ClipStore(cfg.paths.work_dir)
    yield store
    store.close()


@pytest.fixture
def window(app, cfg, store, tmp_path, monkeypatch):
    """A shown annotation window with the kymograph on, writing to a fresh CSV."""
    from fixtures import suggester_for
    from trackanno.gui.app import AnnotationWidget
    from trackanno.gui.viewprefs import save_view

    save_view(show_kymograph=True)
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


def _feature_table(clip_id: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "clip_id": clip_id, "movie_id": "synthetic", "f_start": 0,
        "inst_freq_hz": 9.1, "wave_freq_hz": 9.0, "body_rotation_speed": 0.2,
        "speed_mean": 150.0, "wave_angular_amp": 0.68, "straightness": 0.93,
    }])


@pytest.fixture
def metrics(app, window, monkeypatch):
    """The metrics window over a feature table for the clip on screen."""
    table = _feature_table(_clip_id(window))
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: table)
    window.metrics_box.setChecked(True)
    app.processEvents()
    return window.metrics_window


def _click_row(app, metrics, column: str) -> int:
    """Click ``column``'s row of the table; returns the row."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    table = metrics.table
    row = next(i for i in range(table.rowCount()) if table.item(i, 0).text() == column)
    point = table.visualItemRect(table.item(row, 0)).center()
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    return row


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #
def test_the_metrics_window_lists_the_clips_values(app, window, metrics) -> None:
    assert metrics.isVisible() and metrics.clip_id == _clip_id(window)
    assert not metrics.message.isVisible()
    shown = metrics.metric_rows()
    assert shown["straightness"] == "0.93" and shown["speed_mean"] == "150"
    assert "movie_id" not in shown and "f_start" not in shown
    row = next(i for i in range(metrics.table.rowCount())
               if metrics.table.item(i, 0).text() == "straightness")
    assert "straight path" in metrics.table.item(row, 0).toolTip(), "hover says what it is"

    metrics.filter.setText("wave_")
    visible = [metrics.table.item(i, 0).text() for i in range(metrics.table.rowCount())
               if not metrics.table.isRowHidden(i)]
    assert visible == ["wave_freq_hz", "wave_angular_amp"]

    window.next_clip()
    app.processEvents()
    assert metrics.clip_id == _clip_id(window), "it follows the clip"
    assert "has no row" in metrics.message.text()
    window.metrics_box.setChecked(False)
    app.processEvents()
    assert not metrics.isVisible()


def test_without_a_feature_table_the_window_says_so(app, window, monkeypatch) -> None:
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: None)
    window.metrics_box.setChecked(True)
    app.processEvents()
    metrics = window.metrics_window
    assert "train the model on the Model page" in metrics.message.text()
    shown = metrics.metric_rows()
    assert "speed_mean" in shown and "inst_freq_hz" in shown and "straightness" not in shown
    assert set(shown.values()) == {"-"}, "no values without a table"
    _click_row(app, metrics, "speed_mean")
    assert window.series_view.isVisible() and window.series_view.mode == "curve"
    assert np.isfinite(window.series_view.curve.values).any(), "the curve opens anyway"


def test_the_window_reads_a_retrained_table(app, window, metrics, monkeypatch) -> None:
    assert metrics.metric_rows()["body_rotation_speed"] == "0.2"
    table = _feature_table(_clip_id(window)).assign(body_rotation_speed=0.5)
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: table)
    window._sync_metrics()
    assert metrics.metric_rows()["body_rotation_speed"] == "0.2", "same files: not read again"
    monkeypatch.setattr("trackanno.gui.metrics._table_stamp", lambda cfg: ("retrained",))
    window._sync_metrics()
    assert metrics.metric_rows()["body_rotation_speed"] == "0.5"


# --------------------------------------------------------------------------- #
# the plot under the clip
# --------------------------------------------------------------------------- #
def test_a_row_with_a_curve_plots_it_in_place_of_the_kymograph(app, window, metrics) -> None:
    from qtpy.QtCore import Qt

    from trackanno.gui.theme import tokens

    assert window.kymo_view.isVisible() and not window.series_view.isVisible()
    row = _click_row(app, metrics, "speed_mean")
    view = window.series_view
    assert view.isVisible() and not window.kymo_view.isVisible()
    assert view.mode == "curve" and view.column == "speed_mean"
    assert view.curve.unit == "px/s" and np.isfinite(view.curve.values).any()
    assert view.clip_value == 150.0, "the table value is drawn as the dashed line"
    assert metrics.picked == "speed_mean"
    assert metrics.table.item(row, 0).background().color().name() == tokens()["accent_soft"].lower()
    view.grab()                                    # paints without error

    _click_row(app, metrics, "speed_mean")
    assert window.kymo_view.isVisible() and not view.isVisible(), "clicked again: kymograph"
    assert metrics.picked == ""
    assert metrics.table.item(row, 0).background().style() == Qt.NoBrush


def test_the_frequency_row_opens_the_spectrogram(app, window, metrics) -> None:
    _click_row(app, metrics, "inst_freq_hz")
    view = window.series_view
    assert view.isVisible() and view.mode == "spectrogram"
    assert view.power.power.shape == (50, inst.N_FREQS) and not view.power.cone[0].any()
    assert np.isfinite(view.curve.values).any() and view.curve.column == "inst_freq_hz"
    assert view.clip_value == pytest.approx(9.1)
    view.grab()

    view.back.click()
    app.processEvents()
    assert window.kymo_view.isVisible() and not view.isVisible() and metrics.picked == ""


def test_rows_without_a_curve_are_not_clickable(app, window, metrics) -> None:
    for column in ("straightness", "wave_freq_hz"):
        row = _click_row(app, metrics, column)
        assert not window.series_view.isVisible() and metrics.picked == ""
        assert metrics.table.item(row, 0).icon().isNull()
    row = _click_row(app, metrics, "speed_mean")
    assert not metrics.table.item(row, 0).icon().isNull() and window.series_view.isVisible()


def test_the_plot_follows_the_clip(app, window, metrics) -> None:
    metrics.pick("speed_mean")
    app.processEvents()
    window.next_clip()
    app.processEvents()
    meta = window.store.meta(window.order[window.position])
    view = window.series_view
    assert view.column == "speed_mean" and view.isVisible()
    expected = window._series_source(str(meta["movie_id"])).curve(
        "speed_mean", int(meta["track_id"]), int(meta["f_start"]), int(meta["f_end"]))
    assert np.array_equal(view.curve.frames, np.arange(meta["f_start"], meta["f_end"]))
    assert np.array_equal(view.curve.values, expected.values, equal_nan=True)
    assert math.isnan(view.clip_value), "the table has no row for this clip"


def test_a_missing_series_is_said_on_the_plot(app, window, metrics, monkeypatch) -> None:
    def missing(_movie_id):
        raise ValueError("no tracks.parquet for this movie")

    monkeypatch.setattr(window, "_series_source", missing)
    metrics.pick("speed_mean")
    app.processEvents()
    view = window.series_view
    assert view.isVisible() and view.mode == "message"
    assert view.message == "no tracks.parquet for this movie"
    assert any("no curve for speed_mean" in m for m in window.messages)


def test_the_show_menu_hides_the_kymograph(app, window, metrics) -> None:
    from trackanno.gui.viewprefs import load_view

    window.kymo_box.setChecked(False)
    app.processEvents()
    assert not window.under_clip.isVisible() and load_view()["show_kymograph"] is False
    metrics.pick("speed_mean")
    app.processEvents()
    assert window.series_view.isVisible() and window.series_view.back.text() == "close"
    metrics.pick("speed_mean")
    app.processEvents()
    assert not window.under_clip.isVisible()
    window.kymo_box.setChecked(True)
    app.processEvents()
    assert window.kymo_view.isVisible() and load_view()["show_kymograph"] is True


def test_a_box_only_project_plots_box_columns_only(app, root, tmp_path, monkeypatch) -> None:
    from fixtures import make_project

    from fixtures import suggester_for

    from trackanno.gui.app import AnnotationWidget

    plain = load_config(make_project(root))
    plain.paths.csv = tmp_path / "plain.csv"
    store = ClipStore(plain.paths.work_dir)
    window = AnnotationWidget(plain, store, AnnotationStore(plain.paths.csv, plain),
                              suggester_for(plain))
    table = _feature_table(_clip_id(window))
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: table)
    try:
        window.resize(1200, 820)
        window.show()
        app.processEvents()
        window.metrics_box.setChecked(True)
        app.processEvents()
        metrics = window.metrics_window
        _click_row(app, metrics, "inst_freq_hz")
        assert not window.series_view.isVisible()
        _click_row(app, metrics, "speed_mean")
        assert window.series_view.isVisible() and window.series_view.mode == "curve"
        assert window.series_view.back.text() == "close", "no kymograph to go back to"
    finally:
        window.shutdown()
        window.close()
        store.close()


# --------------------------------------------------------------------------- #
# keys
# --------------------------------------------------------------------------- #
def test_the_keys_step_frames_and_open_the_window(app, window, monkeypatch) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: None)

    def press(key) -> None:
        QTest.keyClick(window, key)
        app.processEvents()

    window.activateWindow()
    window.setFocus()
    for key in (Qt.Key_Period, Qt.Key_Period, Qt.Key_Comma):
        press(key)
    assert window.viewer.frame == 1 and not window.viewer.is_playing

    press(Qt.Key_M)
    metrics = window.metrics_window
    assert metrics.isVisible()
    metrics.activateWindow()                # a real click activates the window first
    QTest.mouseClick(metrics.filter, Qt.LeftButton)
    app.processEvents()
    assert metrics.filter.hasFocus(), "the filter keeps the focus to be typed in"
    QTest.keyClick(metrics.filter, Qt.Key_Escape)
    app.processEvents()
    press(Qt.Key_M)
    assert not metrics.isVisible(), "the annotation page has the keys again"


def test_a_category_key_takes_a_navigation_key(tmp_path) -> None:
    from trackanno.project import create_project, write_config

    path = create_project(tmp_path / "keys")
    group = {"name": "behaviour", "type": "single", "required": True,
             "options": [{"name": "motile", "key": "m", "color": "#4C9F70"}]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_config(path, {}, categories=[group])
    with pytest.warns(UserWarning, match="keys.metrics"):
        cfg = load_config(path)
    assert cfg.keys["metrics"] == []
    assert cfg.categories[0].options[0].key == "m"
    assert cfg.keys["frame_next"] == ["."], "other bindings stay"

def test_a_pinned_column_stays_at_the_top_for_this_user(
        app, window, monkeypatch, tmp_path) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from trackanno.gui.metrics import MetricsWindow
    from trackanno.gui.viewprefs import load_pins

    monkeypatch.setenv("TRACKANNO_STATE_DIR", str(tmp_path / "state"))
    table = _feature_table(_clip_id(window))
    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: table)
    window.metrics_box.setChecked(True)
    app.processEvents()
    metrics = window.metrics_window
    assert metrics.pinned() == [] and not metrics.pinned_table.isVisible()

    menu = metrics.row_menu("straightness")
    assert menu.actions()[0].text() == "pin to top" and menu.actions()[1].isSeparator()
    menu.actions()[0].trigger()
    metrics.pin("speed_mean")
    assert metrics.pinned() == ["straightness", "speed_mean"] == load_pins()
    pinned = metrics.pinned_table
    assert pinned.isVisible() and metrics.pinned_title.isVisible()
    assert [pinned.item(i, 0).text() for i in range(pinned.rowCount())] == \
        ["straightness", "speed_mean"]
    assert pinned.item(0, 1).text() == "0.93", "with the clip's value"
    names = [metrics.table.item(i, 0).text() for i in range(metrics.table.rowCount())]
    assert "straightness" not in names and "wave_freq_hz" in names
    assert metrics.metric_rows()["straightness"] == "0.93"
    metrics.filter.setText("wave_")
    assert pinned.rowCount() == 2 and not pinned.isRowHidden(0), "the filter leaves them"
    assert MetricsWindow(window.cfg, window).pinned() == ["straightness", "speed_mean"], \
        "kept for the next window"

    window.next_clip()
    app.processEvents()
    assert [pinned.item(i, 1).text() for i in range(2)] == ["-", "-"], "it follows the clip"
    assert metrics.row_menu("straightness").actions()[0].text() == "unpin"
    point = pinned.visualItemRect(pinned.item(0, 2)).center()
    QTest.mouseClick(pinned.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    assert metrics.pinned() == ["speed_mean"] == load_pins()
    _click = pinned.visualItemRect(pinned.item(0, 0)).center()
    QTest.mouseClick(pinned.viewport(), Qt.LeftButton, Qt.NoModifier, _click)
    app.processEvents()
    assert metrics.picked == "speed_mean", "a pinned row plots its curve"
    metrics.unpin("speed_mean")
    assert not pinned.isVisible() and load_pins() == []
