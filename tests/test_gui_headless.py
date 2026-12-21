"""The annotation screen, built offscreen and driven with the calls a keypress makes."""

from __future__ import annotations

import time

import numpy as np
import pytest

from trackanno.annotate.clips import ClipStore
from trackanno.annotate.shapes import read_shapes
from trackanno.annotate.store import MARKS_COLUMN, AnnotationStore, decode_marks
from trackanno.config import load_config
from trackanno.view.overlay import build_clip_view, render_clip_rgb


@pytest.fixture(scope="module")
def cfg(root):
    from fixtures import make_project

    return load_config(make_project(root))


@pytest.fixture(scope="module")
def store(cfg):
    """The clip cache, opened once and closed on teardown so later suites can rewrite it."""
    store = ClipStore(cfg.paths.work_dir)
    yield store
    store.close()


@pytest.fixture
def window(app, cfg, store, tmp_path, monkeypatch):
    """A shown annotation window writing to a fresh CSV; ``window.messages`` collects status."""
    from fixtures import suggester_for
    from trackanno.gui.app import AnnotationWidget

    monkeypatch.setattr(cfg.paths, "csv", tmp_path / "annotations.csv")
    window = AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg), suggester_for(cfg))
    window.messages = []
    window.status_message.connect(lambda text, _timeout: window.messages.append(text))
    window.show()
    app.processEvents()
    yield window
    window.shutdown()
    window.close()


def _current_id(window) -> str:
    return window._clip_ids[window.order[window.position]]


# --------------------------------------------------------------------------- #
# the clip cache and the overlay
# --------------------------------------------------------------------------- #
def test_a_warm_clip_loads_fast(store) -> None:
    """Navigation is only instant if a cached clip is one contiguous read."""
    for i in range(min(5, len(store))):
        store.touch(i)
    times = []
    for i in range(min(10, len(store))):
        t0 = time.perf_counter()
        clip = store.clip(i)
        _ = int(clip[0, 0, 0])
        times.append((time.perf_counter() - t0) * 1000)
    assert np.median(times) < 50, f"warm clip load: {np.median(times):.1f} ms"


def test_the_overlay_marks_the_target_quickly(store, cfg) -> None:
    boxes = store.clip_boxes(0)
    assert len(boxes) > 0, "overlay geometry present"
    assert bool(boxes["is_target"].any()), "the target track is marked"
    t0 = time.perf_counter()
    render_clip_rgb(store.clip(0), boxes, cfg)
    overlay_ms = (time.perf_counter() - t0) * 1000
    assert overlay_ms < 250, f"overlay render: {overlay_ms:.0f} ms"


def test_the_view_modes_place_the_animal_where_they_promise(store) -> None:
    """`locked` is the exact centre on every frame; `centred` is one fixed position."""
    boxes = store.clip_boxes(0)
    clip0 = store.clip(0)
    locked = build_clip_view(boxes, clip0.shape[0], clip0.shape[1], mode="locked")
    offsets = []
    for t in range(clip0.shape[0]):
        box = locked.box(t)
        if box is None:
            continue
        x0, y0, side, _ = locked.source_rect(t)
        offsets.append(max(abs((box[0] + box[2]) / 2 - x0 - side / 2),
                           abs((box[1] + box[3]) / 2 - y0 - side / 2)))
    assert max(offsets) < 1e-9, f"locked view is off centre by {max(offsets):.4f} px"
    centred = build_clip_view(boxes, clip0.shape[0], clip0.shape[1]).centre
    assert bool(np.all(centred == centred[0]))


# --------------------------------------------------------------------------- #
# labelling
# --------------------------------------------------------------------------- #
def test_a_keypress_labels_the_clip_and_advances(app, cfg, store, window) -> None:
    group = cfg.categories[0]
    first_id = _current_id(window)
    assert len(window.order) == len(store), "navigation order populated"
    window.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    assert window.annotations.is_done(first_id)
    assert window.position == 1, "auto-advance moved on"
    row = window.annotations.get(first_id)
    assert row[group.name] == group.options[0].name
    assert all(row[c] not in (None, "") for c in
               ["movie_id", "source_file", "track_id", "f_start", "crop_x0", "scale"]), (
        "the reassociation columns are recorded")


def test_a_multi_tick_waits_for_the_single_pick(app, cfg, window) -> None:
    group = cfg.categories[0]
    multi = next(g for g in cfg.categories if g.is_multi)
    clip_id = _current_id(window)
    window.categories.toggle(multi.name, multi.options[0].name)
    app.processEvents()
    assert window.position == 0, "a multi-select tick does not advance"
    window.categories.toggle(group.name, group.options[-1].name)
    app.processEvents()
    assert window.annotations.is_done(clip_id) and window.position == 1

    window.previous_clip()
    app.processEvents()
    assert window.position == 0
    values = window.categories.values()
    assert values[group.name] == group.options[-1].name, "the single choice reloads"
    assert multi.options[0].name in values[multi.name], "the multi choice reloads"


def test_partial_input_is_not_saved_and_says_so(app, cfg, window) -> None:
    multi = next(g for g in cfg.categories if g.is_multi)
    clip_id = _current_id(window)
    window.categories.toggle(multi.name, multi.options[0].name)
    app.processEvents()
    window.next_clip()
    app.processEvents()
    assert not window.annotations.is_done(clip_id)
    assert any("not saved" in m for m in window.messages[-3:]), window.messages[-3:]


def test_next_unannotated_skips_labelled_clips(app, cfg, window) -> None:
    group = cfg.categories[0]
    for pos in (0, 1):
        window.position = pos
        window._load()
        window.categories.toggle(group.name, group.options[0].name)
        window._commit()
        app.processEvents()
    assert all(window.annotations.is_done(window._clip_ids[window.order[p]]) for p in (0, 1))
    window.position = 0
    window._load()
    window.next_unannotated()
    app.processEvents()
    assert window.position == 2
    assert not window.annotations.is_done(_current_id(window))


def test_an_unchanged_revisit_does_not_rewrite(app, cfg, window) -> None:
    group = cfg.categories[0]
    window.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    before = len(window.annotations._undo_stack)
    window.position = 0
    window._load()
    window.next_clip()
    app.processEvents()
    assert len(window.annotations._undo_stack) == before


def test_undo_removes_the_last_row(app, cfg, window) -> None:
    group = cfg.categories[0]
    window.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    n_before = len(window.annotations)
    window._undo()
    app.processEvents()
    assert len(window.annotations) == n_before - 1


def _mark(window, *frames: int) -> None:
    window.viewer.pause()
    for frame in frames:
        window.viewer.seek(frame)
        window.toggle_mark()


def test_marked_frames_are_saved_with_the_label_as_movie_frames(app, cfg, window) -> None:
    assert cfg.keys["mark_frame"] == ["f"]
    group = cfg.categories[0]
    clip_id = _current_id(window)
    start = int(window.store.meta(window.order[window.position])["f_start"])
    assert "no frames marked" in window.marks_label.text()
    _mark(window, 2, 7, 2, 11)                         # the second press unmarks 2
    assert window.viewer.canvas.marks == {7, 11}
    text = window.marks_label.text()
    assert ">8</a>" in text and ">12</a>" in text, "frames count from 1 on screen"
    window.categories.toggle(group.name, group.options[0].name)      # commits, moves on
    app.processEvents()
    assert decode_marks(window.annotations.get(clip_id)[MARKS_COLUMN]) == [start + 7, start + 11]
    assert window.viewer.canvas.marks == frozenset(), "the next clip starts unmarked"

    window.previous_clip()
    app.processEvents()
    assert window.viewer.canvas.marks == {7, 11}, "they come back with the clip"
    _mark(window, 7)
    window.next_clip()
    app.processEvents()
    assert decode_marks(window.annotations.get(clip_id)[MARKS_COLUMN]) == [start + 11]


def test_a_marked_frame_in_the_panel_goes_there_or_unmarks(app, window) -> None:
    start = int(window.store.meta(window.order[window.position])["f_start"])
    _mark(window, 3, 9)
    window.viewer.seek(0)
    window.marks_label.linkActivated.emit(f"seek:{start + 9}")
    assert window.viewer.frame == 9
    window.marks_label.linkActivated.emit(f"drop:{start + 3}")
    assert window.viewer.canvas.marks == {9}
    assert f"drop:{start + 3}" not in window.marks_label.text()
    window.marks_label.linkActivated.emit(f"drop:{start + 9}")
    assert "no frames marked" in window.marks_label.text()
    from qtpy.QtCore import Qt

    assert window.marks_label.focusPolicy() == Qt.NoFocus, "a click leaves the keys alone"


def test_marks_alone_wait_for_the_label(app, cfg, window) -> None:
    clip_id = _current_id(window)
    _mark(window, 3)
    window.next_clip()
    app.processEvents()
    assert not window.annotations.is_done(clip_id), "a required group is still unset"
    assert any("not saved" in m for m in window.messages[-3:]), window.messages[-3:]
    window.previous_clip()
    app.processEvents()
    _mark(window, 3)
    window._clear_current()
    assert window.viewer.canvas.marks == frozenset() and "no frames" in window.marks_label.text()


def test_a_marked_frame_is_framed_on_the_picture(app, window) -> None:
    window.viewer.pause()
    window.viewer.seek(4)
    app.processEvents()
    plain = _painted(window.viewer.canvas)
    window.toggle_mark()
    app.processEvents()
    marked = _painted(window.viewer.canvas)
    assert (marked != plain).any(), "the mark is drawn"
    window.viewer.seek(5)
    app.processEvents()
    assert window.viewer.canvas.marks == {4}


def test_a_reopened_window_resumes_on_an_unlabelled_clip(app, cfg, store, window) -> None:
    from fixtures import suggester_for
    from trackanno.gui.app import AnnotationWidget

    group = cfg.categories[0]
    for _ in range(2):
        window.categories.toggle(group.name, group.options[0].name)
        app.processEvents()
    reloaded = AnnotationStore(cfg.paths.csv, cfg)
    again = AnnotationWidget(cfg, store, reloaded, suggester_for(cfg))
    try:
        app.processEvents()
        assert not reloaded.is_done(_current_id(again))
    finally:
        again.shutdown()
        again.close()


# --------------------------------------------------------------------------- #
# the view
# --------------------------------------------------------------------------- #
def test_view_toggles_cycle_and_zoom(app, window) -> None:
    from trackanno.view.overlay import FOLLOW_MODES

    started = window.follow
    for _ in FOLLOW_MODES:
        window.cycle_follow()
        app.processEvents()
    assert window.follow == started, "cycling the view mode returns to the start"
    window.step_zoom(+1)
    window.step_zoom(+1)
    app.processEvents()
    assert window.zoom > 1.0, window.zoom
    window.set_zoom(1.0)
    window.context_box.setChecked(True)
    app.processEvents()
    window.context_box.setChecked(False)
    app.processEvents()


def _painted(canvas) -> np.ndarray:
    from qtpy.QtGui import QPixmap

    pixmap = QPixmap(canvas.size())
    canvas.render(pixmap)
    image = pixmap.toImage()
    raw = image.constBits().asstring(image.sizeInBytes())
    return np.frombuffer(raw, np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4)[..., :3]


def _marker_pixels(frame: np.ndarray) -> int:
    """Strongly amber pixels (BGRA order): the marker on a grayscale frame."""
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    return int(((r > 150) & (g > 90) & (r - b > 80) & (g - b > 40)).sum())


def test_the_marker_is_painted_over_the_frame(app, window) -> None:
    canvas = window.viewer.canvas
    canvas.resize(600, 600)
    window.overlay_box.setChecked(True)
    app.processEvents()
    with_marker = _marker_pixels(_painted(canvas))
    window.overlay_box.setChecked(False)
    app.processEvents()
    without_marker = _marker_pixels(_painted(canvas))
    assert with_marker > 50 and without_marker == 0, f"on={with_marker} off={without_marker}"
    assert window._clip.ndim == 3, f"the marker is not burned into the clip: {window._clip.shape}"


def test_the_contrast_window_repaints_the_clip(app, window) -> None:
    canvas = window.viewer.canvas
    canvas.resize(400, 400)
    window.viewer.pause()
    window.overlay_box.setChecked(False)
    app.processEvents()
    before = _painted(canvas).astype(float).mean()
    window.contrast.histogram.moved.emit(0.0, 60.0)
    app.processEvents()
    after = _painted(canvas).astype(float).mean()
    window.contrast.reset()
    window.overlay_box.setChecked(True)
    assert window.contrast.mode == "clip"
    assert after > before + 20, f"mean grey {before:.0f} -> {after:.0f}"


def test_the_contrast_bar_hides_and_is_remembered(app, window) -> None:
    from trackanno.gui.viewprefs import load_view

    window.contrast_box.setChecked(False)
    app.processEvents()
    assert not window.contrast.isVisible() and load_view()["show_contrast"] is False
    window.contrast_box.setChecked(True)
    app.processEvents()
    assert window.contrast.isVisible() and load_view()["show_contrast"] is True


def test_the_movie_name_hides_everywhere_and_is_remembered(app, cfg, window,
                                                          monkeypatch) -> None:
    from trackanno.gui.viewprefs import load_view

    monkeypatch.setattr("trackanno.gui.metrics.cached_clip_features", lambda cfg: None)
    window.metrics_box.setChecked(True)
    app.processEvents()
    shown = window.metadata._values["movie"]
    movie = str(window.store.meta(window.order[window.position])["movie_id"])
    assert shown.text() == movie and window.metrics_window.clip_label.isVisible()

    window.movie_box.setChecked(False)
    group = cfg.categories[0]
    window.categories.toggle(group.name, group.options[0].name)     # labels and advances
    window._undo()
    app.processEvents()
    assert shown.text() == "hidden" and load_view()["show_movie"] is False
    assert not window.metrics_window.clip_label.isVisible()
    assert window.messages and not [m for m in window.messages if movie in m]

    window.movie_box.setChecked(True)
    app.processEvents()
    assert shown.text() == movie and window.metrics_window.clip_label.isVisible()


def test_painting_keeps_up_with_playback(app, window) -> None:
    from qtpy.QtGui import QPixmap

    canvas = window.viewer.canvas
    canvas.resize(600, 600)
    window.overlay_box.setChecked(True)
    app.processEvents()
    times = []
    for i in range(30):
        canvas.set_frame(i % max(1, window._clip.shape[0]))
        t0 = time.perf_counter()
        canvas.render(QPixmap(canvas.size()))
        times.append((time.perf_counter() - t0) * 1000)
    assert np.median(times) < 20, f"canvas paint: {np.median(times):.1f} ms"


def test_the_notes_box_gives_focus_back(app, window) -> None:
    """A focused notes box eats every plain keypress, so Esc and Enter must release it."""
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent

    window._focus_notes()
    app.processEvents()
    assert window.notes.hasFocus(), "n focuses the notes box"
    window.notes.setText("a note")
    app.sendEvent(window.notes, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    app.processEvents()
    assert not window.notes.hasFocus(), "Esc releases it"
    assert window.notes.text() == "a note", "Esc keeps the typed text"

    window._focus_notes()
    app.processEvents()
    window.notes.returnPressed.emit()
    app.processEvents()
    assert not window.notes.hasFocus(), "Enter releases it"


# --------------------------------------------------------------------------- #
# failures and the suggester
# --------------------------------------------------------------------------- #
class _AlwaysAudit:
    ready = True

    def is_audit_clip(self, clip_id):
        return True

    def suggest(self, clip_id):
        return {}

    def status_line(self):
        return "model loaded"


def test_a_held_out_clip_explains_its_missing_suggestion(app, window, monkeypatch) -> None:
    import trackanno.gui.app as app_module

    window.viewer.pause()
    window.suggester = _AlwaysAudit()
    window._current_suggestion = {}
    assert window._why_no_suggestion("c0") == "", "silent by default"

    monkeypatch.setattr(app_module, "AUDIT_VISIBLE", True)
    note = window._why_no_suggestion("c0")
    assert "held out for audit" in note, note
    window._current_suggestion = {"behaviour": ("swimming", 0.9)}
    assert window._why_no_suggestion("c0") == "", "no note when a suggestion is shown"

    window.categories.set_suggestion({}, "held out for audit")
    app.processEvents()
    assert "held out" in window.categories.suggestion.text()
    window.categories.set_suggestion({}, "")
    caption = window.categories.suggestion
    assert caption.isHidden() or caption.text() == "", "the caption clears without one"


class _LockedCsv:
    """An annotation store whose every write fails like a CSV open in Excel."""

    path = None
    rows: dict = {}

    def _locked(self, *a, **k):
        raise PermissionError(13, "The process cannot access the file")

    record = clear = undo = _locked

    def get(self, _clip_id):
        return None

    def shapes_of(self, _clip_id):
        return []

    def missing_required(self, _values):
        return []

    @property
    def done_ids(self):
        return set()

    def __len__(self):
        return 0


def test_a_locked_csv_is_reported_not_fatal(app, cfg, window) -> None:
    window.viewer.pause()
    window.annotations = _LockedCsv()
    window.annotations.path = cfg.paths.csv
    group = cfg.categories[0]
    window.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    said = window.messages + [window._pending_message or ""]
    assert any("could not write" in m for m in said), said
    assert any("Excel" in m for m in said), "the hint names the likely cause"

    window._undo()
    app.processEvents()
    assert any("could not write" in m for m in window.messages), "undo survives it too"


def test_the_prefetcher_joins_before_the_store_closes(cfg) -> None:
    from trackanno.gui.prefetch import Prefetcher

    store = ClipStore(cfg.paths.work_dir)
    try:
        order = list(range(len(store)))
        for _ in range(30):
            prefetcher = Prefetcher(store, depth=8)
            prefetcher.around(order, 0)
            assert prefetcher.stop() is True, "stop() reports that it joined"
    finally:
        store.close()


def test_a_slot_exception_is_logged_not_fatal(app, monkeypatch, capsys) -> None:
    """The installed hook prints the traceback and shows it in the status bar."""
    import sys

    from qtpy.QtWidgets import QMainWindow

    from trackanno.gui.hub import install_excepthook

    window = QMainWindow()
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    install_excepthook(window)
    try:
        raise ValueError("boom")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert "ValueError: boom" in capsys.readouterr().err
    assert "boom" in window.statusBar().currentMessage()
    window.deleteLater()


# --------------------------------------------------------------------------- #
# drawn shapes
# --------------------------------------------------------------------------- #
def _at(window, fx: float, fy: float) -> tuple[float, float]:
    """The cache pixel at fractions ``fx``, ``fy`` of the visible square on screen."""
    sx, sy, side, _ = window.viewer.canvas._view.source_rect(window.viewer.frame)
    return sx + fx * side, sy + fy * side


def _mouse(window, kind: str, xy, button=None, held: bool = True) -> None:
    """Send a mouse event to the canvas at cache pixel ``xy`` of the frame on screen."""
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication

    canvas = window.viewer.canvas
    ox, oy, k, sx, sy = canvas._mapping()
    pos = QPointF(ox + (xy[0] - sx) * k, oy + (xy[1] - sy) * k)
    button = Qt.LeftButton if button is None else button
    kinds = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove,
             "release": QEvent.MouseButtonRelease}
    buttons = button if held and kind != "release" else Qt.NoButton
    event = QMouseEvent(kinds[kind], pos, canvas.mapToGlobal(pos),
                        Qt.NoButton if kind == "move" else button, buttons, Qt.NoModifier)
    QApplication.sendEvent(canvas, event)


def _tool(window, name: str) -> None:
    window.shapes_box.setChecked(True)
    window._pick_tool([t.name for t in window.cfg.shapes].index(name))


def _expected(window, t: int, xy) -> list[list[float]]:
    origin = window.store.origins(window.order[window.position])[t]
    return [[round(float(origin[0] + x / window._scale), 2),
             round(float(origin[1] + y / window._scale), 2)] for x, y in xy]


def test_shapes_are_saved_with_the_label_in_movie_frames_and_pixels(app, cfg, window) -> None:
    clip_id = _current_id(window)
    start = int(window.store.meta(window.order[window.position])["f_start"])
    window.set_zoom(2.0)
    window.follow_combo.setCurrentIndex(1)                    # locked: moves every frame
    window.viewer.play()
    window.viewer.seek(4)
    _tool(window, "point")
    point = _at(window, 0.3, 0.4)
    _mouse(window, "press", point)
    assert not window.viewer.is_playing, "drawing pauses the clip"
    window.viewer.seek(9)
    _tool(window, "line")
    ends = [_at(window, 0.2, 0.2), _at(window, 0.6, 0.35)]
    _mouse(window, "press", ends[0])
    _mouse(window, "move", ends[1])
    _mouse(window, "release", ends[1])
    _tool(window, "freehand")
    for i in range(6):
        _mouse(window, "move" if i else "press", _at(window, 0.2 + 0.1 * i, 0.7 + 0.02 * i))
    _mouse(window, "release", _at(window, 0.7, 0.8))
    assert sorted(window.viewer.canvas.shapes) == [4, 9]
    assert [kind for kind, *_ in window.viewer.canvas.shapes[9]] == ["line", "freehand"]

    group = cfg.categories[0]
    window.categories.toggle(group.name, group.options[0].name)      # commits, moves on
    app.processEvents()
    saved = window.annotations.shapes_of(clip_id)
    assert "shapes" not in window.annotations.get(clip_id), "not in the CSV"
    assert clip_id in read_shapes(window.annotations.shapes_path), "but in the shapes file"
    assert [(s["frame"], s["tool"]) for s in saved] == [
        (start + 4, "point"), (start + 9, "line"), (start + 9, "freehand")]
    window.previous_clip()
    app.processEvents()
    assert saved[0]["xy"] == _expected(window, 4, [point])
    assert saved[1]["xy"] == _expected(window, 9, ends)
    assert len(saved[2]["xy"]) >= 5

    window.follow_combo.setCurrentIndex(0)
    window.set_zoom(1.0)
    _, _, xy, *_ = window.viewer.canvas.shapes[9][0]
    assert np.allclose(xy, ends, atol=0.02 * window._scale), \
        "the view mode and zoom change the screen, not the shape"


def _zigzag(window, smoothing: float) -> tuple[np.ndarray, np.ndarray]:
    """Drag a zigzag of +-3 screen px across the picture; returns its points and the curve
    saved, both in screen px."""
    window.viewer.pause()
    _tool(window, "freehand")
    tool = window.cfg.shapes[window._tool_index]
    window.viewer.canvas.set_tool(tool.kind, tool.color, smoothing)
    ox, oy, k, sx, sy = window.viewer.canvas._mapping()
    x0, y0 = _at(window, 0.2, 0.5)
    pointer = np.array([(x0 + i * 4 / k, y0 + (3 if i % 2 else -3) / k) for i in range(60)])
    _mouse(window, "press", pointer[0])
    for xy in pointer[1:]:
        _mouse(window, "move", xy)
    _mouse(window, "release", pointer[-1])
    curve = np.asarray(window._shapes[-1]["xy"])
    t = window.viewer.frame
    cache = (curve - window._origins[t]) * window._scale
    return pointer * k, cache * k


def test_freehand_smoothing_trails_the_pointer_and_ends_where_it_was_let_go(app, window) -> None:
    pointer, raw = _zigzag(window, 0.0)
    assert np.ptp(raw[5:-5, 1]) > 5.5, "without smoothing the curve follows the pointer"
    pointer, smooth = _zigzag(window, 10.0)
    assert np.ptp(smooth[5:-5, 1]) < 0.25 * np.ptp(raw[5:-5, 1]), \
        "the string absorbs most jitter shorter than itself"
    assert np.allclose(smooth[0], pointer[0], atol=0.05), "it starts where it was pressed"
    assert np.allclose(smooth[-1], pointer[-1], atol=0.05), "and catches up on release"


def test_a_line_can_be_clicked_end_to_end_and_right_click_stops(app, window) -> None:
    from qtpy.QtCore import Qt

    window.viewer.pause()
    _tool(window, "line")
    a, b, c = _at(window, 0.3, 0.3), _at(window, 0.6, 0.3), _at(window, 0.4, 0.5)
    _mouse(window, "press", a)
    _mouse(window, "release", a)
    assert window._shapes == [], "a click without a drag waits for the other end"
    _mouse(window, "move", b, held=False)
    _mouse(window, "press", b)
    assert [s["kind"] for s in window._shapes] == ["line"]

    _mouse(window, "press", c)
    _mouse(window, "press", c, button=Qt.RightButton)
    assert len(window._shapes) == 1, "right click drops the half drawn line"
    _mouse(window, "press", c, button=Qt.RightButton)
    assert window._tool_index == -1 and window.viewer.canvas._tool is None
    _mouse(window, "press", c)
    assert len(window._shapes) == 1, "without a tool a click draws nothing"


def test_the_shapes_toggle_hides_the_tools_and_the_panel_deletes(app, cfg, window) -> None:
    window.viewer.pause()
    window.shapes_box.setChecked(False)
    assert not window.shape_tools.isVisible()
    window.cycle_tool()                                         # d shows them and picks one
    assert window.shapes_box.isChecked() and window.shape_tools.isVisible()
    assert window._tool_index == 0
    assert "no shapes drawn" in window.shapes_label.text()
    window.viewer.seek(3)
    _mouse(window, "press", _at(window, 0.3, 0.3))
    _mouse(window, "press", _at(window, 0.6, 0.5))
    assert window.shapes_label.text().count("drop:") == 2
    window.viewer.seek(0)
    window.shapes_label.linkActivated.emit("pick:0")
    assert window.viewer.frame == 3 and window._selected == 0, "goes there and selects it"
    assert "<b>" in window.shapes_label.text()
    kept = window._shapes[1]
    window.shapes_label.linkActivated.emit("drop:0")
    assert window._shapes == [kept]

    window.shapes_box.setChecked(False)
    assert window._tool_index == -1 and not window.viewer.canvas.show_shapes
    assert window.shapes_label.text() == "1 shape drawn, hidden"
    for _ in range(len(cfg.shapes) + 1):
        window.cycle_tool()
    assert window._tool_index == -1, "d steps through the tools, then none"


def test_shapes_alone_wait_for_the_label_and_clear_with_it(app, window) -> None:
    clip_id = _current_id(window)
    window.viewer.pause()
    _tool(window, "point")
    _mouse(window, "press", _at(window, 0.5, 0.5))
    window.next_clip()
    app.processEvents()
    assert not window.annotations.is_done(clip_id), "a required group is still unset"
    window.previous_clip()
    app.processEvents()
    _mouse(window, "press", _at(window, 0.5, 0.5))
    assert window._shapes
    window._clear_current()
    assert window._shapes == [] and window.viewer.canvas.shapes == {}


def _on_tool(window, name: str, button, hold_ms: int = 0) -> None:
    """Press a tool symbol, hold it ``hold_ms``, and let go."""
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    tools = window.shape_tools
    i = [t.name for t in window.cfg.shapes].index(name)
    pos = tools._cell(i).center()
    for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
        held = button if kind == QEvent.MouseButtonPress else Qt.NoButton
        QApplication.sendEvent(tools, QMouseEvent(kind, QPointF(pos), tools.mapToGlobal(pos),
                                                  button, held, Qt.NoModifier))
        if kind == QEvent.MouseButtonPress and hold_ms:
            QTest.qWait(hold_ms)


def test_holding_the_freehand_symbol_sets_its_smoothing(app, window) -> None:
    from qtpy.QtCore import Qt

    from trackanno.gui.viewprefs import load_tool_settings

    window.shapes_box.setChecked(True)
    window._pick_tool(-1)
    _on_tool(window, "point", Qt.LeftButton, hold_ms=600)
    assert window.shape_tools.popup is None, "a point has nothing to set"
    assert window.cfg.shapes[window._tool_index].name == "point", "so holding it picks it"

    _on_tool(window, "freehand", Qt.LeftButton, hold_ms=600)
    popup = window.shape_tools.popup
    assert popup is not None and popup.isVisible() and popup.slider is not None
    assert window.cfg.shapes[window._tool_index].name == "freehand", "holding picks the tool"
    popup.slider.setValue(25)
    assert window.viewer.canvas._smoothing == 25.0
    assert load_tool_settings()["freehand"]["smoothing"] == 25.0, "kept for this user"
    popup.slider.setValue(0)
    assert window.viewer.canvas._smoothing == 0.0
    popup.close()

    _on_tool(window, "freehand", Qt.LeftButton)
    assert window._tool_index == -1, "a quick click on the active tool still stops it"


def test_right_clicking_the_line_symbol_turns_its_arrow_on(app, window) -> None:
    from qtpy.QtCore import Qt

    from trackanno.gui.viewprefs import load_tool_settings

    window.viewer.pause()
    _tool(window, "line")
    ends = [_at(window, 0.3, 0.3), _at(window, 0.6, 0.5)]
    _mouse(window, "press", ends[0])
    _mouse(window, "move", ends[1])
    _mouse(window, "release", ends[1])
    t = window.viewer.frame
    assert window.viewer.canvas.shapes[t][-1][3] is False

    _on_tool(window, "line", Qt.RightButton)
    popup = window.shape_tools.popup
    assert popup is not None and popup.arrow is not None and popup.slider is None
    popup.arrow.setChecked(True)
    popup.close()
    assert window.viewer.canvas.shapes[t][-1][3] is True, "lines drawn already get the arrow"
    assert window.viewer.canvas._arrow is True, "and so does the next one"
    assert load_tool_settings()["line"]["arrow"] is True
    assert np.allclose(window._shapes[-1]["xy"], _expected(window, t, ends), atol=0.005), (
        "the data keeps its order")
    _on_tool(window, "line", Qt.RightButton)
    window.shape_tools.popup.arrow.setChecked(False)
    window.shape_tools.popup.close()


def test_a_shape_is_selected_by_clicking_and_deleted_with_delete(app, cfg, window) -> None:
    group = cfg.categories[0]
    window.viewer.pause()
    window.viewer.seek(5)
    _tool(window, "line")
    a, b = _at(window, 0.2, 0.3), _at(window, 0.7, 0.3)
    _mouse(window, "press", a)
    _mouse(window, "move", b)
    _mouse(window, "release", b)
    assert window._selected == 0, "a new shape is selected"
    _tool(window, "point")
    _mouse(window, "press", _at(window, 0.5, 0.7))
    assert window._selected == 1 and window.viewer.canvas.selected == 1

    window._pick_tool(-1)
    _mouse(window, "press", _at(window, 0.45, 0.31))            # near the line, off its ends
    assert window._selected == 0, "a click near a shape selects it"
    _mouse(window, "press", _at(window, 0.45, 0.5))
    assert window._selected is None, "a click on nothing drops the selection"

    _mouse(window, "press", _at(window, 0.5, 0.7))
    assert window._selected == 1
    window.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    window.previous_clip()
    app.processEvents()
    window.viewer.pause()
    window.viewer.seek(5)
    _mouse(window, "press", _at(window, 0.5, 0.7))
    assert window._selected == 1
    window.delete_selected_shape()
    assert [s["kind"] for s in window._shapes] == ["line"] and window._selected is None
    assert window.annotations.is_done(_current_id(window))

    _mouse(window, "press", _at(window, 0.45, 0.3))
    assert window._selected == 0
    window._clear_current()                                    # Backspace
    assert window._shapes == [], "with a shape selected, Backspace deletes the shape"
    assert window.categories.values()[group.name], "and leaves the label alone"

    _tool(window, "point")
    _mouse(window, "press", _at(window, 0.5, 0.5))
    assert window._selected == 0
    window.viewer.seek(6)
    assert window._selected is None, "leaving its frame drops the selection"
    window.delete_selected_shape()
    assert len(window._shapes) == 1, "and Delete then does nothing"
