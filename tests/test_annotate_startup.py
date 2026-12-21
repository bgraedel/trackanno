"""Opening the annotation screen: overlay rows read per clip, files opened off the UI thread."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trackanno.annotate import boxes as boxes_module
from trackanno.annotate.boxes import (
    BOXES_FILE, LEGACY_BOXES_FILE, needs_upgrade, upgrade_movie, write_box_file,
)
from trackanno.annotate.clips import ClipStore

FRAMES, SIZE = 4, 8


def _movie(work: Path, name: str, n: int, boxes: pd.DataFrame | None,
           legacy: bool = False) -> None:
    """A consistent hand-made movie cache of ``n`` clips, with ``boxes`` as its overlay rows."""
    movie = work / name
    movie.mkdir(parents=True)
    header = {"n_clips": n, "frames": FRAMES, "size": SIZE, "dtype": "uint8",
              "movie": {"height": 64, "width": 64, "fps": 100.0}}
    (movie / "cache.json").write_text(json.dumps(header), encoding="utf-8")
    (movie / "clips.dat").write_bytes(b"\0" * (n * FRAMES * SIZE * SIZE))
    pd.DataFrame({
        "row": range(n), "clip_id": [f"{name}__t{i:04d}__f000000" for i in range(n)],
        "movie_id": [name] * n, "track_id": range(n),
        "f_start": [0] * n, "f_end": [FRAMES] * n,
        "crop_x0": [0] * n, "crop_y0": [0] * n, "crop_w": [SIZE] * n,
        "crop_h": [SIZE] * n, "scale": [1.0] * n, "n_present": [FRAMES] * n,
        "mean_conf": [0.9] * n,
    }).to_parquet(movie / "clips.parquet", index=False)
    if boxes is not None and legacy:
        boxes.to_parquet(movie / LEGACY_BOXES_FILE, index=False)
    elif boxes is not None:
        write_box_file(boxes, movie / BOXES_FILE)


def _boxes(n: int, seed: int, shuffle: bool = False) -> pd.DataFrame:
    """Two detections per clip frame, the first the target; rows shuffled if asked."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n, dtype=np.int32), FRAMES * 2)
    frame = pd.DataFrame({
        "row": rows,
        "t": np.tile(np.repeat(np.arange(FRAMES, dtype=np.int16), 2), n),
        "track_id": rng.integers(0, 50, rows.size).astype(np.int32),
        "is_target": np.tile([True, False], n * FRAMES),
        "x1": rng.random(rows.size), "y1": rng.random(rows.size),
        "x2": rng.random(rows.size), "y2": rng.random(rows.size),
        "conf": rng.random(rows.size),
    })
    return frame.sample(frac=1.0, random_state=seed) if shuffle else frame


def _expected(boxes: pd.DataFrame, row: int) -> pd.DataFrame:
    """A clip's overlay rows as the store promises them: file order, without ``row``."""
    picked = boxes[boxes["row"] == row]
    if picked.empty:
        return pd.DataFrame()
    return picked.drop(columns="row").reset_index(drop=True)


def _all_match(store: ClipStore, tables: dict[str, pd.DataFrame]) -> None:
    for i in range(len(store)):
        meta = store.meta(i)
        expected = _expected(tables[str(meta["movie_id"])], int(meta["row"]))
        pd.testing.assert_frame_equal(store.clip_boxes(i), expected)


def _until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def batches(monkeypatch) -> list[tuple[str, int]]:
    """(movie, batch) for every per-clip batch read."""
    seen: list[tuple[str, int]] = []
    real = boxes_module.ipc.open_file

    class Recording:
        def __init__(self, source, movie):
            self._reader, self._movie = real(source), movie

        def __getattr__(self, name):
            return getattr(self._reader, name)

        def get_batch(self, i):
            seen.append((self._movie, i))
            return self._reader.get_batch(i)

    real_init = boxes_module._ClipFile.__init__

    def init(self, path):
        movie = Path(path).parent.name
        monkeypatch.setattr(boxes_module.ipc, "open_file",
                            lambda source: Recording(source, movie))
        try:
            real_init(self, path)
        finally:
            monkeypatch.setattr(boxes_module.ipc, "open_file", real)

    monkeypatch.setattr(boxes_module._ClipFile, "__init__", init)
    return seen


# --------------------------------------------------------------------------- #
# the per-clip layout
# --------------------------------------------------------------------------- #
def test_one_clip_costs_one_batch_read(tmp_path: Path, batches) -> None:
    work = tmp_path / "work"
    a, b = _boxes(3, 1), _boxes(5, 2)
    _movie(work, "movie_a", 3, a)
    _movie(work, "movie_b", 5, b)

    store = ClipStore(work)
    assert batches == [] and store.overlays._sources == {}, "opening reads no overlay"
    index = store.index_of("movie_b__t0002__f000000")
    pd.testing.assert_frame_equal(store.clip_boxes(index), _expected(b, 2))
    assert batches == [("movie_b", 2)], "only the shown clip is read"

    _all_match(store, {"movie_a": a, "movie_b": b})
    _all_match(store, {"movie_a": a, "movie_b": b})
    assert len(batches) == len(store), "each clip is read once, then cached"
    store.close()


def test_unsorted_rows_keep_their_order_within_a_clip(tmp_path: Path) -> None:
    work = tmp_path / "work"
    current, legacy = _boxes(6, 3, shuffle=True), _boxes(4, 5, shuffle=True)
    _movie(work, "movie_a", 6, current)
    _movie(work, "movie_b", 4, legacy, legacy=True)
    store = ClipStore(work)
    _all_match(store, {"movie_a": current, "movie_b": legacy})
    store.close()


def test_clips_without_overlay_rows_show_no_boxes(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, None)
    _movie(work, "movie_b", 3, _boxes(3, 4).query("row == 1"))
    _movie(work, "movie_c", 3, _boxes(3, 4).query("row == 1"), legacy=True)
    store = ClipStore(work)
    for clip_id in ("movie_a__t0000__f000000", "movie_b__t0000__f000000",
                    "movie_b__t0002__f000000", "movie_c__t0002__f000000"):
        frame = store.clip_boxes(store.index_of(clip_id))
        assert frame.empty and list(frame.columns) == [], clip_id
    assert len(store.clip_boxes(store.index_of("movie_b__t0001__f000000"))) == FRAMES * 2
    store.close()


def test_an_unreadable_overlay_file_is_reported_once(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, _boxes(2, 1))
    (work / "movie_a" / BOXES_FILE).write_bytes(b"not an arrow file")
    opened: list[Path] = []
    real = boxes_module._current_file
    monkeypatch.setattr(boxes_module, "_current_file",
                        lambda movie_dir: opened.append(movie_dir) or real(movie_dir))
    store = ClipStore(work)
    for i in range(len(store)):
        frame = store.clip_boxes(i)
        assert frame.empty
    assert len(opened) == 1, "a failure is remembered, not retried per clip"
    assert "movie_a" in store.overlays._problems
    assert store.overlays.problem("movie_a"), "the reason is kept for the status line"
    store.close()


def test_a_newer_older_layout_file_wins(tmp_path: Path) -> None:
    """An older trackanno re-cutting a movie writes only the parquet file."""
    work = tmp_path / "work"
    stale, fresh = _boxes(2, 1), _boxes(2, 2)
    _movie(work, "movie_a", 2, stale)
    fresh.to_parquet(work / "movie_a" / LEGACY_BOXES_FILE, index=False)
    later = (work / "movie_a" / BOXES_FILE).stat().st_mtime + 5
    os.utime(work / "movie_a" / LEGACY_BOXES_FILE, (later, later))
    store = ClipStore(work)
    _all_match(store, {"movie_a": fresh})
    assert needs_upgrade(work / "movie_a")
    store.close()


def test_closing_the_store_lets_the_file_be_replaced(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, _boxes(2, 1))
    store = ClipStore(work)
    store.clip_boxes(0)
    store.close()
    write_box_file(_boxes(2, 9), tmp_path / "other")
    os.replace(tmp_path / "other", work / "movie_a" / BOXES_FILE)


def test_the_prefetcher_touches_every_clip_before_reading_overlays() -> None:
    from trackanno.gui.prefetch import Prefetcher

    calls: list[tuple[str, int]] = []
    done = threading.Event()

    class Store:
        def touch(self, index):
            calls.append(("touch", index))

        def warm_boxes(self, index):
            calls.append(("boxes", index))
            if index == 3:
                done.set()

    prefetcher = Prefetcher(Store(), depth=3)
    prefetcher.around([0, 1, 2, 3], 0)
    assert done.wait(5)
    assert prefetcher.stop() is True
    assert calls == [("touch", 1), ("touch", 2), ("touch", 3),
                     ("boxes", 1), ("boxes", 2), ("boxes", 3)]


def test_the_prefetcher_reads_upcoming_clips(tmp_path: Path, batches) -> None:
    from trackanno.gui.prefetch import Prefetcher

    work = tmp_path / "work"
    for k in range(3):
        _movie(work, f"movie_{k}", 2, _boxes(2, k))
    store = ClipStore(work)
    prefetcher = Prefetcher(store, depth=8)
    prefetcher.around(list(range(len(store))), 0)
    assert _until(lambda: len(batches) == len(store) - 1)
    assert prefetcher.stop() is True
    before = len(batches)
    store.clip_boxes(len(store) - 1)
    assert len(batches) == before, "a prefetched clip is not read again"
    store.close()


# --------------------------------------------------------------------------- #
# the older single-table layout
# --------------------------------------------------------------------------- #
def test_an_older_table_loads_in_the_background(tmp_path: Path) -> None:
    work = tmp_path / "work"
    table = _boxes(3, 1)
    _movie(work, "movie_a", 3, table, legacy=True)
    store = ClipStore(work)
    arrived = threading.Event()
    store.overlays.on_ready = lambda movie: arrived.set()
    assert store.clip_boxes(1, wait=False) is None, "the caller does not wait"
    assert store.overlays.is_legacy("movie_a")
    assert arrived.wait(10)
    pd.testing.assert_frame_equal(store.clip_boxes(1, wait=False), _expected(table, 1))
    store.close()


def test_a_newer_request_stops_an_older_read(tmp_path: Path, monkeypatch) -> None:
    import pyarrow.parquet as pq

    work = tmp_path / "work"
    tables = {f"movie_{k}": _boxes(2, k) for k in range(2)}
    for name, table in tables.items():
        _movie(work, name, 2, table, legacy=True)
    monkeypatch.setattr(boxes_module, "LEGACY_COLUMNS_PER_READ", 1)
    entered, release = threading.Event(), threading.Event()
    real = pq.ParquetFile.read_row_group

    def slow(self, *args, **kwargs):
        entered.set()
        release.wait(10)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", slow)
    store = ClipStore(work)
    ready: list[str] = []
    store.overlays.on_ready = ready.append
    first = store.index_of("movie_0__t0000__f000000")
    second = store.index_of("movie_1__t0000__f000000")
    assert store.clip_boxes(first, wait=False) is None
    assert entered.wait(10)
    assert store.clip_boxes(second, wait=False) is None   # the annotator moved on
    release.set()
    assert _until(lambda: ready == ["movie_1"])
    assert list(store.overlays._tables) == ["movie_1"], "the older read was dropped"
    store.close()


def test_at_most_a_few_older_tables_stay_in_memory(tmp_path: Path) -> None:
    work = tmp_path / "work"
    n = boxes_module.LEGACY_TABLES + 2
    for k in range(n):
        _movie(work, f"movie_{k}", 1, _boxes(1, k), legacy=True)
    store = ClipStore(work)
    for i in range(len(store)):
        store.clip_boxes(i)
        assert len(store.overlays._tables) <= boxes_module.LEGACY_TABLES
    store.close()


def test_a_close_stops_the_background_read(tmp_path: Path, monkeypatch) -> None:
    import pyarrow.parquet as pq

    work = tmp_path / "work"
    _movie(work, "movie_a", 2, _boxes(2, 1), legacy=True)
    monkeypatch.setattr(boxes_module, "LEGACY_COLUMNS_PER_READ", 1)
    entered = threading.Event()
    real = pq.ParquetFile.read_row_group

    def slow(self, *args, **kwargs):
        entered.set()
        time.sleep(0.2)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", slow)
    store = ClipStore(work)
    store.clip_boxes(0, wait=False)
    assert entered.wait(10)
    store.close()
    assert not store.overlays._loader.is_alive(), "close waits for the read to stop"
    os.replace(work / "movie_a" / LEGACY_BOXES_FILE, tmp_path / "moved")


def test_the_upgrade_rewrites_older_tables_per_clip(tmp_path: Path, capsys) -> None:
    work = tmp_path / "work"
    tables = {"movie_a": _boxes(5, 1), "movie_b": _boxes(4, 2, shuffle=True)}
    for name, table in tables.items():
        _movie(work, name, len(table["row"].unique()), table, legacy=True)
    _movie(work, "movie_c", 2, _boxes(2, 3))

    assert boxes_module.main(["--work-dir", str(work)]) == 0
    assert "2 movie(s) rewritten" in capsys.readouterr().out
    for name in tables:
        assert not needs_upgrade(work / name)
        assert not (work / name / LEGACY_BOXES_FILE).exists()
    assert upgrade_movie(work / "movie_c") is None, "nothing to do"
    store = ClipStore(work)
    _all_match(store, {**tables, "movie_c": _boxes(2, 3)})
    assert not any(store.overlays.is_legacy(m) for m in store.movie_ids)
    store.close()


# --------------------------------------------------------------------------- #
# the annotation screen
# --------------------------------------------------------------------------- #
@pytest.fixture
def two_movies(root, tmp_path) -> Path:
    """The fixture project with its movie copied under a second name."""
    from fixtures import make_project

    from trackanno.config import load_config

    source = make_project(root).parent
    project = tmp_path / "two_movies"
    shutil.copytree(source, project, ignore=shutil.ignore_patterns(
        "*.csv", "*.lock", "*.jsonl", ".gui_state.json"))
    cfg = load_config(project / "config.yaml")
    first = next(p for p in cfg.paths.work_dir.iterdir() if (p / "clips.parquet").exists())
    second = first.with_name(first.name + "_b")
    shutil.copytree(first, second)
    manifest = pd.read_parquet(second / "clips.parquet")
    manifest["movie_id"] = second.name
    manifest["clip_id"] = manifest["clip_id"].str.replace(first.name, second.name, n=1)
    manifest.to_parquet(second / "clips.parquet", index=False)
    return project / "config.yaml"


def _widget(cfg, store):
    from trackanno.annotate.store import AnnotationStore
    from trackanno.gui import app as app_module

    return app_module.AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg))


def test_the_annotation_screen_reads_one_clip_of_overlay(app, two_movies, monkeypatch,
                                                          batches) -> None:
    from trackanno.config import load_config
    from trackanno.gui import app as app_module

    monkeypatch.setattr(app_module, "PREFETCH", 0)       # no background reads
    cfg = load_config(two_movies)
    store = ClipStore(cfg.paths.work_dir)
    assert len(store.movie_ids) == 2
    window = _widget(cfg, store)
    try:
        meta = store.meta(window.order[window.position])
        assert batches == [(str(meta["movie_id"]), int(meta["row"]))]
        assert not window._boxes_pending and len(window._boxes) > 0, "the overlay is drawn"
    finally:
        window.shutdown()
        window.close()
        store.close()


def test_an_older_table_is_drawn_when_it_arrives(app, two_movies, monkeypatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fixtures import pump

    from trackanno.config import load_config
    from trackanno.gui import app as app_module

    monkeypatch.setattr(app_module, "PREFETCH", 0)
    cfg = load_config(two_movies)
    for movie in cfg.paths.work_dir.iterdir():
        if (movie / BOXES_FILE).exists():
            with pa.OSFile(str(movie / BOXES_FILE)) as source:
                table = pa.ipc.open_file(source).read_all()
            pq.write_table(table, movie / LEGACY_BOXES_FILE)
            (movie / BOXES_FILE).unlink()
    store = ClipStore(cfg.paths.work_dir)
    window = _widget(cfg, store)
    messages: list[str] = []
    window.status_message.connect(lambda text, ms: messages.append(text))
    try:
        assert window._boxes_pending and window._boxes.empty, "the clip shows at once"
        assert pump(app, lambda: not window._boxes_pending, timeout=20)
        assert len(window._boxes) > 0, "the overlay is drawn on arrival"
        window._note_boxes(str(store.meta(window.order[window.position])["movie_id"]))
        assert len([m for m in messages if "upgrade-boxes" in m]) <= 1
    finally:
        window.shutdown()
        window.close()
        store.close()


def test_the_page_opens_the_cache_off_the_ui_thread(app, root, monkeypatch) -> None:
    from fixtures import make_project, pump

    from trackanno.gui.hub import Hub
    from trackanno.gui.hub import annotate as page_module

    threads: list[str] = []
    closed: list[object] = []
    gate = threading.Event()

    class Store(ClipStore):
        def __init__(self, *args, **kwargs):
            threads.append(threading.current_thread().name)
            gate.wait(10)
            super().__init__(*args, **kwargs)

        def close(self):
            closed.append(self)
            super().close()

    monkeypatch.setattr(page_module, "ClipStore", Store)
    hub = Hub(str(make_project(root)))
    try:
        hub.show()
        hub.go_to(3)
        app.processEvents()
        page = hub.pages[3]
        assert page.panel is None and "loading" in page.placeholder.text()
        assert _until(lambda: threads) and threads[0] != threading.main_thread().name

        hub.release_caches()                   # a cache job starts while it opens
        gate.set()
        assert pump(app, lambda: closed, timeout=10), "the unused store is closed"
        assert page.panel is None

        hub.go_to(0)
        hub.go_to(3)
        assert pump(app, lambda: page.panel is not None, timeout=20)
    finally:
        gate.set()
        hub.close()
        app.processEvents()


# --------------------------------------------------------------------------- #
# the model, unpickled once before the first visit
# --------------------------------------------------------------------------- #
def test_the_model_is_unpickled_once_and_handed_to_the_suggester(tmp_path, monkeypatch) -> None:
    import joblib

    from trackanno.gui.hub import annotate as page
    from trackanno.learn import suggest
    from trackanno.learn.suggest import MODEL_FILE

    class Cfg:
        class suggest:
            enabled = True

        class paths:
            work_dir = tmp_path

    model = tmp_path / MODEL_FILE
    model.write_bytes(b"model")
    loaded: list[str] = []
    release = threading.Event()

    def fake_load(path):
        loaded.append(threading.current_thread().name)
        release.wait(5)
        return {"payload": len(loaded)}

    monkeypatch.setattr(joblib, "load", fake_load)
    monkeypatch.setattr(page, "_MODEL_WARM", {})
    monkeypatch.setattr(suggest, "_PRELOADED", {})

    page.warm_model(Cfg)
    page.warm_model(Cfg)                       # a second project refresh starts nothing
    assert len(page._MODEL_WARM) == 1
    release.set()
    page.wait_for_model_warm()
    assert loaded == ["trackanno-model-warm"]
    assert suggest._unpickle(model) == {"payload": 1}, "the warm-up's result is used"
    assert loaded == ["trackanno-model-warm"], "and not read again"

    page.warm_model(Cfg)
    suggest.preload_model(Cfg)
    model.write_bytes(b"retrained")
    assert suggest._unpickle(model) == {"payload": 3}, "a changed file is read afresh"

    Cfg.suggest.enabled = False
    monkeypatch.setattr(page, "_MODEL_WARM", {})
    page.warm_model(Cfg)
    assert page._MODEL_WARM == {}, "nothing to warm with suggestions off"


def test_prepare_upgrades_an_already_prepared_movie(root) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fixtures import StubDetector, prep_project

    from trackanno.detect.prepare import cut_movie, detect_movie

    cfg, movie, frames = prep_project(root, "upgrade-on-prepare")
    detect_movie(movie, StubDetector(frames, movie.n_frames), cfg, limit_frames=60)
    cut_movie(movie, cfg)
    movie_dir = cfg.movie_dir(movie.id)
    assert (movie_dir / BOXES_FILE).exists() and not (movie_dir / LEGACY_BOXES_FILE).exists()
    before = ClipStore(cfg.paths.work_dir)
    expected = [before.clip_boxes(i) for i in range(len(before))]
    before.close()

    with pa.OSFile(str(movie_dir / BOXES_FILE)) as source:
        table = pa.ipc.open_file(source).read_all()
    pq.write_table(table, movie_dir / LEGACY_BOXES_FILE)
    (movie_dir / BOXES_FILE).unlink()
    assert needs_upgrade(movie_dir)

    cut_movie(movie, cfg)                         # already prepared: only the upgrade runs
    assert not needs_upgrade(movie_dir)
    after = ClipStore(cfg.paths.work_dir)
    for i, frame in enumerate(expected):
        pd.testing.assert_frame_equal(after.clip_boxes(i), frame)
    after.close()
