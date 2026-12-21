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
import pyarrow as pa
import pytest

from trackanno.annotate import boxes as boxes_module
from trackanno.annotate.boxes import (
    BOXES_FILE,
    LEGACY_BOXES_FILE,
    OLDER_LAYOUT,
    upgrade_movie,
    upgrade_reported,
    write_box_file,
)
from trackanno.annotate.clips import ClipStore
from trackanno.progress import NullReporter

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
        write_box_file(_batches(boxes), movie / BOXES_FILE)


def _batches(frame: pd.DataFrame, size: int | None = None) -> list[pa.RecordBatch]:
    return pa.Table.from_pandas(frame, preserve_index=False).to_batches(max_chunksize=size)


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


def _to_older_layout(movie_dir: Path) -> None:
    """Rewrite a movie's overlay file as an older trackanno wrote it."""
    import pyarrow.parquet as pq

    with pa.OSFile(str(movie_dir / BOXES_FILE)) as source:
        table = pa.ipc.open_file(source).read_all()
    pq.write_table(table, movie_dir / LEGACY_BOXES_FILE)
    (movie_dir / BOXES_FILE).unlink()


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
    assert batches == [] and store.overlays._files == {}, "opening reads no overlay"
    index = store.index_of("movie_b__t0002__f000000")
    pd.testing.assert_frame_equal(store.clip_boxes(index), _expected(b, 2))
    assert batches == [("movie_b", 2)], "only the shown clip is read"

    _all_match(store, {"movie_a": a, "movie_b": b})
    _all_match(store, {"movie_a": a, "movie_b": b})
    assert len(batches) == len(store), "each clip is read once, then kept"
    store.close()


@pytest.mark.parametrize("size", [1, 3, 7, None])
def test_rows_cut_anywhere_give_one_batch_per_clip(tmp_path: Path, size) -> None:
    work = tmp_path / "work"
    table = _boxes(6, 3)
    table = table[table["row"] != 2]                     # a clip without rows
    _movie(work, "movie_a", 6, None)
    assert write_box_file(_batches(table, size), work / "movie_a" / BOXES_FILE)
    with pa.OSFile(str(work / "movie_a" / BOXES_FILE)) as source:
        assert pa.ipc.open_file(source).num_record_batches == 6
    store = ClipStore(work)
    _all_match(store, {"movie_a": table})
    store.close()


def test_rows_out_of_order_or_none_write_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="order"):
        write_box_file(_batches(_boxes(3, 1, shuffle=True)), tmp_path / "a")
    assert not write_box_file(_batches(_boxes(3, 1).iloc[:0]), tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_clips_without_overlay_rows_show_no_boxes(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, None)
    _movie(work, "movie_b", 3, _boxes(3, 4).query("row == 1"))
    _movie(work, "movie_c", 3, _boxes(3, 4), legacy=True)
    store = ClipStore(work)
    for clip_id in ("movie_a__t0000__f000000", "movie_b__t0000__f000000",
                    "movie_b__t0002__f000000", "movie_c__t0001__f000000"):
        frame = store.clip_boxes(store.index_of(clip_id))
        assert frame.empty and list(frame.columns) == [], clip_id
    assert len(store.clip_boxes(store.index_of("movie_b__t0001__f000000"))) == FRAMES * 2
    assert store.overlays.problem("movie_c") == OLDER_LAYOUT
    assert store.overlays.problem("movie_a") == store.overlays.problem("movie_b") == ""
    store.close()


def test_an_unreadable_overlay_file_is_reported_once(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, _boxes(2, 1))
    (work / "movie_a" / BOXES_FILE).write_bytes(b"not an arrow file")
    looked: list[Path] = []
    real = boxes_module._newest
    monkeypatch.setattr(boxes_module, "_newest",
                        lambda movie_dir: looked.append(movie_dir) or real(movie_dir))
    store = ClipStore(work)
    for i in range(len(store)):
        assert store.clip_boxes(i).empty
    assert len(looked) == 1, "a failure is remembered, not retried per clip"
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
    assert store.clip_boxes(0).empty, "the stale per-clip file is not shown"
    assert store.overlays.problem("movie_a") == OLDER_LAYOUT
    store.close()
    assert upgrade_movie(work / "movie_a")
    store = ClipStore(work)
    _all_match(store, {"movie_a": fresh})
    store.close()


def test_closing_the_store_lets_the_file_be_replaced(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, _boxes(2, 1))
    store = ClipStore(work)
    store.clip_boxes(0)
    store.close()
    write_box_file(_batches(_boxes(2, 9)), tmp_path / "other")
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
# the upgrade from the older layout
# --------------------------------------------------------------------------- #
def test_the_upgrade_rewrites_older_tables_per_clip(tmp_path: Path) -> None:
    work = tmp_path / "work"
    tables = {"movie_a": _boxes(5, 1), "movie_b": _boxes(4, 2, shuffle=True)}
    for name, table in tables.items():
        _movie(work, name, 5 if name == "movie_a" else 4, table, legacy=True)
    _movie(work, "movie_c", 2, _boxes(2, 3))

    for name in tables:
        assert upgrade_reported(work / name, NullReporter())
        assert not (work / name / LEGACY_BOXES_FILE).exists()
        assert not list((work / name).glob("*.part"))
    assert upgrade_movie(work / "movie_c") is False, "nothing to do"
    store = ClipStore(work)
    _all_match(store, {**tables, "movie_c": _boxes(2, 3)})
    store.close()


def test_a_failed_upgrade_keeps_the_older_table(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, None)
    (work / "movie_a" / LEGACY_BOXES_FILE).write_bytes(b"not parquet")
    logged: list[tuple[str, str]] = []

    class Reporter(NullReporter):
        def log(self, message, level="info"):
            logged.append((level, message))

    assert not upgrade_reported(work / "movie_a", Reporter())
    assert [level for level, _ in logged] == ["warning"]
    assert (work / "movie_a" / LEGACY_BOXES_FILE).exists()
    assert not list((work / "movie_a").glob("*.part"))


def test_the_upgrade_command_needs_a_config(tmp_path: Path) -> None:
    assert boxes_module.main(["--config", str(tmp_path / "missing.yaml")]) == 2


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
    from fixtures import suggester_for

    from trackanno.annotate.store import AnnotationStore
    from trackanno.gui import app as app_module

    return app_module.AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg),
                                       suggester_for(cfg))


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
        assert len(window._boxes) > 0, "the overlay is drawn"
    finally:
        window.shutdown()
        window.close()
        store.close()


def test_an_older_cache_shows_clips_without_overlay_until_upgraded(app, two_movies,
                                                                   monkeypatch, capsys) -> None:
    from trackanno.config import load_config
    from trackanno.gui import app as app_module

    monkeypatch.setattr(app_module, "PREFETCH", 0)
    cfg = load_config(two_movies)
    for movie in cfg.paths.work_dir.iterdir():
        if (movie / BOXES_FILE).exists():
            _to_older_layout(movie)
    store = ClipStore(cfg.paths.work_dir)
    window = _widget(cfg, store)
    messages: list[str] = []
    window.status_message.connect(lambda text, ms: messages.append(text))
    try:
        assert window._boxes.empty and window._clip is not None, "the clip shows"
        for _ in range(4):
            window.next_clip()
        assert window.store.overlays.problem(store.movie_ids[0]) == OLDER_LAYOUT
    finally:
        window.shutdown()
        window.close()
        store.close()
    notes = [m for m in messages if "upgrade-boxes" in m]
    assert len(notes) <= 1 and (not notes or str(cfg.path) in notes[0])

    assert boxes_module.main(["--config", str(two_movies)]) == 0
    assert "per clip" in capsys.readouterr().out
    store = ClipStore(cfg.paths.work_dir)
    assert all(store.overlays.problem(m) == "" for m in store.movie_ids)
    assert len(store.clip_boxes(0)) > 0, "the upgraded overlay is shown"
    store.close()


def test_the_page_opens_the_cache_off_the_ui_thread(app, root, monkeypatch) -> None:
    from fixtures import make_project, pump

    from trackanno.gui.hub import Hub
    from trackanno.gui.hub import annotate as page_module

    threads: list[threading.Thread] = []
    annotations: list[object] = []
    gate = threading.Event()

    class Store(ClipStore):
        def __init__(self, *args, **kwargs):
            threads.append(threading.current_thread())
            gate.wait(10)
            super().__init__(*args, **kwargs)

    real_annotations = page_module.AnnotationStore
    monkeypatch.setattr(page_module, "ClipStore", Store)
    monkeypatch.setattr(page_module, "AnnotationStore",
                        lambda *a: annotations.append(a) or real_annotations(*a))
    hub = Hub(str(make_project(root)))
    try:
        hub.show()
        hub.go_to(3)
        app.processEvents()
        page = hub.pages[3]
        assert page.panel is None and "loading" in page.placeholder.text()
        assert _until(lambda: threads) and threads[0] is not threading.main_thread()

        hub.release_caches()                   # a cache job starts while it opens
        gate.set()
        threads[0].join(10)
        assert annotations == [], "a cancelled open stops before the next step"
        app.processEvents()
        assert page.panel is None

        hub.go_to(0)
        hub.go_to(3)
        assert pump(app, lambda: page.panel is not None, timeout=20)
    finally:
        gate.set()
        hub.close()
        app.processEvents()


def test_prepare_upgrades_an_already_prepared_movie(root) -> None:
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

    _to_older_layout(movie_dir)
    cut_movie(movie, cfg)                         # already prepared: only the upgrade runs
    assert (movie_dir / BOXES_FILE).exists() and not (movie_dir / LEGACY_BOXES_FILE).exists()
    after = ClipStore(cfg.paths.work_dir)
    for i, frame in enumerate(expected):
        pd.testing.assert_frame_equal(after.clip_boxes(i), frame)
    after.close()
