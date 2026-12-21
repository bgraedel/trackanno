"""Opening the annotation screen: overlay tables read per movie, the model unpickled early."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trackanno.annotate.clips import BOXES_FILE, ClipStore

FRAMES, SIZE = 4, 8


def _movie(work: Path, name: str, n: int, boxes: pd.DataFrame | None) -> None:
    """A consistent hand-made movie cache of ``n`` clips, with ``boxes`` as its overlay table."""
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
    if boxes is not None:
        boxes.to_parquet(movie / BOXES_FILE, index=False)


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
    return boxes[boxes["row"] == row].drop(columns="row").reset_index(drop=True)


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """The file name of every parquet read, in order."""
    seen: list[str] = []
    real = pd.read_parquet

    def recording(path, *args, **kwargs):
        seen.append(Path(path).parent.name + "/" + Path(path).name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", recording)
    return seen


def test_opening_the_store_reads_no_overlay_table(tmp_path: Path, reads) -> None:
    work = tmp_path / "work"
    a, b = _boxes(3, 1), _boxes(5, 2)
    _movie(work, "movie_a", 3, a)
    _movie(work, "movie_b", 5, b)

    store = ClipStore(work)
    assert not [r for r in reads if r.endswith(BOXES_FILE)], reads

    index = store.index_of("movie_b__t0002__f000000")
    pd.testing.assert_frame_equal(store.clip_boxes(index), _expected(b, 2))
    assert [r for r in reads if r.endswith(BOXES_FILE)] == [f"movie_b/{BOXES_FILE}"], \
        "only the shown clip's movie is read"

    for i in range(len(store)):
        movie = str(store.meta(i)["movie_id"])
        expected = _expected(a if movie == "movie_a" else b, int(store.meta(i)["row"]))
        pd.testing.assert_frame_equal(store.clip_boxes(i), expected)
    assert sorted(r for r in reads if r.endswith(BOXES_FILE)) == [
        f"movie_a/{BOXES_FILE}", f"movie_b/{BOXES_FILE}"], "each table is read once"
    store.close()


def test_unsorted_overlay_rows_keep_their_order_within_a_clip(tmp_path: Path) -> None:
    work = tmp_path / "work"
    boxes = _boxes(6, 3, shuffle=True)
    _movie(work, "movie_a", 6, boxes)
    store = ClipStore(work)
    for i in range(len(store)):
        pd.testing.assert_frame_equal(store.clip_boxes(i), _expected(boxes, i))
    store.close()


def test_a_movie_without_an_overlay_table_shows_no_boxes(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _movie(work, "movie_a", 2, None)
    _movie(work, "movie_b", 2, _boxes(2, 4).query("row == 0"))
    store = ClipStore(work)
    no_table = store.clip_boxes(store.index_of("movie_a__t0000__f000000"))
    no_rows = store.clip_boxes(store.index_of("movie_b__t0001__f000000"))
    assert no_table.empty and list(no_table.columns) == []
    assert no_rows.empty and list(no_rows.columns) == []
    store.close()


def test_the_prefetcher_reads_the_next_movies_tables(tmp_path: Path, reads) -> None:
    from trackanno.gui.prefetch import Prefetcher

    work = tmp_path / "work"
    for k in range(3):
        _movie(work, f"movie_{k}", 2, _boxes(2, k))
    store = ClipStore(work)
    prefetcher = Prefetcher(store, depth=8)
    prefetcher.around(list(range(len(store))), 0)
    deadline = 200
    while len(store._box_tables) < 3 and deadline:
        deadline -= 1
        __import__("time").sleep(0.02)
    assert prefetcher.stop() is True
    assert sorted(store._box_tables) == ["movie_0", "movie_1", "movie_2"]
    reads_before = len(reads)
    store.clip_boxes(len(store) - 1)
    assert len(reads) == reads_before, "a warmed table is not read again"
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


def test_opening_the_annotation_screen_reads_one_overlay_table(app, two_movies, monkeypatch,
                                                               reads) -> None:
    from trackanno.annotate.store import AnnotationStore
    from trackanno.config import load_config
    from trackanno.gui import app as app_module

    monkeypatch.setattr(app_module, "PREFETCH", 0)       # no background reads
    cfg = load_config(two_movies)
    store = ClipStore(cfg.paths.work_dir)
    assert len(store.movie_ids) == 2
    window = app_module.AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg))
    try:
        shown = str(store.meta(window.order[window.position])["movie_id"])
        assert list(store._box_tables) == [shown], "only the first clip's movie is read"
        assert [r for r in reads if r.endswith(BOXES_FILE)] == [f"{shown}/{BOXES_FILE}"]
        assert window._boxes is not None and len(window._boxes) > 0, "the overlay is drawn"
    finally:
        window.shutdown()
        window.close()
        store.close()


# --------------------------------------------------------------------------- #
# the model, unpickled before the first visit
# --------------------------------------------------------------------------- #
def test_the_model_is_unpickled_once_off_the_ui_thread(tmp_path, monkeypatch) -> None:
    import threading

    import joblib

    from trackanno.gui.hub import annotate as page
    from trackanno.learn.suggest import MODEL_FILE

    class Cfg:
        class suggest:
            enabled = True

        class paths:
            work_dir = tmp_path

    (tmp_path / MODEL_FILE).write_bytes(b"model")
    loaded: list[tuple[str, str]] = []
    release = threading.Event()

    def fake_load(path):
        loaded.append((str(path), threading.current_thread().name))
        release.wait(5)

    monkeypatch.setattr(joblib, "load", fake_load)
    monkeypatch.setattr(page, "_MODEL_WARM", {})

    page.warm_model(Cfg)
    page.warm_model(Cfg)                       # a second project refresh starts nothing
    assert len(page._MODEL_WARM) == 1
    release.set()
    page.wait_for_model_warm(Cfg)
    assert loaded == [(str(tmp_path / MODEL_FILE), "trackanno-model-warm")]

    Cfg.suggest.enabled = False
    monkeypatch.setattr(page, "_MODEL_WARM", {})
    page.warm_model(Cfg)
    assert page._MODEL_WARM == {}, "nothing to warm with suggestions off"
