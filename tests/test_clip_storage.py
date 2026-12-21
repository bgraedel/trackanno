"""Clip pixels stored raw or as h264: the setting, the round trip, mixed projects, reading."""

from __future__ import annotations

import json
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from fixtures import PIPELINE_CONFIG, SyntheticMovie

from trackanno.annotate import clipcodec
from trackanno.annotate.clips import (
    CACHE_FILE, HEADER_FILE, MANIFEST_FILE, OFFSETS_FILE, ORIGINS_FILE, STORAGE_FILE,
    VIDEO_FILE, ClipStore, StagedWrite, choose_crop_size, finalise_geometry, plan_clips,
    specs_to_frame, write_clip_cache,
)
from trackanno.config import ConfigError, load_config
from trackanno.video.movies import Normalizer, open_movie

HEADER_KEYS = {"n_clips", "frames", "size", "dtype", "movie", "intensity"}


def _project(root: Path, storage: str = "raw", crf: int = 18) -> Path:
    """A project whose video folder holds the synthetic movie twice, as two TIFFs."""
    import tifffile

    root.mkdir(parents=True)
    text = PIPELINE_CONFIG.replace(
        "min_clip_frames: 40}", f"min_clip_frames: 40, storage: {storage}, crf: {crf}}}")
    (root / "config.yaml").write_text(text, encoding="utf-8")
    videos = root / "videos"
    videos.mkdir()
    data = SyntheticMovie()._data
    for name in ("first", "second"):
        tifffile.imwrite(str(videos / f"{name}.tif"), data)
    return root / "config.yaml"


def _cut(cfg, movie_id: str) -> Path:
    """Plan and cut one movie under ``cfg`` as prepare does; returns its folder."""
    movie = open_movie(cfg, movie_id)
    try:
        tracks = SyntheticMovie().tracks()
        specs = plan_clips(tracks, movie.id, movie.n_frames, cfg)
        size = choose_crop_size(specs, cfg)
        origins = finalise_geometry(specs, size, cfg.clips.frames)
        out = cfg.movie_dir(movie.id)
        out.mkdir(parents=True, exist_ok=True)
        write_clip_cache(movie, specs, origins, size, out, Normalizer(0.0, 255.0), cfg)
        specs_to_frame(specs).to_parquet(out / MANIFEST_FILE, index=False)
    finally:
        movie.close()
    return out


def _clips(store: ClipStore, movie_id: str) -> list[np.ndarray]:
    rows = store.manifest.index[store.manifest["movie_id"] == movie_id]
    order = store.manifest.loc[rows, "row"].to_numpy()
    return [store.clip(int(i)) for i in rows[np.argsort(order)]]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


# --------------------------------------------------------------------------- #
# the setting
# --------------------------------------------------------------------------- #
def test_the_default_is_raw(tmp_path: Path) -> None:
    from trackanno.project import create_project, write_config

    path = create_project(tmp_path / "p")
    cfg = load_config(path)
    assert cfg.clips.storage == "raw", "clips stay uncompressed unless asked"
    assert 0 <= cfg.clips.crf <= 51
    for bad in ({"clips.storage": "mp4"}, {"clips.crf": 52}):
        text = path.read_text(encoding="utf-8")
        with pytest.raises((ConfigError, ValueError)):
            write_config(path, bad)
            load_config(path)
        path.write_text(text, encoding="utf-8")


def test_a_raw_cut_writes_only_what_it_always_wrote(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    assert sorted(_files(out)) == sorted([HEADER_FILE, ORIGINS_FILE, CACHE_FILE, MANIFEST_FILE])
    header = json.loads((out / HEADER_FILE).read_text(encoding="utf-8"))
    assert set(header) == HEADER_KEYS, "cache.json has no storage keys"
    store = ClipStore(cfg.paths.work_dir)
    try:
        assert not store._offsets, "read through clips.dat"
    finally:
        store.close()


def test_the_form_caps_the_quality_where_the_config_does(app) -> None:
    from dataclasses import fields

    from trackanno.config import Clips
    from trackanno.gui.configform import ConfigForm

    meta = next(f.metadata for f in fields(Clips) if f.name == "crf")
    form = ConfigForm("all")
    spin = form._widgets["clips.crf"]
    assert (spin.minimum(), spin.maximum()) == (meta["min"], meta["max"]) == (0, 51)


def test_the_feature_key_ignores_how_pixels_are_stored(tmp_path: Path) -> None:
    from trackanno.measure.clipfeatures import feature_cache_key

    cfg = load_config(_project(tmp_path / "p"))
    _cut(cfg, "first")
    key = feature_cache_key(cfg)
    cfg.clips.storage, cfg.clips.crf = "h264", 30
    assert feature_cache_key(cfg) == key


# --------------------------------------------------------------------------- #
# round trip
# --------------------------------------------------------------------------- #
def test_h264_reads_back_as_the_same_array(tmp_path: Path) -> None:
    raw_cfg = load_config(_project(tmp_path / "raw"))
    h264_cfg = load_config(_project(tmp_path / "h264", storage="h264", crf=18))
    _cut(raw_cfg, "first")
    out = _cut(h264_cfg, "first")
    assert not (out / CACHE_FILE).exists(), "only the video is kept"
    assert {VIDEO_FILE, OFFSETS_FILE, STORAGE_FILE} <= set(_files(out))
    assert not [n for n in _files(out) if n.endswith(".part")]
    ranges = np.load(out / OFFSETS_FILE)
    assert np.any(np.diff(ranges[:, 0]) < 0), "clips are written as their cut completes"
    header = json.loads((out / HEADER_FILE).read_text(encoding="utf-8"))
    assert set(header) == HEADER_KEYS, "cache.json is the same for both storages"

    raw, h264 = ClipStore(raw_cfg.paths.work_dir), ClipStore(h264_cfg.paths.work_dir)
    try:
        assert "first" in h264._offsets
        assert len(raw) == len(h264) == header["n_clips"]
        for a, b in zip(_clips(raw, "first"), _clips(h264, "first")):
            assert b.shape == a.shape == (header["frames"], header["size"], header["size"])
            assert b.dtype == np.uint8 and not b.flags.writeable
            assert _psnr(a, b) > 40.0, "crf 18 stays close to the raw cut"
    finally:
        raw.close()
        h264.close()


def test_a_streamed_cut_writes_no_raw_pixels_and_is_exact_at_crf_0(tmp_path: Path,
                                                                    monkeypatch) -> None:
    raw_cfg = load_config(_project(tmp_path / "raw"))
    h264_cfg = load_config(_project(tmp_path / "h264", storage="h264", crf=0))
    _cut(raw_cfg, "first")
    asked: list[str] = []
    path = StagedWrite.path
    monkeypatch.setattr(StagedWrite, "path",
                        lambda self, name: asked.append(name) or path(self, name))
    _cut(h264_cfg, "first")
    assert CACHE_FILE not in asked, "no clips.dat is staged"

    raw, h264 = ClipStore(raw_cfg.paths.work_dir), ClipStore(h264_cfg.paths.work_dir)
    try:
        for a, b in zip(_clips(raw, "first"), _clips(h264, "first"), strict=True):
            assert np.array_equal(a, b), "each clip lands under its own row"
    finally:
        raw.close()
        h264.close()


def test_the_writer_keeps_a_bounded_number_of_clips_and_records_each_range(
        tmp_path: Path, monkeypatch) -> None:
    """A slow disk must not let clips pile up in memory; rows may arrive in any order."""
    monkeypatch.setattr(clipcodec, "encode", lambda clip, crf: bytes(clip.ravel()))
    rows = list(range(200))[::-1]
    writer = clipcodec.VideoWriter(tmp_path / "v.h264", len(rows), 18)
    waiting = []
    for row in rows:
        writer.add(row, np.full((1, 1, 1 + row % 3), row % 256, np.uint8))
        waiting.append(len(writer._pending))
    written = writer.finish()
    assert max(waiting) <= clipcodec.AHEAD
    video = (tmp_path / "v.h264").read_bytes()
    assert written == len(video) == sum(1 + r % 3 for r in rows)
    for row in rows:
        start, stop = writer.ranges[row]
        assert video[start:stop] == bytes([row % 256]) * (1 + row % 3)


def test_crf_0_is_lossless_at_any_size() -> None:
    rng = np.random.default_rng(0)
    for shape in ((7, 17, 33), (1, 1, 1), (50, 96, 96)):
        clip = rng.integers(0, 256, size=shape, dtype=np.uint8)
        back = clipcodec.decode(clipcodec.encode(clip, 0), shape)
        assert np.array_equal(back, clip), f"{shape} round trips exactly"


def test_a_stream_with_other_than_the_frames_asked_for_is_refused() -> None:
    clip = np.zeros((5, 16, 16), np.uint8)
    data = clipcodec.encode(clip, 18)
    with pytest.raises(ValueError, match="frames"):
        clipcodec.decode(data, (6, 16, 16))


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def test_prefetch_decodes_ahead_and_close_lets_go(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p", storage="h264"))
    _cut(cfg, "first")
    store = ClipStore(cfg.paths.work_dir)
    store.touch(1)
    assert store.clip(1) is store.clip(1), "a prefetched clip comes from memory"
    store.clip(2)
    [(handle, _lock)] = store._videos.values()
    store.close()
    assert handle.closed, "one clips.h264 handle per movie, closed with the store"
    with pytest.raises(RuntimeError, match="closed"):
        store.clip(0)


def test_a_clip_asked_for_twice_at_once_is_decoded_once(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(_project(tmp_path / "p", storage="h264"))
    _cut(cfg, "first")
    decode, calls = clipcodec.decode, []

    def slow(data, shape):
        calls.append(shape)
        time.sleep(0.2)
        return decode(data, shape)

    monkeypatch.setattr(clipcodec, "decode", slow)
    store = ClipStore(cfg.paths.work_dir)
    try:
        got = []
        threads = [threading.Thread(target=lambda: got.append(store.clip(3))) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(calls) == 1 and len(got) == 3 and got[0] is got[1] is got[2]
    finally:
        store.close()


def test_opening_reads_each_movies_files_once(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(_project(tmp_path / "p", storage="h264"))
    _cut(cfg, "first")
    load, loaded = np.load, []
    monkeypatch.setattr(np, "load", lambda path, *a, **k: loaded.append(Path(path).name)
                        or load(path, *a, **k))
    store = ClipStore(cfg.paths.work_dir)
    try:
        for index in range(4):
            store.clip(index)
    finally:
        store.close()
    assert loaded.count(OFFSETS_FILE) == 1, "the ranges checked at open are the ones read"


def test_an_h264_cache_that_does_not_match_is_refused(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p", storage="h264"))
    out = _cut(cfg, "first")
    video = out / VIDEO_FILE
    video.write_bytes(video.read_bytes()[:-10])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FileNotFoundError):
            ClipStore(cfg.paths.work_dir)
    assert any(VIDEO_FILE in str(w.message) for w in caught)


def test_a_clip_that_will_not_decode_is_blanked_not_labelled(app, root, tmp_path,
                                                            monkeypatch) -> None:
    from fixtures import make_project, suggester_for

    from trackanno.annotate.store import AnnotationStore
    from trackanno.gui.app import AnnotationWidget

    cfg = load_config(make_project(root))
    monkeypatch.setattr(cfg.paths, "csv", tmp_path / "annotations.csv")
    store = ClipStore(cfg.paths.work_dir)
    window = AnnotationWidget(cfg, store, AnnotationStore(cfg.paths.csv, cfg), suggester_for(cfg))
    said: list[str] = []
    window.status_message.connect(lambda text, _timeout: said.append(text))
    try:
        bad = window.order[window.position + 1]
        read = store.clip

        def clip(index: int) -> np.ndarray:
            if index == bad:
                raise RuntimeError("ffmpeg failed: corrupt stream")
            return read(index)

        monkeypatch.setattr(store, "clip", clip)
        window.next_clip()
        app.processEvents()
        assert window._clip is None, "the previous clip's pixels are gone"
        assert any("could not be read" in m and "corrupt stream" in m for m in said), said

        group = cfg.categories[0]
        window.categories.toggle(group.name, group.options[0].name)
        app.processEvents()
        assert not window.annotations.is_done(window._clip_ids[bad]), "no label without pixels"
        assert window._clip is not None, "the next clip loads"
    finally:
        window.shutdown()
        window.close()
        store.close()


# --------------------------------------------------------------------------- #
# mixed projects and switching
# --------------------------------------------------------------------------- #
def test_a_project_holds_both_storages_after_the_setting_changes(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p"))
    _cut(cfg, "first")
    cfg.clips.storage = "h264"
    _cut(cfg, "second")

    store = ClipStore(cfg.paths.work_dir)
    try:
        assert not store.incomplete
        assert list(store._offsets) == ["second"], "first raw, second h264"
        first, second = _clips(store, "first"), _clips(store, "second")
        assert len(first) == len(second) > 0
        for a, b in zip(first, second):
            assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
            assert _psnr(a, b) > 40.0, "the same movie, so the same pixels within the loss"
    finally:
        store.close()


def test_a_prepare_redo_switches_storage_and_drops_the_other_files(tmp_path: Path) -> None:
    from fixtures import StubDetector, prep_project

    from trackanno.detect.prepare import prepare_movie

    cfg, movie, frames = prep_project(tmp_path, "prep")
    out = cfg.movie_dir(movie.id)
    video = {VIDEO_FILE, OFFSETS_FILE, STORAGE_FILE}
    for storage, kept, gone in (("raw", {CACHE_FILE}, video), ("h264", video, {CACHE_FILE}),
                                ("raw", {CACHE_FILE}, video)):
        cfg.clips.storage = storage
        prepare_movie(movie, StubDetector(frames, movie.n_frames), cfg, force=True,
                      limit_frames=60)
        names = {p.name for p in out.iterdir()}
        assert kept <= names and not gone & names, (storage, names)
        store = ClipStore(cfg.paths.work_dir)
        try:
            assert (movie.id in store._offsets) == (storage == "h264")
            assert store.clip(0).shape == (cfg.clips.frames, 96, 96)
        finally:
            store.close()


def test_a_held_file_is_left_but_never_read_as_the_new_cut(tmp_path: Path,
                                                          monkeypatch) -> None:
    """Windows cannot delete a file another program holds open."""
    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    unlink = Path.unlink

    def held(name):
        def fake(self, *args, **kwargs):
            if self.name == name:
                raise PermissionError(f"{name} is open")
            return unlink(self, *args, **kwargs)
        return fake

    # The old clips.dat stays, with a warning; the marker makes the video the one read.
    cfg.clips.storage = "h264"
    monkeypatch.setattr(Path, "unlink", held(CACHE_FILE))
    with pytest.warns(UserWarning, match=CACHE_FILE):
        _cut(cfg, "first")
    monkeypatch.setattr(Path, "unlink", unlink)
    store = ClipStore(cfg.paths.work_dir)
    assert "first" in store._offsets
    store.close()

    # A marker that cannot go would pair the old video with the new cut: the cut fails and
    # the movie reads as not prepared.
    cfg.clips.storage = "raw"
    monkeypatch.setattr(Path, "unlink", held(STORAGE_FILE))
    with pytest.raises(PermissionError):
        _cut(cfg, "first")
    monkeypatch.setattr(Path, "unlink", unlink)
    assert not (out / HEADER_FILE).exists()
