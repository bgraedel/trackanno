"""Clip pixels stored raw or as h264: the setting, the round trip, mixed projects, conversion."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from fixtures import PIPELINE_CONFIG, SyntheticMovie

from trackanno.annotate import clipcodec
from trackanno.annotate.clips import (
    CACHE_FILE, HEADER_FILE, MANIFEST_FILE, OFFSETS_FILE, ORIGINS_FILE, STORAGE_FILE,
    VIDEO_FILE, ClipStore, choose_crop_size, finalise_geometry, plan_clips, specs_to_frame,
    write_clip_cache,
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
        assert store.storage("first") == "raw"
    finally:
        store.close()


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
    header = json.loads((out / HEADER_FILE).read_text(encoding="utf-8"))
    assert set(header) == HEADER_KEYS, "cache.json is the same for both storages"

    raw, h264 = ClipStore(raw_cfg.paths.work_dir), ClipStore(h264_cfg.paths.work_dir)
    try:
        assert h264.storage("first") == "h264"
        assert len(raw) == len(h264) == header["n_clips"]
        for a, b in zip(_clips(raw, "first"), _clips(h264, "first")):
            assert b.shape == a.shape == (header["frames"], header["size"], header["size"])
            assert b.dtype == np.uint8 and not b.flags.writeable
            assert _psnr(a, b) > 40.0, "crf 18 stays close to the raw cut"
    finally:
        raw.close()
        h264.close()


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


def test_prefetch_decodes_ahead_and_close_lets_go(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p", storage="h264"))
    _cut(cfg, "first")
    store = ClipStore(cfg.paths.work_dir)
    store.touch(1)
    assert store.clip(1) is store.clip(1), "a prefetched clip comes from memory"
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.clip(0)


# --------------------------------------------------------------------------- #
# mixed projects
# --------------------------------------------------------------------------- #
def test_a_project_holds_both_storages_after_the_setting_changes(tmp_path: Path) -> None:
    cfg = load_config(_project(tmp_path / "p"))
    _cut(cfg, "first")
    cfg.clips.storage = "h264"
    _cut(cfg, "second")

    store = ClipStore(cfg.paths.work_dir)
    try:
        assert not store.incomplete
        assert (store.storage("first"), store.storage("second")) == ("raw", "h264")
        first, second = _clips(store, "first"), _clips(store, "second")
        assert len(first) == len(second) > 0
        for a, b in zip(first, second):
            assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
            assert _psnr(a, b) > 40.0, "the same movie, so the same pixels within the loss"
    finally:
        store.close()


def test_prepare_cuts_h264_and_a_raw_redo_removes_it(tmp_path: Path) -> None:
    from fixtures import StubDetector, prep_project

    from trackanno.detect.prepare import prepare_movie

    cfg, movie, frames = prep_project(tmp_path, "prep")
    cfg.clips.storage = "h264"
    prepare_movie(movie, StubDetector(frames, movie.n_frames), cfg, limit_frames=60)
    out = cfg.movie_dir(movie.id)
    assert (out / VIDEO_FILE).exists() and not (out / CACHE_FILE).exists()
    store = ClipStore(cfg.paths.work_dir)
    try:
        assert store.clip(0).shape == (cfg.clips.frames, 96, 96)
    finally:
        store.close()

    cfg.clips.storage = "raw"
    prepare_movie(movie, StubDetector(frames, movie.n_frames), cfg, force=True,
                  limit_frames=60)
    assert (out / CACHE_FILE).exists()
    assert not [n for n in (VIDEO_FILE, OFFSETS_FILE, STORAGE_FILE) if (out / n).exists()]
    assert len(ClipStore(cfg.paths.work_dir)) > 0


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


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
def test_raw_to_h264_and_back_returns_the_raw_cut(tmp_path: Path) -> None:
    from trackanno.annotate.clipstorage import convert_movie

    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    before = _files(out)

    done = convert_movie(cfg, "first", "h264", 18)
    assert done["bytes_after"] < done["bytes_before"]
    now = _files(out)
    assert CACHE_FILE not in now and not [n for n in now if n.endswith(".part")]
    for name in (HEADER_FILE, MANIFEST_FILE, ORIGINS_FILE):
        assert now[name] == before[name], f"{name} is untouched"
    store = ClipStore(cfg.paths.work_dir)
    assert store.storage("first") == "h264"
    store.close()

    convert_movie(cfg, "first", "raw", 18)
    assert _files(out) == before, "cut again from the movie, raw is byte-identical"


def test_a_new_quality_is_cut_from_the_movie_not_re_encoded(tmp_path: Path) -> None:
    from trackanno.annotate.clipstorage import convert_movie

    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    convert_movie(cfg, "first", "h264", 18)
    direct = (out / VIDEO_FILE).read_bytes()
    convert_movie(cfg, "first", "h264", 35)
    assert (out / VIDEO_FILE).read_bytes() != direct
    convert_movie(cfg, "first", "h264", 18)
    assert (out / VIDEO_FILE).read_bytes() == direct, "no generation loss"
    assert json.loads((out / STORAGE_FILE).read_text(encoding="utf-8"))["crf"] == 18
    assert convert_movie(cfg, "first", "h264", 18).get("skipped")


def test_a_cache_without_its_mapping_converts_one_way(tmp_path: Path) -> None:
    """An older cache.json has no intensity record: h264 is fine, back to raw needs a re-cut."""
    from trackanno.annotate.clipstorage import convert_movie

    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    header = json.loads((out / HEADER_FILE).read_text(encoding="utf-8"))
    del header["intensity"]
    (out / HEADER_FILE).write_text(json.dumps(header), encoding="utf-8")

    assert convert_movie(cfg, "first", "h264", 18)["recut_exact"] is False
    kept = _files(out)
    with pytest.raises(ValueError, match="prepare --stage clips --force"):
        convert_movie(cfg, "first", "raw", 18)
    assert _files(out) == kept


def test_a_failed_conversion_leaves_the_cache_as_it_was(tmp_path: Path, monkeypatch) -> None:
    from trackanno.annotate.clipstorage import convert_movie

    cfg = load_config(_project(tmp_path / "p"))
    out = _cut(cfg, "first")
    before = _files(out)

    def broken(clip, crf):
        raise RuntimeError("ffmpeg failed: out of disk")

    monkeypatch.setattr(clipcodec, "encode", broken)
    with pytest.raises(RuntimeError, match="out of disk"):
        convert_movie(cfg, "first", "h264", 18)
    assert _files(out) == before


def test_the_command_converts_every_prepared_movie(tmp_path: Path, capsys) -> None:
    from trackanno.annotate.clipstorage import main

    path = _project(tmp_path / "p")
    cfg = load_config(path)
    _cut(cfg, "first")
    _cut(cfg, "second")
    assert main(["--config", str(path), "--to", "h264", "--crf", "20"]) == 0
    said = capsys.readouterr().out
    assert "2 of 2 movies stored as h264 (crf 20)" in said, said
    store = ClipStore(cfg.paths.work_dir)
    try:
        assert {store.storage(m) for m in store.movie_ids} == {"h264"}
    finally:
        store.close()
