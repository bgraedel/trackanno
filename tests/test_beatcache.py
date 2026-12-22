"""Beat series kept per movie in ``beats.npz`` and computed over several processes."""

from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest
from fixtures import make_project
from trackanno.config import load_config
from trackanno.measure import beatcache, workers
from trackanno.measure.clipfeatures import build_clip_features
from trackanno.progress import Cancelled, NullReporter
from trackanno.project import write_config


@pytest.fixture
def cfg(tmp_path):
    """A copy of the shared pose project, whose tracks and config the tests change."""
    source = make_project(tmp_path / "shared", pose=True)
    shutil.copytree(source.parent, tmp_path / "copy")
    cfg = load_config(tmp_path / "copy" / source.name)
    assert tmp_path in cfg.paths.work_dir.parents
    for old in cfg.paths.work_dir.glob(f"*/{beatcache.BEATS_FILE}"):
        old.unlink()
    return cfg


@pytest.fixture
def computed(monkeypatch):
    """The tracks computed in this process, by length."""
    calls: list[int] = []
    real = beatcache.compute

    def counted(tdf, settings):
        calls.append(len(tdf))
        return real(tdf, settings)

    monkeypatch.setattr(beatcache, "compute", counted)
    return calls


def _movie_dir(cfg):
    return next(p.parent for p in cfg.paths.work_dir.glob("*/tracks.parquet"))


def _same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_a_second_build_and_predict_read_the_file(cfg, computed) -> None:
    from trackanno.infer.densepredict import build_dense_features

    first = build_clip_features(cfg, verbose=False)
    assert computed and (_movie_dir(cfg) / beatcache.BEATS_FILE).exists()
    computed.clear()
    _same(build_clip_features(cfg, verbose=False), first)
    build_dense_features(cfg)
    assert not computed
    _same(build_clip_features(cfg, verbose=False, reuse_beats=False), first)
    assert computed


def test_only_the_beat_settings_and_the_tracks_invalidate(cfg, computed) -> None:
    build_clip_features(cfg, verbose=False)
    computed.clear()
    write_config(cfg.path, {"clips.frames": 40})
    build_clip_features(load_config(cfg.path), verbose=False)
    assert not computed, "a clip setting does not touch the series"

    write_config(cfg.path, {"spectral.window": 60})
    cfg = load_config(cfg.path)
    build_clip_features(cfg, verbose=False)
    assert computed
    computed.clear()

    path = _movie_dir(cfg) / "tracks.parquet"
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    build_clip_features(cfg, verbose=False)
    assert not computed, "a copied project keeps its series"

    tracks = pd.read_parquet(path)
    tracks["kp_x_3"] += 0.5
    tracks.to_parquet(path, index=False)
    build_clip_features(cfg, verbose=False)
    assert computed


def test_a_build_without_write_leaves_no_file(cfg) -> None:
    build_clip_features(cfg, verbose=False, write=False)
    assert not (_movie_dir(cfg) / beatcache.BEATS_FILE).exists()


def test_an_unreadable_file_is_computed_again(cfg, computed) -> None:
    first = build_clip_features(cfg, verbose=False)
    computed.clear()
    (_movie_dir(cfg) / beatcache.BEATS_FILE).write_bytes(b"not a zip")
    _same(build_clip_features(cfg, verbose=False), first)
    assert computed


def test_several_processes_give_the_same_table(cfg, monkeypatch) -> None:
    serial = build_clip_features(cfg, verbose=False)
    monkeypatch.setattr(workers, "count", lambda n_tasks, n_units: 2)
    several = build_clip_features(cfg, verbose=False, reuse_beats=False)
    # A worker's single BLAS thread rounds the last bits differently.
    pd.testing.assert_frame_equal(several, serial, rtol=1e-9, atol=1e-12)


def test_failed_workers_leave_the_rest_to_this_process(cfg, computed, monkeypatch) -> None:
    import joblib
    from joblib.externals.loky.process_executor import TerminatedWorkerError

    expected = build_clip_features(cfg, verbose=False)
    n_tracks = len(computed)
    computed.clear()

    def dying(self, tasks):
        func, args, kwargs = next(iter(tasks))
        yield func(*args, **kwargs)
        raise TerminatedWorkerError("killed")

    monkeypatch.setattr(joblib.Parallel, "__call__", dying)
    monkeypatch.setattr(workers, "count", lambda n_tasks, n_units: 2)
    _same(build_clip_features(cfg, verbose=False, reuse_beats=False), expected)
    assert len(computed) == n_tracks, "each track once"
    assert not workers._POOL_LOCK.locked()


def test_waiting_for_the_pool_can_be_cancelled(cfg, monkeypatch) -> None:
    class Stopped(NullReporter):
        def cancelled(self) -> bool:
            return True

    monkeypatch.setattr(workers, "count", lambda n_tasks, n_units: 2)
    with workers._POOL_LOCK, pytest.raises(Cancelled):
        build_clip_features(cfg, verbose=False, reporter=Stopped())


def test_a_cancelled_build_keeps_the_finished_tracks(cfg, computed) -> None:
    class StopAfterOne(NullReporter):
        def advance(self, n: int = 1) -> None:
            self.stop = True

        def cancelled(self) -> bool:
            return getattr(self, "stop", False)

    with pytest.raises(Cancelled):
        build_clip_features(cfg, verbose=False, reporter=StopAfterOne())
    before = len(computed)
    computed.clear()
    build_clip_features(cfg, verbose=False)
    n_tracks = pd.read_parquet(_movie_dir(cfg) / "clips.parquet")["track_id"].nunique()
    assert before >= 1 and len(computed) == n_tracks - 1


def test_predict_measures_a_centerline_project(cfg) -> None:
    """Both tables need the pixel size of a centerline and give its values."""
    from trackanno.infer.densepredict import build_dense_features

    cfg.detection.task = "centerline"
    cfg.tiff.pixel_size_um = 0.3
    cfg.tracking.border_margin_px = 0                    # the same frames in both
    clips = build_clip_features(cfg, verbose=False).set_index("clip_id")
    dense = build_dense_features(cfg).set_index("clip_id")
    shared = clips.index.intersection(dense.index)
    assert len(shared)
    columns = ["flagellum_len_mean", "wave_freq_hz", "inst_freq_hz"]
    assert np.isfinite(clips.loc[shared, columns].to_numpy(float)).any()
    assert np.allclose(clips.loc[shared, columns].to_numpy(float),
                       dense.loc[shared, columns].to_numpy(float), equal_nan=True)


def test_predict_over_several_processes_gives_the_same_table(cfg, monkeypatch) -> None:
    from trackanno.infer.densepredict import build_dense_features

    serial = build_dense_features(cfg)
    monkeypatch.setattr(workers, "count", lambda n_tasks, n_units: 2)
    pd.testing.assert_frame_equal(build_dense_features(cfg), serial, rtol=1e-9, atol=1e-12)


def test_an_error_while_making_the_tasks_is_raised() -> None:
    def tasks():
        yield (-1,)
        raise RuntimeError("no more")

    with pytest.raises(RuntimeError, match="no more"):
        list(workers.run(abs, tasks(), 2, NullReporter()))
    assert not workers._POOL_LOCK.locked()


def _pid(_: int) -> int:
    return os.getpid()


def test_worker_processes_are_kept_between_runs() -> None:
    """Pools are started once, not once per movie, also when nothing is read past the last result."""
    def pids() -> set[int]:
        results = workers.run(_pid, ((i,) for i in range(40)), 2, NullReporter())
        out = {next(results) for _ in range(40)}
        results.close()
        return out

    assert os.getpid() not in (first := pids())
    assert pids() & first
