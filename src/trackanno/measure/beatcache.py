"""The beat series of whole tracks, computed over several processes and kept per movie.

They depend on the track and on ``spectral.window``, not on the clips, so training, ``predict``
and a new clip length read the same ones. ``work/<movie_id>/beats.npz`` holds them, keyed by the
settings, ``tracks.parquet`` and each track's own keypoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import BrokenExecutor
from contextlib import closing
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

import numpy as np
import pandas as pd

from ..annotate.clips import TRACKS_FILE
from ..config import Config
from ..video.movies import pixel_size_um
from . import instantaneous, wavespectra
from .clipfeatures import FEATURE_VERSION, SPECTRAL_HOP

__all__ = ["BEATS_FILE", "Beats", "BeatCache", "BeatSettings", "compute", "fill"]

BEATS_FILE = "beats.npz"
# Below this many frames one process finishes before the workers have started.
PARALLEL_MIN_FRAMES = 5_000
MAX_WORKERS = 32
# joblib has one pool per process: cancelling a run would stop another thread's workers.
_POOL_LOCK = threading.Lock()


class Beats(NamedTuple):
    """One track's ``wave_*`` rows by centre frame and ``inst_*`` rows by frame."""

    spectra: pd.DataFrame
    beats: pd.DataFrame


class BeatSettings(NamedTuple):
    """Everything besides the keypoints that the series depend on."""

    n_keypoints: int
    fps: float
    window: int
    hop: int
    whole_trace: bool
    um_per_px: float | None

    @classmethod
    def of(cls, cfg: Config, fps: float, um_per_px: float | None) -> BeatSettings:
        dense = bool(cfg.centerline.enabled)
        if dense and not um_per_px:
            raise ValueError("a centerline project needs the pixel size: set tiff.pixel_size_um or "
                             "nd2.pixel_size_um")
        # A centerline has no traced body: frames are judged on the flagellum alone.
        return cls(int(cfg.n_keypoints), float(fps), int(cfg.spectral.window), int(SPECTRAL_HOP),
                   not dense, um_per_px if dense else None)


def compute(tdf: pd.DataFrame, s: BeatSettings) -> Beats:
    """The series of one frame-sorted track."""
    return Beats(
        wavespectra.track_spectral_series(
            tdf, s.n_keypoints, s.fps, window=s.window, hop=s.hop,
            whole_trace=s.whole_trace, um_per_px=s.um_per_px),
        instantaneous.track_beat_series(tdf, s.n_keypoints, s.fps, um_per_px=s.um_per_px),
    )


class BeatCache:
    """One movie's :class:`Beats`, read from ``beats.npz`` and computed where it has none.

    ``movie`` is the ``movie`` entry of the movie's ``cache.json``. ``reuse=False`` ignores what
    is on disk; ``write=False`` leaves the disk alone.
    """

    def __init__(self, cfg: Config, movie_dir: Path, movie: dict,
                 reuse: bool = True, write: bool = True):
        self.enabled = bool(cfg.is_pose)
        if not self.enabled:
            return
        self.write = write
        self.path = Path(movie_dir) / BEATS_FILE
        self.settings = BeatSettings.of(cfg, movie["fps"], pixel_size_um(cfg, movie))
        self._columns = ["frame"] + [f"kp_{c}_{k}" for c in "xy"
                                     for k in range(self.settings.n_keypoints)]
        self._key = self._state_key(Path(movie_dir) / TRACKS_FILE)
        self._entries: dict[str, Beats] | None = None if reuse else {}
        self._saved = False                              # the entries can be read back

    def _state_key(self, tracks_path: Path) -> str:
        # The content, not the modification time: that changes when work/ is copied.
        digest = hashlib.blake2b(tracks_path.read_bytes(), digest_size=16).hexdigest()
        return json.dumps([FEATURE_VERSION, self.settings, digest])

    def _digest(self, tdf: pd.DataFrame) -> str:
        values = tdf[self._columns].to_numpy(dtype=np.float64)
        return hashlib.blake2b(np.ascontiguousarray(values).tobytes(), digest_size=16).hexdigest()

    # ----------------------------------------------------------------------- #
    # disk
    # ----------------------------------------------------------------------- #
    def _load(self) -> dict[str, Beats]:
        if self._entries is None:
            try:
                self._entries = self._read()
            except Exception:                            # noqa: BLE001
                self._entries = {}                       # unreadable: computed again
        return self._entries

    def _read(self) -> dict[str, Beats]:
        if not self.path.exists():
            return {}
        with np.load(self.path, allow_pickle=False) as z:
            if str(z["key"]) != self._key:
                return {}
            digests = z["digests"]
            parts = []
            for name, columns in (("wave", wavespectra.SERIES_COLUMNS),
                                  ("inst", instantaneous.SERIES_COLUMNS)):
                ends = np.cumsum(z[f"{name}_rows"])
                frames, values = z[f"{name}_frames"], z[f"{name}_values"]
                parts.append([
                    pd.DataFrame(values[b - n:b], columns=list(columns),
                                 index=pd.Index(frames[b - n:b], name="frame"))
                    for n, b in zip(z[f"{name}_rows"], ends)])
        self._saved = True
        return {str(d): Beats(w, i) for d, w, i in zip(digests, *parts)}

    def save(self) -> None:
        """Write the entries, then drop them from memory."""
        if not self.write or not self._entries:
            return
        arrays = {"key": np.array(self._key), "digests": np.array(list(self._entries))}
        for name, tables in zip(("wave", "inst"), zip(*self._entries.values())):
            arrays[f"{name}_rows"] = np.array([len(t) for t in tables], dtype=np.int64)
            arrays[f"{name}_frames"] = np.concatenate(
                [t.index.to_numpy(dtype=np.int64) for t in tables])
            arrays[f"{name}_values"] = np.concatenate(
                [t.to_numpy(dtype=np.float64) for t in tables])
        staged = self.path.with_name(f"{BEATS_FILE}.{os.getpid()}.part")
        try:
            with open(staged, "wb") as f:
                np.savez(f, **arrays)
            staged.replace(self.path)
        except OSError:
            staged.unlink(missing_ok=True)               # kept in memory instead
            return
        self._saved = True
        self.release()

    def release(self) -> None:
        """Drop the entries from memory if they can be read back."""
        if self.enabled and self._saved:
            self._entries = None

    # ----------------------------------------------------------------------- #
    # use
    # ----------------------------------------------------------------------- #
    def missing(self, tracks: Iterable[pd.DataFrame]) -> list[tuple[str, pd.DataFrame]]:
        """Digest and keypoints of the frame-sorted tracks without an entry, longest first."""
        if not self.enabled:
            return []
        have = self._load()
        found = {self._digest(t): t for t in tracks}
        return sorted(((d, t[self._columns]) for d, t in found.items() if d not in have),
                      key=lambda item: -len(item[1]))

    def add(self, digest: str, beats: Beats) -> None:
        self._load()[digest] = beats
        self._saved = False

    def get(self, tdf: pd.DataFrame) -> Beats | None:
        """The series of one frame-sorted track, or None in a project without keypoints."""
        if not self.enabled:
            return None
        found = self._load().get(self._digest(tdf))
        return found if found is not None else compute(tdf, self.settings)


def _workers(n_tracks: int, n_frames: int) -> int:
    """Processes to use, one core left free. ``LOKY_MAX_CPU_COUNT`` lowers the core count."""
    import joblib

    if n_frames < PARALLEL_MIN_FRAMES:
        return 1
    return max(1, min(joblib.cpu_count() - 1, n_tracks, MAX_WORKERS))


def _parallel(jobs: list[tuple], n_workers: int, reporter) -> Iterator[Beats]:
    """Each job's series in order from worker processes, ending early if the workers fail."""
    import joblib

    while not _POOL_LOCK.acquire(timeout=0.2):
        reporter.raise_if_cancelled()
    try:
        # The default backend does not import the caller's main module in its workers, so scripts
        # and notebooks need no guard.
        results = joblib.Parallel(n_jobs=n_workers, return_as="generator", max_nbytes=None)(
            joblib.delayed(compute)(tdf, cache.settings) for cache, _, tdf in jobs)
        try:
            yield from results
        finally:
            results.close()
    except (BrokenExecutor, OSError) as exc:
        reporter.log(f"worker processes failed ({type(exc).__name__}); continuing in one process",
                     "warning")
    finally:
        _POOL_LOCK.release()


def _results(jobs: list[tuple], n_workers: int, reporter) -> Iterator[Beats]:
    """Each job's series in order, in this process where the workers give none."""
    done = 0
    if n_workers > 1:
        with closing(_parallel(jobs, n_workers, reporter)) as results:
            for beats in results:
                done += 1
                yield beats
    for cache, _, tdf in jobs[done:]:
        yield compute(tdf, cache.settings)


def fill(movies: Iterable[tuple[BeatCache, Iterable[pd.DataFrame]]], reporter,
         parallel: bool = True) -> None:
    """Compute what each cache is missing for its tracks, saving each movie as it completes.

    A cancelled run keeps the tracks it finished.
    """
    jobs = []
    for cache, tracks in movies:
        jobs += [(cache, digest, tdf) for digest, tdf in cache.missing(tracks)]
        cache.release()
    if not jobs:
        return
    n_frames = sum(len(tdf) for *_, tdf in jobs)
    reporter.stage("beat series (frames)", n_frames)
    n_workers = _workers(len(jobs), n_frames) if parallel else 1
    current = jobs[0][0]
    try:
        with closing(_results(jobs, n_workers, reporter)) as results:
            for (cache, digest, tdf), beats in zip(jobs, results):
                if cache is not current:
                    current.save()
                    current = cache
                cache.add(digest, beats)
                reporter.advance(len(tdf))
                reporter.raise_if_cancelled()
    finally:
        current.save()
