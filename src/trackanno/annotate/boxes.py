"""Overlay rows per clip, and the upgrade from the older single-table file.

``clip_boxes.arrow`` holds one zstd record batch per clip, batch ``i`` for clip row ``i``, so
one clip costs one read. Movies with only the older ``clip_boxes.parquet`` show no overlay
until ``trackanno upgrade-boxes`` or ``trackanno prepare`` rewrites it."""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import ipc

from ..progress import Reporter

__all__ = ["BOXES_FILE", "LEGACY_BOXES_FILE", "OLDER_LAYOUT", "BoxRows", "upgrade_movie",
           "upgrade_reported", "write_box_file"]

BOXES_FILE = "clip_boxes.arrow"
LEGACY_BOXES_FILE = "clip_boxes.parquet"
# Decoded clips kept; about 0.5 MB each with a 130-node centerline.
CLIP_CACHE = 64
# Errors that mean an unreadable file rather than a bug.
READ_ERRORS = (OSError, pa.ArrowException, ValueError, KeyError)
# BoxRows.problem for a movie whose overlay is still in the older layout.
OLDER_LAYOUT = "older layout"


def write_box_file(batches: Iterable[pa.RecordBatch], path: Path) -> bool:
    """Write overlay rows one zstd record batch per clip, batch ``i`` for clip row ``i``.

    ``batches`` hold the rows in clip row order, cut anywhere. Returns False, writing nothing,
    without rows; ValueError when a row goes back."""
    writer, pieces, clip = None, [], 0       # pieces: the rows of ``clip`` so far
    try:
        for batch in batches:
            if not batch.num_rows:
                continue
            rows = batch.column("row").to_numpy()
            if rows[0] < clip or bool(np.any(rows[1:] < rows[:-1])):
                raise ValueError("overlay rows are not in clip row order")
            if writer is None:
                writer = ipc.new_file(str(path), batch.schema,
                                      options=ipc.IpcWriteOptions(compression="zstd"))
            last = int(rows[-1])
            bounds = np.searchsorted(rows, np.arange(clip, last + 1))
            for a, b in itertools.pairwise(bounds):        # clips that end in this batch
                pieces.append(batch.slice(a, b - a))
                _write_clip(writer, pieces)
                pieces = []
            pieces.append(batch.slice(bounds[-1]))
            clip = last
        if pieces:
            _write_clip(writer, pieces)
    finally:
        if writer is not None:
            writer.close()
    return writer is not None


def _write_clip(writer, pieces: list[pa.RecordBatch]) -> None:
    writer.write_batch(pieces[0] if len(pieces) == 1
                       else pa.Table.from_batches(pieces).combine_chunks().to_batches()[0])


def _newest(movie_dir: Path) -> str | None:
    """The overlay file to read; the older one only when it is newer."""
    times = {entry.name: entry.stat().st_mtime_ns for entry in os.scandir(movie_dir)
             if entry.name in (BOXES_FILE, LEGACY_BOXES_FILE)}
    # An older trackanno re-cutting the movie writes only the older file.
    return max(times, key=lambda name: (times[name], name == BOXES_FILE), default=None)


# --------------------------------------------------------------------------- #
# the upgrade from the older layout
# --------------------------------------------------------------------------- #
def upgrade_movie(movie_dir: Path, reporter: Reporter | None = None) -> bool:
    """Rewrite an older overlay table in the per-clip layout and delete it; False without one."""
    from .clips import StagedWrite

    if _newest(movie_dir) != LEGACY_BOXES_FILE:
        return False
    if reporter is not None:
        reporter.stage(f"{movie_dir.name}  rewriting the overlay table per clip")
    legacy = movie_dir / LEGACY_BOXES_FILE
    staged = StagedWrite(movie_dir)
    target = staged.path(BOXES_FILE)
    try:
        # Older files are one row group; read whole, it peaks lower than streamed.
        table = pq.read_table(legacy)
        try:
            write_box_file(table.to_batches(), target)
        except ValueError:                # rows out of order
            write_box_file(table.sort_by("row").to_batches(), target)
    except BaseException:
        staged.discard()
        raise
    staged.commit()
    legacy.unlink()
    return True


def upgrade_reported(movie_dir: Path, reporter: Reporter) -> bool:
    """:func:`upgrade_movie` with progress; a failure is logged as a warning and gives False."""
    try:
        if upgrade_movie(movie_dir, reporter):
            reporter.log(f"{movie_dir.name}: overlay table rewritten per clip")
    except READ_ERRORS as exc:
        reporter.log(f"{movie_dir.name}: overlay table not rewritten - "
                     f"{type(exc).__name__}: {exc}", "warning")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    from ..config import ConfigError, load_config
    from ..progress import ConsoleReporter

    p = argparse.ArgumentParser(
        prog="trackanno upgrade-boxes",
        description="Rewrite overlay tables from an older trackanno (clip_boxes.parquet) one "
                    "clip per record batch, so the annotation screen shows them. Close the "
                    "annotation screen first.",
    )
    p.add_argument("--config", default="config.yaml",
                   help="path to config.yaml (default: ./config.yaml)")
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    work, reporter = cfg.paths.work_dir, ConsoleReporter()
    ok = [upgrade_reported(d, reporter) for d in sorted(work.iterdir()) if d.is_dir()]
    print(f"{ok.count(False)} movie(s) failed" if not all(ok)
          else f"every overlay table under {work} is per clip")
    return 0 if all(ok) else 1


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
class _ClipFile:
    """An open per-clip overlay file; one read per clip."""

    def __init__(self, path: Path):
        self._lock = threading.Lock()
        self._source = pa.OSFile(str(path))
        try:
            self._reader = ipc.open_file(self._source)
        except BaseException:
            self._source.close()
            raise

    def rows_of(self, row: int) -> pd.DataFrame:
        with self._lock:
            reader = self._reader
            if reader is None or not 0 <= row < reader.num_record_batches:
                return pd.DataFrame()
            batch = reader.get_batch(row)
        if not batch.num_rows:
            return pd.DataFrame()
        if batch.column("row")[0].as_py() != row:
            raise ValueError(f"batch {row} holds clip row {batch.column('row')[0]}")
        return batch.to_pandas().drop(columns="row")

    def close(self) -> None:
        with self._lock:
            self._reader = None
            self._source.close()


class BoxRows:
    """Overlay rows per clip for one work dir, read on demand; the last few clips are kept."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        self._lock = threading.Lock()             # the kept clips
        self._open_lock = threading.Lock()        # opening a file, which reads its footer
        self._files: dict[str, _ClipFile | None] = {}
        self._clips: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        self._problems: dict[str, str] = {}
        self._closed = False

    def rows(self, movie_id: str, row: int) -> pd.DataFrame:
        """A clip's rows without ``row``; empty when the movie has no readable overlay."""
        with self._lock:
            frame = self._clips.get((movie_id, row))
            if frame is not None:
                self._clips.move_to_end((movie_id, row))
        return (self._read(movie_id, row) if frame is None else frame).copy(deep=False)

    def warm(self, movie_id: str, row: int) -> None:
        """Read a clip's rows ahead of time."""
        with self._lock:
            kept = (movie_id, row) in self._clips
        if not kept:
            self._read(movie_id, row)

    def problem(self, movie_id: str) -> str:
        """Why a movie shows no overlay: :data:`OLDER_LAYOUT`, a read error, or ""."""
        return self._problems.get(movie_id, "")

    def close(self) -> None:
        """Close every file (needed before a rewrite on Windows)."""
        with self._open_lock:
            self._closed = True
            files, self._files = list(self._files.values()), {}
        with self._lock:
            self._clips.clear()
        for file in files:
            if file is not None:
                file.close()

    def _read(self, movie_id: str, row: int) -> pd.DataFrame:
        file = self._file(movie_id)
        try:
            frame = pd.DataFrame() if file is None else file.rows_of(row)
        except READ_ERRORS as exc:
            self._problems.setdefault(movie_id, f"{type(exc).__name__}: {exc}")
            return pd.DataFrame()
        with self._lock:
            self._clips[(movie_id, row)] = frame
            while len(self._clips) > CLIP_CACHE:
                self._clips.popitem(last=False)
        return frame

    def _file(self, movie_id: str) -> _ClipFile | None:
        """The movie's open per-clip file; None without one or once it failed."""
        if movie_id not in self._files:
            with self._open_lock:
                if movie_id not in self._files and not self._closed:
                    self._files[movie_id] = self._open(self.work_dir / movie_id)
        return None if movie_id in self._problems else self._files.get(movie_id)

    def _open(self, movie_dir: Path) -> _ClipFile | None:
        try:
            name = _newest(movie_dir)
            if name == BOXES_FILE:
                return _ClipFile(movie_dir / name)
            if name == LEGACY_BOXES_FILE:
                self._problems[movie_dir.name] = OLDER_LAYOUT
        except READ_ERRORS as exc:
            self._problems[movie_dir.name] = f"{type(exc).__name__}: {exc}"
        return None
