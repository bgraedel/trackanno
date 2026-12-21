"""Overlay rows per clip: the per-clip file, the older single-table file, and the upgrade.

``clip_boxes.arrow`` holds one zstd record batch per clip, batch ``i`` for clip row ``i``, so
one clip costs one read. ``clip_boxes.parquet`` is the older layout: one table per movie,
read whole in the background, one movie at a time."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import ipc

__all__ = ["BOXES_FILE", "LEGACY_BOXES_FILE", "BoxRows", "needs_upgrade", "remove_box_files",
           "upgrade_movie", "write_box_file"]

BOXES_FILE = "clip_boxes.arrow"
LEGACY_BOXES_FILE = "clip_boxes.parquet"
_LAYOUT_KEY = b"trackanno.layout"
_LAYOUT = b"batch-per-clip-row"
# Decoded clips kept; about 0.5 MB each with a 130-node centerline.
CLIP_CACHE = 64
# Older single-table files kept decoded; one is up to a few GB.
LEGACY_TABLES = 1
# Columns per read of an older table; a close or a newer request stops it between reads.
LEGACY_COLUMNS_PER_READ = 4
LOADER_JOIN_S = 10.0
# Errors that mean an unreadable file rather than a bug.
READ_ERRORS = (OSError, pa.ArrowException, ValueError, KeyError)


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def write_box_file(boxes: pd.DataFrame | pa.Table, path: Path) -> None:
    """Write overlay rows in the per-clip layout: batch ``i`` holds clip row ``i`` (rows kept
    in file order within a clip)."""
    table = (boxes if isinstance(boxes, pa.Table)
             else pa.Table.from_pandas(boxes, preserve_index=False))
    rows = table.column("row").to_numpy()
    if rows.size > 1 and bool(np.any(rows[1:] < rows[:-1])):
        order = np.argsort(rows, kind="stable")
        table, rows = table.take(order), rows[order]
    metadata = {**(table.schema.metadata or {}), _LAYOUT_KEY: _LAYOUT}
    table = table.replace_schema_metadata(metadata)
    empty = pa.RecordBatch.from_arrays(
        [pa.array([], type=field.type) for field in table.schema], schema=table.schema)
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if rows.size else rows[:0]
    ends = np.r_[starts[1:], rows.size]
    options = ipc.IpcWriteOptions(compression="zstd")
    with pa.OSFile(str(path), "wb") as sink, \
            ipc.new_file(sink, table.schema, options=options) as writer:
        clip = 0
        for a, b in zip(starts, ends):
            for _ in range(clip, int(rows[a])):
                writer.write_batch(empty)
            writer.write_table(table.slice(a, b - a).combine_chunks(), max_chunksize=b - a)
            clip = int(rows[a]) + 1


def remove_box_files(movie_dir: Path) -> None:
    """Delete a movie's overlay files, in either layout."""
    for name in (BOXES_FILE, LEGACY_BOXES_FILE):
        (movie_dir / name).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# the upgrade from the older layout
# --------------------------------------------------------------------------- #
def needs_upgrade(movie_dir: Path) -> bool:
    """True when the movie's current overlay file is the older single table."""
    return _layout(movie_dir) == LEGACY_BOXES_FILE


def upgrade_movie(movie_dir: Path) -> tuple[int, int] | None:
    """Rewrite an older overlay table in the per-clip layout and delete it.

    Returns (bytes read, bytes written), or None when there was nothing to do."""
    if not needs_upgrade(movie_dir):
        return None
    legacy, target = movie_dir / LEGACY_BOXES_FILE, movie_dir / BOXES_FILE
    part = target.with_name(target.name + ".part")
    try:
        # Read a few columns at a time: the peak stays near the decoded table.
        write_box_file(_read_table(legacy, lambda: False), part)
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    read = legacy.stat().st_size
    legacy.unlink()
    return read, target.stat().st_size


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="trackanno upgrade-boxes",
        description="Rewrite older overlay tables (clip_boxes.parquet) one clip per record "
                    "batch, so the annotation screen reads one clip at a time. Detections "
                    "and clips are kept; older trackanno versions show no overlays afterwards. "
                    "Close the annotation screen first.",
    )
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--work-dir", default=None, help="override paths.work_dir")
    args = p.parse_args(argv)
    if args.work_dir:
        work = Path(args.work_dir).expanduser().resolve()
    else:
        from ..config import load_config

        work = load_config(args.config).paths.work_dir
    movie_dirs = sorted(d for d in work.iterdir() if d.is_dir())
    failed = done = 0
    for movie_dir in movie_dirs:
        started = time.perf_counter()
        try:
            sizes = upgrade_movie(movie_dir)
        except READ_ERRORS as exc:
            failed += 1
            print(f"{movie_dir.name}: FAILED - {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if sizes is not None:
            done += 1
            print(f"{movie_dir.name}: {sizes[0] / 1e6:.0f} MB -> {sizes[1] / 1e6:.0f} MB "
                  f"in {time.perf_counter() - started:.0f} s", flush=True)
    print(f"{done} movie(s) rewritten, {failed} failed, under {work}")
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def _layout(movie_dir: Path) -> str | None:
    """The name of the newer overlay file, or None without one."""
    current = _mtime(movie_dir / BOXES_FILE)
    legacy = _mtime(movie_dir / LEGACY_BOXES_FILE)
    # An older trackanno re-cutting the movie writes only the older file.
    if legacy is not None and (current is None or legacy > current):
        return LEGACY_BOXES_FILE
    return BOXES_FILE if current is not None else None


def _current_file(movie_dir: Path) -> _ClipFile | Path | None:
    """A per-clip reader, the older table's path, or None."""
    name = _layout(movie_dir)
    if name == BOXES_FILE:
        return _ClipFile(movie_dir / name)
    return None if name is None else movie_dir / name


class _ClipFile:
    """An open per-clip overlay file; one read per clip."""

    def __init__(self, path: Path):
        self._lock = threading.Lock()
        self._source = pa.OSFile(str(path))
        try:
            self._reader = ipc.open_file(self._source)
            if (self._reader.schema.metadata or {}).get(_LAYOUT_KEY) != _LAYOUT:
                raise ValueError(f"{path.name} is not in the per-clip layout")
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
        return pa.Table.from_batches([batch]).to_pandas().drop(columns="row")

    def close(self) -> None:
        with self._lock:
            self._reader = None
            self._source.close()


class _BoxTable:
    """One movie's overlay rows, in clip row order, sliced per clip."""

    def __init__(self, frame: pd.DataFrame):
        rows = frame["row"].to_numpy()
        if rows.size > 1 and bool(np.any(rows[1:] < rows[:-1])):
            order = np.argsort(rows, kind="stable")
            frame, rows = frame.take(order), rows[order]
        self.rows = rows
        self.frame = frame.drop(columns="row").reset_index(drop=True)

    def rows_of(self, row: int) -> pd.DataFrame:
        lo = int(np.searchsorted(self.rows, row, side="left"))
        hi = int(np.searchsorted(self.rows, row, side="right"))
        if hi <= lo:
            return pd.DataFrame()
        return self.frame.iloc[lo:hi].reset_index(drop=True)


def _read_table(path: Path, stop: Callable[[], bool]) -> pa.Table | None:
    """The whole older table, read a few columns at a time; None once ``stop()`` holds."""
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        names = schema.names
        groups = []
        for group in range(source.num_row_groups):
            columns = []
            for i in range(0, len(names), LEGACY_COLUMNS_PER_READ):
                if stop():
                    return None
                part = source.read_row_group(group, columns=names[i:i + LEGACY_COLUMNS_PER_READ])
                columns.extend(part.columns)
            groups.append(pa.Table.from_arrays(columns, schema=schema))
        return pa.concat_tables(groups) if groups else schema.empty_table()


class BoxRows:
    """Overlay rows per clip for one work dir, read on demand and bounded in memory."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        # Called from a worker thread with the movie id once its older table is in or failed.
        self.on_ready: Callable[[str], None] | None = None
        self._lock = threading.Lock()
        self._movie_locks: dict[str, threading.Lock] = {}
        self._sources: dict[str, _ClipFile | Path | None] = {}
        self._clips: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        self._tables: OrderedDict[str, _BoxTable] = OrderedDict()
        self._problems: dict[str, str] = {}
        self._wanted: str | None = None
        self._wake = threading.Event()
        self._loader: threading.Thread | None = None
        self._closed = False

    def rows(self, movie_id: str, row: int, wait: bool = True) -> pd.DataFrame | None:
        """A clip's rows without ``row``. With ``wait=False`` an older table that is not in
        yet is read in the background and None comes back; ``on_ready`` fires when it is in."""
        frame = self._rows(movie_id, row, wait)
        if not wait and frame is not None:
            self._wanted = None        # the clip on screen needs no background read
        return frame

    def warm(self, movie_id: str, row: int) -> None:
        """Read a clip's rows ahead of time; older tables are left to the clip on screen."""
        if not self._closed and movie_id not in self._problems \
                and isinstance(self._source(movie_id), _ClipFile):
            self._rows(movie_id, row, wait=True)

    def problem(self, movie_id: str) -> str:
        """Why a movie shows no overlay, or ""."""
        return self._problems.get(movie_id, "")

    def is_legacy(self, movie_id: str) -> bool:
        return isinstance(self._sources.get(movie_id), Path)

    def close(self) -> None:
        """Stop the background read and close every file (needed before a rewrite on Windows)."""
        with self._lock:
            self._closed = True
            self._wanted = None
            sources = list(self._sources.values())
            self._sources.clear()
            self._clips.clear()
            self._tables.clear()
            loader = self._loader
        self._wake.set()
        if loader is not None:
            loader.join(LOADER_JOIN_S)
        for source in sources:
            if isinstance(source, _ClipFile):
                source.close()

    # -- internals ----------------------------------------------------------- #
    def _rows(self, movie_id: str, row: int, wait: bool) -> pd.DataFrame | None:
        if self._closed or movie_id in self._problems:
            return pd.DataFrame()
        key = (movie_id, row)
        with self._lock:
            hit = self._clips.get(key)
            if hit is not None:
                self._clips.move_to_end(key)
                return hit.copy(deep=False)
            table = self._tables.get(movie_id)
            if table is not None:
                self._tables.move_to_end(movie_id)
        if table is not None:
            return table.rows_of(row)

        source = self._source(movie_id)
        if source is None:
            return pd.DataFrame()
        if isinstance(source, _ClipFile):
            try:
                frame = source.rows_of(row)
            except READ_ERRORS as exc:
                self._fail(movie_id, exc)
                return pd.DataFrame()
            with self._lock:
                self._clips[key] = frame
                while len(self._clips) > CLIP_CACHE:
                    self._clips.popitem(last=False)
            return frame.copy(deep=False)

        if not wait:
            self._want(movie_id)
            return None
        table = self._load_table(movie_id, source, lambda: self._closed)
        return pd.DataFrame() if table is None else table.rows_of(row)

    def _source(self, movie_id: str) -> _ClipFile | Path | None:
        with self._lock:
            if movie_id in self._sources:
                return self._sources[movie_id]
            lock = self._movie_locks.setdefault(movie_id, threading.Lock())
        # Per movie: opening reads the file's footer, which can take a while on a share.
        with lock:
            with self._lock:
                if movie_id in self._sources:
                    return self._sources[movie_id]
            try:
                source = _current_file(self.work_dir / movie_id)
            except READ_ERRORS as exc:
                self._fail(movie_id, exc)
                source = None
            with self._lock:
                if self._closed:
                    if isinstance(source, _ClipFile):
                        source.close()
                    return None
                self._sources[movie_id] = source
            return source

    def _fail(self, movie_id: str, exc: BaseException) -> None:
        with self._lock:
            self._problems.setdefault(movie_id, f"{type(exc).__name__}: {exc}")

    def _load_table(self, movie_id: str, path: Path, stop: Callable[[], bool]) -> _BoxTable | None:
        with self._lock:
            # Make room first, so the read adds one table to what is kept.
            while len(self._tables) >= LEGACY_TABLES:
                self._tables.popitem(last=False)
        try:
            table = _read_table(path, stop)
            if table is None:
                return None
            loaded = _BoxTable(table.to_pandas(split_blocks=True, self_destruct=True))
            del table
        except READ_ERRORS as exc:
            self._fail(movie_id, exc)
            return None
        with self._lock:
            if self._closed:
                return None
            self._tables[movie_id] = loaded
            while len(self._tables) > LEGACY_TABLES:
                self._tables.popitem(last=False)
        return loaded

    def _want(self, movie_id: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._wanted = movie_id
            if self._loader is None:
                self._loader = threading.Thread(
                    target=self._load_loop, name="trackanno-boxes", daemon=True)
                self._loader.start()
        self._wake.set()

    def _load_loop(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                if self._closed:
                    return
                movie_id = self._wanted
                if movie_id is None or movie_id in self._tables or movie_id in self._problems:
                    continue
                path = self._sources.get(movie_id)
            if not isinstance(path, Path):
                continue
            table = self._load_table(
                movie_id, path, lambda wanted=movie_id: self._closed or self._wanted != wanted)
            if table is None and movie_id not in self._problems:
                continue                   # stopped for a newer request
            callback = self.on_ready
            if callback is not None and not self._closed:
                try:
                    callback(movie_id)
                except RuntimeError:       # the widget is gone
                    pass
