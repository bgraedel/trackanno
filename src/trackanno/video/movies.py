"""Movie access: a ``MovieSource`` is a 2-D grayscale time series (TIFF, or one ND2 position)."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..config import FIXED_SETTINGS, Config

# Every Nth pixel along each axis feeds the percentiles.
SUBSAMPLE = FIXED_SETTINGS["normalize.subsample"]
# Movie percentiles the clip cache maps to 0 and 255.
CACHE_PERCENTILES = (0.01, 99.99)

__all__ = [
    "MovieSource",
    "TiffMovie",
    "ND2Movie",
    "Normalizer",
    "discover_movies",
    "frame_levels",
    "open_movie",
    "pixel_size_um",
]


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
@dataclass
class Normalizer:
    """Percentile to uint8 mapping for a movie: one for all frames (``fixed``) or one per frame.

    ``cache_range`` is the movie's ``CACHE_PERCENTILES`` range, measured in the same pass.
    """

    lo: float | list[float]
    hi: float | list[float]
    mode: str = "fixed"
    cache_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        self._lo = np.atleast_1d(np.asarray(self.lo, dtype=np.float32))
        self._hi = np.atleast_1d(np.asarray(self.hi, dtype=np.float32))
        self._per_frame = self._lo.size > 1

    @property
    def length(self) -> int:
        """Frames this curve covers (1 for a single fixed mapping)."""
        return int(self._lo.size)

    def covers(self, n_frames: int) -> bool:
        return not self._per_frame or self._lo.size >= n_frames

    def _range(self, index: int | None) -> tuple[float, float]:
        if not self._per_frame or index is None:
            return float(self._lo[0]), float(self._hi[0])
        i = int(np.clip(index, 0, self._lo.size - 1))
        return float(self._lo[i]), float(self._hi[i])

    def to_u8(self, frame: np.ndarray, index: int | None = None) -> np.ndarray:
        im = np.asarray(frame)
        lo, hi = self._range(index)
        if im.dtype == np.uint8 and lo == 0.0 and hi == 255.0:
            return np.ascontiguousarray(im)
        span = max(hi - lo, 1e-6)
        out = (im.astype(np.float32) - lo) * (255.0 / span)
        return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))

    def to_rgb_u8(self, frame: np.ndarray, index: int | None = None) -> np.ndarray:
        u8 = self.to_u8(frame, index)
        if u8.ndim == 2:
            u8 = np.repeat(u8[:, :, None], 3, axis=2)
        elif u8.ndim == 3 and u8.shape[2] == 1:
            u8 = np.repeat(u8, 3, axis=2)
        return np.ascontiguousarray(u8)

    # -- persistence -------------------------------------------------------- #
    def save(self, path: Path) -> None:
        payload = {
            "mode": self.mode,
            "lo": self._lo.tolist() if self._per_frame else float(self._lo[0]),
            "hi": self._hi.tolist() if self._per_frame else float(self._hi[0]),
        }
        if self.cache_range is not None:
            payload["cache_range"] = [float(v) for v in self.cache_range]
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        span = data.get("cache_range")
        return cls(lo=data["lo"], hi=data["hi"], mode=data.get("mode", "fixed"),
                   cache_range=tuple(span) if span else None)

    @classmethod
    def from_movie(
        cls, movie: "MovieSource", options=None, progress=None, n_frames: int | None = None
    ) -> "Normalizer":
        """Measure the intensity mapping from a strided pixel subsample."""
        from ..config import Normalize

        opt = options or Normalize()
        n = min(movie.n_frames, n_frames) if n_frames else movie.n_frames
        if opt.mode == "fixed":
            idx = np.unique(np.linspace(0, n - 1, min(20, n)).astype(int))
        else:
            idx = np.arange(n)

        iterator = progress(idx) if progress else idx
        rows = [frame_levels(movie.frame(int(i)), opt) for i in iterator]
        return cls.from_levels(rows, opt.mode)

    @classmethod
    def from_levels(cls, rows, mode: str = "fixed") -> Normalizer:
        """The mapping from :func:`frame_levels` rows: their median for ``fixed``, else per row."""
        if not len(rows):
            return cls(0.0, 255.0, mode=mode)

        los_a, his_a, wide_lo, wide_hi = np.asarray(rows, float).T
        span_lo = float(np.median(wide_lo))
        span = (span_lo, max(float(np.median(wide_hi)), span_lo + 1.0))
        if mode == "fixed":
            lo, hi = float(np.median(los_a)), float(np.median(his_a))
            return cls(lo, max(hi, lo + 1.0), mode="fixed", cache_range=span)

        hi_curve = np.maximum(his_a, los_a + 1.0)
        return cls(lo=los_a.tolist(), hi=hi_curve.tolist(), mode=mode, cache_range=span)

    @classmethod
    def of_frame(cls, levels) -> Normalizer:
        """One frame's mapping from its :func:`frame_levels` row, as :meth:`from_levels` maps it."""
        lo, hi = float(levels[0]), float(levels[1])
        return cls(lo, max(hi, lo + 1.0))


def frame_levels(frame: np.ndarray, options=None) -> tuple[float, float, float, float]:
    """A frame's ``percentiles`` and ``CACHE_PERCENTILES`` from a strided pixel subsample."""
    from ..config import Normalize

    opt = options or Normalize()
    step = max(1, SUBSAMPLE)
    sub = np.asarray(frame)[::step, ::step]
    if not sub.size:
        return (0.0, 255.0, 0.0, 255.0)
    lo, hi, wide_lo, wide_hi = np.nanpercentile(sub, (*opt.percentiles, *CACHE_PERCENTILES))
    return float(lo), float(hi), float(wide_lo), float(wide_hi)


# --------------------------------------------------------------------------- #
# base
# --------------------------------------------------------------------------- #
class MovieSource:
    """One annotatable 2-D grayscale time series."""

    id: str
    path: Path
    series: int          # ND2 position index; always 0 for TIFF
    channel: int
    n_frames: int
    height: int
    width: int
    dtype: np.dtype
    fps: float
    pixel_size_um: float | None

    def frame(self, index: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        pass

    def __enter__(self) -> "MovieSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __len__(self) -> int:
        return self.n_frames

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(self.n_frames):
            yield self.frame(i)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def describe(self) -> dict:
        return {
            "movie_id": self.id,
            "source_file": str(self.path),
            "series": self.series,
            "channel": self.channel,
            "n_frames": self.n_frames,
            "height": self.height,
            "width": self.width,
            "dtype": str(self.dtype),
            "fps": self.fps,
            "pixel_size_um": self.pixel_size_um,
        }

    def __repr__(self) -> str:
        return (
            f"<{type(self).__name__} {self.id!r} {self.n_frames}x{self.height}x{self.width} "
            f"{self.dtype} @ {self.fps:g} fps>"
        )


# --------------------------------------------------------------------------- #
# TIFF
# --------------------------------------------------------------------------- #
class TiffMovie(MovieSource):
    def __init__(self, path: Path, cfg: Config):
        import tifffile

        self.path = Path(path)
        self.id = self.path.stem
        self.series = 0
        self.channel = int(cfg.tiff.channel)
        self.fps = float(cfg.tiff.fps)
        self.pixel_size_um = cfg.tiff.pixel_size_um

        self._tif = tifffile.TiffFile(str(self.path))
        series = self._tif.series[0]
        axes, shape = series.axes, tuple(series.shape)

        if "Y" not in axes or "X" not in axes:
            raise ValueError(f"{self.path.name}: cannot find Y/X axes in TIFF axes {axes!r}")
        self._axes = axes
        self._shape = shape
        yi, xi = axes.index("Y"), axes.index("X")
        self.height, self.width = int(shape[yi]), int(shape[xi])
        self.dtype = np.dtype(series.dtype)

        self._chan_axis = next((axes.index(a) for a in ("C", "S") if a in axes), None)
        self._n_channels = int(shape[self._chan_axis]) if self._chan_axis is not None else 1
        if self.channel >= self._n_channels:
            raise ValueError(
                f"{self.path.name}: tiff.channel={self.channel} but the file has "
                f"{self._n_channels} channel(s)"
            )

        # Every axis other than Y/X/C is time, flattened.
        self._time_axes = [i for i in range(len(axes)) if i not in (yi, xi, self._chan_axis)]
        self._time_shape = [int(shape[i]) for i in self._time_axes]
        self.n_frames = int(np.prod(self._time_shape)) if self._time_shape else 1

        # Pages follow the series' own non-YX axis order.
        self._page_axes = [i for i in range(len(axes)) if i not in (yi, xi)]
        self._page_shape = [int(shape[i]) for i in self._page_axes]

        # Uncompressed contiguous files open as a memmap.
        self._mm: np.ndarray | None = None
        self._cache: np.ndarray | None = None
        try:
            mm = tifffile.memmap(str(self.path))
            if tuple(mm.shape) == shape:
                self._mm = mm
        except (ValueError, MemoryError, NotImplementedError):
            self._mm = None

        if self._mm is None and len(self._tif.pages) == 1 and len(shape) >= 3:
            # Whole stack lives inside a single page: decode once, keep it.
            self._cache = series.asarray()

    # -- indexing ---------------------------------------------------------- #
    def _index_tuple(self, t: int) -> tuple:
        coords = np.unravel_index(t, self._time_shape) if self._time_shape else ()
        idx: list = [slice(None)] * len(self._shape)
        for axis, c in zip(self._time_axes, np.atleast_1d(coords)):
            idx[axis] = int(c)
        if self._chan_axis is not None:
            idx[self._chan_axis] = self.channel
        return tuple(idx)

    def frame(self, index: int) -> np.ndarray:
        if not 0 <= index < self.n_frames:
            raise IndexError(f"frame {index} out of range (0..{self.n_frames - 1})")
        src = self._mm if self._mm is not None else self._cache
        if src is not None:
            return np.asarray(src[self._index_tuple(index)])

        # Page-wise fallback for compressed or non-contiguous files.
        if not self._page_shape:
            page = 0
        else:
            coords = np.unravel_index(index, self._time_shape) if self._time_shape else ()
            time_pos = {axis: int(c) for axis, c in zip(self._time_axes, np.atleast_1d(coords))}
            page_coords = [
                self.channel if axis == self._chan_axis else time_pos.get(axis, 0)
                for axis in self._page_axes
            ]
            page = int(np.ravel_multi_index(tuple(page_coords), tuple(self._page_shape)))

        arr = np.asarray(self._tif.pages[page].asarray())
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            arr = arr[..., min(self.channel, arr.shape[-1] - 1)]
        if arr.ndim != 2:
            raise ValueError(
                f"{self.path.name}: page {page} has shape {arr.shape}, not a 2-D plane "
                f"(axes {self._axes!r}); re-save the file uncompressed"
            )
        return arr

    def close(self) -> None:
        self._mm = None
        self._cache = None
        try:
            self._tif.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# ND2
# --------------------------------------------------------------------------- #
def _nd2_fps(f) -> float | None:
    """Frame rate from the ND2 acquisition loops, else from event timestamps."""
    try:
        for loop in getattr(f, "experiment", []) or []:
            params = getattr(loop, "parameters", None)
            if params is None:
                continue
            period = getattr(params, "periodMs", None)
            if period:
                return 1000.0 / float(period)
            periods = getattr(params, "periods", None)  # NETimeLoop
            if periods:
                period = getattr(periods[0], "periodMs", None)
                if period:
                    return 1000.0 / float(period)
    except Exception:
        pass
    try:
        events = f.events()
        times = [e.get("Time [s]") for e in events if e.get("Time [s]") is not None]
        if len(times) > 2:
            dt = float(np.median(np.diff(np.asarray(times, dtype=float))))
            if dt > 0:
                return 1.0 / dt
    except Exception:
        pass
    return None


def _nd2_channel_index(f, want: int | str) -> int:
    if isinstance(want, int):
        return want
    names = []
    try:
        for ch in f.metadata.channels:
            names.append(str(ch.channel.name))
    except Exception:
        pass
    if want in names:
        return names.index(want)
    raise ValueError(f"nd2.channel={want!r} not found; available channels: {names or 'unknown'}")


class ND2Movie(MovieSource):
    """One position (P) of an ND2 file, at a fixed channel and z."""

    def __init__(self, path: Path, cfg: Config, position: int = 0, _file=None):
        import nd2

        self.path = Path(path)
        self._own_file = _file is None
        self._f = _file if _file is not None else nd2.ND2File(str(self.path))
        f = self._f

        sizes = dict(f.sizes)
        self._sizes = sizes
        self._axes = list(sizes)  # ordered as stored

        if "Y" not in sizes or "X" not in sizes:
            raise ValueError(f"{self.path.name}: ND2 has no Y/X axes (sizes={sizes})")
        self.height, self.width = int(sizes["Y"]), int(sizes["X"])
        self.dtype = np.dtype(f.dtype)

        self.series = int(position)
        n_pos = int(sizes.get("P", 1))
        if self.series >= n_pos:
            raise ValueError(f"{self.path.name}: position {self.series} but file has {n_pos}")
        self.id = f"{self.path.stem}__P{self.series:02d}" if n_pos > 1 else self.path.stem

        self.channel = _nd2_channel_index(f, cfg.nd2.channel)
        n_chan = int(sizes.get("C", 1))
        if self.channel >= n_chan:
            raise ValueError(f"{self.path.name}: nd2.channel={self.channel} but file has {n_chan}")

        self._n_z = int(sizes.get("Z", 1))
        self._z = cfg.nd2.z
        if isinstance(self._z, int) and self._z >= self._n_z:
            raise ValueError(f"{self.path.name}: nd2.z={self._z} but file has {self._n_z} z-planes")

        self.n_frames = int(sizes.get("T", 1))

        # read_frame() takes a flat index over these axes, in file order.
        self._seq_axes = [a for a in self._axes if a not in ("C", "Y", "X", "S")]
        self._seq_shape = [int(sizes[a]) for a in self._seq_axes]

        fps = cfg.nd2.fps
        if isinstance(fps, str) and fps == "auto":
            detected = _nd2_fps(f)
            if detected is None:
                warnings.warn(
                    f"{self.path.name}: no frame rate in the ND2 metadata; using 100 fps "
                    "(set nd2.fps)",
                    stacklevel=2,
                )
            self.fps = float(detected or 100.0)
        else:
            self.fps = float(fps)

        try:
            self.pixel_size_um = float(f.voxel_size().x)
        except Exception:
            self.pixel_size_um = None

        self._dask = None  # lazy fallback reader

    # -- indexing ---------------------------------------------------------- #
    def _seq_index(self, t: int, z: int) -> int:
        coords = []
        for axis in self._seq_axes:
            if axis == "T":
                coords.append(t)
            elif axis == "Z":
                coords.append(z)
            elif axis == "P":
                coords.append(self.series)
            else:
                coords.append(0)
        return int(np.ravel_multi_index(tuple(coords), tuple(self._seq_shape)))

    def _read_plane(self, t: int, z: int) -> np.ndarray:
        try:
            raw = np.asarray(self._f.read_frame(self._seq_index(t, z)))
        except Exception:
            raw = self._read_plane_dask(t, z)
        # (C, Y, X) for multi-channel files, (Y, X, S) for RGB, else (Y, X).
        if raw.ndim == 3:
            if raw.shape[-1] in (3, 4) and "S" in self._axes:
                raw = raw[..., min(self.channel, raw.shape[-1] - 1)]
            else:
                raw = raw[self.channel]
        return raw

    def _read_plane_dask(self, t: int, z: int) -> np.ndarray:
        if self._dask is None:
            self._dask = self._f.to_dask()
        idx: list = []
        for axis in self._axes:
            if axis == "T":
                idx.append(t)
            elif axis == "Z":
                idx.append(z)
            elif axis == "P":
                idx.append(self.series)
            elif axis == "C":
                idx.append(self.channel)
            elif axis in ("Y", "X"):
                idx.append(slice(None))
            else:
                idx.append(0)
        return np.asarray(self._dask[tuple(idx)])

    def frame(self, index: int) -> np.ndarray:
        if not 0 <= index < self.n_frames:
            raise IndexError(f"frame {index} out of range (0..{self.n_frames - 1})")
        if isinstance(self._z, int):
            return self._read_plane(index, self._z)
        stack = np.stack([self._read_plane(index, z) for z in range(self._n_z)], axis=0)
        return {"max": stack.max, "mean": stack.mean, "min": stack.min}[self._z](axis=0)

    def close(self) -> None:
        self._dask = None
        if self._own_file:
            try:
                self._f.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def _nd2_positions(path: Path, cfg: Config) -> list[int]:
    import nd2

    with nd2.ND2File(str(path)) as f:
        n_pos = int(dict(f.sizes).get("P", 1))
    wanted = cfg.nd2.positions
    if isinstance(wanted, str):
        if wanted != "all":
            raise ValueError("nd2.positions must be 'all' or a list of integers")
        return list(range(n_pos))
    out = [int(p) for p in wanted]
    bad = [p for p in out if p >= n_pos]
    if bad:
        raise ValueError(f"{path.name}: nd2.positions {bad} out of range (file has {n_pos})")
    return out


def _may_hold(path: Path, wanted: set[str]) -> bool:
    """Whether this file could hold one of the wanted movie ids, judged by name alone."""
    return any(w == path.stem or w.startswith(f"{path.stem}__P") for w in wanted)


def _open_movies(paths: list[Path], cfg: Config) -> list[MovieSource]:
    """Every movie in these files; one unreadable file is skipped, not fatal."""
    sources: list[MovieSource] = []
    for path in paths:
        try:
            if path.suffix.lower() == ".nd2":
                for pos in _nd2_positions(path, cfg):
                    sources.append(ND2Movie(path, cfg, position=pos))
            else:
                sources.append(TiffMovie(path, cfg))
        except Exception as exc:
            warnings.warn(f"skipping {path.name}: {exc}", stacklevel=3)
    return sources


def _pick(sources: list[MovieSource], wanted: set[str]):
    """The wanted movies, the ids on offer, and the rest closed."""
    selected, seen = [], set()
    for source in sources:
        seen.add(source.id)
        if source.id in wanted:
            selected.append(source)
        else:
            source.close()
    return selected, seen


def discover_movies(cfg: Config, only: list[str] | None = None) -> list[MovieSource]:
    """Open every movie under ``paths.video_dir`` (one per ND2 position), or only the ids in ``only``."""
    video_dir = cfg.paths.video_dir
    if not video_dir.exists():
        raise FileNotFoundError(f"paths.video_dir does not exist: {video_dir}")

    files: list[Path] = []
    for pattern in cfg.paths.patterns:
        files.extend(sorted(video_dir.glob(pattern)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"no files matching {cfg.paths.patterns} in {video_dir}")

    wanted = set(only or ())
    if not wanted:
        return _open_movies(files, cfg)

    shortlist = [p for p in files if _may_hold(p, wanted)]
    selected, seen = _pick(_open_movies(shortlist, cfg), wanted)
    if wanted - seen and len(shortlist) != len(files):
        # The name shortlist missed some; search every file.
        for source in selected:
            source.close()
        selected, seen = _pick(_open_movies(files, cfg), wanted)
    missing = wanted - seen
    if missing:
        for source in selected:
            source.close()
        raise ValueError(
            f"unknown movie id(s) {sorted(missing)}; available: {', '.join(sorted(seen))}"
        )
    return selected


def pixel_size_um(cfg: Config, movie: dict) -> float | None:
    """A prepared movie's pixel size in um from its header ``movie``: for an ND2,
    ``nd2.pixel_size_um`` or else the file's; for a TIFF, ``tiff.pixel_size_um``."""
    source = str(movie.get("source_file", ""))
    if not source:
        return movie.get("pixel_size_um") or cfg.tiff.pixel_size_um
    if source.lower().endswith(".nd2"):
        override = cfg.nd2.pixel_size_um
        if not isinstance(override, str):
            return float(override)
        found = movie.get("pixel_size_um")
        return float(found) if found else None
    return cfg.tiff.pixel_size_um


def open_movie(cfg: Config, movie_id: str) -> MovieSource:
    """Open one movie by its id."""
    sources = discover_movies(cfg, only=[movie_id])
    return sources[0]
