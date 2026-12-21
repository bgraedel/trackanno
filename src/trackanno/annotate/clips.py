"""Clip planning, crop geometry and the pre-cropped ``S x S`` clip cache.

Crops follow the track, are zero-padded at the frame edge and downscaled into ``S`` when larger.
Pixels are uint8 under one wide mapping per movie; the annotation window sets the contrast.
A movie's pixels are raw (``clips.dat``) or, where ``clip_storage.json`` says so, H.264
(``clips.h264``); :class:`ClipStore` reads either."""

from __future__ import annotations

import json
import os
import sys
import threading
import warnings
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import FIXED_SETTINGS, Config, Normalize
from ..video.movies import Normalizer
from ..video.readahead import ReadAhead
from . import clipcodec

CROP_FROM = FIXED_SETTINGS["clips.crop_from"]            # bbox: p95 box extent
SMOOTH_WINDOW = FIXED_SETTINGS["clips.smooth_window"]    # frames, follow: smooth
MAX_SIZE = FIXED_SETTINGS["clips.max_size"]              # cap on an auto crop size
CONTEXT_TRACKS = FIXED_SETTINGS["clips.context_tracks"]  # record neighbours in the crop
MAX_CLIPS_PER_TRACK = FIXED_SETTINGS["clips.max_clips_per_track"]  # 0 is unlimited

__all__ = [
    "ClipSpec", "clip_id_for", "plan_clips", "border_flags", "drop_border_rows",
    "too_much_border", "choose_crop_size", "finalise_geometry",
    "build_box_table", "write_clip_cache", "cache_normalizer", "ClipStore", "StagedWrite",
    "cut_pixels", "stage_cut", "stage_encode", "read_storage", "cache_bytes", "RAW", "H264",
    "PIXEL_FILES", "STORAGE_KNOBS",
]

# How a movie's clip pixels are stored: raw unless STORAGE_FILE says h264.
RAW, H264 = "raw", "h264"
# Clips settings that change only how pixels are stored, not what they are.
STORAGE_KNOBS = ("storage", "crf")

CACHE_FILE = "clips.dat"
VIDEO_FILE = "clips.h264"
# Each clip's [start, stop) bytes in VIDEO_FILE, by row.
OFFSETS_FILE = "clip_offsets.npy"
STORAGE_FILE = "clip_storage.json"
# The files holding a movie's pixels under each storage, the h264 marker first.
PIXEL_FILES = {RAW: (CACHE_FILE,), H264: (STORAGE_FILE, VIDEO_FILE, OFFSETS_FILE)}
# Clips in progress at once, in bytes, above which an h264 cut stages raw pixels on disk.
STREAM_LIMIT = 2 * 1024 ** 3
MANIFEST_FILE = "clips.parquet"
BOXES_FILE = "clip_boxes.parquet"
ORIGINS_FILE = "clip_origins.npy"
FEATURES_FILE = "instance_features.npy"
HEADER_FILE = "cache.json"
TRACKS_FILE = "tracks.parquet"
NORM_FILE = "norm.json"
DONE_FILE = "prepare_done.json"
# The detection stage's marker; DONE_FILE alone means the clips are cut.
DETECT_FILE = "detect_done.json"


@dataclass
class ClipSpec:
    """One annotatable unit, before the pixels are cut."""

    clip_id: str
    movie_id: str
    track_id: int
    f_start: int
    f_end: int              # exclusive
    crop_x0: int            # original full-frame pixel coords
    crop_y0: int
    crop_w: int
    crop_h: int
    scale: float            # cache px per original px (1.0 unless downscaled)
    n_present: int          # frames in the window where the track was detected
    mean_conf: float


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def clip_id_for(movie_id: str, track_id: int, f_start: int) -> str:
    """The clip id joining the CSV, manifest and feature tables for a (movie, track, window)."""
    return f"{movie_id}__t{int(track_id):04d}__f{int(f_start):06d}"


def _windows(cfg: Config, n_frames: int) -> list[tuple[int, int]]:
    """The movie-wide window grid, shared by all tracks."""
    length, stride = cfg.clips.frames, cfg.clips.stride
    if cfg.clips.window_mode == "first":
        return [(0, min(length, n_frames))] if n_frames >= cfg.clips.min_clip_frames else []
    out = []
    start = 0
    while start + cfg.clips.min_clip_frames <= n_frames:
        out.append((start, min(start + length, n_frames)))
        start += stride
    return out


def _hold_fill(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Fill gaps (frames where the track was not detected) from the nearest hit."""
    if present.all():
        return values
    idx = np.flatnonzero(present)
    if idx.size == 0:
        return values
    all_idx = np.arange(values.shape[0])
    nearest = idx[np.clip(np.searchsorted(idx, all_idx), 0, idx.size - 1)]
    prev = idx[np.clip(np.searchsorted(idx, all_idx, side="right") - 1, 0, idx.size - 1)]
    pick = np.where(np.abs(nearest - all_idx) <= np.abs(prev - all_idx), nearest, prev)
    out = values.copy()
    out[~present] = values[pick[~present]]
    return out


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along axis 0, with edge padding."""
    if window <= 1 or values.shape[0] <= 2:
        return values
    half = max(1, window // 2)
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    return np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(values.shape[1])],
        axis=1,
    )


BORDER_BOX_COLUMNS = ("x1", "y1", "x2", "y2")
# Column on the planner's copy of the tracks table.
_AT_BORDER = "_at_border"


def border_flags(tracks: pd.DataFrame, frame_size, cfg: Config) -> "pd.Series":
    """Per detection, whether its box is within ``tracking.border_margin_px`` of the frame edge."""
    off = pd.Series(False, index=tracks.index, dtype=bool)
    if int(cfg.tracking.border_margin_px) <= 0 or tracks.empty:
        return off
    if frame_size is None:
        raise ValueError("tracking.border_margin_px needs the frame size, which was not given")
    if any(c not in tracks.columns for c in BORDER_BOX_COLUMNS):
        raise ValueError(
            f"tracking.border_margin_px needs {', '.join(BORDER_BOX_COLUMNS)} in the tracks "
            "table; re-run detection"
        )
    height, width = int(frame_size[0]), int(frame_size[1])
    m = float(cfg.tracking.border_margin_px)
    x1 = pd.to_numeric(tracks["x1"], errors="coerce").to_numpy(dtype=float)
    y1 = pd.to_numeric(tracks["y1"], errors="coerce").to_numpy(dtype=float)
    x2 = pd.to_numeric(tracks["x2"], errors="coerce").to_numpy(dtype=float)
    y2 = pd.to_numeric(tracks["y2"], errors="coerce").to_numpy(dtype=float)
    at_edge = (x1 <= m) | (y1 <= m) | (x2 >= width - m) | (y2 >= height - m)
    return pd.Series(at_edge, index=tracks.index, dtype=bool)


def drop_border_rows(tracks: pd.DataFrame, frame_size, cfg: Config
                     ) -> tuple[pd.DataFrame, dict[int, float]]:
    """``tracks`` without edge detections, and the fraction removed per affected track."""
    flags = border_flags(tracks, frame_size, cfg)
    if not flags.any():
        return tracks, {}
    share = flags.groupby(tracks["track_id"].to_numpy()).mean()
    return tracks[~flags.to_numpy()], {
        int(t): float(v) for t, v in share.items() if v > 0
    }


def too_much_border(n_border: int, n_present: int, cfg: Config) -> bool:
    """Whether a window's fraction of edge detections exceeds ``tracking.border_max_frac``."""
    if n_border <= 0:
        return False
    return n_border / (n_border + n_present) > float(cfg.tracking.border_max_frac)


def plan_clips(tracks: pd.DataFrame, movie_id: str, n_frames: int, cfg: Config,
               frame_size=None, at_border: dict | None = None) -> list[ClipSpec]:
    """Clip specs from a movie's tracks table, reading no pixels.

    ``frame_size`` is ``(height, width)``; ``at_border`` receives each edge track's edge fraction."""
    if tracks.empty:
        return []

    # Edge detections count toward neither min_track_length nor a clip's frames.
    edge_flags = border_flags(tracks, frame_size, cfg).to_numpy()
    if at_border is not None and edge_flags.any():
        share = pd.Series(edge_flags).groupby(tracks["track_id"].to_numpy()).mean()
        at_border.update({int(t): float(v) for t, v in share.items() if v > 0})

    counts = pd.Series(~edge_flags).groupby(tracks["track_id"].to_numpy()).sum()
    keep = counts[counts >= cfg.tracking.min_track_length].index
    kept_rows = tracks["track_id"].isin(keep).to_numpy()
    tracks, edge_flags = tracks[kept_rows], edge_flags[kept_rows]
    if tracks.empty:
        return []
    tracks = tracks.assign(**{_AT_BORDER: edge_flags})

    windows = _windows(cfg, n_frames)
    length = cfg.clips.frames
    specs: list[ClipSpec] = []

    for track_id, tdf in tracks.groupby("track_id", sort=True):
        tdf = tdf.sort_values("frame")
        frames = tdf["frame"].to_numpy()
        edge = tdf[_AT_BORDER].to_numpy()
        made = 0
        for f_start, f_end in windows:
            inside = (frames >= f_start) & (frames < f_end)
            sel = inside & ~edge
            n_present = int(sel.sum())
            if n_present < cfg.clips.min_clip_frames:
                continue
            if too_much_border(int((inside & edge).sum()), n_present, cfg):
                continue

            sub = tdf.iloc[np.flatnonzero(sel)]
            span = f_end - f_start
            offsets = sub["frame"].to_numpy() - f_start

            # Per-frame boxes, gaps held from the nearest detected frame.
            boxes = np.full((span, 4), np.nan, dtype=np.float64)
            boxes[offsets] = sub[["x1", "y1", "x2", "y2"]].to_numpy()
            present = np.zeros(span, bool)
            present[offsets] = True
            boxes = _hold_fill(boxes, present)

            centres = np.stack(
                [(boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1
            )
            extents = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])

            if cfg.clips.follow == "track":
                path = centres
            elif cfg.clips.follow == "fixed":
                path = np.repeat(centres.mean(axis=0, keepdims=True), span, axis=0)
            else:
                path = _moving_average(centres, SMOOTH_WINDOW)

            if CROP_FROM == "union":
                base = float(np.nanmax(
                    [boxes[:, 2].max() - boxes[:, 0].min(), boxes[:, 3].max() - boxes[:, 1].min()]
                ))
            else:
                base = float(np.percentile(extents, 95))

            # Also big enough to hold the animal around the (smoothed) centre.
            reach = np.max(np.abs(
                np.concatenate([boxes[:, :2] - path, boxes[:, 2:] - path], axis=1)
            ), axis=1)
            need = int(np.ceil(max(base * cfg.clips.pad, float(reach.max()) * 2.0 * 1.1)))
            need = max(need, 16)

            specs.append(
                ClipSpec(
                    clip_id=clip_id_for(movie_id, int(track_id), int(f_start)),
                    movie_id=movie_id,
                    track_id=int(track_id),
                    f_start=int(f_start),
                    f_end=int(f_end),
                    crop_x0=0, crop_y0=0,           # filled by finalise_geometry
                    crop_w=need, crop_h=need,
                    scale=1.0,
                    n_present=n_present,
                    mean_conf=float(sub["conf"].mean()),
                )
            )
            # Per-frame crop centres, consumed by finalise_geometry.
            padded_path = np.repeat(path[-1:], length - span, axis=0) if span < length else None
            specs[-1].__dict__["_path"] = (
                np.concatenate([path, padded_path], axis=0) if padded_path is not None else path
            )

            made += 1
            if cfg.clips.window_mode == "first_per_track":
                break
            if MAX_CLIPS_PER_TRACK and made >= MAX_CLIPS_PER_TRACK:
                break

    return specs


def choose_crop_size(specs: list[ClipSpec], cfg: Config) -> int:
    """Uniform cache side length S, in cache pixels."""
    if isinstance(cfg.clips.crop_size, int):
        return max(16, int(cfg.clips.crop_size))
    if not specs:
        return 64
    needed = np.array([s.crop_w for s in specs], dtype=float)
    size = int(np.ceil(np.percentile(needed, 99) / 16.0) * 16)
    return int(np.clip(size, 32, MAX_SIZE))


def finalise_geometry(specs: list[ClipSpec], size: int, n_frames: int) -> np.ndarray:
    """Fix each clip's crop size and scale; returns ``(n_clips, T, 2)`` per-frame crop origins."""
    origins = np.zeros((len(specs), n_frames, 2), dtype=np.int32)
    for row, s in enumerate(specs):
        path = s.__dict__.pop("_path", None)
        if path is None:
            raise ValueError(
                f"{s.clip_id}: no crop path; call finalise_geometry() once, on specs "
                "from plan_clips()"
            )

        # Crop S px at 1:1 if it fits, else crop what is needed and downscale.
        side = size if s.crop_w <= size else s.crop_w
        s.crop_w = s.crop_h = int(side)
        s.scale = size / float(side)

        # Not clamped into the frame; `_crop` pads with black.
        corners = np.round(path - side / 2.0).astype(np.int64)
        origins[row] = corners.astype(np.int32)

        s.crop_x0 = int(corners[0, 0])
        s.crop_y0 = int(corners[0, 1])
    return origins


# --------------------------------------------------------------------------- #
# overlay geometry (target + neighbours, in cache coordinates)
# --------------------------------------------------------------------------- #
def build_box_table(
    specs: list[ClipSpec], origins: np.ndarray, tracks: pd.DataFrame, cfg: Config,
    n_kpts: int,
) -> pd.DataFrame:
    """Per clip and frame, the target's box and neighbours inside the crop, in cache pixels."""
    if not specs or tracks.empty:
        return pd.DataFrame()

    # Stable, so detections keep their order within a frame.
    order = np.argsort(tracks["frame"].to_numpy(), kind="stable")
    frames = tracks["frame"].to_numpy()[order].astype(np.int64)
    ids = tracks["track_id"].to_numpy()[order].astype(np.int64)
    boxes = tracks[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)[order]
    confs = tracks["conf"].to_numpy(dtype=np.float64)[order]

    kx = [f"kp_x_{k}" for k in range(n_kpts)]
    ky = [f"kp_y_{k}" for k in range(n_kpts)]
    kc = [f"kp_c_{k}" for k in range(n_kpts)]
    has_kpts = n_kpts > 0 and all(c in tracks.columns for c in kx)
    if has_kpts:
        kpx = tracks[kx].to_numpy(dtype=np.float64)[order]
        kpy = tracks[ky].to_numpy(dtype=np.float64)[order]
        kpc = tracks[kc].to_numpy(dtype=np.float64)[order]

    parts: list[dict] = []
    for row, s in enumerate(specs):
        lo = int(np.searchsorted(frames, s.f_start, side="left"))
        hi = int(np.searchsorted(frames, s.f_end, side="left"))
        if hi <= lo:
            continue
        t = frames[lo:hi] - s.f_start
        x0 = origins[row, t, 0].astype(np.float64)
        y0 = origins[row, t, 1].astype(np.float64)
        window, target = boxes[lo:hi], ids[lo:hi]
        if CONTEXT_TRACKS:
            keep = (
                (window[:, 2] > x0) & (window[:, 0] < x0 + s.crop_w)
                & (window[:, 3] > y0) & (window[:, 1] < y0 + s.crop_h)
            )
        else:
            keep = target == s.track_id
        pick = np.flatnonzero(keep)
        if pick.size == 0:
            continue
        sc, x0, y0 = s.scale, x0[pick], y0[pick]
        part = {
            "row": np.full(pick.size, row, dtype=np.int32),
            "t": t[pick].astype(np.int16),
            "track_id": target[pick].astype(np.int32),
            "is_target": target[pick] == s.track_id,
            "x1": (window[pick, 0] - x0) * sc,
            "y1": (window[pick, 1] - y0) * sc,
            "x2": (window[pick, 2] - x0) * sc,
            "y2": (window[pick, 3] - y0) * sc,
            "conf": confs[lo:hi][pick],
        }
        if has_kpts:
            for k in range(n_kpts):
                part[kx[k]] = (kpx[lo:hi][pick, k] - x0) * sc
                part[ky[k]] = (kpy[lo:hi][pick, k] - y0) * sc
                part[kc[k]] = kpc[lo:hi][pick, k]
        parts.append(part)

    if not parts:
        return pd.DataFrame()
    return pd.DataFrame(
        {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    )


# --------------------------------------------------------------------------- #
# cache writing
# --------------------------------------------------------------------------- #
def cache_normalizer(movie, detected=None):
    """One mapping for the whole movie that clips almost nothing; uint8 movies are kept as is.

    Takes the range recorded by detection in ``detected``, else samples the movie.
    """
    if np.dtype(movie.dtype) == np.uint8:
        return Normalizer(0.0, 255.0)
    span = detected.cache_range if detected else None
    if span is None:
        span = Normalizer.from_movie(movie, Normalize(mode="fixed")).cache_range
    return Normalizer(*span)


def write_clip_cache(
    movie,
    specs: list[ClipSpec],
    origins: np.ndarray,
    size: int,
    out_dir: Path,
    normalizer,
    cfg: Config,
    progress=None,
    staged: "StagedWrite | None" = None,
) -> int:
    """Cut every clip's pixels in one sequential pass, reading each frame once.

    ``normalizer`` is one mapping for the whole movie (see ``cache_normalizer``). Pixels are
    stored as ``clips.storage`` says. Returns the bytes they take.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_clips, length = len(specs), cfg.clips.frames

    header = {
        "n_clips": n_clips,
        "frames": length,
        "size": size,
        "dtype": "uint8",
        "movie": movie.describe(),
        # Raw intensity of cache values 0 and 255.
        "intensity": {"lo": float(np.ravel(normalizer.lo)[0]),
                      "hi": float(np.ravel(normalizer.hi)[0])},
    }

    # Staged and renamed at the end; a caller's ``staged`` commits other files with it.
    owned = staged is None
    staged = staged or StagedWrite(out_dir)
    staged.path(HEADER_FILE).write_text(json.dumps(header, indent=2), encoding="utf-8")

    if n_clips == 0:
        staged.path(CACHE_FILE).write_bytes(b"")
        for name in PIXEL_FILES[H264]:
            staged.drop(name)
        if owned:
            staged.commit()
        return 0

    try:
        # A file object stops np.save appending ".npy" to the staged name.
        with open(staged.path(ORIGINS_FILE), "wb") as fh:
            np.save(fh, origins)
        written = stage_cut(movie, specs, origins, size, normalizer, length, staged,
                            cfg.clips.storage, cfg.clips.crf, progress)
    except BaseException:
        staged.discard()
        raise

    if owned:
        staged.commit()
    return written


def stage_cut(movie, specs: list[ClipSpec], origins: np.ndarray, size: int, normalizer,
              length: int, staged: "StagedWrite", storage: str, crf: int,
              progress=None) -> int:
    """Cut every clip from ``movie`` into ``staged`` as ``storage``; returns the bytes staged.

    h264 encodes each clip as soon as its last frame is cut, so no raw pixels reach the disk;
    only when more than STREAM_LIMIT of clips are in progress at once is a raw cut staged first.
    """
    shape = (len(specs), length, size)
    if storage == H264 and _peak_bytes(specs, length, size) <= STREAM_LIMIT:
        return _stage_video(staged, shape, crf, lambda writer: _cut_into(
            writer, movie, specs, origins, size, normalizer, length, progress))
    raw = staged.path(CACHE_FILE)
    cut_pixels(movie, specs, origins, size, raw, normalizer, length, progress)
    if storage == H264:
        written = stage_encode(raw, shape, crf, staged)
        raw.unlink()
        return written
    for name in PIXEL_FILES[H264]:
        staged.drop(name)
    return len(specs) * length * size * size


def _crops(movie, specs: list[ClipSpec], origins: np.ndarray, size: int, normalizer,
           progress=None):
    """``(row, t, crop)`` for every clip frame, in movie frame order, reading each frame once."""
    import cv2

    # frame -> [(row, spec), ...]
    needed: dict[int, list[tuple[int, ClipSpec]]] = {}
    for row, s in enumerate(specs):
        for f in range(s.f_start, s.f_end):
            needed.setdefault(f, []).append((row, s))

    height, width = movie.height, movie.width
    # The next frames are read while this one is cropped.
    frames = ReadAhead(sorted(needed), lambda f: normalizer.to_u8(movie.frame(f), f))
    for frame_idx, u8 in progress(frames) if progress else frames:
        for row, s in needed[frame_idx]:
            t = frame_idx - s.f_start
            crop = _crop(
                u8, int(origins[row, t, 0]), int(origins[row, t, 1]),
                s.crop_w, s.crop_h, height, width,
            )
            if crop.shape[0] != size or crop.shape[1] != size:
                interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
                crop = cv2.resize(crop, (size, size), interpolation=interp)
            yield row, t, crop


def cut_pixels(movie, specs: list[ClipSpec], origins: np.ndarray, size: int, path: Path,
               normalizer, length: int, progress=None) -> None:
    """Write every clip's raw pixels to ``path``, ``(n_clips, length, size, size)`` uint8."""
    try:
        cache = np.memmap(path, dtype=np.uint8, mode="w+",
                          shape=(len(specs), length, size, size))
    except OSError as exc:
        raise OSError(
            f"could not write the clip cache in {path.parent} ({exc}); close any other "
            "program that has it open and run again"
        ) from exc
    try:
        for row, t, crop in _crops(movie, specs, origins, size, normalizer, progress):
            cache[row, t] = crop
        cache.flush()
    finally:
        # Release the memmap; Windows cannot unlink or rename a mapped file.
        del cache


def _peak_bytes(specs: list[ClipSpec], length: int, size: int) -> int:
    """Memory a streamed cut holds at most: the clips in progress at one frame, plus those
    waiting for the encoders."""
    delta = np.zeros(max(s.f_end for s in specs) + 1, dtype=np.int64)
    np.add.at(delta, [s.f_start for s in specs], 1)
    np.add.at(delta, [s.f_end for s in specs], -1)
    return (int(np.cumsum(delta).max()) + clipcodec.AHEAD) * length * size * size


def _cut_into(writer: clipcodec.VideoWriter, movie, specs: list[ClipSpec], origins: np.ndarray,
              size: int, normalizer, length: int, progress=None) -> None:
    """Hand each clip to ``writer`` once its last frame is cut; only clips in progress are held."""
    started: dict[int, np.ndarray] = {}
    for row, t, crop in _crops(movie, specs, origins, size, normalizer, progress):
        clip = started.get(row)
        if clip is None:
            # Zeros past a short window's end, as in clips.dat.
            clip = started[row] = np.zeros((length, size, size), dtype=np.uint8)
        clip[t] = crop
        if t == specs[row].f_end - specs[row].f_start - 1:
            done = started.pop(row)
            writer.add(row, lambda c=done: c)


def stage_encode(raw: Path, shape: tuple[int, int, int], crf: int, staged: "StagedWrite",
                 progress=None) -> int:
    """Stage the raw cache at ``raw``, ``(n_clips, frames, size)``, as h264; returns its bytes.

    ``clips.dat`` is dropped at commit.
    """
    n, frames, size = (int(v) for v in shape)
    cache = np.memmap(raw, dtype=np.uint8, mode="r", shape=(n, frames, size, size))

    def feed(writer: clipcodec.VideoWriter) -> None:
        for row in progress(range(n)) if progress else range(n):
            # Read on the encoder thread, straight from the memmap.
            writer.add(row, lambda r=row: cache[r])

    try:
        return _stage_video(staged, (n, frames, size), crf, feed)
    finally:
        del cache


def _stage_video(staged: "StagedWrite", shape: tuple[int, int, int], crf: int, feed) -> int:
    """Stage the clips ``feed(writer)`` adds as clips.h264, its offsets and STORAGE_FILE."""
    n, frames, size = (int(v) for v in shape)
    writer = clipcodec.VideoWriter(staged.path(VIDEO_FILE), n, crf)
    try:
        feed(writer)
        written = writer.finish()
    except BaseException:
        writer.close()
        raise
    with open(staged.path(OFFSETS_FILE), "wb") as fh:
        np.save(fh, writer.ranges)
    marker = {"storage": H264, "encoder": "libx264", "preset": clipcodec.PRESET,
              "crf": int(crf), "n_clips": n, "frames": frames, "size": size}
    # Staged after the video, so it lands last and switches the movie over.
    staged.path(STORAGE_FILE).write_text(json.dumps(marker, indent=2), encoding="utf-8")
    staged.drop(CACHE_FILE)
    return written


def read_storage(movie_dir: Path) -> dict:
    """The movie's STORAGE_FILE, or ``{"storage": "raw"}`` without one."""
    try:
        return json.loads((Path(movie_dir) / STORAGE_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"storage": RAW}


def cache_bytes(movie_dir: Path, marker: dict | None = None) -> int:
    """Bytes the movie's clip pixels take on disk, a clips.dat left beside the video included.

    ``marker`` is the movie's STORAGE_FILE when the caller has read it.
    """
    marker = read_storage(movie_dir) if marker is None else marker
    names = (CACHE_FILE, VIDEO_FILE) if marker.get("storage") == H264 else (CACHE_FILE,)
    total = 0
    for name in names:
        try:
            total += (Path(movie_dir) / name).stat().st_size
        except FileNotFoundError:
            pass
    return total


def _in_use(path: Path) -> bool:
    """Whether another program holds ``path`` open so it cannot be removed (Windows only)."""
    if sys.platform != "win32":
        return False
    probe = path.with_name(path.name + StagedWrite.PROBE)
    try:
        path.replace(probe)
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    probe.replace(path)
    return False


class StagedWrite:
    """Write files beside their real names, then rename them in, header last."""

    SUFFIX = ".part"
    PROBE = ".probe"

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self._names: list[str] = []
        self._drops: list[str] = []
        try:
            names = os.listdir(self.out_dir)
        except FileNotFoundError:
            names = []
        for name in names:
            if name.endswith(self.SUFFIX):
                # Left by a crashed run.
                (self.out_dir / name).unlink(missing_ok=True)
            elif name.endswith(self.PROBE) and name[: -len(self.PROBE)] not in names:
                # A probe interrupted between its two renames.
                (self.out_dir / name).replace(self.out_dir / name[: -len(self.PROBE)])

    def path(self, name: str) -> Path:
        if name not in self._names:
            self._names.append(name)
        return self.out_dir / (name + self.SUFFIX)

    def drop(self, name: str) -> None:
        """Delete ``name`` at commit, in the order dropped, unless a staged file replaces it.

        With a new header the drops go while the movie has none; otherwise after the renames.
        """
        if name not in self._drops:
            self._drops.append(name)

    def check_drops(self) -> None:
        """Raise OSError if a file to drop is held open by another program."""
        present = set(os.listdir(self.out_dir))
        self._check_held([n for n in self._drops if n in present])

    def _check_held(self, names: list[str]) -> None:
        held = [n for n in names if _in_use(self.out_dir / n)]
        if held:
            raise OSError(f"{', '.join(held)} is open in another program, such as the "
                          "annotation window; close it and run again")

    _LAST = (MANIFEST_FILE, HEADER_FILE)

    def commit(self) -> None:
        """Rename the staged files in; raises OSError, changing nothing, if a drop is held."""
        present = set(os.listdir(self.out_dir))
        staged = [n for n in self._names if n + self.SUFFIX in present]
        drops = [n for n in self._drops if n in present and n not in staged]
        try:
            self._check_held(drops)
        except OSError:
            self.discard()
            raise
        new_header = HEADER_FILE in staged
        if new_header:
            (self.out_dir / HEADER_FILE).unlink(missing_ok=True)
            self._remove(drops)
        last = [n for n in self._LAST if n in staged]
        for name in [n for n in staged if n not in last] + last:
            (self.out_dir / (name + self.SUFFIX)).replace(self.out_dir / name)
        if not new_header:
            self._remove(drops)
        self._names.clear()
        self._drops.clear()

    def _remove(self, names: list[str]) -> None:
        for name in names:
            try:
                (self.out_dir / name).unlink(missing_ok=True)
            except OSError as exc:
                warnings.warn(f"{self.out_dir.name}: the old {name} could not be removed "
                              f"({exc}); delete it once no program has it open", stacklevel=3)

    def discard(self) -> None:
        for name in self._names:
            (self.out_dir / (name + self.SUFFIX)).unlink(missing_ok=True)
        self._names.clear()
        self._drops.clear()


def _crop(img: np.ndarray, x0: int, y0: int, w: int, h: int, height: int, width: int) -> np.ndarray:
    """Crop with zero padding where the window falls outside the frame."""
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(width, x0 + w), min(height, y0 + h)
    if sx0 == x0 and sy0 == y0 and sx1 == x0 + w and sy1 == y0 + h:
        return img[sy0:sy1, sx0:sx1]
    out = np.zeros((h, w), dtype=img.dtype)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def specs_to_frame(specs: list[ClipSpec]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(s) for s in specs])
    if not df.empty:
        df.insert(0, "row", np.arange(len(df), dtype=np.int32))
    return df


# --------------------------------------------------------------------------- #
# cache reading
# --------------------------------------------------------------------------- #
class ClipStore:
    """Read-only view over every prepared movie's clip cache, as one ordered index."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        if not self.work_dir.exists():
            raise FileNotFoundError(
                f"clip cache not found: {self.work_dir}; run `trackanno prepare` first"
            )

        manifests, boxes, self._headers = [], [], {}
        # Read while checking each movie: raw or h264, and an h264 movie's byte ranges.
        self._storage: dict[str, str] = {}
        self._offsets: dict[str, np.ndarray] = {}
        self.incomplete: dict[str, str] = {}
        for movie_dir in sorted(p for p in self.work_dir.iterdir() if p.is_dir()):
            man_path = movie_dir / MANIFEST_FILE
            if not man_path.exists():
                continue
            man = pd.read_parquet(man_path)
            if man.empty:
                continue
            reason, found = self._check(movie_dir, man)
            if reason:
                # A mismatched manifest would pair rows with the wrong pixels.
                self.incomplete[movie_dir.name] = reason
                warnings.warn(
                    f"{movie_dir.name}: {reason}; skipped, prepare it again with redo",
                    stacklevel=2,
                )
                continue
            manifests.append(man)
            self._headers[movie_dir.name] = found["header"]
            self._storage[movie_dir.name] = found["storage"]
            if found.get("ranges") is not None:
                self._offsets[movie_dir.name] = found["ranges"]
            box_path = movie_dir / BOXES_FILE
            if box_path.exists():
                bx = pd.read_parquet(box_path)
                if not bx.empty:
                    bx = bx.copy()
                    bx["movie_id"] = movie_dir.name
                    boxes.append(bx)

        if not manifests:
            raise FileNotFoundError(
                f"no prepared clips under {self.work_dir}; run `trackanno prepare` first"
            )

        self.manifest = (
            pd.concat(manifests, ignore_index=True)
            .sort_values(["movie_id", "track_id", "f_start"], kind="stable")
            .reset_index(drop=True)
        )
        self.boxes = (
            pd.concat(boxes, ignore_index=True).set_index(["movie_id", "row"]).sort_index()
            if boxes else pd.DataFrame()
        )
        self._closed = False
        self._mm: dict[str, np.memmap] = {}
        self._origins: dict[str, np.ndarray | None] = {}
        # Decoded h264 clips, most recent last; prefetch fills it ahead of the annotator.
        self._decoded: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        # Clips being decoded, so a second caller waits for the first.
        self._decoding: dict[tuple[str, int], Future] = {}
        # One open clips.h264 per movie, with a lock for its seek and read.
        self._videos: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._id_to_index = {cid: i for i, cid in enumerate(self.manifest["clip_id"])}

    # Decoded clips kept: the prefetched ones ahead and as many behind.
    DECODED_CLIPS = 2 * FIXED_SETTINGS["ui.prefetch"]

    @staticmethod
    def _inconsistent(movie_dir: Path, manifest: pd.DataFrame, header: dict | None = None,
                      marker: dict | None = None) -> str:
        """Why manifest, header and pixels disagree, or "" if they match.

        ``header`` and ``marker`` are cache.json and STORAGE_FILE when the caller has read them.
        """
        return ClipStore._check(movie_dir, manifest, header, marker)[0]

    @staticmethod
    def _check(movie_dir: Path, manifest: pd.DataFrame, header: dict | None = None,
               marker: dict | None = None) -> tuple[str, dict]:
        """``_inconsistent``'s reason, and the header, storage and byte ranges it read."""
        if header is None:
            try:
                header = json.loads((movie_dir / HEADER_FILE).read_text(encoding="utf-8"))
            except FileNotFoundError:
                return "cache.json is missing", {}
            except (OSError, ValueError) as exc:
                return f"cache.json is unreadable ({exc})", {}

        n_clips, frames = int(header.get("n_clips", -1)), int(header.get("frames", 0))
        size = int(header.get("size", 0))
        if n_clips != len(manifest):
            return (
                f"clips.parquet lists {len(manifest)} clips but cache.json says "
                f"{n_clips}; the cache was rebuilt but the manifest was not"
            ), {}

        if marker is None:
            try:
                marker = read_storage(movie_dir)
            except (OSError, ValueError) as exc:
                return f"{STORAGE_FILE} is unreadable ({exc})", {}
        found = {"header": header, "storage": marker.get("storage")}
        if found["storage"] == H264:
            if [marker.get(k) for k in ("n_clips", "frames", "size")] != [n_clips, frames, size]:
                return f"{STORAGE_FILE} does not describe the clips cache.json lists", found
            reason, found["ranges"] = ClipStore._video_inconsistent(movie_dir, n_clips)
            return reason, found
        if found["storage"] != RAW:
            return (f"{STORAGE_FILE} stores clips as {found['storage']!r}, which this "
                    "trackanno cannot read"), found

        try:
            actual = (movie_dir / CACHE_FILE).stat().st_size
        except FileNotFoundError:
            return "clips.dat is missing", found
        expected = n_clips * frames * size * size
        if actual != expected:
            return (
                f"clips.dat is {actual} bytes but {n_clips} clips need exactly "
                f"{expected}; it does not belong to this manifest"
            ), found
        return "", found

    @staticmethod
    def _video_inconsistent(movie_dir: Path, n_clips: int) -> tuple[str, np.ndarray | None]:
        """Why clips.h264 and its byte ranges do not hold ``n_clips`` clips, or "", and the
        ranges."""
        try:
            ranges = np.load(movie_dir / OFFSETS_FILE)
        except (OSError, ValueError) as exc:
            return f"{OFFSETS_FILE} is missing or unreadable ({exc})", None
        try:
            video = (movie_dir / VIDEO_FILE).stat().st_size
        except FileNotFoundError:
            return f"{VIDEO_FILE} is missing", None
        if ranges.shape != (n_clips, 2) or np.any(ranges[:, 1] <= ranges[:, 0]):
            return f"{OFFSETS_FILE} does not hold {n_clips} clips", None
        tiles = ranges[np.argsort(ranges[:, 0])]
        if tiles[0, 0] != 0 or np.any(tiles[1:, 0] != tiles[:-1, 1]) or tiles[-1, 1] != video:
            return (f"{VIDEO_FILE} is {video} bytes and its clips' byte ranges do not fill it; "
                    "it does not belong to this manifest"), None
        return "", ranges

    # -- basics ------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.manifest)

    def meta(self, index: int) -> pd.Series:
        return self.manifest.iloc[index]

    def index_of(self, clip_id: str) -> int | None:
        return self._id_to_index.get(clip_id)

    @property
    def movie_ids(self) -> list[str]:
        return sorted(self.manifest["movie_id"].unique().tolist())

    def header(self, movie_id: str) -> dict:
        return self._headers[movie_id]

    def storage(self, movie_id: str) -> str:
        """``raw`` or ``h264``: how this movie's pixels were on disk when the store opened."""
        return self._storage[movie_id]

    # -- pixels -------------------------------------------------------------- #
    def _check_open(self) -> None:
        if self._closed:
            # A late prefetch must not re-map a released file.
            raise RuntimeError("this clip cache has been closed")

    def _memmap(self, movie_id: str) -> np.memmap:
        self._check_open()
        mm = self._mm.get(movie_id)
        if mm is None:
            h = self._headers[movie_id]
            mm = np.memmap(
                self.work_dir / movie_id / CACHE_FILE,
                dtype=np.dtype(h["dtype"]),
                mode="r",
                shape=(h["n_clips"], h["frames"], h["size"], h["size"]),
            )
            self._mm[movie_id] = mm
        return mm

    def clip(self, index: int) -> np.ndarray:
        """(T, S, S) read-only uint8, whichever way the movie is stored."""
        m = self.meta(index)
        movie_id, row = str(m["movie_id"]), int(m["row"])
        if self._storage[movie_id] == H264:
            return self._decode(movie_id, row)
        return np.asarray(self._memmap(movie_id)[row])

    def touch(self, index: int) -> None:
        """Prefetch a clip: warm the OS page cache, or decode it into memory."""
        arr = self.clip(index)
        _ = int(arr[0, 0, 0]) + int(arr[-1, -1, -1])

    def _decode(self, movie_id: str, row: int) -> np.ndarray:
        """One h264 clip, decoded once however many threads ask, and kept while recent."""
        self._check_open()
        key = (movie_id, row)
        with self._lock:
            hit = self._decoded.get(key)
            if hit is not None:
                self._decoded.move_to_end(key)
                return hit
            pending = self._decoding.get(key)
            if pending is not None:
                waiting = True
            else:
                waiting, pending = False, Future()
                self._decoding[key] = pending
        if waiting:
            return pending.result()
        try:
            start, stop = (int(v) for v in self._offsets[movie_id][row])
            h = self._headers[movie_id]
            clip = clipcodec.decode(self._read(movie_id, start, stop - start),
                                    (h["frames"], h["size"], h["size"]))
        except BaseException as exc:
            with self._lock:
                self._decoding.pop(key, None)
            pending.set_exception(exc)
            raise
        with self._lock:
            self._decoding.pop(key, None)
            if not self._closed:
                self._decoded[key] = clip
                while len(self._decoded) > self.DECODED_CLIPS:
                    self._decoded.popitem(last=False)
        pending.set_result(clip)
        return clip

    def _read(self, movie_id: str, start: int, length: int) -> bytearray:
        """``length`` bytes of the movie's clips.h264 from ``start``, through one open handle."""
        with self._lock:
            self._check_open()
            video = self._videos.get(movie_id)
            if video is None:
                video = self._videos[movie_id] = (
                    open(self.work_dir / movie_id / VIDEO_FILE, "rb"), threading.Lock())
        fh, lock = video
        data = bytearray(length)
        with lock:
            fh.seek(start)
            got = fh.readinto(data)
        if got != length:
            raise ValueError(f"{VIDEO_FILE} is shorter than its byte ranges say")
        return data

    def origins(self, index: int) -> np.ndarray | None:
        """(T, 2) crop corners in original pixels; cache pixel xy maps to ``origins[t] + xy / scale``."""
        m = self.meta(index)
        movie_id = str(m["movie_id"])
        if movie_id not in self._origins:
            path = self.work_dir / movie_id / ORIGINS_FILE
            self._origins[movie_id] = np.load(path, mmap_mode="r") if path.exists() else None
        arr = self._origins[movie_id]
        return None if arr is None else np.asarray(arr[int(m["row"])])

    def close(self) -> None:
        """Release every memory map, so the cache can be rewritten (required on Windows)."""
        self._closed = True
        with self._lock:
            self._decoded.clear()
            videos, self._videos = self._videos, {}
        for fh, lock in videos.values():
            with lock:
                fh.close()
        for holder in (self._mm, self._origins):
            for key in list(holder):
                array = holder.pop(key, None)
                handle = getattr(array, "_mmap", None)
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass

    def clip_boxes(self, index: int) -> pd.DataFrame:
        """Overlay geometry for one clip, in cache pixel coordinates."""
        if self.boxes.empty:
            return pd.DataFrame()
        m = self.meta(index)
        key = (m["movie_id"], int(m["row"]))
        try:
            out = self.boxes.loc[[key]]
        except KeyError:
            return pd.DataFrame()
        return out.reset_index(drop=True)
