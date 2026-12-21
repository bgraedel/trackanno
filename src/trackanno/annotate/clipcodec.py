"""H.264 clips through the ffmpeg that imageio-ffmpeg ships.

A clip is one H.264 stream of greyscale (4:0:0) frames: uint8 values go in and come out without a
colour conversion, at any width and height, and ``crf`` 0 is lossless. Each stream starts with a
keyframe, so a file of streams back to back can be read one clip at a time from its offsets.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

__all__ = ["CODEC", "PRESET", "encode", "decode", "encode_file"]

CODEC = "h264"
# On camera noise, medium was within 5% of faster in size and error, at 1.7 times the time.
PRESET = "faster"
# Per clip; a stuck ffmpeg fails the clip rather than the window.
TIMEOUT_S = 120
# Parallel encoders, one x264 thread each.
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
# Clips read and encoded ahead of the one being written.
AHEAD = 2 * WORKERS


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:      # pragma: no cover - a declared dependency
        raise RuntimeError("h264 clips need imageio-ffmpeg; reinstall trackanno") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str], data: bytes) -> bytes:
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        done = subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", *args],
                              input=data, capture_output=True, timeout=TIMEOUT_S, **extra)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg took over {TIMEOUT_S} s on one clip") from exc
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg failed: {message[-1] if message else done.returncode}")
    return done.stdout


def encode(clip: np.ndarray, crf: int) -> bytes:
    """``(T, H, W)`` uint8 as one H.264 stream at x264 ``crf``."""
    clip = np.ascontiguousarray(clip, dtype=np.uint8)
    if clip.ndim != 3 or 0 in clip.shape:
        raise ValueError(f"a clip is (frames, height, width), got {clip.shape}")
    _, height, width = clip.shape
    return _run([
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-framerate", "25",
        "-i", "-", "-an", "-c:v", "libx264", "-preset", PRESET, "-crf", str(int(crf)),
        "-threads", "1", "-pix_fmt", "gray", "-fps_mode", "passthrough",
        # Drops the SEI x264 writes into every stream (its settings, about 600 bytes).
        "-bsf:v", "filter_units=remove_types=6",
        "-f", "h264", "-",
    ], clip.tobytes())


def decode(data: bytes, shape: tuple[int, int, int]) -> np.ndarray:
    """One stream as a read-only ``(T, H, W)`` uint8 array; raises unless it holds ``T`` frames."""
    frames, height, width = (int(v) for v in shape)
    out = _run(["-threads", "1", "-f", "h264", "-i", "-", "-an", "-fps_mode", "passthrough",
                "-f", "rawvideo", "-pix_fmt", "gray", "-"], bytes(data))
    per_frame = height * width
    if len(out) != frames * per_frame:
        raise ValueError(f"the stream decodes to {len(out) / per_frame:g} frames of "
                         f"{width}x{height}, not {frames}")
    return np.frombuffer(out, dtype=np.uint8).reshape(frames, height, width)


def encode_file(read: Callable[[int], np.ndarray], n_clips: int, crf: int, video: Path,
                offsets: Path, progress=None) -> int:
    """Encode clips ``read(0..n_clips-1)`` into ``video`` and their byte offsets into ``offsets``.

    ``offsets`` holds ``n_clips + 1`` int64 values; clip ``i`` is ``video[off[i]:off[i + 1]]``.
    Returns the bytes written.
    """
    bounds = np.zeros(n_clips + 1, dtype=np.int64)
    pending: deque[Future] = deque()
    pool = ThreadPoolExecutor(WORKERS)
    try:
        ahead = iter(range(n_clips))
        rows = progress(range(n_clips)) if progress else range(n_clips)
        with open(video, "wb") as fh:
            for row in rows:
                # At most AHEAD clips in memory, however slow the disk written to.
                for nxt in itertools.islice(ahead, AHEAD - len(pending)):
                    pending.append(pool.submit(lambda r: encode(read(r), crf), nxt))
                data = pending.popleft().result()
                fh.write(data)
                bounds[row + 1] = bounds[row] + len(data)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    with open(offsets, "wb") as fh:
        np.save(fh, bounds)
    return int(bounds[-1])
