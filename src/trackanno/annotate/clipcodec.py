"""H.264 clips through the ffmpeg that imageio-ffmpeg ships.

A clip is one H.264 stream of greyscale (4:0:0) frames: uint8 values go in and come out without a
colour conversion, at any width and height, and ``crf`` 0 is lossless. Each stream starts with a
keyframe, so a file of streams back to back can be read one clip at a time from its byte range.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

__all__ = ["PRESET", "encode", "decode", "VideoWriter"]

# On camera noise, medium was within 5% of faster in size and error, at 1.7 times the time.
PRESET = "faster"
# Per clip; a stuck ffmpeg fails the clip rather than the window.
TIMEOUT_S = 120
# Parallel encoders, one x264 thread each.
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
# Clips handed to the encoders and not yet written.
AHEAD = 2 * WORKERS


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:      # pragma: no cover - a declared dependency
        raise RuntimeError("h264 clips need imageio-ffmpeg; reinstall trackanno") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str], data) -> bytes:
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
    # No copy for a C-ordered uint8 array, a memmap row included.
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
    ], memoryview(clip).cast("B"))


def decode(data, shape: tuple[int, int, int]) -> np.ndarray:
    """One stream (bytes-like) as a read-only ``(T, H, W)`` uint8 array; raises unless it holds
    ``T`` frames."""
    frames, height, width = (int(v) for v in shape)
    out = _run(["-threads", "1", "-f", "h264", "-i", "-", "-an", "-fps_mode", "passthrough",
                "-f", "rawvideo", "-pix_fmt", "gray", "-"], data)
    per_frame = height * width
    if len(out) != frames * per_frame:
        raise ValueError(f"the stream decodes to {len(out) / per_frame:g} frames of "
                         f"{width}x{height}, not {frames}")
    return np.frombuffer(out, dtype=np.uint8).reshape(frames, height, width)


class VideoWriter:
    """Encode clips on WORKERS threads and append them to ``video`` in the order added.

    At most AHEAD clips wait for the writer, however slow the disk. ``ranges`` holds each
    clip's ``[start, stop)`` bytes in the file, by the row it was added under.
    """

    def __init__(self, video: Path, n_clips: int, crf: int):
        self.ranges = np.zeros((n_clips, 2), dtype=np.int64)
        self._crf = int(crf)
        self._written = 0
        self._pending: deque[tuple[int, Future]] = deque()
        self._pool = ThreadPoolExecutor(WORKERS)
        self._fh = open(video, "wb")

    def add(self, row: int, read: Callable[[], np.ndarray]) -> None:
        """Encode ``read()`` as clip ``row``; ``read`` runs on an encoder thread."""
        if len(self._pending) >= AHEAD:
            self._write_next()
        self._pending.append((row, self._pool.submit(lambda: encode(read(), self._crf))))

    def _write_next(self) -> None:
        row, future = self._pending.popleft()
        data = future.result()
        self._fh.write(data)
        self.ranges[row] = (self._written, self._written + len(data))
        self._written += len(data)

    def finish(self) -> int:
        """Write what is still encoding and close; returns the bytes written."""
        try:
            while self._pending:
                self._write_next()
        finally:
            self.close()
        return self._written

    def close(self) -> None:
        """Stop without writing the rest (on error)."""
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
        self._fh.close()
