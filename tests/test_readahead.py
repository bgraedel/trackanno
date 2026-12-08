"""Frames are read once, ahead of the work on them."""

from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fixtures import StubDetector, prep_project

from trackanno.video.readahead import ReadAhead


def test_items_come_in_order_with_their_loads() -> None:
    for depth in (0, 1, 3):
        ahead = ReadAhead(range(7), lambda i: i * i, depth=depth)
        assert len(ahead) == 7
        assert list(ahead) == [(i, i * i) for i in range(7)]


def test_a_failed_load_is_raised_at_its_item() -> None:
    def load(i: int) -> int:
        if i == 3:
            raise OSError("frame 3 is unreadable")
        return i

    got = []
    with pytest.raises(OSError, match="frame 3"):
        for item, _ in ReadAhead(range(6), load):
            got.append(item)
    assert got == [0, 1, 2]


def test_leaving_early_stops_the_reading() -> None:
    loaded = []
    ahead = ReadAhead(range(100), lambda i: loaded.append(i) or i, depth=2)
    for item, _ in ahead:
        if item == 4:
            break
    settled = len(loaded)
    time.sleep(0.3)
    assert len(loaded) == settled <= 4 + 1 + 2, "at most the queue and one load ahead"
    assert not [t for t in threading.enumerate() if t.name == "read-ahead"]


def test_loading_overlaps_the_work() -> None:
    def load(i: int) -> int:
        time.sleep(0.05)
        return i

    start = time.perf_counter()
    for _ in ReadAhead(range(10), load):
        time.sleep(0.05)
    assert time.perf_counter() - start < 0.85, "one after the other would take 1 s"


class _Drifting:
    """The synthetic movie in 16 bit, brighter every frame, counting the reads of each."""

    def __init__(self, movie):
        self._movie = movie
        self.reads: Counter = Counter()
        for name in ("id", "path", "series", "channel", "n_frames", "height", "width", "fps",
                     "pixel_size_um"):
            setattr(self, name, getattr(movie, name))
        self.dtype = np.dtype(np.uint16)

    def frame(self, index: int) -> np.ndarray:
        self.reads[index] += 1
        return self._movie.frame(index).astype(np.uint16) * np.uint16(40 + index)


def test_per_frame_levels_are_measured_while_detecting(root: Path) -> None:
    from trackanno.annotate.clips import NORM_FILE
    from trackanno.detect.prepare import detect_movie
    from trackanno.video.movies import Normalizer

    cfg, movie, by_frame = prep_project(root, "levels-while-detecting")
    cfg.normalize.mode = "per_frame"
    drifting = _Drifting(movie)
    shown = {}

    class Recording(StubDetector):
        def detect(self, frame_rgb):
            if self.calls in (0, 30, 59):
                shown[self.calls] = frame_rgb.copy()
            return super().detect(frame_rgb)

    detect_movie(drifting, Recording(by_frame, movie.n_frames), cfg, limit_frames=60)
    assert sorted(drifting.reads) == list(range(60))
    assert set(drifting.reads.values()) == {1}, "every frame is read once"

    saved = Normalizer.load(cfg.movie_dir(movie.id) / NORM_FILE)
    measured = Normalizer.from_movie(drifting, cfg.normalize, n_frames=60)
    assert saved == measured, "the curve a separate pass measures"
    assert len(set(saved.lo)) > 1, "the levels follow the drift"
    for f, rgb in shown.items():
        np.testing.assert_array_equal(rgb, measured.to_rgb_u8(drifting.frame(f), f))
