"""Progress reporting and cancellation for long jobs, for the CLI and the GUI."""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Iterable, Iterator

from . import crash

__all__ = ["Cancelled", "Reporter", "ConsoleReporter", "CallbackReporter", "Estimate",
           "NullReporter", "format_duration"]


class Cancelled(RuntimeError):
    """Raised inside a job when the caller has asked it to stop."""


class Reporter:
    """No-op base. Every hook is optional to override."""

    def log(self, message: str, level: str = "info") -> None:
        pass

    def overall(self, done: int, total: int, label: str = "") -> None:
        """Progress across the whole run, such as movies finished."""

    def stage(self, label: str, total: int | None = None) -> None:
        """Start a new sub-job with a known length."""

    def advance(self, n: int = 1) -> None:
        pass

    def cancelled(self) -> bool:
        return False

    def raise_if_cancelled(self) -> None:
        if self.cancelled():
            raise Cancelled("cancelled by the user")

    def track(self, iterable: Iterable, label: str | None = None,
              total: int | None = None) -> Iterator:
        """Iterate, advancing the current stage and checking for cancellation."""
        if label is not None:
            if total is None:
                try:
                    total = len(iterable)  # type: ignore[arg-type]
                except TypeError:
                    total = None
            self.stage(label, total)
        for done, item in enumerate(iterable):
            self.raise_if_cancelled()
            if label is not None:
                crash.note(label, done, total)
            yield item
            self.advance()


def format_duration(seconds: float) -> str:
    """``45 s``, ``12 min`` or ``2 h 05 min``."""
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


class Estimate:
    """Time left in the current stage, the current movie and the whole run, at the pace so far.

    Fed the reporter's stage, progress and overall calls. Until a movie has finished, a movie
    is taken to last as long as the current one has so far plus its current stage's time left.
    After that, it is the mean of the finished movies that did any counted work, so skipped
    movies do not shorten it. Movies of different lengths make the estimate rougher.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._stage_start = clock()
        self._stage_done = 0
        self._stage_total: int | None = None
        self._item = self._items = 0
        self._item_start: float | None = None
        self._item_worked = False
        self._durations: list[float] = []

    def stage(self, total: int | None) -> None:
        self._stage_start, self._stage_done, self._stage_total = self._clock(), 0, total

    def progress(self, done: int) -> None:
        self._stage_done = done
        self._item_worked |= bool(self._stage_total and done)

    def overall(self, done: int, total: int) -> None:
        now = self._clock()
        if self._item_start is not None and self._item_worked and done > self._item:
            self._durations.append(now - self._item_start)
        self._item, self._items = done, total
        self._item_start, self._item_worked = now, False

    def stage_left(self) -> float | None:
        if not self._stage_total or self._stage_done <= 0:
            return None
        pace = (self._clock() - self._stage_start) / self._stage_done
        return pace * max(0, self._stage_total - self._stage_done)

    def item_left(self) -> float | None:
        stage = self.stage_left()
        if not self._durations or self._item_start is None:
            return stage
        mean = sum(self._durations) / len(self._durations)
        return max(mean - (self._clock() - self._item_start), stage or 0.0)

    def run_left(self) -> float | None:
        item = self.item_left()
        if item is None or self._item_start is None or self._item >= self._items:
            return None
        per_item = (sum(self._durations) / len(self._durations) if self._durations
                    else self._clock() - self._item_start + item)
        return item + (self._items - self._item - 1) * per_item

    def describe(self) -> str:
        """``"12 min left in this movie, 3 h 10 min in all"``, or as much as is known."""
        item, run = self.item_left(), self.run_left()
        if item is None or self._item >= self._items:
            return ""
        if run is None or self._items - self._item <= 1:
            return f"{format_duration(item)} left in this movie"
        return f"{format_duration(item)} left in this movie, {format_duration(run)} in all"


class NullReporter(Reporter):
    """Explicit "discard everything", for tests and library use."""


class ConsoleReporter(Reporter):
    """Reports to tqdm and stdout, for the CLI."""

    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self._bar = None
        self._done = 0
        self._estimate = Estimate()

    def log(self, message: str, level: str = "info") -> None:
        if self.quiet and level == "info":
            return
        stream = sys.stderr if level == "error" else sys.stdout
        prefix = "  ! " if level in ("warning", "error") else "  "
        print(f"{prefix}{message}", file=stream)

    def overall(self, done: int, total: int, label: str = "") -> None:
        self._estimate.overall(done, total)
        if done < total:
            left = self._estimate.describe()
            self.log(f"movie {done + 1} / {total}: {label}" + (f"  ({left})" if left else ""))

    def stage(self, label: str, total: int | None = None) -> None:
        self._close()
        self._done = 0
        self._estimate.stage(total)
        if self.quiet:
            return
        try:
            from tqdm import tqdm

            self._bar = tqdm(total=total, desc=f"  {label}", unit="frame", leave=False)
        except ImportError:
            self._bar = None

    def advance(self, n: int = 1) -> None:
        self._done += n
        self._estimate.progress(self._done)
        if self._bar is not None:
            self._bar.update(n)

    def _close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def __del__(self):
        try:
            self._close()
        except Exception:
            pass


class CallbackReporter(Reporter):
    """Forwards to callables and polls a threading.Event to cancel; used by GUI workers."""

    def __init__(
        self,
        on_log: Callable[[str, str], None] | None = None,
        on_stage: Callable[[str, int | None], None] | None = None,
        on_progress: Callable[[int, int | None], None] | None = None,
        on_overall: Callable[[int, int, str], None] | None = None,
        stop: threading.Event | None = None,
        interval: float = 0.1,
    ):
        self._on_log = on_log
        self._on_stage = on_stage
        self._on_progress = on_progress
        self._on_overall = on_overall
        self._stop = stop or threading.Event()
        # At most one progress call per interval, so fast stages do not flood the Qt event
        # loop; a slow stage reports every step.
        self._interval = interval
        self._reported = -float("inf")
        self._done = 0
        self._total: int | None = None

    def log(self, message: str, level: str = "info") -> None:
        if self._on_log:
            self._on_log(message, level)

    def overall(self, done: int, total: int, label: str = "") -> None:
        if self._on_overall:
            self._on_overall(done, total, label)

    def stage(self, label: str, total: int | None = None) -> None:
        self._done, self._total = 0, total
        if self._on_stage:
            self._on_stage(label, total)
        if self._on_progress:
            self._on_progress(0, total)

    def advance(self, n: int = 1) -> None:
        self._done += n
        now = time.monotonic()
        if self._on_progress and (now - self._reported >= self._interval
                                  or self._done == self._total):
            self._reported = now
            self._on_progress(self._done, self._total)

    def cancel(self) -> None:
        self._stop.set()

    def cancelled(self) -> bool:
        return self._stop.is_set()
