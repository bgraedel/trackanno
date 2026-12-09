"""Progress reaches the window every step, with the time left."""

from __future__ import annotations

import time

from trackanno.progress import CallbackReporter, Estimate, format_duration


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_durations_read_naturally() -> None:
    assert format_duration(44.6) == "45 s"
    assert format_duration(12 * 60 + 10) == "12 min"
    assert format_duration(3599) == "1 h 00 min"
    assert format_duration(2 * 3600 + 5 * 60) == "2 h 05 min"
    assert format_duration(-3) == "0 s"


def _movie(estimate: Estimate, clock: _Clock, frames: int, seconds_per_frame: float) -> None:
    estimate.stage(frames)
    for f in range(1, frames + 1):
        clock.now += seconds_per_frame
        estimate.progress(f)


def test_the_estimate_follows_the_pace_then_the_finished_movies() -> None:
    clock = _Clock()
    estimate = Estimate(clock)
    estimate.overall(0, 3)
    assert estimate.describe() == "", "nothing measured yet"

    estimate.stage(100)
    clock.now += 50.0
    estimate.progress(25)                       # 2 s a frame, 75 frames to go
    assert estimate.stage_left() == 150.0
    assert estimate.item_left() == 150.0
    assert estimate.run_left() == 150.0 + 2 * 200.0
    assert estimate.describe() == "2 min left in this movie, 9 min in all"

    for f in range(26, 101):
        clock.now += 2.0
        estimate.progress(f)
    estimate.stage(None)                        # e.g. planning clips
    clock.now += 100.0
    estimate.overall(1, 3)                      # the first movie took 300 s
    clock.now += 60.0
    assert estimate.item_left() == 240.0
    assert estimate.run_left() == 240.0 + 300.0

    estimate.overall(2, 3)                      # a skipped movie is not a duration
    assert estimate.item_left() == 300.0
    estimate.overall(3, 3)
    assert estimate.describe() == "" and estimate.run_left() is None


def test_a_slow_stage_reports_every_step_and_a_fast_one_does_not_flood() -> None:
    calls: list[tuple[int, int]] = []
    reporter = CallbackReporter(on_progress=lambda done, total: calls.append((done, total)))
    for _ in reporter.track(range(5), "slow", 5):
        time.sleep(0.12)
    assert [done for done, _ in calls] == [0, 1, 2, 3, 4, 5]

    calls.clear()
    for _ in reporter.track(range(20000), "fast", 20000):
        pass
    assert len(calls) < 100 and calls[-1] == (20000, 20000)
