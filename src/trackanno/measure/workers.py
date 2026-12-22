"""Per-track work over several processes, for the beat series and the dense windows."""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import BrokenExecutor
from contextlib import closing
from typing import Callable, Iterable, Iterator

__all__ = ["count", "run"]

# In units of about 2 ms: one track frame's beat series, or one window's features. Below
# MIN_UNITS one process finishes before the workers have started.
MIN_UNITS = 5_000
UNITS_PER_WORKER = 2_000
MAX_WORKERS = 32
# joblib has one pool per process: cancelling a run would stop another thread's workers.
_POOL_LOCK = threading.Lock()


def count(n_tasks: int, n_units: int) -> int:
    """Processes to use, one core left free. ``LOKY_MAX_CPU_COUNT`` lowers the core count."""
    import joblib

    if n_units < MIN_UNITS:
        return 1
    return max(1, min(joblib.cpu_count() - 1, n_tasks, n_units // UNITS_PER_WORKER, MAX_WORKERS))


def run(func: Callable, tasks: Iterable[tuple], n_workers: int, reporter) -> Iterator:
    """``func(*task)`` per task in order: from worker processes, and from this one if they fail.

    ``tasks`` is read as the workers take them, possibly from another thread. Close the generator
    to stop early; otherwise the processes stay for the next call.
    """
    tasks = iter(tasks)
    sent: deque[tuple] = deque()                 # given to the workers, no result yet
    # The latest result is held back, so joblib has finished before the caller has the last one:
    # closing it earlier would stop the processes.
    held: list = []
    if n_workers > 1:
        import joblib

        failed: list[Exception] = []
        reading = threading.Lock()
        stopped = threading.Event()

        def calls():
            # joblib may read this in a thread of its own, where an error would be lost, and
            # may still be reading when the workers have failed.
            while True:
                with reading:
                    if stopped.is_set():
                        return
                    try:
                        task = next(tasks)
                    except StopIteration:
                        return
                    except Exception as exc:     # noqa: BLE001
                        failed.append(exc)
                        return
                    sent.append(task)
                yield joblib.delayed(func)(*task)

        while not _POOL_LOCK.acquire(timeout=0.2):
            reporter.raise_if_cancelled()
        try:
            # The default backend does not import the caller's main module in its workers, so
            # scripts and notebooks need no guard.
            results = joblib.Parallel(
                n_jobs=n_workers, return_as="generator", max_nbytes=None)(calls())
            with closing(results):
                for result in results:
                    sent.popleft()
                    if held:
                        yield held.pop()
                    held.append(result)
        except (BrokenExecutor, OSError) as exc:
            reporter.log(f"worker processes failed ({type(exc).__name__}); "
                         "continuing in one process", "warning")
        finally:
            stopped.set()
            _POOL_LOCK.release()
        with reading:                            # a task being read is in ``sent`` after this
            pass
        yield from held
        if failed:
            raise failed[0]
    while sent:
        yield func(*sent.popleft())
    for task in tasks:
        yield func(*task)
