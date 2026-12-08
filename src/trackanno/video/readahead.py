"""Load the next items on a thread while the caller works on the current one."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import Generic, TypeVar

__all__ = ["ReadAhead"]

T = TypeVar("T")
R = TypeVar("R")


class ReadAhead(Generic[T, R]):
    """``(item, load(item))`` in order, with up to ``depth`` loads done ahead on one thread.

    Loads run one at a time, so ``load`` need not be safe to call concurrently. An error in
    ``load`` is raised at its item. Leaving the loop early stops the thread after the load in
    progress. Has a length, so progress bars know the total.
    """

    def __init__(self, items: Iterable[T], load: Callable[[T], R], depth: int = 2):
        self.items = list(items)
        self.load = load
        self.depth = max(0, int(depth))

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[tuple[T, R]]:
        if self.depth == 0 or len(self.items) < 2:
            for item in self.items:
                yield item, self.load(item)
            return

        ready: queue.Queue = queue.Queue(maxsize=self.depth)
        stop = threading.Event()

        def work() -> None:
            for item in self.items:
                if stop.is_set():
                    return
                try:
                    out = (item, self.load(item), None)
                except BaseException as exc:  # noqa: BLE001 - raised again by the caller
                    out = (item, None, exc)
                while not stop.is_set():
                    try:
                        ready.put(out, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if out[2] is not None:
                    return

        thread = threading.Thread(target=work, name="read-ahead", daemon=True)
        thread.start()
        try:
            for _ in self.items:
                item, value, exc = ready.get()
                if exc is not None:
                    raise exc
                yield item, value
        finally:
            stop.set()
            thread.join()
