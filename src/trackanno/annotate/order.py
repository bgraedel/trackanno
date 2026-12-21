"""The annotate queue's base order, and the resume point kept between sessions."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

__all__ = ["StateWriter", "base_order", "resume_state", "restore"]


def base_order(clip_ids: Sequence[str], seed: int, shuffle: bool = True) -> list[int]:
    """Positions of ``clip_ids`` in annotation order.

    Shuffled, each clip sorts by a seeded hash of its id: the order is the same in
    every session, and clips added later fall in between without moving the others.
    """
    positions = list(range(len(clip_ids)))
    if not shuffle:
        return positions
    key = str(seed).encode("utf-8")
    ranks = [hashlib.blake2b(str(c).encode("utf-8"), digest_size=8, key=key).digest()
             for c in clip_ids]
    return sorted(positions, key=ranks.__getitem__)


def resume_state(order: Sequence[int], position: int, clip_ids: Sequence[str],
                 placed: Collection[int], done: Collection[str],
                 served: Mapping[str, dict], filtered: bool = False) -> dict:
    """Where the queue stands: the clip on screen and its selector record, the picks
    queued right after it, and the first clip after those.

    ``placed`` holds the queue entries the selector moved; ``served`` their records.
    A ``filtered`` queue (feature conditions) saves no picks and no next clip: both
    belong to a queue the next session does not rebuild.
    """
    current = order[position]
    record = served.get(clip_ids[current]) if current in placed else None
    state = {"clip_id": clip_ids[current],
             "record": dict(record) if record else None, "picks": []}
    if filtered:
        return state
    after = None
    for n in range(position + 1, len(order)):
        index = order[n]
        if index not in placed:
            after = clip_ids[index]
            break
        clip_id = clip_ids[index]
        if clip_id not in done and clip_id in served:
            state["picks"].append(dict(served[clip_id]))
    state["next"] = after
    return state


def restore(order: Sequence[int], clip_ids: Sequence[str], done: Collection[str],
            state: Mapping, move_alone: bool = False) -> tuple[list[int], int | None, list[dict]]:
    """``order`` with the saved clip and its picks back where the saved queue had them.

    The clip moves only if the selector placed it or clips after it, or with
    ``move_alone``. It then goes, with the picks still to do, right before the saved
    ``next`` clip; without one, before the first unannotated clip. Returns the order,
    the saved clip's entry (``None`` if it is not in ``order``) and the picks kept.
    """
    where = {clip_ids[i]: i for i in order}
    anchor = where.get(str(state.get("clip_id")))
    if anchor is None:
        return list(order), None, []

    block, records = [anchor], []
    for record in state.get("picks") or ():
        index = where.get(str(record.get("clip_id")))
        if index is None or index in block or clip_ids[index] in done:
            continue
        block.append(index)
        records.append(dict(record))
    if len(block) == 1 and not state.get("record") and not move_alone:
        return list(order), anchor, []

    moved = set(block)
    rest = [i for i in order if i not in moved]
    # None: the saved clip was last in the queue; missing: not recorded.
    after = state.get("next", "")
    following = None if after is None else where.get(str(after))
    if after is None:
        at = len(rest)
    elif following is not None and following not in moved:
        at = rest.index(following)
    else:
        at = next((n for n, i in enumerate(rest) if clip_ids[i] not in done), len(rest))
    return rest[:at] + block + rest[at:], anchor, records


class StateWriter:
    """Writes the newest text given to a file on a worker thread.

    A text not yet written is replaced by a newer one; a failed write is dropped and
    the same text is tried again next time. Each write goes through a temporary file,
    so the file is never left half written.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._waiting: str | None = None
        self._written: str | None = None
        self._idle = threading.Event()
        self._idle.set()

    def put(self, text: str) -> None:
        with self._lock:
            if self._idle.is_set() and text == self._written:
                return
            self._waiting = text
            if not self._idle.is_set():
                return
            self._idle.clear()
        threading.Thread(target=self._drain, name="trackanno-resume-state",
                         daemon=True).start()

    def _drain(self) -> None:
        while True:
            with self._lock:
                text, self._waiting = self._waiting, None
                if text is None:
                    self._idle.set()
                    return
                if text == self._written:
                    continue
            try:
                self._write(text)
            except Exception:                   # noqa: BLE001 (a share may fail any way)
                continue
            with self._lock:
                self._written = text

    def _write(self, text: str) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)

    def flush(self, timeout: float) -> bool:
        """Wait for the pending write; False if it did not finish in ``timeout`` s."""
        return self._idle.wait(timeout)
