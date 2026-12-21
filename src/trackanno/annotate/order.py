"""The annotate queue's base order, and the resume point kept between sessions."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence

__all__ = ["base_order", "resume_state", "restore"]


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
                 served: Mapping[str, dict]) -> dict:
    """Where the queue stands: the clip on screen, the selector's picks queued
    right after it, and the first clip after those.

    ``placed`` holds the queue entries the selector moved; ``served`` their records.
    """
    picks, after = [], None
    for index in order[position + 1:]:
        if index not in placed:
            after = clip_ids[index]
            break
        clip_id = clip_ids[index]
        if clip_id not in done and clip_id in served:
            picks.append(dict(served[clip_id]))
    return {"clip_id": clip_ids[order[position]], "next": after, "picks": picks}


def restore(order: Sequence[int], clip_ids: Sequence[str], done: Collection[str],
            state: Mapping) -> tuple[list[int], int | None, list[dict]]:
    """``order`` with the saved clip and its picks back where the saved queue had them.

    The clip and the picks still to do go right before the saved ``next`` clip; with
    no such clip, before the first unannotated one. Returns the order, the saved
    clip's entry (``None`` if it is not in ``order``) and the picks kept.
    """
    where = {clip_ids[i]: i for i in order}
    anchor = where.get(str(state.get("clip_id")))
    if anchor is None:
        return list(order), None, []

    block, records = [anchor], []
    for record in state.get("picks") or ():
        if not isinstance(record, Mapping):
            continue
        index = where.get(str(record.get("clip_id")))
        if index is None or index in block or clip_ids[index] in done:
            continue
        block.append(index)
        records.append(dict(record))

    moved = set(block)
    rest = [i for i in order if i not in moved]
    # None: the saved clip was last in the queue; missing or unknown: not recorded.
    after = state.get("next", "")
    following = None if after is None else where.get(str(after))
    if after is None:
        at = len(rest)
    elif following is not None and following not in moved:
        at = rest.index(following)
    else:
        at = next((n for n, i in enumerate(rest) if clip_ids[i] not in done), len(rest))
    return rest[:at] + block + rest[at:], anchor, records
