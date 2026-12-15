"""The shapes file: shapes drawn on clips, one JSON object per line, beside the annotation CSV.

Each line is one shape: ``clip_id``, ``movie_id``, ``frame`` (movie frame), ``tool``,
``kind`` and ``xy``, its points in movie pixels.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..config import SHAPE_KINDS

__all__ = ["shapes_path", "check_shape", "tidy_shapes", "read_shapes", "write_shapes",
           "rename_clips", "shapes_table"]

SUFFIX = ".shapes.jsonl"


def shapes_path(csv_path: str | Path) -> Path:
    """The shapes file beside an annotation CSV: ``annotations.csv`` -> ``annotations.shapes.jsonl``."""
    csv_path = Path(csv_path)
    return csv_path.with_name(csv_path.stem + SUFFIX)


def check_shape(shape) -> dict:
    """One shape as ``{frame, tool, kind, xy}`` with ``xy`` rounded to 0.01 px; raises if bad."""
    if not isinstance(shape, Mapping):
        raise ValueError(f"a shape must be a mapping, got {shape!r}")
    kind = shape.get("kind")
    if kind not in SHAPE_KINDS:
        raise ValueError(f"shape kind {kind!r} is not one of {', '.join(SHAPE_KINDS)}")
    tool = shape.get("tool")
    if not isinstance(tool, str) or not tool:
        raise ValueError(f"a shape needs the name of its tool, got {tool!r}")
    try:
        frame = int(shape["frame"])
        xy = [[round(float(x), 2), round(float(y), 2)] for x, y in shape["xy"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"shape {dict(shape)!r} needs a frame and xy points") from None
    if not all(math.isfinite(v) for point in xy for v in point):
        raise ValueError(f"shape {tool!r} on frame {frame} has a non-finite point")
    need = {"point": 1, "line": 2}.get(kind)
    wrong = len(xy) != need if need else len(xy) < 2
    if wrong:
        raise ValueError(f"a {kind} has {need or 'at least 2'} point(s), got {len(xy)}")
    return {"frame": frame, "tool": tool, "kind": kind, "xy": xy}


def tidy_shapes(shapes: Iterable[Mapping]) -> list[dict]:
    """Checked shapes ordered by frame, then drawing order, as the file keeps them."""
    return sorted((check_shape(s) for s in shapes), key=lambda s: s["frame"])


def read_shapes(path: str | Path) -> dict[str, tuple[str, list[dict]]]:
    """``{clip_id: (movie_id, shapes)}``, shapes in file order; ``{}`` without a file."""
    path = Path(path)
    out: dict[str, tuple[str, list[dict]]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                clip_id, movie_id = str(record["clip_id"]), str(record["movie_id"])
                shape = check_shape(record)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name} line {number} is not readable: {exc}") from None
            out.setdefault(clip_id, (movie_id, []))[1].append(shape)
    return out


def _line(clip_id: str, movie_id: str, shape: Mapping) -> str:
    record = {"clip_id": clip_id, "movie_id": movie_id, "frame": shape["frame"],
              "tool": shape["tool"], "kind": shape["kind"], "xy": shape["xy"]}
    return json.dumps(record, separators=(", ", ": "), allow_nan=False)


def write_shapes(path: str | Path, clips: Iterable[tuple[str, str, list[dict]]]) -> None:
    """Replace the file atomically with ``(clip_id, movie_id, shapes)`` in the order given,
    each clip's shapes by frame; removes it when there are none."""
    path = Path(path)
    lines = [_line(clip_id, movie_id, shape)
             for clip_id, movie_id, shapes in clips for shape in tidy_shapes(shapes)]
    if not lines:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".jsonl.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def rename_clips(path: str | Path, renamed: Mapping[str, str]) -> int:
    """Move shapes from old to new clip ids; returns how many clips moved."""
    clips = read_shapes(path)
    moved = [old for old in clips if old in renamed]
    if moved:
        write_shapes(path, ((renamed.get(clip_id, clip_id), movie_id, shapes)
                            for clip_id, (movie_id, shapes) in clips.items()))
    return len(moved)


def shapes_table(path: str | Path):
    """One row per drawn point: ``clip_id, movie_id, frame, shape, tool, kind, point, x, y``.

    ``shape`` counts a clip's shapes from 0, ``point`` a shape's points; ``x``, ``y`` are
    movie pixels."""
    import pandas as pd

    rows = [(clip_id, movie_id, shape["frame"], i, shape["tool"], shape["kind"], j, x, y)
            for clip_id, (movie_id, shapes) in read_shapes(path).items()
            for i, shape in enumerate(shapes)
            for j, (x, y) in enumerate(shape["xy"])]
    return pd.DataFrame(rows, columns=["clip_id", "movie_id", "frame", "shape", "tool", "kind",
                                       "point", "x", "y"])
