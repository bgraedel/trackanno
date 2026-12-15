"""The shapes file beside the annotation CSV, and the store that keeps it in step."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from trackanno.annotate.shapes import (
    read_shapes, rename_clips, shapes_path, shapes_table, tidy_shapes, write_shapes,
)
from trackanno.annotate.store import AnnotationStore
from trackanno.config import load_config
from fixtures import STORE_CONFIG, clip_meta

SHAPES = [
    {"frame": 40, "tool": "axis", "kind": "line", "xy": [[10.004, 20], [30, 40.5]]},
    {"frame": 33, "tool": "tip", "kind": "point", "xy": [[5, 6]]},
    {"frame": 40, "tool": "outline", "kind": "freehand", "xy": [[1, 1], [2, 2], [3, 1]]},
]


def _cfg(root: Path, name: str):
    project = Path(root) / name
    project.mkdir(parents=True, exist_ok=True)
    path = project / "config.yaml"
    path.write_text(STORE_CONFIG, encoding="utf-8")
    return load_config(path)


def _id(i: int) -> str:
    return clip_meta(i)["clip_id"]


# --------------------------------------------------------------------------- #
# the file
# --------------------------------------------------------------------------- #
def test_the_file_sits_beside_the_csv() -> None:
    assert shapes_path(Path("p/annotations.csv")) == Path("p/annotations.shapes.jsonl")


def test_shapes_are_kept_by_frame_in_drawing_order(tmp_path: Path) -> None:
    shapes = tidy_shapes(SHAPES)
    assert [(s["frame"], s["tool"]) for s in shapes] == [(33, "tip"), (40, "axis"),
                                                         (40, "outline")]
    assert shapes[1]["xy"] == [[10.0, 20.0], [30.0, 40.5]], "rounded to 0.01 px"

    path = tmp_path / "a.shapes.jsonl"
    write_shapes(path, [("c1", "M", SHAPES), ("c0", "M", SHAPES[1:2])])
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["clip_id"], r["frame"]) for r in lines] == [
        ("c1", 33), ("c1", 40), ("c1", 40), ("c0", 33)], "clips in the order given"
    assert list(lines[0]) == ["clip_id", "movie_id", "frame", "tool", "kind", "xy"]
    assert read_shapes(path) == {"c1": ("M", shapes), "c0": ("M", shapes[:1])}

    write_shapes(path, [("c1", "M", [])])
    assert not path.exists(), "no shapes, no file"
    assert read_shapes(path) == {}


@pytest.mark.parametrize("shape", [
    {"frame": 1, "tool": "a", "kind": "line", "xy": [[0, 0]]},
    {"frame": 1, "tool": "a", "kind": "point", "xy": [[0, 0], [1, 1]]},
    {"frame": 1, "tool": "a", "kind": "freehand", "xy": [[0, 0]]},
    {"frame": 1, "tool": "a", "kind": "circle", "xy": [[0, 0]]},
    {"frame": 1, "tool": "", "kind": "point", "xy": [[0, 0]]},
    {"frame": 1, "tool": "a", "kind": "point", "xy": [[0, float("nan")]]},
    {"tool": "a", "kind": "point", "xy": [[0, 0]]},
])
def test_a_malformed_shape_is_refused(tmp_path: Path, shape) -> None:
    with pytest.raises(ValueError):
        write_shapes(tmp_path / "x.jsonl", [("c", "M", [shape])])


def test_a_damaged_line_names_the_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "a.shapes.jsonl"
    write_shapes(path, [("c", "M", SHAPES[:1])])
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"clip_id": "c", "movie_id": "M", "frame": 3}\n')
    with pytest.raises(ValueError, match=r"a\.shapes\.jsonl line 2"):
        read_shapes(path)


def test_the_table_has_a_row_per_point(tmp_path: Path) -> None:
    path = tmp_path / "a.shapes.jsonl"
    write_shapes(path, [("c1", "M", SHAPES)])
    table = shapes_table(path)
    assert list(table.columns) == ["clip_id", "movie_id", "frame", "shape", "tool", "kind",
                                   "point", "x", "y"]
    assert len(table) == 6
    axis = table[table["tool"] == "axis"]
    assert axis[["frame", "shape", "point", "x", "y"]].values.tolist() == [
        [40, 1, 0, 10.0, 20.0], [40, 1, 1, 30.0, 40.5]]


def test_renamed_clips_take_their_shapes(tmp_path: Path) -> None:
    path = tmp_path / "a.shapes.jsonl"
    write_shapes(path, [("old", "M", SHAPES[:1]), ("kept", "M", SHAPES[1:2])])
    assert rename_clips(path, {"old": "new", "absent": "x"}) == 1
    assert list(read_shapes(path)) == ["new", "kept"]


# --------------------------------------------------------------------------- #
# the store
# --------------------------------------------------------------------------- #
def test_shapes_are_saved_with_the_label_but_not_in_the_csv(root: Path) -> None:
    cfg = _cfg(root, "shapes_store")
    store = AnnotationStore(cfg.paths.csv, cfg)
    store.record(clip_meta(1), {"behaviour": "swimming"}, shapes=SHAPES)
    store.record(clip_meta(2), {"behaviour": "swimming"})
    with open(cfg.paths.csv, encoding="utf-8", newline="") as fh:
        assert "shapes" not in next(csv.reader(fh))
    assert store.shapes_path == shapes_path(cfg.paths.csv) and store.shapes_path.exists()

    again = AnnotationStore(cfg.paths.csv, cfg)
    assert again.shapes_of(_id(1)) == tidy_shapes(SHAPES)
    assert again.shapes_of(_id(2)) == []
    assert set(read_shapes(again.shapes_path)) == {_id(1)}

    again.record(clip_meta(1), {"behaviour": "tumbling"})
    assert again.shapes_of(_id(1)) == tidy_shapes(SHAPES), "None keeps them"
    again.record(clip_meta(1), {"behaviour": "tumbling"}, shapes=[])
    assert again.shapes_of(_id(1)) == [] and not again.shapes_path.exists()


def test_undo_and_clear_take_the_shapes_with_the_label(root: Path) -> None:
    cfg = _cfg(root, "shapes_undo")
    store = AnnotationStore(cfg.paths.csv, cfg)
    store.record(clip_meta(1), {"behaviour": "swimming"}, shapes=SHAPES[:1])
    store.record(clip_meta(1), {"behaviour": "swimming"}, shapes=SHAPES)
    assert store.undo() == _id(1)
    assert AnnotationStore(cfg.paths.csv, cfg).shapes_of(_id(1)) == tidy_shapes(SHAPES[:1])

    store.clear(_id(1))
    assert store.shapes_of(_id(1)) == [] and not store.shapes_path.exists()
    store.undo()
    assert AnnotationStore(cfg.paths.csv, cfg).shapes_of(_id(1)) == tidy_shapes(SHAPES[:1])

    store.undo()
    assert not store.is_done(_id(1)) and store.shapes_of(_id(1)) == []


def test_two_annotators_keep_each_others_shapes(root: Path) -> None:
    cfg = _cfg(root, "shapes_two")
    first = AnnotationStore(cfg.paths.csv, cfg)
    second = AnnotationStore(cfg.paths.csv, cfg)
    first.record(clip_meta(1), {"behaviour": "swimming"}, shapes=SHAPES[:1])
    second.record(clip_meta(2), {"behaviour": "swimming"}, shapes=SHAPES[1:2])
    first.record(clip_meta(3), {"behaviour": "swimming"}, shapes=SHAPES[2:])
    on_disk = read_shapes(shapes_path(cfg.paths.csv))
    assert set(on_disk) == {_id(1), _id(2), _id(3)}
    assert first.shapes_of(_id(2)) == tidy_shapes(SHAPES[1:2]), "read back from the other"
