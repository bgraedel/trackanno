"""The annotate queue across sessions: the same order, and reopening where it was left."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
from copy import copy
from pathlib import Path

import pytest

from trackanno.annotate.clips import ClipStore, clip_id_for
from trackanno.annotate.order import base_order, restore, resume_state
from trackanno.annotate.store import PROVENANCE_COLUMN, AnnotationStore, decode_provenance
from trackanno.config import load_config

COPIES = 15                      # 4 fixture clips become 60
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def cfg(root):
    from fixtures import make_project

    config = load_config(make_project(root))
    # No background refit: no test here labels that many clips.
    config.suggest.retrain_every = 1000
    return config


@pytest.fixture(scope="module")
def selecting(cfg):
    """The config with the selector on."""
    config = copy(cfg)
    config.suggest = copy(cfg.suggest)
    config.suggest.select_rule = "margin"
    return config


class ManyClips:
    """The fixture's clips under new ids over two movies, for a queue long enough to matter."""

    def __init__(self, store: ClipStore, copies: int):
        import pandas as pd

        self._store = store
        parts = []
        for k in range(copies):
            part = store.manifest.copy()
            part["movie_id"] = "synthetic" if k % 2 == 0 else "synthetic_b"
            part["clip_id"] = [
                clip_id_for(m, t, f + 1000 * k)
                for m, t, f in zip(part["movie_id"], part["track_id"], part["f_start"])
            ]
            part["_source"] = range(len(store))
            parts.append(part)
        self.manifest = pd.concat(parts, ignore_index=True)
        self._ids = {c: i for i, c in enumerate(self.manifest["clip_id"])}
        self.movie_ids = sorted(self.manifest["movie_id"].unique())
        self._real_movie = store.movie_ids[0]

    def __len__(self) -> int:
        return len(self.manifest)

    def _src(self, index: int) -> int:
        return int(self.manifest["_source"].iloc[index])

    def meta(self, index: int):
        return self.manifest.iloc[index]

    def index_of(self, clip_id):
        return self._ids.get(clip_id)

    def header(self, movie_id: str) -> dict:
        return self._store.header(self._real_movie)

    def clip(self, index: int):
        return self._store.clip(self._src(index))

    def clip_boxes(self, index: int):
        return self._store.clip_boxes(self._src(index))

    def warm_boxes(self, index: int) -> None:
        self._store.warm_boxes(self._src(index))

    @property
    def overlays(self):
        return self._store.overlays

    def origins(self, index: int):
        return self._store.origins(self._src(index))

    def touch(self, index: int) -> None:
        self._store.touch(self._src(index))


@pytest.fixture(scope="module")
def store(cfg):
    real = ClipStore(cfg.paths.work_dir)
    yield ManyClips(real, COPIES)
    real.close()


class WarmingStub:
    """A ready selector whose pool scoring ends when the test releases it.

    ``batch`` stands for the model: the same batch is the same model.
    """

    batch: list[dict] = []
    release = threading.Event()
    model_stamp: str | None = None

    def __init__(self, cfg):
        self.cfg, self.ready, self.problem = cfg, True, ""

    def load(self) -> bool:
        return True

    def warm(self) -> None:
        WarmingStub.release.wait(10)

    def suggest(self, clip_id):
        return {}

    def is_audit_clip(self, clip_id) -> bool:
        return False

    def status_line(self) -> str:
        return "stub selector"

    def selection_batch(self, manifest, done_ids, n):
        offered = set(manifest["clip_id"].astype(str))
        return [dict(r) for r in WarmingStub.batch
                if r["clip_id"] in offered and r["clip_id"] not in done_ids][:n]


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr("trackanno.gui.app.Suggester", WarmingStub)
    WarmingStub.batch = []
    WarmingStub.model_stamp = None
    WarmingStub.release.clear()
    yield WarmingStub
    WarmingStub.release.set()


def record(clip_id: str, rank: int) -> dict:
    return {"clip_id": clip_id, "index": rank, "rank": rank, "rule": "margin",
            "score": round(0.9 - 0.01 * rank, 4), "predicted_class": "swimming",
            "predicted_proba": 0.5, "pool_size": 60, "group": "behaviour"}


@pytest.fixture
def session(app, root, request):
    """Factory: open the annotation screen on ``<test name>.csv``; ``close`` ends one."""
    from fixtures import suggester_for

    from trackanno.gui.app import AnnotationWidget

    path = root / f"{request.node.name}.csv"
    path.unlink(missing_ok=True)
    opened = []

    def open_(config, store):
        widget = AnnotationWidget(config, store, AnnotationStore(path, config),
                                  suggester_for(config))
        widget.messages = []
        widget.status_message.connect(lambda text, _t: widget.messages.append(text))
        opened.append(widget)
        app.processEvents()
        return widget

    open_.path = path
    yield open_
    for widget in opened:
        if not getattr(widget, "closed_by_test", False):
            widget.shutdown()
    path.unlink(missing_ok=True)


def close(widget, app) -> None:
    """End a session the way closing the window does."""
    widget.shutdown()
    widget.closed_by_test = True
    app.processEvents()


def on_screen(widget) -> str:
    return widget._clip_ids[widget.order[widget.position]]


def label(widget, app) -> str:
    clip_id = on_screen(widget)
    group = widget.cfg.categories[0]
    widget.categories.toggle(group.name, group.options[0].name)
    app.processEvents()
    return clip_id


def unannotated_ahead(widget, n: int = 12) -> list[str]:
    """The clips Tab would visit next, in turn."""
    done = widget.annotations.done_ids
    ahead = [widget._clip_ids[i] for i in widget.order[widget.position + 1:]]
    return [c for c in ahead if c not in done][:n]


def wait_warm(widget, app) -> None:
    deadline = time.monotonic() + 10
    while widget._warming and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not widget._warming, "the selection pool was scored"


def rows_of(path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["clip_id"]: r for r in csv.DictReader(fh)}


# --------------------------------------------------------------------------- #
# the base order
# --------------------------------------------------------------------------- #
def test_the_base_order_keeps_its_clips_in_place_when_clips_are_added() -> None:
    ids = [clip_id_for("movie_a", t, 0) for t in range(300)]
    order = base_order(ids, 0)
    assert sorted(order) == list(range(300)), "every clip once"
    assert order != list(range(300)), "shuffled"
    assert base_order(ids, 0) == order, "the same order every time"
    assert base_order(ids, 0, shuffle=False) == list(range(300)), "or manifest order"

    # A second movie sorts in between, so every later manifest position shifts.
    more = sorted(ids + [clip_id_for("movie_0", t, 0) for t in range(80)]
                  + [clip_id_for("movie_b", t, 0) for t in range(80)])
    grown = [more[i] for i in base_order(more, 0)]
    old = set(ids)
    assert [c for c in grown if c in old] == [ids[i] for i in order], (
        "the old clips keep their relative order")
    first_new = min(n for n, c in enumerate(grown) if c not in old)
    assert first_new < 30, f"the new clips are spread in, the first at {first_new}"


def test_the_base_order_is_the_same_in_another_process() -> None:
    ids = [clip_id_for("m", t, f) for t in range(40) for f in (0, 50)]
    script = ("import json,sys; from trackanno.annotate.order import base_order; "
              "print(json.dumps(base_order(json.loads(sys.argv[1]), 0)))")
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(SRC)}
        out = subprocess.run([sys.executable, "-c", script, json.dumps(ids)], env=env,
                             capture_output=True, text=True, check=True).stdout
        assert json.loads(out) == base_order(ids, 0), f"PYTHONHASHSEED={hash_seed}"


def test_the_saved_clip_and_its_picks_go_back_before_the_saved_next_clip() -> None:
    ids = [f"c{i:02d}" for i in range(10)]
    order = list(range(10))
    # Picks c08, c09 queued after c03; c04 is next in the base order.
    queue = [0, 1, 2, 3, 8, 9, 4, 5, 6, 7]
    state = resume_state(queue, 3, ids, {8, 9}, {"c00", "c01", "c02"},
                         {"c08": {"clip_id": "c08"}, "c09": {"clip_id": "c09"}})
    assert state == {"clip_id": "c03", "record": None, "next": "c04",
                     "picks": [{"clip_id": "c08"}, {"clip_id": "c09"}]}
    rebuilt, anchor, records = restore(order, ids, {"c00", "c01", "c02"}, state)
    assert rebuilt == queue and anchor == 3 and len(records) == 2

    # Sitting on a pick: it comes back with the rest of its batch.
    state = resume_state(queue, 4, ids, {8, 9}, {"c00", "c01", "c02", "c03"},
                         {"c08": {"clip_id": "c08"}, "c09": {"clip_id": "c09"}})
    rebuilt, anchor, _ = restore(order, ids, {"c00", "c01", "c02", "c03"}, state)
    assert rebuilt[rebuilt.index(8):rebuilt.index(8) + 3] == [8, 9, 4]

    # Without a saved next clip the block goes before the first unannotated one.
    rebuilt, anchor, _ = restore(order, ids, {"c00", "c01"}, {"clip_id": "c07"},
                                 move_alone=True)
    assert rebuilt[:4] == [0, 1, 7, 2] and anchor == 7
    assert restore(order, ids, {"c00"}, {"clip_id": "c07", "picks": []}) == (order, 7, []), (
        "a clip nothing was queued with stays where it is")
    assert restore(order, ids, set(), {"clip_id": "gone"}) == (order, None, [])


# --------------------------------------------------------------------------- #
# two sessions on the annotation screen
# --------------------------------------------------------------------------- #
def test_a_second_session_serves_the_same_queue(app, cfg, store, session) -> None:
    first = session(cfg, store)
    order = list(first.order)
    close(first, app)
    second = session(cfg, store)
    assert second.order == order, "the same queue"
    assert len(order) == len(store) == 4 * COPIES


def test_a_reopened_session_opens_on_the_clip_left_on_screen(app, cfg, store, session) -> None:
    first = session(cfg, store)
    label(first, app)
    label(first, app)
    skipped = on_screen(first)
    first.next_clip()                      # passed over, not labelled
    app.processEvents()
    left_on, ahead = on_screen(first), unannotated_ahead(first)
    close(first, app)

    second = session(cfg, store)
    assert on_screen(second) == left_on, f"not {on_screen(second)} (skipped {skipped})"
    assert unannotated_ahead(second) == ahead, "Tab visits the same clips in turn"
    second.next_unannotated()
    app.processEvents()
    assert on_screen(second) == ahead[0]


def test_a_reopened_session_opens_where_the_labelling_stopped(app, cfg, store, session) -> None:
    first = session(cfg, store)
    labelled = [label(first, app) for _ in range(5)]
    stopped = on_screen(first)
    close(first, app)

    second = session(cfg, store)
    assert on_screen(second) == stopped
    assert [second._clip_ids[i] for i in second.order[:5]] == labelled, (
        "everything before it is labelled, in the order it was labelled")


def test_a_state_saved_for_another_csv_is_not_used(app, cfg, store, session, root) -> None:
    from fixtures import suggester_for

    from trackanno.gui.app import AnnotationWidget

    first = session(cfg, store)
    for _ in range(3):
        label(first, app)
    close(first, app)

    other = root / "another.csv"
    other.unlink(missing_ok=True)
    widget = AnnotationWidget(cfg, store, AnnotationStore(other, cfg), suggester_for(cfg))
    try:
        app.processEvents()
        assert widget.position == 0, "a fresh CSV opens on the first clip"
    finally:
        widget.shutdown()
        other.unlink(missing_ok=True)


def test_a_state_naming_only_the_clip_opens_there(app, cfg, store, session) -> None:
    from trackanno.gui.app import STATE_FILE

    first = session(cfg, store)
    label(first, app)
    target = first._clip_ids[first.order[7]]
    close(first, app)
    (cfg.paths.work_dir / STATE_FILE).write_text(json.dumps({"clip_id": target}),
                                                 encoding="utf-8")
    second = session(cfg, store)
    assert on_screen(second) == target
    assert second.position == 1, "moved up to the first unannotated clip"


def test_a_damaged_state_still_opens(app, selecting, store, session, stub) -> None:
    from trackanno.gui.app import STATE_FILE

    first = session(selecting, store)
    target, pick = (first._clip_ids[first.order[n]] for n in (5, 9))
    key = first._state_key()
    close(first, app)
    path = selecting.paths.work_dir / STATE_FILE
    path.write_text(json.dumps({
        "csv": key, "clip_id": target, "next": ["?"], "movie": 3,
        "picks": ["junk", {"clip_id": pick}, {"clip_id": pick, "rule": "margin"}],
    }), encoding="utf-8")
    second = session(selecting, store)
    assert on_screen(second) == target
    assert unannotated_ahead(second)[0] == pick, "the pick with a rule is kept"
    path.write_text("{not json", encoding="utf-8")
    third = session(selecting, store)
    assert third.position == 0


def test_the_movie_filter_is_kept(app, cfg, store, session) -> None:
    first = session(cfg, store)
    first.movie_combo.setCurrentIndex(first.movie_combo.findData("synthetic_b"))
    app.processEvents()
    label(first, app)
    left_on = on_screen(first)
    close(first, app)

    second = session(cfg, store)
    assert second.movie_combo.currentData() == "synthetic_b"
    assert on_screen(second) == left_on
    assert len(second.order) == int((store.manifest["movie_id"] == "synthetic_b").sum())


def test_tab_goes_back_to_an_unannotated_clip_before_the_last(app, cfg, store, session) -> None:
    widget = session(cfg, store)
    first = on_screen(widget)
    widget.position = len(widget.order) - 1
    widget._load()
    widget.next_unannotated()
    app.processEvents()
    assert on_screen(widget) == first, "back to the first unannotated clip"
    assert any("back to the first" in m for m in widget.messages), widget.messages[-3:]


# --------------------------------------------------------------------------- #
# with the selector on
# --------------------------------------------------------------------------- #
def picks_from_the_end(widget, n: int = 6) -> list[dict]:
    """A batch of the last ``n`` clips of the queue, reversed: a real move."""
    tail = [widget._clip_ids[i] for i in widget.order[-n:]][::-1]
    return [record(c, r) for r, c in enumerate(tail)]


def test_the_queued_picks_carry_over_to_the_next_session(
    app, selecting, store, session, stub
) -> None:
    first = session(selecting, store)
    assert first._warming, "the pool is still being scored"
    stub.batch = picks_from_the_end(first)
    picks = [r["clip_id"] for r in stub.batch]
    stub.release.set()
    wait_warm(first, app)
    assert unannotated_ahead(first)[:6] == picks, "the picks follow the clip on screen"

    label(first, app)                       # the opening clip
    label(first, app)                       # pick 0
    label(first, app)                       # pick 1
    left_on, ahead = on_screen(first), unannotated_ahead(first)
    assert left_on == picks[2]
    close(first, app)

    stub.release.clear()
    second = session(selecting, store)
    assert second._warming, "scoring has not finished"
    assert on_screen(second) == left_on, "opens on the pick left on screen"
    assert unannotated_ahead(second) == ahead, "with the same clips ahead"
    order = list(second.order)

    # The same model tops its batch up past the picks still queued.
    extra = [c for c in (second._clip_ids[i] for i in order[30:40])
             if c not in picks and c not in second.annotations.rows][:2]
    stub.batch = stub.batch + [record(c, 6 + r) for r, c in enumerate(extra)]
    stub.release.set()
    wait_warm(second, app)
    assert second.order == order, "scoring with the same model leaves the queue alone"

    second.next_unannotated()
    app.processEvents()
    assert on_screen(second) == picks[3]
    chosen = label(second, app)
    kept = decode_provenance(rows_of(session.path)[chosen][PROVENANCE_COLUMN])
    assert kept["rule"] == "margin" and kept["rank"] == 3, (
        f"the pick's reason survives the restart: {kept}")


def test_a_pick_left_on_screen_keeps_its_reason(app, selecting, store, session, stub) -> None:
    first = session(selecting, store)
    stub.batch = picks_from_the_end(first)
    stub.release.set()
    wait_warm(first, app)
    label(first, app)                       # the opening clip; pick 0 comes up
    left_on = on_screen(first)
    assert left_on == stub.batch[0]["clip_id"]
    close(first, app)

    second = session(selecting, store)
    assert on_screen(second) == left_on
    chosen = label(second, app)
    kept = decode_provenance(rows_of(session.path)[chosen][PROVENANCE_COLUMN])
    assert kept.get("rule") == "margin" and kept.get("rank") == 0, (
        f"recorded as the selector's pick: {kept}")


def test_a_new_model_replaces_the_queued_picks(app, selecting, store, session, stub) -> None:
    from trackanno.gui.app import STATE_FILE

    stub.model_stamp = "model 1"
    first = session(selecting, store)
    stub.batch = picks_from_the_end(first)
    stub.release.set()
    wait_warm(first, app)
    label(first, app)
    left_on = on_screen(first)
    old = [r["clip_id"] for r in stub.batch]
    close(first, app)

    stub.model_stamp = "model 2"
    stub.release.clear()
    second = session(selecting, store)
    assert on_screen(second) == left_on
    queued = {second._clip_ids[i] for i in second._placed}
    assert queued == {left_on} and set(second._served) == {left_on}, (
        f"only the clip on screen keeps its reason, not the old model's picks: {queued}")
    fresh = [record(second._clip_ids[i], r) for r, i in enumerate(second.order[20:22])]
    assert not {r["clip_id"] for r in fresh} & set(old)
    stub.batch = fresh
    stub.release.set()
    wait_warm(second, app)
    fresh_ids = [r["clip_id"] for r in fresh]
    assert on_screen(second) == left_on, "the clip on screen stays"
    assert unannotated_ahead(second)[:2] == fresh_ids, "the new model's picks come next"
    close(second, app)

    saved = json.loads((selecting.paths.work_dir / STATE_FILE).read_text(encoding="utf-8"))
    assert [p["clip_id"] for p in saved["picks"]] == fresh_ids
    assert saved["model"] == "model 2"
    third = session(selecting, store)
    assert unannotated_ahead(third)[:2] == fresh_ids
    assert {third._clip_ids[i] for i in third._placed} == {left_on, *fresh_ids}


def test_closing_under_feature_conditions_leaves_the_clip_in_place(
    app, cfg, store, session
) -> None:
    from types import SimpleNamespace

    from trackanno.gui.app import STATE_FILE

    first = session(cfg, store)
    base = list(first.order)
    matching = {first._clip_ids[i] for i in base[10:20]}
    first._conditions = lambda: [SimpleNamespace(label="beat_hz > 1")]
    first._condition_ids = lambda: matching
    first._sync_conditions = lambda n: None
    first._apply_filters()
    app.processEvents()
    assert len(first.order) == 10
    first.position = len(first.order) - 1   # the last clip meeting the conditions
    first._load()
    left_on = on_screen(first)
    close(first, app)
    saved = json.loads((cfg.paths.work_dir / STATE_FILE).read_text(encoding="utf-8"))
    assert saved["clip_id"] == left_on and "next" not in saved, saved

    second = session(cfg, store)
    assert on_screen(second) == left_on
    assert second.order == base, "the clip stays where the shuffle has it"


def test_a_visit_to_review_mode_does_not_move_the_resume_point(
    app, cfg, store, session
) -> None:
    first = session(cfg, store)
    for _ in range(4):
        label(first, app)
    working_on = on_screen(first)
    first.mode_combo.setCurrentIndex(first.mode_combo.findData("review"))
    app.processEvents()
    first.next_clip()                       # the second label
    app.processEvents()
    assert on_screen(first) != working_on
    first.mode_combo.setCurrentIndex(first.mode_combo.findData("annotate"))
    app.processEvents()
    assert on_screen(first) == working_on, "back where annotating stopped"
    close(first, app)

    second = session(cfg, store)
    assert on_screen(second) == working_on


def test_back_from_review_mode_the_queued_picks_are_still_ahead(
    app, selecting, store, session, stub
) -> None:
    first = session(selecting, store)
    stub.batch = picks_from_the_end(first)
    stub.release.set()
    wait_warm(first, app)
    label(first, app)                       # the opening clip; pick 0 comes up
    left_on, ahead = on_screen(first), unannotated_ahead(first)
    assert left_on == stub.batch[0]["clip_id"]
    stub.batch = []                         # a new batch would queue nothing
    first.mode_combo.setCurrentIndex(first.mode_combo.findData("review"))
    app.processEvents()
    first.mode_combo.setCurrentIndex(first.mode_combo.findData("annotate"))
    app.processEvents()
    assert on_screen(first) == left_on
    assert unannotated_ahead(first) == ahead, "the picks are still queued"
    chosen = label(first, app)
    kept = decode_provenance(rows_of(session.path)[chosen][PROVENANCE_COLUMN])
    assert kept.get("rule") == "margin" and kept.get("rank") == 0, kept


def test_the_model_stamp_is_the_file_as_it_was_read(root) -> None:
    from fixtures import build_case

    from trackanno.learn.suggest import MODEL_FILE, Suggester

    cfg, _ = build_case(root, "stamp")
    path = cfg.paths.work_dir / MODEL_FILE
    suggester = Suggester(cfg)
    assert suggester.ready
    read = path.stat()
    assert suggester.model_stamp == f"{read.st_size}-{read.st_mtime_ns}"
    # A refit rewrites the file after the load.
    os.utime(path, ns=(read.st_atime_ns, read.st_mtime_ns + 10**9))
    assert suggester.model_stamp == f"{read.st_size}-{read.st_mtime_ns}"
    assert Suggester(cfg).model_stamp != suggester.model_stamp


class SlowFile:
    """Writes that wait until the test opens ``gate``."""

    def __init__(self):
        self.gate = threading.Event()
        self.texts: list[str] = []

    def write(self, text: str) -> None:
        self.gate.wait(10)
        self.texts.append(text)


def test_the_state_is_written_off_the_gui_thread_and_never_raises(tmp_path) -> None:
    from trackanno.annotate.order import StateWriter

    writer = StateWriter(tmp_path / "state.json")
    slow = SlowFile()
    writer._write = slow.write
    started = time.monotonic()
    for n in range(20):
        writer.put(str(n))
    assert time.monotonic() - started < 0.5, "putting never waits for the write"
    assert not writer.flush(0.05), "the first write is still waiting"
    slow.gate.set()
    assert writer.flush(5)
    assert slow.texts[-1] == "19" and len(slow.texts) <= 2, slow.texts

    path = tmp_path / "state.json"
    writer = StateWriter(path)
    writer.put('{"n": 1}')
    assert writer.flush(5) and path.read_text(encoding="utf-8") == '{"n": 1}'
    writer.put('{"n": 2}')
    assert writer.flush(5) and path.read_text(encoding="utf-8") == '{"n": 2}'
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"], "no temporary file left"
    broken = StateWriter(tmp_path / "missing" / "state.json")
    broken.put("{}")
    assert broken.flush(5), "a failed write is dropped"
