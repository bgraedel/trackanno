"""The annotation screen: one clip at a time, a keypress labels it and moves on.

Every label is written to the CSV at once, so a session resumes after a crash.
"""

from __future__ import annotations

import html
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from qtpy.QtCore import QEvent, Qt, QTimer, Signal
from qtpy.QtGui import QKeySequence

try:  # QtGui on Qt6, QtWidgets on Qt5
    from qtpy.QtGui import QShortcut
except ImportError:  # pragma: no cover
    from qtpy.QtWidgets import QShortcut

from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSplitter, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget, QWidgetAction,
)

from ..annotate.boxes import OLDER_LAYOUT
from ..annotate.clips import ClipStore
from ..annotate.order import StateWriter, base_order, restore, resume_state
from ..config import FIXED_SETTINGS, Config
from ..infer.agreement import differs, load_cv_predictions
from ..video.movies import pixel_size_um
from ..view.overlay import FOLLOW_LABELS, FOLLOW_MODES, build_clip_view
from ..annotate.shapes import tidy_shapes
from ..annotate.store import (
    MARKS_COLUMN, AnnotationStore, decode_marks, encode_provenance, plain_json,
)
from ..learn.suggest import Suggester
from .contrast import ContrastBar
from .panels import CategoryPanel, MetadataPanel
from .prefetch import Prefetcher
from .theme import compact_button, tokens
from .kymograph import KymographView
from .series import SeriesView
from .shapes import HOW_TO_DRAW, describe, to_cache, to_movie
from .viewer import SimpleViewer, follow_combo
from .viewprefs import load_tool_settings, load_view, save_tool_setting, save_view

# Where the annotate queue stands, read when the screen opens.
STATE_FILE = ".gui_state.json"
# How long closing waits for the last write of it, in seconds.
STATE_FLUSH_S = 2.0

ZOOM_STEPS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)

AUTOPLAY = FIXED_SETTINGS["ui.autoplay"]
LOOP = FIXED_SETTINGS["ui.loop"]
PREFETCH = FIXED_SETTINGS["ui.prefetch"]                # clips read ahead
RESUME = FIXED_SETTINGS["ui.resume"]                    # or "first_unannotated"
SHUFFLE_SEED = FIXED_SETTINGS["ui.shuffle_seed"]
KYMO_SMOOTH_PX = FIXED_SETTINGS["ui.kymo_smooth_px"]    # centreline fit tolerance
SELECT_BATCH_SIZE = FIXED_SETTINGS["suggest.select_batch_size"]
AUDIT_VISIBLE = FIXED_SETTINGS["suggest.audit_visible"]  # say when a clip is held out

# A saved shape whose tool is no longer in the config.
UNKNOWN_TOOL_COLOUR = "#CCCCCC"

# Shown in review mode in place of a suggestion.
REVIEW_SUGGESTION_NOTE = "no suggestion here: this model was fitted on this label"


def _usable_record(record) -> bool:
    """Whether a saved selector record names a clip and can go to the CSV."""
    if not isinstance(record, dict) or not record.get("clip_id"):
        return False
    try:
        encode_provenance(record)
    except (TypeError, ValueError):
        return False
    return True


class AnnotationWidget(QWidget):
    """The annotation screen as a plain widget; status goes out via ``status_message``."""

    status_message = Signal(str, int)
    counts_changed = Signal(int, int)      # labelled, total in the current filter
    model_refreshed = Signal()             # a new model is in place
    suggester_built = Signal(object, int)  # retrained suggester, its generation
    selection_warmed = Signal(object)

    def __init__(self, cfg: Config, store: ClipStore, annotations: AnnotationStore,
                 suggester: Suggester | None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.store = store
        self.annotations = annotations
        # Needed for WidgetWithChildrenShortcut, which keeps keys off other pages.
        self.setFocusPolicy(Qt.StrongFocus)

        # "annotate" walks unlabelled clips; "review" walks labelled ones in label order.
        self.mode = "annotate"
        # Cross-validation predictions per labelled clip.
        self._answers: dict[str, dict] = {}
        self._agreement_problem = ""

        view = load_view()
        self.show_overlay = view["show_overlay"]
        self.show_context = view["show_context_tracks"]
        self.show_skeleton = view["show_skeleton"]
        self.show_contrast = view["show_contrast"]
        self.show_kymograph = view["show_kymograph"]
        self.show_movie = view["show_movie"]
        self.show_shapes = view["show_shapes"]
        self.follow = view["follow"] if view["follow"] in FOLLOW_MODES else "centred"
        self.zoom = float(min(max(view["view_zoom"], ZOOM_STEPS[0]), ZOOM_STEPS[-1]))
        self._saved_contrast = (view["contrast"], view["gamma"])
        self._loaded_at = time.time()
        self._current_values: dict[str, str] = {}
        self._suppress_advance = False
        # A commit warning shown after the next _load().
        self._pending_message: str | None = None
        self._commit_refused = False
        self._clip = None
        self._boxes = None
        # Overlay notes already on the status line.
        self._box_notes: set[str] = set()
        # The clip's crop origin per frame and its scale, to map shapes to movie pixels.
        self._origins = None
        self._scale = 1.0
        self._current_suggestion: dict = {}
        self._suggestion_note = ""
        self._labels_since_train = 0
        self._retrain_thread = None
        # Bumped on reload; retrains from older generations are dropped.
        self._suggester_generation = 0
        self.suggester = suggester
        # The model file behind the queued picks.
        self._picks_stamp: str | None = None
        # Picks restored from the last session by this same model: scoring at open keeps them.
        self._keep_restored = False
        # Selector records by clip_id, and the queue entries the selector moved.
        self._served: dict[str, dict] = {}
        self._placed: set[int] = set()
        # The last queue state saved in annotate mode, to go back to after review mode.
        self._last_state: dict | None = None
        self._state_writer = StateWriter(cfg.paths.work_dir / STATE_FILE)
        self._shut_down = False

        self.metrics_window = None
        # Clips in the queue before the metrics window's feature conditions.
        self._before_conditions = 0
        # The column plotted under the clip in place of the kymograph, and each movie's tracks.
        self.series_column = ""
        self._series_sources: dict = {}

        self.order: list[int] = list(range(len(store)))
        self.position = 0
        # Plain list: a pandas lookup per keypress is slow.
        self._clip_ids: list[str] = store.manifest["clip_id"].astype(str).tolist()

        # Seeded shuffle against order effects, the same in every session.
        self._shuffled_index = base_order(self._clip_ids, SHUFFLE_SEED, cfg.ui.shuffle)

        self._build_ui()
        self._bind_shortcuts()
        self.model_refreshed.connect(self._refresh_selection)
        self.suggester_built.connect(self._adopt_suggester)
        self.selection_warmed.connect(self._on_selection_warmed)

        self.prefetcher = Prefetcher(store, PREFETCH)
        self._warming = self._warm_selection()
        resume = self._read_state()
        if resume is not None:
            self._select_movie(resume.get("movie"))
        self._apply_filters(initial=True, resume=resume)
        if AUTOPLAY:
            self.viewer.play()

    # ------------------------------------------------------------------ ui -- #
    def _status(self, message: str, timeout: int = 0) -> None:
        self.status_message.emit(message, timeout)

    def _build_ui(self) -> None:
        self.viewer = SimpleViewer(fps=self.cfg.ui.fps, loop=LOOP)
        if hasattr(self.viewer, "set_edges"):
            self.viewer.set_edges(self.cfg.keypoints.edge_idx if self.cfg.is_pose else [])

        # -- top bar --
        self.movie_combo = QComboBox()
        self.movie_combo.addItem("all movies", None)
        for movie_id in self.store.movie_ids:
            self.movie_combo.addItem(movie_id, movie_id)
        self.movie_combo.setFocusPolicy(Qt.NoFocus)
        # Elide long movie ids.
        self.movie_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.movie_combo.setMinimumContentsLength(12)
        self.movie_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.movie_combo.currentIndexChanged.connect(lambda _: self._apply_filters())

        # The feature conditions set in the metrics window; hidden without any.
        self.conditions_button = QPushButton("")
        self.conditions_button.setProperty("accent", "true")
        self.conditions_button.setFocusPolicy(Qt.NoFocus)
        self.conditions_button.setVisible(False)
        self.conditions_button.clicked.connect(self._show_conditions)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("annotate", "annotate")
        self.mode_combo.addItem("review labelled", "review")
        self.mode_combo.setFocusPolicy(Qt.NoFocus)
        self.mode_combo.setToolTip(
            "Annotate unlabelled clips, or review labelled ones (Tab jumps to a disagreement)."
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        # The show menu: ticking an item leaves the menu open.
        self.show_menu = QMenu(self)
        pose = self.cfg.is_pose
        self.overlay_box = self._show_item(
            "marker (o)", "Outline the animal this clip follows.",
            self.show_overlay, self._on_overlay_toggled)
        self.context_box = self._show_item(
            "neighbours (c)", "Also outline other tracks in the crop.",
            self.show_context, self._on_context_toggled)
        self.skeleton_box = self._show_item(
            "keypoints", "Draw the pose keypoints on the marker.",
            self.show_skeleton, self._on_skeleton_toggled, visible=pose)
        self.contrast_box = self._show_item(
            "contrast bar", "Show the contrast bar under the clip; hidden, its settings "
            "still apply.", self.show_contrast, self._on_contrast_toggled)
        self.kymo_box = self._show_item(
            "kymograph", "Show the flagellum's curvature against time under the clip.",
            self.show_kymograph, self._on_kymograph_toggled, visible=pose)
        self.movie_box = self._show_item(
            "movie name", "Name the movie the clip comes from; untick to judge clips blind.",
            self.show_movie, self._on_movie_toggled)
        self.shapes_box = self._show_item(
            "shapes (d)", "Show the drawing tools over the clip and the shapes drawn.",
            self.show_shapes, self._on_shapes_toggled, visible=bool(self.cfg.shapes))
        self.show_menu.addSeparator()
        self.metrics_box = self._show_item(
            "metrics window (m)", "The computed metrics of this clip.",
            False, self._on_metrics_toggled)

        self.show_button = QToolButton()
        self.show_button.setObjectName("showButton")
        self.show_button.setText("show")
        self.show_button.setMenu(self.show_menu)
        self.show_button.setPopupMode(QToolButton.InstantPopup)
        self.show_button.setFocusPolicy(Qt.NoFocus)

        self.follow_combo = follow_combo(self.follow)
        self.follow_combo.currentIndexChanged.connect(self._on_follow_changed)

        self.zoom_label = QLabel("1.0x")
        self.zoom_label.setMinimumWidth(38)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setToolTip("Zoom into the crop (+ / - / 0).")

        help_btn = compact_button("?", 28, "keyboard shortcuts")
        help_btn.clicked.connect(self._show_help)

        top = QHBoxLayout()
        top.addWidget(QLabel("mode"))
        top.addWidget(self.mode_combo)
        top.addSpacing(12)
        top.addWidget(QLabel("movie"))
        top.addWidget(self.movie_combo, 1)
        top.addWidget(self.conditions_button)
        top.addSpacing(12)
        top.addWidget(self.show_button)
        top.addSpacing(12)
        top.addWidget(QLabel("view (s)"))
        top.addWidget(self.follow_combo)
        top.addWidget(self.zoom_label)
        top.addStretch(1)
        top.addWidget(help_btn)

        # -- side panel --
        self.categories = CategoryPanel(self.cfg)
        self.categories.changed.connect(self._on_category_changed)

        self.uncertain_box = QCheckBox("uncertain (u)")
        self.uncertain_box.setFocusPolicy(Qt.NoFocus)

        # A focused line edit eats shortcut keys: "n" enters, Esc/Enter leave.
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("notes (n to type, Esc when done)")
        self.notes.installEventFilter(self)
        self.notes.returnPressed.connect(self._leave_notes)

        # Frames marked on the clip, saved with the label as movie frames.
        self._marks: set[int] = set()
        self.marks_label = QLabel("")
        self.marks_label.setWordWrap(True)
        self.marks_label.setProperty("role", "muted")
        self.marks_label.setTextFormat(Qt.RichText)
        self.marks_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.marks_label.setFocusPolicy(Qt.NoFocus)        # keys stay with the window
        self.marks_label.setToolTip("Click a frame to go to it, × to unmark it")
        self.marks_label.linkActivated.connect(self._on_mark_link)

        # Shapes drawn on the clip, saved with the label in movie frames and pixels.
        self._shapes: list[dict] = []
        self._selected: int | None = None           # index into _shapes
        self._tool_index = -1
        self.shapes_label = QLabel("")
        self.shapes_label.setWordWrap(True)
        self.shapes_label.setProperty("role", "muted")
        self.shapes_label.setTextFormat(Qt.RichText)
        self.shapes_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.shapes_label.setFocusPolicy(Qt.NoFocus)
        self.shapes_label.setToolTip("Click a shape to go to its frame and select it, "
                                     "× to delete it")
        self.shapes_label.linkActivated.connect(self._on_shape_link)
        # Tool settings by name: the config's, then what this user set in the window.
        saved = load_tool_settings()
        self._tool_settings = {
            tool.name: {"smoothing": float(tool.smoothing), "arrow": bool(tool.arrow),
                        **{k: v for k, v in saved.get(tool.name, {}).items()
                           if k in ("smoothing", "arrow")}}
            for tool in self.cfg.shapes}
        self.shape_tools = None
        if self.cfg.shapes:
            self.shape_tools = self.viewer.canvas.set_tools(self.cfg.shapes)
            self.shape_tools.setVisible(self.show_shapes)
            self.shape_tools.picked.connect(self._pick_tool)
            self.shape_tools.setting_changed.connect(self._on_tool_setting)
            for i, tool in enumerate(self.cfg.shapes):
                self.shape_tools.set_settings(i, self._tool_settings[tool.name])
        self.viewer.canvas.shape_drawn.connect(self._on_shape_drawn)
        self.viewer.canvas.shape_clicked.connect(self._select_shape)
        self.viewer.frame_changed.connect(self._on_frame_for_selection)
        self.viewer.canvas.tool_dropped.connect(lambda: self._pick_tool(-1))

        self.metadata = MetadataPanel()
        self.metadata.set_movie_shown(self.show_movie)

        # Review mode only: who labelled the clip, and any model disagreement.
        self.review_note = QLabel("")
        self.review_note.setWordWrap(True)
        self.review_note.setTextFormat(Qt.RichText)
        self.review_note.setProperty("role", "muted")
        self.review_note.setVisible(False)

        source_title = QLabel("source")
        source_title.setStyleSheet("font-weight:600;")

        side_layout = QVBoxLayout()
        side_layout.setContentsMargins(10, 0, 4, 0)
        side_layout.addWidget(self.categories)
        side_layout.addWidget(self.uncertain_box)
        side_layout.addWidget(self.notes)
        side_layout.addWidget(self.marks_label)
        side_layout.addWidget(self.shapes_label)
        side_layout.addSpacing(8)
        side_layout.addWidget(source_title)
        side_layout.addWidget(self.metadata)
        side_layout.addWidget(self.review_note)
        side = QWidget()
        side.setLayout(side_layout)
        side.setMinimumWidth(280)

        self.contrast = ContrastBar(*self._saved_contrast)
        self._saved_contrast = (self.contrast.mode, round(self.contrast.gamma, 3))
        self.contrast.changed.connect(self._on_contrast_changed)
        self.contrast.setVisible(self.show_contrast)
        self.viewer.frame_changed.connect(self.contrast.set_frame)
        # Remembers the contrast mode and gamma once a drag settles.
        self._contrast_timer = QTimer(self)
        self._contrast_timer.setSingleShot(True)
        self._contrast_timer.setInterval(500)
        self._contrast_timer.timeout.connect(self._save_contrast)

        clip_pane = QWidget()
        clip_layout = QVBoxLayout(clip_pane)
        clip_layout.setContentsMargins(0, 0, 0, 0)
        clip_layout.addWidget(self.viewer, 1)
        clip_layout.addWidget(self.contrast)

        self.kymo_view = KymographView()
        self.kymo_view.frame_picked.connect(self._scrub_to)
        self.kymo_view.set_sign_mode(self.cfg.ui.kymo_sign)
        self.series_view = SeriesView()
        self.series_view.frame_picked.connect(self._scrub_to)
        self.series_view.closed.connect(lambda: self.pick_series(""))
        if hasattr(self.viewer, "frame_changed"):
            self.viewer.frame_changed.connect(self.kymo_view.set_frame)
            self.viewer.frame_changed.connect(self.series_view.set_frame)
        # The kymograph and the plot picked in the metrics window share the space under the clip.
        self.under_clip = QStackedWidget()
        self.under_clip.addWidget(self.kymo_view)
        self.under_clip.addWidget(self.series_view)
        self.under_clip.setVisible(self._kymograph_wanted())

        left = QSplitter(Qt.Vertical)
        left.addWidget(clip_pane)
        left.addWidget(self.under_clip)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        left.setSizes([560, 210])
        left.setCollapsible(0, False)
        self.kymo_splitter = left

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([820, 300])

        # -- bottom bar --
        self.prev_btn = QPushButton("< prev")
        self.prev_btn.setFocusPolicy(Qt.NoFocus)
        self.prev_btn.clicked.connect(self.previous_clip)
        self.next_btn = QPushButton("next >")
        self.next_btn.setFocusPolicy(Qt.NoFocus)
        self.next_btn.clicked.connect(self.next_clip)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.counter = QLabel("-")
        self.counter.setMinimumWidth(220)
        self.counter.setAlignment(Qt.AlignCenter)

        bottom = QHBoxLayout()
        bottom.addWidget(self.prev_btn)
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.counter)
        bottom.addWidget(self.next_btn)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 8, 10, 8)
        root_layout.addLayout(top)
        root_layout.addWidget(splitter, 1)
        root_layout.addLayout(bottom)

        self._sync_zoom_label()

    def _show_item(self, text: str, tip: str, checked: bool, slot,
                   visible: bool = True) -> QCheckBox:
        """A tick box in the show menu."""
        box = QCheckBox(text)
        box.setToolTip(tip)
        box.setChecked(checked)
        box.setFocusPolicy(Qt.NoFocus)
        box.setStyleSheet("QCheckBox{padding:5px 12px;}")
        box.stateChanged.connect(slot)
        action = QWidgetAction(self.show_menu)
        action.setDefaultWidget(box)
        action.setVisible(visible)
        self.show_menu.addAction(action)
        return box

    def _bind_shortcuts(self) -> None:
        def bind(sequence: str, handler):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(handler)

        keys = self.cfg.keys
        for seq in keys["next"]:
            bind(seq, self.next_clip)
        for seq in keys["prev"]:
            bind(seq, self.previous_clip)
        for seq in keys["next_unannotated"]:
            bind(seq, self._on_next_gap)
        for seq in keys["play_pause"]:
            bind(seq, self.viewer.toggle_play)
        for seq in keys["overlay"]:
            bind(seq, lambda: self.overlay_box.setChecked(not self.overlay_box.isChecked()))
        for seq in keys["stabilise"]:
            bind(seq, self.cycle_follow)
        for seq in keys["context"]:
            bind(seq, lambda: self.context_box.setChecked(not self.context_box.isChecked()))
        for seq in keys["zoom_in"]:
            bind(seq, lambda: self.step_zoom(+1))
        for seq in keys["zoom_out"]:
            bind(seq, lambda: self.step_zoom(-1))
        for seq in keys["zoom_reset"]:
            bind(seq, lambda: self.set_zoom(1.0))
        for seq in keys["uncertain"]:
            bind(seq, lambda: self.uncertain_box.setChecked(not self.uncertain_box.isChecked()))
        for seq in keys["clear"]:
            bind(seq, self._clear_current)
        for seq in keys["undo"]:
            bind(seq, self._undo)
        for seq in keys["notes"]:
            bind(seq, self._focus_notes)
        for seq in keys["frame_prev"]:
            bind(seq, lambda: self.viewer.step(-1))
        for seq in keys["frame_next"]:
            bind(seq, lambda: self.viewer.step(+1))
        for seq in keys["metrics"]:
            bind(seq, lambda: self.metrics_box.setChecked(not self.metrics_box.isChecked()))
        for seq in keys["mark_frame"]:
            bind(seq, self.toggle_mark)
        for seq in keys["draw"]:
            bind(seq, self.cycle_tool)
        for seq in keys["delete_shape"]:
            bind(seq, self.delete_selected_shape)

        for group in self.cfg.categories:
            for option in group.options:
                bind(
                    option.key,
                    lambda g=group.name, o=option.name: self.categories.toggle(g, o),
                )

    # -------------------------------------------------------------- filters -- #
    def _apply_filters(self, initial: bool = False, resume: dict | None = None) -> None:
        """Rebuild the queue; ``resume`` is a queue state from ``_usable_state`` to
        continue from in place of the clip on screen."""
        current_id = None
        if not initial and self.order:
            # Commit first so a half-typed note is kept.
            self._commit()
            current_id = self._clip_ids[self.order[self.position]]

        manifest = self.store.manifest
        mask = manifest["clip_id"].notna()
        movie_id = self.movie_combo.currentData()
        if movie_id:
            mask &= manifest["movie_id"] == movie_id
        if self.reviewing:
            mask &= manifest["clip_id"].isin(self.annotations.done_ids)
        self._before_conditions = int(mask.sum())
        allowed = self._condition_ids()
        if allowed is not None:
            mask &= manifest["clip_id"].astype(str).isin(allowed)
        self._sync_conditions(int(mask.sum()))

        # Filter the once-shuffled manifest, so the order is stable across filters.
        selected = set(manifest.index[mask].tolist())
        if self.reviewing:
            # Label order, without shuffle or selector batch.
            self.order = [
                index for index in map(self.store.index_of,
                                       self.annotations.labelled_order)
                if index in selected
            ]
        else:
            self.order = [i for i in self._shuffled_index if i in selected]
        self._placed = set()
        self._keep_restored = False
        if not self.order:
            self._show_empty()
            return

        index = self.store.index_of(current_id) if current_id is not None else None
        anchor = index if index in selected else None
        if not self.reviewing:
            if resume is not None:
                anchor = self._restore_queue(resume)
            if not self._keep_restored:
                self.order = self._queue_with_batch(self.order, anchor)

        self.position = 0
        if anchor is not None and anchor in self.order:
            self.position = self.order.index(anchor)
        elif initial and not self.reviewing:
            self.position = self._first_unannotated()
        self._load()

    def _first_unannotated(self) -> int:
        done = self.annotations.done_ids
        for pos, index in enumerate(self.order):
            if self._clip_ids[index] not in done:
                return pos
        return 0

    # --------------------------------------------------------------- resume -- #
    def _state_key(self) -> str:
        """The annotation CSV the saved state belongs to, relative to the work folder."""
        path = Path(self.annotations.path)
        try:
            return Path(os.path.relpath(path, self.cfg.paths.work_dir)).as_posix()
        except ValueError:          # another drive
            return path.as_posix()

    def _read_state(self) -> dict | None:
        """The saved queue state of this CSV, or None."""
        if RESUME != "last_position":
            return None
        try:
            state = json.loads(
                (self.cfg.paths.work_dir / STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(state, dict) or not state.get("clip_id"):
            return None
        key = self._state_key()
        # A state without "csv" names no file and is taken as this one's.
        if state.get("csv", key) != key:
            return None
        return self._usable_state(state)

    def _usable_state(self, state: dict) -> dict:
        """``state`` with its clip's record if usable and the picks the current model made.

        ``legacy`` marks a state naming only the clip, which then moves up to the first
        unannotated clip.
        """
        record = state.get("record")
        if not (_usable_record(record) and record["clip_id"] == state["clip_id"]):
            record = None
        picks = state.get("picks")
        if not (isinstance(picks, list) and self.cfg.suggest.enabled
                and self.cfg.suggest.selection_on
                and state.get("model") == self._suggester_stamp):
            # None queued, or picked by another model: a new batch replaces them.
            picks = []
        return {**state, "legacy": "picks" not in state, "record": record,
                "picks": [p for p in picks if _usable_record(p)]}

    def _select_movie(self, movie_id) -> None:
        """Set the movie filter without rebuilding the queue."""
        found = self.movie_combo.findData(movie_id) if isinstance(movie_id, str) else -1
        if found < 0:
            return
        self.movie_combo.blockSignals(True)
        self.movie_combo.setCurrentIndex(found)
        self.movie_combo.blockSignals(False)

    def _restore_queue(self, state: dict) -> int | None:
        """Put the saved clip and its picks back in the queue; return its entry."""
        self.order, anchor, records = restore(
            self.order, self._clip_ids, self.annotations.rows, state,
            move_alone=state["legacy"])
        if anchor is not None and state["record"]:
            self._serve(anchor, state["record"])
        for record in records:
            self._serve(self.store.index_of(str(record["clip_id"])), record)
        if records:
            # The same model would pick the same clips again.
            self._picks_stamp = self._suggester_stamp
            self._keep_restored = True
        return anchor

    def _serve(self, index: int, record: dict) -> None:
        """Mark queue entry ``index`` as placed by the selector, for ``record``'s reason."""
        self._served[self._clip_ids[index]] = record
        self._placed.add(index)

    def _empty_reason(self) -> str:
        """Why the current filter shows nothing."""
        if self._before_conditions and self._conditions():
            return "no clip meets the feature conditions"
        if not self.reviewing:
            return "no clips match the current filter"
        if self.annotations.done_ids:
            return "nothing labelled in the current filter"
        return "nothing labelled here yet: switch back to annotate"

    def _show_empty(self) -> None:
        self.counter.setText(self._empty_reason())
        self.progress.setValue(0)
        self.kymo_view.clear()
        self.series_view.clear()

    @property
    def reviewing(self) -> bool:
        """True in review mode."""
        return self.mode == "review"

    def _refresh_fold_answers(self) -> None:
        """Load held-out fold predictions from ``cv_predictions.parquet`` (not the saved model)."""
        self._answers, self._agreement_problem = {}, ""
        if not self.annotations.labelled_order:
            return
        try:
            self._answers, self._agreement_problem = load_cv_predictions(self.cfg)
        except Exception as exc:                     # noqa: BLE001
            self._answers = {}
            self._agreement_problem = f"the fold predictions could not be read ({exc})"

    def _on_mode_changed(self, _index: int) -> None:
        self.mode = self.mode_combo.currentData() or "annotate"
        self.review_note.setVisible(self.reviewing)
        if self.reviewing:
            self._refresh_fold_answers()
            self._apply_filters()
        else:
            # Back from reviewing: annotating goes on where it stopped.
            last = self._last_state
            self._apply_filters(resume=None if last is None else self._usable_state(last))
        self._status({
            "annotate": "annotating the clips still to do",
            "review": "reviewing labels, oldest first; Tab jumps to a disagreement",
        }[self.mode], 10000)

    # ------------------------------------------------------------ selection -- #
    @property
    def _suggester_stamp(self) -> str | None:
        """The model file the current suggester was loaded from."""
        return getattr(self.suggester, "model_stamp", None)

    def _queue_with_batch(self, order: list[int], anchor: int | None) -> list[int]:
        """``order`` with the selector's picks moved to just after ``anchor`` (or the front).

        ``anchor`` and unpicked clips keep their relative order.
        """
        batch = self._fresh_batch(order)
        if not batch:
            return order

        index_of = {self._clip_ids[i]: i for i in order}
        picked: list[int] = []
        for record in batch:
            index = index_of.get(str(record["clip_id"]))
            if index is None or index == anchor or index in picked:
                continue
            picked.append(index)
            self._serve(index, record)
        if not picked:
            return order
        taken = set(picked)
        self._picks_stamp = self._suggester_stamp

        rest = [i for i in order if i not in taken]
        splice = rest.index(anchor) + 1 if anchor is not None else 0
        return rest[:splice] + picked + rest[splice:]

    def _fresh_batch(self, order: list[int]) -> list[dict]:
        """The selector's next picks from the filtered clips, or ``[]``."""
        if self.suggester is None or not order or self._warming:
            return []
        try:
            # `order` holds positions, hence .iloc.
            batch = list(self.suggester.selection_batch(
                self.store.manifest.iloc[order],
                self.annotations.done_ids,
                int(SELECT_BATCH_SIZE),
            ))
        except Exception as exc:
            # Fall back to shuffle order.
            message = f"clip selection is off: {type(exc).__name__}: {exc}"
            print(f"[trackanno] {message}")
            self._status(message, 10000)
            return []
        return batch

    def _warm_selection(self) -> bool:
        """Score the selection pool off the UI thread. True if a worker started."""
        suggester, cfg = self.suggester, self.cfg
        if (suggester is None or not hasattr(suggester, "warm")
                or not (cfg.suggest.enabled and cfg.suggest.selection_on)
                or not getattr(suggester, "ready", False)):
            return False
        import threading

        def work():
            try:
                suggester.warm()
            except Exception as exc:
                print(f"[trackanno] scoring the selection pool failed: {exc}")
            try:
                self.selection_warmed.emit(suggester)
            except RuntimeError:          # the widget is gone
                pass

        threading.Thread(target=work, name="trackanno-selection-warm",
                         daemon=True).start()
        return True

    def _on_selection_warmed(self, _suggester) -> None:
        self._warming = False
        if self._keep_restored:
            self._keep_restored = False
            return
        self._refresh_selection()

    def _refresh_selection(self) -> None:
        """Re-queue the clips after the current one when a new model arrives."""
        if not self.order:
            return
        if self.reviewing:
            # Re-read predictions; leave the review order alone.
            self._refresh_fold_answers()
            return
        anchor = self.order[self.position]
        before = self.order
        self.order = self._queue_with_batch(self.order, anchor)
        if self.order == before:
            return
        self.position = self.order.index(anchor)
        # Re-aim prefetch at the new queue.
        self.prefetcher.around(self.order, self.position)
        self._save_state()
        self._status("model updated: the queue ahead was re-selected", 6000)

    # ----------------------------------------------------------- clip load -- #
    def _build_view(self, n_frames: int, size: int):
        return build_clip_view(
            self._boxes, n_frames, size,
            mode=self.follow,
            zoom=self.zoom,
            with_context=self.show_context,
            n_kpts=self.cfg.n_keypoints if self.show_skeleton else 0,
        )

    def _load(self) -> None:
        if not self.order:
            return
        started = time.perf_counter()
        index = self.order[self.position]
        meta = self.store.meta(index)

        try:
            self._clip = self.store.clip(index)
        except Exception as exc:
            # An h264 clip that will not decode: nothing is labelled against the previous
            # clip's pixels; _commit saves nothing while _clip is None.
            self._blank_clip()
            self._status(f"clip {meta['clip_id']} could not be read, so nothing is saved for "
                         f"it: {exc}")
            return
        self._boxes = self.store.clip_boxes(index)
        origins = self.store.origins(index)
        if origins is None:
            origins = np.tile([float(meta["crop_x0"]), float(meta["crop_y0"])],
                              (self._clip.shape[0], 1))
        self._origins = np.asarray(origins, dtype=float)
        self._scale = float(meta["scale"])
        view = self._build_view(self._clip.shape[0], self._clip.shape[1])

        self.viewer.set_overlay(
            self.show_overlay, self.show_context, self.show_skeleton
        )
        self.viewer.set_clip(self._clip, view)
        self.contrast.set_clip(
            self._clip, self.store.header(str(meta["movie_id"])).get("intensity"))
        if AUTOPLAY and not self.viewer.is_playing:
            self.viewer.play()

        self.metadata.update_from(meta, self.store.origins(index))
        self._update_kymograph(self._boxes, meta)
        self._note_boxes(str(meta["movie_id"]))
        self._sync_metrics()
        self._update_series()

        clip_id = str(meta["clip_id"])
        self._resuggest(clip_id)

        existing = self.annotations.get(clip_id)
        self._suppress_advance = True
        self.categories.set_values(existing)
        # After set_values, which repaints the buttons.
        self._paint_suggestion()
        self.uncertain_box.setChecked(bool(existing and existing.get("uncertain") == "1"))
        self.notes.setText((existing or {}).get("notes", ""))
        self._set_marks(decode_marks((existing or {}).get(MARKS_COLUMN)))
        self._set_shapes(self.annotations.shapes_of(clip_id))
        self._suppress_advance = False
        self._current_values = self.categories.values()

        self._paint_review_note(clip_id, existing)

        self._loaded_at = time.time()
        self._update_progress(index, meta, (time.perf_counter() - started) * 1000)
        self.prefetcher.around(self.order, self.position)
        self._save_state()

    def _note_boxes(self, movie_id: str) -> None:
        """Say once why a movie shows no overlay; once for all movies of an older cache."""
        problem = self.store.overlays.problem(movie_id)
        if problem == OLDER_LAYOUT:
            note = ("clips cut by an older trackanno show no overlay; run "
                    f"trackanno upgrade-boxes --config {self.cfg.path}")
        else:
            note = problem and f"no overlay for {movie_id}: {problem}"
        if note and note not in self._box_notes:
            self._box_notes.add(note)
            self._status(note, 15000)

    def _resuggest(self, clip_id: str) -> None:
        """Set the suggestion and its note for ``clip_id``."""
        self._current_suggestion = (
            self.suggester.suggest(clip_id) if self.suggester and self.suggester.ready else {}
        )
        self._suggestion_note = self._why_no_suggestion(clip_id)

    def _paint_suggestion(self) -> None:
        """Show the suggestion; in review mode show only the review note."""
        if self.reviewing:
            self.categories.set_suggestion({}, REVIEW_SUGGESTION_NOTE)
        else:
            self.categories.set_suggestion(self._current_suggestion, self._suggestion_note)

    def _disagreement(self, clip_id: str, suggestion: dict | None = None) -> list[str]:
        """Groups where the label differs from the fold prediction ([] if unscored)."""
        row = self.annotations.get(clip_id)
        if row is None:
            return []
        if suggestion is None:
            suggestion = self._answers.get(clip_id) or {}
        return differs(row, suggestion)

    def _paint_review_note(self, clip_id: str, existing: dict | None) -> None:
        """Show who labelled the clip and where the fold prediction differs."""
        if not self.reviewing:
            return
        if not existing:
            self.review_note.setText("no label recorded for this clip")
            return
        who = existing.get("annotator") or "an unrecorded annotator"
        when = (existing.get("timestamp_utc") or "")[:16].replace("T", " ")
        line = f"labelled by {who}" + (f" on {when} UTC" if when else "")
        if existing.get("uncertain") == "1":
            line += ", marked uncertain"

        folds = self._answers.get(clip_id) or {}
        disagrees = {entry.split(":", 1)[0] for entry in differs(existing, folds)}
        if disagrees:
            body = ", ".join(
                f"{group} <b>{value}</b>"
                + ("" if confidence is None else f" ({confidence:.0%} sure)")
                for group, (value, confidence) in folds.items()
                if group in disagrees
            )
            line += (f"<br><b>held out, the model said</b> {body}"
                     "<br>Check the clip to see which is right.")
        elif folds:
            line += "<br>held out, the model agreed with this label"
        else:
            line += "<br><i>no held-out prediction for this clip</i>"
        self.review_note.setText(line)

    def _refresh_view(self) -> None:
        """Re-centre / re-zoom / re-mark without re-reading the clip."""
        if self._clip is None:
            return
        view = self._build_view(self._clip.shape[0], self._clip.shape[1])
        self.viewer.set_overlay(
            self.show_overlay, self.show_context, self.show_skeleton
        )
        self.viewer.set_view(view)

    def _update_progress(self, index: int, meta, load_ms: float) -> None:
        done = self.annotations.done_ids
        done_here = sum(1 for i in self.order if self._clip_ids[i] in done)
        total = len(self.order)
        self.progress.setRange(0, max(1, total))
        if self.reviewing:
            # The bar shows review position.
            self.progress.setValue(self.position + 1)
            self.counter.setText(f"reviewing {self.position + 1} / {total} labelled")
        else:
            mark = "OK" if str(meta["clip_id"]) in done else "--"
            self.progress.setValue(done_here)
            self.counter.setText(
                f"[{mark}]  clip {self.position + 1} / {total}   |   {done_here} labelled "
                f"({done_here / max(1, total):.0%})"
            )
        self.counts_changed.emit(done_here, total)
        if self._pending_message:
            self._status(self._pending_message, 6000)
            self._pending_message = None
        else:
            self._status(
                f"load {load_ms:.1f} ms   |   "
                f"{self.annotations.path.name}: {len(self.annotations)} rows"
            )

    def _save_state(self) -> None:
        """Save where the annotate queue stands, off the GUI thread; review mode leaves it."""
        if self.reviewing or not self.order or self._shut_down:
            return
        try:
            state = resume_state(self.order, self.position, self._clip_ids, self._placed,
                                 self.annotations.rows, self._served,
                                 filtered=bool(self._conditions()))
            state.update(csv=self._state_key(), movie=self.movie_combo.currentData(),
                         model=self._picks_stamp if state["picks"] else None)
            text = json.dumps(plain_json(state))
        except (TypeError, ValueError):
            return
        self._last_state = state
        self._state_writer.put(text)

    # ------------------------------------------------------------ labelling -- #
    def _on_category_changed(self) -> None:
        if self._suppress_advance or not self.order:
            return
        values = self.categories.values()
        changed_single = [
            g.name for g in self.cfg.categories
            if not g.is_multi and values.get(g.name) != self._current_values.get(g.name)
        ]
        self._current_values = values

        # Review mode never auto-advances; repaint the note against the buttons.
        if self.reviewing:
            clip_id = self._clip_ids[self.order[self.position]]
            self._paint_review_note(
                clip_id, {**(self.annotations.get(clip_id) or {}), **values}
            )
            return
        if not self.cfg.ui.auto_advance or not changed_single:
            return
        # Only a single-choice pick advances.
        if self.annotations.missing_required(values):
            return
        self._commit()
        self.next_clip()

    def _on_screen_matches(self, existing: dict | None) -> bool:
        """True if the buttons, uncertain box and notes equal ``existing``."""
        values = self.categories.values()
        uncertain = self.uncertain_box.isChecked()
        notes = self.notes.text().strip()
        if existing is None:
            return not (any(values.values()) or uncertain or notes or self._marks
                        or self._shapes)
        return (
            all(existing.get(g.name, "") == values.get(g.name, "") for g in self.cfg.categories)
            and existing.get("uncertain", "0") == ("1" if uncertain else "0")
            and existing.get("notes", "") == notes
            and decode_marks(existing.get(MARKS_COLUMN)) == sorted(self._marks)
            and (self.annotations.shapes_of(str(existing.get("clip_id")))
                 == tidy_shapes(self._shapes))
        )

    def _commit(self) -> bool:
        """Write the clip on screen. ``_commit_refused`` says whether input was kept back."""
        self._commit_refused = False
        if not self.order or self._clip is None:
            return False
        meta = self.store.meta(self.order[self.position])
        values = self.categories.values()
        uncertain = self.uncertain_box.isChecked()
        notes = self.notes.text().strip()
        has_any = any(values.values()) or uncertain or notes or self._marks or self._shapes
        existing = self.annotations.get(str(meta["clip_id"]))
        if not has_any:
            # Deselecting everything un-labels the clip.
            if existing is not None:
                try:
                    self.annotations.clear(str(meta["clip_id"]))
                except OSError as exc:
                    self._pending_message = self._write_failed(exc)
                    self._commit_refused = True
                    return False
                self._pending_message = "annotation cleared"
                return True
            return False

        # Unchanged: skip the rewrite and the no-op undo entry.
        if existing is not None and self._on_screen_matches(existing):
            return False

        missing = self.annotations.missing_required(values)
        if missing and not self.uncertain_box.isChecked():
            self._pending_message = (
                f"not saved: {', '.join(missing)} still unset "
                f"(press u to mark uncertain instead)"
            )
            self._commit_refused = True
            return False

        # Record the shown suggestion, except on a revision.
        revising = self.annotations.get(str(meta["clip_id"])) is not None
        primary = None if revising else next(
            ((g.name, self._current_suggestion[g.name])
             for g in self.cfg.categories if g.name in self._current_suggestion),
            None,
        )
        try:
            self.annotations.record(
                meta, values, uncertain=uncertain, notes=notes,
                dwell_s=time.time() - self._loaded_at,
                suggestion=primary[1] if primary else None,
                suggestion_shown=bool(primary),
                selected_by=self._served.get(str(meta["clip_id"])),
                marked_frames=self._marks,
                shapes=self._shapes,
            )
        except OSError as exc:
            # Report instead of raising out of a Qt slot.
            self._pending_message = self._write_failed(exc)
            self._commit_refused = True
            return False
        self._labels_since_train += 1
        self._maybe_retrain()
        return True

    def _maybe_retrain(self) -> None:
        """Refit in the background once enough new labels have accumulated."""
        if self.suggester is None or not self.cfg.suggest.enabled:
            return
        if self._labels_since_train < self.cfg.suggest.retrain_every:
            return
        # One retrain at a time.
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return
        self._labels_since_train = 0

        import threading

        live = self.cfg
        generation = self._suggester_generation

        def work():
            try:
                from copy import copy

                from ..learn.suggest import train

                # Train on a snapshot so the live CSV stays writable on Windows.
                snapshot = live.paths.work_dir / ".annotations_snapshot.csv"
                self.annotations.snapshot(snapshot)
                cfg = copy(live)
                cfg.paths = copy(live.paths)
                cfg.paths.csv = snapshot
                # One process leaves the other cores to playback and ends with the window.
                train(cfg, verbose=False, parallel=False)
                built = Suggester(live, labels_csv=snapshot)
                built.warm()
                self.suggester_built.emit(built, generation)
            except Exception as exc:
                print(f"[trackanno] background retrain failed: {exc}")

        self._retrain_thread = threading.Thread(
            target=work, name="trackanno-retrain", daemon=True
        )
        self._retrain_thread.start()

    # ---------------------------------------------------------- kymograph -- #
    def _kymo_cutoff_px(self, meta) -> float | None:
        """A centerline's smoothing distance in cache pixels, or None for keypoints."""
        if not self.cfg.centerline.enabled or meta is None:
            return None
        from ..measure.instantaneous import SMOOTHING_UM

        try:
            movie = self.store.header(str(meta["movie_id"])).get("movie", {})
            um_per_px = float(pixel_size_um(self.cfg, movie) or 0)
        except (KeyError, TypeError, ValueError):
            um_per_px = 0.0
        if um_per_px <= 0:
            return None
        return SMOOTHING_UM / um_per_px * float(meta.get("scale", 1.0) or 1.0)

    def _kymograph_wanted(self) -> bool:
        """Whether to show the kymograph (pose projects with 2+ keypoints)."""
        return bool(self.show_kymograph and self.cfg.is_pose
                    and self.cfg.n_keypoints >= 2)

    def _why_no_suggestion(self, clip_id: str) -> str:
        """Why there is no suggestion, or "" (silent unless AUDIT_VISIBLE)."""
        if self._current_suggestion or self.suggester is None:
            return ""
        if not AUDIT_VISIBLE:
            return ""
        if self.suggester.is_audit_clip(clip_id):
            return "held out for audit: no suggestion on this clip"
        if not self.suggester.ready:
            return self.suggester.status_line()
        return "the model has nothing to say about this clip"

    def apply_view_settings(self, cfg) -> None:
        """Adopt a reloaded config without rebuilding the panel."""
        if cfg != self.cfg:
            self._suggester_generation += 1
            self._series_sources.clear()
        self.cfg = cfg
        self.kymo_view.set_sign_mode(cfg.ui.kymo_sign)
        if self.metrics_window is not None:
            self.metrics_window.set_config(cfg)

    def _update_kymograph(self, boxes, meta=None) -> None:
        """Recompute the kymograph for the clip on screen, unless a plot covers it."""
        if not self._kymograph_wanted() or self.series_column:
            return
        from ..measure.kymograph import chain_from_edges, kymograph_from_boxes

        # The skeleton's chain order sets the sign of the chart; node 0 is the Head, not flagellum.
        order = chain_from_edges(self.cfg.n_keypoints, self.cfg.keypoints.edge_idx)
        order = [i for i in order if i != 0]
        try:
            kymo = kymograph_from_boxes(
                boxes, self.cfg.n_keypoints, int(self._clip.shape[0]),
                min_conf=0.0, n_samples=128, order=order,
                smooth_px=KYMO_SMOOTH_PX, cutoff_px=self._kymo_cutoff_px(meta),
            )
        except Exception as exc:                 # never take the clip down
            print(f"[trackanno] kymograph failed: {exc}")
            self.kymo_view.set_kymograph(None)
            return
        self.kymo_view.set_kymograph(kymo)
        self.kymo_view.set_frame(0)

    def _scrub_to(self, frame: int) -> None:
        """Clicking the kymograph moves the clip to that frame."""
        viewer = self.viewer
        if hasattr(viewer, "pause"):
            viewer.pause()
        if hasattr(viewer, "seek"):
            viewer.seek(int(frame))

    def reload_suggester(self) -> str:
        """Load a newly trained model in place, keeping the current clip."""
        self._suggester_generation += 1
        if not self.cfg.suggest.enabled:
            self.suggester = None
            return "suggestions are switched off in the config"
        self._install_suggester(Suggester(self.cfg))
        return self.suggester.status_line()

    def _adopt_suggester(self, built, generation: int) -> None:
        """Swap in a retrained Suggester unless a reload happened since."""
        if generation != self._suggester_generation:
            return
        if self.suggester is None or not self.cfg.suggest.enabled:
            return
        self._install_suggester(built)

    def _install_suggester(self, suggester) -> None:
        """Make ``suggester`` current, refresh the clip on screen and the queue."""
        previous = self.suggester
        if previous is not None and hasattr(suggester, "model_epoch"):
            suggester.model_epoch = max(suggester.model_epoch,
                                        getattr(previous, "model_epoch", 0) + 1)
        self.suggester = suggester
        self._keep_restored = False
        if self.order:
            self._resuggest(self._clip_ids[self.order[self.position]])
            self._paint_suggestion()
        self.model_refreshed.emit()

    def _clear_current(self) -> None:
        if not self.order:
            return
        if self._selected is not None:
            self.delete_selected_shape()
            return
        meta = self.store.meta(self.order[self.position])
        self._suppress_advance = True
        self.categories.clear()
        self.uncertain_box.setChecked(False)
        self.notes.clear()
        self._set_marks(())
        self._set_shapes(())
        self._suppress_advance = False
        self._current_values = self.categories.values()
        try:
            self.annotations.clear(str(meta["clip_id"]))
        except OSError as exc:
            self._pending_message = self._write_failed(exc)
        self._update_progress(self.order[self.position], meta, 0.0)

    # ---------------------------------------------------------- marked frames -- #
    def toggle_mark(self) -> None:
        """Mark the frame on screen, or unmark it; saved with the label on commit."""
        if not self.order:
            return
        frame = self._clip_start() + self.viewer.frame
        self._set_marks(self._marks ^ {frame})

    def _clip_start(self) -> int:
        return int(self.store.meta(self.order[self.position])["f_start"])

    def _set_marks(self, frames) -> None:
        """The marked movie frames; the viewer and the side panel show those in the clip."""
        self._marks = {int(f) for f in frames}
        start = self._clip_start() if self.order else 0
        n = int(self._clip.shape[0]) if getattr(self, "_clip", None) is not None else 0
        inside = sorted(f - start for f in self._marks if 0 <= f - start < n)
        self.viewer.set_marks(inside)
        keys = " / ".join(self.cfg.keys.get("mark_frame", [])) or "unbound"
        if not self._marks:
            self.marks_label.setText(f"no frames marked ({keys} marks this one)")
            return
        t = tokens()
        link = "text-decoration: none; color: {}"
        shown = " &nbsp; ".join(
            f'<a href="seek:{start + f}" style="{link.format(t["text"])}">{f + 1}</a>&nbsp;'
            f'<a href="drop:{start + f}" style="{link.format(t["muted"])}">×</a>'
            for f in inside)
        outside = len(self._marks) - len(inside)
        more = f", and {outside} outside this clip" if outside else ""
        self.marks_label.setText(f"marked frames ({keys}): &nbsp;{shown or '-'}{more}")

    def _on_mark_link(self, href: str) -> None:
        """A frame number goes to that frame; its × unmarks it."""
        action, _, value = href.partition(":")
        frame = int(value)
        if action == "seek":
            self.viewer.pause()
            self.viewer.seek(frame - self._clip_start())
        elif action == "drop":
            self._set_marks(self._marks - {frame})

    # --------------------------------------------------------------- shapes -- #
    def cycle_tool(self) -> None:
        """Pick the next drawing tool, then none; shows the tools if they are hidden."""
        if not self.cfg.shapes:
            return
        if not self.show_shapes:
            self.shapes_box.setChecked(True)
            self._pick_tool(0)
            return
        following = self._tool_index + 1
        self._pick_tool(following if following < len(self.cfg.shapes) else -1)

    def _pick_tool(self, index: int) -> None:
        """Draw with tool ``index`` of ``cfg.shapes``; -1 stops drawing."""
        self._tool_index = index if 0 <= index < len(self.cfg.shapes) else -1
        if self.shape_tools is not None:
            self.shape_tools.set_active(self._tool_index)
        if self._tool_index < 0:
            self.viewer.canvas.set_tool(None)
            return
        tool = self.cfg.shapes[self._tool_index]
        settings = self._tool_settings[tool.name]
        self.viewer.canvas.set_tool(tool.kind, tool.color, settings["smoothing"],
                                    settings["arrow"])
        self._status(f"drawing {tool.name}: {HOW_TO_DRAW[tool.kind]}; right click stops", 4000)

    def _on_tool_setting(self, index: int, name: str, value) -> None:
        """A setting changed in a tool's popup: used at once and kept for this user."""
        tool = self.cfg.shapes[index]
        self._tool_settings[tool.name][name] = value
        save_tool_setting(tool.name, name, value)
        if index == self._tool_index:
            self._pick_tool(index)
        if name == "arrow":
            self._set_shapes(self._shapes, selected=self._selected)
        self._status(f"{tool.name}: {describe(tool.kind, self._tool_settings[tool.name])}", 3000)

    def _on_shape_drawn(self, t: int, xy) -> None:
        """Keep a shape drawn on clip frame ``t`` in movie frames and pixels."""
        if self._tool_index < 0 or not self.order or self._origins is None:
            return
        tool = self.cfg.shapes[self._tool_index]
        shape = {"frame": self._clip_start() + int(t), "tool": tool.name, "kind": tool.kind,
                 "xy": to_movie(xy, self._origins[t], self._scale)}
        self._set_shapes([*self._shapes, shape], selected=len(self._shapes))

    def _select_shape(self, index: int) -> None:
        """Select shape ``index`` of the clip, or none for -1."""
        self._set_shapes(self._shapes, selected=index if 0 <= index < len(self._shapes) else None)
        if self._selected is not None:
            shape = self._shapes[self._selected]
            keys = " / ".join(self.cfg.keys.get("delete_shape", [])) or "Backspace"
            self._status(f"{shape['tool']} on frame {shape['frame'] - self._clip_start() + 1} "
                         f"selected: {keys} deletes it", 4000)

    def delete_selected_shape(self) -> None:
        if self._selected is None:
            return
        gone = self._selected
        self._set_shapes(s for i, s in enumerate(self._shapes) if i != gone)

    def _on_frame_for_selection(self, t: int) -> None:
        """Leaving the selected shape's frame drops the selection."""
        if self._selected is not None and self.order:
            if self._shapes[self._selected]["frame"] - self._clip_start() != t:
                self._set_shapes(self._shapes)

    def _set_shapes(self, shapes, selected: int | None = None) -> None:
        """The clip's shapes, and the one selected; the viewer draws those in the clip, the
        side panel lists them."""
        self._shapes = [dict(s) for s in shapes]
        self._selected = selected if self.show_shapes else None
        start = self._clip_start() if self.order else 0
        n = int(self._clip.shape[0]) if self._clip is not None else 0
        colours = {tool.name: tool.color for tool in self.cfg.shapes}
        on_screen: dict[int, list] = {}
        for index, shape in enumerate(self._shapes):
            t = shape["frame"] - start
            if 0 <= t < n:
                arrow = self._tool_settings.get(shape["tool"], {}).get("arrow", False)
                on_screen.setdefault(t, []).append((
                    shape["kind"], colours.get(shape["tool"], UNKNOWN_TOOL_COLOUR),
                    to_cache(shape["xy"], self._origins[t], self._scale),
                    shape["kind"] == "line" and arrow, index))
        self.viewer.set_shapes(on_screen, self.show_shapes, self._selected)
        self._list_shapes(start, n)

    def _list_shapes(self, start: int, n: int) -> None:
        if not self.show_shapes:
            count = len(self._shapes)
            self.shapes_label.setText(f"{count} shape{'s' * (count != 1)} drawn, hidden")
            self.shapes_label.setVisible(bool(count))
            return
        self.shapes_label.setVisible(True)
        keys = " / ".join(self.cfg.keys.get("draw", [])) or "unbound"
        if not self._shapes:
            self.shapes_label.setText(f"no shapes drawn ({keys} picks a tool)")
            return
        t = tokens()
        link = "text-decoration: none; color: {}"

        def entry(i: int, shape: dict) -> str:
            text = f'{shape["frame"] - start + 1} {html.escape(shape["tool"])}'
            if i == self._selected:
                text = f"<b>{text}</b>"
            return (f'<a href="pick:{i}" style="{link.format(t["text"])}">{text}</a>&nbsp;'
                    f'<a href="drop:{i}" style="{link.format(t["muted"])}">×</a>')

        shown = " &nbsp; ".join(entry(i, shape) for i, shape in enumerate(self._shapes)
                                if 0 <= shape["frame"] - start < n)
        outside = sum(1 for shape in self._shapes if not 0 <= shape["frame"] - start < n)
        more = f", and {outside} outside this clip" if outside else ""
        self.shapes_label.setText(f"shapes ({keys}): &nbsp;{shown or '-'}{more}")

    def _on_shape_link(self, href: str) -> None:
        """A shape goes to its frame and selects it; its × deletes it."""
        action, _, value = href.partition(":")
        index = int(value)
        if action == "pick":
            self.viewer.pause()
            self.viewer.seek(self._shapes[index]["frame"] - self._clip_start())
            self._select_shape(index)
        elif action == "drop":
            self._set_shapes(s for i, s in enumerate(self._shapes) if i != index)

    def _on_shapes_toggled(self, state) -> None:
        self.show_shapes = bool(self.shapes_box.isChecked())
        save_view(show_shapes=self.show_shapes)
        if self.shape_tools is not None:
            self.shape_tools.setVisible(self.show_shapes)
        if not self.show_shapes:
            self._pick_tool(-1)
        self._set_shapes(self._shapes)

    def _write_failed(self, exc: OSError) -> str:
        """A one-line write error with a likely cause."""
        hint = ""
        if getattr(exc, "errno", None) in (13, 30) or "Permission" in type(exc).__name__:
            hint = " (is it open in Excel, or is the folder read-only?)"
        return f"could not write {self.annotations.path.name}: {exc}{hint}"

    def _undo(self) -> None:
        """Undo the last commit; in review, first revert an uncommitted pick."""
        if self.reviewing and self.order:
            clip_id = self._clip_ids[self.order[self.position]]
            existing = self.annotations.get(clip_id)
            if not self._on_screen_matches(existing):
                self._suppress_advance = True
                self.categories.set_values(existing)
                self._paint_suggestion()
                self.uncertain_box.setChecked(bool(existing and existing.get("uncertain") == "1"))
                self.notes.setText((existing or {}).get("notes", ""))
                self._set_marks(decode_marks((existing or {}).get(MARKS_COLUMN)))
                self._set_shapes(self.annotations.shapes_of(clip_id))
                self._suppress_advance = False
                self._current_values = self.categories.values()
                self._paint_review_note(clip_id, existing)
                self._status("reverted the change on screen", 3000)
                return
        try:
            clip_id = self.annotations.undo()
        except OSError as exc:
            self._status(self._write_failed(exc), 10000)
            return
        if clip_id is None:
            self._status("nothing to undo", 2000)
            return
        index = self.store.index_of(clip_id)
        if index is not None and index in self.order:
            self.position = self.order.index(index)
        self._load()
        self._status("undid the last label", 3000)

    # ----------------------------------------------------------- navigation -- #
    def next_clip(self) -> None:
        self._commit()
        if self.position + 1 >= len(self.order):
            if self._commit_refused:
                # Do not reload: it would wipe the kept input.
                self._status(self._pending_message or "not saved", 6000)
                self._pending_message = None
                return
            self._status("last clip in the current filter", 3000)
            self._load()
            return
        self.position += 1
        self._load()

    def previous_clip(self) -> None:
        self._commit()
        if self.position == 0:
            return
        self.position -= 1
        self._load()

    def _on_next_gap(self) -> None:
        """Tab: next unlabelled clip, or next disagreement in review mode."""
        if self.reviewing:
            self.next_disagreement()
        else:
            self.next_unannotated()

    def next_disagreement(self) -> None:
        """Jump to the next labelled clip the fold prediction disagrees with."""
        self._commit()
        if not self._answers:
            self._status(
                self._agreement_problem
                or "no held-out predictions yet: train the model on the Model page",
                6000)
            return
        for pos in range(self.position + 1, len(self.order)):
            if self._disagreement(self._clip_ids[self.order[pos]]):
                self.position = pos
                self._load()
                return
        self._status(
            "no disagreements after this clip", 4000)

    def next_unannotated(self) -> None:
        """Go to the next unannotated clip; after the last, back to the first."""
        self._commit()
        done = self.annotations.done_ids
        count = len(self.order)
        for step in range(1, count):
            pos = (self.position + step) % count
            if self._clip_ids[self.order[pos]] not in done:
                if pos < self.position and self._pending_message is None:
                    self._pending_message = (
                        "no unannotated clips after this one: back to the first")
                self.position = pos
                self._load()
                return
        self._status("no other unannotated clip in the current filter", 3000)

    # -------------------------------------------------------------- toggles -- #
    def _on_overlay_toggled(self, state) -> None:
        self.show_overlay = bool(self.overlay_box.isChecked())
        save_view(show_overlay=self.show_overlay)
        self._refresh_view()

    def _on_context_toggled(self, state) -> None:
        self.show_context = bool(self.context_box.isChecked())
        save_view(show_context_tracks=self.show_context)
        self._refresh_view()

    def _on_skeleton_toggled(self, state) -> None:
        self.show_skeleton = bool(self.skeleton_box.isChecked())
        save_view(show_skeleton=self.show_skeleton)
        self._refresh_view()

    def _on_contrast_toggled(self, state) -> None:
        self.show_contrast = bool(self.contrast_box.isChecked())
        save_view(show_contrast=self.show_contrast)
        self.contrast.setVisible(self.show_contrast)

    def _on_kymograph_toggled(self, state) -> None:
        self.show_kymograph = bool(self.kymo_box.isChecked())
        save_view(show_kymograph=self.show_kymograph)
        self._place_series()
        self._refresh_kymograph()

    def _on_movie_toggled(self, state) -> None:
        self.show_movie = bool(self.movie_box.isChecked())
        save_view(show_movie=self.show_movie)
        self.metadata.set_movie_shown(self.show_movie)
        if self.metrics_window is not None:
            self.metrics_window.set_movie_shown(self.show_movie)

    def _refresh_kymograph(self) -> None:
        """Build the kymograph for the clip on screen if it is wanted."""
        if self._kymograph_wanted() and self._clip is not None and self.order:
            self._update_kymograph(self._boxes, self.store.meta(self.order[self.position]))
            self.kymo_view.set_frame(self.viewer.frame)

    def _on_metrics_toggled(self, state) -> None:
        if not self.metrics_box.isChecked():
            if self.metrics_window is not None:
                self.metrics_window.hide()
            return
        if self.metrics_window is None:
            from .metrics import MetricsWindow

            self.metrics_window = MetricsWindow(self.cfg, self)
            self.metrics_window.closed.connect(lambda: self.metrics_box.setChecked(False))
            self.metrics_window.series_picked.connect(self.pick_series)
            self.metrics_window.set_movie_shown(self.show_movie)
            self.metrics_window.conditions.changed.connect(self._on_conditions_changed)
        self._sync_metrics()
        self.metrics_window.open()

    def _on_follow_changed(self, index: int) -> None:
        self.follow = self.follow_combo.currentData() or "centred"
        save_view(follow=self.follow)
        self._refresh_view()
        self._status(FOLLOW_LABELS[self.follow], 6000)

    def cycle_follow(self) -> None:
        nxt = (FOLLOW_MODES.index(self.follow) + 1) % len(FOLLOW_MODES)
        self.follow_combo.setCurrentIndex(nxt)

    def set_zoom(self, zoom: float) -> None:
        self.zoom = float(min(max(zoom, ZOOM_STEPS[0]), ZOOM_STEPS[-1]))
        save_view(view_zoom=self.zoom)
        self._sync_zoom_label()
        self._refresh_view()

    def step_zoom(self, direction: int) -> None:
        steps = list(ZOOM_STEPS)
        current = min(range(len(steps)), key=lambda i: abs(steps[i] - self.zoom))
        self.set_zoom(steps[min(max(current + direction, 0), len(steps) - 1)])

    def _sync_zoom_label(self) -> None:
        self.zoom_label.setText(f"{self.zoom:.2f}x".replace(".00x", ".0x"))

    def _on_contrast_changed(self) -> None:
        self.viewer.set_display(self.contrast.mapper())
        self._contrast_timer.start()

    def _save_contrast(self) -> None:
        current = (self.contrast.mode, round(self.contrast.gamma, 3))
        if current != self._saved_contrast:
            save_view(contrast=current[0], gamma=current[1])
            self._saved_contrast = current

    # ------------------------------ the metrics window and the plot under the clip -- #
    def _sync_metrics(self) -> None:
        if self.metrics_window is None or not self.metrics_box.isChecked() or not self.order:
            return
        self.metrics_window.set_clip(self._clip_ids[self.order[self.position]])

    def pick_series(self, column: str) -> None:
        """Plot ``column`` per frame in place of the kymograph; "" goes back."""
        self.series_column = column
        if self.metrics_window is not None:
            self.metrics_window.set_picked(column)
        self._place_series()
        if column:
            self._update_series()
        else:
            self._refresh_kymograph()               # not built while the plot covered it

    def _place_series(self) -> None:
        """Show the picked plot, or the kymograph when it is wanted."""
        shown = bool(self.series_column)
        self.under_clip.setCurrentWidget(self.series_view if shown else self.kymo_view)
        self.under_clip.setVisible(shown or self._kymograph_wanted())
        sizes = self.kymo_splitter.sizes()
        if self.under_clip.isVisibleTo(self) and sizes[1] == 0:
            self.kymo_splitter.setSizes([max(100, sum(sizes) - 210), 210])
        self.series_view.set_back_text(
            "back to kymograph" if self._kymograph_wanted() else "close")

    def _series_source(self, movie_id: str):
        """The movie's per-frame series, from its tracks.parquet; the last movie's is kept."""
        source = self._series_sources.get(movie_id)
        if source is None:
            import pandas as pd

            from ..annotate.clips import TRACKS_FILE
            from ..measure.clipseries import ClipSeries

            path = self.cfg.movie_dir(movie_id) / TRACKS_FILE
            if not path.exists():
                raise ValueError(f"no {TRACKS_FILE} for this movie")
            movie = self.store.header(movie_id).get("movie", {})
            source = ClipSeries(self.cfg, pd.read_parquet(path), float(movie["fps"]),
                                pixel_size_um(self.cfg, movie))
            self._series_sources = {movie_id: source}
        return source

    def _update_series(self) -> None:
        """Compute the picked column's plot for the clip on screen."""
        column = self.series_column
        if not column or not self.order:
            return
        from ..measure.clipseries import SPECTROGRAM_COLUMNS, same_scale

        meta = self.store.meta(self.order[self.position])
        track, f_start, f_end = int(meta["track_id"]), int(meta["f_start"]), int(meta["f_end"])
        value = math.nan
        if self.metrics_window is not None and same_scale(column):
            value = self.metrics_window.value(column)
        try:
            source = self._series_source(str(meta["movie_id"]))
            power = None
            if column in SPECTROGRAM_COLUMNS:
                power = source.power(track, f_start, f_end)
                curve = source.curve("inst_freq_hz", track, f_start, f_end)
            else:
                curve = source.curve(column, track, f_start, f_end)
        except Exception as exc:                     # noqa: BLE001
            self._status(f"no curve for {column}: {exc}", 10000)
            self.series_view.set_plot(column, message=str(exc))
            return
        self.series_view.set_plot(column, curve=curve, power=power, clip_value=value)
        self.series_view.set_frame(self.viewer.frame)

    # ------------------------------------- the feature conditions on the queue -- #
    def _conditions(self) -> list:
        """The metrics window's conditions on the feature table."""
        return [] if self.metrics_window is None else self.metrics_window.conditions.conditions

    def _condition_ids(self) -> set[str] | None:
        """The clips that meet every condition, or None without conditions."""
        return None if self.metrics_window is None else self.metrics_window.queue_ids()

    def _sync_conditions(self, n: int) -> None:
        """Show the conditions in the top bar, and how many clips meet them."""
        labels = [c.label for c in self._conditions()]
        self.conditions_button.setVisible(bool(labels))
        if not labels:
            return
        self.conditions_button.setText(
            f"where {labels[0]}" if len(labels) == 1 else f"where {len(labels)} conditions")
        self.conditions_button.setToolTip("\n".join([
            "Only clips with", *labels, "",
            f"{n} of {self._before_conditions} clips. Click to edit them."]))
        self.metrics_window.conditions.set_count(n, self._before_conditions)

    def _show_conditions(self) -> None:
        if self.metrics_box.isChecked() and self.metrics_window is not None:
            self.metrics_window.open()
        else:
            self.metrics_box.setChecked(True)

    def _on_conditions_changed(self) -> None:
        self._apply_filters()
        if not self._conditions():
            message = "feature conditions cleared"
        elif len(self.order) == 1:
            message = "1 clip meets the feature conditions"
        elif self.order:
            message = f"{len(self.order)} clips meet the feature conditions"
        else:
            message = self._empty_reason()
        self._status(message, 6000)

    def hideEvent(self, event):  # noqa: N802 (Qt naming)
        if self.metrics_window is not None and not event.spontaneous():
            self.metrics_window.hide()
        super().hideEvent(event)

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        super().showEvent(event)
        if self.metrics_window is not None and self.metrics_box.isChecked() \
                and not self.metrics_window.isVisible():
            self.metrics_window.open()

    # ---------------------------------------------------------------- notes -- #
    def eventFilter(self, obj, event):  # noqa: N802 (Qt naming)
        if obj is self.notes and event.type() == QEvent.KeyPress:
            if event.key() == Qt.Key_Escape:
                self._leave_notes()
                return True
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                # Return is also "next clip" and would pre-empt returnPressed.
                self._leave_notes()
                return True
        return super().eventFilter(obj, event)

    def _focus_notes(self) -> None:
        self.notes.setFocus(Qt.ShortcutFocusReason)
        self.notes.selectAll()
        self._status("typing notes: Esc or Enter to return to shortcuts", 4000)

    def _leave_notes(self) -> None:
        self.notes.clearFocus()
        self.setFocus(Qt.OtherFocusReason)
        self._status("shortcuts active", 1500)

    def _show_help(self) -> None:
        lines = ["<b>Navigation</b><table>"]
        for action, binds in self.cfg.keys.items():
            lines.append(
                f"<tr><td><code>{' / '.join(binds)}</code></td><td>&nbsp;{action}</td></tr>"
            )
        lines.append("</table><br><b>Categories</b><table>")
        for group in self.cfg.categories:
            for option in group.options:
                lines.append(
                    f"<tr><td><code>{option.key}</code></td>"
                    f"<td>&nbsp;{group.name}: {option.name}</td></tr>"
                )
        lines.append("</table>")
        if self.cfg.shapes:
            lines.append("<br><b>Shapes</b> (right click stops drawing)<table>")
            for tool in self.cfg.shapes:
                lines.append(
                    f"<tr><td>{html.escape(tool.name)}</td>"
                    f"<td>&nbsp;{tool.kind}: {HOW_TO_DRAW[tool.kind]}</td></tr>"
                )
            lines.append("</table>")

        lines.append(
            "<br><b>Modes</b><br>"
            "<i>annotate</i> walks unlabelled clips. <i>review labelled</i> walks "
            "labelled ones, oldest first; a pick rewrites the label and Tab jumps "
            "to the next disagreement."
        )

        # Explained here, not on the clip, so audit clips stay unmarked.
        share = self.cfg.suggest.audit_fraction
        if self.cfg.suggest.enabled and share > 0:
            lines.append(
                "<br><b>Why some clips show no suggestion</b><br>"
                f"About {share:.0%} of clips are an audit holdout: never trained on "
                "and never suggested, so agreement on them is unbiased. Set "
                "<i>suggest.audit_fraction</i> to 0 to turn this off."
            )
        QMessageBox.information(self, "Shortcuts", "".join(lines))

    # ---------------------------------------------------------------- close -- #
    def shutdown(self) -> None:
        # A model or scoring that arrives later must not move the saved resume point.
        self._shut_down = True
        # Release the prefetch thread and cache even if the commit fails.
        try:
            self._commit()
        except Exception as exc:
            print(f"[trackanno] could not save the last clip: {exc}")
        finally:
            if not self.prefetcher.stop():
                print("[trackanno] prefetch thread did not stop in time")
        self._contrast_timer.stop()
        self._save_contrast()
        if not self._state_writer.flush(STATE_FLUSH_S):
            print("[trackanno] the resume point could not be saved in time")
        if self.metrics_window is not None:
            self.metrics_window.hide()
        # Drop views on the cache's memory map so Windows can rewrite it.
        self._blank_clip()

    def _blank_clip(self) -> None:
        """Show no clip and hold no view on the cache."""
        self._clip = self._boxes = None
        self.viewer.clear()
        self.contrast.clear()
