"""Step 4: the annotation panel inside the hub."""

from __future__ import annotations


from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QLabel, QStackedWidget, QVBoxLayout,
)

from ...annotate.clips import ClipStore
from ...annotate.store import AnnotationStore
from ...learn.suggest import Suggester
from ..app import AnnotationWidget
from .base import Page

OPEN_JOB = "open-annotate"


def _open(cfg, reporter):
    """What the panel is built from, read off the UI thread; stops between steps when cancelled."""
    store = ClipStore(cfg.paths.work_dir)
    reporter.raise_if_cancelled()
    annotations = AnnotationStore(cfg.paths.csv, cfg)
    reporter.raise_if_cancelled()
    suggester = Suggester(cfg) if cfg.suggest.enabled else None
    if cfg.is_pose and cfg.n_keypoints >= 2:
        reporter.raise_if_cancelled()
        # The first kymograph's imports; one thread at a time imports scipy.
        import scipy.interpolate  # noqa: F401

        from ...measure import instantaneous  # noqa: F401
    return store, annotations, suggester


class AnnotatePage(Page):
    def __init__(self, hub, parent=None):
        super().__init__(hub, parent)
        self.panel: AnnotationWidget | None = None
        self._store = None
        self._annotations = None
        # The fingerprint of the panel, built or being opened.
        self._built_from = None

        self.placeholder = QLabel("")
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setProperty("role", "muted")

        self.stack = QStackedWidget()
        self.stack.addWidget(self.placeholder)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

    def blocker(self) -> str:
        if self.cfg is None or self.hub.status is None:
            return "no project open"
        if self.hub.cache_job_running:
            return "detection is rewriting the clips; this page reopens when it finishes"
        if not self.hub.status.work_known:
            return "the work folder is slow to answer; still counting the clips"
        if self.hub.status.n_clips == 0:
            return "no clips yet: run Detect & crop first"
        return ""

    def _fingerprint(self):
        """The settings the panel is built from; it is rebuilt only when they change."""
        if self.cfg is None:
            return None
        ui = self.cfg.ui
        return (
            str(self.cfg.paths.work_dir), str(self.cfg.paths.csv),
            self.hub.status.n_clips if self.hub.status else 0,
            tuple((g.name, g.type, g.required,
                   tuple((o.name, o.key, o.color) for o in g.options))
                  for g in self.cfg.categories),
            tuple(sorted((k, tuple(v)) for k, v in self.cfg.keys.items())),
            tuple(self.cfg.keypoints.nodes), tuple(self.cfg.keypoints.edges),
            ui.shuffle, ui.annotator, ui.auto_advance, ui.fps,
            self.cfg.clips.frames, self.cfg.detection.task,
            self.cfg.suggest.enabled,
        )

    def on_project(self) -> None:
        # View settings are not in the fingerprint, so apply them directly.
        if self.panel is not None and self.cfg is not None:
            self.panel.apply_view_settings(self.cfg)

        fingerprint = self._fingerprint()
        if (self.panel is not None or self.bg_running(OPEN_JOB)) \
                and fingerprint == self._built_from:
            return  # nothing this panel depends on changed
        self._teardown()
        self._built_from = None
        blocker = self.blocker()
        if blocker:
            self.placeholder.setText(blocker)
            self.stack.setCurrentWidget(self.placeholder)
            return
        self.placeholder.setText("loading the clip cache...")
        self.stack.setCurrentWidget(self.placeholder)

    def refresh_gate(self) -> None:
        # A cache job started: release the panel.
        if self.hub.cache_job_running and (self.panel is not None or self.bg_running(OPEN_JOB)):
            self._teardown()
            self._built_from = None
            self.placeholder.setText(self.blocker())
            self.stack.setCurrentWidget(self.placeholder)

    def ensure_loaded(self) -> None:
        """Open the panel on first visit: files are read off the UI thread, then it is built."""
        if self.panel is not None or self.blocker():
            if self.blocker():
                self.placeholder.setText(self.blocker())
                self.stack.setCurrentWidget(self.placeholder)
            return
        if self.bg_running(OPEN_JOB):
            return
        self.placeholder.setText("loading the clip cache...")
        self.stack.setCurrentWidget(self.placeholder)
        cfg, self._built_from = self.cfg, self._fingerprint()
        self.run_bg(OPEN_JOB, lambda reporter: _open(cfg, reporter), done=self._build,
                    failed=self._open_failed)

    def _open_failed(self, message: str) -> None:
        self.placeholder.setText(f"could not open the clip cache:\n{message}")
        self.stack.setCurrentWidget(self.placeholder)

    def _build(self, opened) -> None:
        """Build the panel on the UI thread from what the open job read."""
        if self.panel is not None or self.blocker() or self._fingerprint() != self._built_from:
            if self.hub.stack.currentWidget() is self:
                self.ensure_loaded()
            return
        store, annotations, suggester = opened
        try:
            panel = AnnotationWidget(self.cfg, store, annotations, suggester)
        except Exception as exc:
            store.close()
            self._open_failed(str(exc))
            return
        self._store, self._annotations, self.panel = store, annotations, panel
        self.panel.status_message.connect(self.status_message)
        # Not refresh_status, which would rebuild this panel; the project total comes from the store.
        self.panel.counts_changed.connect(
            lambda done, total: self.hub.note_progress(len(self._annotations))
        )
        self.stack.addWidget(self.panel)
        self.stack.setCurrentWidget(self.panel)
        self.panel.setFocus()

    def _teardown(self) -> None:
        self._jobs.cancel(OPEN_JOB)
        if self.panel is not None:
            self.panel.shutdown()
            self.stack.removeWidget(self.panel)
            self.panel.deleteLater()
            self.panel = None
        if self._store is not None:
            self._store.close()
        self._store = None
        self._annotations = None

    def shutdown(self) -> None:
        self._teardown()
