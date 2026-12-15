"""Per-user view toggles of the annotation window, kept in QSettings."""

from __future__ import annotations

from typing import Any

from ..config import VIEW_SETTINGS

__all__ = ["load_pins", "load_tool_settings", "load_view", "save_pins", "save_tool_setting",
           "save_view"]

VIEW_FILE = "view.ini"


def _store():
    from qtpy.QtCore import QSettings

    from ..project import _state_dir

    return QSettings(str(_state_dir() / VIEW_FILE), QSettings.IniFormat)


def _typed(raw, default):
    if isinstance(default, bool):
        return raw if isinstance(raw, bool) else str(raw).strip().lower() == "true"
    if isinstance(default, float):
        return float(raw)
    return str(raw)


def load_view() -> dict[str, Any]:
    """``{show_overlay, show_skeleton, show_context_tracks, follow, view_zoom, show_contrast,
    contrast, gamma, show_kymograph, show_movie}``."""
    store = _store()
    out = {}
    for dotted, default in VIEW_SETTINGS.items():
        key = dotted.split(".", 1)[1]
        try:
            out[key] = _typed(store.value(f"view/{key}", default), default)
        except (TypeError, ValueError):
            out[key] = default
    return out


def save_view(**values) -> None:
    """Remember the given toggles for this user."""
    store = _store()
    for key, value in values.items():
        store.setValue(f"view/{key}", value)
    store.sync()


def load_pins() -> list[str]:
    """The metrics window's pinned columns, top first."""
    raw = _store().value("metrics/pinned", "")
    if isinstance(raw, (list, tuple)):
        raw = ",".join(map(str, raw))
    return [c for c in str(raw or "").split(",") if c]


def load_tool_settings() -> dict[str, dict]:
    """Drawing tool settings set in the window, ``{tool name: {setting: value}}``."""
    import json

    try:
        raw = json.loads(str(_store().value("shapes/tools", "") or "{}"))
        return {str(k): dict(v) for k, v in raw.items()}
    except (TypeError, ValueError, AttributeError):
        return {}


def save_tool_setting(tool: str, name: str, value) -> None:
    """Remember one setting of a drawing tool for this user."""
    import json

    settings = load_tool_settings()
    settings.setdefault(tool, {})[name] = value
    store = _store()
    store.setValue("shapes/tools", json.dumps(settings, sort_keys=True))
    store.sync()


def save_pins(columns: list[str]) -> None:
    """Remember the pinned columns for this user."""
    store = _store()
    store.setValue("metrics/pinned", ",".join(columns))
    store.sync()
