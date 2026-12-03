"""The per-frame values behind a clip's feature columns, for the plot under the clip."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from . import instantaneous as inst
from . import trackseries as ts
from .clipfeatures import IMMOTILE_PX_PER_SEC, available_groups, group_of

__all__ = ["Curve", "ClipSeries", "SPECTROGRAM_COLUMNS", "series_source", "same_scale",
           "has_series", "series_columns"]

# What each per-frame series is, and its unit.
ABOUT: dict[str, tuple[str, str]] = {
    "area": ("box area", "px²"),
    "aspect": ("box width over height", ""),
    "speed": ("box centre speed over 0.1 s", "px/s"),
    "immotile": (f"box centre below {IMMOTILE_PX_PER_SEC:g} px/s", ""),
    "present": ("detected", ""),
    "conf": ("detection confidence", ""),
    "kpt_conf": ("keypoint confidence", ""),
    "shape_extent": ("largest distance between keypoints", "px"),
    "shape_pc1": ("keypoint spread along the major axis", "px"),
    "shape_pc2": ("keypoint spread along the minor axis", "px"),
    "shape_elong": ("major over minor keypoint spread", ""),
    "body_len": ("Head to Base distance", "px"),
    "flagellum_len": ("flagellum length, Base to Tip", "px"),
    "flagellum_complete": ("whole flagellum tracked", ""),
    "body_speed": ("Head-Base midpoint speed over 0.1 s", "px/s"),
    "body_immotile": (f"Head-Base midpoint below {IMMOTILE_PX_PER_SEC:g} px/s", ""),
    "body_rotation": ("absolute rate of the Head-Base axis, a cubic over 0.2 s", "rad/s"),
    "turn": ("absolute change of the box centre's heading over 0.1 s", "rad/s"),
    "body_turn": ("absolute change of the Head-Base midpoint's heading over 0.1 s", "rad/s"),
    "tip_ang": ("Base-to-Tip direction against the body, unwrapped", "rad"),
    "inst_freq_hz": ("beat frequency per frame", "Hz"),
    "inst_excess": ("ridge power over the median power across frequencies", ""),
    "inst_amp_mean": ("amplitude along s, mean", "rad"),
    "inst_amp_asym": ("amplitude along s, Legendre 1", "rad"),
    "inst_amp_para": ("amplitude along s, Legendre 2", "rad"),
    "inst_phase_asym": ("phase along s, Legendre 1", "rad"),
    "inst_phase_para": ("phase along s, Legendre 2", "rad"),
    "inst_phase_slope": ("slope of the phase along s", "rad/px"),
    "inst_wavelength_px": ("wavelength", "px"),
    "inst_direction": ("wave direction, +1 base to tip", ""),
    "inst_angle_mean": ("mean tangent angle along 0.9 L", "rad"),
    "inst_curvature_mean": ("mean absolute change of the angle along s", "rad/px"),
}

# Clip columns drawn over the wavelet power.
SPECTROGRAM_COLUMNS = ("inst_freq_hz", "inst_freq_sd_hz")

_SAME_SCALE = ("mean", "median", "p90", "max")
# Clip column -> (its per-frame series, whether the clip value is on the curve's scale).
_SOURCES: dict[str, tuple[str, bool]] = {
    **{ts._FEATURE_NAMES.get((col, name), col + ts._REDUCERS[name][0]): (col, name in _SAME_SCALE)
       for col, reducers in ts.SERIES_SPEC.items() for name in reducers},
    "body_rotation_speed": ("body_rotation", True),
    **{f"{p}turn_{k}": (f"{p}turn", k != "std")
       for p in ("", "body_") for k in ("abs_mean", "abs_p90", "std")},
    "tip_angle_std": ("tip_ang", False),
    **{c: (c, True) for c in inst.SERIES_COLUMNS},
    "inst_freq_sd_hz": ("inst_freq_hz", False),
    "inst_angle_sd": ("inst_angle_mean", False),
    "inst_confident_frac": ("inst_excess", False),
    "inst_uncertain": ("inst_excess", False),
}
# Series plotted as absolute values: their clip columns summarise the absolute rate.
_ABSOLUTE = ("body_rotation", "turn", "body_turn")


def series_source(column: str) -> str | None:
    """The per-frame series a clip column summarises (a key of :data:`ABOUT`), or None."""
    found = _SOURCES.get(column)
    return None if found is None else found[0]


def same_scale(column: str) -> bool:
    """True when the clip value is a mean, median, p90 or max of its series."""
    found = _SOURCES.get(column)
    return bool(found and found[1])


def has_series(cfg: Config, column: str) -> bool:
    """True when ``column`` has a per-frame series this project can compute."""
    return series_source(column) is not None and not available_groups(cfg).get(group_of(column))


def series_columns(cfg: Config) -> list[str]:
    """Every clip column this project can plot per frame."""
    return [c for c in _SOURCES if has_series(cfg, c)]


@dataclass(frozen=True)
class Curve:
    """A clip column's series over the clip's frames; ``used`` marks the frames its value reads."""

    column: str
    source: str
    frames: np.ndarray
    values: np.ndarray
    used: np.ndarray

    @property
    def about(self) -> str:
        return ABOUT[self.source][0]

    @property
    def unit(self) -> str:
        return ABOUT[self.source][1]


class ClipSeries:
    """The per-frame series of one movie's tracks, computed as the feature build does.

    Results are kept for the last track asked for.
    """

    def __init__(self, cfg: Config, tracks: pd.DataFrame, fps: float,
                 um_per_px: float | None = None):
        self.cfg = cfg
        self.fps = float(fps)
        self.um_per_px = um_per_px if cfg.centerline.enabled else None
        self._tracks = {int(t): rows.sort_values("frame")
                        for t, rows in tracks.groupby("track_id", sort=False)}
        self._track: int | None = None
        self._cache: dict = {}

    def _rows(self, track_id: int) -> pd.DataFrame:
        rows = self._tracks.get(int(track_id))
        if rows is None:
            raise ValueError(f"track {track_id} is not in tracks.parquet")
        if int(track_id) != self._track:
            self._track, self._cache = int(track_id), {}
        return rows

    def _nodes(self, track_id: int) -> pd.DataFrame:
        """The track's rows, checked for what the beat needs."""
        rows = self._rows(track_id)
        n = self.cfg.n_keypoints
        if not self.cfg.is_pose or f"kp_x_{n - 1}" not in rows.columns:
            raise ValueError("no keypoints in tracks.parquet")
        if self.cfg.centerline.enabled and not self.um_per_px:
            raise ValueError("a centerline project needs the pixel size: set tiff.pixel_size_um or "
                             "nd2.pixel_size_um")
        return rows

    def _beats(self, track_id: int) -> pd.DataFrame:
        rows = self._nodes(track_id)
        if "beats" not in self._cache:
            self._cache["beats"] = inst.track_beat_series(
                rows, self.cfg.n_keypoints, self.fps, um_per_px=self.um_per_px)
        return self._cache["beats"]

    def _series(self, track_id: int, f_start: int, f_end: int) -> pd.DataFrame:
        rows = self._rows(track_id)
        frames = rows["frame"].to_numpy(dtype=int)
        lo, hi = min(int(frames.min()), f_start), max(int(frames.max()) + 1, f_end)
        key = ("series", lo, hi)
        if key not in self._cache:
            self._cache[key] = ts.build_series(rows, self.cfg, self.fps, lo, hi - lo,
                                               um_per_px=self.um_per_px)
        return self._cache[key]

    def curve(self, column: str, track_id: int, f_start: int, f_end: int) -> Curve | None:
        """``column``'s series over frames [f_start, f_end) of a track, or None if it has none."""
        source = series_source(column)
        if source is None:
            return None
        f_start, f_end = int(f_start), int(f_end)
        frames = np.arange(f_start, f_end)
        used = np.ones(frames.size, dtype=bool)
        if source.startswith("inst_"):
            beats = self._beats(track_id).reindex(frames)
            values = beats[source].to_numpy(dtype=float)
            # As window_values: frames inside the cone of influence, unless there are none.
            seen = np.isfinite(beats["inst_excess"].to_numpy(dtype=float))
            if source not in inst._SHAPE_COLUMNS and seen.any():
                used = seen
        else:
            series = self._series(track_id, f_start, f_end).loc[f_start:f_end - 1]
            if source in _ABSOLUTE:
                values = np.abs(series[source].to_numpy(dtype=float))
            elif source == "tip_ang":
                values = series["tip_ang"].to_numpy(dtype=float).copy()
                finite = np.isfinite(values)
                values[finite] = np.unwrap(values[finite])
            else:
                values = series[source].to_numpy(dtype=float)
        return Curve(column, source, frames, values, used)

    def value(self, column: str, track_id: int, f_start: int, f_end: int) -> float:
        """A trajectory, body or shape ``column`` over frames [f_start, f_end) of a track, as
        the feature build reduces it."""
        series = self._series(track_id, int(f_start), int(f_end))
        out = ts.aggregate_window(series, int(f_start), int(f_end), self.fps, self.cfg)
        return float(out[column])

    def power(self, track_id: int, f_start: int, f_end: int) -> inst.BeatPower:
        """The wavelet power of the whole track, over frames [f_start, f_end)."""
        rows = self._nodes(track_id)
        if "power" not in self._cache:
            self._cache["power"] = inst.track_beat_power(
                rows, self.cfg.n_keypoints, self.fps, um_per_px=self.um_per_px)
        return self._cache["power"].window(int(f_start), int(f_end))
