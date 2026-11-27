"""The per-frame series behind a clip's feature columns, and the wavelet power behind the beat."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fixtures import make_project
from test_trackseries import synthetic_track
from test_wavespectra import FPS, travelling_wave
from trackanno.config import load_config
from trackanno.measure import instantaneous as inst
from trackanno.measure.clipfeatures import window_features
from trackanno.measure.clipseries import ClipSeries, has_series, same_scale, series_source
from trackanno.measure.trackseries import build_series

CLIP = (120, 170)
TRACK = 3                     # synthetic_track's id


@pytest.fixture(scope="module")
def cfg(root):
    return load_config(make_project(root / "pose", pose=True))


@pytest.fixture(scope="module")
def track():
    return synthetic_track(300, 8)


@pytest.fixture(scope="module")
def source(cfg, track):
    return ClipSeries(cfg, track, FPS)


@pytest.fixture(scope="module")
def features(cfg, track):
    return window_features(track, cfg, FPS, [CLIP])[0]


def _rows(px: np.ndarray, py: np.ndarray, f0: int = 500) -> pd.DataFrame:
    rows = pd.DataFrame({"frame": np.arange(px.shape[0]) + f0})
    for k in range(px.shape[1]):
        rows[f"kp_x_{k}"], rows[f"kp_y_{k}"] = px[:, k], py[:, k]
    return rows


# --------------------------------------------------------------------------- #
# the wavelet power
# --------------------------------------------------------------------------- #
def test_the_power_agrees_with_the_beat_series() -> None:
    px, py = travelling_wave(300, freq_hz=12.0)
    rows = _rows(px, py)
    series = inst.track_beat_series(rows, 8, FPS)
    power = inst.track_beat_power(rows, 8, FPS)
    assert np.array_equal(power.frames, series.index.to_numpy())
    assert power.freqs.size == inst.N_FREQS and power.power.shape == (300, inst.N_FREQS)

    core = slice(30, -30)
    ridge, freq = power.ridge_hz[core], series["inst_freq_hz"].to_numpy()[core]
    step = power.freqs[1] / power.freqs[0]               # one frequency bin
    assert np.all(np.abs(np.log(ridge / freq)) < np.log(step))
    peak = power.freqs[np.argmax(power.power[core], axis=1)]
    assert np.all(np.abs(np.log(peak / 12.0)) < np.log(step))

    # The ridge frames inside the cone are the ones with an excess.
    on_ridge = power.cone[np.arange(300), np.searchsorted(power.freqs, power.ridge_hz)]
    assert np.array_equal(on_ridge, np.isfinite(series["inst_excess"].to_numpy()))
    assert not power.cone[0].any() and not power.cone[-1].any()
    assert power.cone[150].all(), "the middle of a 3 s track is inside at every frequency"
    reach = inst._reach(power.freqs, FPS)
    assert np.array_equal(power.cone[:, 0], (np.arange(300) >= reach[0])
                          & (np.arange(300) <= 299 - reach[0]))


def test_frames_without_a_flagellum_have_no_power() -> None:
    px, py = travelling_wave(400, freq_hz=12.0)
    px = px.copy()
    px[100:103] = np.nan                  # bridged
    px[250:270] = np.nan                  # splits the track
    power = inst.track_beat_power(_rows(px, py, f0=0), 8, FPS)
    for gap in (slice(100, 103), slice(250, 270)):
        assert np.isnan(power.power[gap]).all() and not power.cone[gap].any()
        assert np.isnan(power.ridge_hz[gap]).all()
    assert np.isfinite(power.power[:100]).all() and np.isfinite(power.power[270:]).all()
    assert not power.cone[270].any(), "a new segment starts outside the cone"


def test_a_window_reaching_past_the_track_is_blank_there() -> None:
    px, py = travelling_wave(200, freq_hz=12.0)
    power = inst.track_beat_power(_rows(px, py), 8, FPS)
    part = power.window(680, 720)
    assert np.array_equal(part.frames, np.arange(680, 720))
    assert np.array_equal(part.power[:20], power.power[-20:], equal_nan=True)
    assert np.isnan(part.power[20:]).all() and not part.cone[20:].any()


# --------------------------------------------------------------------------- #
# which columns have a series
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("column, source, scale", [
    ("inst_freq_hz", "inst_freq_hz", True),
    ("inst_amp_mean", "inst_amp_mean", True),
    ("inst_freq_sd_hz", "inst_freq_hz", False),
    ("inst_angle_sd", "inst_angle_mean", False),
    ("inst_confident_frac", "inst_excess", False),
    ("speed_mean", "speed", True),
    ("speed_median", "speed", True),
    ("speed_p90", "speed", True),
    ("speed_max", "speed", True),
    ("speed_std", "speed", False),
    ("immotile_frac", "immotile", False),
    ("body_len_std", "body_len", False),
    ("flagellum_len_mean", "flagellum_len", True),
    ("area_mean", "area", True),
    ("shape_elongation", "shape_elong", True),
    ("body_rotation_speed", "body_rotation", True),
    ("turn_abs_mean", "turn", True),
    ("turn_abs_p90", "turn", True),
    ("turn_std", "turn", False),
    ("body_turn_abs_mean", "body_turn", True),
    ("tip_angle_std", "tip_ang", False),
])
def test_a_column_maps_to_its_series(column: str, source: str, scale: bool) -> None:
    assert series_source(column) == source
    assert same_scale(column) is scale


@pytest.mark.parametrize("column", [
    "wave_freq_hz", "wave_angular_amp", "straightness", "path_length", "turn_n_valid",
    "body_radius_gyration", "flagellum_len_cv", "ctx_speed_mean", "emb_dino_00", "clip_id",
])
def test_other_columns_have_none(column: str) -> None:
    assert series_source(column) is None and not same_scale(column)


def test_a_box_only_project_has_no_beat_or_pose_series(cfg, root) -> None:
    plain = load_config(make_project(root / "detect", pose=False))
    assert has_series(cfg, "inst_freq_hz") and has_series(cfg, "body_rotation_speed")
    assert not has_series(cfg, "wave_freq_hz")
    assert not has_series(plain, "inst_freq_hz") and not has_series(plain, "body_rotation_speed")
    assert has_series(plain, "speed_mean")
    boxes = synthetic_track(100, 0)
    with pytest.raises(ValueError, match="no keypoints"):
        ClipSeries(plain, boxes, FPS).curve("inst_freq_hz", TRACK, 10, 60)


# --------------------------------------------------------------------------- #
# curves over a clip
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("column", ["speed_mean", "body_len_std", "area_mean", "flagellum_len_mean"])
def test_a_track_curve_is_build_series_over_the_clip(cfg, track, source, column) -> None:
    curve = source.curve(column, TRACK, *CLIP)
    series = build_series(track, cfg, FPS, 0, 300)
    assert np.array_equal(curve.frames, np.arange(*CLIP))
    assert np.array_equal(curve.values, series[curve.source].loc[CLIP[0]:CLIP[1] - 1].to_numpy(),
                          equal_nan=True)


def test_the_summary_reads_the_frames_marked_used(source, features) -> None:
    speed = source.curve("speed_mean", TRACK, *CLIP)
    assert speed.used.all() and np.isfinite(speed.values).all(), \
        "rates read the track around the clip, so every frame has one"
    assert np.mean(speed.values) == pytest.approx(features["speed_mean"], rel=1e-12)

    rotation = source.curve("body_rotation_speed", TRACK, *CLIP)
    assert rotation.unit == "rad/s" and np.isfinite(rotation.values).all()
    assert np.mean(rotation.values) == pytest.approx(features["body_rotation_speed"], rel=1e-12)
    turn = source.curve("turn_abs_mean", TRACK, *CLIP)
    if np.isfinite(features["turn_abs_mean"]):
        assert np.nanmean(turn.values) == pytest.approx(features["turn_abs_mean"], rel=1e-12)
    tip = source.curve("tip_angle_std", TRACK, *CLIP)
    assert np.nanstd(tip.values) == pytest.approx(features["tip_angle_std"], rel=1e-12)

    freq = source.curve("inst_freq_hz", TRACK, *CLIP)
    assert np.median(freq.values[freq.used]) == pytest.approx(features["inst_freq_hz"], rel=1e-12)
    spread = source.curve("inst_freq_sd_hz", TRACK, *CLIP)
    assert np.std(spread.values[spread.used]) == pytest.approx(features["inst_freq_sd_hz"])
    angle = source.curve("inst_angle_mean", TRACK, *CLIP)
    assert angle.used.all(), "shape columns read every frame"


def test_an_inst_curve_is_the_track_series_over_the_clip(track, source) -> None:
    curve = source.curve("inst_amp_mean", TRACK, *CLIP)
    series = inst.track_beat_series(track, 8, FPS)
    assert np.array_equal(curve.values, series["inst_amp_mean"].loc[CLIP[0]:CLIP[1] - 1].to_numpy())
    assert source.curve("wave_freq_hz", TRACK, *CLIP) is None


def test_the_clip_power_is_the_track_power_sliced(track, source) -> None:
    power = source.power(TRACK, *CLIP)
    whole = inst.track_beat_power(track, 8, FPS)
    assert np.array_equal(power.power, whole.power[CLIP[0]:CLIP[1]], equal_nan=True)
    assert np.array_equal(power.cone, whole.cone[CLIP[0]:CLIP[1]])


def test_an_unknown_track_says_so(source) -> None:
    with pytest.raises(ValueError, match="track 99"):
        source.curve("speed_mean", 99, *CLIP)
