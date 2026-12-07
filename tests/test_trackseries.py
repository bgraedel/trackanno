"""Tests for the per-frame series and its window reduction.

Closed-form tracks give known feature values, and a synthetic swimmer with keypoint
noise checks them against ground truth; a window's features must not depend on the
series built around it. Real projects can be added with ``pytest --project-root PATH``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fixtures import make_project
from trackanno.config import load_config
from trackanno.measure.trackseries import (
    SERIES_COLUMNS, SERIES_SPEC, WINDOW_FUNCTIONALS, aggregate_window, build_series,
    feature_names, kinematic_lag, reach_of,
)

TOL = 1e-9
FPS, DT = 100.0, 0.01
LAG = kinematic_lag(FPS)                 # 10 frames

# Spectral estimators are out of scope for the series.
SPECTRAL = ("beat_", "wave_")


@pytest.fixture(scope="module")
def cfg(root):
    """A generated pose project."""
    return load_config(make_project(root / "pose", pose=True))


@pytest.fixture(scope="module")
def detect_cfg(root):
    """The same with no keypoints, so the pose columns must come out NaN."""
    return load_config(make_project(root / "detect", pose=False))


@pytest.fixture(scope="module")
def roots(cfg, request):
    """The fixture project, plus any real ones named with ``--project-root``."""
    given = [Path(a).resolve() for a in request.config.getoption("--project-root")]
    return [Path(cfg.paths.work_dir).parent] + given


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def synthetic_track(n_frames: int, n_kpts: int, seed: int = 0,
                    drop: tuple[int, ...] = (), f0: int = 0) -> pd.DataFrame:
    """One track that swims, turns and beats; ``drop`` names absolute frames to remove."""
    rng = np.random.default_rng(seed)
    f = f0 + np.arange(n_frames)
    t = np.arange(n_frames) / 100.0
    cx = 40.0 + 90.0 * t + 12.0 * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 0.4, n_frames)
    cy = 60.0 + 25.0 * np.sin(2 * np.pi * 0.4 * t) + rng.normal(0, 0.4, n_frames)
    half = 11.0 + 2.0 * np.sin(2 * np.pi * 1.1 * t)
    data = {
        "frame": f.astype(np.int32),
        "track_id": np.full(n_frames, 3, dtype=np.int32),
        "x1": (cx - half).astype(np.float32), "y1": (cy - half * 0.6).astype(np.float32),
        "x2": (cx + half).astype(np.float32), "y2": (cy + half * 0.6).astype(np.float32),
        "conf": (0.72 + 0.2 * rng.random(n_frames)).astype(np.float32),
    }
    if n_kpts:
        # The body axis rotates, so the angle unwraps are exercised.
        heading = np.arctan2(np.gradient(cy), np.gradient(cx))
        s = np.linspace(0.0, 1.0, n_kpts - 1)
        phase = 2 * np.pi * 9.0 * t
        data["kp_x_0"] = (cx - 7.0 * np.cos(heading)).astype(np.float32)
        data["kp_y_0"] = (cy - 7.0 * np.sin(heading)).astype(np.float32)
        data["kp_c_0"] = np.full(n_frames, 0.91, dtype=np.float32)
        for k in range(n_kpts - 1):
            along, across = s[k] * 24.0, 4.5 * np.sin(2 * np.pi * 1.3 * s[k] - phase)
            data[f"kp_x_{k + 1}"] = (
                cx + along * np.cos(heading) - across * np.sin(heading)).astype(np.float32)
            data[f"kp_y_{k + 1}"] = (
                cy + along * np.sin(heading) + across * np.cos(heading)).astype(np.float32)
            data[f"kp_c_{k + 1}"] = np.full(n_frames, 0.88, dtype=np.float32)
    frame = pd.DataFrame(data)
    return frame[~frame["frame"].isin(drop)].reset_index(drop=True)


def _pack(cx: np.ndarray, cy: np.ndarray, half_w: float, half_h: float,
          n_kpts: int, f0: int, conf: float = 0.8, kpt_conf: float = 0.9,
          head_ahead: float = 20.0, seg: float = 6.0) -> pd.DataFrame:
    """Track rows for a centroid path with a rigid, collinear, axis-aligned pose.

    Head sits ``head_ahead`` px along +x from Base and the chain runs straight
    back in ``seg`` steps, so the minor axis is exactly zero.
    """
    n = len(cx)
    data = {
        "frame": (f0 + np.arange(n)).astype(np.int32),
        "track_id": np.full(n, 1, dtype=np.int32),
        "x1": (cx - half_w).astype(np.float32), "y1": (cy - half_h).astype(np.float32),
        "x2": (cx + half_w).astype(np.float32), "y2": (cy + half_h).astype(np.float32),
        "conf": np.full(n, conf, dtype=np.float32),
    }
    if n_kpts:
        data["kp_x_0"] = (cx + head_ahead).astype(np.float32)
        data["kp_y_0"] = cy.astype(np.float32)
        data["kp_c_0"] = np.full(n, kpt_conf, dtype=np.float32)
        for k in range(1, n_kpts):
            data[f"kp_x_{k}"] = (cx - seg * (k - 1)).astype(np.float32)
            data[f"kp_y_{k}"] = cy.astype(np.float32)
            data[f"kp_c_{k}"] = np.full(n, kpt_conf, dtype=np.float32)
    return pd.DataFrame(data)


def straight_track(n_frames: int, n_kpts: int, v: float = 10.0, half_w: float = 12.0,
                   half_h: float = 6.0, f0: int = 0) -> pd.DataFrame:
    """Constant velocity ``v`` px/frame along +x, fixed box, rigid pose."""
    i = np.arange(n_frames, dtype=float)
    return _pack(40.0 + v * i, np.full(n_frames, 60.0), half_w, half_h, n_kpts, f0)


def circular_track(n_frames: int, n_kpts: int, radius: float = 200.0, w: float = 0.05,
                   f0: int = 0) -> pd.DataFrame:
    """Constant angular rate ``w`` rad/frame; chord headings advance at ``w`` for any lag."""
    i = np.arange(n_frames, dtype=float)
    return _pack(400.0 + radius * np.cos(w * i), 400.0 + radius * np.sin(w * i),
                 12.0, 6.0, n_kpts, f0)


def spinning_tip_track(n_frames: int, n_kpts: int, w: float = 0.1, f0: int = 0,
                       seg: float = 6.0, head_ahead: float = 20.0,
                       base_angle: float = 0.0) -> pd.DataFrame:
    """The flagellum chain rotating about a fixed Base at ``w`` rad/frame."""
    ang = base_angle + w * np.arange(n_frames, dtype=float)
    cx, cy = 200.0, 200.0
    data = {
        "frame": (f0 + np.arange(n_frames)).astype(np.int32),
        "track_id": np.full(n_frames, 1, dtype=np.int32),
        "x1": np.full(n_frames, cx - 40.0, dtype=np.float32),
        "y1": np.full(n_frames, cy - 40.0, dtype=np.float32),
        "x2": np.full(n_frames, cx + 40.0, dtype=np.float32),
        "y2": np.full(n_frames, cy + 40.0, dtype=np.float32),
        "conf": np.full(n_frames, 0.8, dtype=np.float32),
        "kp_x_0": np.full(n_frames, cx + head_ahead, dtype=np.float32),
        "kp_y_0": np.full(n_frames, cy, dtype=np.float32),
        "kp_c_0": np.full(n_frames, 0.9, dtype=np.float32),
    }
    for k in range(1, n_kpts):
        r = seg * (k - 1)
        data[f"kp_x_{k}"] = (cx + r * np.cos(ang)).astype(np.float32)
        data[f"kp_y_{k}"] = (cy + r * np.sin(ang)).astype(np.float32)
        data[f"kp_c_{k}"] = np.full(n_frames, 0.9, dtype=np.float32)
    return pd.DataFrame(data)


def close(got, expected, tol: float = 1e-6) -> bool:
    return bool(np.isfinite(got)) and abs(float(got) - float(expected)) <= tol


def assert_close(got: dict, expected: dict, tol: float = 1e-6) -> None:
    bad = {k: (got[k], v) for k, v in expected.items() if not close(got[k], v, tol)}
    assert not bad, f"got vs expected: {bad}"


def diff_features(ref: dict, got: dict) -> dict[str, float]:
    """Per-column absolute difference; NaN on both sides agrees, on one side is inf."""
    out: dict[str, float] = {}
    for key, value in ref.items():
        if key.startswith(SPECTRAL):
            continue
        if key not in got:
            out[key] = np.inf
            continue
        mine = got[key]
        if np.isnan(value) and np.isnan(mine):
            out[key] = 0.0
        elif np.isnan(value) != np.isnan(mine):
            out[key] = np.inf
        else:
            out[key] = abs(float(value) - float(mine))
    return out


def accumulate(stats: dict, diffs: dict[str, float]) -> None:
    for key, value in diffs.items():
        entry = stats.setdefault(key, {"max": 0.0, "over": 0})
        entry["max"] = max(entry["max"], value)
        if value > TOL:
            entry["over"] += 1


def report(stats: dict, n_clips: int, title: str) -> list[str]:
    """Print the per-column table; return the columns that failed."""
    print(f"\n  {title}: {n_clips} windows, {len(stats)} columns")
    print(f"  {'column':30s} {'max abs diff':>13s} {'n > 1e-9':>9s}")
    failed = []
    for key in sorted(stats):
        entry = stats[key]
        note = ""
        if entry["max"] > TOL:
            failed.append(key)
            note = "   <-- MISMATCH"
        print(f"  {key:30s} {entry['max']:13.3e} {entry['over']:9d}{note}")
    return failed


def clip_windows(work: Path):
    """Yield (movie_dir, manifest, tracks, fps) for every prepared movie."""
    for d in sorted(p for p in work.iterdir() if p.is_dir()):
        manifest, tracks = d / "clips.parquet", d / "tracks.parquet"
        cache = d / "cache.json"
        if not (manifest.exists() and tracks.exists() and cache.exists()):
            continue
        man = pd.read_parquet(manifest)
        if man.empty:
            continue
        fps = float(json.loads(cache.read_text())["movie"]["fps"])
        yield d, man, pd.read_parquet(tracks), fps


def track_series(tdf: pd.DataFrame, man: pd.DataFrame, track_id: int, cfg, fps: float):
    """One series spanning the track and every clip planned from it."""
    clips = man[man["track_id"] == track_id]
    whole = tdf.sort_values("frame")
    lo = min(int(whole["frame"].min()), int(clips["f_start"].min()))
    hi = max(int(whole["frame"].max()) + 1, int(clips["f_end"].max()))
    return build_series(whole, cfg, fps, lo, hi - lo)


# --------------------------------------------------------------------------- #
# series
# --------------------------------------------------------------------------- #
GAPS = (513, 514, 515, 540)


@pytest.fixture(scope="module")
def gapped_series(cfg):
    return build_series(synthetic_track(80, cfg.n_keypoints, drop=GAPS, f0=500),
                        cfg, FPS, 500, 80)


def test_series_layout(gapped_series) -> None:
    series = gapped_series
    assert series.index[0] == 500 and series.index[-1] == 579 and len(series) == 80
    assert tuple(series.columns) == SERIES_COLUMNS
    assert all(dt == np.float64 for dt in series.dtypes)


def test_the_series_marks_gaps(gapped_series) -> None:
    series = gapped_series
    present = series["present"].to_numpy()
    assert set(np.unique(present)) == {0.0, 1.0}
    assert present.sum() == 76
    assert not present[np.array(GAPS) - 500].any()
    # Undetected frames are NaN, never zero.
    assert bool(series.loc[513:515, ["cx", "body_len", "anchor_x"]].isna().all().all())
    assert bool(series.loc[513, "flagellum_complete"] == 0.0), "0 where absent, not NaN"
    assert bool(np.isfinite(series.loc[500:512, ["body_len", "shape_pc1",
                                                 "body_axis_ang"]]).all().all())


def test_the_speed_needs_a_lag_either_side(gapped_series) -> None:
    speed = gapped_series["speed"].to_numpy()
    assert np.isnan(speed[:LAG]).all() and np.isfinite(speed[LAG])
    assert np.isnan(speed[-LAG + 1:]).all() and np.isfinite(speed[-LAG])


def test_a_gap_does_not_become_a_step(cfg) -> None:
    """Each lag mean is timed at the frames it has, so missing frames bias nothing."""
    n = 120
    drop = (30, 31, 32, 57, 80, 81, 82, 83, 84, 85, 86)
    track = straight_track(n, cfg.n_keypoints, V)
    series = build_series(track[~track["frame"].isin(drop)], cfg, FPS, 0, n)
    speed = series["speed"].to_numpy()
    finite = np.isfinite(speed)
    assert np.allclose(speed[finite], V / DT, rtol=1e-6), speed[finite]
    # A lag that lost more than half its frames gives no speed.
    assert np.isnan(speed[77]) and np.isnan(speed[87]), "frames 77-86 keep 3 of 10"
    assert finite[LAG:n - LAG + 1].sum() > 0.8 * (n - 2 * LAG + 1)


def test_the_body_midpoint_needs_both_ends(cfg) -> None:
    track = straight_track(30, cfg.n_keypoints, V)
    track.loc[10, ["kp_x_0", "kp_y_0"]] = np.nan
    series = build_series(track, cfg, FPS, 0, 30)
    assert np.isnan(series.loc[10, "anchor_x"]), "not Base alone, half a body away"
    assert np.isfinite(series.loc[11, "anchor_x"])


def test_a_detect_project_has_nan_pose_columns(detect_cfg) -> None:
    series = build_series(synthetic_track(60, 0), detect_cfg, FPS, 0, 60)
    pose_cols = ["kpt_conf", "shape_extent", "shape_pc1", "shape_pc2", "shape_elong",
                 "body_len", "flagellum_len", "flagellum_complete", "body_axis_ang", "tip_ang"]
    assert bool(series[pose_cols].isna().all().all())
    assert bool(np.isfinite(series["cx"]).all() and np.isfinite(series["area"]).all())
    # Without keypoints the cell moves with its box.
    assert np.array_equal(series["anchor_x"], series["cx"])
    assert np.array_equal(series["anchor_y"], series["cy"])

    got = aggregate_window(series, 0, 60, FPS, detect_cfg)
    assert np.isnan(got["flagellum_complete_frac"]), "NaN, not 0.0"
    assert got["present_frac"] == 1.0


def test_a_detect_project_gets_exact_box_features(detect_cfg) -> None:
    n, v, half_w, half_h = 60, 10.0, 12.0, 6.0
    plain = build_series(straight_track(n, 0, v, half_w, half_h), detect_cfg, FPS, 0, n)
    got = aggregate_window(plain, 0, n, FPS, detect_cfg)
    assert_close(got, {
        "speed_mean": v * 100.0, "path_length": (n - 1) * v,
        "net_displacement": (n - 1) * v, "straightness": 1.0,
        "area_mean": (2 * half_w) * (2 * half_h), "aspect_mean": half_w / half_h,
    })


# --------------------------------------------------------------------------- #
# known values
# --------------------------------------------------------------------------- #
N, V, HALF_W, HALF_H, HEAD, SEG = 60, 10.0, 12.0, 6.0, 20.0, 6.0


@pytest.fixture(scope="module")
def straight(cfg) -> dict:
    series = build_series(straight_track(N, cfg.n_keypoints, V, HALF_W, HALF_H), cfg, FPS, 0, N)
    return aggregate_window(series, 0, N, FPS, cfg)


def test_a_straight_line_has_one_constant_speed(straight) -> None:
    speed = V / DT
    assert_close(straight, {
        "speed_mean": speed, "speed_median": speed, "speed_p90": speed,
    })


def test_a_straight_line_has_closed_form_path_features(straight) -> None:
    # n frames give n-1 steps; evenly spaced points have Rg = v * sqrt((n^2 - 1) / 12).
    assert_close(straight, {
        "path_length": (N - 1) * V, "net_displacement": (N - 1) * V, "straightness": 1.0,
        "radius_gyration": V * np.sqrt((N * N - 1) / 12.0),
    })


def test_a_fixed_box_has_exact_area_aspect_and_confidence(straight) -> None:
    assert_close(straight, {
        "area_mean": (2 * HALF_W) * (2 * HALF_H), "area_std": 0.0,
        "aspect_mean": HALF_W / HALF_H, "aspect_std": 0.0,
        "present_frac": 1.0, "conf_mean": 0.8, "conf_std": 0.0,
    })


def test_a_rigid_pose_has_exact_lengths_and_motion(cfg, straight) -> None:
    arc = SEG * (cfg.n_keypoints - 2)
    speed = V / DT
    assert_close(straight, {
        "body_len_mean": HEAD, "flagellum_len_mean": arc, "flagellum_complete_frac": 1.0,
        "speed_mean": speed, "body_displacement_per_len": (N - 1) * V / HEAD,
        "body_rotation_speed": 0.0, "tip_angle_std": 0.0,
    })


def test_a_collinear_chain_has_no_minor_axis(cfg, straight) -> None:
    span = HEAD + SEG * (cfg.n_keypoints - 2)
    assert_close(straight, {"shape_extent_mean": span, "shape_pc1_mean": span,
                            "shape_pc2_mean": 0.0})
    assert np.isnan(straight["shape_elongation"])


RADIUS, W = 200.0, 0.05


@pytest.fixture(scope="module")
def circle(cfg):
    return build_series(circular_track(N, cfg.n_keypoints, RADIUS, W), cfg, FPS, 0, N)


def test_a_circle_has_closed_form_speed_and_path(cfg, circle) -> None:
    got = aggregate_window(circle, 0, N, FPS, cfg)
    # Means of LAG points on a circle sit on a circle shrunk by `shrink`; speed is its chord.
    half = W * LAG / 2.0
    shrink = np.sin(half) / (LAG * np.sin(W / 2.0))
    speed = 2.0 * RADIUS * shrink * np.sin(half) / (LAG * DT)
    assert close(got["speed_mean"], speed, 1e-3), (got["speed_mean"], speed)
    assert close(got["path_length"], speed * (N - 1) * DT, 1e-4)
    assert close(got["net_displacement"], 2.0 * RADIUS * np.sin(W * (N - 1) / 2.0), 1e-4)


RATES = ("speed_mean", "speed_p90", "body_rotation_speed", "path_length", "straightness")


def test_rates_need_their_reach_of_track_either_side(cfg, circle) -> None:
    # A speed reads [f - LAG, f + LAG), the rotation's cubic [f - r, f + r].
    for k in RATES:
        r = reach_of(k, FPS)
        for lo, hi in ((0, r), (N - r + 1, N)):
            edge = aggregate_window(circle, lo, hi, FPS, cfg)
            assert np.isnan(edge[k]), (k, lo, edge[k])
            assert np.isfinite(edge["net_displacement"]) and np.isfinite(edge["radius_gyration"])
        for lo, hi in ((0, r + 1), (N - r - 1, N)):
            assert np.isfinite(aggregate_window(circle, lo, hi, FPS, cfg)[k]), (k, lo)


def test_a_short_window_reads_the_track_around_it(cfg, circle) -> None:
    short = aggregate_window(circle, 28, 33, FPS, cfg)
    assert all(np.isfinite(short[k]) for k in RATES), {k: short[k] for k in RATES}


def test_closed_forms_hold_at_every_window_length_and_offset(cfg) -> None:
    total = 240
    series = build_series(straight_track(total, cfg.n_keypoints, V), cfg, FPS, 0, total)

    n_windows, worst, worst_note = 0, 0.0, ""
    for length in (12, 25, 50, 120, 240):
        for start in range(0, total - length + 1, max(length // 3, 1)):
            got = aggregate_window(series, start, start + length, FPS, cfg)
            expected = {
                "net_displacement": (length - 1) * V, "area_mean": 288.0,
                "aspect_mean": 2.0, "present_frac": 1.0,
                "radius_gyration": V * np.sqrt((length * length - 1) / 12.0),
            }
            last = start + length - 1
            rated = min(last, total - LAG) - max(start, LAG) + 1
            if rated > 0:
                expected.update({"speed_mean": V / DT,
                                  "path_length": (length - 1) * V, "straightness": 1.0})
            else:
                assert np.isnan(got["speed_mean"]) and np.isnan(got["path_length"])
            for key, want in expected.items():
                deviation = abs(float(got[key]) - want)
                deviation = deviation if np.isfinite(deviation) else np.inf
                if deviation > worst:
                    worst, worst_note = deviation, f"{key} at [{start}, {start + length})"
            n_windows += 1

    assert worst <= 1e-6, f"worst {worst:.3e} on {worst_note}"
    assert n_windows >= 40


# --------------------------------------------------------------------------- #
# tip rotation across gaps
# --------------------------------------------------------------------------- #
TIP_N, TIP_W = 100, 0.1


@pytest.fixture(scope="module")
def spinning(cfg):
    return spinning_tip_track(TIP_N, cfg.n_keypoints, TIP_W)


def _tip(cfg, track) -> dict:
    return aggregate_window(build_series(track, cfg, FPS, 0, TIP_N), 0, TIP_N, FPS, cfg)


def test_a_constant_tip_rotation_comes_back(cfg, spinning) -> None:
    got = _tip(cfg, spinning)
    # Evenly spaced angles, so the spread is w * sd(0..n-1).
    assert close(got["tip_angle_std"], TIP_W * np.std(np.arange(TIP_N)), 1e-4)


def test_the_tip_angle_spread_is_over_the_frames_seen(cfg, spinning) -> None:
    """Only recoverable across a gap that rotates less than pi."""
    got = _tip(cfg, spinning[~spinning["frame"].isin(np.arange(40, 60))])
    kept = np.concatenate([np.arange(40), np.arange(60, TIP_N)])
    assert close(got["tip_angle_std"], TIP_W * np.std(kept), 1e-4)


def test_tip_angle_spread_survives_a_gap_across_the_branch_cut(cfg) -> None:
    """A tip near +-pi from Head -> Base lost while crossing the cut keeps its spread."""
    w = 0.002
    # Head -> Base points along -x, so a lab angle of -0.1 is pi - 0.1 in the body frame.
    sub = spinning_tip_track(TIP_N, cfg.n_keypoints, w, base_angle=-0.1)
    got = _tip(cfg, sub[~sub["frame"].isin(np.arange(45, 55))])
    kept = np.concatenate([np.arange(45), np.arange(55, TIP_N)])
    assert close(got["tip_angle_std"], w * np.std(kept), 1e-4), got["tip_angle_std"]


# --------------------------------------------------------------------------- #
# ground truth at the measured keypoint noise
# --------------------------------------------------------------------------- #
BODY, FLAGELLUM = 40.0, 60.0             # px: Head-Base, and Base-Tip arc length
NOISE = (0.3, 0.6)                       # px per coordinate: body points, flagellum points
GT_FRAMES, GT_WINDOW = 400, 50
GT_SPAN = (GT_WINDOW - 1) * DT           # seconds from a window's first frame to its last


def swimmer(v: float = 0.0, omega: float = 0.0, yaw: float = 0.0, amp: float = 0.0,
            waves: float = 1.0, beat_hz: float = 23.0, noise=NOISE, seed: int = 0
            ) -> tuple[pd.DataFrame, dict]:
    """A cell swimming at ``v`` px/s along its body axis and turning at ``omega`` rad/s.

    The body yaws ``yaw`` rad at ``beat_hz`` about its centre; the flagellum's tangent angle
    is ``amp * sin(2 pi (beat_hz t - waves s / FLAGELLUM))``. Returns the noisy track and the
    noise-free keypoints and box centre as complex numbers.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(GT_FRAMES) * DT
    heading = 0.3 + omega * t
    if omega:
        centre = 300 + 300j + v / omega * -1j * (np.exp(1j * heading) - np.exp(0.3j))
    else:
        centre = 300 + 300j + v * t * np.exp(0.3j)
    axis = np.exp(1j * (heading + yaw * np.sin(2 * np.pi * beat_hz * t)))   # Head -> Base
    s = np.linspace(0.0, FLAGELLUM, 601)
    tangent = np.exp(1j * (np.angle(axis)[:, None] + amp * np.sin(
        2 * np.pi * (beat_hz * t[:, None] - waves * s / FLAGELLUM))))
    arc = np.cumsum(tangent[:, 1:] + tangent[:, :-1], axis=1) * (s[1] / 2)   # trapezoid
    base = centre + BODY / 2 * axis
    kpts = np.column_stack([centre - BODY / 2 * axis, base,
                            base[:, None] + arc[:, 99::100]])             # nodes 10 px apart
    sigma = np.array([noise[0]] * 2 + [noise[1]] * 6)
    seen = kpts + sigma * (rng.normal(size=kpts.shape) + 1j * rng.normal(size=kpts.shape))

    # The box hugs the true keypoints; its centre gets body-point noise.
    lo, hi = kpts.real.min(axis=1) - 4, kpts.real.max(axis=1) + 4
    bottom, top = kpts.imag.min(axis=1) - 4, kpts.imag.max(axis=1) + 4
    box = (lo + hi) / 2 + 1j * (bottom + top) / 2
    shown = box + noise[0] * (rng.normal(size=GT_FRAMES) + 1j * rng.normal(size=GT_FRAMES))
    w, h = (hi - lo) / 2, (top - bottom) / 2
    data = {"frame": np.arange(GT_FRAMES), "track_id": 1,
            "x1": shown.real - w, "y1": shown.imag - h,
            "x2": shown.real + w, "y2": shown.imag + h, "conf": 0.9}
    for k in range(kpts.shape[1]):
        data[f"kp_x_{k}"], data[f"kp_y_{k}"] = seen[:, k].real, seen[:, k].imag
        data[f"kp_c_{k}"] = 0.9
    return pd.DataFrame(data), {"kpts": kpts, "box": box}


def clips(cfg, track: pd.DataFrame) -> pd.DataFrame:
    """Features of consecutive clip-length windows over a generated track."""
    series = build_series(track, cfg, FPS, 0, GT_FRAMES)
    return pd.DataFrame([aggregate_window(series, a, a + GT_WINDOW, FPS, cfg)
                         for a in range(0, GT_FRAMES, GT_WINDOW)])


def per_window(values: np.ndarray, fn) -> np.ndarray:
    return np.array([fn(values[a:a + GT_WINDOW]) for a in range(0, GT_FRAMES, GT_WINDOW)])


# Per-frame steps read 34, 44 and 67 px/s here.
@pytest.mark.parametrize("v", [0.0, 30.0, 60.0])
def test_the_speeds_recover_the_swimming_speed(cfg, v) -> None:
    got = clips(cfg, swimmer(v=v, yaw=0.05, amp=0.6)[0])
    assert abs(got["speed_mean"].mean() - v) < 1.5, got["speed_mean"].tolist()
    assert np.abs(got["speed_median"] - v).max() < 3.0


# Per-frame steps read 4.3 and 4.4 rad/s here, and 1.3 on a still cell without the yaw. A plain
# 0.1 s difference without the lag means read 0.53 rad/s at 0.2, from the aliased 23 Hz yaw.
@pytest.mark.parametrize("omega", [0.2, 1.0])
def test_the_body_rotation_recovers_the_turning_rate(cfg, omega) -> None:
    got = clips(cfg, swimmer(v=50.0, omega=omega, yaw=0.05, amp=0.6)[0])
    rotation = got["body_rotation_speed"]
    # The floor below adds to a slow turn: 0.23 rad/s at 0.2.
    assert abs(rotation.mean() - omega) < 0.05, rotation.tolist()
    assert np.abs(rotation - omega).max() < 0.08


@pytest.mark.parametrize("omega", [0.2, 1.0])
def test_the_net_rotation_recovers_the_turning_rate(cfg, omega) -> None:
    net = clips(cfg, swimmer(v=50.0, omega=omega, yaw=0.05, amp=0.6)[0])["body_net_rotation_speed"]
    assert int(np.isfinite(net).sum()) == len(net) - 2, "the first and last 0.5 s have none"
    assert float(np.nanmax(np.abs(net - omega))) < 0.01, net.tolist()


def test_the_body_rotation_floor(cfg) -> None:
    # Noise gives 0.07 rad/s. The cubic keeps 4% of the 0.05 rad yaw at 23 Hz (4.6 rad/s), 0.17
    # with the noise 0.18; a wobble on powa7 is about 0.02 rad.
    got = clips(cfg, swimmer(v=50.0, yaw=0.05, amp=0.6)[0])
    assert got["body_rotation_speed"].mean() < 0.2, got["body_rotation_speed"].tolist()
    assert clips(cfg, swimmer(v=50.0)[0])["body_rotation_speed"].mean() < 0.08
    net = clips(cfg, swimmer(v=50.0, yaw=0.05, amp=0.6)[0])["body_net_rotation_speed"]
    assert float(np.nanmean(net)) < 0.03, net.tolist()


def test_the_rotation_reads_the_rocking_and_the_net_rotation_does_not(cfg) -> None:
    # 0.15 rad at 4 Hz, as a slow beat rocks the body: a mean rate of 2.4 rad/s.
    got = clips(cfg, swimmer(v=50.0, yaw=0.15, beat_hz=4.0, amp=0.6)[0])
    assert got["body_rotation_speed"].mean() > 2.0, got["body_rotation_speed"].tolist()
    assert float(np.nanmean(got["body_net_rotation_speed"])) < 0.06


def test_a_noise_free_turning_cell_has_the_closed_form_rates(cfg) -> None:
    v, omega = 50.0, 1.0
    got = clips(cfg, swimmer(v=v, omega=omega, noise=(0.0, 0.0))[0])
    # Means over a lag sit on a circle shrunk by sin(x) / (LAG sin(x / LAG)).
    x = omega * LAG * DT / 2
    speed = v * np.sin(x) / (LAG * np.sin(x / LAG)) * np.sin(x) / x
    assert np.allclose(got["speed_mean"], speed, rtol=1e-9)
    assert np.allclose(got["body_rotation_speed"], omega, rtol=1e-9)
    assert np.allclose(got["tip_angle_std"], 0.0, atol=1e-9), "the flagellum turns with the body"


# Summed frame steps read 28 px of path against 24.5 here, straightness 0.86, and 17 px on a
# still cell.
def test_path_features_match_a_straight_swim(cfg) -> None:
    v = 50.0
    got = clips(cfg, swimmer(v=v, yaw=0.05, amp=0.6)[0])
    assert np.abs(got["path_length"] - v * GT_SPAN).max() < 1.0
    # Raw end points: 0.3 px noise.
    assert np.abs(got["net_displacement"] - v * GT_SPAN).max() < 1.5
    assert got["straightness"].min() > 0.95, got["straightness"].tolist()


def test_path_features_match_a_circle(cfg) -> None:
    v, omega = 50.0, 2.0
    got = clips(cfg, swimmer(v=v, omega=omega, yaw=0.05)[0])
    arc, chord = v * GT_SPAN, 2 * v / omega * np.sin(omega * GT_SPAN / 2)
    assert np.abs(got["path_length"] / arc - 1).max() < 0.03
    assert np.abs(got["net_displacement"] - chord).max() < 1.5
    assert np.abs(got["straightness"] - chord / arc).max() < 0.05


def test_a_still_cell_has_no_path_shape(cfg) -> None:
    got = clips(cfg, swimmer(v=0.0, yaw=0.05, amp=0.6)[0])
    assert got["path_length"].max() < 1.5 and got["net_displacement"].max() < 1.5
    # Jitter adds 2 sigma^2 to the squared radius of gyration.
    assert got["radius_gyration"].max() < 1.2
    assert clips(cfg, swimmer(v=0.0)[0])["radius_gyration"].max() < 0.6
    # Straightness needs 3 x LOCALISATION_NOISE_PX per lag, 15 px/s.
    for v, defined in ((0.0, False), (10.0, False), (20.0, True)):
        got = clips(cfg, swimmer(v=v, yaw=0.05, amp=0.6)[0])
        assert got["straightness"].notna().all() if defined else got["straightness"].isna().all(), v


def test_a_beating_cell_that_stays_put_does_not_move(cfg) -> None:
    """The Head-Base midpoint does not sway with the beat."""
    still = clips(cfg, swimmer(v=0.0, amp=1.0, waves=0.6)[0])
    # Jitter alone: 2.8 px/s here.
    assert still["speed_p90"].max() < 4.0, still["speed_p90"].tolist()
    moving = clips(cfg, swimmer(v=50.0, amp=1.0, waves=0.6)[0])
    assert np.abs(moving["speed_median"] - 50.0).max() < 1.5, moving["speed_median"].tolist()


@pytest.mark.parametrize("amp", [0.0, 0.6, 1.0])
def test_lengths_match_the_cell(cfg, amp) -> None:
    track, truth = swimmer(v=50.0, omega=1.0, amp=amp)
    got = clips(cfg, track)
    assert np.abs(got["body_len_mean"] - BODY).max() < 0.25
    # Chords 10 px long on one wavelength fall short of the arc by amp^2/4 (1 - sinc^2(1/6)):
    # 0.8 % at amp 0.6, 2.2 % at amp 1.0. Taking each segment as a circular arc recovers it.
    deficit = amp ** 2 / 4 * (1 - np.sinc(1 / 6) ** 2)
    chords = np.abs(np.diff(truth["kpts"][:, 1:], axis=1)).sum(axis=1)
    assert abs(chords.mean() / FLAGELLUM - (1 - deficit)) < 1e-3
    # Noise lengthens each chord by about sigma^2 / length, 0.2 px over the six.
    assert abs(got["flagellum_len_mean"].mean() / FLAGELLUM - 1.0) < 0.006


def test_the_tip_angle_ignores_the_body_turning(cfg) -> None:
    # A whole wavelength keeps Base -> Tip still against the body, so only noise is left;
    # measured in the lab, the 1 rad/s turn spread it by 0.145 rad.
    got = clips(cfg, swimmer(v=50.0, omega=1.0, amp=0.6)[0])
    assert got["tip_angle_std"].max() < 0.03, got["tip_angle_std"].tolist()


def test_a_swinging_tip_is_recovered(cfg) -> None:
    track, truth = swimmer(v=50.0, omega=1.0, yaw=0.05, amp=0.8, waves=0.5)
    got = clips(cfg, track)
    k = truth["kpts"]
    tip = np.angle((k[:, -1] - k[:, 1]) / (k[:, 1] - k[:, 0]))
    spread = per_window(tip, np.std)
    assert np.abs(got["tip_angle_std"] - spread).max() < 0.01


# --------------------------------------------------------------------------- #
# what a window reads, and guards
# --------------------------------------------------------------------------- #
def reach(start: int, end: int, lag: int) -> tuple[int, int]:
    """The frames ``[lo, hi)`` a window ``[start, end)`` reads: a lag either side."""
    return start - lag, end + lag


def reach_groups(fps: float) -> dict[int, set[str]]:
    """Feature names by the frames they read past either end of a window."""
    groups: dict[int, set[str]] = {}
    for key in feature_names():
        groups.setdefault(reach_of(key, fps), set()).add(key)
    return groups


def test_a_window_reads_a_lag_either_side_and_nothing_else(cfg) -> None:
    sub = synthetic_track(300, cfg.n_keypoints, seed=2, drop=(90, 91, 150))
    whole = build_series(sub, cfg, FPS, 0, 300)
    worst, worst_key = 0.0, ""
    for start, length in ((0, 50), (25, 50), (75, 40), (140, 60), (250, 50), (12, 7)):
        a = aggregate_window(whole, start, start + length, FPS, cfg)
        for r, keys in reach_groups(FPS).items():
            lo, hi = reach(start, start + length, r)
            lo, hi = max(lo, 0), min(hi, 300)
            window = sub[(sub["frame"] >= lo) & (sub["frame"] < hi)]
            alone = build_series(window, cfg, FPS, lo, hi - lo)
            b = aggregate_window(alone, start, start + length, FPS, cfg)
            for key, value in diff_features(a, b).items():
                if key in keys and value > worst:
                    worst, worst_key = value, key
    assert worst <= TOL, f"{worst_key} differs by {worst:.3e}"


@pytest.mark.parametrize("start,end", [(100, 100), (120, 110), (90, 110), (130, 145)],
                         ids=["empty", "reversed", "before", "past"])
def test_a_window_the_series_cannot_answer_is_refused(cfg, start, end) -> None:
    series = build_series(synthetic_track(40, cfg.n_keypoints), cfg, FPS, 100, 40)
    with pytest.raises(ValueError):
        aggregate_window(series, start, end, FPS, cfg)


# The feature names are the contract with every fitted model, so they are written out.
EXPECTED_FEATURES = frozenset({
    "area_mean", "area_std", "aspect_mean", "aspect_std",
    "speed_mean", "speed_median", "speed_p90",
    "present_frac", "conf_mean", "conf_std", "kpt_conf_mean",
    "shape_extent_mean", "shape_extent_std", "shape_pc1_mean", "shape_pc2_mean",
    "shape_elongation",
    "body_len_mean",
    "flagellum_len_mean", "flagellum_complete_frac",
    "path_length", "net_displacement", "straightness", "radius_gyration",
    "body_displacement_per_len", "body_rotation_speed", "body_net_rotation_speed",
    "tip_angle_std",
})


def test_spec_covers_every_column(cfg) -> None:
    series = build_series(synthetic_track(60, cfg.n_keypoints), cfg, FPS, 0, 60)
    got = aggregate_window(series, 0, 60, FPS, cfg)
    assert set(got) == set(EXPECTED_FEATURES), set(got) ^ set(EXPECTED_FEATURES)
    assert not any(k.startswith(SPECTRAL) for k in got)
    assert set(feature_names()) == set(got) and len(feature_names()) == len(got)
    # Most features are declared in SERIES_SPEC rather than hand-written.
    assert len(feature_names()) - len(WINDOW_FUNCTIONALS) > len(WINDOW_FUNCTIONALS)
    assert set(SERIES_SPEC) == set(series.columns)


# --------------------------------------------------------------------------- #
# real data
# --------------------------------------------------------------------------- #
def regress_project(root: Path) -> tuple[int, dict] | None:
    """Whole-track features against those from the frames :func:`reach` gives, for every clip of
    a prepared project."""
    config = root / "config.yaml"
    if not config.exists():
        return None
    cfg = load_config(config)
    work = cfg.paths.work_dir
    if not work.exists():
        return None
    stats: dict = {}
    n = 0
    for _, man, tracks, fps in clip_windows(work):
        by_track = {t: df for t, df in tracks.groupby("track_id", sort=False)}
        cache: dict[int, pd.DataFrame] = {}
        for spec in man.itertuples(index=False):
            tdf = by_track.get(int(spec.track_id))
            if tdf is None:
                continue
            f_start, f_end = int(spec.f_start), int(spec.f_end)
            key = int(spec.track_id)
            if key not in cache:
                cache[key] = track_series(tdf, man, spec.track_id, cfg, fps)
            whole = aggregate_window(cache[key], f_start, f_end, fps, cfg)
            diffs: dict[str, float] = {}
            for r, keys in reach_groups(fps).items():
                lo, hi = reach(f_start, f_end, r)
                lo = max(lo, min(int(tdf["frame"].min()), f_start))
                hi = min(hi, max(int(tdf["frame"].max()) + 1, f_end))
                sub = tdf[(tdf["frame"] >= lo) & (tdf["frame"] < hi)].sort_values("frame")
                if sub.empty:
                    continue
                alone = aggregate_window(
                    build_series(sub, cfg, fps, lo, hi - lo), f_start, f_end, fps, cfg)
                diffs.update({k: v for k, v in diff_features(whole, alone).items() if k in keys})
            if not diffs:
                continue
            accumulate(stats, diffs)
            n += 1
    return (n, stats) if n else None


def test_real_projects(roots: list[Path]) -> None:
    total, pooled = 0, {}
    for root in roots:
        result = regress_project(root)
        if result is None:
            print(f"  --  {root}: no prepared work/, skipped")
            continue
        n, stats = result
        failed = report(stats, n, str(root))
        assert not failed, f"{root.name}: columns read past a lag either side: {failed}"
        total += n
        for key, entry in stats.items():
            merged = pooled.setdefault(key, {"max": 0.0, "over": 0})
            merged["max"] = max(merged["max"], entry["max"])
            merged["over"] += entry["over"]
    if total:
        failed = report(pooled, total, "POOLED over every project")
        assert not failed, f"pooled: {failed}"


# --------------------------------------------------------------------------- #
# cost
# --------------------------------------------------------------------------- #
def _time(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


# With no overlap both do the same work, so only "not slower" is asserted there.
@pytest.mark.parametrize("length,stride,floor", [(50, 50, 0.8), (50, 25, 1.0), (50, 10, 1.0)])
def test_one_series_plus_slices_beats_a_series_per_window(cfg, length, stride, floor) -> None:
    n_frames = 500
    sub = synthetic_track(n_frames, cfg.n_keypoints, seed=3, drop=(101, 102, 300))
    whole = build_series(sub, cfg, FPS, 0, n_frames)
    windows = [(s, s + length) for s in range(0, n_frames - length + 1, stride)]

    def per_window() -> None:
        for start, end in windows:
            window = sub[(sub["frame"] >= start) & (sub["frame"] < end)]
            aggregate_window(build_series(window, cfg, FPS, start, end - start),
                             start, end, FPS, cfg)

    def shared() -> None:
        series = build_series(sub, cfg, FPS, 0, n_frames)
        for start, end in windows:
            aggregate_window(series, start, end, FPS, cfg)

    def slicing_only() -> None:
        for start, end in windows:
            aggregate_window(whole, start, end, FPS, cfg)

    def best(fn, repeats: int = 5) -> float:
        fn()
        return min(_time(fn) for _ in range(repeats))

    t_each, t_shared, t_slice = best(per_window), best(shared), best(slicing_only)
    assert t_each / t_shared > floor, f"{t_each / t_shared:.2f}x"
    # Slicing is the cheap half, which is why amortising construction pays.
    assert t_slice < t_shared, f"slicing {t_slice * 1e3:.2f} ms of {t_shared * 1e3:.2f} ms"
