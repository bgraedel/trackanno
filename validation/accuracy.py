"""Accuracy of every clip feature against what the simulated cell did.

    uv run python validation/accuracy.py simulate --simulator PATH --out OUT/part_0000 --first-seed 0 --cells 10
    uv run python validation/accuracy.py merge --parts OUT --out OUT/report [--real REAL.parquet]
    uv run python validation/accuracy.py report real=OUT/report fps50=OUT50/report ... --out page.md         [--parts OUT --figures img/accuracy]

``simulate`` cuts each simulated cell into 0.5 s clips and measures them as the feature table
does (``clipfeatures.window_features``) on the jittered track and the noise-free track, beside the
true value of every column: the simulator's parameters; its exact tangent angle with no smoothing;
its swimming before the body rocks with the beat; its exact outline; or what was fed in. Columns
with no physical value (signal-to-noise and fit statistics) take the same analysis of the exact
flagellum. Each cell also varies what the simulator holds fixed (``simulate.Variation``): the
wavelength along the flagellum, a static bend on tip-to-base beats, the beat frequency over time,
and the turning and speed; ``--no-vary`` turns that off. ``merge`` reads every part under
``--parts`` and writes accuracy.csv and accuracy.md; ``report`` puts several merged runs on one
page, with scatterplots of the first run's clips (``scatter.py``) when given its parts.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import (  # noqa: E402
    N_KEYPOINTS, Variation, active_mode, add_real_noise, load_simulator, mode_params,
    sample_variation, simulate,
)
from truth import (  # noqa: E402
    beat_truth, exact_beat, swim_rates, swim_truth, tip_angles, wave_truth,
)

from trackanno.measure import clipfeatures as cf  # noqa: E402
from trackanno.measure import instantaneous as inst  # noqa: E402
from trackanno.measure import trackseries as ts  # noqa: E402
from trackanno.measure import wavespectra as ws  # noqa: E402

CLIP_S = 0.5                      # seconds per clip
STEP_S = 0.1                      # seconds between clip centres
CONTEXT_S = 1.0                   # seconds of the context family
TRACK_S = 4.0                     # seconds simulated per cell
NOISE_BODY_PX, NOISE_FLAGELLUM_PX = 0.3, 0.6      # the iid model
FRAME_DROP, KEYPOINT_DROP = 0.03, 0.005
CENTERLINE_NODES = 129
CENTERLINE_NOISE_PX = 0.3         # iid model only; assumed, not measured
BEAT_TYPES = {"tip_to_base": "fast", "base_to_tip": "slow", "static": "still"}
# Behaviours of the real project matched to the simulator's beat types.
REAL_CLASS = {"fast": "tip-to-base", "slow": "base-to-tip", "still": "frozen"}

# --------------------------------------------------------------------------- #
# what each column is compared with
# --------------------------------------------------------------------------- #
SIMULATOR, ANGLE, SWIMMING, OUTLINE, KEYPOINTS, INPUT, SAME, NONE = (
    "simulator", "exact angle", "swimming", "exact outline", "exact keypoints", "input",
    "same analysis, exact flagellum", "no true value")
_KIND = {
    **{c: SIMULATOR for c in ("wave_freq_hz", "wave_freq_proximal_hz", "wave_freq_central_hz",
                              "wave_freq_distal_hz", "wave_direction", "wave_flow_direction",
                              "wave_length_px", "wave_freq_drift_hz", "wave_freq_track_sd_hz",
                              "inst_freq_hz", "inst_freq_sd_hz", "inst_direction",
                              "flagellum_len_mean")},
    **{c: ANGLE for c in ("wave_amp_mean", "wave_amp_asym", "wave_amp_integral",
                          "wave_phase_asym", "wave_phase_rsq",
                          "wave_phase_cycles", "wave_phase_slope", "wave_wavelength_px",
                          "wave_wavelength_ratio", "wave_speed_px_s", "wave_static_mean",
                          "wave_static_asym", "wave_static_para", "wave_disp_amp_mean",
                          "wave_disp_amp_max", "wave_disp_amp_tip", "wave_angular_amp",
                          "inst_amp_mean", "inst_amp_asym", "inst_amp_para", "inst_phase_asym",
                          "inst_phase_slope", "inst_wavelength_px",
                          "inst_angle_mean", "inst_angle_sd", "inst_curvature_mean",
                          "tip_angle_std")},
    **{c: SAME for c in ("wave_fit_error", "wave_xy_fit_error",
                         "wave_bad_window", "wave_censored", "wave_resolvable_hz",
                         "wave_window_frames")},
    # Signal over noise: the exact flagellum has no noise, so these have no true value.
    **{c: NONE for c in ("wave_excess", "inst_excess", "inst_confident_frac", "inst_uncertain")},
    **{c: INPUT for c in ("present_frac", "conf_mean", "conf_std", "kpt_conf_mean",
                          "flagellum_complete_frac", "wave_interp_frac")},
    **{c: OUTLINE for c in ("area_mean", "area_std", "aspect_mean", "aspect_std")},
    # The body length is the Head-Base distance, shorter than a bent body's arc, the shape
    # columns read the keypoints, and the chord flow depends on how finely the flagellum is
    # sampled: judged on the clean keypoints.
    **{c: KEYPOINTS for c in ("shape_extent_mean", "shape_extent_std", "shape_pc1_mean",
                              "shape_pc2_mean", "shape_elongation", "body_len_mean",
                              "wave_flow", "wave_flow_coherence")},
}
# Motion columns and the swimming quantity each reads.
SWIM_OF = {**{c: c for c in ("speed_mean", "speed_median", "speed_p90", "net_displacement",
                             "path_length", "straightness", "radius_gyration")},
           "body_rotation_speed": "rotation_abs_mean",
           "body_net_rotation_speed": "net_rotation_abs_mean",
           "body_displacement_per_len": "per_len"}
AGREE = {"wave_direction", "wave_flow_direction", "inst_direction", "wave_bad_window",
         "wave_censored"}
REL = {"wave_freq_hz", "wave_freq_proximal_hz", "wave_freq_central_hz", "wave_freq_distal_hz",
       "inst_freq_hz", "wave_amp_mean", "wave_amp_integral", "inst_amp_mean", "wave_angular_amp",
       "wave_disp_amp_mean", "wave_disp_amp_max", "wave_disp_amp_tip", "wave_wavelength_px",
       "wave_wavelength_ratio", "inst_wavelength_px", "wave_speed_px_s", "wave_length_px",
       "flagellum_len_mean", "body_len_mean", "inst_curvature_mean", "area_mean",
       "shape_extent_mean", "shape_pc1_mean", "shape_pc2_mean"}
LOG = {"wave_wavelength_px", "wave_wavelength_ratio", "inst_wavelength_px", "wave_speed_px_s"}
FEATURES = set(cf.feature_schema()) | set(cf.context_names())
# Power of the pixel in each column's unit, and of the frame in counts, to put an error in the
# real project's units.
PX_POWER = {
    **{c: 1 for c in ("shape_extent_mean", "shape_extent_std", "shape_pc1_mean", "shape_pc2_mean",
                      "body_len_mean", "flagellum_len_mean",
                      "path_length", "net_displacement", "radius_gyration", "wave_disp_amp_max",
                      "wave_disp_amp_mean", "wave_disp_amp_tip", "wave_length_px",
                      "wave_wavelength_px", "inst_wavelength_px", "wave_amp_integral", "speed_mean",
                      "speed_median", "speed_p90", "wave_speed_px_s")},
    "area_mean": 2, "area_std": 2,
    "wave_phase_slope": -1, "inst_phase_slope": -1, "inst_curvature_mean": -1,
}
FRAME_POWER = {"wave_window_frames": 1}
# A column's own real spread holds its own error, which flatters a noisy column. Where the
# per-frame readout measures the same quantity better, its real spread is the yardstick.
YARDSTICK = {"wave_phase_slope": "inst_phase_slope", "wave_wavelength_px": "inst_wavelength_px",
             "wave_amp_mean": "inst_amp_mean", "wave_amp_asym": "inst_amp_asym",
             "wave_phase_asym": "inst_phase_asym"}


# What a row can say: its truth is independent of the pipeline and the simulator varies it at least
# as much as the error (TESTED); independent, but held (nearly) fixed (ERROR_ONLY); the same analysis
# of cleaner input (OWN); or nothing to compare with (NO_TRUTH, and INPUT for what was fed in).
TESTED, ERROR_ONLY, OWN, NO_TRUTH = "tested", "error only", "own analysis", "no truth"
INDEPENDENT = {SIMULATOR, ANGLE, SWIMMING, OUTLINE}
RANGE_TESTED = 1.0           # truth spread over error spread at which a row counts as tested


def _robust_sd(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) if values.size >= 5 else np.nan


def truth_range(got: np.ndarray, want: np.ndarray, err: str, logged: bool) -> float:
    """How far the simulator spreads the truth, in units of the error's spread (both robust; on a
    log scale of the size for relative errors)."""
    both = np.isfinite(got) & np.isfinite(want)
    g, w = got[both], want[both]
    if err == "rel" or logged:
        keep = g * w > 0
        g, w = np.log10(np.abs(g[keep])), np.log10(np.abs(w[keep]))
    spread, error = _robust_sd(w), _robust_sd(g - w)
    if not np.isfinite(spread) or not np.isfinite(error):
        return np.nan
    return spread / error if error > 0 else (np.inf if spread > 0 else 0.0)


def test_of(kind: str, err: str, rng: float) -> str:
    if kind in (SAME, KEYPOINTS):
        return OWN
    if kind not in INDEPENDENT:
        return NO_TRUTH if kind == NONE else INPUT
    if err == "agree":
        return TESTED
    return TESTED if np.isfinite(rng) and rng >= RANGE_TESTED else ERROR_ONLY


def frames_of(seconds: float, fps: float) -> int:
    return int(round(seconds * fps))


def to_real_units(column: str, fps: float, um_per_px: float, real_fps: float,
                  real_um_per_px: float) -> float:
    """The factor that puts an error in ``column`` into the real project's units."""
    base = column.removeprefix(cf.CONTEXT_PREFIX)
    return ((um_per_px / real_um_per_px) ** PX_POWER.get(base, 0)
            * (real_fps / fps) ** FRAME_POWER.get(base, 0))


def kind_of(column: str) -> str:
    base = column.removeprefix(cf.CONTEXT_PREFIX)
    if base in SWIM_OF:
        return SWIMMING
    return _KIND.get(base, NONE)


def error_kind(column: str) -> str:
    base = column.removeprefix(cf.CONTEXT_PREFIX)
    return "agree" if base in AGREE else "rel" if base in REL else "abs"


# --------------------------------------------------------------------------- #
# simulating and measuring
# --------------------------------------------------------------------------- #
def pose_config(folder: Path, fps: float):
    """A project config with the 8-node skeleton and the context family on, over CONTEXT_S."""
    from trackanno.config import load_config
    from trackanno.project import create_project, write_config

    names = ["Head", "Base"] + [f"Flag{i}" for i in range(1, 6)] + ["Tip"]
    path = folder / "validation_project" / "config.yaml"
    if not path.exists():
        path = create_project(folder / "validation_project")
        write_config(path, {"detection.task": "pose", "suggest.context_frames": 100},
                     keypoints={"nodes": names, "edges": [[names[i], names[i + 1]]
                                                          for i in range(len(names) - 1)]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = load_config(path)
    return replace(cfg, suggest=replace(cfg.suggest, context_frames=frames_of(CONTEXT_S, fps)))


def centerline_config(cfg):
    nodes = ["Head", "Base"] + [f"C{i}" for i in range(1, CENTERLINE_NODES - 1)] + ["Tip"]
    return replace(cfg, keypoints=replace(cfg.keypoints, nodes=nodes, edges=[]),
                   centerline=replace(cfg.centerline, enabled=True))


def iid_noise(track: pd.DataFrame, body_px: float, flagellum_px: float, seed: int) -> pd.DataFrame:
    """Gaussian jitter on every node: ``body_px`` on Head and Base, ``flagellum_px`` on the rest."""
    rng = np.random.default_rng(seed)
    noisy = track.copy()
    n_nodes = sum(1 for c in track.columns if c.startswith("kp_x_"))
    for k in range(n_nodes):
        sigma = body_px if k < 2 else flagellum_px
        for axis in ("x", "y"):
            noisy[f"kp_{axis}_{k}"] = track[f"kp_{axis}_{k}"] + rng.normal(0.0, sigma, len(track))
    return noisy


def degrade(clean: pd.DataFrame, seed: int, noise: str, fps: float) -> pd.DataFrame:
    """Keypoint error (iid or as measured on real cells), box jitter, random confidences, dropped
    flagellum keypoints and dropped frames."""
    rng = np.random.default_rng(seed + 1)
    noisy = (add_real_noise(clean, seed, fps) if noise == "real"
             else iid_noise(clean, NOISE_BODY_PX, NOISE_FLAGELLUM_PX, seed))
    jitter = rng.normal(0.0, NOISE_BODY_PX, (len(noisy), 2))
    for i, (a, b) in enumerate((("x1", "x2"), ("y1", "y2"))):
        noisy[a] = noisy[a] + jitter[:, i]
        noisy[b] = noisy[b] + jitter[:, i]
    noisy["conf"] = rng.uniform(0.4, 1.0, len(noisy))
    n_nodes = sum(1 for c in noisy.columns if c.startswith("kp_x_"))
    for k in range(n_nodes):
        noisy[f"kp_c_{k}"] = rng.uniform(0.3, 1.0, len(noisy))
    for k in range(2, n_nodes):
        gone = rng.random(len(noisy)) < KEYPOINT_DROP
        for col in (f"kp_x_{k}", f"kp_y_{k}", f"kp_c_{k}"):
            noisy.loc[gone, col] = np.nan
    keep = rng.random(len(noisy)) >= FRAME_DROP
    keep[:2] = keep[-2:] = True
    return noisy[keep].reset_index(drop=True)


def centerline_track(clean: pd.DataFrame, state: dict) -> pd.DataFrame:
    """The noise-free track a centerline model writes: Head, then nodes evenly spaced along the
    exact flagellum."""
    nodes = []
    for flag in state["flagellum"]:
        arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(flag, axis=0).T))]
        at = np.linspace(0.0, arc[-1], CENTERLINE_NODES)
        nodes.append(np.column_stack([np.interp(at, arc, flag[:, 0]),
                                      np.interp(at, arc, flag[:, 1])]))
    xy = np.concatenate([clean[["kp_x_0", "kp_y_0"]].to_numpy(float)[:, None, :],
                         np.asarray(nodes)], axis=1)
    columns = {c: clean[c].to_numpy() for c in ("frame", "track_id", "x1", "y1", "x2", "y2", "conf")}
    for k in range(xy.shape[1]):
        columns[f"kp_x_{k}"], columns[f"kp_y_{k}"] = xy[:, k, 0], xy[:, k, 1]
        columns[f"kp_c_{k}"] = np.ones(len(clean))
    return pd.DataFrame(columns)


def input_truth(noisy: pd.DataFrame, lo: int, hi: int) -> dict:
    """What the degraded track holds over frames [lo, hi)."""
    rows = noisy[(noisy.frame >= lo) & (noisy.frame < hi)]
    chain = rows[[f"kp_x_{k}" for k in range(1, N_KEYPOINTS)]]
    kc = rows[[f"kp_c_{k}" for k in range(N_KEYPOINTS)]].to_numpy(float)
    return {"present_frac": len(rows) / (hi - lo),
            "flagellum_complete_frac": chain.notna().all(axis=1).sum() / (hi - lo),
            "conf_mean": rows.conf.mean(), "conf_std": rows.conf.std(ddof=0),
            "kpt_conf_mean": np.nanmean(kc)}


def motion_truth(state, speed, omega, lo, hi, noisy, clean_row: dict, body_len: float,
                 prefix: str = "") -> dict:
    """The motion, outline and input columns over frames [lo, hi), keyed ``prefix + column``."""
    swim = swim_truth(state, speed, omega, lo, hi)
    swim["per_len"] = swim["net_displacement"] / body_len
    out = {}
    for column, quantity in SWIM_OF.items():
        out[prefix + column] = swim.get(quantity, np.nan)
    for column, value in input_truth(noisy, lo, hi).items():
        out[prefix + column] = value
    for column, kind in _KIND.items():
        if kind in (OUTLINE, KEYPOINTS):
            out[prefix + column] = clean_row.get(prefix + column, np.nan)
    return out


def wave_windows(sl, p, state, noisy, fps: float, frames: int, window: int, hop: int) -> pd.DataFrame:
    """Every production window's wave_* truth, indexed by its centre as the spectral series is."""
    theta, s, length = state["theta"], state["s"], state["flagellum_len_px"]
    sign = -1.0 if np.median(theta[:, s <= ws.LENGTH_SHARE].mean(axis=1)) < 0 else 1.0
    head_base = state["head_base_px"]
    clock, rate = state["beat_time"], state["beat_rate"]
    complete = np.zeros(frames, bool)
    chain = noisy[[f"kp_x_{k}" for k in range(N_KEYPOINTS)]].notna().all(axis=1).to_numpy()
    complete[noisy.frame.to_numpy(int)[chain]] = True
    m = int(window)
    starts = ws._slice_starts(frames, m, hop)
    rows, centres = [], []
    for start in starts:
        lo, hi = int(start), int(start) + m
        mode = active_mode(sl, p, clock[lo], clock[hi - 1])
        out = {c: np.nan for c in ws.SERIES_COLUMNS}
        # The dropped frames, bridged as the pipeline bridges them.
        block, bridged, _ = ws._good_frame_range(~complete[lo:hi])
        out["wave_interp_frac"] = bridged / block.size if block.size else np.nan
        if mode is not None:
            freq, lam_um = mode_params(sl, p, mode)
            beating = mode in ("tip_to_base", "base_to_tip")
            e = exact_beat(theta[lo:hi], s, length, fps, freq if beating else np.nan,
                           ws.N_SAMPLES, sign, clock[lo:hi] - clock[lo])
            same = wave_truth(theta[lo:hi], s, length, head_base[lo:hi], fps)
            for c in ("wave_fit_error", "wave_xy_fit_error", "wave_excess",
                      "wave_bad_window", "wave_censored", "wave_resolvable_hz",
                      "wave_window_frames"):
                out[c] = same.get(c, np.nan)
            out.update(wave_static_mean=e["static_mean"], wave_static_asym=e["static_asym"],
                       wave_static_para=e["static_para"], wave_angular_amp=e["angular_amp"],
                       wave_disp_amp_mean=e["disp_mean"], wave_disp_amp_max=e["disp_max"],
                       wave_disp_amp_tip=e["disp_tip"], wave_amp_mean=e["amp_mean"],
                       wave_amp_asym=e["amp_asym"],
                       wave_amp_integral=e["amp_integral"], wave_length_px=length)
            if beating:
                direction = -1.0 if mode == "tip_to_base" else 1.0
                for c in ("wave_freq_hz", "wave_freq_proximal_hz", "wave_freq_central_hz",
                          "wave_freq_distal_hz"):
                    out[c] = freq * float(rate[lo:hi].mean())
                out.update(wave_phase_asym=e["phase_asym"],
                           wave_phase_rsq=e["phase_rsq"], wave_phase_cycles=e["phase_cycles"],
                           wave_phase_slope=e["phase_slope"], wave_wavelength_px=e["wavelength"],
                           wave_wavelength_ratio=e["wavelength"] / length,
                           wave_flow_direction=direction)
        rows.append(out)
        centres.append(int(start) + m // 2)
    table = pd.DataFrame(rows, index=pd.Index(centres, name="frame"))
    # Over the windows the pipeline keeps: not censored, not bad.
    kept = (table["wave_censored"] != 1.0) & (table["wave_bad_window"] != 1.0)
    steady = table["wave_freq_hz"].where(kept)
    table["wave_freq_drift_hz"] = ws._local_spread(steady.to_numpy(float), max(1, m // hop))
    if steady.notna().sum() >= 3:
        table["wave_freq_track_sd_hz"] = float(steady.dropna().std(ddof=1))
    return table


def clip_wave_truth(table: pd.DataFrame, lo: int, hi: int, mode: str, freq: float) -> dict:
    """The clip's wave_* truths, pooled over its windows as the feature table pools them."""
    out = ws.WindowSource(table).at(lo, hi)
    if mode in ("tip_to_base", "base_to_tip"):
        direction = -1.0 if mode == "tip_to_base" else 1.0
        out["wave_direction"] = direction
        out["wave_flow_direction"] = direction
        out["wave_speed_px_s"] = (direction * out.get("wave_wavelength_px", np.nan)
                                  * out.get("wave_freq_hz", freq))
    else:
        for c in ("wave_direction", "wave_flow_direction", "wave_speed_px_s"):
            out[c] = np.nan
    return {k: v for k, v in out.items() if k.startswith("wave_")}


def clip_inst_truth(state, lo: int, hi: int, mode: str, freq: float, fps: float,
                    exact_series: pd.DataFrame) -> dict:
    theta, s, length = state["theta"], state["s"], state["flagellum_len_px"]
    sign = -1.0 if np.median(theta[:, s <= ws.LENGTH_SHARE].mean(axis=1)) < 0 else 1.0
    beating = mode in ("tip_to_base", "base_to_tip")
    clock, rate = state["beat_time"][lo:hi], state["beat_rate"][lo:hi]
    e = exact_beat(theta[lo:hi], s, length, fps, freq if beating else np.nan, inst.N_POINTS, sign,
                   clock - clock[0])
    same = inst.window_values(exact_series, lo, hi)
    out = {"inst_amp_mean": e["amp_mean"], "inst_amp_asym": e["amp_asym"],
           "inst_amp_para": e["amp_para"], "inst_angle_mean": e["angle_mean"],
           "inst_angle_sd": e["angle_sd"], "inst_curvature_mean": e["curvature"],
           "inst_excess": same.get("inst_excess", np.nan),
           "inst_confident_frac": same.get("inst_confident_frac", np.nan),
           "tip_angle_std": float(np.std(tip_angles(theta[lo:hi], s)))}
    if beating:
        # The frequency over the clip's frames, summarised as the per-frame readout summarises it.
        out.update(inst_freq_hz=freq * float(np.median(rate)),
                   inst_freq_sd_hz=freq * float(np.std(rate)),
                   inst_direction=-1.0 if mode == "tip_to_base" else 1.0,
                   inst_phase_asym=e["phase_asym"],
                   inst_phase_slope=e["phase_slope"], inst_wavelength_px=e["wavelength"])
    return out


def measure_cell(sl, cfg, cfg_line, seed: int, opts,
                 keep: dict | None = None) -> tuple[list[dict], pd.DataFrame]:
    """One cell's clip rows and per-frame rows; ``keep`` receives its tracks, state and clips."""
    fps, um = float(opts.fps), float(opts.pixel_size_um)
    frames = int(opts.frames) if opts.frames else frames_of(TRACK_S, fps)
    rng = np.random.default_rng(seed)
    if opts.fast:
        p = sl.sample_random_parasite(rng, (2000, 2000), force_beat_mode="tip_to_base")
        p.tip_to_base_frequency = float(np.random.default_rng(seed + 3).uniform(*opts.fast))
        p.mode_switch_rate = 0.0          # stay tip-to-base; static cells give no clips below
    else:
        p = sl.sample_random_parasite(rng, (2000, 2000))
    if opts.turn:
        spin = np.random.default_rng(seed + 4).uniform(-opts.turn, opts.turn, 2)
        p.tip_to_base_angular_velocity, p.base_to_tip_angular_velocity = map(float, spin)
    p.n_flagellum_keypoints = 5
    if p.mode_switch_rate > 0:
        p.mode_schedule = sl.generate_mode_schedule(p, frames / fps, rng)
    vary = sample_variation(np.random.default_rng(seed + 5)) if opts.vary else Variation()
    clean, state = simulate(sl, p, fps, frames, um, traces=opts.centerline or keep is not None,
                            vary=vary)
    state["fps"] = fps
    noisy = degrade(clean, seed, opts.noise, fps)
    state["head_base_px"] = np.hypot(clean.kp_x_1 - clean.kp_x_0,
                                     clean.kp_y_1 - clean.kp_y_0).to_numpy(float)
    tracks = {"clean": (clean, cfg, None), "noisy": (noisy, cfg, None)}
    if opts.centerline:
        line = centerline_track(clean, state)
        line_noisy = (add_real_noise(line, seed + 2, fps) if opts.noise == "real"
                      else iid_noise(line, CENTERLINE_NOISE_PX, CENTERLINE_NOISE_PX, seed + 2))
        line_noisy = line_noisy[line_noisy.frame.isin(noisy.frame)].reset_index(drop=True)
        tracks["line"] = (line_noisy, cfg_line, um)
    if keep is None:
        for key in ("flagellum", "body_spine"):
            state.pop(key, None)

    window, hop = int(cfg.spectral.window), int(cf.SPECTRAL_HOP)
    half = window // 2
    clip_half, step = frames_of(CLIP_S / 2, fps), max(1, frames_of(STEP_S, fps))
    first_c = int(np.ceil((clip_half + half) / step) * step)
    centres = list(range(first_c, frames - (window - half) - clip_half + 1, step))
    clips = [(c - clip_half, c + clip_half) for c in centres]
    if keep is not None:
        keep.update(clean=clean, noisy=noisy, state=state, clips=clips)
    measured = {kind: cf.window_features(track.sort_values("frame"), conf, fps, clips, um_per_px=u)
                for kind, (track, conf, u) in tracks.items()}

    speed, omega = swim_rates(state, fps)
    table = wave_windows(sl, p, state, noisy, fps, frames, window, hop)
    exact_series = beat_truth(state["theta"], state["s"], state["flagellum_len_px"],
                              state["head_base_px"], fps)
    length, head_base = state["flagellum_len_px"], state["head_base_px"]
    rows = []
    for i, (lo, hi) in enumerate(clips):
        mode = active_mode(sl, p, vary.beat_time((lo - half) / fps),
                           vary.beat_time((hi + half) / fps))
        if mode is None or (opts.fast and mode != "tip_to_base"):
            continue
        freq, lam_um = mode_params(sl, p, mode)
        beating = mode in BEAT_TYPES and mode != "static"
        rate = float(state["beat_rate"][lo:hi].mean())
        two = getattr(p, f"{mode}_secondary_amplitude", 0.0) if beating else 0.0
        ratio = getattr(p, f"{mode}_secondary_frequency_ratio", 1.0) if beating else 1.0
        row = {"seed": seed, "centre": (lo + hi) // 2, "beat": BEAT_TYPES.get(mode, mode),
               "freq": freq * rate, "noise": opts.noise,
               "cycles": freq * rate * window / fps if beating else np.nan,
               "wavelength_segments": lam_um * state["ppum"] / (length / 6.0) if beating else np.nan,
               "two_frequencies": bool(two > 0 and ratio != 1.0),
               "turning": float(np.abs(omega[lo:hi]).mean()),
               "warp": vary.warp, "bend": vary.bend, "freq_mod": vary.freq_mod}
        for kind in tracks:
            for column, value in measured[kind][i].items():
                if column.startswith(("wave_", "inst_")) or column in ts.feature_names() \
                        or column.startswith(cf.CONTEXT_PREFIX):
                    row[f"{kind}:{column}"] = value
        true = {}
        true.update(clip_wave_truth(table, lo, hi, mode, freq))
        true.update(clip_inst_truth(state, lo, hi, mode, freq, fps, exact_series))
        if row["two_frequencies"]:
            true["inst_freq_sd_hz"] = np.nan        # two beats at once have no one frequency
        clean_row = measured["clean"][i]
        # The body length is the Head-Base distance, which a bent body makes shorter than its arc.
        body_len = float(head_base[lo:hi].mean())
        true.update(motion_truth(state, speed, omega, lo, hi, noisy, clean_row, body_len))
        c_lo, c_hi = cf._context_span(0, frames, lo, hi, int(cfg.suggest.context_frames))
        true.update({k: v for k, v in motion_truth(state, speed, omega, c_lo, c_hi, noisy, clean_row,
                                                   float(head_base[c_lo:c_hi].mean()),
                                                   cf.CONTEXT_PREFIX).items()
                     if k in clean_row})
        true.update(flagellum_len_mean=length)
        for column, value in true.items():
            if column in FEATURES and kind_of(column) != NONE:
                row["true:" + column] = value
        rows.append(row)
    return rows, frame_rows(sl, p, state, seed, noisy, clean, cfg, fps, speed, omega)


def frame_rows(sl, p, state, seed, noisy, clean, cfg, fps, speed, omega) -> pd.DataFrame:
    """Per frame: the rate series beside the swimming."""
    n = len(speed)
    out = pd.DataFrame({"seed": seed, "frame": np.arange(n), "swim_speed": speed,
                        "swim_omega": omega})
    states = [sl._get_active_mode_blend(p, tb) for tb in state["beat_time"][:n]]
    out["beat"] = [BEAT_TYPES.get(a, "blend") if blend == 0.0 else "blend" for a, _b, blend in states]
    for kind, track in (("clean", clean), ("noisy", noisy)):
        series = ts.build_series(track, cfg, fps, 0, n)
        for col in ("speed", "body_rotation"):
            out[f"{kind}:{col}"] = series[col].to_numpy(float)
    return out


def run_cells(job) -> tuple[list[dict], pd.DataFrame]:
    simulator, out, seed, opts = job
    warnings.simplefilter("ignore")
    cfg = pose_config(out, float(opts.fps))
    return measure_cell(load_simulator(simulator), cfg, centerline_config(cfg), seed, opts)


def simulate_main(args) -> int:
    warnings.simplefilter("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pose_config(out, float(args.fps))
    jobs = [(args.simulator, out, seed, args)
            for seed in range(args.first_seed, args.first_seed + args.cells)]
    started = time.time()
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers) as pool:
            cells = list(pool.map(run_cells, jobs))
    else:
        cells = [run_cells(job) for job in jobs]
    clips = pd.DataFrame([r for rows, _ in cells for r in rows])
    for key in ("fps", "pixel_size_um", "centerline", "fast", "turn", "vary"):
        clips[key] = str(getattr(args, key))
    clips.to_parquet(out / "clips.parquet")
    pd.concat([f for _, f in cells], ignore_index=True).to_parquet(out / "frames.parquet")
    print(f"{len(clips)} clips from {args.cells} cells in {time.time() - started:.0f} s -> {out}")
    return 0


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #
def concordance(got: np.ndarray, want: np.ndarray) -> float:
    """Lin's concordance correlation: 1 only when every value equals its truth."""
    if got.size < 3:
        return np.nan
    cov = np.mean((got - got.mean()) * (want - want.mean()))
    den = got.var() + want.var() + (got.mean() - want.mean()) ** 2
    return float(2 * cov / den) if den > 0 else np.nan


def _stats(got: np.ndarray, want: np.ndarray, kind: str, logged: bool) -> dict:
    both = np.isfinite(got) & np.isfinite(want)
    g, w = got[both], want[both]
    if kind == "agree":
        return {"right": float((g == w).mean()) if g.size else np.nan}
    err = g / w - 1 if kind == "rel" else g - w
    good = np.isfinite(err)
    if not good.any():
        return {"bias": np.nan, "p90": np.nan, "ccc": np.nan}
    if logged:
        g, w = np.log10(np.abs(g) + 1e-12), np.log10(np.abs(w) + 1e-12)
    return {"bias": float(np.median(err[good])), "p90": float(np.quantile(np.abs(err[good]), 0.9)),
            "ccc": concordance(g, w)}


def _real_spread(real: pd.DataFrame | None) -> dict:
    """Robust spread (IQR / 1.349) of each real feature within each behaviour."""
    if real is None:
        return {}
    out = {}
    for beat, behaviour in REAL_CLASS.items():
        sub = real[real.behaviour == behaviour]
        for column in sub.columns:
            if pd.api.types.is_numeric_dtype(sub[column]):
                q = sub[column].quantile([0.25, 0.75])
                out[(column, beat)] = float((q.iloc[1] - q.iloc[0]) / 1.349)
    return out


def summarise(clips: pd.DataFrame, real: pd.DataFrame | None, boot: int = 200) -> pd.DataFrame:
    spread = _real_spread(real)
    fps, um = float(clips.fps.iloc[0]), float(clips.pixel_size_um.iloc[0])
    real_fps = float(real["_fps"].iloc[0]) if real is not None else fps
    real_um = float(real["_um_per_px"].iloc[0]) if real is not None else um
    sources = [k for k in ("noisy", "clean", "line") if any(c.startswith(k + ":") for c in clips)]
    # Only the columns the pipeline still has, so older runs merge as they would now.
    features = sorted(({c.split(":", 1)[1] for c in clips if c.startswith("true:")} |
                       {c.split(":", 1)[1] for c in clips if c.startswith("noisy:")}) & FEATURES)
    resolvable = (clips.cycles >= 2.5) & (clips.wavelength_segments >= 2.5)
    rng = np.random.default_rng(0)
    rows = []
    for feature in features:
        kind, err = kind_of(feature), error_kind(feature)
        for beat in ("fast", "slow", "still"):
            for subset, mask in (("all", clips.beat == beat),
                                 ("resolvable", (clips.beat == beat) & resolvable)):
                if subset == "resolvable" and (beat == "still"
                                               or not feature.startswith(("wave_", "inst_"))):
                    continue
                d = clips[mask]
                want = d.get("true:" + feature)
                entry = {"feature": feature, "truth": kind, "error": err, "beat": beat,
                         "subset": subset, "clips": int(mask.sum()),
                         "cells": int(d.seed.nunique())}
                if want is None or not want.notna().any():
                    if kind == NONE:
                        entry["test"] = NO_TRUTH
                    rows.append(entry)
                    continue
                w = want.to_numpy(float)
                entry["median_true"] = float(np.nanmedian(w))
                for source in sources:
                    # What was fed in is the degraded track's, and the shape truths the 8 nodes'.
                    if (kind == INPUT and source != "noisy") or (kind == KEYPOINTS and source == "line"):
                        continue
                    got = d.get(f"{source}:{feature}")
                    if got is None:
                        continue
                    g = got.to_numpy(float)
                    stats = _stats(g, w, err, feature in LOG)
                    if source == "noisy" and err != "agree":
                        stats["range"] = truth_range(g, w, err, feature in LOG)
                    entry.update({f"{source}_{k}": v for k, v in stats.items()})
                    entry[f"{source}_missing"] = float(np.mean(~np.isfinite(g[np.isfinite(w)])))
                g = d[f"noisy:{feature}"].to_numpy(float) if f"noisy:{feature}" in d else None
                if g is not None and boot and err != "agree":
                    seeds = d.seed.to_numpy()
                    cells = np.unique(seeds)
                    index = {c: np.flatnonzero(seeds == c) for c in cells}
                    draws = []
                    for _ in range(boot):
                        pick = np.concatenate([index[c] for c in rng.choice(cells, cells.size)])
                        draws.append(_stats(g[pick], w[pick], err, feature in LOG))
                    for key in ("p90", "ccc"):
                        vals = np.array([d_[key] for d_ in draws], float)
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            entry[f"noisy_{key}_lo"], entry[f"noisy_{key}_hi"] = np.quantile(vals, [0.05, 0.95])
                entry["test"] = test_of(kind, err, entry.get("noisy_range", np.nan))
                ref = YARDSTICK.get(feature, feature)
                if g is not None and err != "agree" and (ref, beat) in spread:
                    both = np.isfinite(g) & np.isfinite(w)
                    e = (g[both] - w[both]) * to_real_units(feature, fps, um, real_fps, real_um)
                    if e.size >= 5:
                        sd_err = 1.4826 * np.median(np.abs(e - np.median(e)))
                        sd_real = spread[(ref, beat)]
                        entry["error_sd"], entry["real_sd"] = float(sd_err), sd_real
                        entry["yardstick"] = ref
                        entry["reliability"] = 1.0 - (sd_err / sd_real) ** 2 if sd_real > 0 else np.nan
                        # The robust spread ignores rare gross errors: count them apart.
                        entry["off"] = float(np.mean(np.abs(e) > sd_real)) if sd_real > 0 else np.nan
                        # How much of the real spread the simulated truth spans.
                        span = _robust_sd(w * to_real_units(feature, fps, um, real_fps, real_um))
                        entry["coverage"] = span / sd_real if sd_real > 0 else np.nan
                rows.append(entry)
    return pd.DataFrame(rows)


def _cell(value, kind: str, pct: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    if kind == "rel" or pct:
        return f"{value:+.1%}" if not pct else f"{value:.1%}"
    return f"{value:+.3g}"


def truth_section(table: pd.DataFrame) -> list[str]:
    """Every feature sorted by what its truth can say, per beat type with a beat."""
    if "test" not in table:
        return []
    rows = table[table.beat.isin(("fast", "slow"))
                 & ~table.feature.str.startswith(cf.CONTEXT_PREFIX)]
    tests = rows.pivot_table(index=["feature", "beat"], columns="subset", values="test",
                             aggfunc="first")
    found: dict[str, dict[str, list[str]]] = {}
    for (feature, beat), r in tests.iterrows():
        test, res = r.get("all"), r.get("resolvable")
        if test == ERROR_ONLY and res == TESTED:
            test, beat = TESTED, f"{beat}, resolvable"
        if isinstance(test, str):
            found.setdefault(test, {}).setdefault(feature, []).append(beat)

    def listed(test: str) -> str:
        items = found.get(test, {})
        return ", ".join(f if b == ["fast", "slow"] else f"{f} ({'; '.join(b)})"
                         for f, b in sorted(items.items()))

    lines = ["## What has a truth", "",
             "Per beat type, judged on the fast and slow clips, or on their resolvable waves "
             "where marked. Still cells hold every beat value at 0, so their rows show the error "
             "size only. Context columns follow their own columns.", "",
             f"- Tested, against a truth independent of the pipeline that the simulator varies at "
             f"least as much as the error: {listed(TESTED) or '-'}.",
             f"- Error size only, the truth is independent but the simulator holds it too fixed: "
             f"{listed(ERROR_ONLY) or '-'}.",
             f"- Own analysis, the truth is the same analysis of the exact flagellum or the "
             f"noise-free keypoints, so the row shows what noise does, not whether the value is "
             f"right: {listed(OWN) or '-'}.",
             f"- No truth: {listed(NO_TRUTH) or '-'}; what was fed in: {listed(INPUT) or '-'}.", ""]
    return lines


def markdown(table: pd.DataFrame, clips: pd.DataFrame, frames: pd.DataFrame) -> str:
    lines = ["# Accuracy of every clip feature", "",
             f"{len(clips)} clips of {CLIP_S:g} s from {describe(clips)}. "
             "Measured with jitter and dropouts unless marked; clean = noise-free keypoints; "
             "line = a centerline track. Bias: median error (rel = measured / true - 1). p90: "
             "90th percentile of the absolute error, with its 5-95% interval over resampled cells. "
             "CCC: Lin's concordance with the truth over the clips of that beat type. R: share of "
             "the real within-behaviour spread not taken up by the error (1 - (error sd / real "
             "sd)^2, both robust, so rare gross errors do not show). Off: share of clips whose "
             "error exceeds the real within-behaviour sd. Both put the error in the real clips' "
             "units first, and judge a wave_* column by the real spread of its inst_* counterpart "
             "where there is one. Resolvable: at least 2.5 beat cycles in the spectral window and "
             "a wavelength of at least 2.5 keypoint spacings. Range: the spread of the truth over "
             "the spread of the error (robust; log scale for relative errors); below "
             f"{RANGE_TESTED:g} the simulator holds the value too fixed to test it, so the row "
             "shows the error size only and no CCC. Sim/real: the spread of the truth over the "
             "real within-behaviour spread.",
             ""]
    lines += truth_section(table)
    group_of = lambda f: cf.group_of(f) or "other"  # noqa: E731
    for group in ("beat", "waveform", "kinematic", "pose", "context", "other"):
        part = table[table.feature.map(group_of) == group]
        if part.empty:
            continue
        lines += [f"## {group}", "",
                  "| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | "
                  "range | CCC [5-95%] | sim/real | R | off | missing |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in part.itertuples(index=False):
            d = r._asdict()
            beat = r.beat if r.subset == "all" else f"{r.beat}, resolvable"
            if d.get("median_true") is None or not np.isfinite(d.get("median_true", np.nan)):
                lines.append(f"| {r.feature} | {r.truth} | {beat} | {r.cells} | - | | | | | | | | |")
                continue
            if r.error == "agree":
                lines.append(f"| {r.feature} | {r.truth} | {beat} | {r.cells} | | "
                             f"{_cell(d.get('noisy_right'), '', True)} right "
                             f"({_cell(d.get('clean_right'), '', True)}) | | | | | | | "
                             f"{_cell(d.get('noisy_missing'), '', True)} |")
                continue
            p90 = (lambda v: "-" if not np.isfinite(v)
                   else f"{v:.1%}" if r.error == "rel" else f"{v:.3g}")
            ci = (lambda k: f"[{p90(d[k + '_lo'])}-{p90(d[k + '_hi'])}]"
                  if np.isfinite(d.get(k + "_lo", np.nan)) else "")
            cci = (f"[{d['noisy_ccc_lo']:.2f}-{d['noisy_ccc_hi']:.2f}]"
                   if np.isfinite(d.get("noisy_ccc_lo", np.nan)) else "")
            ccc = d.get("noisy_ccc", np.nan)
            rel, off = d.get("reliability", np.nan), d.get("off", np.nan)
            rng, cover = d.get("noisy_range", np.nan), d.get("coverage", np.nan)
            only = d.get("test") == ERROR_ONLY
            shown_ccc = "-" if only or not np.isfinite(ccc) else f"{ccc:.2f} {cci}"
            shown_rng = ("-" if d.get("test") not in (TESTED, ERROR_ONLY) or not np.isfinite(rng)
                         else (f"{rng:.2g}" + (" (error only)" if only else "")))
            lines.append(
                f"| {r.feature} | {r.truth} | {beat} | {r.cells} | {d['median_true']:.3g} | "
                f"{_cell(d.get('noisy_bias'), r.error)} ({_cell(d.get('clean_bias'), r.error)}) | "
                f"{p90(d.get('noisy_p90', np.nan))} {ci('noisy_p90')} | {shown_rng} | "
                f"{shown_ccc} | {f'{cover:.2f}' if np.isfinite(cover) else '-'} | "
                + (f"{rel:.2f} | {off:.1%} |" if np.isfinite(rel) else "- | - |")
                + f" {_cell(d.get('noisy_missing'), '', True)} |")
        lines.append("")
    lines += ["## Per-frame rates against the swimming", "",
              "| series | beat | frames | with a value | median abs true | median error | p90 abs | "
              "correlation |", "|---|---|---|---|---|---|---|---|"]
    for col, truth in (("speed", "swim_speed"), ("body_rotation", "swim_omega")):
        for beat in ("fast", "slow", "still"):
            f = frames[frames.beat == beat]
            if f.empty:
                lines.append(f"| {col} | {beat} | 0 | - | - | - | - | - |")
                continue
            got, want = f[f"noisy:{col}"], f[truth]
            both = got.notna() & want.notna()
            e = got[both] - want[both]
            corr = float(np.corrcoef(got[both], want[both])[0, 1]) if both.sum() > 2 else np.nan
            cells = [format(v, spec) if np.isfinite(v) else "-" for v, spec in (
                (both.mean(), ".2f"), (want.abs().median(), ".3g"), (e.median(), ".3g"),
                (e.abs().quantile(0.9), ".3g"), (corr, ".2f"))]
            lines.append(f"| {col} | {beat} | {len(f)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


EXCESS_BINS = (0.0, 3.0, 5.0, 10.0, 30.0, np.inf)


def confidence_markdown(clips: pd.DataFrame, real: pd.DataFrame | None) -> str:
    """How the confidence columns sort right from wrong frequencies, and where real clips fall."""
    beating = clips[clips.beat.isin(("fast", "slow"))]

    def within(d: pd.DataFrame, column: str) -> pd.Series:
        g, w = d[f"noisy:{column}"], d[f"true:{column}"]
        return (g / w - 1).abs() <= 0.1           # a missing value counts as wrong

    def share(mask: pd.Series) -> str:
        return f"{mask.mean():.0%}" if len(mask) else "-"

    real_of = {} if real is None else {
        name: real[real.behaviour == REAL_CLASS[beat]] for beat, name in (("slow", "base-to-tip"),
                                                                           ("fast", "tip-to-base"))}
    lines = ["## Confidence", "",
             "`inst_freq_hz` within 10% and direction right by `inst_excess` (simulated beating "
             "clips), and where real clips fall:", "",
             "| " + " | ".join(["`inst_excess`", "clips", "within 10%", "direction right"]
                              + [f"real {n}" for n in real_of]) + " |",
             "|---|---|---|---|" + "---|" * len(real_of)]
    excess = beating["noisy:inst_excess"]
    for lo, hi in zip(EXCESS_BINS[:-1], EXCESS_BINS[1:]):
        d = beating[(excess >= lo) & (excess < hi)]
        label = f"{lo:g} or more" if not np.isfinite(hi) else f"below {hi:g}" if lo == 0 else f"{lo:g} to {hi:g}"
        right = d["noisy:inst_direction"] == d["true:inst_direction"]
        reals = [share((r.inst_excess >= lo) & (r.inst_excess < hi)) for r in real_of.values()]
        lines.append("| " + " | ".join([label, str(len(d)), share(within(d, "inst_freq_hz")),
                                        share(right), *reals]) + " |")
    lines += ["", "| gate | beat | clips | within 10% | real clips passing |", "|---|---|---|---|---|"]
    gates = (("`wave_excess` 8 or more", "wave_freq_hz", lambda d: d["wave_excess"] >= 8),
             ("`inst_confident_frac` above 0", "inst_freq_hz", lambda d: d["inst_confident_frac"] > 0),
             ("`inst_uncertain` 0", "inst_freq_hz", lambda d: d["inst_uncertain"] == 0))
    for label, column, gate in gates:
        for beat in ("fast", "slow"):
            d = beating[beating.beat == beat]
            passed = gate(d.rename(columns=lambda c: c.removeprefix("noisy:")))
            r = real_of.get({"fast": "tip-to-base", "slow": "base-to-tip"}[beat])
            lines.append(f"| {label} | {beat} | {int(passed.sum())} | "
                         f"{share(within(d[passed], column))} (failing: "
                         f"{share(within(d[~passed], column))}) | "
                         f"{share(gate(r)) if r is not None else '-'} |")
    return "\n".join(lines) + "\n"


def merge_main(args) -> int:
    parts = Path(args.parts)
    clips = pd.concat([pd.read_parquet(p) for p in sorted(parts.rglob("clips.parquet"))],
                      ignore_index=True)
    frames = pd.concat([pd.read_parquet(p) for p in sorted(parts.rglob("frames.parquet"))],
                       ignore_index=True)
    setup = ["noise", "fps", "pixel_size_um", "fast", "turn", "vary"]
    mixed = [c for c in setup if c in clips and clips[c].nunique() > 1]
    if mixed:
        raise SystemExit(f"{parts} mixes configurations ({', '.join(mixed)}); merge each alone")
    real = read_real(args.real) if args.real else None
    table = summarise(clips, real, boot=args.boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "accuracy.csv", index=False)
    (out / "setup.txt").write_text(describe(clips), encoding="utf-8", newline="\n")
    (out / "accuracy.md").write_text(markdown(table, clips, frames) + "\n"
                                     + confidence_markdown(clips, real), encoding="utf-8",
                                     newline="\n")
    print(f"{len(clips)} clips, {clips.seed.nunique()} cells -> {out / 'accuracy.md'}")
    return 0


def read_real(path) -> pd.DataFrame:
    """The real clip features (validation/real_table.py), with their frame rate and pixel size."""
    real = pd.read_parquet(path)
    missing = [c for c in ("behaviour", "_fps", "_um_per_px", "_clip_s") if c not in real]
    if missing:
        raise SystemExit(f"{path} has no {', '.join(missing)}; build it with validation/real_table.py")
    if abs(float(real["_clip_s"].iloc[0]) - CLIP_S) > 1.0 / float(real["_fps"].iloc[0]):
        raise SystemExit(f"{path} holds {float(real['_clip_s'].iloc[0]):g} s clips, not {CLIP_S:g} s")
    return real


def describe(clips: pd.DataFrame) -> str:
    """The run's setup in one line."""
    first = clips.iloc[0]
    text = (f"{clips.seed.nunique()} cells, {first.noise} noise, {float(first.fps):g} fps, "
            f"{float(first.pixel_size_um):g} um/px")
    if first.fast != "None":
        lo, hi = (float(v) for v in first.fast.strip("[]").split(","))
        text += f", tip-to-base beats of {lo:g} to {hi:g} Hz only"
    if first.turn != "None":
        text += f", tip-to-base cells turning up to {float(first.turn):g} rad/s"
    if str(first.get("vary", "False")) != "True":
        text += ", without the variation"
    return text


def report_main(args) -> int:
    """The first merged run in full, then the share off of every column in every run."""
    runs = [item.split("=", 1) for item in args.runs]
    keys = ["feature", "beat", "subset"]
    # A run merged without --real has no off column.
    off = pd.concat({name: pd.read_csv(Path(folder) / "accuracy.csv").set_index(keys)
                     .reindex(columns=["off"])["off"] for name, folder in runs},
                    axis=1).dropna(how="all")
    first = (Path(runs[0][1]) / "accuracy.md").read_text(encoding="utf-8").rstrip()
    if args.parts and args.figures:
        first = with_figures(first, args, Path(runs[0][1]))
    lines = [first, "",
             "## Off in every run", "",
             "Share of clips whose error exceeds the real within-behaviour sd, per run:", ""]
    lines += [f"* {name}: {(Path(folder) / 'setup.txt').read_text(encoding='utf-8')}"
              for name, folder in runs]
    names = [name for name, _ in runs]
    lines += ["", "| feature | beat | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
    for (feature, beat, subset), row in off.iterrows():
        label = beat if subset == "all" else f"{beat}, resolvable"
        cells = " | ".join("-" if not np.isfinite(v) else f"{v:.0%}" for v in row)
        lines.append(f"| {feature} | {label} | {cells} |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(off)} rows over {len(runs)} runs -> {args.out}")
    return 0


def with_figures(page: str, args, report: Path) -> str:
    """``page`` with a section of scatterplots after the one on what has a truth."""
    import os

    from scatter import draw

    clips = pd.concat([pd.read_parquet(p) for p in sorted(Path(args.parts).rglob("clips.parquet"))],
                      ignore_index=True)
    table = pd.read_csv(report / "accuracy.csv")
    out = Path(args.out).parent
    drawn = draw(clips, table, out / args.figures, AGREE)
    setup = (report / "setup.txt").read_text(encoding="utf-8").strip()
    about = (f"Each point is a clip of the first run ({setup}): the value measured with the "
             "noise against the truth, coloured by beat. The grey line is equality. Only columns "
             "with a tested truth are drawn; directions and flags are scored as a share right in "
             "the tables. \"no test\" names the beats a panel does not test, \"outside\" the "
             "share of clips beyond its axes. Movies of example cells are on the "
             "[measurements](measurements.md#against-the-simulator) page.")
    lines = ["## Measured against true", "", about, ""]
    for title, path in drawn:
        link = Path(os.path.relpath(path, out)).as_posix()
        lines += [f"### {title}", "", f"![{title}]({link})", ""]
    section = "\n".join(lines).rstrip()
    head, sep, rest = page.partition("\n## What has a truth")
    if not sep:
        return f"{page}\n\n{section}"
    body, nxt, tail = rest.partition("\n## ")
    return f"{head}{sep}{body.rstrip()}\n\n{section}\n{nxt}{tail}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("simulate", help="measure a block of simulated cells")
    s.add_argument("--simulator", required=True, help="path to synthetic_leishmania.py")
    s.add_argument("--out", required=True, help="folder for this block's clips.parquet")
    s.add_argument("--first-seed", type=int, default=0)
    s.add_argument("--cells", type=int, default=10)
    s.add_argument("--frames", type=int, help=f"frames per cell (default {TRACK_S:g} s)")
    s.add_argument("--fps", type=float, default=100.0)
    s.add_argument("--pixel-size-um", type=float, default=0.325)
    s.add_argument("--noise", choices=("iid", "real"), default="iid",
                   help="iid jitter, or keypoint error as measured on real cells")
    s.add_argument("--fast", type=float, nargs=2, metavar=("LO", "HI"),
                   help="tip-to-base clips only, beating between LO and HI Hz")
    s.add_argument("--turn", type=float, help="tip-to-base turning rates drawn from "
                   "[-TURN, TURN] rad/s (base-to-tip cells turn far less)")
    s.add_argument("--centerline", action="store_true", help="also measure a centerline track")
    s.add_argument("--vary", action=argparse.BooleanOptionalAction, default=True,
                   help="vary what the simulator holds fixed (simulate.Variation)")
    s.add_argument("--workers", type=int, default=1)
    m = sub.add_parser("merge", help="build the report from every block under --parts")
    m.add_argument("--parts", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--real", help="real clip features from validation/real_table.py, for R and off")
    m.add_argument("--boot", type=int, default=200, help="cell resamples for the intervals")
    r = sub.add_parser("report", help="one page from several merged runs")
    r.add_argument("runs", nargs="+", metavar="NAME=FOLDER",
                   help="merged runs; the first is shown in full")
    r.add_argument("--out", required=True)
    r.add_argument("--parts", help="the first run's simulated blocks, for its scatterplots")
    r.add_argument("--figures", default="img/accuracy",
                   help="folder for the scatterplots, relative to the page")
    args = ap.parse_args(argv)
    return {"simulate": simulate_main, "merge": merge_main, "report": report_main}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
