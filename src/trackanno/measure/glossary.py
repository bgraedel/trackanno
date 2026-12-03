"""One line on what each clip feature column is, for tooltips."""

from __future__ import annotations

from . import embeddings as emb
from . import trackseries as ts
from .clipfeatures import CONTEXT_PREFIX
from .clipseries import ABOUT
from .instantaneous import CONFIDENT_EXCESS, UNCERTAIN_EXCESS

__all__ = ["describe"]

_REDUCED = {"mean": "mean", "median": "median", "p90": "90th percentile", "std": "spread (std)",
            "max": "maximum"}

# Window functionals of a position; the body_ ones are the same for the Head-Base midpoint.
_PATH = {
    "path_length": "path of the box centre over the clip: mean speed times duration (px)",
    "net_displacement": "straight-line distance from the box centre's first position to its last (px)",
    "straightness": "net displacement over path length; 1 is a straight path",
    "radius_gyration": "spread of the box centre's positions around their mean (px)",
    "turn_abs_mean": "change of the box centre's heading over 0.1 s, absolute mean (rad/s)",
    "turn_abs_p90": "change of the box centre's heading over 0.1 s, 90th percentile of its size (rad/s)",
    "turn_std": "change of the box centre's heading over 0.1 s, spread (rad/s)",
    "turn_n_valid": "frames with a heading change: the centre moved clear of the keypoint jitter",
}

_NAMED = {
    **_PATH,
    **{f"body_{k}": v.replace("box centre", "Head-Base midpoint") for k, v in _PATH.items()},
    "body_displacement_per_len": "net displacement of the Head-Base midpoint in body lengths",
    "body_rotation_speed": "rotation of the Head-Base axis, mean absolute rate from a cubic fitted "
                           "over 0.2 s around each frame (rad/s)",
    "flagellum_len_cv": "spread of the flagellum length over its mean",
    "tip_angle_std": "spread of the Base-to-Tip direction against the body axis (rad)",
    # the beat over a longer window, as the MATLAB pipeline measures it
    "wave_freq_hz": "beat frequency over the spectral window: the strongest bin above 1 Hz, "
                    "summed along the flagellum (Hz)",
    "wave_freq_proximal_hz": "beat frequency of the third of the flagellum nearest the base (Hz)",
    "wave_freq_central_hz": "beat frequency of the middle third of the flagellum (Hz)",
    "wave_freq_distal_hz": "beat frequency of the third of the flagellum nearest the tip (Hz)",
    "wave_amp_mean": "beat amplitude along the flagellum, mean (Legendre 0)",
    "wave_amp_asym": "beat amplitude along the flagellum, base to tip trend (Legendre 1)",
    "wave_amp_para": "beat amplitude along the flagellum, curvature of its profile (Legendre 2)",
    "wave_amp_integral": "beat amplitude integrated along the flagellum (rad px)",
    "wave_phase_asym": "phase along the flagellum, trend (Legendre 1)",
    "wave_phase_para": "phase along the flagellum, curvature (Legendre 2)",
    "wave_phase_rsq": "how straight the phase is along the flagellum (R², 1 is a clean travelling wave)",
    "wave_phase_cycles": "waves on the flagellum: range of the phase over 2 pi",
    "wave_static_mean": "time-mean bend of the flagellum: its absolute mean angle along it (rad)",
    "wave_freq_dominance": "share of the flagellum's moving amplitude at the beat frequency",
    "wave_fit_error": "relative error of the angle rebuilt from its mean and the beat frequency",
    "wave_xy_fit_error": "relative error of the shape rebuilt the same way",
    "wave_disp_amp_max": "largest sideways travel of a point on the flagellum, half range (px)",
    "wave_angular_amp": "largest swing of the flagellum's angle, half range (rad)",
    "wave_length_px": "flagellum length (px)",
    "wave_bad_window": "1 when the window has under 30 good frames or over 20% bridged",
    "wave_phase_slope": "slope of the phase along the flagellum (rad/px)",
    "wave_wavelength_px": "wavelength: 2 pi over the phase slope (px)",
    "wave_wavelength_ratio": "wavelength over flagellum length",
    "wave_direction": "wave direction: +1 base to tip, -1 tip to base",
    "wave_speed_px_s": "wave speed: direction times wavelength times frequency (px/s)",
    "wave_static_asym": "time-mean angle along the flagellum, trend (Legendre 1)",
    "wave_static_para": "time-mean angle along the flagellum, curvature (Legendre 2)",
    "wave_disp_amp_mean": "sideways travel of the flagellum, mean along it (px)",
    "wave_disp_amp_tip": "sideways travel of the flagellum tip (px)",
    "wave_excess": "peak amplitude over the median one: how clear the beat is",
    "wave_censored": "1 when the beat is slower than the window can resolve",
    "wave_resolvable_hz": "slowest beat the window resolves (Hz)",
    "wave_interp_frac": "share of the window's frames bridged over a gap",
    "wave_window_frames": "frames in the window analysed",
    "wave_flow": "wave direction from how the angle moves along the flagellum, no spectrum",
    "wave_flow_coherence": "how consistent that direction is",
    "wave_flow_direction": "that direction as +1 base to tip, -1 tip to base",
    "wave_freq_drift_hz": "spread of the beat frequency in nearby windows (Hz)",
    "wave_freq_track_sd_hz": "spread of the beat frequency over the whole track (Hz)",
    # the beat per frame, from a wavelet transform
    "inst_freq_hz": "beat frequency per frame, median over the clip (Hz)",
    "inst_freq_sd_hz": "spread of the per-frame beat frequency over the clip (Hz)",
    "inst_excess": "ridge power over the median power, median over the clip: beat confidence",
    "inst_confident_frac": f"share of frames whose beat confidence is {CONFIDENT_EXCESS:g} or more",
    "inst_uncertain": f"1 when the clip's beat confidence is below {UNCERTAIN_EXCESS:g}: its frequency "
                      "and direction are then often wrong",
    "inst_amp_mean": "beat amplitude along the flagellum per frame, mean (Legendre 0), median",
    "inst_amp_asym": "beat amplitude along the flagellum per frame, trend (Legendre 1), median",
    "inst_amp_para": "beat amplitude along the flagellum per frame, curvature (Legendre 2), median",
    "inst_phase_asym": "phase along the flagellum per frame, trend (Legendre 1), median",
    "inst_phase_para": "phase along the flagellum per frame, curvature (Legendre 2), median",
    "inst_phase_slope": "slope of the phase along the flagellum per frame, median (rad/px)",
    "inst_wavelength_px": "wavelength per frame, median (px)",
    "inst_direction": "wave direction per frame, median: +1 base to tip, -1 tip to base",
    "inst_angle_mean": "mean tangent angle along the flagellum per frame, median (rad)",
    "inst_angle_sd": "spread of that angle over the clip (rad)",
    "inst_curvature_mean": "mean bending along the flagellum per frame, median (rad/px)",
}

# Clip column -> (per-frame series, reducer), for the columns trackseries reduces.
_REDUCTIONS = {ts._FEATURE_NAMES.get((col, name), col + ts._REDUCERS[name][0]): (col, name)
               for col, reducers in ts.SERIES_SPEC.items() for name in reducers}

_EMBEDDING = {"mean": "mean over the clip", "std": "spread over the clip",
              "delta": "mean change from frame to frame"}


def describe(column: str, context_frames: int = 0) -> str:
    """What ``column`` is, in one line; "" for a column without a description."""
    if column.startswith(CONTEXT_PREFIX):
        inner = describe(column[len(CONTEXT_PREFIX):])
        span = f"the {context_frames} frames" if context_frames else "a longer window"
        span += " around the clip"
        for said in ("the clip's frames", "the clip"):
            if said in inner:
                return inner.replace(said, span)
        return f"{inner}, over {span}" if inner else ""
    if column in _NAMED:
        return _NAMED[column]
    if column in _REDUCTIONS:
        series, reducer = _REDUCTIONS[column]
        about, unit = ABOUT[series]
        if reducer == "frac":
            return f"{about}: share of the clip's frames"
        return f"{about}: {_REDUCED[reducer]} over the clip" + (f" ({unit})" if unit else "")
    match = emb.EMBEDDING_COLUMN.match(column)
    if match:
        return (f"image embedding {match['name']}, principal component {match['i']}: "
                f"{_EMBEDDING[match['stat']]}")
    return ""
