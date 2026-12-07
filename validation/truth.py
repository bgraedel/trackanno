"""True values of the wave measurements: the same analysis on the simulator's exact flagellum."""

from __future__ import annotations

import numpy as np

from trackanno.measure import instantaneous as inst
from trackanno.measure import trackseries as ts
from trackanno.measure import wavespectra as ws


def dense_curves(theta: np.ndarray, s: np.ndarray, length_px: float,
                 head_base_px: np.ndarray, cutoff_segments: float | None = None) -> dict:
    """The flagellum of each frame from its exact tangent angle (frames x s), as the pipeline frames it.

    The angle is relative to the Head-Base axis, so the Head sits ``head_base_px`` behind the Base
    on -x; the curve is then smoothed and framed exactly as a tracked one.
    """
    arc = s * length_px
    step = np.diff(arc)
    mid_c = 0.5 * (np.cos(theta[:, 1:]) + np.cos(theta[:, :-1]))
    mid_s = 0.5 * (np.sin(theta[:, 1:]) + np.sin(theta[:, :-1]))
    zero = np.zeros((theta.shape[0], 1))
    x = np.concatenate([zero, np.cumsum(mid_c * step, axis=1)], axis=1)
    y = np.concatenate([zero, np.cumsum(mid_s * step, axis=1)], axis=1)
    cutoff = None if cutoff_segments is None else cutoff_segments * (s.size - 1) / 6.0
    out = ws.body_frame_curves(x, y, -0.5 * head_base_px, np.zeros_like(head_base_px), cutoff=cutoff,
                               axis_to_base=cutoff is not None)
    out["overall"] = head_base_px + length_px
    return out


def wave_truth(theta: np.ndarray, s: np.ndarray, length_px: float, head_base_px: np.ndarray,
               fps: float) -> dict:
    """The ``wave_*`` outputs of one window of the exact, noise-free angle (frames x s), smoothed
    as the ``wave_*`` columns smooth keypoints (six segments over the flagellum)."""
    curves = dense_curves(theta, s, length_px, head_base_px, ws.SMOOTHING_SEGMENTS)
    return ws.analyse_window(curves, 0, theta.shape[0], fps)


def beat_truth(theta: np.ndarray, s: np.ndarray, length_px: float, head_base_px: np.ndarray,
               fps: float):
    """The per-frame beat (:data:`instantaneous.SERIES_COLUMNS`) of the exact angle (frames x s),
    smoothed as the per-frame readout smooths keypoints (six segments over the flagellum)."""
    curves = dense_curves(theta, s, length_px, head_base_px, inst.SMOOTHING_SEGMENTS)
    return inst.beat_from_curves(curves, fps)


def physical_truth(mode: str, freq: float, wavelength_px: float, length_px: float) -> dict:
    """The simulator's own beat parameters, where a measurement estimates one."""
    direction = {"tip_to_base": -1.0, "base_to_tip": 1.0}.get(mode, np.nan)
    return {"wave_freq_hz": freq, "wave_wavelength_px": wavelength_px,
            "wave_direction": direction, "wave_speed_px_s": direction * wavelength_px * freq,
            "wave_length_px": length_px}



def exact_beat(theta: np.ndarray, s: np.ndarray, length_px: float, fps: float, freq: float,
               n_points: int, sign: float = 1.0, beat_time: np.ndarray | None = None) -> dict:
    """The beat over these frames straight from the exact angle (frames x s), with no smoothing:
    at ``n_points`` points along the first 0.9 of the flagellum, a least-squares sinusoid at the
    simulator's frequency on the beat's clock (``beat_time`` per frame, s; frame times if None)
    plus a constant per point. ``sign`` is the track's sign of the mean angle, as the per-frame
    readout sets it. Without a beat (``freq`` NaN) the amplitudes are 0."""
    u = np.linspace(0.0, ws.LENGTH_SHARE, n_points)
    angle = np.array([np.interp(u, s, row) for row in theta])
    ds = ws.LENGTH_SHARE * length_px / (n_points - 1)
    arc = np.arange(n_points) * ds
    weights = ws._trapz_weights(arc)
    mean_angle = angle.mean(axis=0)
    out = {"angle": angle, "ds": ds, "arc": arc,
           "angle_mean": float(np.median(sign * angle.mean(axis=1))),
           "angle_sd": float(np.std(sign * angle.mean(axis=1))),
           "curvature": float(np.median(np.abs(np.diff(angle, axis=1)).mean(axis=1) / ds)),
           "static_mean": float(np.abs(mean_angle) @ weights / length_px),
           "angular_amp": float(((angle.max(axis=0) - angle.min(axis=0)) / 2.0).max())}
    static_c = inst._legendre_rows(mean_angle[None])[0]
    flip = -1.0 if static_c[0] < 0 else 1.0
    out["static_asym"], out["static_para"] = flip * static_c[1], flip * static_c[2]
    x, y = ws._cumulative_xy(angle, ds)
    spatial = ws._spatial_amplitudes(x, y)
    out.update(disp_mean=float(spatial.mean()), disp_max=float(spatial.max()),
               disp_tip=float(spatial[-1]))
    if not np.isfinite(freq):
        out.update(amp_mean=0.0, amp_asym=0.0, amp_para=0.0, amp_integral=0.0)
        return out
    t = np.arange(angle.shape[0]) / fps if beat_time is None else np.asarray(beat_time, float)
    omega = 2.0 * np.pi * freq
    design = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
    coef = np.linalg.lstsq(design, angle, rcond=None)[0]
    beat = coef[1] - 1j * coef[2]
    amp = np.abs(beat)
    # Where the beat has no amplitude (the Base) its phase is undefined: take the nearest one.
    live = amp > 1e-3 * amp.max() if amp.max() > 0 else np.ones(amp.size, bool)
    phase = np.interp(arc, arc[live], np.unwrap(np.angle(beat[live])))
    a_c = inst._legendre_rows(amp[None])[0]
    p_c = inst._legendre_rows(phase[None])[0]
    slope, rsq = ws._phase_line(phase, arc)
    out.update(amp_mean=a_c[0], amp_asym=a_c[1], amp_para=a_c[2],
               amp_integral=float(amp @ weights), phase_asym=p_c[1],
               phase_slope=float(slope), phase_rsq=float(rsq),
               phase_cycles=float(np.ptp(phase) / (2.0 * np.pi)))
    out["wavelength"] = (2.0 * np.pi / abs(slope)
                         if abs(slope) > 1e-12 and np.ptp(phase) > ws._NO_WAVE_RAD else np.nan)
    return out


def tip_angles(theta: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per frame, the Base-to-Tip direction against the Head-Base axis, from the exact angle."""
    x = np.trapezoid(np.cos(theta), s, axis=1)
    y = np.trapezoid(np.sin(theta), s, axis=1)
    return np.unwrap(np.arctan2(y, x))


def swim_rates(state: dict, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: the simulator's swimming speed (px/s) and turning rate (rad/s), central
    differences of its position and orientation before the body rocks with the beat."""
    speed = np.hypot(*np.gradient(state["swim_centre"], axis=0).T) * fps
    omega = np.gradient(state["swim_orientation"]) * fps
    return speed, omega


def swim_truth(state: dict, speed: np.ndarray, omega: np.ndarray, lo: int, hi: int) -> dict:
    """The swimming over frames [lo, hi), as each motion column defines it."""
    v, w = speed[lo:hi], omega[lo:hi]
    centre = state["swim_centre"][lo:hi]
    path = float(np.hypot(*np.diff(centre, axis=0).T).sum())
    net = float(np.hypot(*(centre[-1] - centre[0])))
    gyration = float(np.sqrt(np.mean(((centre - centre.mean(axis=0)) ** 2).sum(axis=1))))
    out = {"speed_mean": v.mean(), "speed_median": np.median(v), "speed_p90": np.percentile(v, 90),
           "rotation_abs_mean": float(np.abs(w).mean()), "net_displacement": net,
           "path_length": path, "straightness": net / path if path > 0 else np.nan,
           "radius_gyration": gyration}
    # The net turn over NET_ROTATION_HALF_S either side of each frame, where the track has it.
    if state.get("fps"):
        half = max(1, round(ts.NET_ROTATION_HALF_S * float(state["fps"])))
        i = np.arange(lo, hi)
        i = i[(i - half >= 0) & (i + half < len(omega))]
        if i.size:
            heading = np.unwrap(state["swim_orientation"])
            net = (heading[i + half] - heading[i - half]) * float(state["fps"]) / (2 * half)
            out["net_rotation_abs_mean"] = float(np.abs(net).mean())
    return out
