"""Keypoint tracks and dense ground truth from the synthetic Leishmania simulator, without rendering.

The simulator is loaded from a path (``synthetic_leishmania.py``); nothing of it is copied here.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_INTERIOR = 5                     # Head, Base, Flag1..Flag5, Tip: the projects' skeleton
N_KEYPOINTS = N_INTERIOR + 3


def load_simulator(path: str | Path):
    """The simulator module at ``path``."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location("synthetic_leishmania", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"no simulator at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module           # dataclasses look their module up while it loads
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Variation:
    """What a cell does beyond the simulator's own parameters. The default changes nothing.

    The beat runs on its own clock, ``beat_time``, whose rate swings by ``freq_mod`` of the
    frequency. Along the flagellum the wave is read at ``s + warp s (1 - s)``, so the wavelength
    changes from base to tip. Tip-to-base beats carry a static bend of ``bend`` rad at the tip,
    shaped ``s ** bend_shape``. The cell turns at ``spin`` rad/s more, swinging by ``spin_mod``,
    and its speed swings by ``speed_mod`` of itself.
    """
    warp: float = 0.0
    bend: float = 0.0
    bend_shape: float = 1.0
    freq_mod: float = 0.0
    freq_period: float = 1.0
    freq_phase: float = 0.0
    spin: float = 0.0
    spin_mod: float = 0.0
    spin_period: float = 1.0
    spin_phase: float = 0.0
    speed_mod: float = 0.0
    speed_period: float = 1.0
    speed_phase: float = 0.0

    def beat_time(self, t):
        """The beat's clock at time ``t`` (s)."""
        w = 2.0 * np.pi / self.freq_period
        return t - self.freq_mod / w * (np.cos(w * t + self.freq_phase) - np.cos(self.freq_phase))

    def beat_rate(self, t):
        """How fast the beat's clock runs at time ``t``: the frequency over the simulator's."""
        return 1.0 + self.freq_mod * np.sin(2.0 * np.pi * t / self.freq_period + self.freq_phase)

    def spin_at(self, t):
        return self.spin + self.spin_mod * np.sin(2.0 * np.pi * t / self.spin_period
                                                  + self.spin_phase)

    def speed_factor(self, t):
        return 1.0 + self.speed_mod * np.sin(2.0 * np.pi * t / self.speed_period
                                             + self.speed_phase)


# Ranges of the variation, chosen to cover what real 100 fps cells read (powa7): rotation to
# about 4 rad/s, a beat frequency that wanders by about 2 Hz, static bends on fast beats.
VARY_WARP = 0.35
VARY_BEND_RAD = 1.2
VARY_BEND_SHAPE = (1.0, 2.5)
VARY_FREQ_MOD = 0.15
VARY_FREQ_PERIOD_S = (1.0, 4.0)
VARY_SPIN_RAD_S = 4.0
VARY_SPIN_MOD_RAD_S = 2.0
VARY_SPIN_PERIOD_S = (0.5, 3.0)
VARY_SPEED_MOD = 0.5
VARY_SPEED_PERIOD_S = (0.2, 2.0)


def sample_variation(rng: np.random.Generator) -> Variation:
    u = rng.uniform
    return Variation(
        warp=u(-VARY_WARP, VARY_WARP), bend=u(-VARY_BEND_RAD, VARY_BEND_RAD),
        bend_shape=u(*VARY_BEND_SHAPE), freq_mod=u(0.0, VARY_FREQ_MOD),
        freq_period=u(*VARY_FREQ_PERIOD_S), freq_phase=u(0.0, 2 * np.pi),
        spin=u(-VARY_SPIN_RAD_S, VARY_SPIN_RAD_S), spin_mod=u(0.0, VARY_SPIN_MOD_RAD_S),
        spin_period=u(*VARY_SPIN_PERIOD_S), spin_phase=u(0.0, 2 * np.pi),
        speed_mod=u(0.0, VARY_SPEED_MOD), speed_period=u(*VARY_SPEED_PERIOD_S),
        speed_phase=u(0.0, 2 * np.pi))


@contextmanager
def varied(sl, vary: Variation):
    """The simulator with ``vary`` applied to its beat and motion. The beat functions are called
    on the beat's clock; the drawn flagellum, the keypoints and the truth all read the same beat."""
    beat, motion = sl.beat_tangent_angle, sl.get_active_motion

    def beat_tangent_angle(p, t, n_points=80):
        s, theta = beat(p, t, n_points=n_points)
        if vary.warp:
            theta = np.interp(s + vary.warp * s * (1.0 - s), s, theta)
        if vary.bend:
            a, b, blend = sl._get_active_mode_blend(p, t)
            share = (1.0 - blend) * (a == "tip_to_base") + blend * (b == "tip_to_base")
            theta = theta + share * vary.bend * s ** vary.bend_shape
        return s, theta

    def get_active_motion(p, t, dt):
        speed, omega = motion(p, vary.beat_time(t), dt)
        return speed * vary.speed_factor(t), omega + vary.spin_at(t)

    sl.beat_tangent_angle, sl.get_active_motion = beat_tangent_angle, get_active_motion
    try:
        yield sl
    finally:
        sl.beat_tangent_angle, sl.get_active_motion = beat, motion


def mode_params(sl, p, mode: str) -> tuple[float, float]:
    """(frequency in Hz, wavelength in um) the simulator uses for ``mode``."""
    if mode == "tip_to_base":
        return (sl._coalesce(p.tip_to_base_frequency, p.beat_frequency),
                sl._coalesce(p.tip_to_base_wavelength, p.beat_wavelength))
    if mode == "base_to_tip":
        return (sl._coalesce(p.base_to_tip_frequency, p.beat_frequency),
                sl._coalesce(p.base_to_tip_wavelength, p.beat_wavelength))
    return np.nan, np.nan


def body_spine(sl, pw) -> tuple[np.ndarray, np.ndarray]:
    """Body centreline (posterior to anterior) in image px and its half-width there."""
    xs, ys, _phi, s = sl._body_spine(pw, 200)
    spine = sl._apply_body_pose(pw, np.column_stack([xs, ys]).astype(float))
    peak = pw.body_peak_position
    rel = np.where(s < peak, (s - peak) / (peak + 1.05), (s - peak) / (1.05 - peak))
    half = (pw.body_width / 2) * np.sqrt(np.clip(1 - rel ** 2, 0, 1))
    return spine, half


def simulate(sl, p, fps: float, n_frames: int, pixel_size_um: float, dense: int = 201,
             move: bool = True, traces: bool = False,
             vary: Variation | None = None) -> tuple[pd.DataFrame, dict]:
    """A noise-free track as trackanno reads it, and the simulator's state per frame.

    Keypoints follow the simulator's own placement: Head at the posterior pole of the
    straight body axis, Base at the flagellum root, chain nodes evenly spaced in arc length.
    With ``traces`` the state also holds each frame's body spine, its half-width and the
    dense flagellum, in image px. ``vary`` adds what the simulator does not vary itself.
    """
    vary = vary or Variation()
    with varied(sl, vary):
        return _simulate(sl, p, fps, n_frames, pixel_size_um, dense, move, traces, vary)


def _simulate(sl, p, fps, n_frames, pixel_size_um, dense, move, traces, vary):
    p = copy.deepcopy(p)
    initial = copy.deepcopy(p)
    optics = sl.OpticsParams(pixel_size_um=pixel_size_um)
    n_pts = (N_INTERIOR + 1) * 100 + 1          # exact even node spacing
    rows, theta, offsets, centres, orientations, spines, flagella = [], [], [], [], [], [], []
    swim_centres, swim_orientations = [], []
    for i in range(n_frames):
        t = i / fps
        tb = vary.beat_time(t)
        p_px = sl._parasite_lengths_to_px(p, optics)
        # The swimming itself, before the body rocks with the beat.
        swim_centres.append((p_px.center_x, p_px.center_y))
        swim_orientations.append(p_px.body_orientation)
        pw = sl._apply_body_wobble(p_px, tb)
        flag = np.asarray(sl.flagellum_curve(pw, tb, n_points=n_pts), dtype=float)
        head = np.array([pw.center_x, pw.center_y]) - (pw.body_length / 2) * np.array(
            [np.cos(pw.body_orientation), np.sin(pw.body_orientation)])
        chain = [np.asarray(q, dtype=float) for q in sl._flag_chain_points(flag, N_INTERIOR)]
        pts = np.array([head, flag[0], *chain, flag[-1]])
        body = np.asarray(sl.body_polygon(pw), dtype=float)
        lo, hi = np.vstack([body, flag]).min(axis=0), np.vstack([body, flag]).max(axis=0)
        row = {"frame": i, "track_id": 1, "x1": lo[0], "y1": lo[1], "x2": hi[0], "y2": hi[1],
               "conf": 1.0}
        for k, (x, y) in enumerate(pts):
            row[f"kp_x_{k}"], row[f"kp_y_{k}"], row[f"kp_c_{k}"] = x, y, 1.0
        rows.append(row)
        _, th = sl.beat_tangent_angle(p_px, tb, n_points=dense)
        theta.append(th)
        # The drawn curve's angle against the Head-Base axis, beyond the beat's own, fitted over
        # every segment (the first segment alone carries the beat at the base with it).
        axis = np.arctan2(flag[0, 1] - head[1], flag[0, 0] - head[0])
        drawn = np.arctan2(np.diff(flag[:, 1]), np.diff(flag[:, 0]))
        beat = np.interp((np.arange(n_pts - 1) + 0.5) / (n_pts - 1), np.linspace(0, 1, dense), th)
        offsets.append(np.angle(np.mean(np.exp(1j * (drawn - axis - beat)))))
        if traces:
            spines.append(body_spine(sl, pw))
            flagella.append(flag)
        centres.append((pw.center_x, pw.center_y))
        orientations.append(pw.body_orientation)
        if move:
            sl.advance_parasites([p], 1.0 / fps, (10 ** 6, 10 ** 6), periodic=False, t=t,
                                 optics=optics)
    ppum = sl.pixels_per_um(optics)
    state = {
        "params": initial,
        "theta": np.asarray(theta) + np.asarray(offsets)[:, None],   # body frame, (frames, dense)
        "s": np.linspace(0.0, 1.0, dense),
        "flagellum_len_px": initial.flagellum_length * ppum,
        "body_len_px": initial.body_length * ppum,
        "centre": np.asarray(centres),
        "orientation": np.asarray(orientations),
        "swim_centre": np.asarray(swim_centres),
        "swim_orientation": np.asarray(swim_orientations),
        "ppum": ppum,
        "variation": vary,
        "beat_time": vary.beat_time(np.arange(n_frames) / fps),
        "beat_rate": vary.beat_rate(np.arange(n_frames) / fps),
    }
    if traces:
        state["body_spine"] = spines
        state["flagellum"] = flagella
    return pd.DataFrame(rows), state


def add_noise(track: pd.DataFrame, body_px: float, flagellum_px: float, seed: int) -> pd.DataFrame:
    """Gaussian keypoint jitter: ``body_px`` on Head and Base, ``flagellum_px`` on the chain."""
    rng = np.random.default_rng(seed)
    noisy = track.copy()
    for k in range(N_KEYPOINTS):
        sigma = body_px if k < 2 else flagellum_px
        for axis in ("x", "y"):
            col = f"kp_{axis}_{k}"
            noisy[col] = track[col] + rng.normal(0.0, sigma, len(track))
    return noisy


def active_mode(sl, p, t0: float, t1: float) -> str | None:
    """The one beat mode active over beat times [t0, t1] outside any blend, else None."""
    states = [sl._get_active_mode_blend(p, t) for t in np.linspace(t0, t1, 12)]
    if all(a == b == states[0][0] and blend == 0.0 for a, b, blend in states):
        return states[0][0]
    return None


# Keypoint error measured on immotile cells of a real 100 fps, 0.325 um/px project, after removing
# each clip's quadratic trend (an upper bound: such cells may still twitch). RMS along and across
# the chain (px), Head first, then Base to Tip; lag-one autocorrelation in time; correlation of
# neighbouring flagellum nodes.
REAL_ALONG_PX = (0.85, 0.48, 0.51, 0.61, 0.71, 0.87, 1.02, 1.25)
REAL_ACROSS_PX = (0.71, 0.61, 0.69, 0.81, 0.91, 1.00, 1.13, 1.64)
REAL_LAG1_ALONG, REAL_LAG1_ACROSS = 0.45, 0.70
REAL_NEIGHBOUR = 0.65
REAL_FPS = 100.0


def add_real_noise(track: pd.DataFrame, seed: int, fps: float = REAL_FPS) -> pd.DataFrame:
    """Keypoint error as measured on real cells: correlated in time (over the same time as
    measured, at any frame rate), shared between neighbouring nodes, larger towards the Tip, split
    along and across the chain. A track with more nodes than the skeleton (a centerline) takes the
    profile along its arc."""
    rng = np.random.default_rng(seed)
    n_nodes = sum(1 for c in track.columns if c.startswith("kp_x_"))
    n = len(track)
    xs = np.column_stack([track[f"kp_x_{k}"].to_numpy(float) for k in range(n_nodes)])
    ys = np.column_stack([track[f"kp_y_{k}"].to_numpy(float) for k in range(n_nodes)])
    # Along: from the node before (the Head: towards the Base).
    dx = np.diff(xs, axis=1)
    dy = np.diff(ys, axis=1)
    dx = np.column_stack([dx[:, :1], dx])
    dy = np.column_stack([dy[:, :1], dy])
    norm = np.hypot(dx, dy)
    norm[norm == 0] = 1.0
    ux, uy = dx / norm, dy / norm
    # The measured profile at each node: the Head, then Base to Tip spread along the chain.
    at = np.linspace(0.0, 1.0, n_nodes - 1)
    skeleton = np.linspace(0.0, 1.0, len(REAL_ALONG_PX) - 1)
    sig_along = np.r_[REAL_ALONG_PX[0], np.interp(at, skeleton, REAL_ALONG_PX[1:])]
    sig_across = np.r_[REAL_ACROSS_PX[0], np.interp(at, skeleton, REAL_ACROSS_PX[1:])]
    # Neighbour correlation per step, so it spans the same share of the flagellum at any density.
    step_rho = REAL_NEIGHBOUR ** ((len(REAL_ALONG_PX) - 2) / max(1, n_nodes - 2))

    def field(phi: float) -> np.ndarray:
        phi = phi ** (REAL_FPS / fps)
        innov = rng.normal(size=(n, n_nodes))
        for k in range(2, n_nodes):                       # shared along the flagellum
            innov[:, k] = step_rho * innov[:, k - 1] + np.sqrt(1 - step_rho ** 2) * innov[:, k]
        out = np.empty_like(innov)
        out[0] = innov[0]
        for t in range(1, n):                             # correlated in time
            out[t] = phi * out[t - 1] + np.sqrt(1 - phi ** 2) * innov[t]
        return out

    along = field(REAL_LAG1_ALONG) * sig_along
    across = field(REAL_LAG1_ACROSS) * sig_across
    noisy = track.copy()
    for k in range(n_nodes):
        noisy[f"kp_x_{k}"] = xs[:, k] + along[:, k] * ux[:, k] - across[:, k] * uy[:, k]
        noisy[f"kp_y_{k}"] = ys[:, k] + along[:, k] * uy[:, k] + across[:, k] * ux[:, k]
    return noisy
