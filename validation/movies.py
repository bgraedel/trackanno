"""Slowed-down movies of simulated cells as ``accuracy.py`` measures them, with each clip's values.

    uv run python validation/movies.py --simulator PATH/synthetic_leishmania.py \
        --real OUT/real --turn OUT/turn_real --out docs/img/simulated

Each movie is one 0.5 s clip of a cell from the given ``accuracy.py simulate`` runs, the typical
one: the median error among all the run's clips of that beat. It shows the true outline and
flagellum, the true keypoints, the keypoints with the noise that the features are measured from,
and the clip's measured values next to the true ones.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accuracy import centerline_config, measure_cell, pose_config
from simulate import N_KEYPOINTS, load_simulator

FPS, UM_PER_PX, SLOWER = 100.0, 0.325, 10
# (file stem, title, options, run, beat, the cell of an earlier movie to reuse)
CONDITIONS = (
    ("tip_to_base", "tip-to-base beat, measured noise", {"noise": "real"}, "real", "fast", None),
    ("base_to_tip", "base-to-tip beat, measured noise", {"noise": "real"}, "real", "slow", None),
    ("still", "no beat, measured noise", {"noise": "real"}, "real", "still", None),
    ("white_noise", "the tip-to-base cell with white noise", {"noise": "iid"}, "real", "fast",
     "tip_to_base"),
    ("turning", "turning tip-to-base cell, measured noise", {"noise": "real", "turn": 8.0},
     "turn", "fast", None),
)
# A turning example turns at least this much (rad/s), so the turn shows.
MIN_TURN = 1.0
ROWS = (("inst_freq_hz", "Hz", 1), ("inst_amp_mean", "rad", 2), ("inst_wavelength_px", "px", 0),
        ("inst_direction", "", 0), ("speed_mean", "px/s", 0), ("body_rotation_speed", "rad/s", 2),
        ("body_net_rotation_speed", "rad/s", 2))
TRUE, MEASURED, INK, MUTED = "#8c8c8c", "#f47230", "#191919", "#666666"


def options(**over) -> SimpleNamespace:
    base = {"fps": FPS, "pixel_size_um": UM_PER_PX, "frames": None, "fast": None, "turn": None,
            "noise": "real", "centerline": False, "vary": True}
    return SimpleNamespace(**{**base, **over})


def measured(sl, cfg, seed: int, opts) -> tuple[pd.DataFrame, dict]:
    keep: dict = {}
    rows, _frames = measure_cell(sl, cfg, centerline_config(cfg), seed, opts, keep=keep)
    return pd.DataFrame(rows), keep


def typical(parts: Path, beat: str, turning: bool) -> tuple[int, int]:
    """The seed and clip centre with the median error among a run's clips of ``beat``: the
    frequency on resolvable waves, the speed without a beat, the net rotation when turning."""
    clips = pd.concat([pd.read_parquet(p) for p in sorted(parts.rglob("clips.parquet"))],
                      ignore_index=True)
    rows = clips[clips.beat == beat]
    if turning:
        rows = rows[rows["true:body_net_rotation_speed"] >= MIN_TURN]
        error = (rows["noisy:body_net_rotation_speed"] - rows["true:body_net_rotation_speed"]).abs()
    elif beat == "still":
        error = (rows["noisy:speed_mean"] - rows["true:speed_mean"]).abs()
    else:
        rows = rows[(rows.cycles >= 2.5) & (rows.wavelength_segments >= 2.5)]
        error = (rows["noisy:inst_freq_hz"] / rows["true:inst_freq_hz"] - 1).abs()
    error = error[np.isfinite(error)].sort_values(kind="stable")
    if error.empty:
        raise SystemExit(f"no {beat} clip under {parts}")
    pick = rows.loc[error.index[len(error) // 2]]
    return int(pick.seed), int(pick.centre)


def outline(spine: np.ndarray, half: np.ndarray) -> np.ndarray:
    tangent = np.gradient(spine, axis=0)
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return np.vstack([spine + normal * half[:, None], (spine - normal * half[:, None])[::-1]])


def _text(value: float, digits: int) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "-"


def movie(path: Path, title: str, keep: dict, row: pd.Series, lo: int, hi: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    state, clean = keep["state"], keep["clean"].set_index("frame")
    noisy = keep["noisy"].set_index("frame")
    frames = list(range(lo, hi))
    bodies = [outline(*state["body_spine"][f]) for f in frames]
    flagella = [state["flagellum"][f] for f in frames]
    centres = np.asarray(state["centre"], dtype=float)[lo:hi]
    reach = max(float(np.abs(np.vstack([b, g]) - c).max())
                for b, g, c in zip(bodies, flagella, centres)) + 6

    fig = plt.figure(figsize=(7.4, 3.4))
    ax = fig.add_axes((0.01, 0.12, 0.44, 0.78))
    table = fig.add_axes((0.49, 0.12, 0.50, 0.78))
    table.axis("off")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d0d0d0")
    trail, = ax.plot([], [], color="#d0d0d0", lw=0.8)
    body = ax.fill([], [], color="#e4e4e4", lw=0)[0]
    flag, = ax.plot([], [], color=TRUE, lw=1.2)
    true_pts, = ax.plot([], [], "o", ms=3.4, mfc="none", mec=INK, mew=0.6)
    chain, = ax.plot([], [], "-", color=MEASURED, lw=0.7)
    points, = ax.plot([], [], "o", ms=2.6, color=MEASURED, mew=0)
    bar = 5.0 * float(state["ppum"]) / (2 * reach)
    ax.plot([0.04, 0.04 + bar], [0.05, 0.05], color=INK, lw=1.4, transform=ax.transAxes)
    ax.text(0.04 + bar / 2, 0.07, "5 µm", ha="center", va="bottom", fontsize=6.5, color=INK,
            transform=ax.transAxes)
    clock = ax.text(0.97, 0.97, "", ha="right", va="top", fontsize=6.5, color=MUTED,
                    transform=ax.transAxes)
    fig.text(0.01, 0.95, title, ha="left", va="center", fontsize=7.5, color=INK)
    handles = [plt.Line2D([], [], color=TRUE, lw=1.2, label="true flagellum"),
               plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc="none", mec=INK, mew=0.6,
                          label="true keypoints"),
               plt.Line2D([], [], color=MEASURED, marker="o", ms=2.6, lw=0.7,
                          label="measured keypoints")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3,
               frameon=False, fontsize=6, handlelength=1.6, columnspacing=1.0)

    labels = [f"{column} ({unit})" if unit else column for column, unit, _d in ROWS]
    width = max(map(len, labels)) + 2
    lines = [f"{'':<{width}}{'measured':>9}{'true':>8}"]
    for label, (column, _unit, digits) in zip(labels, ROWS):
        got, true = (float(row.get(f"{k}:{column}", np.nan)) for k in ("noisy", "true"))
        lines.append(f"{label:<{width}}{_text(got, digits):>9}{_text(true, digits):>8}")
    table.text(0.0, 0.92, "\n".join(lines), family="monospace", fontsize=6.6, va="top",
               color=INK, linespacing=1.6)
    table.text(0.0, 0.02, f"one 0.5 s clip at {FPS:g} fps, played {SLOWER}x slower",
               fontsize=6, color=MUTED, va="bottom")

    def draw(i: int):
        f = frames[i]
        cx, cy = centres[i]
        ax.set_xlim(cx - reach, cx + reach)
        ax.set_ylim(cy + reach, cy - reach)
        trail.set_data(centres[: i + 1, 0], centres[: i + 1, 1])
        body.set_xy(bodies[i])
        flag.set_data(flagella[i][:, 0], flagella[i][:, 1])
        xs = [clean.at[f, f"kp_x_{k}"] for k in range(N_KEYPOINTS)]
        ys = [clean.at[f, f"kp_y_{k}"] for k in range(N_KEYPOINTS)]
        true_pts.set_data(xs, ys)
        if f in noisy.index:
            mx = [noisy.at[f, f"kp_x_{k}"] for k in range(N_KEYPOINTS)]
            my = [noisy.at[f, f"kp_y_{k}"] for k in range(N_KEYPOINTS)]
        else:
            mx = my = []
        chain.set_data(mx, my)
        points.set_data(mx, my)
        clock.set_text(f"{(f - lo) / FPS:.2f} s")
        return trail, body, flag, true_pts, chain, points, clock

    FuncAnimation(fig, draw, frames=len(frames), blit=False).save(
        path, writer=PillowWriter(fps=FPS / SLOWER), dpi=100)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulator", required=True, help="path to synthetic_leishmania.py")
    ap.add_argument("--real", required=True, help="parts of the run with the measured noise")
    ap.add_argument("--turn", required=True, help="parts of the run with turning cells")
    ap.add_argument("--out", required=True, help="folder for the GIFs")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    sl = load_simulator(args.simulator)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {"real": Path(args.real), "turn": Path(args.turn)}
    chosen: dict[str, tuple[int, int]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        cfg = pose_config(Path(tmp), FPS)
        for stem, title, over, run, beat, same in CONDITIONS:
            opts = options(**over)
            if same:
                seed, centre = chosen[same]
            else:
                seed, centre = typical(runs[run], beat, turning="turn" in over)
            chosen[stem] = (seed, centre)
            rows, keep = measured(sl, cfg, seed, opts)
            row = rows[rows.centre == centre].iloc[0]
            lo, hi = next((a, b) for a, b in keep["clips"] if (a + b) // 2 == centre)
            path = out / f"{stem}.gif"
            movie(path, title, keep, row, lo, hi)
            print(f"{path}: cell {seed}, frames {lo} to {hi}, inst_freq_hz "
                  f"{row.get('noisy:inst_freq_hz', np.nan):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
