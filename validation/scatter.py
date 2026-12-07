"""Measured against true, per clip, for every column with a tested truth (``accuracy.py report``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trackanno.measure import clipfeatures as cf

BEATS = (("fast", "tip-to-base", "#257de0"), ("slow", "base-to-tip", "#f47230"),
         ("still", "still", "#9c9c9c"))
INK, MUTED, GRID = "#191919", "#666666", "#d0d0d0"
LOG = {"inst_wavelength_px", "wave_wavelength_px"}
TESTED = {"tested", "error only"}
# (file stem, title, feature groups, resolvable waves only)
FIGURES = (
    ("beat", "beat (inst_*)", ("beat",), False),
    ("beat_resolvable", "beat (inst_*), resolvable waves", ("beat",), True),
    ("waveform", "waveform (wave_*)", ("waveform",), False),
    ("waveform_resolvable", "waveform (wave_*), resolvable waves", ("waveform",), True),
    ("movement", "movement and body", ("kinematic", "pose"), False),
)


def resolvable(clips: pd.DataFrame) -> pd.Series:
    """At least 2.5 cycles in the window and a wavelength of 2.5 keypoint spacings."""
    return (clips.cycles >= 2.5) & (clips.wavelength_segments >= 2.5)


def plotted(table: pd.DataFrame, clips: pd.DataFrame, groups, agree) -> list[str]:
    """Columns of ``groups`` with a tested truth for fast or slow beats, in page order."""
    rows = table[table.beat.isin(["fast", "slow"]) & table.test.isin(TESTED)]
    out = []
    for feature in table.feature.drop_duplicates():
        if feature in agree or f"true:{feature}" not in clips or feature not in set(rows.feature):
            continue
        if (cf.group_of(feature) or "other") in groups:
            out.append(feature)
    return out


def _note(table: pd.DataFrame, feature: str, subset: str) -> str:
    """Which beats the panel is not a test for."""
    rows = table[(table.feature == feature) & (table.subset == subset)
                 & table.beat.isin(["fast", "slow"])]
    weak = [beat for beat, test in zip(rows.beat, rows.test) if test not in TESTED]
    return f"no test: {', '.join(weak)}" if weak else ""


def _limits(true: np.ndarray, got: np.ndarray, log: bool) -> tuple[float, float]:
    def keep(v: np.ndarray) -> np.ndarray:
        return v[np.isfinite(v) & ((v > 0) if log else True)]

    t, both = keep(true), keep(np.concatenate([true, got]))
    if not t.size:
        return 0.0, 1.0
    lo = min(np.percentile(t, 0.5), np.percentile(both, 1))
    hi = max(np.percentile(t, 99.5), np.percentile(both, 99))
    if log:
        lo, hi = np.log10(lo), np.log10(hi)
    pad = 0.05 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    return (10 ** lo, 10 ** hi) if log else (lo, hi)


def _figure(columns, data, table, subset, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 7.5,
                         "axes.titleweight": "normal", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    ncol = 4
    nrow = int(np.ceil(len(columns) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.9, nrow * 1.95), squeeze=False)
    order = np.random.default_rng(0).permutation(len(data))
    beat = data.beat.to_numpy()[order]
    for ax, col in zip(axes.flat, columns):
        true = data[f"true:{col}"].to_numpy(float)[order]
        got = data[f"noisy:{col}"].to_numpy(float)[order]
        log = col in LOG
        lo, hi = _limits(true, got, log)
        ax.plot([lo, hi], [lo, hi], color=GRID, lw=0.8, zorder=1)
        ok = np.isfinite(true) & np.isfinite(got)
        for name, _label, colour in BEATS:
            sel = ok & (beat == name)
            ax.scatter(true[sel], got[sel], s=1.2, lw=0, alpha=0.35, color=colour,
                       rasterized=True, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                axis.set_minor_formatter(NullFormatter())
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(col, color=INK, pad=3)
        ax.tick_params(length=2, pad=1.5, labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        note = _note(table, col, subset)
        if note:
            ax.text(0.02, 0.98, note, transform=ax.transAxes, ha="left", va="top",
                    fontsize=5.5, color=MUTED)
        inside = ok & (got >= lo) & (got <= hi) & (true >= lo) & (true <= hi)
        outside = 1 - inside.sum() / max(ok.sum(), 1)
        if outside >= 0.005:
            ax.text(0.98, 0.02, f"{outside:.0%} outside", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=5.5, color=MUTED)
    for ax in axes.flat[len(columns):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("true", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("measured", color=MUTED)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=label)
               for _, label, c in BEATS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (nrow * 1.95)), w_pad=0.6, h_pad=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw(clips: pd.DataFrame, table: pd.DataFrame, out: Path, agree) -> list[tuple[str, Path]]:
    """Every figure of :data:`FIGURES` into ``out``; ``[(title, path)]``."""
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for stem, title, groups, only_resolvable in FIGURES:
        columns = plotted(table, clips, groups, agree)
        if not columns:
            continue
        data = clips[resolvable(clips) | (clips.beat == "still")] if only_resolvable else clips
        path = out / f"scatter_{stem}.png"
        _figure(columns, data, table, "resolvable" if only_resolvable else "all", path)
        done.append((title, path))
    return done
