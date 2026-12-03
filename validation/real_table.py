"""Clip features of every labelled clip of a real project, the yardstick of accuracy.py's R and off.

    uv run python validation/real_table.py --config PROJECT/config.yaml --out REAL.parquet

Each labelled clip is measured over the clip length of accuracy.py, centred on the clip, as the
simulated clips are. The project is only read.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accuracy import CLIP_S, CONTEXT_S, frames_of

from trackanno.config import load_config
from trackanno.measure.clipfeatures import window_features
from trackanno.video.movies import pixel_size_um


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="the real project's config.yaml")
    ap.add_argument("--out", required=True, help="parquet to write")
    ap.add_argument("--pixel-size-um", type=float,
                    help="the movies' pixel size, where the project does not record one")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    cfg = load_config(args.config)
    labels = pd.read_csv(cfg.paths.csv).drop_duplicates("clip_id", keep="last")
    labels = labels[labels.behaviour.notna()]
    rows, settings = [], set()
    for movie, clips in labels.groupby("movie_id"):
        work = cfg.paths.work_dir / movie
        tracks = pd.read_parquet(work / "tracks.parquet")
        header = json.loads((work / "cache.json").read_text())["movie"]
        fps, um = float(header["fps"]), pixel_size_um(cfg, header) or args.pixel_size_um
        if not um:
            raise SystemExit(f"{movie} has no pixel size; pass --pixel-size-um")
        settings.add((fps, um))
        conf = replace(cfg, suggest=replace(cfg.suggest, context_frames=frames_of(CONTEXT_S, fps)))
        half = frames_of(CLIP_S / 2, fps)
        for track, sub in clips.groupby("track_id"):
            tdf = tracks[tracks.track_id == track].sort_values("frame")
            centres = (sub.f_start.to_numpy(int) + sub.f_end.to_numpy(int)) // 2
            windows = [(int(c) - half, int(c) + half) for c in centres]
            for (_, lab), f in zip(sub.iterrows(), window_features(tdf, conf, fps, windows,
                                                                   um_per_px=um)):
                rows.append({"clip_id": lab.clip_id, "behaviour": lab.behaviour, **f,
                             "_fps": fps, "_um_per_px": um, "_clip_s": 2 * half / fps})
        print(f"{movie}: {len(rows)} clips so far", flush=True)
    if len(settings) != 1:
        raise SystemExit(f"the movies differ in frame rate or pixel size ({sorted(settings)})")
    pd.DataFrame(rows).to_parquet(args.out)
    print(f"{len(rows)} clips -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
