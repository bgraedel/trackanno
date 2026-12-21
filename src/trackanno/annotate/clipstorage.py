"""``trackanno clip-storage``: convert prepared clips between raw and h264 storage.

Raw to h264 encodes the cache on disk. Every other conversion cuts the pixels again from the original
movie under the recorded crops and intensity mapping, so h264 never turns back into raw by decoding
and a new quality never re-encodes a lossy video. Clip ids, crops, cache.json and features stay as
they are.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, ConfigError, load_config
from ..progress import NullReporter, Reporter
from .clips import (
    CACHE_FILE, H264, HEADER_FILE, MANIFEST_FILE, ORIGINS_FILE, PIXEL_FILES, RAW, ClipSpec,
    ClipStore, StagedWrite, cache_bytes, read_storage, stage_cut, stage_encode,
)

__all__ = ["convert_movie", "prepared_movies", "main"]


def prepared_movies(cfg: Config) -> list[str]:
    """Movies under ``paths.work_dir`` with clips cut."""
    work = Path(cfg.paths.work_dir)
    if not work.exists():
        return []
    return sorted(d.name for d in work.iterdir()
                  if d.is_dir() and (d / MANIFEST_FILE).exists() and (d / HEADER_FILE).exists())


def convert_movie(cfg: Config, movie_id: str, storage: str, crf: int,
                  reporter: Reporter | None = None) -> dict:
    """Store one movie's clips as ``storage`` (at ``crf`` for h264); returns what was done.

    Error messages leave out the movie id; the caller adds it.
    """
    reporter = reporter or NullReporter()
    out_dir = cfg.movie_dir(movie_id)
    marker = read_storage(out_dir)
    current = str(marker.get("storage", RAW))
    before = cache_bytes(out_dir, marker)
    freed = _remove_leftover(out_dir) if current == H264 else 0
    result = {"movie_id": movie_id, "from": current, "to": storage, "crf": crf,
              "bytes_before": before}
    if storage == current and (storage == RAW or int(marker.get("crf", -1)) == int(crf)):
        return {**result, "skipped": "already", "bytes_after": before - freed}
    header = json.loads((out_dir / HEADER_FILE).read_text(encoding="utf-8"))
    absent = [k for k in ("n_clips", "frames", "size") if k not in header]
    if absent:
        raise ValueError(f"cache.json has no {', '.join(absent)}; prepare it again with redo")
    if int(header["n_clips"]) == 0:
        return {**result, "skipped": "no clips", "bytes_after": before - freed}
    manifest = pd.read_parquet(out_dir / MANIFEST_FILE)
    if int(header["n_clips"]) != len(manifest):
        raise ValueError("cache.json and clips.parquet disagree; prepare it again with redo")
    recuttable = _recuttable(out_dir, header)

    staged = StagedWrite(out_dir)
    try:
        for name in PIXEL_FILES[current]:
            staged.drop(name)
        # Checked again at commit; this spares a cut that could not be committed.
        staged.check_drops()
        if current == RAW:
            reason = ClipStore._inconsistent(out_dir, manifest, header, marker)
            if reason:
                raise ValueError(f"{reason}; prepare it again with redo")
            shape = (len(manifest), int(header["frames"]), int(header["size"]))
            written = stage_encode(out_dir / CACHE_FILE, shape, crf, staged,
                                   lambda it: reporter.track(it, f"{movie_id}  compressing clips"))
        else:
            written = _recut(cfg, movie_id, out_dir, manifest, header, recuttable, staged,
                             storage, crf,
                             lambda it: reporter.track(it, f"{movie_id}  cutting clips"))
    except BaseException:
        staged.discard()
        raise
    staged.commit()
    left = 0
    if storage == H264:
        try:
            left = (out_dir / CACHE_FILE).stat().st_size
        except FileNotFoundError:
            pass
    return {**result, "bytes_after": written + left, "left_raw": bool(left),
            "recut_exact": recuttable}


def _remove_leftover(out_dir: Path) -> int:
    """Remove a clips.dat an earlier conversion could not, now the video stands for it; returns
    the bytes freed."""
    path = out_dir / CACHE_FILE
    try:
        size = path.stat().st_size
        path.unlink()
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise OSError(f"the old {CACHE_FILE} is still open in another program, such as the "
                      f"annotation window ({exc}); close it and run again") from exc
    return size


def _recuttable(out_dir: Path, header: dict) -> bool:
    """Whether the cache records the crops and intensity mapping to cut it again exactly."""
    intensity = header.get("intensity")
    return (isinstance(intensity, dict) and {"lo", "hi"} <= set(intensity)
            and (out_dir / ORIGINS_FILE).exists())


def _file_name(path: str) -> str:
    """The file name in a path written on Windows or POSIX."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def _other_source(recorded: dict, movie) -> str:
    """How ``movie`` differs from the source ``recorded`` in cache.json, or ""."""
    now = movie.describe()
    differ = []
    if recorded.get("source_file") and \
            _file_name(recorded["source_file"]) != _file_name(now["source_file"]):
        differ.append(f"file {_file_name(recorded['source_file'])}, found "
                      f"{_file_name(now['source_file'])}")
    for key in ("series", "channel", "n_frames", "height", "width"):
        if recorded.get(key) is not None and int(recorded[key]) != int(now[key]):
            differ.append(f"{key} {recorded[key]}, found {now[key]}")
    return "; ".join(differ)


def _recut(cfg: Config, movie_id: str, out_dir: Path, manifest: pd.DataFrame, header: dict,
           recuttable: bool, staged: StagedWrite, storage: str, crf: int, progress) -> int:
    """Cut ``manifest``'s clips again from the movie, as they were first cut, into ``staged``
    as ``storage``; returns the bytes staged."""
    from ..video.movies import Normalizer, open_movie

    anew = "cut it anew with `trackanno prepare --stage clips --force`"
    if not recuttable:
        raise ValueError("this cache does not record its crops and intensity mapping, so it "
                         f"cannot be cut again as it was; {anew}")
    names = [f.name for f in fields(ClipSpec)]
    absent = [k for k in [*names, "row"] if k not in manifest.columns]
    if absent:
        raise ValueError(f"clips.parquet has no {', '.join(absent)} column; {anew}")
    manifest = manifest.sort_values("row", kind="stable")
    if not np.array_equal(manifest["row"].to_numpy(), np.arange(len(manifest))):
        raise ValueError(f"clips.parquet rows are not 0..{len(manifest) - 1}; {anew}")
    specs = [ClipSpec(**{k: row[k] for k in names}) for row in manifest.to_dict("records")]
    frames, size = int(header["frames"]), int(header["size"])
    origins = np.load(out_dir / ORIGINS_FILE)
    if origins.shape != (len(specs), frames, 2):
        raise ValueError(f"{ORIGINS_FILE} does not match clips.parquet; {anew}")
    intensity = header["intensity"]
    normalizer = Normalizer(float(intensity["lo"]), float(intensity["hi"]))

    try:
        movie = open_movie(cfg, movie_id)
    except (FileNotFoundError, IndexError, ValueError) as exc:
        raise FileNotFoundError(f"the original movie is not under {cfg.paths.video_dir} "
                                f"({exc}); it is needed to cut the clips") from exc
    try:
        other = _other_source(header.get("movie") or {}, movie)
        if other:
            raise ValueError(f"the movie found is not the one the clips were cut from ({other}); "
                             "set --video-dir or the channel to that one")
        need = max(s.f_end for s in specs)
        if need > movie.n_frames:
            raise ValueError(f"the clips need {need} frames but the movie has {movie.n_frames}")
        return stage_cut(movie, specs, origins, size, normalizer, frames, staged, storage, crf,
                         progress)
    finally:
        movie.close()


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trackanno clip-storage",
        description="Store prepared clips raw or as h264 video. Close the annotation window "
                    "first. Going to raw, or to a new h264 quality, cuts the clips again from "
                    "the original movies.",
    )
    p.add_argument("--config", default="config.yaml",
                   help="path to config.yaml (default: ./config.yaml)")
    p.add_argument("--to", choices=(RAW, H264), default=None,
                   help="storage to convert to (default: clips.storage)")
    p.add_argument("--crf", type=int, default=None,
                   help="h264 quality, x264 CRF 0 to 51 (default: clips.crf)")
    p.add_argument("--movies", nargs="*", default=None, metavar="ID",
                   help="only these movie ids (default: all prepared)")
    p.add_argument("--video-dir", default=None, help="override paths.video_dir")
    return p


def main(argv: list[str] | None = None) -> int:
    from ..progress import ConsoleReporter

    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.video_dir:
        cfg.paths.video_dir = Path(args.video_dir).expanduser().resolve()
    storage = args.to or cfg.clips.storage
    crf = int(cfg.clips.crf if args.crf is None else args.crf)
    if not 0 <= crf <= 51:
        print(f"error: --crf must be 0 to 51, got {crf}", file=sys.stderr)
        return 2

    movies = prepared_movies(cfg)
    if args.movies:
        missing = sorted(set(args.movies) - set(movies))
        if missing:
            print(f"error: not prepared: {', '.join(missing)}", file=sys.stderr)
            return 2
        movies = [m for m in movies if m in set(args.movies)]
    if not movies:
        print(f"error: no prepared movies under {cfg.paths.work_dir}", file=sys.stderr)
        return 2

    reporter = ConsoleReporter()
    target = f"h264 (crf {crf})" if storage == H264 else "raw"
    failed, left, before, after = 0, 0, 0, 0
    for movie_id in movies:
        try:
            done = convert_movie(cfg, movie_id, storage, crf, reporter)
        except Exception as exc:
            # One bad movie is reported; the rest still convert.
            known = isinstance(exc, (OSError, ValueError, RuntimeError))
            print(f"  ! {movie_id}: {exc if known else f'{type(exc).__name__}: {exc}'}",
                  file=sys.stderr)
            failed += 1
            continue
        before += done["bytes_before"]
        after += done["bytes_after"]
        size = f"{done['bytes_before'] / 1e6:.0f} MB -> {done['bytes_after'] / 1e6:.0f} MB"
        note = f"{done['skipped']}, {size}" if done.get("skipped") else size
        print(f"  {movie_id}: {target} ({note})")
        if done.get("left_raw"):
            print(f"  ! {movie_id}: the old {CACHE_FILE} could not be removed and still takes "
                  "its space; close the annotation window and run again", file=sys.stderr)
            left += 1
        if storage == H264 and not done.get("skipped") and not done["recut_exact"]:
            print(f"  ! {movie_id}: its cache.json records no intensity mapping, so the way "
                  "back to raw is `trackanno prepare --stage clips --force`, which cuts under "
                  "the current mapping")
    print(f"{len(movies) - failed} of {len(movies)} movies stored as {target}; clip pixels "
          f"{before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")
    return 1 if failed or left else 0


if __name__ == "__main__":
    raise SystemExit(main())
