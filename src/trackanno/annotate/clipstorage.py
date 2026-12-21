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
    CACHE_FILE, H264, HEADER_FILE, MANIFEST_FILE, ORIGINS_FILE, RAW, ClipSpec, ClipStore,
    StagedWrite, cache_bytes, cut_pixels, drop_video, encode_cache, read_storage,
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
    """Store one movie's clips as ``storage`` (at ``crf`` for h264); returns what was done."""
    if storage not in (RAW, H264):
        raise ValueError(f"storage must be {RAW!r} or {H264!r}, got {storage!r}")
    reporter = reporter or NullReporter()
    out_dir = cfg.movie_dir(movie_id)
    manifest = pd.read_parquet(out_dir / MANIFEST_FILE)
    header = json.loads((out_dir / HEADER_FILE).read_text(encoding="utf-8"))
    marker = read_storage(out_dir)
    current = str(marker.get("storage", RAW))
    result = {"movie_id": movie_id, "from": current, "to": storage, "crf": crf,
              "bytes_before": cache_bytes(out_dir),
              "recut_exact": _recuttable(out_dir, header)}
    if storage == current and (storage == RAW or int(marker.get("crf", -1)) == int(crf)):
        return {**result, "skipped": "already stored so", "bytes_after": result["bytes_before"]}
    if manifest.empty or int(header.get("n_clips", -1)) != len(manifest):
        raise ValueError(f"{movie_id}: cache.json and clips.parquet disagree; prepare it again "
                         "with redo")

    shape = (len(manifest), int(header["frames"]), int(header["size"]))
    staged = StagedWrite(out_dir)
    try:
        if current == RAW and storage == H264:
            reason = ClipStore._inconsistent(out_dir, manifest)
            if reason:
                raise ValueError(f"{movie_id}: {reason}; prepare it again with redo")
            encode_cache(out_dir / CACHE_FILE, shape, crf, staged,
                         lambda it: reporter.track(it, f"{movie_id}  compressing clips"))
        else:
            raw = staged.path(CACHE_FILE)
            _recut(cfg, movie_id, manifest, header, raw, reporter)
            if storage == H264:
                encode_cache(raw, shape, crf, staged,
                             lambda it: reporter.track(it, f"{movie_id}  compressing clips"))
                raw.unlink()
            else:
                drop_video(staged)
    except BaseException:
        staged.discard()
        raise
    staged.commit()
    return {**result, "bytes_after": cache_bytes(out_dir)}


def _recuttable(out_dir: Path, header: dict) -> bool:
    """Whether the cache records the crops and intensity mapping to cut it again exactly."""
    return isinstance(header.get("intensity"), dict) and (out_dir / ORIGINS_FILE).exists()


def _recut(cfg: Config, movie_id: str, manifest: pd.DataFrame, header: dict, path: Path,
           reporter: Reporter) -> None:
    """Cut the raw pixels of ``manifest``'s clips again from the movie, as they were first cut."""
    from ..video.movies import Normalizer, open_movie

    out_dir = cfg.movie_dir(movie_id)
    intensity = header.get("intensity")
    if not _recuttable(out_dir, header):
        raise ValueError(
            f"{movie_id}: this cache does not record its crops and intensity mapping, so it "
            "cannot be cut again as it was; cut it anew with `trackanno prepare --stage clips "
            "--force`")
    manifest = manifest.sort_values("row", kind="stable")
    if not np.array_equal(manifest["row"].to_numpy(), np.arange(len(manifest))):
        raise ValueError(f"{movie_id}: clips.parquet rows are not 0..{len(manifest) - 1}")
    names = [f.name for f in fields(ClipSpec)]
    specs = [ClipSpec(**{k: row[k] for k in names}) for row in manifest.to_dict("records")]
    origins = np.load(out_dir / ORIGINS_FILE)
    normalizer = Normalizer(float(intensity["lo"]), float(intensity["hi"]))

    try:
        movie = open_movie(cfg, movie_id)
    except (FileNotFoundError, IndexError, ValueError) as exc:
        raise FileNotFoundError(f"{movie_id}: the original movie is not under "
                                f"{cfg.paths.video_dir}; it is needed to cut the clips") from exc
    try:
        recorded = header.get("movie", {})
        if (int(recorded.get("height", movie.height)), int(recorded.get("width", movie.width))) \
                != (movie.height, movie.width):
            raise ValueError(f"{movie_id}: the movie found is {movie.width}x{movie.height}, "
                             "not the one the clips were cut from")
        cut_pixels(movie, specs, origins, int(header["size"]), path, normalizer,
                   int(header["frames"]),
                   lambda it: reporter.track(it, f"{movie_id}  cutting clips"))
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
    failed, before, after = 0, 0, 0
    for movie_id in movies:
        try:
            done = convert_movie(cfg, movie_id, storage, crf, reporter)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"  ! {exc}", file=sys.stderr)
            failed += 1
            continue
        before += done["bytes_before"]
        after += done["bytes_after"]
        note = (" (already)" if done.get("skipped") else
                f" ({done['bytes_before'] / 1e6:.0f} MB -> {done['bytes_after'] / 1e6:.0f} MB)")
        print(f"  {movie_id}: {target}{note}")
        if storage == H264 and not done["recut_exact"] and not done.get("skipped"):
            print(f"  ! {movie_id}: its cache.json records no intensity mapping, so the way "
                  "back to raw is `trackanno prepare --stage clips --force`, which cuts under "
                  "the current mapping")
    print(f"{len(movies) - failed} of {len(movies)} movies stored as {target}; clip pixels "
          f"{before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
