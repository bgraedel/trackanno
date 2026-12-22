# Detection and the clip cache

```bash
trackanno prepare --list                       # visible movies
trackanno prepare                              # every movie not yet prepared
trackanno prepare --movies MOVIE_A --force     # redo one
trackanno prepare --limit-frames 100           # smoke test
trackanno prepare --self-test --tile 320       # compare tiled and whole-frame inference
```

`--device`, `--tile`, `--batch`, `--model`, `--video-dir` and `--work-dir`
override the config for one run.

**Device.** `detection.device: auto` takes the first CUDA device, then MPS, then
the CPU. A named device that is absent is reported and the run uses the CPU. The
log names the device actually used. The CPU takes one tile at a time, whatever
`detection.batch` says. Detection stops with an error when free RAM falls below
1 GB.

**Tiling.** Each frame is cut into overlapping tiles (`tiling.tile`,
`tiling.overlap`), run as one batch, mapped back to full-frame coordinates and
merged with a class-agnostic NMS (`tiling.merge_iou`). A box cut by an interior
tile border gives way to the neighbouring tile's complete copy. Frames that fit
one tile skip tiling.

**Reading.** Detection reads each frame once and reads the next ones while the
detector runs. With `normalize.mode: per_frame` a frame's levels are measured as
it is read; `fixed` samples 20 frames first. Cutting clips reads the movie once
more, so a movie on a slow network share is best copied to a local disk.

## Tracking

The merged full-frame boxes drive an ultralytics tracker directly.
`tracking.backend` takes `tracktrack` (default, for crowded scenes with
occlusion), `bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, or
`greedy`, a nearest-centroid tracker that suits high frame rates.
`tracking.overrides` passes parameters to the tracker. Tracks shorter than
`tracking.min_track_length` frames are dropped.

## Output

In `work/<movie_id>/`:

| file | contents |
|---|---|
| `tracks.parquet` | every detection, in full-frame coordinates |
| `instance_features.npy` | detector embeddings, row-aligned with `tracks.parquet` (`features.enabled`) |
| `norm.json` | the intensity mapping the detector sees, and the range the clip cache maps to 8 bits |
| `detect_done.json` | detection marker and fingerprint |
| `clips.parquet` | one row per clip, with its crop rectangle and scale |
| `clip_boxes.arrow` | overlay geometry in cache coordinates, one record batch per clip |
| `clips.dat` | cropped pixels, uncompressed `uint8` memmap |
| `clips.h264`, `clip_offsets.npy`, `clip_storage.json` | the same pixels as H.264 video, instead of `clips.dat` ([Clip storage](#clip-storage)) |
| `cache.json` | cache header, with the raw intensities of 0 and 255 |
| `beats.npz` | beat series of the tracks, so training and `predict` need not compute them |
| `prepare_done.json` | clip-stage marker; re-running skips finished movies |

By default the cache is uncompressed so a clip loads with one contiguous read. Keep
`paths.work_dir` on a local disk; `trackanno prepare` warns when it is on a
network share.

Caches cut before `clip_boxes.arrow` hold `clip_boxes.parquet`, one table per
movie; the annotation screen shows their clips without overlay. `trackanno
upgrade-boxes --config <path>` rewrites them per clip without re-detecting;
`trackanno prepare` does the same for movies it finds already prepared.

Each movie is committed at once: files are written beside their final names and
renamed at the end, so a cancelled run leaves the previous cache intact.

## Clip storage

`clips.storage` sets how clip pixels are kept on disk:

| value | files | size | reading a clip |
|---|---|---|---|
| `raw` (default) | `clips.dat` | 1 byte per pixel | one contiguous read |
| `h264` | `clips.h264`, `clip_offsets.npy`, `clip_storage.json` | 1/6 to 1/8 at `crf: 18` | 70 to 110 ms to decode on Windows; the clips ahead are decoded in the background |

h264 is lossy. Only the annotation window shows clip pixels: beat measurements,
features, the kymograph, suggestions, predictions and rendered movies come from the
tracks and the original movies, and do not change. What changes is what the
annotator sees. `clips.crf` trades size against error (x264's CRF, 0 to 51):

| `crf` | size vs raw | pixel error vs camera noise |
|---|---|---|
| 0 | 1/1.7 to 1/2 | none, lossless |
| 12 | 1/3 to 1/4 | 0.3 |
| 18 | 1/6 to 1/8 | 0.65 |
| 23 | 1/30 to 1/70 | 1.0 to 1.05; the noise is smoothed away, then fine detail |
| 28 | 1/160 to 1/250 | 1.1 to 1.25; blocky background |

Measured on 56 clips each of two real projects (RMS error over the frame-to-frame
noise of the background, 4 to 5 of 256 levels). On simulated beating cells, `crf: 18`
kept 96% or more of the flagellum's frame-to-frame signal and left it no further from
the noise-free cell than the raw clip was; at 23 that fell to 89% and the error passed
the noise.

The setting applies to movies cut from then on; a project can hold movies of both
kinds. To switch movies already cut, either way, close the annotation window and cut
them again from the original movies with `trackanno prepare --stage clips --force`.
The same tracks and clip settings give the same clip ids, so labels carry over.

An h264 cut encodes each clip once its last frame is cut, so no raw pixels reach the
disk. The clips in progress are held in memory: at most 0.8 GB per movie on a 71 GB
project of 50-frame, 256 px clips.

`clips.h264` holds each clip as a greyscale H.264 stream, back to back, each starting
with a keyframe; `clip_offsets.npy` holds each clip's byte range. The encoder is the ffmpeg
that `imageio-ffmpeg` installs, so there is nothing else to install.

## Crops

The crop is sized to contain the animal plus `clips.pad` of margin. Crops larger
than `clips.crop_size` are downscaled, with the `scale` recorded so every cached
pixel maps back to an original coordinate. A crop overhanging the movie border is
zero-padded. `clips.follow` sets how the crop moves within a clip:

| value | crop |
|---|---|
| `smooth` | moving average of the track centre (default) |
| `fixed` | one crop for the whole clip; all motion visible |
| `track` | re-centred every frame; translation invisible |

`clips.window_mode` sets how many clips are cut: `first` (the movie's first
window), `first_per_track` (each track's first full window) or `all` (every
window, default). `clips.stride` spaces them; equal to `clips.frames` they tile.
A window needs `clips.min_clip_frames` detected frames.

## The frame edge

`tracking.border_margin_px` (0, off) excludes detections whose box comes within
that many pixels of the frame edge. Keypoints on an animal cut off by the frame
are unreliable. Excluded frames count as missing; the track stays.
`tracking.border_max_frac` is the share of one clip's frames allowed at the edge
before the clip is dropped (`0.0` drops any clip that reaches it). Dense
prediction skips such windows with a `skip_reason`. Detection reports how many
tracks reached the edge.

## Shared models

**Choose shared model...** (Configure page and *New project*) lists the models a
registry offers, downloads the chosen one into a shared cache and applies the
settings it was trained with. Only models this project can run are listed.

```yaml
model:
  source: trypanosome-pose   # registry id or https URL; "" uses paths.model
  version: v2
  sha256: 9f3c...            # written on the first fetch, pins the weights
```

`model.source` outranks `paths.model`. Picking a `.pt` with **Browse** clears it.

The registry is a GitHub release holding `index.json`. Each entry names an
`id`, `version`, `framework`, `task`, `url`, `sha256` and optionally keypoint
names, edges, detection and tiling settings under `config`, and `assumes`
(frame rate, pixel size) that is checked and warned about, never applied.
trackanno runs `ultralytics` `detect` and `pose` models; other entries are listed
as not runnable.

Security rules, since loading a checkpoint runs code:

* The registry URL is a machine setting (state directory, or
  `TRACKANNO_MODEL_REGISTRY`), never a project one. It takes
  `github://owner/repo[@tag]` or an https URL to an `index.json`.
* https only; a download whose sha256 does not match is deleted.
* A cache hit never touches the network.

## Detecting on one machine, annotating on another

| stage | writes | needs |
|---|---|---|
| `--stage detect` | `norm.json`, `tracks.parquet`, `instance_features.npy`, `detect_done.json` | the model, a GPU |
| `--stage clips` | `clips.dat` (or the h264 files), `clips.parquet`, `clip_boxes.arrow`, `cache.json`, `prepare_done.json`, `beats.npz` | the movie |

Only the first group has to travel.

```bash
# on the GPU box
trackanno prepare --config /data/proj/config.yaml --stage detect --device 0 \
    --video-dir /mnt/scope/run7 --work-dir /scratch/run7

# where you annotate: copy work/, then run Detect & crop
rsync -a server:/scratch/run7/ ./work/
```

Without `--stage`, each movie gets what it is missing. The Detect & crop page
marks such a movie `[detected]` and the button reads **Cut clips**, which needs
no model.

`detect_done.json` fingerprints the settings that change detection (detection,
tiling, tracker, features, normalisation, channel, z, fps, centerline) and the weights'
sha256; device, batch and `--tile` are left out. `prepare_done.json` fingerprints
the clip keys (`clips.*`, `tracking.min_track_length`, `tracking.border_*`).
A movie whose fingerprint does not match is reported with the changed keys,
marked `[ stale ]` and skipped, since new track ids or a new clip grid orphan the
labels. `--force` (or "redo movies that are already prepared") redoes it;
`--stage clips --force` re-cuts without detecting.

## Pose models

Set `detection.task: pose`. The keypoint count comes from the checkpoint; the
names go in `keypoints.nodes` (placeholders `kp0`, `kp1`, ... until renamed).
Order matters: keypoint 0 is the head, 1 the body base, 1 onwards the flagellum
chain. On the Keypoints tab, **Read from model file** takes the count from the
checkpoint, a rename carries through the skeleton links, and **connect in
order** wires 0-1, 1-2, and so on. `edges` affect display only.

## Centerline model

With `detection.task: centerline` a second model traces the whole flagellum of
every tracked cell. It needs two files:

```yaml
paths:
  model: path/to/detect3.pt          # detector with animal, body and flagellum classes
detection:
  task: centerline
centerline:
  checkpoint: path/to/v22_e3.ckpt    # v21 or later
tiff:
  pixel_size_um: 0.325               # the beat smoothing is in um; ND2 records it
```

On the Configure page, pick the detector and the task `centerline`; the
checkpoint field appears under it. Picking a detector with these three classes
offers the task.

The detector finds the animals, which are tracked, and in the same pass the body
and flagellum of each. Every tracked box is then cropped as the model was
trained: a stack of frames around it, the body and flagellum boxes as hints
(`centerline.hint_conf` is their minimum confidence), and the model's own curves
from earlier frames of the same track. The result is the keypoint columns: node 0
is the Head, nodes 1 onwards run from Base to Tip (129 for the current
checkpoints), and each node's confidence is the model's visibility there; the
Head has none, so its confidence is 1. `keypoints.nodes` is filled in with Head,
Base, C1, ..., Tip on the first run. One model pass per box makes this much slower
than detection alone. `centerline.stack_stride` is the number of frames between
the stack's planes, for a movie far above the frame rates the model was trained on.

The network code is bundled. Checkpoints before v21, which do not place the Head,
and the temporal v24 models are refused. Projects from before this task existed
(`detection.task: pose` with `centerline.enabled: true`) do not load until they
are switched to the three settings above; their movies then need detecting again.

The beat per frame (`inst_*`) smooths a centerline over 2 um rather than over
one keypoint segment, so every cell is smoothed alike whatever its length or
the magnification.

## ND2 files

ND2 movies are reduced to one 2D time series:

* each position becomes a movie, id `<stem>__P00`, `__P01`, ...
  (`nd2.positions: all` or a list);
* `nd2.channel` takes an index or a channel name (`"BF"`);
* `nd2.z` takes an index, or `max`, `mean` or `min` for a projection;
* `nd2.fps` and `nd2.pixel_size_um`: `auto` reads them from the file, a number
  overrides it.

TIFF carries no frame rate, so set `tiff.fps`. All four sit together on the Configure
page under **Frame rate and pixel size**.
