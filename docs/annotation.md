# The annotation screen

The Annotate page of the workflow window. With `ui.auto_advance: true`, picking a
value in a single-choice group commits the row and moves on once every
`required: true` group is filled. A multi-choice box never advances.

## Shortcuts

| key | action | `keys:` name |
|---|---|---|
| category keys | set a value (per option in `categories`) | |
| `Right` / `Enter` | commit and next clip | `next` |
| `Left` | previous clip | `prev` |
| `Tab` | next unannotated clip, after the last back to the first; in review: next disagreement | `next_unannotated` |
| `Space` | play / pause | `play_pause` |
| `o` | marker on / off | `overlay` |
| `s` | cycle the view: centred / locked | `stabilise` |
| `c` | outline neighbouring tracks | `context` |
| `+` / `-` / `0` | zoom in / out / reset | `zoom_in`, `zoom_out`, `zoom_reset` |
| `u` | mark uncertain | `uncertain` |
| `n` | type a note (`Esc` or `Enter` to leave) | `notes` |
| `Backspace` | clear this clip's annotation; with a shape selected, delete the shape | `clear` |
| `Ctrl+Z` | undo the last annotation | `undo` |
| `,` / `.` | previous / next frame (pauses) | `frame_prev`, `frame_next` |
| `m` | open or close the metrics window | `metrics` |
| `f` | mark or unmark the frame on screen | `mark_frame` |
| `d` | next drawing tool, then none | `draw` |
| `Delete` | delete the selected shape | `delete_shape` |

The `?` button lists the bindings in effect. A `keys:` binding that is also a category
key is dropped with a warning; the category keeps the key.

## The view

The **show** menu in the top bar holds the display toggles:

* **marker** (`o`) outlines the animal being judged;
* **neighbours** (`c`) outlines the other tracks in the crop;
* **keypoints** draws the pose skeleton (pose projects only);
* **contrast bar** shows the [contrast](#contrast) bar under the clip;
* **kymograph** shows the [curvature kymograph](#curvature-kymograph) (pose projects only);
* **movie name** names the source movie in the side panel and the metrics window;
  untick it to judge clips blind to their movie;
* **shapes** (`d`) shows the [drawing tools](#drawing-shapes) and the shapes drawn;
* **metrics window** (`m`) opens the [metrics window](#the-metrics-window).

**view (s)** switches between two display transforms of the same cached pixels:

* **centred**: one view for the whole clip, centred on the track's median
  position. All motion is visible.
* **locked**: re-centred every frame. Best for body shape and beat; translation
  is invisible.

Zoom magnifies the crop without resampling the cache.

## Contrast

The bar under the clip shows the clip's histogram and the display window over
it. **contrast bar** in the show menu hides it; its settings still apply. Drag a limit to
move it, or drag between the limits to move both. The numbers are raw movie intensities.

* **auto: clip**: limits at the 0.5th and 99.5th percentile of the whole clip.
* **auto: frame**: the same per frame; brightness can change between frames.
* **fixed**: the limits set by dragging, kept for every clip. Dragging switches
  to fixed.

**gamma** below 1 brightens dim pixels, above 1 darkens them. **reset** returns
to auto: clip and gamma 1. Zero padding outside the movie frame is left out of
the auto limits.

The clip cache maps each movie's 0.01st to 99.99th percentile to 8 bits, one
mapping for all frames, so the contrast set here does not flicker and clips
almost nothing.

These toggles (marker, neighbours, keypoints, view, zoom, contrast bar, contrast
mode, gamma, kymograph, movie name, shapes) are remembered per user in `view.ini` in the state directory,
not in `config.yaml`.

## Curvature kymograph

On a pose project a panel under the clip shows the flagellum's signed curvature
along arclength (vertical, base at top) against time (horizontal). A travelling
wave shows as diagonal stripes, a standing wave as vertical ones, a mistracked
frame as a gap. Clicking moves the clip to that frame. **kymograph** in the show menu
hides it.

A smoothing spline is fitted through the keypoint chain from Base to Tip
(ordered by `keypoints.edges`; the Head is left out) each frame and
differentiated analytically. On a centerline project the curve is first
smoothed over 2 um, the same for every cell and magnification, rather than with
a tolerance per point, which on 129 close points would erase the small bends.
`ui.kymo_sign: canonical` flips each clip so its time-averaged shape has
positive curvature, where that sign is clear; otherwise the clip is shown as
measured and the panel says "sign not determined". `raw` never flips.

## Marking frames

`f` marks the frame on screen, or unmarks it. A marked frame has an accent frame round the
picture and **marked** in its corner, and the side panel lists the clip's marked frames,
counted from 1. Clicking a frame there goes to it; its `×` unmarks it. Marks are part of the annotation: they are saved, undone and cleared
(`Backspace`) with the label, and like a note they are not saved while a required group is
unset. A clip is `clips.frames` long ([configuration](configuration.md)).

The CSV keeps them in `marked_frames` as movie frames, which join straight onto the
keypoints in `tracks.parquet`. The Head-Base angle at each marked frame of the clips labelled
`good` in `quality`, and its change from the mark before:

```python
import numpy as np
import pandas as pd

from trackanno.annotate.store import decode_marks
from trackanno.config import load_config

cfg = load_config("config.yaml")
labels = pd.read_csv(cfg.paths.csv)
chosen = labels[labels["quality"].fillna("").str.split("|").map(lambda q: "good" in q)]
marks = chosen.assign(frame=chosen["marked_frames"].map(decode_marks)).explode("frame")
marks = marks.dropna(subset=["frame"]).astype({"frame": int})

kp = pd.concat(
    group.merge(pd.read_parquet(cfg.movie_dir(movie_id) / "tracks.parquet"),
                on=["track_id", "frame"])
    for movie_id, group in marks.groupby("movie_id"))

head, base = cfg.keypoints.nodes.index("Head"), cfg.keypoints.nodes.index("Base")
dx = kp[f"kp_x_{base}"] - kp[f"kp_x_{head}"]
dy = kp[f"kp_y_{base}"] - kp[f"kp_y_{head}"]
kp["angle_deg"] = np.degrees(np.arctan2(-dy, dx))    # counterclockwise on screen
kp = kp.sort_values(["clip_id", "frame"])
kp["turn_deg"] = (kp.groupby("clip_id")["angle_deg"].diff() + 180) % 360 - 180
```

`kp_x_i`, `kp_y_i` and `kp_c_i` (confidence) are keypoint `i` in the order of
`keypoints.nodes`, in movie pixels. The change between two marks takes the short way round,
so a turn of more than 180° between them needs a mark in between.

## Drawing shapes

**shapes** in the show menu puts the drawing tools over the top right corner of the clip,
one symbol per tool, and draws the shapes on the frame on screen. Clicking a symbol draws
with it, clicking it again stops. `d` steps through the tools, then none, and shows them if
they are hidden. Drawing pauses the clip.

| kind | drawn by |
|---|---|
| point | a click |
| line | a drag, or a click on each end |
| freehand | a drag |

Holding a line or freehand symbol, or right clicking it, opens its settings:

* **smoothing** (freehand): the pen trails the pointer on a string this many screen pixels
  long, drawn as a thin line, and moves only when the string is pulled taut, so hand jitter
  shorter than the string is mostly left out. The curve starts where it was pressed and on
  release catches up to where it was let go. **off** follows the pointer exactly.
* **arrow at the end** (line): an arrowhead where the line was finished. A line's points
  are always saved from where it was started to where it ended, so this changes the
  drawing, not the data.

The settings apply at once and are kept per user in `view.ini`. The tool's `smoothing` and
`arrow` in `config.yaml` are where they start.

A right click drops a shape half drawn, or else stops drawing. A shape belongs to the frame
it was drawn on and shows only there, in either view and at any zoom.

A shape just drawn is selected, shown over a light band. With no tool picked, clicking a
shape selects it and clicking elsewhere drops the selection, as does leaving its frame.
`Delete` deletes the selected shape, and so does `Backspace`, which without a selection
clears the label. The side panel lists the clip's shapes by frame and tool; clicking one
goes to its frame and selects it, its `×` deletes it.

Shapes are part of the annotation, like [marked frames](#marking-frames): saved, undone and
cleared with the label, and not saved while a required group is unset.

The tools are set in `config.yaml`. Without a `shapes` section there is one tool per kind;
`shapes: []` turns drawing off. `smoothing` defaults to 10 on a freehand tool, `arrow` to
false on a line. A saved shape whose tool is no longer listed is drawn grey.

```yaml
shapes:
  - {name: axis, kind: line, color: "#A6D854"}
  - {name: heading, kind: line, color: "#66C2A5", arrow: true}
  - {name: tip, kind: point, color: "#E7298A"}
  - {name: flagellum, kind: freehand, color: "#8DA0CB", smoothing: 15}
```

They are saved beside the CSV, `annotations.csv` giving `annotations.shapes.jsonl`, one
shape per line:

```json
{"clip_id": "m1__t0007__f000150", "movie_id": "m1", "frame": 163, "tool": "axis", "kind": "line", "xy": [[412.5, 230.25], [440.0, 251.75]]}
```

`frame` is the movie frame and `xy` the points in movie pixels to 0.01 px, from where the
shape was started. The file is written with the CSV under its lock, and `repair-links` moves
shapes along with their labels. `shapes_table` gives one row per point, which joins onto
`tracks.parquet` by `movie_id` and `frame`. The length of each line:

```python
import numpy as np

from trackanno.annotate.shapes import shapes_path, shapes_table
from trackanno.config import load_config

cfg = load_config("config.yaml")
points = shapes_table(shapes_path(cfg.paths.csv))
# clip_id, movie_id, frame, shape, tool, kind, point, x, y
ends = (points[points["kind"] == "line"]
        .pivot(index=["clip_id", "frame", "shape"], columns="point", values=["x", "y"]))
length_px = np.hypot(ends["x"][1] - ends["x"][0], ends["y"][1] - ends["y"][0])
```

## The metrics window

`m` opens a window beside the annotation page that follows the clip on screen. It lists
every column of the clip's row in the feature table, with a filter on the name. The table is the current
`work/clip_features.parquet`, written when the model is trained on the Model page and read
again when a retrain rewrites it. Without one the window says so, and the list holds only the
columns with a per-frame curve, without values, so the curves still open. Hovering a row says
what the column is; the [measurements](measurements.md) page defines them.

Rows marked with a small wave have a value per frame: the `inst_*` columns and the
trajectory, body and shape columns read from one series, such as `speed` for `speed_p90`
or the rate of the Head-Base axis for `body_rotation_speed`. Clicking one plots it under
the clip in place of the kymograph; clicking it again, or **back to kymograph**, returns.
The curve is computed over the whole track, as for the feature table, and shown over the
clip's frames. Frames the clip value leaves out are grey: an `inst_*` frame outside the cone
of influence. The dashed line is the value in the table, drawn when it is a mean, median,
90th percentile or maximum of the curve. The `wave_*`, path and context columns have no
curve.

`inst_freq_hz` and `inst_freq_sd_hz` open a spectrogram: the wavelet power along the
flagellum at 48 frequencies from 1.5 Hz to 0.35 times the frame rate, frequency on a log
scale and log power as colour (inferno, black to pale yellow) over its range inside the
cone of influence. The white line is `inst_freq_hz`. Below the thin line the power is
grey: that area is outside the cone of influence, where the wavelet reaches past the
ends of the track or a gap and is not trusted.

### Filtering the queue by a value

Right-clicking a row offers to show only the clips at or above, or at or below, the clip's
value, and equal to it when the value is a whole number such as `inst_direction` or
`inst_uncertain`. On a clip without a row the offer starts from the column's median. The
condition goes to the list at the top of the window:

* the comparison button cycles `>=`, `<=`, `==`;
* the value is typed in its box; `Enter` applies it, `Esc` puts it back, and either
  returns the keys to the annotation page;
* `x` removes the condition, **clear all** removes every one.

The queue then holds only the clips that meet every condition, in both modes and within
the movie combo's choice; two conditions on one column make a range, such as
`speed_mean >= 5` and `speed_mean <= 20`. A clip without a row in the feature table, or
with no value in the column, fails. The window says how many clips meet them; when none
does, the counter in the bottom bar says so. While any condition is set, a button beside
the movie combo shows them (**where ...**) and opens the window. The conditions are kept
for the session, not saved. Without a feature table no condition can be added.

### Pinning a column

Right-clicking a row also offers **pin to top**. Pinned columns stay above the list in the
order they were pinned, whatever the filter, and are kept per user in `view.ini`. A pinned
column the clip has no value for shows `-`. `×` or **unpin** in the same menu removes it.

## Modes

The **mode** combo switches between two queues with the same keys and widgets.

| mode | queue |
|---|---|
| **annotate** | clips still to do |
| **review labelled** | clips already labelled, oldest first |

In **review labelled**:

* a pick rewrites the label and the clip stays on screen; `Right` advances;
* the side panel shows the annotator, the timestamp, *marked uncertain*, and
  where the cross-validated model disagrees with the label;
* `Tab` jumps to the next clip where it disagrees.

The comparison uses the cross-validated predictions in
`work/cv_predictions.parquet` (each clip scored by a model fitted without its
movie), not the saved model, which was fitted on these labels. Clips in the
audit holdout, clips without features and clips labelled since the last fit have
no fold prediction and are skipped by `Tab`. Reviewing does not move the resume
point or change `selected_by`.

## Clip order

The annotate queue is a seeded shuffle of all clips (`ui.shuffle`), filtered by
the **movie** combo and by any [conditions on a value](#filtering-the-queue-by-a-value)
set in the metrics window. The shuffle is the same in every session; clips added
later fall in between without moving the others.

On start the screen opens where the last session left off: the same clip, the
same movie filter and the same selector picks queued after it. Feature
conditions are not kept, and neither are picks queued while they were set. This
is kept in `work/.gui_state.json` for one annotation CSV; with none, or for
another CSV, it opens at the first unannotated clip.

`suggest.select_rule: "margin"` (quote it: unquoted `off` is a YAML boolean)
moves the clips the model is least sure about (smallest gap between the top two
classes) to the front, once a model has passed its reliability gate. A batch of
20 is ranked after each background refit (`suggest.retrain_every` labels) and
inserted right after the clip on screen. A reopened session keeps the picks
queued last session and ranks a new batch only if there were none or the model
file has changed. Audit-holdout clips are never ranked,
so the labelled part of the holdout stays a random sample. `"off"` (default)
keeps the shuffle. With selection on, the labelled set is not a random
sample; `selected_by` records which rows the selector chose.

## The CSV

The CSV is the state: a clip whose `clip_id` is in it is done. Each annotation
is appended and `fsync`ed immediately; edits rewrite the file atomically under a
`<csv>.lock` file.

```
clip_id, movie_id, source_file, series, channel, track_id, f_start, f_end,
crop_x0, crop_y0, crop_w, crop_h, scale,
<one column per category group>, uncertain, notes, annotator, timestamp_utc,
dwell_s, suggested, suggest_conf, suggest_shown, selected_by, audit_holdout,
marked_frames
```

Multi-choice values are `|`-joined, as are the [marked frames](#marking-frames). The
[drawn shapes](#drawing-shapes) are in a file of their own. With `tracks.parquet`, the
identity and geometry columns map a label back to the original movie:

```python
original_x = crop_x0 + cache_x / scale
original_y = crop_y0 + cache_y / scale
```

`suggested`, `suggest_conf` and `suggest_shown` record the model's answer and
whether the annotator saw it. `selected_by` is empty when the selector did not
choose the clip (not the same as "random"), or one line of JSON with the rule,
score, rank and the model's prediction:

```python
from trackanno.annotate.store import decode_provenance

why = labels["selected_by"].map(decode_provenance)
selected = labels[why.map(lambda d: d.get("rule") == "margin")]
```
