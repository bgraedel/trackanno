"""The flagellum of every tracked cell, traced by a centerline checkpoint.

Runs on the tracks after tracking. Each tracked box gets a frame-stack crop, its body and flagellum
boxes as hints, and the model's own curves from earlier frames of the same track. Node 0 is the
Head; nodes 1.. are the model's points from Base to Tip, with the visibility head as their
confidence.

The detector that tracks the animals also finds the body and flagellum boxes; the checkpoint
places the Head.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import _resolve
from ..progress import NullReporter, Reporter
from ..video.readahead import ReadAhead
from .tiling import Detections

__all__ = ["CenterlineModel", "refine_tracks", "assign_parts", "split_parts",
           "check_part_classes", "node_names", "HEAD", "PART_CLASSES"]

# What the detector of a centerline project finds.
PART_CLASSES = ("animal", "body", "flagellum")

# Node 0 of the output.
HEAD = 0
# An animal box this far inside a stronger one is the body seen twice.
DEDUP_CONTAIN = 0.9

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
GREY_MEAN, GREY_STD = float(IMAGENET_MEAN.mean()), float(IMAGENET_STD.mean())


def check_part_classes(names: dict, needed_by: str, path) -> None:
    """Refuse a detector without the animal, body and flagellum classes."""
    missing = sorted(set(PART_CLASSES) - set(names.values()))
    if missing:
        raise ValueError(f"{needed_by}: {Path(path).name} has no {', '.join(missing)} class; "
                         "it needs a detector with animal, body and flagellum")


def _torch_device(device: str) -> str:
    from .tiling import resolve_device

    resolved = resolve_device(device)
    return f"cuda:{resolved}" if resolved.isdigit() else resolved


# --------------------------------------------------------------------------- #
# hint boxes
# --------------------------------------------------------------------------- #
def _dedup(xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray, animal: int) -> np.ndarray:
    """Indices to keep: an animal box mostly inside a stronger animal box is dropped."""
    keep = np.ones(len(cls), bool)
    order = [i for i in np.argsort(-conf) if cls[i] == animal]
    for n, i in enumerate(order):
        a = xyxy[i]
        area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
        for j in order[:n]:
            if not keep[j]:
                continue
            b = xyxy[j]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            if ix * iy / area >= DEDUP_CONTAIN:
                keep[i] = False
                break
    return np.flatnonzero(keep)


def assign_parts(xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray, names: dict) -> list[dict]:
    """Animal boxes, each with the body and flagellum box whose centre lies inside it.

    A part inside several animals goes to the one holding most of its area; per animal the
    most confident part wins."""
    ids = {v: k for k, v in names.items()}
    cells = [{"box": xyxy[i].tolist(), "body": None, "flag": None,
              "body_conf": 0.0, "flag_conf": 0.0}
             for i in range(len(cls)) if cls[i] == ids["animal"]]
    for kind, key in (("body", "body"), ("flagellum", "flag")):
        for j in np.flatnonzero(cls == ids[kind]):
            p = xyxy[j]
            cx, cy = 0.5 * (p[0] + p[2]), 0.5 * (p[1] + p[3])
            area = max((p[2] - p[0]) * (p[3] - p[1]), 1e-6)
            best, best_ov = None, 0.0
            for c in cells:
                b = c["box"]
                if not (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]):
                    continue
                ix = max(0.0, min(b[2], p[2]) - max(b[0], p[0]))
                iy = max(0.0, min(b[3], p[3]) - max(b[1], p[1]))
                if ix * iy / area > best_ov:
                    best, best_ov = c, ix * iy / area
            if best is not None and float(conf[j]) > best[f"{key}_conf"]:
                best[key], best[f"{key}_conf"] = p.tolist(), float(conf[j])
    return cells


def split_parts(dets: Detections, names: dict, animal_conf: float,
                part_conf: float) -> tuple[Detections, list[dict]]:
    """The animals among ``dets``, and for each its box with its body and flagellum boxes."""
    animal = {v: k for k, v in names.items()}["animal"]
    cls, conf = dets.cls.astype(int), dets.conf.astype(float)
    dets = dets.take(np.flatnonzero(conf >= np.where(cls == animal, animal_conf, part_conf)))
    dets = dets.take(_dedup(dets.xyxy.astype(float), dets.cls, dets.conf, animal))
    cells = assign_parts(dets.xyxy.astype(float), dets.cls, dets.conf, names)
    return dets.take(np.flatnonzero(dets.cls == animal)), cells


def node_names(n_points: int) -> list[str]:
    """Head, then ``n_points`` along the flagellum: Base, C1.., Tip."""
    return ["Head", "Base"] + [f"C{i}" for i in range(1, n_points - 1)] + ["Tip"]


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
@dataclass
class _Cell:
    track_id: int
    box: list
    body: list | None
    flag: list | None


class CenterlineModel:
    """A centerline checkpoint and the crop recipe it was trained on."""

    def __init__(self, cfg, reporter: Reporter | None = None):
        import torch

        from .centerline_net import crop_transform
        from .centerline_net.model import CenterlineNet

        self.reporter = reporter or NullReporter()
        section = cfg.centerline
        self.crop = crop_transform
        ckpt_path = _resolve(cfg.path.parent, section.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"centerline.checkpoint not found: {ckpt_path}")

        self.device = torch.device(_torch_device(cfg.detection.device))
        # A Lightning checkpoint is a pickle: trusted like the YOLO weights.
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ck["hyper_parameters"]
        if not hp["model"].get("head_point"):
            raise ValueError(f"{ckpt_path.name} does not place the Head; use a v21 or later "
                             "centerline checkpoint")
        if hp["model"].get("temporal"):
            raise ValueError(f"{ckpt_path.name} is a temporal (v24) model, which trackanno "
                             "cannot run")
        net = CenterlineNet.from_config({**hp["model"], "pretrained": False}, hp["crop"])
        net.load_state_dict({k[4:]: v for k, v in ck["state_dict"].items()
                             if k.startswith("net.")}, strict=True)
        self.net = net.eval().to(self.device)
        self.epoch = int(ck.get("epoch", -1))
        self.name = ckpt_path.name

        m, c = hp["model"], hp["crop"]
        self.W, self.H = int(c["width"]), int(c["height"])
        self.pad = float(c.get("box_pad", 1.15))
        self.hint = str(c.get("target_hint", "none"))
        self.edge_extend = float(c.get("edge_extend", 0.0))
        self.K = int(m["n_ctrl"])
        self.F = int(m.get("in_frames", 1))
        half = self.F // 2
        self.offsets = [int(v) for v in (m.get("frame_offsets") or range(-half, half + 1))]
        self.half = self.offsets.index(0)
        prev = bool(m.get("prev_channel", False))
        lags = sorted(int(v) for v in (m.get("prev_lags") or [])) if prev else []
        if prev and not lags:
            lags = [int(((hp.get("data") or {}).get("aug") or {}).get("prev_ctrl_lag", 2))]
        self.lags = lags

        self.batch = int(section.batch)
        self.reporter.log(
            f"centerline {self.name} (epoch {self.epoch}): {self.F} planes {self.offsets}, "
            f"history lags {self.lags or 'none'}, hint {self.hint}, crop {self.W}x{self.H}, "
            f"on {self.device}")

    @property
    def reach(self) -> int:
        """How many frames back and forth one prediction reads, in stack strides."""
        return max(max(abs(o) for o in self.offsets), max(self.lags, default=0))

    def _box_n(self, box, M) -> list[float]:
        ct = self.crop
        x0, y0, x1, y1 = (float(v) for v in box)
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        c = ct.normalize_points(ct.transform_points(corners, M), self.W, self.H)
        return [float(c[:, 0].min()), float(c[:, 1].min()),
                float(c[:, 0].max()), float(c[:, 1].max())]

    def inputs(self, cell: _Cell, planes_f: list[np.ndarray], frame_hw, history: list):
        """One crop's input tensor and its fit; ``history`` holds a frame-px curve or None per lag."""
        import cv2
        import torch

        ct = self.crop
        fit = ct.fit_crop_to_box(ct.extend_box_at_frame_edge(cell.box, frame_hw, self.edge_extend),
                                 crop_w=self.W, crop_h=self.H, pad=self.pad)
        planes = np.stack([(np.clip(ct.warp_image(g, fit.M, self.W, self.H), 0.0, 1.0) * 255.0)
                           .astype(np.uint8) for g in planes_f])
        rgb = cv2.cvtColor(planes[self.half], cv2.COLOR_GRAY2RGB)
        body = None if cell.body is None else self._box_n(cell.body, fit.M)
        flag = None if cell.flag is None else self._box_n(cell.flag, fit.M)
        rgb = ct.apply_target_hint(rgb, self.hint, self._box_n(cell.box, fit.M), body, flag)
        x_rgb = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x_rgb = torch.from_numpy(np.ascontiguousarray(x_rgb.transpose(2, 0, 1)))
        if self.F > 1:
            x_grey = torch.from_numpy((planes.astype(np.float32) / 255.0 - GREY_MEAN) / GREY_STD)
            x = torch.cat([x_grey, x_rgb[2:3]], 0)
        else:
            x = x_rgb
        for curve in history:
            n = (None if curve is None
                 else ct.normalize_points(ct.transform_points(curve, fit.M), self.W, self.H))
            x = torch.cat([x, torch.from_numpy(ct.draw_prev_curve(n, self.W, self.H))[None]], 0)
        return x, fit

    def predict(self, xs: list, dt: float):
        """``(points (B, K, 2), visibility (B, K), Head (B, 2))``, crop pixels."""
        import torch

        ctrl, vis, head = [], [], []
        for i in range(0, len(xs), self.batch):
            x = torch.stack(xs[i:i + self.batch]).to(self.device)
            b = x.shape[0]
            with torch.no_grad():
                o = self.net(x, torch.zeros(b, self.K, 2, device=self.device),
                             torch.zeros(b, device=self.device),
                             dt=torch.full((b,), dt, device=self.device))
            ctrl.append(o["ctrl"].float().cpu())
            vis.append(torch.sigmoid(o["vis_pts_logits"].float()).cpu()
                       if "vis_pts_logits" in o else torch.ones(b, self.K))
            head.append(o["head"].float().cpu())
        scale = np.array([self.W, self.H], np.float32)
        return (torch.cat(ctrl).numpy() * scale, torch.cat(vis).numpy(),
                torch.cat(head).numpy() * scale)


# --------------------------------------------------------------------------- #
# the pass over a movie
# --------------------------------------------------------------------------- #
def refine_tracks(
    movie,
    tracks: pd.DataFrame,
    cells: list[dict],
    cfg,
    normalizer,
    model: CenterlineModel,
    reporter: Reporter | None = None,
) -> pd.DataFrame:
    """``tracks`` with the keypoint columns: Head, then the centerline Base to Tip.

    ``cells`` holds each row's boxes, from :func:`split_parts`."""
    reporter = reporter or NullReporter()
    n_out = cfg.n_keypoints
    if n_out != model.K + 1:
        raise ValueError(f"keypoints.nodes lists {n_out} nodes; the centerline needs the Head "
                         f"and its {model.K} points")
    out = np.full((len(tracks), n_out, 3), np.nan, np.float32)
    if len(cells) != len(tracks):
        raise ValueError(f"{len(cells)} cells for {len(tracks)} tracked boxes")
    if tracks.empty:
        return _with_keypoints(tracks, out)

    stride = int(cfg.centerline.stack_stride)
    dt = stride / float(movie.fps or 100.0)
    last = movie.n_frames - 1
    frame_hw = (movie.height, movie.width)
    grey: dict[int, np.ndarray] = {}

    def load(i: int) -> np.ndarray:
        return normalizer.to_rgb_u8(movie.frame(i), i)[..., 0].astype(np.float32) / 255.0

    def planes_of(t: int) -> list[int]:
        """The frames of the stack at ``t``; past an end of the movie its last frame repeats."""
        return [min(max(int(t) + k * stride, 0), last) for k in model.offsets]

    frames = tracks["frame"].to_numpy()
    ids = tracks["track_id"].to_numpy()
    rows_at = pd.Series(np.arange(len(tracks))).groupby(frames).indices
    history: dict[tuple[int, int], np.ndarray] = {}
    reach = model.reach * stride
    n_hinted = 0

    needed = sorted({i for t in rows_at for i in planes_of(t)})
    with closing(iter(ReadAhead(needed, load))) as planes:
        for t in reporter.track(sorted(rows_at), f"{movie.id}  centerline", len(rows_at)):
            rows = rows_at[t]
            wanted = planes_of(t)
            while max(wanted) not in grey:
                i, frame = next(planes)
                grey[i] = frame
            planes_f = [grey[i] for i in wanted]
            xs, fits = [], []
            for r in rows:
                found = cells[r]
                n_hinted += found["body"] is not None
                cell = _Cell(int(ids[r]), found["box"], found["body"], found["flag"])
                past = [history.get((cell.track_id, int(t) - lag * stride)) for lag in model.lags]
                x, fit = model.inputs(cell, planes_f, frame_hw, past)
                xs.append(x)
                fits.append(fit)
            points, vis, heads = model.predict(xs, dt)
            for j, r in enumerate(rows):
                back = model.crop.invert_affine(fits[j].M)
                curve = model.crop.transform_points(points[j], back)
                out[r, HEAD, :2] = model.crop.transform_points(heads[j][None], back)[0]
                out[r, HEAD, 2] = 1.0
                history[(int(ids[r]), int(t))] = curve
                out[r, 1:, :2] = curve
                out[r, 1:, 2] = vis[j]

            # Frames and curves no later prediction reads.
            for i in [i for i in grey if i < t - reach]:
                del grey[i]
            for key in [k for k in history if k[1] < t - reach]:
                del history[key]

    reporter.log(f"{movie.id}: centerline on {len(tracks)} boxes, "
                 f"{n_hinted / len(tracks):.0%} with a body box")
    return _with_keypoints(tracks, out)


def _with_keypoints(tracks: pd.DataFrame, kpts: np.ndarray) -> pd.DataFrame:
    keep = [c for c in tracks.columns if not str(c).startswith("kp_")]
    # All keypoint columns at once: one at a time fragments the frame (pandas warns per
    # column, ~390 of them for a 129-point centerline).
    cols = {}
    for k in range(kpts.shape[1]):
        cols[f"kp_x_{k}"] = kpts[:, k, 0]
        cols[f"kp_y_{k}"] = kpts[:, k, 1]
        cols[f"kp_c_{k}"] = kpts[:, k, 2]
    return pd.concat([tracks[keep].reset_index(drop=True),
                      pd.DataFrame(cols)], axis=1).set_axis(tracks.index, axis=0)
