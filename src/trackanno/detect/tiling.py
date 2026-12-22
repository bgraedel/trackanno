"""Tiled YOLO inference: overlapping tiles per frame, mapped back and merged by NMS."""

from __future__ import annotations

import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import FIXED_SETTINGS as _FIXED
from ..config import Config

NMS_IOU = _FIXED["detection.iou"]                  # per-tile NMS
MAX_DET = _FIXED["detection.max_det"]              # detections per tile
DROP_EDGE_TRUNCATED = _FIXED["tiling.drop_edge_truncated"]
EDGE_MARGIN_PX = _FIXED["tiling.edge_margin_px"]
FEATURE_LEVELS = _FIXED["features.levels"]
FEATURE_POOL = _FIXED["features.pool"]
FEATURE_DTYPE = _FIXED["features.dtype"]

__all__ = ["Detections", "tile_grid", "merge_tiles", "split_edge_truncated", "TiledDetector",
           "read_keypoint_count",
           "default_node_names", "resolve_device", "device_label",
           "cuda_status", "cuda_devices", "read_model_info"]


def cuda_status() -> tuple[bool, str]:
    """``(usable, reason)`` for CUDA on this machine, keeping torch's warning as the reason."""
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            usable = bool(torch.cuda.is_available())
            count = int(torch.cuda.device_count()) if usable else 0
        except Exception as exc:  # noqa: BLE001 - any failure here means "no GPU"
            return False, f"{type(exc).__name__}: {exc}"
    if usable and count > 0:
        return True, ""
    if usable:
        return False, ("torch reports CUDA available but can enumerate no device "
                       "(CUDA_VISIBLE_DEVICES is the usual cause)")

    said = "; ".join(
        str(w.message).strip().splitlines()[0] for w in caught if str(w.message).strip()
    )
    if said:
        return False, said
    if not getattr(torch.version, "cuda", None):
        return False, f"torch {torch.__version__} is a CPU-only build"
    # Ask the driver, to tell "no card" from "torch could not reach it".
    cards = _driver_sees()
    if cards:
        return False, (
            f"torch {torch.__version__} could not initialise CUDA, though the "
            f"driver reports {cards}"
        )
    return False, f"no CUDA device is visible to torch {torch.__version__}"


def _driver_sees() -> str:
    """The GPU names ``nvidia-smi`` lists, or "" if it is absent or silent."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:  # noqa: BLE001 - no nvidia-smi, no answer, no problem
        return ""
    names = [line.strip() for line in (out.stdout or "").splitlines() if line.strip()]
    return ", ".join(names)


def cuda_devices() -> list[int]:
    """The usable CUDA device indices on this machine."""
    usable, _why = cuda_status()
    if not usable:
        return []
    try:
        import torch

        return list(range(int(torch.cuda.device_count())))
    except Exception:
        return []


def _mps_available() -> bool:
    try:
        import torch

        return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    except Exception:
        return False


def resolve_device(device: str) -> str:
    """Resolve ``auto`` or a device name for ultralytics; a missing GPU falls back to the CPU."""
    requested = str(device).strip()
    try:
        import torch  # noqa: F401 - the probes below need it importable
    except ImportError:
        return "cpu"

    cuda = cuda_devices()
    mps = _mps_available()

    if requested in ("", "auto"):
        if cuda:
            return str(cuda[0])
        return "mps" if mps else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        return "mps" if mps else "cpu"
    if requested.replace("cuda:", "").isdigit():
        index = int(requested.replace("cuda:", ""))
        if index in cuda:
            return str(index)
        print(f"[trackanno] detection.device {requested!r} is not available here; using the CPU")
        return "cpu"
    return requested


def device_label(device: str) -> str:
    """A readable name for a resolved device."""
    value = str(device).strip()
    index = value.replace("cuda:", "")
    if index.isdigit():
        try:
            import torch

            return f"CUDA device {index} ({torch.cuda.get_device_name(int(index))})"
        except Exception:
            return f"CUDA device {index}"
    if value == "mps":
        return "the Apple GPU (mps)"
    if value == "cpu":
        return "the CPU"
    return value


def default_node_names(n: int) -> list[str]:
    """Placeholder keypoint names ``kp0..``; checkpoints store only the count."""
    return [f"kp{i}" for i in range(int(n))]


def read_model_info(model_path) -> dict:
    """Task, keypoint count, class names and imgsz read from a checkpoint file, on the CPU."""
    import torch

    try:
        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"could not read {model_path}: {exc}") from exc

    if isinstance(checkpoint, dict):
        # EMA first: mid-training checkpoints leave "model" as None.
        model = checkpoint.get("ema") or checkpoint.get("model")
        args = checkpoint.get("train_args") or {}
    else:
        model, args = checkpoint, {}

    layers = getattr(model, "model", None)
    try:
        head = layers[-1] if layers is not None and len(layers) else None
    except TypeError:
        head = None

    # kpt_shape is (n_keypoints, n_dims), on the model, its yaml, or the head.
    shape = getattr(model, "kpt_shape", None)
    if shape is None:
        shape = (getattr(model, "yaml", None) or {}).get("kpt_shape")
    if shape is None:
        shape = getattr(head, "kpt_shape", None)
    n_keypoints = None
    if shape is not None:
        try:
            n_keypoints = int(shape[0])
        except (TypeError, IndexError, ValueError):
            n_keypoints = None

    task = args.get("task") or getattr(model, "task", None)
    if not task and head is not None:
        # As in ultralytics, the head module's class names the task.
        kind = type(head).__name__.lower()
        for candidate in ("pose", "segment", "classify", "obb", "detect"):
            if candidate in kind:
                task = candidate
                break
    if not task:
        task = "pose" if n_keypoints else None

    names = getattr(model, "names", None)
    return {
        "task": str(task) if task else None,
        "n_keypoints": n_keypoints,
        "classes": list(names.values()) if isinstance(names, dict) else None,
        "imgsz": args.get("imgsz"),
        "name": Path(str(model_path)).name,
    }


def read_keypoint_count(model_path) -> int | None:
    """How many keypoints a checkpoint predicts, or None if it is not a pose model."""
    return read_model_info(model_path)["n_keypoints"]


_PRECISION_KWARG: dict | None = None


def _precision_kwarg() -> dict:
    """The FP16 predict kwarg the installed ultralytics takes (``quantize`` or ``half``)."""
    global _PRECISION_KWARG
    if _PRECISION_KWARG is None:
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            modern = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            modern = False
        _PRECISION_KWARG = {"quantize": 16} if modern else {"half": True}
    return dict(_PRECISION_KWARG)


@dataclass
class Detections:
    """Full-frame detections for one frame."""

    xyxy: np.ndarray          # (N, 4) float32, original pixel coords
    conf: np.ndarray          # (N,)  float32
    cls: np.ndarray           # (N,)  int32
    kpts: np.ndarray | None   # (N, K, 3) float32 (x, y, conf) or None
    feats: np.ndarray | None = None   # (N, D) ROI-pooled CNN features

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def take(self, idx: np.ndarray) -> "Detections":
        return Detections(
            xyxy=self.xyxy[idx],
            conf=self.conf[idx],
            cls=self.cls[idx],
            kpts=None if self.kpts is None else self.kpts[idx],
            feats=None if self.feats is None else self.feats[idx],
        )

    @classmethod
    def empty(cls, n_kpts: int = 0) -> "Detections":
        return cls(
            xyxy=np.zeros((0, 4), np.float32),
            conf=np.zeros((0,), np.float32),
            cls=np.zeros((0,), np.int32),
            kpts=np.zeros((0, n_kpts, 3), np.float32) if n_kpts else None,
            feats=None,
        )

    @classmethod
    def concat(cls, parts: Sequence["Detections"]) -> "Detections":
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        kpts = None
        if all(p.kpts is not None for p in parts):
            kpts = np.concatenate([p.kpts for p in parts], axis=0)
        # Keep features only if every part has them, so rows stay aligned.
        feats = None
        if all(p.feats is not None for p in parts):
            feats = np.concatenate([p.feats for p in parts], axis=0)
        return cls(
            xyxy=np.concatenate([p.xyxy for p in parts], axis=0),
            conf=np.concatenate([p.conf for p in parts], axis=0),
            cls=np.concatenate([p.cls for p in parts], axis=0),
            kpts=kpts,
            feats=feats,
        )


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def tile_grid(height: int, width: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping (x0, y0, x1, y1) tiles covering the frame, the last ones snapped inside."""
    if tile <= 0:
        raise ValueError("tiling.tile must be positive")
    step = max(1, int(round(tile * (1.0 - overlap))))

    def starts(extent: int) -> list[int]:
        if extent <= tile:
            return [0]
        out = list(range(0, extent - tile + 1, step))
        if out[-1] != extent - tile:
            out.append(extent - tile)
        return out

    tw, th = min(tile, width), min(tile, height)
    return [
        (x0, y0, x0 + tw, y0 + th)
        for y0 in starts(height)
        for x0 in starts(width)
    ]


def _nms(xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Class-agnostic NMS. Uses torchvision when present, else a numpy fallback."""
    if xyxy.shape[0] == 0:
        return np.zeros((0,), np.int64)
    try:
        import torch
        from torchvision.ops import nms as tv_nms

        keep = tv_nms(
            torch.as_tensor(xyxy, dtype=torch.float32),
            torch.as_tensor(scores, dtype=torch.float32),
            float(iou_thresh),
        )
        return keep.cpu().numpy().astype(np.int64)
    except Exception:
        pass

    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float32)
    area_a = np.maximum(0, a[:, 2] - a[:, 0]) * np.maximum(0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    return (inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)).astype(np.float32)


def split_edge_truncated(
    dets: Detections, tile: tuple[int, int, int, int], height: int, width: int
) -> tuple[Detections, Detections]:
    """Split into (kept, suspect): suspect boxes touch an interior tile border.

    The neighbouring tile sees those objects whole; boxes on a frame border are kept."""
    x0, y0, x1, y1 = tile
    m = EDGE_MARGIN_PX
    b = dets.xyxy
    touches = np.zeros(len(dets), bool)
    if x0 > 0:
        touches |= b[:, 0] <= x0 + m
    if y0 > 0:
        touches |= b[:, 1] <= y0 + m
    if x1 < width:
        touches |= b[:, 2] >= x1 - m
    if y1 < height:
        touches |= b[:, 3] >= y1 - m
    return dets.take(~touches), dets.take(touches)


def merge_tiles(
    parts: Sequence[Detections], tiles: Sequence[tuple[int, int, int, int]],
    height: int, width: int, merge_iou: float, per_class: bool = False,
) -> Detections:
    """Per-tile detections (already in frame coordinates) -> one set for the frame.

    Boxes cut by an interior tile border are dropped unless nothing else covers them, then
    overlapping boxes from neighbouring tiles are merged by NMS. ``per_class`` does both
    within each class, for models whose classes nest (a body inside its animal)."""
    if per_class:
        classes = np.unique(np.concatenate([p.cls for p in parts])) if parts else []
        merged = Detections.concat([
            merge_tiles([p.take(p.cls == c) for p in parts], tiles, height, width, merge_iou)
            for c in classes
        ])
        return merged.take(np.argsort(-merged.conf, kind="stable"))

    tiled = len(tiles) > 1
    kept_parts, suspect_parts = [], []
    for dets, tile in zip(parts, tiles):
        if tiled and DROP_EDGE_TRUNCATED and len(dets):
            keep, suspect = split_edge_truncated(dets, tile, height, width)
            kept_parts.append(keep)
            suspect_parts.append(suspect)
        else:
            kept_parts.append(dets)

    merged = Detections.concat(kept_parts)

    # Re-admit suspect boxes nothing else covers (objects larger than the overlap).
    if suspect_parts:
        suspect = Detections.concat(suspect_parts)
        if len(suspect):
            if len(merged):
                unmatched = _iou_matrix(suspect.xyxy, merged.xyxy).max(axis=1) < 0.3
            else:
                unmatched = np.ones(len(suspect), bool)
            if unmatched.any():
                merged = Detections.concat([merged, suspect.take(unmatched)])

    if not tiled or len(merged) == 0:
        return merged
    keep = _nms(merged.xyxy, merged.conf, merge_iou)
    merged = merged.take(keep)
    # Highest confidence first, for a deterministic order.
    return merged.take(np.argsort(-merged.conf, kind="stable"))


# --------------------------------------------------------------------------- #
# detector
# --------------------------------------------------------------------------- #
class TiledDetector:
    """Runs a YOLO model over a frame, tiling it when it does not fit."""

    def __init__(self, cfg: Config, model=None, reporter=None):
        from ultralytics import YOLO

        self.cfg = cfg
        # Resolve once and always log which device runs.
        self.device = resolve_device(cfg.detection.device)
        wanted = str(cfg.detection.device).strip()
        told = f"detection.device {wanted!r} -> {device_label(self.device)}"
        level = "info"
        if self.device == "cpu" and wanted not in ("cpu",):
            _usable, why = cuda_status()
            told += f"; not the GPU: {why}"
            level = "warning"
        # One tile at a time on the CPU: batching is no faster there and multiplies its RAM.
        self.batch = 1 if self.device == "cpu" else max(1, int(cfg.detection.batch))
        if self.batch != cfg.detection.batch:
            told += f"; detection.batch {cfg.detection.batch} -> {self.batch}"
        if reporter is not None:
            reporter.log(told, level)
        else:
            print(f"[trackanno] {told}")
        self.model = model if model is not None else YOLO(str(cfg.paths.model))
        if cfg.detection.task == "pose" and getattr(self.model, "task", None) != "pose":
            raise ValueError(
                f"detection.task is 'pose' but the model at {cfg.paths.model} has "
                f"task={getattr(self.model, 'task', None)!r}"
            )
        model_kpts = getattr(getattr(self.model, "model", None), "kpt_shape", None)
        model_kpts = int(model_kpts[0]) if model_kpts else None

        # Task centerline: the detector also finds the body and flagellum of each animal.
        self.finds_parts = cfg.detection.task == "centerline"
        if self.finds_parts:
            from .centerline import check_part_classes

            check_part_classes(self.model.names, "detection.task centerline", cfg.paths.model)
        elif cfg.needs_keypoints:
            if not model_kpts:
                raise ValueError(
                    f"detection.task is 'pose' but {cfg.paths.model} is not a pose model; "
                    "set detection.task to 'detect' or use pose weights"
                )
            cfg.keypoints.nodes = default_node_names(model_kpts)
            print(
                f"[trackanno] {cfg.paths.model.name} predicts {model_kpts} keypoints; "
                f"naming them {cfg.keypoints.nodes[0]}..{cfg.keypoints.nodes[-1]} "
                "(rename under keypoints.nodes)"
            )
        elif cfg.is_pose and model_kpts and model_kpts != cfg.n_keypoints:
            raise ValueError(
                f"model has {model_kpts} keypoints but keypoints.nodes lists "
                f"{cfg.n_keypoints}; fix keypoints.nodes"
            )
        # keypoints.nodes name the centerline's output, not this detector's.
        self.n_kpts = 0 if self.finds_parts else cfg.n_keypoints
        self._grid_cache: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}

        # Embedding hook on the head, installed for the detector's lifetime.
        self.extractor = None
        if getattr(cfg, "features", None) is not None and cfg.features.enabled:
            from .features import InstanceFeatures

            self.extractor = InstanceFeatures(
                self.model, levels=FEATURE_LEVELS,
                pool=FEATURE_POOL, dtype=FEATURE_DTYPE,
            )

    # -- grid --------------------------------------------------------------- #
    def tiles_for(self, height: int, width: int) -> list[tuple[int, int, int, int]]:
        key = (height, width)
        if key not in self._grid_cache:
            t = self.cfg.tiling
            enabled = t.enabled
            if enabled == "auto":
                enabled = height > t.tile or width > t.tile
            self._grid_cache[key] = (
                tile_grid(height, width, t.tile, t.overlap)
                if enabled
                else [(0, 0, width, height)]
            )
        return self._grid_cache[key]

    def is_tiled(self, height: int, width: int) -> bool:
        return len(self.tiles_for(height, width)) > 1

    # -- inference ---------------------------------------------------------- #
    def _predict_kwargs(self, imgsz: int) -> dict:
        d = self.cfg.detection
        conf = d.conf
        if d.task == "centerline":    # split_parts applies each class's own threshold
            conf = min(conf, self.cfg.centerline.hint_conf)
        kwargs = dict(
            imgsz=imgsz, conf=conf, iou=NMS_IOU, max_det=MAX_DET,
            device=self.device, verbose=False,
        )
        if d.half:
            kwargs.update(_precision_kwarg())
        return kwargs

    def _predict(self, crops: list[np.ndarray], imgsz: int) -> list:
        kwargs = self._predict_kwargs(imgsz)
        out = []
        for i in range(0, len(crops), self.batch):
            out.extend(self.model.predict(crops[i : i + self.batch], **kwargs))
        return out

    def _predict_with_features(self, crops: list[np.ndarray], imgsz: int) -> tuple[list, list]:
        """Predict and pool per-detection features per sub-batch, while the hook holds its maps."""
        kwargs = self._predict_kwargs(imgsz)
        batch = self.batch
        results, feats = [], []
        for i in range(0, len(crops), batch):
            chunk = crops[i : i + batch]
            # Drop the previous chunk's maps so they are never pooled again.
            self.extractor.reset()
            chunk_results = self.model.predict(chunk, **kwargs)
            results.extend(chunk_results)
            for j, r in enumerate(chunk_results):
                boxes = getattr(r, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    feats.append(None)
                    continue
                # Tile-local coordinates: the hook's maps are for this tile.
                feats.append(
                    self.extractor.pooled(
                        boxes.xyxy.cpu().numpy().astype(np.float32),
                        batch_index=j,
                        tile_size=chunk[j].shape[:2],
                        imgsz=imgsz,
                        stride=int(self.model.model.stride.max()),
                    )
                )
        return results, feats

    def _result_to_dets(self, r, x0: int, y0: int, feats: np.ndarray | None = None) -> Detections:
        boxes = getattr(r, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return Detections.empty(self.n_kpts)
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32)
        cls = boxes.cls.cpu().numpy().astype(np.int32)
        xyxy[:, [0, 2]] += x0
        xyxy[:, [1, 3]] += y0

        kpts = None
        if self.n_kpts and getattr(r, "keypoints", None) is not None:
            data = r.keypoints.data.cpu().numpy().astype(np.float32)  # (N, K, 3)
            if data.size:
                data = data.copy()
                # (0, 0) is ultralytics' "not visible" marker; keep it out of the offset.
                missing = (data[..., 0] == 0) & (data[..., 1] == 0)
                data[..., 0] += x0
                data[..., 1] += y0
                data[missing] = np.nan
                data[..., 2] = np.where(missing, 0.0, data[..., 2])
                kpts = data
        if feats is not None and feats.shape[0] != xyxy.shape[0]:
            feats = None  # never risk misaligning features against boxes
        return Detections(xyxy=xyxy, conf=conf, cls=cls, kpts=kpts, feats=feats)

    def _drop_edge_truncated(
        self, dets: Detections, tile: tuple[int, int, int, int], height: int, width: int
    ) -> tuple[Detections, Detections]:
        """Split into (kept, suspect); see :func:`split_edge_truncated`."""
        if len(dets) == 0:
            return dets, Detections.empty(self.n_kpts)
        return split_edge_truncated(dets, tile, height, width)

    def detect(self, frame_rgb: np.ndarray) -> Detections:
        """Detections for one full RGB uint8 frame, in original pixel coordinates."""
        return self.detect_cells(frame_rgb)[0]

    def detect_cells(self, frame_rgb: np.ndarray) -> tuple[Detections, list[dict] | None]:
        """:meth:`detect`, plus each animal's body and flagellum box with task centerline.

        The detections are then the animals only, and the list is aligned with them."""
        height, width = frame_rgb.shape[:2]
        tiles = self.tiles_for(height, width)

        crops = [np.ascontiguousarray(frame_rgb[y0:y1, x0:x1]) for x0, y0, x1, y1 in tiles]
        imgsz = int(self.cfg.detection.imgsz)
        if self.extractor is not None:
            results, feat_blocks = self._predict_with_features(crops, imgsz)
        else:
            results = self._predict(crops, imgsz)
            feat_blocks = [None] * len(results)

        parts = [self._result_to_dets(r, tile[0], tile[1], feats)
                 for r, tile, feats in zip(results, tiles, feat_blocks)]
        merge_iou = self.cfg.tiling.merge_iou
        if not self.finds_parts:
            return merge_tiles(parts, tiles, height, width, merge_iou), None
        # Per class: an animal and its own body overlap, and must not suppress each other.
        return self._split_parts(
            merge_tiles(parts, tiles, height, width, merge_iou, per_class=True))

    def _split_parts(self, dets: Detections) -> tuple[Detections, list[dict]]:
        from .centerline import split_parts

        return split_parts(dets, self.model.names, self.cfg.detection.conf,
                           self.cfg.centerline.hint_conf)

    def detect_untiled(self, frame_rgb: np.ndarray) -> Detections:
        """Single-shot whole-frame inference. Used by ``trackanno prepare --self-test``."""
        r = self.model.predict(
            np.ascontiguousarray(frame_rgb), **self._predict_kwargs(int(self.cfg.detection.imgsz))
        )[0]
        dets = self._result_to_dets(r, 0, 0)
        return self._split_parts(dets)[0] if self.finds_parts else dets
