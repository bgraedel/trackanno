"""The centerline wrapper: hint matching, the pass that rewrites the keypoints, and its smoothing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fixtures import prep_project

from trackanno.config import ConfigError, load_config
from trackanno.detect.centerline import (
    assign_parts, check_part_classes, node_names, refine_tracks, split_parts,
)
from trackanno.detect.tiling import Detections
from trackanno.measure import wavespectra as ws

NAMES = {0: "animal", 1: "body", 2: "flagellum"}
K = 6  # the stub model's points from Base to Tip


def test_parts_go_to_the_animal_that_holds_them() -> None:
    xyxy = np.array([[0, 0, 50, 50], [100, 0, 150, 50],      # two animals
                     [10, 10, 20, 20], [110, 10, 120, 20],   # a body in each
                     [20, 20, 45, 45], [22, 22, 44, 44]],    # two flagella in the first
                    float)
    cls = np.array([0, 0, 1, 1, 2, 2])
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.95])
    cells = assign_parts(xyxy, cls, conf, NAMES)
    assert [c["body"] for c in cells] == [[10, 10, 20, 20], [110, 10, 120, 20]]
    assert cells[0]["flag"] == [22, 22, 44, 44], "the more confident flagellum wins"
    assert cells[1]["flag"] is None


def test_nodes_are_the_head_then_every_point() -> None:
    assert node_names(4) == ["Head", "Base", "C1", "C2", "Tip"]


class _FakeModel:
    """The model's interface, placing its K points along each box's diagonal."""

    offsets, lags = [-2, 0, 2], [1, 2]
    reach = 2
    K = K
    crop = SimpleNamespace(invert_affine=lambda M: M, transform_points=lambda p, M: np.asarray(p))

    def __init__(self):
        self.cells: list = []
        self.fed: list[tuple[int, list[bool]]] = []

    def inputs(self, cell, planes, frame_hw, history):
        assert len(planes) == len(self.offsets)
        self.cells.append(cell)
        self.fed.append((cell.track_id, [h is not None for h in history]))
        return np.asarray(cell.box, float), SimpleNamespace(M=None)

    def predict(self, xs, dt):
        t = np.linspace(0, 1, self.K)[:, None]
        points = np.stack([b[:2] + t * (b[2:] - b[:2]) for b in xs])
        heads = np.stack([b[:2] - 3.0 for b in xs])
        return points, np.tile(1.0 - t[:, 0], (len(xs), 1)), heads


@pytest.fixture
def case(tmp_path: Path):
    from trackanno.video.movies import Normalizer

    cfg, movie, _ = prep_project(tmp_path, "centerline")
    cfg.detection.task = "centerline"
    cfg.keypoints.nodes = node_names(K)
    tracks = movie.tracks().query("frame < 20").reset_index(drop=True)
    cells = [{"box": b.tolist(), "body": [i, 0, i + 1, 1], "flag": None}
             for i, b in enumerate(tracks[["x1", "y1", "x2", "y2"]].to_numpy(float))]
    return cfg, movie, tracks, cells, Normalizer.from_movie(movie, cfg.normalize)


def test_refine_writes_the_head_and_every_point(case) -> None:
    cfg, movie, tracks, cells, normalizer = case
    out = refine_tracks(movie, tracks, cells, cfg, normalizer, _FakeModel())

    kp = sorted(c for c in out.columns if c.startswith("kp_"))
    assert kp == sorted(f"kp_{a}_{k}" for k in range(K + 1) for a in "xyc")
    assert len(out) == len(tracks)
    np.testing.assert_allclose(out["kp_x_0"], tracks["x1"] - 3.0, atol=1e-4)
    np.testing.assert_allclose(out["kp_y_0"], tracks["y1"] - 3.0, atol=1e-4)
    assert (out["kp_c_0"] == 1.0).all()
    np.testing.assert_allclose(out["kp_x_1"], tracks["x1"], atol=1e-4)  # Base
    np.testing.assert_allclose(out[f"kp_y_{K}"], tracks["y2"], atol=1e-4)  # Tip
    assert (out["kp_c_1"] > out[f"kp_c_{K}"]).all(), "confidence is the visibility"


def test_every_box_is_fed_with_its_own_parts(case) -> None:
    cfg, movie, tracks, cells, normalizer = case
    model = _FakeModel()
    refine_tracks(movie, tracks, cells, cfg, normalizer, model)
    assert len(model.cells) == len(cells)
    for cell in model.cells:
        assert cell.box == cells[cell.body[0]]["box"]
    with pytest.raises(ValueError, match="cells for"):
        refine_tracks(movie, tracks, cells[1:], cfg, normalizer, model)


def test_split_parts_tracks_the_animals_and_keeps_their_parts() -> None:
    xyxy = np.array([[100, 0, 150, 50], [0, 0, 50, 50], [5, 5, 30, 30],   # third: a body seen
                     [10, 10, 20, 20], [110, 10, 120, 20]], np.float32)   # as an animal
    dets = Detections(xyxy=xyxy, conf=np.array([0.9, 0.8, 0.4, 0.37, 0.27], np.float32),
                      cls=np.array([0, 0, 0, 1, 1], np.int32), kpts=None,
                      feats=np.arange(5, dtype=np.float32)[:, None])
    animals, cells = split_parts(dets, NAMES, 0.25, 0.3)
    assert animals.feats[:, 0].tolist() == [0, 1], "the rows and their features stay aligned"
    assert [c["box"] for c in cells] == animals.xyxy.tolist()
    assert cells[0]["body"] is None, "a part below the hint confidence is no hint"
    assert cells[1]["body"] == [10, 10, 20, 20]
    animals, cells = split_parts(dets, NAMES, 0.85, 0.3)
    assert len(animals) == 1, "the detection confidence applies to the animals"


def test_the_detector_of_a_centerline_project_returns_animals_with_their_parts(tmp_path) -> None:
    import torch

    from trackanno.detect.tiling import TiledDetector

    class _Yolo:
        task, names, model = "detect", NAMES, None

        def predict(self, crops, **kw):
            assert kw["conf"] == 0.3, "the lower of the two confidences"
            rows = torch.tensor([[0, 0, 50, 50, 0.9, 0], [10, 10, 20, 20, 0.8, 1],
                                 [20, 20, 45, 45, 0.7, 2]], dtype=torch.float32)
            boxes = SimpleNamespace(xyxy=rows[:, :4], conf=rows[:, 4], cls=rows[:, 5])
            boxes = type("B", (), {**vars(boxes), "__len__": lambda self: 3})()
            return [SimpleNamespace(boxes=boxes, keypoints=None) for _ in crops]

    cfg, _, _ = prep_project(tmp_path, "centerline-detector")
    cfg.detection.task, cfg.features.enabled = "centerline", False
    cfg.keypoints.nodes = node_names(K)
    cfg.detection.conf, cfg.centerline.hint_conf = 0.6, 0.3
    detector = TiledDetector(cfg, model=_Yolo())
    dets, cells = detector.detect_cells(np.zeros((100, 100, 3), np.uint8))
    assert dets.xyxy.tolist() == [[0, 0, 50, 50]] and dets.kpts is None
    assert cells[0]["body"] == [10, 10, 20, 20] and cells[0]["flag"] == [20, 20, 45, 45]


def test_a_detector_without_the_parts_is_refused() -> None:
    with pytest.raises(ValueError, match="body, flagellum"):
        check_part_classes({0: "animal"}, "detection.task centerline", "m.pt")


def test_a_node_count_that_does_not_fit_the_model_is_refused(case) -> None:
    cfg, movie, tracks, cells, normalizer = case
    cfg.keypoints.nodes = node_names(K + 1)
    with pytest.raises(ValueError, match="keypoints.nodes"):
        refine_tracks(movie, tracks, cells, cfg, normalizer, _FakeModel())


def test_each_track_is_fed_only_its_own_history(case) -> None:
    cfg, movie, tracks, cells, normalizer = case
    model = _FakeModel()
    refine_tracks(movie, tracks, cells, cfg, normalizer, model)
    per_track: dict[int, list] = {}
    for track_id, fed in model.fed:
        per_track.setdefault(track_id, []).append(fed)
    for fed in per_track.values():
        assert fed[0] == [False, False], "a track starts with no history"
        assert fed[1] == [True, False], "lag 1 first, lag 2 a frame later"
        assert all(f == [True, True] for f in fed[2:])


def _wavy(length_um: float, um_per_px: float, wave_um: float = 2.0, n: int = 129):
    """A straight flagellum along x with a small bend every ``wave_um``, as one frame of nodes."""
    s = np.linspace(0.0, length_um, n)
    x = np.concatenate([[-5.0], s]) / um_per_px  # node 0 is the Head, behind the Base
    y = np.concatenate([[0.0], 0.05 * np.sin(2 * np.pi * s / wave_um)]) / um_per_px
    return x[None], y[None]


def _kept(length_um: float, um_per_px: float) -> float:
    px, py = _wavy(length_um, um_per_px)
    curves = ws.frame_curves(px, py, cutoff_px=2.0 / um_per_px)
    y = curves["y"][0]
    return float(np.ptp(y[y.size // 4: -(y.size // 4)]) * um_per_px / 0.1)


def test_centerline_smoothing_is_the_same_distance_at_every_magnification() -> None:
    assert _kept(12.0, 0.325) == pytest.approx(_kept(12.0, 0.0621), rel=0.02)


def test_centerline_smoothing_does_not_depend_on_the_cell_length() -> None:
    assert _kept(8.0, 0.325) == pytest.approx(_kept(16.0, 0.325), rel=0.02)


def test_a_jittered_centerline_reads_its_own_length() -> None:
    """Chords between jittered pixels add up too long; the smoothed curve does not."""
    import pandas as pd

    from trackanno.measure.trackseries import build_series

    um_per_px, n_frames, n = 0.325, 20, 61
    rng = np.random.default_rng(0)
    s = np.linspace(0.0, 15.0, n - 1) / um_per_px          # a straight 15 um flagellum
    px = np.concatenate([np.full((n_frames, 1), -15.0), s + rng.normal(0, 0.7, (n_frames, n - 1))], 1)
    py = np.concatenate([np.zeros((n_frames, 1)), rng.normal(0, 0.7, (n_frames, n - 1))], 1)
    track = pd.DataFrame({"frame": np.arange(n_frames), "x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0,
                          "conf": 1.0, **{f"kp_x_{k}": px[:, k] for k in range(n)},
                          **{f"kp_y_{k}": py[:, k] for k in range(n)}})
    cfg = SimpleNamespace(n_keypoints=n)
    chords = build_series(track, cfg, 100.0, 0, n_frames)["flagellum_len"].mean()
    smooth = build_series(track, cfg, 100.0, 0, n_frames, um_per_px=um_per_px)["flagellum_len"].mean()
    assert chords > 1.3 * s[-1]
    assert smooth == pytest.approx(s[-1], rel=0.05)


def test_the_centerline_task_needs_only_its_checkpoint(root: Path) -> None:
    from trackanno.yamledit import set_values

    cfg, _, _ = prep_project(root, "centerline-task")
    base = cfg.path.read_text(encoding="utf-8")
    cfg.path.write_text(set_values(base, {"detection.task": "centerline"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="centerline.checkpoint"):
        load_config(cfg.path)

    cfg.path.write_text(set_values(base, {"detection.task": "centerline",
                                          "centerline.checkpoint": "a.ckpt"}), encoding="utf-8")
    cfg = load_config(cfg.path)
    assert cfg.is_pose and cfg.centerline.enabled and not cfg.needs_keypoints


def test_the_retired_pose_route_is_refused_with_the_way_out(root: Path) -> None:
    import warnings

    cfg, _, _ = prep_project(root, "centerline-old")
    base = cfg.path.read_text(encoding="utf-8")
    assert "\ncenterline:" not in base
    base += '\ncenterline:\n  enabled: false\n  hint_model: ""\n  code: ""\n'
    cfg.path.write_text(base, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # what the old template wrote is no reason to warn
        assert not load_config(cfg.path).centerline.enabled
    cfg.path.write_text(base.replace("enabled: false\n  hint", "enabled: true\n  hint"),
                        encoding="utf-8")
    with pytest.raises(ConfigError, match="detection.task to centerline"):
        load_config(cfg.path)
