"""Shared crop-transform: THE single source of truth for the rotation-normalized
rod crop (design_doc §2.3, §3, §4.3). The identical code path is used by synthetic
data generation, training augmentation, and inference — never fork this logic (R5).

Geometry (all matrices are 3x3 homogeneous, applied to column vectors [x, y, 1]^T):

    M_full->crop = T_anchor @ S_scale @ R_(-theta) @ T_(-junction)

where theta = atan2(tip - junction) so the junction->tip axis becomes +x. The rod
ends up roughly horizontal with the junction end on the LEFT (normative, §3.3).

AMENDMENT to §2.3 (Phase-0; see phase0_report.md). Draft v1 anchored the junction at
(junction_anchor_frac * W, H / 2) — junction pinned to the vertical CENTRE. Measured
against simulator ground truth that loses 16% of cells off the top or bottom edge,
even allowing the §3.2 extended range: a flagellum that curls to one side hangs
entirely below (or above) its own junction. Anchoring x on the junction but centring
the centerline's BBOX in y contains 100% of cells at the same 384x128 crop, with the
scale clamp below firing on 0.5%. So: x anchor = junction (direction convention
intact), y anchor = bbox centre.

Scale is likewise derived, not passed in: :func:`fit_crop_to_chain` targets
``arc_frac * W`` of crop width for the chain's ARC LENGTH — scale-normalizing cells
across magnifications — then clamps so the chain stays inside the crop proper, keeping
the §3.2 extended range as headroom for keypoint error. The clamp only binds for
tightly curled cells, which are compact and lose nothing by being drawn smaller.

:func:`fit_crop_to_box` is the A/B alternative: an axis-aligned SQUARE crop cut from the
cell's amodal bounding box — what a plain box detector emits — with no rotation
normalization and the body left in frame. It shares this module, and everything
downstream of the affine, with the chain fit; only the placement differs.

numpy + cv2 only; no torch. Normalized coords follow §3.1: x_n = x/W, y_n = y/H.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike

POSE_NODES: tuple[str, ...] = (
    "Head", "Base", "Flag1", "Flag2", "Flag3", "Flag4", "Flag5", "Tip",
)
#: The centerline runs along the FLAGELLUM only: t=0 at the flagellar pocket
#: ("Base", the body junction of §3.3), t=1 at the free tip. "Head" is the posterior
#: pole of the cell body and is not part of the centerline.
FLAGELLUM_CHAIN: tuple[str, ...] = (
    "Base", "Flag1", "Flag2", "Flag3", "Flag4", "Flag5", "Tip",
)


def _translate(tx: float, ty: float) -> np.ndarray:
    M = np.eye(3, dtype=np.float64)
    M[0, 2], M[1, 2] = tx, ty
    return M


def _rotate(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    M = np.eye(3, dtype=np.float64)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return M


def _scale(sx: float, sy: float | None = None) -> np.ndarray:
    M = np.eye(3, dtype=np.float64)
    M[0, 0], M[1, 1] = sx, sx if sy is None else sy
    return M


def catmull_rom_densify(pts: ArrayLike, per_segment: int = 16) -> np.ndarray:
    """Uniform Catmull-Rom through ``pts`` (N,2) -> a dense polyline, in numpy.

    The numpy twin of :func:`centerline.curve.sample_curve`; ``tests/test_curve.py``
    pins the two to agree, so this module stays torch-free for inference without
    forking the curve convention (R5). Endpoints use the same reflected phantom
    points as the torch version.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] < 2:
        return p.copy()
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    u = np.linspace(0.0, 1.0, per_segment, endpoint=False)[None, :, None]
    # All segments at once: (N-1, 1, 2) control windows against (1, S, 1) parameters.
    # The per-element arithmetic is the one the per-segment loop did, in the same
    # order, so the output is bit-identical -- just without a Python loop over 128
    # segments per cell (this ran ~4 ms per cell in the generator's profile).
    p0, p1, p2, p3 = (ext[i : ext.shape[0] - 3 + i, None, :] for i in range(4))
    segs = 0.5 * (
        2 * p1
        + (-p0 + p2) * u
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * u**3
    )
    return np.vstack([segs.reshape(-1, 2), p[-1][None, :]])


@dataclass(frozen=True)
class CropFit:
    """The crop transform for one cell, plus the quantities metrics need.

    ``M`` maps full-image px -> crop px. ``scale`` is crop px per full px, so
    ``1 / scale`` converts a crop-px error back to full-res px (design_verification
    U1). ``clamped`` records that containment, not arc length, set the scale.

    ``arc_px`` is the chain's spline arc length, the quantity the chain fit scales
    against. A box fit has no chain, so :func:`fit_crop_to_box` sets it to NaN rather
    than 0.0 — nothing outside the tests reads it, and a NaN surfaces immediately if
    something starts to, where a zero would quietly drag an average down.
    """

    M: np.ndarray
    scale: float
    theta: float
    arc_px: float
    clamped: bool


_DEGENERATE_AXIS = 1e-9


def axis_angle(junction_xy: ArrayLike, tip_xy: ArrayLike) -> float:
    """Angle of the junction->tip axis, 0.0 when the two coincide.

    THE single definition of the crop's rotation. A flagellum that curls through a
    full turn brings its tip back onto its base, leaving the axis undefined to within
    float noise — and ``arctan2`` of that noise is not small, it is whatever quadrant
    the last ulp lands in (typically +-pi). Every caller must agree on the fallback,
    or the affine rotates one way while the containment maths assumes another.
    """
    j = np.asarray(junction_xy, dtype=np.float64).reshape(2)
    d = np.asarray(tip_xy, dtype=np.float64).reshape(2) - j
    if float(np.hypot(d[0], d[1])) <= _DEGENERATE_AXIS:
        return 0.0
    return float(np.arctan2(d[1], d[0]))


def crop_affine(
    junction_xy: ArrayLike,
    theta: float,
    scale: float,
    crop_w: int = 384,
    crop_h: int = 128,
    junction_anchor_frac: float = 0.08,
    y_center_px: float = 0.0,
) -> np.ndarray:
    """(3,3) float64 affine mapping full-image px -> crop px, for an explicit ``theta``.

    Rotates by ``-theta``, scales full px -> crop px by ``scale``, and places the
    junction at x = ``junction_anchor_frac * crop_w``. ``y_center_px`` is the
    rotated-frame y (full-image px, relative to the junction) that lands on the crop's
    vertical centre — 0.0 reproduces the Draft-v1 junction-centred anchor.
    """
    j = np.asarray(junction_xy, dtype=np.float64).reshape(2)
    ax = junction_anchor_frac * crop_w
    ay = crop_h / 2.0 - scale * y_center_px
    return _translate(ax, ay) @ _scale(scale) @ _rotate(-theta) @ _translate(-j[0], -j[1])


def crop_affine_from_axis(
    junction_xy: ArrayLike,
    tip_xy: ArrayLike,
    scale: float,
    crop_w: int = 384,
    crop_h: int = 128,
    junction_anchor_frac: float = 0.08,
    y_center_px: float = 0.0,
) -> np.ndarray:
    """:func:`crop_affine` with the rotation taken from the junction->tip axis."""
    return crop_affine(
        junction_xy, axis_angle(junction_xy, tip_xy), scale,
        crop_w, crop_h, junction_anchor_frac, y_center_px,
    )


def fit_crop_to_chain(
    chain_xy: ArrayLike,
    crop_w: int = 384,
    crop_h: int = 128,
    arc_frac: float = 0.80,
    junction_anchor_frac: float = 0.08,
    fit_margin: float = 0.0,
) -> CropFit:
    """Derive the whole crop transform from a centerline chain (junction -> tip).

    ``chain_xy`` is an (N, 2) polyline in full-image px: the YOLO-pose flagellum
    keypoints at inference, and the same (jittered) keypoints during data generation,
    so the two paths stay one code path (R5). N >= 2.

    Scale targets ``arc_frac * crop_w`` for the chain's arc length, then is reduced if
    needed so the chain stays inside [-fit_margin, 1 + fit_margin] on both axes.

    ``fit_margin`` is deliberately 0.0, NOT the §3.2 extended range of 0.1: the chain
    is fitted into the crop proper and the extended range is kept as pure headroom.
    The chain is only a 7-node estimate of the true centerline (and at inference a
    noisy one), so it under-reads the bulge of a heavily curled flagellum. Spending
    the extended range on the fit leaves nothing for that error and puts 1.25% of GT
    outside the representable range; reserving it drops that to 0.75% while clamping
    only 2% of cells. Must be >= 0 — a negative margin inverts the x limit below.

    Arc length and bbox are measured on the chain SPLINE, not the chain polyline: a
    7-node chain chords across every bulge and under-reads both.
    """
    if fit_margin < 0.0:
        raise ValueError(f"fit_margin must be >= 0, got {fit_margin}")
    chain = np.asarray(chain_xy, dtype=np.float64).reshape(-1, 2)
    if chain.shape[0] < 2:
        raise ValueError(f"chain needs >= 2 points, got {chain.shape[0]}")

    dense = catmull_rom_densify(chain)
    j = chain[0]
    theta = axis_angle(j, chain[-1])
    c, s_ = np.cos(-theta), np.sin(-theta)
    rot = np.array([[c, -s_], [s_, c]], dtype=np.float64)
    r = (dense - j) @ rot.T  # rotated frame, junction at the origin

    arc = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
    s_arc = arc_frac * crop_w / max(arc, 1e-9)

    ax = junction_anchor_frac * crop_w
    e = fit_margin
    limits = [s_arc]
    xmax, xmin = float(r[:, 0].max()), float(r[:, 0].min())
    if xmax > 1e-9:
        limits.append(((1.0 + e) * crop_w - ax) / xmax)
    if xmin < -1e-9:
        limits.append((ax + e * crop_w) / (-xmin))
    span_y = float(r[:, 1].max() - r[:, 1].min())
    if span_y > 1e-9:
        limits.append((1.0 + 2.0 * e) * crop_h / span_y)
    scale = float(min(limits))

    y_center = 0.5 * float(r[:, 1].max() + r[:, 1].min())
    # Pass theta rather than the tip: re-deriving it inside the affine would disagree
    # with the containment maths above for a near-closed curl (see axis_angle).
    m = crop_affine(j, theta, scale, crop_w, crop_h, junction_anchor_frac, y_center)
    return CropFit(M=m, scale=scale, theta=theta, arc_px=arc, clamped=scale < s_arc - 1e-12)


def extend_box_at_frame_edge(
    box_xyxy: ArrayLike,
    image_shape: tuple[int, int],
    frac: float,
    tol: float = 0.5,
) -> np.ndarray:
    """Push every side of ``box_xyxy`` that lies ON the frame border outward past it.

    A detector's box is clipped at the image border, so for a cell whose body lies
    beyond the frame the box holds the visible flagellum only and says nothing about
    where the cell continues. Fitting the square crop to that box leaves the amodal
    stretch (the base, the hidden part of the flagellum) outside the representable
    range, and the generator then has to DROP such cells (``crop.clip_box_to_frame``):
    measured on the 20x recording, the model trained without them draws the curve into
    the black past the edge on 8% of detections and loses 7 points of line coverage
    there (v11_real_review.md). This is the one rule that gives the crop room for the
    amodal stretch while staying a function of the detector's box alone, so generation
    and inference agree: a side within ``tol`` px of the frame border (a clipped box
    sits exactly on it) is moved outward by ``frac`` times the box's extent along that
    axis. Sides away from the border, and ``frac <= 0``, leave the box untouched.
    Torch-free; shared by ``synth.sample.crop_fit`` and the real-data inference.
    """
    b = np.asarray(box_xyxy, dtype=np.float64).reshape(4).copy()
    if frac <= 0.0:
        return b
    h, w = float(image_shape[0]), float(image_shape[1])
    bw, bh = max(float(b[2] - b[0]), 0.0), max(float(b[3] - b[1]), 0.0)
    if b[0] <= tol:
        b[0] -= frac * bw
    if b[2] >= w - tol:
        b[2] += frac * bw
    if b[1] <= tol:
        b[1] -= frac * bh
    if b[3] >= h - tol:
        b[3] += frac * bh
    return b


def fit_crop_to_box(
    box_xyxy: ArrayLike,
    crop_w: int = 384,
    crop_h: int = 128,
    pad: float = 1.15,
) -> CropFit:
    """Derive the crop transform from an AXIS-ALIGNED amodal box (the box-mode fit).

    ``box_xyxy`` is (4,) [x0, y0, x1, y1] in full-image px — the amodal union of the
    cell body and the whole flagellum centerline, which is what a plain box detector is
    asked to emit (``synth.geometry.CellGeometry.cell_bbox``).

    A SQUARE region of side ``pad * max(box_w, box_h)`` centred on the box is mapped
    onto the crop centre, so the affine is pure translate + scale: ``theta`` is 0.0 and
    the cell keeps its image orientation. That is the whole point of the mode — the body
    stays in frame and unrotated, so base->tip direction has to be read out of the
    imagery instead of being handed to the model by the transform, as the chain fit's
    junction-on-the-left convention does (§3.3).

    Containment, for the same reason the chain fit clamps: the square maps to
    ``crop_centre +- min(crop_w, crop_h) / 2`` on both axes, which is inside the crop on
    both; and at ``pad >= 1`` the box is inside the square. So the whole box — body and
    centerline — lands in [0, 1] normalized, with no clamp needed and the §3.2 extended
    range left entirely as headroom. ``pad < 1`` crops into the cell and forfeits that.

    ``clamped`` is therefore always False: nothing here can bind but the box itself.
    """
    box = np.asarray(box_xyxy, dtype=np.float64).reshape(4)
    if not bool(np.all(np.isfinite(box))):
        raise ValueError(f"box must be finite, got {box.tolist()}")
    if pad <= 0.0:
        raise ValueError(f"pad must be > 0, got {pad}")
    bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
    if bw < 0.0 or bh < 0.0:
        raise ValueError(f"box must be [x0, y0, x1, y1] with x1 >= x0, got {box.tolist()}")
    side = pad * max(bw, bh)
    if side <= _DEGENERATE_AXIS:
        raise ValueError(f"box has no extent: {box.tolist()}")

    scale = float(min(crop_w, crop_h)) / side
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    m = _translate(crop_w / 2.0, crop_h / 2.0) @ _scale(scale) @ _translate(-cx, -cy)
    return CropFit(M=m, scale=scale, theta=0.0, arc_px=float("nan"), clamped=False)


def pose_to_chain(
    kpts_xy: ArrayLike,
    conf: ArrayLike | None = None,
    min_conf: float = 0.3,
    nodes: Sequence[str] = POSE_NODES,
) -> np.ndarray | None:
    """YOLO-pose keypoints -> the flagellum chain used to build the crop, or None.

    ``kpts_xy`` is (len(nodes), 2) in full-image px with missing nodes as NaN; ``conf``
    is the matching per-node confidence, when the detector supplies one. Nodes are
    taken in :data:`FLAGELLUM_CHAIN` order, dropping any that are NaN or below
    ``min_conf``. This is the *only* adapter between stage-1 and the crop.

    A cell missing its Base or its Tip has no defined centerline direction (§3.3), so
    it returns None and the caller skips it rather than cropping an arbitrary axis.
    """
    kp = np.asarray(kpts_xy, dtype=np.float64).reshape(len(nodes), 2)
    index = {name: i for i, name in enumerate(nodes)}
    c = None if conf is None else np.asarray(conf, dtype=np.float64).reshape(len(nodes))

    chain: list[np.ndarray] = []
    kept: list[str] = []
    for name in FLAGELLUM_CHAIN:
        i = index.get(name)
        if i is None:
            continue
        p = kp[i]
        if not bool(np.all(np.isfinite(p))):
            continue
        if c is not None and float(c[i]) < min_conf:
            continue
        chain.append(p)
        kept.append(name)

    if len(chain) < 2 or kept[0] != FLAGELLUM_CHAIN[0] or kept[-1] != FLAGELLUM_CHAIN[-1]:
        return None
    return np.asarray(chain, dtype=np.float64)


def invert_affine(M: ArrayLike) -> np.ndarray:
    """Inverse of a 3x3 affine."""
    return np.linalg.inv(np.asarray(M, dtype=np.float64))


def transform_points(pts: ArrayLike, M: ArrayLike) -> np.ndarray:
    """Apply a 3x3 affine to (N,2) px points; also accepts a single (2,) point."""
    pts = np.asarray(pts, dtype=np.float64)
    single = pts.ndim == 1
    p = np.atleast_2d(pts)
    hom = np.concatenate([p, np.ones((p.shape[0], 1))], axis=1)
    out = hom @ np.asarray(M, dtype=np.float64).T
    out = out[:, :2] / out[:, 2:3]
    return out[0] if single else out


def warp_image(img: np.ndarray, M: ArrayLike, crop_w: int, crop_h: int) -> np.ndarray:
    """Warp a full image into the crop via the top 2x3 of M (linear, black border)."""
    M23 = np.asarray(M, dtype=np.float64)[:2, :]
    return cv2.warpAffine(
        img, M23, (crop_w, crop_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


#: Intensity of the previous-curve plane at the base; it ramps linearly to 1.0 at the tip.
PREV_RAMP_LO = 0.25


def draw_prev_curve(ctrl_n: ArrayLike | None, crop_w: int, crop_h: int, thick: int = 3) -> np.ndarray:
    """The previous frame's curve as an (H, W) float32 input plane, 0 where there is none.

    ``model.prev_channel``. The curve's through-points (normalized crop coords, base
    first) are drawn as a polyline whose intensity RAMPS from PREV_RAMP_LO at the base to
    1.0 at the tip. The ramp is the point: a plain mask of a self-overlapping curve says
    where the flagellum was, not which strand is which arc position -- and that ordering
    is exactly what the per-point maps get wrong at a crossing or a tight U. ``None`` (no
    previous curve: track start, or dropped in training) is an all-zero plane, so "absent"
    is a zero input and not a grey level. Segments are drawn base -> tip, so where the curve
    overlaps itself the distal strand is on top. Used by the datamodule AND real_infer.py:
    one function, so training and inference cannot draw it differently.
    """
    plane = np.zeros((int(crop_h), int(crop_w)), dtype=np.float32)
    if ctrl_n is None:
        return plane
    p = np.asarray(ctrl_n, dtype=np.float64).reshape(-1, 2) * np.array([crop_w, crop_h], dtype=np.float64)
    if len(p) < 2 or not np.isfinite(p).all():
        return plane
    # fixed-point coordinates: sub-pixel placement, a 3 px line at 1/16 px precision
    q = np.rint(p * 16.0).astype(np.int32)
    n = len(q) - 1
    for k in range(n):
        v = PREV_RAMP_LO + (1.0 - PREV_RAMP_LO) * (k + 0.5) / n
        cv2.line(plane, (int(q[k, 0]), int(q[k, 1])), (int(q[k + 1, 0]), int(q[k + 1, 1])),
                 float(v), int(thick), cv2.LINE_AA, 4)
    return plane


def normalize_points(pts_px: ArrayLike, crop_w: int, crop_h: int) -> np.ndarray:
    """Crop px -> normalized crop coords (§3.1: x/W, y/H)."""
    pts = np.asarray(pts_px, dtype=np.float64)
    single = pts.ndim == 1
    p = np.atleast_2d(pts) / np.array([crop_w, crop_h], dtype=np.float64)
    return p[0] if single else p


def inside_extended(pts_n: ArrayLike, extended: float) -> np.ndarray:
    """Which normalized points lie in the REPRESENTABLE range [-extended, 1+extended]
    on both axes -> (N,) bool. The one definition of "inside" for the endpoint
    visibility flags (generator and datamodule) and the per-point visibility target:
    the two conventions used to disagree by a crop margin (design_verification.md).
    """
    p = np.asarray(pts_n, dtype=np.float64).reshape(-1, 2)
    lo, hi = -float(extended), 1.0 + float(extended)
    return (p[:, 0] >= lo) & (p[:, 0] <= hi) & (p[:, 1] >= lo) & (p[:, 1] <= hi)


def denormalize_points(pts_n: ArrayLike, crop_w: int, crop_h: int) -> np.ndarray:
    """Normalized crop coords -> crop px (inverse of normalize_points)."""
    pts = np.asarray(pts_n, dtype=np.float64)
    single = pts.ndim == 1
    p = np.atleast_2d(pts) * np.array([crop_w, crop_h], dtype=np.float64)
    return p[0] if single else p


def random_aug_affine(
    rng: np.random.Generator,
    translate_frac: float,
    rotate_deg: float,
    scale_frac: float,
    crop_w: int,
    crop_h: int,
) -> np.ndarray:
    """Random augmentation affine A in CROP px space (§4.3).

    Uniform translation +/- translate_frac * crop_w on both axes, rotation
    +/- rotate_deg, isotropic scale 1 +/- scale_frac; rotation and scale are about
    the crop center. Compose with the crop affine as M_aug = A @ M. Zero magnitudes
    yield the identity.
    """
    tx = float(rng.uniform(-translate_frac, translate_frac)) * crop_w
    ty = float(rng.uniform(-translate_frac, translate_frac)) * crop_w
    rot = np.deg2rad(float(rng.uniform(-rotate_deg, rotate_deg)))
    s = 1.0 + float(rng.uniform(-scale_frac, scale_frac))
    cx, cy = crop_w / 2.0, crop_h / 2.0
    return (
        _translate(tx, ty)
        @ _translate(cx, cy) @ _rotate(rot) @ _scale(s) @ _translate(-cx, -cy)
    )


def heatmap_affine(A: ArrayLike, stride: int) -> np.ndarray:
    """Conjugate a crop-px affine into stride-``stride`` heatmap space."""
    a = np.asarray(A, dtype=np.float64)
    down, up = _scale(1.0 / stride), _scale(float(stride))
    return down @ a @ up


def apply_affine_to_sample(
    crop_img: np.ndarray,
    pts_px: ArrayLike,
    A: ArrayLike,
    crop_w: int,
    crop_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a crop image by A and map its GT points (crop px) through A. Convenience
    used by the datamodule to apply augmentation consistently to image and geometry."""
    warped = warp_image(crop_img, A, crop_w, crop_h)
    return warped, transform_points(pts_px, A)


# --------------------------------------------------------------------------------------
# Target hint: encode the stage-1 detection into the crop (torch-free, shared by the
# datamodule and by whoever feeds the exported model)
# --------------------------------------------------------------------------------------

HINT_MODES = ("none", "box", "body", "blackout", "body+flag")

#: Channel-2 intensity code for ``body+flag``: the flagellum box is drawn first at
#: ``FLAG_HINT_VALUE`` and the body box on top at 255, so where they overlap the body
#: wins. A grey-level code rather than a fourth channel keeps the pretrained RGB stem
#: and the exported model's input shape unchanged.
FLAG_HINT_VALUE = 128


def rasterize_heatmap(
    poly_n: ArrayLike, crop_w: int, crop_h: int, stride: int, sigma: float = 1.5
) -> np.ndarray:
    """Ridge heatmap target at ``stride`` from a normalized polyline -> (H/s, W/s) float32.

    ``exp(-d^2 / 2 sigma^2)`` of the distance transform to the rasterized polyline, in
    heatmap cells -- the same construction ``synth.sample._heatmap_target`` writes into
    the shards at generation time. Kept torch-free here so the datamodule can rebuild
    the target at a stride the shards were NOT rendered at (``crop.heatmap_stride: 2``
    on stride-4 shards) instead of forcing a re-render for a readout change.
    """
    hw, hh = crop_w // stride, crop_h // stride
    pts = np.asarray(poly_n, dtype=np.float64).reshape(-1, 2) * np.array(
        [crop_w / stride, crop_h / stride]
    )
    finite = np.isfinite(pts).all(axis=1)
    mask = np.full((hh, hw), 255, dtype=np.uint8)
    if finite.sum() >= 2:
        poly = np.rint(pts[finite]).astype(np.int32)
        cv2.polylines(mask, [poly], False, 0, 1, cv2.LINE_8)
    if mask.min() == 255:  # polyline entirely outside the heatmap frame
        return np.zeros((hh, hw), dtype=np.float32)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    return np.clip(np.exp(-(dt ** 2) / (2.0 * float(sigma) ** 2)), 0.0, 1.0).astype(np.float32)


def transform_box(box_n: ArrayLike, A: ArrayLike, crop_w: int, crop_h: int) -> np.ndarray:
    """Axis-aligned box (normalized crop coords) through a crop-px affine ``A``.

    The four corners are mapped and re-boxed, so a rotation yields the enclosing box
    -- slightly loose, which is what a detector's box would be too.
    """
    b = np.asarray(box_n, dtype=np.float64).reshape(4)
    corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
    c = normalize_points(transform_points(denormalize_points(corners, crop_w, crop_h), A),
                         crop_w, crop_h)
    return np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()])


def jitter_box(rng: np.random.Generator, box_n: ArrayLike, frac: float) -> np.ndarray:
    """Perturb a box the way a detector would: each side scaled by ``1 +- frac`` and the
    centre shifted by up to ``frac`` of the box size per axis (uniform)."""
    b = np.asarray(box_n, dtype=np.float64).reshape(4)
    bw, bh = b[2] - b[0], b[3] - b[1]
    cx = 0.5 * (b[0] + b[2]) + float(rng.uniform(-frac, frac)) * bw
    cy = 0.5 * (b[1] + b[3]) + float(rng.uniform(-frac, frac)) * bh
    bw *= 1.0 + float(rng.uniform(-frac, frac))
    bh *= 1.0 + float(rng.uniform(-frac, frac))
    return np.array([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh])


def _box_px(box_n: ArrayLike, w: int, h: int) -> tuple[int, int, int, int]:
    b = np.asarray(box_n, dtype=np.float64).reshape(4)
    x0 = int(np.clip(np.floor(b[0] * w), 0, w))
    y0 = int(np.clip(np.floor(b[1] * h), 0, h))
    x1 = int(np.clip(np.ceil(b[2] * w), x0, w))
    y1 = int(np.clip(np.ceil(b[3] * h), y0, h))
    return x0, y0, x1, y1


def apply_target_hint(
    crop_u8: np.ndarray,
    mode: str,
    box_n: ArrayLike | None = None,
    body_box_n: ArrayLike | None = None,
    flag_box_n: ArrayLike | None = None,
) -> np.ndarray:
    """Draw the stage-1 detection into an (H, W, 3) uint8 grey-replicated crop.

    A box crop spans the cell's whole extent and, in a dense field, several other cells
    cross it; nothing in the image says which one is the target. The chain crop had
    that for free (junction on the left); box mode gets it from the detector instead:

    * ``"box"``      channel 2 := 255 inside the animal box, 0 outside. The animal box
                     is the crop minus its pad, so this mostly marks the edge.
    * ``"body"``     channel 2 := 255 inside the BODY box (a 3-class detector's class
                     1). No body box -> channel 2 all zero, "no hint": the datamodule
                     trains that case in (``data.aug.hint_drop_p``).
    * ``"blackout"`` every channel zeroed outside the animal box.
    * ``"body+flag"`` channel 2 := 255 inside the body box, ``FLAG_HINT_VALUE`` (128)
                     inside the FLAGELLUM box (the 3-class detector's class 2: the
                     amodal extent of the flagellum, ``meta.json``'s ``flag_box_n``), 0
                     elsewhere; body wins where they overlap. The flag box pins where
                     the tip can be -- the visible-tip error and the neighbour-swap
                     failures in dense fields are what it is for (run v7_body's
                     per-point evaluation, data/inspect/v7_body). Either box may be
                     missing; the datamodule trains those cases in.
    * ``"none"``     unchanged.

    Channels 0-1 always keep the image, so a pretrained RGB stem is untouched. Boxes
    are in normalized crop coordinates (``meta.json``'s ``box_n`` / ``body_box_n``).
    Whoever feeds the exported model must call this the same way.
    """
    if mode == "none":
        return crop_u8
    if mode not in HINT_MODES:
        raise ValueError(f"target_hint must be one of {HINT_MODES}, got {mode!r}")
    if crop_u8.ndim != 3 or crop_u8.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) crop, got {crop_u8.shape}")
    h, w = crop_u8.shape[:2]
    out = crop_u8.copy()
    if mode == "blackout":
        if box_n is None:
            raise ValueError("target_hint 'blackout' needs box_n")
        x0, y0, x1, y1 = _box_px(box_n, w, h)
        keep = np.zeros((h, w), dtype=bool)
        keep[y0:y1, x0:x1] = True
        out[~keep] = 0
        return out
    if mode == "body+flag":
        out[..., 2] = 0
        if flag_box_n is not None:
            x0, y0, x1, y1 = _box_px(flag_box_n, w, h)
            out[y0:y1, x0:x1, 2] = FLAG_HINT_VALUE
        if body_box_n is not None:
            x0, y0, x1, y1 = _box_px(body_box_n, w, h)
            out[y0:y1, x0:x1, 2] = 255
        return out
    box = body_box_n if mode == "body" else box_n
    if mode == "box" and box is None:
        raise ValueError("target_hint 'box' needs box_n")
    out[..., 2] = 0
    if box is not None:
        x0, y0, x1, y1 = _box_px(box, w, h)
        out[y0:y1, x0:x1, 2] = 255
    return out
