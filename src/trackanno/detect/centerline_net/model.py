"""CenterlineNet: Stage-2 rod centerline regression backbone + heads.

Pure ``torch`` + ``timm`` (no Lightning). See centerline_design_doc.md §5 and
design_verification.md finding B1 (out_indices=(1, 3), not the doc's (2, 3)).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Output activation range for ctrl/aux coords (design doc §3.2): (-0.1, 1.1).
_LO, _SPAN = -0.1, 1.2

# How far the initial curve may sit from the horizontal line, in normalized coords
# (design doc §5: "bias such that initial curve ~ horizontal line through crop
# centre"). Turned into a weight std by _init_heads.
_INIT_COORD_STD = 0.005

# Keeps _inv_act finite when a soft-argmax coordinate lands on the very edge of the
# extended range (the padded grid's outermost cell centre is inside it, but by little).
_INV_ACT_EPS = 1e-4


def _act(x: Tensor) -> Tensor:
    """Map raw logits to extended normalized coords in (-0.1, 1.1)."""
    return _LO + _SPAN * torch.sigmoid(x)


def _inv_act(t: Tensor) -> Tensor:
    """Inverse of :func:`_act`: logit that yields target coord ``t``."""
    p = (t - _LO) / _SPAN
    return torch.log(p / (1.0 - p))


def soft_argmax(logits: Tensor, grid: Tensor) -> Tensor:
    """Expected coordinate under ``softmax(logits)`` -> (B, K, 2), always fp32.

    ``logits`` (B, K, H, W); ``grid`` (2, H, W) holds each cell's (x, y) in normalized
    crop coords. Autocast is disabled inside: the result is a centroid over ~4400
    cells, and bf16's mantissa is far too short for a sub-cell answer.
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        prob = logits.float().flatten(2).softmax(dim=-1)  # (B, K, H*W)
        return prob @ grid.float().flatten(1).t()  # (B, K, 2)


def local_soft_argmax(logits: Tensor, grid: Tensor, radius_cells: float = 5.0) -> Tensor:
    """Expected coordinate under ``softmax(logits)`` restricted to a box window of
    ``radius_cells`` around each map's PEAK -> (B, K, 2), always fp32.

    The unrestricted mean (:func:`soft_argmax`) is the correct estimator only for a
    unimodal map. Where the image is ambiguous -- a coil hiding an unknown length of
    flagellum, so every later point is unsure of its arc position -- the map splits,
    and the mean lands between the modes, off the ridge. This reads the coordinate off
    the mode the network actually believes in, keeping the sub-cell precision of the
    centroid inside that window.

    It is a mitigation, not the cure: with a split map neighbouring points can pick
    different modes, which trades the off-ridge kink for a jump along the curve
    (measured on the 2026-09 recording: recall@2px 0.837 -> 0.855, but the p90 of
    max/median segment length 2.3 -> 21). ``loss.w_ptconc`` is the fix that removes the
    far mass itself; this switch exists to run a checkpoint trained without it, and as
    the matching train-time decode when the two are used together.

    The window is separable (a box in cell index), so the masked mean is three matmul
    chains over ``p`` and no (B, K, H, W) mask is ever built.
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        lg = logits.float()
        b, k, h, w = lg.shape
        g = grid.float()
        xs, ys = g[0, 0], g[1, :, 0]  # (Wp,), (Hp,)
        p = lg.flatten(2).softmax(dim=-1).view(b, k, h, w)
        # argmax on the LOGITS: softmax is monotonic, so the winner is the same, but a
        # float32 softmax can manufacture ties between logits that differ, and CUDA's
        # tie-breaking is not guaranteed deterministic.
        flat = lg.flatten(2).argmax(dim=-1)  # (B, K); an index, so no gradient path
        iy = torch.arange(h, device=lg.device, dtype=lg.dtype)
        ix = torch.arange(w, device=lg.device, dtype=lg.dtype)
        ay = ((iy[None, None, :] - torch.div(flat, w, rounding_mode="floor")[..., None].to(lg.dtype)).abs()
              <= radius_cells).to(lg.dtype).unsqueeze(-1)   # (B,K,Hp,1)
        ax = (((ix[None, None, :] - (flat % w)[..., None].to(lg.dtype)).abs())
              <= radius_cells).to(lg.dtype).unsqueeze(-2)   # (B,K,1,Wp)
        ayT, axT = ay.transpose(-1, -2), ax.transpose(-1, -2)
        mass = (ayT @ p @ axT).clamp_min(1e-12)
        mx = ayT @ p @ (ax * xs).transpose(-1, -2)
        my = (ay * ys[..., None]).transpose(-1, -2) @ p @ axT
        return torch.cat([mx / mass, my / mass], dim=-1)[..., 0, :]


class _IntegralHead(nn.Module):
    """Per-through-point heatmaps at stride 4, decoded by soft-argmax.

    Integral regression (Sun et al., ECCV 2018; DSNT, Nibali et al. 2018): point k gets
    its own logit map, a softmax over the map, and the expected coordinate out. It keeps
    a heatmap's spatial precision and a regression head's differentiable, ordered
    output. An amodal point works the same way -- the map lights up where the network
    believes the point is -- and a self-crossing is a non-issue since every point owns
    its map.

    Why it exists next to the flatten-and-MLP head: run v4 (job 2313057, `spatial` +
    one refinement step, n_ctrl 129) sat at val/perp_mean_um 0.283 from epoch ~20 to 80
    against a 0.15 target, with the refinement step contributing ~0.001 normalized
    (see EpochSummaryCallback's d_refine column), while the ridge heatmap on the same
    trunk localizes cleanly. That head regresses 258 coordinates out of a (4, 12)
    stride-32 grid through a 6403 -> 512 dense layer: it has to decode sub-cell
    position from channel content, which is the DeepPose regime that heatmap methods
    have beaten on localization since Tompson et al. 2014. This head reads position off
    the map instead.

    Inputs and geometry:

    * The ridge heatmap TRUNK (stride 4, already supervised by L_hm to light up on the
      centerline) concatenated with a 1x1 projection of C4 upsampled onto it. The trunk
      carries the fine ridge; C4 carries the global context a point needs to know its
      arc fraction (C3's receptive field is ~220 px on a 384-wide crop, short of the
      whole cell). Two CoordConv channels let the head condition on absolute position.
    * The map is computed on a REPLICATE-padded grid covering the §3.2 extended range,
      so a tip outside the crop has somewhere to put its mass: ``round(extended * H/4)``
      cells per side vertically, ``round(extended * W/4)`` horizontally.
    * The final conv is zero-initialized, and a learnable per-point LOCATION PRIOR map
      is added to the logits. It starts as a Gaussian of ``prior_sigma`` cells on the
      horizontal line through the crop centre, point k at x = k/(K-1) -- the same
      starting curve the MLP head's bias init gives (design doc §5) -- so the two heads
      begin from the same place and the chain crop's strong layout prior (junction at
      x = 0.08, tip to the right) is available from step 0 rather than relearned. It is
      a parameter, so data can move or flatten it; weight decay fades it over training.
      ``prior_sigma <= 0`` disables it, and every point then starts at the grid centre.
    """

    def __init__(
        self,
        trunk_ch: int,
        c4_ch: int,
        n_pts: int,
        hidden: int,
        ctx_ch: int,
        hm_hw: tuple[int, int],
        extended: float,
        prior_sigma: float = 4.0,
        decode: str = "global",
        decode_radius: float = 5.0,
        head_point: bool = False,
        head_prior_xy: tuple[float, float] = (0.02, 0.5),
    ) -> None:
        super().__init__()
        if decode not in ("global", "local"):
            raise ValueError(f"integral_decode must be 'global' or 'local', got {decode!r}")
        self.decode = decode
        self.decode_radius = float(decode_radius)
        h, w = int(hm_hw[0]), int(hm_hw[1])
        self.pad_y = round(extended * h)
        self.pad_x = round(extended * w)
        self.ctx = nn.Sequential(
            nn.Conv2d(c4_ch, ctx_ch, kernel_size=1),
            nn.BatchNorm2d(ctx_ch),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(trunk_ch + ctx_ch + 2, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.out = nn.Conv2d(hidden, n_pts, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        # Cell centres of the padded grid in normalized crop coords (§3.1): the crop
        # proper spans [0, 1]; the padding cells continue the same spacing outward.
        ys = (torch.arange(h + 2 * self.pad_y, dtype=torch.float32) + 0.5 - self.pad_y) / h
        xs = (torch.arange(w + 2 * self.pad_x, dtype=torch.float32) + 0.5 - self.pad_x) / w
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid", torch.stack([gx, gy], dim=0), persistent=False)

        self.prior: nn.Parameter | None = None
        if prior_sigma > 0.0:
            # Squared distance in CELL units from point k's initial location, so the
            # prior is isotropic on the image whatever the crop's aspect ratio.
            x0 = torch.linspace(0.0, 1.0, n_pts).view(-1, 1, 1)
            dx = (gx[None] - x0) * w
            dy = (gy[None] - 0.5) * h
            self.prior = nn.Parameter(-(dx * dx + dy * dy) / (2.0 * float(prior_sigma) ** 2))

        # model.head_point (data_v21, 2026-10-23): ONE more point map, for the body's
        # posterior pole (SLEAP "Head"), read off the same features with the same decode. Kept
        # OUT of ``ctrl`` (its own 1x1 readout, its own output), so the curve's smoothness /
        # arc / tangent terms never see it. Zero-init readout and a location prior a little
        # BEHIND the base (point 0 starts at x = 0; the chain crop's junction sits at 0.08, the
        # body behind it) -- learnable, like the points' prior. Created without drawing random
        # numbers (torch.zeros, no nn.Conv2d init): every other parameter's init is unchanged.
        # Off: no parameters at all, so every older checkpoint loads strict.
        self.head_point = bool(head_point)
        self.register_parameter("head_w", None)
        self.register_parameter("head_b", None)
        self.register_parameter("head_prior", None)
        if self.head_point:
            self.head_w = nn.Parameter(torch.zeros(1, hidden, 1, 1))
            self.head_b = nn.Parameter(torch.zeros(1))
            if prior_sigma > 0.0:
                hx, hy = (float(v) for v in head_prior_xy)
                hdx = (gx - hx) * w
                hdy = (gy - hy) * h
                self.head_prior = nn.Parameter(
                    (-(hdx * hdx + hdy * hdy) / (2.0 * float(prior_sigma) ** 2)).unsqueeze(0))

    def _decode(self, logits: Tensor) -> Tensor:
        if self.decode == "local":
            return local_soft_argmax(logits, self.grid, self.decode_radius)
        return soft_argmax(logits, self.grid)

    def _head(self, feat: Tensor) -> tuple[Tensor, Tensor] | None:
        """model.head_point: (xy (B, 2) fp32, logits (B, 1, Hp, Wp)) from the head's own
        1x1 readout of the point features, or None when the option is off."""
        if not self.head_point:
            return None
        hl = F.conv2d(feat, self.head_w.to(feat.dtype), self.head_b.to(feat.dtype))
        if self.head_prior is not None:
            hl = hl.float() + self.head_prior.unsqueeze(0)   # fp32, as the points' prior
        return self._decode(hl)[:, 0], hl

    def forward(self, trunk: Tensor, c4: Tensor
                ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]:
        """(B, C, H, W) trunk + (B, C4, H/8, W/8) -> (ctrl (B, K, 2) fp32, logits (B, K, Hp, Wp),
        head: None, or (xy (B, 2), logits (B, 1, Hp, Wp)) with model.head_point)."""
        b = trunk.shape[0]
        ctx = F.interpolate(
            self.ctx(c4), size=trunk.shape[-2:], mode="bilinear", align_corners=False
        )
        f = F.pad(
            torch.cat([trunk, ctx], dim=1),
            (self.pad_x, self.pad_x, self.pad_y, self.pad_y),
            mode="replicate",
        )
        coords = self.grid.to(f.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        feat = self.conv(torch.cat([f, coords], dim=1))
        logits = self.out(feat)  # (B, K, Hp, Wp)
        if self.prior is not None:
            # fp32: under bf16 autocast the conv output is bf16, and adding a prior whose
            # tail reaches -400 in bf16 would quantize the logits near the peak to ~0.01,
            # which is where the centroid is decided.
            logits = logits.float() + self.prior.unsqueeze(0)
        return self._decode(logits), logits, self._head(feat)


def _sin_pe(n: int, dim: int) -> Tensor:
    """Sinusoidal encoding of the point INDEX, so the queries are distinguishable at init
    even though their learned part starts at zero.

    The index, not the arc fraction k/(n-1). Encoding the fraction makes the highest
    frequency complete ONE cycle across all n points, and at n=129, dim=192 that leaves
    neighbouring queries at cosine similarity 0.99993 with an effective rank of 4 -- the
    self-attention logits are then near-constant along the sequence, and `offsets` and
    `weights`, being linear in q, are near-identical for adjacent points. A head whose
    premise is "point k's strand is decided by k-1 and k+1" cannot start from a
    representation that cannot tell k from k+-1. The standard index form gives
    neighbouring cosine 0.97 and full rank.
    """
    t = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(dim // 2, dtype=torch.float32)
    f = torch.exp(-math.log(10000.0) * (2.0 * i / max(dim, 1)))
    return torch.cat([torch.sin(t * f), torch.cos(t * f)], 1)


class _QueryLayer(nn.Module):
    """One decoder layer: the queries talk to each other, then read the image.

    Self-attention first, because that is the whole point of this head. At a crossing
    the queries have to negotiate which strand each arc position takes, and in
    :class:`_IntegralHead` they cannot: point k's map is a 1x1 conv with a learned
    CONSTANT kernel that sees neither the image nor the other points.

    Cross-attention is DEFORMABLE (Zhu et al., ICLR 2021): each query samples
    ``n_points`` locations around its own reference point per head instead of attending
    over all Hp*Wp cells. Full attention would be 129 x ~9216 keys per sample, and
    deformable sampling also gives the local reads sub-cell localisation wants. The
    reference is updated per layer -- Deformable DETR's iterative refinement, and the
    same idea as the patch refiners already in this file.
    """

    def __init__(self, dim: int, heads: int, n_points: int,
                 ffn_mult: int = 4, dropout: float = 0.0, update_ref: bool = True) -> None:
        super().__init__()
        self.heads, self.n_points, self.dim = heads, n_points, dim
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.offsets = nn.Linear(dim, heads * n_points * 2)
        self.weights = nn.Linear(dim, heads * n_points)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim)
        )
        self.norm3 = nn.LayerNorm(dim)
        # The LAST layer's reference is consumed by nobody, so it would be dead weight.
        self.ref_update = nn.Linear(dim, 2) if update_ref else None
        # Zero-init the WEIGHTS of everything that could move this away from _IntegralHead
        # at step 0, so each layer's sampling pattern and reference update start as fixed
        # functions of the query rather than of the image. (The offset BIAS is the
        # exception -- see immediately below.)
        zeroed = [self.offsets, self.weights] + ([self.ref_update] if update_ref else [])
        for m in zeroed:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # ... except the offset BIAS, which gets Deformable DETR's spread init: one
        # direction per head, magnitude growing with the sample index, in CELLS. Leaving
        # it at zero puts every sample on the reference point, and then dL/d(offset_p) is
        # identical for all p, so gradient descent PRESERVES that symmetry and the
        # samples never separate -- measured: `weights` stayed dead forever, because how
        # you weight identical reads cannot matter. Step-0 equivalence with
        # _IntegralHead survives regardless: the gate multiplies all of this by zero.
        with torch.no_grad():
            th = torch.arange(heads, dtype=torch.float32) * (2.0 * math.pi / heads)
            d = torch.stack([th.cos(), th.sin()], -1)                    # (heads, 2)
            d = d / d.abs().amax(-1, keepdim=True)
            r = torch.arange(1, n_points + 1, dtype=torch.float32)       # (n_points,)
            self.offsets.bias.copy_((d[:, None, :] * r[None, :, None]).reshape(-1))

    def forward(self, q: Tensor, v: Tensor, ref: Tensor, span: Tensor) -> tuple[Tensor, Tensor]:
        """``q`` (B,K,D); ``v`` (B,heads,D/heads,Hp,Wp) the SHARED value projection;
        ``ref`` (B,K,2) in grid_sample's [-1,1]; ``span`` (2,) one CELL in those coords,
        so offsets are in cells and the head is resolution independent."""
        b, k, _ = q.shape
        q = self.norm1(q + self.self_attn(q, q, q, need_weights=False)[0])
        off = self.offsets(q).view(b, k, self.heads, self.n_points, 2)
        w = self.weights(q).view(b, k, self.heads, self.n_points).softmax(-1)
        loc = (ref[:, :, None, None, :] + off * span.view(1, 1, 1, 1, 2)).clamp(-1.0, 1.0)
        # Heads folded into the batch dim: a Python loop over heads issues heads x layers
        # grid_sample launches and is launch-bound at small batch (measured +110% step
        # time at batch 8 versus +21% at batch 32).
        hd = self.dim // self.heads
        g = loc.permute(0, 2, 1, 3, 4).reshape(b * self.heads, k, self.n_points, 2)
        s = F.grid_sample(v.reshape(b * self.heads, hd, *v.shape[-2:]), g,
                          mode="bilinear", padding_mode="border",
                          align_corners=False)                      # (B*heads, hd, K, P)
        s = (s * w.permute(0, 2, 1, 3).reshape(b * self.heads, 1, k, self.n_points)).sum(-1)
        msg = s.view(b, self.heads * hd, k).permute(0, 2, 1)        # (B, K, D)
        q = self.norm2(q + self.out_proj(msg))
        q = self.norm3(q + self.ffn(q))
        if self.ref_update is None:
            return q, ref
        return q, (ref + self.ref_update(q) * span.view(1, 1, 2)).clamp(-1.0, 1.0)


class _QueryPointHead(_IntegralHead):
    """:class:`_IntegralHead` with the 1x1 readout replaced by point QUERIES.

    The parent already computes everything but the last step: a stride-4 feature stack
    over the padded extended range, and a per-point logit map read off it by
    ``self.out``, a 1x1 conv whose weight is (K, hidden) -- K constant kernels. So point
    k's map is ``<w_k, F(x, y)>`` with ``w_k`` learned once and fixed, unable to depend
    on the image or on where the other points went. That is exactly the coupling a
    tight coil needs.

    Here ``w_k = w_k^static + Proj(q_k)``, with ``q_k`` the output of ``q_layers``
    decoder passes in which the queries attend to each other and read the feature map.
    The static term IS the parent's conv weight and ``Proj`` is zero-initialised, so at
    step 0 this head is exactly _IntegralHead. It still emits ``pt_logits`` on
    ``pt_grid``, so ``L_ptmap``, ``L_ptconc`` and the ``ptmap_offmass`` diagnostic all
    apply unchanged and eval stays comparable to v12/v13.

    Why keep the map instead of regressing coordinates from the queries (Poseur-style):
    every map-space term in ``losses.compute`` stays meaningful. The expensive part, the
    K x hidden x Hp x Wp contraction, is unchanged -- only the kernel's provenance is.

    Precedent: keypoints as tokens attending to one another is TokenPose (Li et al.,
    ICCV 2021), where token-to-token attention carries the anatomical constraints;
    ordered point queries along one polyline are MapTR/MapTRv2's inner hierarchy level
    (Liao et al., ICLR 2023); deformable sampling with an iteratively refined reference
    is Deformable DETR.

    Why it is needed. NOT because "decoding is exhausted" -- that claim was withdrawn in
    v13_review.md §4b, because the decode ceiling it rested on bounds a triage rule rather
    than mode selection. What supports it instead: v12_stack beats both v13 arms under
    every checkpoint-selection rule; v13's concentration loss moved `ptmap_offmass` by
    18-27% with no accuracy following, which is what configs/v13.yaml pre-registered as
    meaning the limit is architectural; and the parent head structurally cannot condition
    point k's map on the other points, which is a fact about the architecture rather than a
    measurement. Treat this as a well-motivated experiment, not a settled conclusion.
    """

    def __init__(self, *args, q_dim: int = 192, q_layers: int = 3, q_heads: int = 6,
                 q_points: int = 8, q_dropout: float = 0.0, **kw) -> None:
        super().__init__(*args, **kw)
        n_pts, hidden = self.out.out_channels, self.out.in_channels
        self.q_dim = q_dim
        self.register_buffer("arc_pe", _sin_pe(n_pts, q_dim), persistent=False)
        self.q_embed = nn.Parameter(torch.zeros(n_pts, q_dim))
        self.layers = nn.ModuleList(
            [_QueryLayer(q_dim, q_heads, q_points, dropout=q_dropout,
                         update_ref=(i < q_layers - 1))
             for i in range(q_layers)]
        )
        # ReZero gate (Bachlechner et al. 2021). It buys step-0 equivalence with
        # _IntegralHead without freezing the decoder: dL/dgate = <dL/dw, kernel_proj(q)>
        # is non-zero from the first backward, so the gate leaves zero on step 1 and
        # everything upstream receives gradient from step 2.
        #
        # Zero-initialising `kernel_proj` instead would ALSO give step-0 equivalence, and
        # would also recover in one step -- dL/d(kernel_proj.weight) = dL/dw (x) q is
        # non-zero even when the weight is zero (verified both ways). The earlier claim
        # here, that a zero projection would never train, was wrong. The gate is
        # preferred because one well-conditioned scalar bootstraps more predictably than
        # a 192x128 matrix that has to lift itself off zero.
        # ONE value projection for every layer: the feature map does not change between
        # them, and a per-layer copy costs (B, q_dim, Hp, Wp) of activations each -- ~0.45
        # GB per layer at batch 64 on a 320 crop, which is real on a 24 GB 4090.
        self.q_heads = q_heads
        self.value = nn.Conv2d(hidden, q_dim, kernel_size=1)
        self.kernel_proj = nn.Linear(q_dim, hidden)
        nn.init.normal_(self.kernel_proj.weight, std=0.02)
        nn.init.zeros_(self.kernel_proj.bias)
        self.gate = nn.Parameter(torch.zeros(1))

        # Reference points: where the parent's location prior puts point k, expressed in
        # grid_sample's [-1, 1]. Use the align_corners=FALSE mapping, because that is what
        # `forward` samples with -- normalising by (max - min) over CELL CENTRES is the
        # align_corners=True convention and lands every query up to 0.42 cells (1.7 crop
        # px) from its own prior's peak, with the error growing toward the endpoints.
        # `_PatchRefiner` already uses this convention (ctrl * 2 - 1 over the crop).
        hp, wp = self.grid.shape[-2:]
        h_, w_ = hp - 2 * self.pad_y, wp - 2 * self.pad_x     # the unpadded stride-4 grid
        x0 = torch.linspace(0.0, 1.0, n_pts)
        rx = (x0 * w_ + self.pad_x) / wp * 2.0 - 1.0
        ry = torch.full_like(rx, float((0.5 * h_ + self.pad_y) / hp * 2.0 - 1.0))
        self.register_buffer("ref0", torch.stack([rx, ry], -1), persistent=False)
        self.register_buffer(
            "span", torch.tensor([2.0 / wp, 2.0 / hp]), persistent=False
        )

    def forward(self, trunk: Tensor, c4: Tensor) -> tuple[Tensor, Tensor]:
        b = trunk.shape[0]
        ctx = F.interpolate(
            self.ctx(c4), size=trunk.shape[-2:], mode="bilinear", align_corners=False
        )
        f = F.pad(
            torch.cat([trunk, ctx], dim=1),
            (self.pad_x, self.pad_x, self.pad_y, self.pad_y),
            mode="replicate",
        )
        coords = self.grid.to(f.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        feat = self.conv(torch.cat([f, coords], dim=1))            # (B, hidden, Hp, Wp)

        q = (self.q_embed + self.arc_pe.to(self.q_embed.dtype)).unsqueeze(0).expand(b, -1, -1)
        q = q.to(feat.dtype)
        ref = self.ref0.unsqueeze(0).expand(b, -1, -1).to(feat.dtype)
        span = self.span.to(feat.dtype)
        v = self.value(feat)
        v = v.view(b, self.q_heads, self.q_dim // self.q_heads, *v.shape[-2:])
        for layer in self.layers:
            q, ref = layer(q, v, ref, span)

        w = (self.out.weight.view(1, self.out.out_channels, -1)
             + self.gate.to(feat.dtype) * self.kernel_proj(q))
        logits = torch.einsum("bkc,bchw->bkhw", w, feat) + self.out.bias.view(1, -1, 1, 1)
        if self.prior is not None:
            logits = logits.float() + self.prior.unsqueeze(0)
        return self._decode(logits), logits, self._head(feat)


class _PointRefiner(nn.Module):
    """LEGACY single-point refinement step, kept only so pre-``refine_kind`` checkpoints
    load (``from_config`` selects it when the key is absent). New configs use
    :class:`_PatchRefiner`; see there for why this one does not work.

    One refinement pass: sample features along the current curve, regress residuals.

    The pattern is CLRNet's (Zheng et al., CVPR 2022), whose ablation makes iterative
    refinement its single largest gain — +1.94 mF1 on CULane, about double what its
    Line-IoU loss and attention module contribute together. A curve predicted once from
    pooled features can only be as precise as the pooling; sampling the feature map at
    the points you just predicted puts local evidence back under each one.

    Two details are load-bearing:

    * The residual is produced in LOGIT space and added before the output activation, so
      a refined point cannot leave the representable range (design doc §3.2) however
      large the correction. The final conv is zero-initialized, so refinement starts as
      the identity and the coarse head trains normally from step 0.
    * The convolutions run ALONG the point index (1-D, kernel 3), not per-point. A point
      whose own image evidence is occluded is then still corrected by its neighbours,
      which is the case the amodal label exists for. BezierLaneNet and CLRNet both do
      this; independent per-point MLPs produce jagged residuals.
    """

    def __init__(self, in_ch: int, hidden: int) -> None:
        super().__init__()
        # +2: each point's own coordinates. The sampled feature says what is HERE, not
        # where here is, and the residual depends on both.
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch + 2, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.out = nn.Conv1d(hidden, 2, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat: Tensor, ctrl: Tensor) -> Tensor:
        """(B, C, H, W) features + (B, K, 2) normalized coords -> (B, K, out_ch), fp32."""
        # grid_sample wants (x, y) in [-1, 1]; ctrl is (x, y) in normalized crop coords.
        # padding_mode="border" is what makes an out-of-crop tip usable: it reads the
        # nearest edge feature instead of zeros, so the extended range (-0.1, 1.1) still
        # gets evidence rather than a dead input.
        grid = (ctrl * 2.0 - 1.0).unsqueeze(1).to(feat.dtype)  # (B, 1, K, 2)
        sampled = F.grid_sample(
            feat, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(2)  # (B, C, K)
        # fp32 from here. The residual's whole job is corrections finer than the coarse
        # head's error, and bf16's ulp on a normalized coordinate near 1.0 is 0.0039 --
        # 1.5 crop px, coarser than the correction itself. These convs run over 33
        # points, so fp32 costs nothing. grid_sample stays in the feature dtype: it only
        # decides WHERE to read a smooth stride-4 map, where sub-cell error is harmless.
        with torch.autocast(device_type=feat.device.type, enabled=False):
            h = torch.cat([sampled.float(), ctrl.float().transpose(1, 2)], dim=1)
            return self.out(self.conv(h)).transpose(1, 2)  # (B, K, 2), fp32


def _local_tangents(ctrl: Tensor) -> Tensor:
    """Unit tangent per point from central differences (one-sided at the ends) -> (B, K, 2)."""
    c = ctrl
    if c.shape[1] < 2:
        return torch.zeros_like(c)
    t = torch.cat([c[:, 1:2] - c[:, 0:1], c[:, 2:] - c[:, :-2], c[:, -1:] - c[:, -2:-1]], dim=1)
    return t / (t.norm(dim=-1, keepdim=True) + 1e-6)


class _PatchRefiner(nn.Module):
    """One refinement step that SEES a neighbourhood of each through-point.

    Why the point refiner failed: run v4's ``d_refine`` (coarse minus refined L_pts)
    peaked at 0.017 during warmup and sat at 0.0008 for 70 epochs. A single bilinear
    sample at the estimate says whether there is a ridge *here*; it cannot say which
    way the ridge lies once the estimate is more than a feature cell off, so the
    residual has no direction to regress and is trained back to zero. This step
    samples a ``patch x patch`` grid of the trunk around each point, ``spacing``
    heatmap cells apart, so the input contains the ridge AND its offset -- the local
    view CenterNet-style offset heads and RAFT's correlation lookup regress from.

    Coarse to fine: the steps run with a decreasing ``spacing`` (default 2, 1, 0.5
    cells = ±16, ±8, ±4 crop px reach for a 5-patch at stride 4), so a badly placed
    point is caught by the first step and the last step works at sub-cell precision.

    Per point the input is the flattened patch (``feat_ch * patch^2``), the point's
    own coordinates and its local unit tangent; a linear projection to ``hidden``, two
    1-D convs ALONG the point index (kernel 3, GroupNorm) so an occluded point is still
    corrected by its neighbours, and a zero-initialized 1x1 conv to the 2-D residual,
    which the caller adds in LOGIT space so the extended range still bounds the result.

    The estimate this step receives is DETACHED (by the caller) both for sampling and
    for the residual sum. Each stage is then trained by its own loss term to improve on
    what it was handed and cannot instead push the earlier stage around -- RAFT and
    CLRNet both cut the graph between iterations for this reason, and in v4 the
    un-detached residual path handed the coarse head 1.4x the refiner's gradient, which
    is the other half of why the refiner learned nothing. Consequently
    ``loss.w_coarse`` and ``loss.w_refine`` are the ONLY supervision the earlier stages
    get, and they default to 1.0.
    """

    def __init__(
        self,
        feat_ch: int,
        hidden: int,
        patch: int,
        spacing_cells: float,
        cell_wh: tuple[float, float],
        out_ch: int = 2,
        extra_in: int = 0,
    ) -> None:
        """``out_ch`` 2 is the zero-initialized coordinate residual; any other width is
        a plain per-point readout (default init) sharing the same neighbourhood net.
        ``extra_in`` per-sample scalars (e.g. the clip's frame interval) are appended to
        every point's input."""
        super().__init__()
        self.extra_in = int(extra_in)
        if patch < 1 or patch % 2 == 0:
            raise ValueError(f"refine_patch must be a positive odd number, got {patch}")
        if spacing_cells <= 0.0:
            raise ValueError(f"refine_spacing entries must be > 0, got {spacing_cells}")
        if hidden % 8 != 0:
            raise ValueError(f"refine_ch must be a multiple of 8 (GroupNorm), got {hidden}")
        self.patch = patch
        self.spacing_cells = float(spacing_cells)
        o = torch.arange(patch, dtype=torch.float32) - (patch - 1) / 2.0
        oy, ox = torch.meshgrid(o, o, indexing="ij")
        offsets = torch.stack([ox, oy], dim=-1).reshape(-1, 2)  # (P^2, 2) in cells
        offsets = offsets * self.spacing_cells * torch.tensor(cell_wh, dtype=torch.float32)
        self.register_buffer("offsets", offsets, persistent=False)  # normalized units

        self.proj = nn.Linear(feat_ch * patch * patch + 4 + self.extra_in, hidden)
        self.conv = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.out = nn.Conv1d(hidden, out_ch, kernel_size=1)
        if out_ch == 2:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def sample_patches(self, feat: Tensor, ctrl: Tensor) -> Tensor:
        """(B, C, H, W) + (B, K, 2) normalized -> (B, K, C * P^2) fp32 patch features."""
        b, k, _ = ctrl.shape
        pts = ctrl.float().unsqueeze(2) + self.offsets.view(1, 1, -1, 2)  # (B, K, P^2, 2)
        grid = (pts * 2.0 - 1.0).to(feat.dtype)
        sampled = F.grid_sample(
            feat, grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # (B, C, K, P^2)
        return sampled.float().permute(0, 2, 1, 3).reshape(b, k, -1)

    def forward(self, feat: Tensor, ctrl: Tensor, extra: Tensor | None = None) -> Tensor:
        """(B, C, H, W) features + (B, K, 2) normalized coords [+ (B, extra_in) scalars]
        -> (B, K, out_ch), fp32 (the coordinate residual in logit space for out_ch 2)."""
        patches = self.sample_patches(feat, ctrl)
        with torch.autocast(device_type=feat.device.type, enabled=False):
            c = ctrl.float()
            parts = [patches, c, _local_tangents(c)]
            if self.extra_in:
                e = torch.zeros(c.shape[0], self.extra_in, device=c.device) if extra is None else extra.float()
                parts.append(e.view(c.shape[0], 1, self.extra_in).expand(-1, c.shape[1], -1))
            h = torch.cat(parts, dim=-1)  # (B, K, in_dim)
            h = self.proj(h).transpose(1, 2)  # (B, hidden, K)
            return self.out(self.conv(h)).transpose(1, 2)  # (B, K, 2), fp32


def reinit_stack_stem(conv: nn.Conv2d, in_frames: int, prev_channel: bool = False) -> None:
    """Make a timm-adapted RGB stem start EXACTLY where the single-frame model starts.

    timm's ``adapt_input_conv`` tiles the pretrained RGB filters over ``in_chans`` and
    rescales them, so with planes ``[t-T .. t+T, hint]`` the pretrained grey filter
    would see a temporal AVERAGE of the outer planes, the labelled centre frame only
    through the blue filter at half amplitude, and the hint summed into the same
    channel -- a 20-30 px smear of a 1-3 px line, at initialisation. The single-frame
    model's input is ``[grey, grey, hint]``, i.e. response ``(W_R + W_G) * grey +
    W_B * hint``. This puts that on the centre plane and the hint, and a small
    fraction of the grey filter on the outer planes, so the stack model's initial
    output equals the single-frame model's and the time heads' gradient grows the
    outer planes from there. In place; assumes ``conv.weight`` is timm's tiling.

    ``prev_channel`` (model.prev_channel) appends one more plane, the previous curve, whose
    filter starts at ZERO: the network begins exactly as the one without it and grows the
    channel from its own gradient (dL/dw is input x upstream, non-zero wherever a curve is
    drawn), the same reasoning as the query head's zero gate. An int is the number of
    history planes (model.prev_lags); every one of them starts at zero.
    """
    w = conv.weight.data
    base = in_frames + 1 if in_frames > 1 else 3
    n = base + int(prev_channel)
    if w.shape[1] != n:
        raise ValueError(f"stem has {w.shape[1]} input channels, expected {n}")
    rgb = w[:, :3].clone() * (n / 3.0)     # undo timm's 3/in_chans rescale
    grey = rgb[:, 0] + rgb[:, 1]
    new = torch.zeros_like(w)              # the previous-curve plane (last) stays zero
    if in_frames == 1:
        new[:, :3] = rgb
    else:
        new[:, in_frames // 2] = grey
        new[:, base - 1] = rgb[:, 2]
        for k in range(in_frames):
            if k != in_frames // 2:
                new[:, k] = 0.05 * grey
    conv.weight.data.copy_(new)


class _Stride2Trunk(nn.Module):
    """Ridge trunk at stride 2 from the stride-4 and stride-8 backbone stages.

    Why: run v7_body's per-point evaluation (data/inspect/v7_body) put the visible-point
    error at 4.3 crop px at 100x, where the crop is at native resolution -- one stride-4
    cell. A readout cannot resolve below its own cell, so the trunk the integral head
    and the refiner read from moves to stride 2. The stride-8 stage still carries the
    context (its path is the v7 trunk unchanged up to stride 4); the stride-4 stage adds
    the fine detail a 1-3 px flagellum needs; one more transposed conv takes the fused
    map to stride 2 with ``out_ch`` channels, so everything downstream (heatmap 1x1,
    integral head, refiner projection) sees the same channel count as before.
    """

    def __init__(self, c2_ch: int, c3_ch: int, out_ch: int = 64) -> None:
        super().__init__()
        self.up8to4 = nn.Sequential(
            nn.Conv2d(c3_ch, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, out_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.lateral = nn.Sequential(
            nn.Conv2d(c2_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats: tuple[Tensor, Tensor]) -> Tensor:
        c2, c3 = feats
        x = self.up8to4(c3)
        if x.shape[-2:] != c2.shape[-2:]:
            x = F.interpolate(x, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, self.lateral(c2)], dim=1))


class _PresenceHead(nn.Module):
    """Per-crop flagellum PRESENCE logit (model.presence_head, 2026-10-23).

    Why: the curve heads always draw a curve. In production the tracker hands the model a
    crop of every tracked object, and on the 92-movie 40x set ~7% of cell-frames are
    objects without a flagellum (rounded or dividing cells, debris), where the model draws
    a 3-7 um junk curve. This head says whether there is a flagellum to draw at all, so the
    pipeline can drop such tracks (trained with synthetic negatives, centerline/negatives.py).

    Input: global average AND max pools of C4 (the object's overall look: a rounded body)
    and of the ridge trunk (a thin line anywhere in the crop survives a max pool, where an
    average over ~6400 cells would dilute it). A two-layer MLP to one logit. The last layer
    is zero-initialized, so the head starts at p = 0.5 for every crop and its gradient into
    the shared trunk starts at zero: switching it on does not move the curve heads at step 0.
    """

    def __init__(self, c4_ch: int, trunk_ch: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * c4_ch + 2 * trunk_ch, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, c4: Tensor, trunk: Tensor) -> Tensor:
        """(B, C4, h, w) + (B, C, H, W) -> (B,) fp32 logit."""
        with torch.autocast(device_type=c4.device.type, enabled=False):
            f = torch.cat([
                c4.float().mean(dim=(2, 3)), c4.float().amax(dim=(2, 3)),
                trunk.float().mean(dim=(2, 3)), trunk.float().amax(dim=(2, 3)),
            ], dim=1)
            return self.mlp(f)[:, 0]


class CenterlineNet(nn.Module):
    """ConvNeXt-tiny backbone with a spline-regression head and a heatmap head.

    forward(crop, prev_ctrl, prev_valid) -> dict with keys
    ``ctrl`` (B, n_ctrl, 2), ``vis_logits`` (B, 2), ``aux`` (B, n_aux_pts, 2),
    ``hm_logits`` (B, 1, 32, 96); with ``presence_head`` also ``presence_logit`` (B,);
    with ``head_point`` also ``head`` (B, 2) and ``head_logits`` (B, 1, Hp, Wp).

    ``ctrl`` are through-points at uniform ARC LENGTH on a Catmull-Rom spline. The
    default of 33 is not arbitrary: Phase-0 measured the design's original 4 as able
    to express only 29% of real cells within budget (phase0_report.md).

    ``reg_source`` selects what the regression MLP sees of C4:

    ``"spatial"`` (default)
        a 1x1 projection to ``reg_proj_ch`` channels, kept on its (H/32, W/32) grid
        and flattened. Coordinate regression needs to know WHERE things are.
    ``"gap"``
        design doc SS5's global average pool. Kept only so the two can be A/B'd. GAP
        discards the spatial layout entirely, which is survivable for the doc's four
        control points and is not for 33 of them: run 2313014 plateaued at
        val/perp_mean_um 0.35 against a 0.15 budget, missing it even on the
        lowest-occlusion (0.199) and lowest-curvature (0.157) slices, while the
        spatial heatmap branch localized the same ridge cleanly.
    ``"integral"``
        per-point heatmaps on the stride-4 trunk, decoded by soft-argmax
        (:class:`_IntegralHead`). The MLP then carries only ``vis_logits`` and ``aux``,
        from GAP(C4) ++ prev. Extra outputs: ``pt_logits`` (B, n_ctrl, Hp, Wp) and
        ``pt_grid`` (2, Hp, Wp) for the map regularizer in ``losses.compute``. The
        refinement steps apply unchanged on top of it.
    """

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        out_indices: tuple[int, int] = (1, 3),
        n_ctrl: int = 33,
        n_aux_pts: int = 32,
        dropout: float = 0.1,
        reg_source: str = "spatial",
        reg_proj_ch: int = 128,
        crop_hw: tuple[int, int] = (128, 384),
        refine_steps: int = 1,
        refine_ch: int = 128,
        refine_kind: str = "patch",
        refine_feat_ch: int = 32,
        refine_patch: int = 5,
        refine_spacing: tuple[float, ...] = (2.0, 1.0, 0.5),
        integral_ch: int = 128,
        integral_ctx_ch: int = 64,
        integral_prior_sigma: float = 4.0,
        integral_decode: str = "global",
        integral_decode_radius: float = 5.0,
        integral_head: str = "conv",
        query_dim: int = 192,
        query_layers: int = 3,
        query_heads: int = 6,
        query_points: int = 8,
        query_dropout: float = 0.0,
        heatmap_stride: int = 4,
        extended_range: float = 0.1,
        vis_head: bool = False,
        in_frames: int = 1,
        prev_channel: bool = False,
        prev_planes: int = 1,
        time_heads: bool = True,
        time_spacing: float = 4.0,
        presence_head: bool = False,
        head_point: bool = False,
        head_prior_xy: tuple[float, float] = (0.02, 0.5),
        temporal: dict | None = None,
    ) -> None:
        super().__init__()
        # model.temporal (v24, temporal_model_design.md): the backbone becomes
        # temporal.TemporalBackbone (13 per-plane crops, shared ConvNeXt, space-time attention);
        # it returns the centre plane's (c3, c4), so every head below is unchanged. None = v22.
        self.temporal = None if not temporal else dict(temporal)
        if head_point and reg_source != "integral":
            raise ValueError("model.head_point needs model.reg_source: integral (it is one more "
                             "point map of the integral head)")
        if reg_source not in ("spatial", "gap", "integral"):
            raise ValueError(
                f"reg_source must be 'spatial', 'gap' or 'integral', got {reg_source!r}"
            )
        if refine_steps < 0:
            raise ValueError(f"refine_steps must be >= 0, got {refine_steps}")
        if refine_kind not in ("patch", "point"):
            raise ValueError(f"refine_kind must be 'patch' or 'point', got {refine_kind!r}")
        self.n_ctrl = n_ctrl
        self.n_aux_pts = n_aux_pts
        self.reg_source = reg_source
        self.refine_steps = refine_steps
        self.refine_kind = refine_kind
        if heatmap_stride not in (2, 4):
            raise ValueError(
                f"heatmap_stride must be 2 or 4, got {heatmap_stride}: the ridge trunk has "
                "upsampling stages for exactly those two"
            )
        self.heatmap_stride = int(heatmap_stride)

        # Stride 2 needs the stride-4 backbone stage as well (index 0 for ConvNeXt);
        # it is added in front of the configured indices so ``out_indices: [1, 3]``
        # keeps meaning "context stage, global stage" in both readouts.
        idx = tuple(out_indices)
        if self.heatmap_stride == 2 and 0 not in idx:
            idx = (0, *idx)
        # Frame stack (DeepTangle-style): in_frames grey planes of the same crop window
        # cut from consecutive frames, plus the hint channel. timm re-shapes the
        # pretrained RGB stem for in_chans != 3 (weights tiled and rescaled).
        if in_frames < 1 or (in_frames > 1 and in_frames % 2 == 0):
            raise ValueError(f"in_frames must be 1 or an odd number >= 3, got {in_frames}")
        self.in_frames = int(in_frames)
        # model.prev_channel: one more input plane, the previous frame's curve drawn as an
        # arc-position ramp (crop_transform.draw_prev_curve). This is how a previous-curve
        # input reaches the CURVE: ``prev_ctrl`` below only feeds the regression MLP, and
        # under reg_source=integral that MLP's output is vis_logits + aux points, so every
        # integral run since v5 has had a dead previous-curve input.
        self.prev_channel = bool(prev_channel)
        # model.prev_lags: one history plane per lag (default one)
        self.n_prev_planes = int(prev_planes) if self.prev_channel else 0
        if self.prev_channel and self.n_prev_planes < 1:
            raise ValueError(f"prev_planes must be >= 1 with prev_channel, got {prev_planes}")
        self.in_chans = (3 if in_frames == 1 else in_frames + 1) + self.n_prev_planes
        if self.temporal is not None:
            if self.prev_channel:
                raise ValueError("model.temporal replaces the history planes: set model.prev_channel false")
            if self.heatmap_stride != 4:
                raise ValueError("model.temporal returns (c3, c4) only: crop.heatmap_stride must be 4")
            t = self.temporal
            mem = t.get("memory")
            if mem:
                # ctx_memory_design.md rev 2 (2026-11-19): fine image memory + history curves read by the
                # centre's stage 2 (memory.MemoryBackbone), in place of the 5x5-token context path
                from .memory import MemoryBackbone
                self.backbone = MemoryBackbone(
                    backbone=backbone, pretrained=pretrained, out_indices=idx,
                    offsets=tuple(int(v) for v in t["offsets"]),
                    centre_frames=tuple(int(v) for v in t.get("centre_frames", (-1, 0, 1))),
                    lags=tuple(int(v) for v in mem.get("lags", (2, 3, 4, 8, 16, 32))),
                    d=int(mem.get("d", 256)), heads=int(mem.get("heads", 8)),
                    cross_layers=int(mem.get("cross_layers", 2)), fuser_blocks=int(mem.get("fuser_blocks", 3)),
                    fuser_mlp=int(mem.get("fuser_mlp", 4)), chunk=int(mem.get("chunk", 64)),
                    aux=bool(mem.get("aux", True)), kernel=str(mem.get("kernel", "efficient")),
                    crop_hw=crop_hw)
            else:
                from .temporal import TemporalBackbone
                self.backbone = TemporalBackbone(
                    backbone=backbone, pretrained=pretrained, out_indices=idx,
                    offsets=tuple(int(v) for v in t["offsets"]),
                    centre_frames=tuple(int(v) for v in t.get("centre_frames", (-1, 0, 1))),
                    ctx_px=int(t.get("ctx_px", 160)), ctx_grad=int(t.get("ctx_grad", 1)),
                    d=int(t.get("d", 384)), layers=int(t.get("layers", 4)), heads=int(t.get("heads", 6)),
                    cross_layers=int(t.get("cross_layers", 2)), cross_heads=int(t.get("cross_heads", 6)),
                    plane_points=int(t.get("plane_points", 33)), plane_layers=int(t.get("plane_layers", 2)),
                    crop_hw=crop_hw)
            self.in_chans = len(self.backbone.centre_frames) + 1
        else:
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, features_only=True, out_indices=idx,
                in_chans=self.in_chans,
            )
        if self.temporal is None and (self.in_frames > 1 or self.prev_channel) and pretrained:
            stem = next(
                m for m in self.backbone.modules()
                if isinstance(m, nn.Conv2d) and m.in_channels == self.in_chans
            )
            reinit_stack_stem(stem, self.in_frames, self.n_prev_planes)
        chans = self.backbone.feature_info.channels()  # (192, 768) for (1, 3)
        c3_ch, c4_ch = chans[-2], chans[-1]

        if self.heatmap_stride == 2:
            # Ridge trunk at stride 2 (see _Stride2Trunk), then the 1x1 to logits. The
            # Sequential keeps ``hm_head[:-1]`` = trunk / ``hm_head[-1]`` = readout.
            self.hm_head = nn.Sequential(
                _Stride2Trunk(chans[0], c3_ch, 64),
                nn.Conv2d(64, 1, kernel_size=1),
            )
        else:
            # Heatmap head: C3 (stride 8) -> stride-4 logits (B, 1, 32, 96).
            self.hm_head = nn.Sequential(
                nn.Conv2d(c3_ch, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, kernel_size=1),
            )

        # Regression head: pooled(C4) ++ flat(prev_ctrl) ++ prev_valid -> MLP.
        if reg_source == "spatial":
            red = int(self.backbone.feature_info.reduction()[-1])  # 32 at out_index 3
            gh, gw = crop_hw[0] // red, crop_hw[1] // red  # (4, 12) for 128x384
            self.reg_proj = nn.Sequential(
                nn.Conv2d(c4_ch, reg_proj_ch, kernel_size=1),
                nn.BatchNorm2d(reg_proj_ch),
                nn.GELU(),
            )
            pooled_dim = reg_proj_ch * gh * gw  # 128 * 4 * 12 = 6144
        else:
            self.reg_proj = None
            pooled_dim = c4_ch

        # Integral mode takes ctrl off the map head below; the MLP then emits only
        # vis + aux (from GAP(C4) ++ prev), so its output loses the 2*n_ctrl block.
        hm_trunk_ch = self.hm_head[-1].in_channels
        if integral_head not in ("conv", "query"):
            raise ValueError(
                f"model.integral_head must be 'conv' or 'query', got {integral_head!r}"
            )
        self.integral: _IntegralHead | None = None
        if reg_source == "integral":
            # "query" is a strict generalisation: it subclasses _IntegralHead and adds a
            # zero-initialised, query-conditioned correction to the same 1x1 kernel, so
            # an untrained query head reproduces the conv head exactly. See
            # _QueryPointHead for why the coupling is needed.
            cls = _QueryPointHead if integral_head == "query" else _IntegralHead
            extra = (
                {"q_dim": query_dim, "q_layers": query_layers, "q_heads": query_heads,
                 "q_points": query_points, "q_dropout": query_dropout}
                if integral_head == "query" else {}
            )
            # Build the head inside a forked RNG so it consumes no draws from the outer
            # stream. Without this, constructing _QueryPointHead shifts every module
            # created after it, and the conv/query A/B arms differ in 47 of 312 shared
            # tensors at the same seed -- init noise, but a confound in a single-seed
            # comparison whose whole claim is "differs in the head alone".
            with torch.random.fork_rng(devices=[], enabled=True):
                torch.manual_seed(0x0CEA_11EE)
                self.integral = cls(
                    **extra,
                    trunk_ch=hm_trunk_ch,
                    c4_ch=c4_ch,
                    n_pts=n_ctrl,
                    hidden=integral_ch,
                    ctx_ch=integral_ctx_ch,
                    hm_hw=(crop_hw[0] // heatmap_stride, crop_hw[1] // heatmap_stride),
                    extended=extended_range,
                    prior_sigma=integral_prior_sigma,
                    decode=integral_decode,
                    decode_radius=integral_decode_radius,
                    head_point=head_point,
                    head_prior_xy=tuple(head_prior_xy),
                )
        mlp_ctrl = 0 if self.integral is not None else n_ctrl

        in_dim = pooled_dim + 2 * n_ctrl + 1  # 6144 + 66 + 1 = 6211
        self.out_dim = 2 * mlp_ctrl + 2 + 2 * n_aux_pts  # 66 + 2 + 64 = 132
        self.reg_mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            # Standardizes reg_head's input, so the small-init bias below lands the
            # initial curve on the horizontal line whatever the pooled feature scale
            # is. Without it that init depends on backbone activation magnitudes,
            # which differ between the two reg_source variants.
            nn.LayerNorm(256),
        )
        self.reg_head = nn.Linear(256, self.out_dim)

        cell_wh = (heatmap_stride / crop_hw[1], heatmap_stride / crop_hw[0])
        # Refinement reads the heatmap head's TRUNK (64 ch at stride 4), not a feature
        # map of its own. That map is already supervised by L_hm to light up on the
        # centerline, so it is the most centerline-aware and finest-grained thing in the
        # network -- and coupling it to the regression branch is the mechanism
        # BezierLaneNet credits for its auxiliary segmentation branch working at all
        # ("the localization of the segmentation task may provide a more
        # spatially-accurate feature map"). Until now the heatmap branch localized well
        # and fed nothing. Separate weights per step, as in CLRNet; sharing them across
        # steps is what makes iterated refinement drift.
        self.refine_proj: nn.Module | None = None
        if refine_kind == "patch":
            # One cheap projection of the trunk, shared by every step: the patch is
            # feat_ch * patch^2 wide per point, and 64 * 25 would be most of the head.
            self.refine_proj = nn.Sequential(
                nn.Conv2d(hm_trunk_ch, refine_feat_ch, kernel_size=1),
                nn.BatchNorm2d(refine_feat_ch),
                nn.GELU(),
            )
            spacing = [float(s) for s in refine_spacing] or [1.0]
            self.refiners = nn.ModuleList(
                _PatchRefiner(
                    refine_feat_ch, refine_ch, refine_patch,
                    spacing[min(i, len(spacing) - 1)], cell_wh,
                )
                for i in range(refine_steps)
            )
        else:
            self.refiners = nn.ModuleList(
                _PointRefiner(hm_trunk_ch, refine_ch) for _ in range(refine_steps)
            )

        # Per-through-point visibility logit (model.vis_head): the tracker's trust
        # signal -- which points the model saw, which it extrapolated. The same
        # neighbourhood net as a refinement step (patch of the projected trunk at
        # 1-cell spacing around the FINAL curve, 1-D convs along the point index so a
        # hidden run is read as a run), with a 1-channel readout; forward() samples it
        # at the DETACHED curve so visibility never pushes geometry.
        self.vis_pts_head: _PatchRefiner | None = None
        if vis_head:
            if self.refine_proj is None:
                raise ValueError("model.vis_head needs model.refine_kind 'patch' (its trunk projection)")
            self.vis_pts_head = _PatchRefiner(
                refine_feat_ch, refine_ch, refine_patch, 1.0, cell_wh, out_ch=1
            )

        # Time heads (frame stack only): the centreline at the clip's first and last
        # frame as a residual on the centre curve, read from the same neighbourhood net
        # as a refinement step. Zero-init: the prior is "no motion". They are what makes
        # the features encode motion rather than a single pose (DeepTangle's auxiliary
        # temporal predictions), and the t+T curve is a tracker's seed for the next
        # detection. The centre curve is detached: motion supervision shapes the
        # trunk, not the centre estimate directly.
        # Their own projection of the trunk (the refiners' one is trained to be a
        # sharp local ridge; a +-T motion field would fight it), a wide window
        # (time_spacing cells: 4 -> +-32 crop px for a 5-patch at stride 4, against
        # 12-16 px of motion over T=2 at 100-200 fps) and the frame interval dt as an
        # input, since the displacement magnitude scales with it.
        self.time_heads: nn.ModuleList | None = None
        self.time_proj: nn.Module | None = None
        if in_frames > 1 and time_heads:
            if self.refine_proj is None:
                raise ValueError("model.time_heads needs model.refine_kind 'patch' (its trunk projection)")
            self.time_proj = nn.Sequential(
                nn.Conv2d(hm_trunk_ch, refine_feat_ch, kernel_size=1),
                nn.BatchNorm2d(refine_feat_ch),
                nn.GELU(),
            )
            self.time_heads = nn.ModuleList(
                _PatchRefiner(refine_feat_ch, refine_ch, refine_patch, float(time_spacing), cell_wh, extra_in=1)
                for _ in range(2)
            )

        # model.presence_head: per-crop "is there a flagellum" logit (see _PresenceHead).
        # Built in a forked RNG (as the integral head) so switching it on leaves every
        # other module's initialization exactly as it is with it off.
        self.presence_head: _PresenceHead | None = None
        if presence_head:
            with torch.random.fork_rng(devices=[], enabled=True):
                torch.manual_seed(0x0F1A_6E11)
                self.presence_head = _PresenceHead(c4_ch, hm_trunk_ch, dropout=dropout)

        self._init_heads()

    def _init_heads(self) -> None:
        """Small final-layer weights + bias for an initial horizontal centerline.

        The weight std is derived, not a constant: reg_head's input is LayerNorm'd, so
        its output std is ``w_std * sqrt(fan_in)``, and the activation's slope at the
        bias below is ``_SPAN * sigmoid'(0) = 0.3``. Solving for a ``_INIT_COORD_STD``
        initial deviation makes the init behave identically for every ``reg_source``
        and ``n_ctrl``. A fixed 0.01 was tuned for the 777-wide GAP head and puts the
        6211-wide spatial head ~0.05 off the line, well past "roughly horizontal".
        """
        fan_in = self.reg_head.in_features
        w_std = _INIT_COORD_STD / (_SPAN * 0.25) / math.sqrt(fan_in)
        nn.init.normal_(self.reg_head.weight, std=w_std)

        half = torch.full((1,), 0.5)
        ctrl_x = torch.linspace(0.0, 1.0, self.n_ctrl)
        aux_x = torch.linspace(0.0, 1.0, self.n_aux_pts)
        ctrl_t = torch.stack([ctrl_x, half.expand_as(ctrl_x)], dim=1).reshape(-1)
        aux_t = torch.stack([aux_x, half.expand_as(aux_x)], dim=1).reshape(-1)
        parts = [] if self.integral is not None else [_inv_act(ctrl_t)]
        parts += [torch.zeros(2), _inv_act(aux_t)]  # vis bias = 0
        with torch.no_grad():
            self.reg_head.bias.copy_(torch.cat(parts))

        # Deviation-by-choice: heatmap logit bias -2.0 => low initial foreground
        # prob, stabilizes focal BCE early in training (not in design doc §5).
        nn.init.constant_(self.hm_head[-1].bias, -2.0)

    def forward(
        self, crop: Tensor, prev_ctrl: Tensor, prev_valid: Tensor, dt: Tensor | None = None,
        temporal: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """``dt``: (B,) clip frame interval in seconds (frame stack only; 0 = unknown).
        ``temporal``: model.temporal's per-plane inputs (temporal.TEMPORAL_KEYS)."""
        if self.temporal is not None:
            if temporal is None:
                raise ValueError("model.temporal needs the per-plane inputs (planes / plane_rel / plane_mask)")
            feats = self.backbone(crop, temporal, dt)
        else:
            feats = self.backbone(crop)
        c3, c4 = feats[-2], feats[-1]
        trunk_in: Tensor | tuple[Tensor, Tensor] = (feats[0], c3) if self.heatmap_stride == 2 else c3

        if prev_valid.dim() == 1:
            prev_valid = prev_valid.unsqueeze(-1)  # (B,) -> (B, 1)
        f = c4.mean(dim=(2, 3)) if self.reg_proj is None else self.reg_proj(c4).flatten(1)
        h = torch.cat([f, prev_ctrl.flatten(1), prev_valid], dim=1)  # (B, 6211)
        out = self.reg_head(self.reg_mlp(h))

        hm_feat = self.hm_head[:-1](trunk_in)  # (B, 64, H/s, W/s), stride 4 or 2
        hm_logits = self.hm_head[-1](hm_feat)  # (B, 1, 32, 96)

        result: dict[str, Tensor] = {"hm_logits": hm_logits}
        if self.integral is None:
            nc = 2 * self.n_ctrl
            ctrl_raw = out[:, :nc].view(-1, self.n_ctrl, 2)
            rest = out[:, nc:]
            ctrl = _act(ctrl_raw)
        else:
            ctrl, pt_logits, head = self.integral(hm_feat, c4)
            if head is not None:
                # model.head_point: the posterior pole, (B, 2) normalized crop coords, and its
                # map (for the map regularizer); never part of ctrl
                result["head"], result["head_logits"] = head
            # Back into logit space so the refiners below add their residual exactly
            # as they do for the MLP head, and the extended range still bounds the
            # result. The clamp only guards the outermost padded cell centres.
            ctrl_raw = _inv_act(
                ctrl.clamp(_LO + _INV_ACT_EPS, _LO + _SPAN - _INV_ACT_EPS)
            )
            rest = out
            result["pt_logits"] = pt_logits
            result["pt_grid"] = self.integral.grid
        result["vis_logits"] = rest[:, :2]
        result["aux"] = _act(rest[:, 2:]).view(-1, self.n_aux_pts, 2)

        # One projection of the trunk, shared by every refinement step and the
        # visibility head.
        rfeat = self.refine_proj(hm_feat) if self.refine_proj is not None else None
        if self.refiners:
            # Kept for deep supervision: without a loss term of its own the coarse head
            # is free to emit anything the refiner can repair, and the refiner then has
            # to learn absolute position rather than a correction.
            result["ctrl_coarse"] = ctrl
            steps: list[Tensor] = []
            if rfeat is not None:
                for refiner in self.refiners:
                    # Cut the graph between stages (see _PatchRefiner): this stage
                    # improves on what it was handed; the earlier stage answers to
                    # its own loss term.
                    ctrl_raw = ctrl_raw.detach() + refiner(rfeat, ctrl.detach())
                    ctrl = _act(ctrl_raw)
                    steps.append(ctrl)
            else:
                for refiner in self.refiners:
                    ctrl_raw = ctrl_raw + refiner(hm_feat, ctrl)
                    ctrl = _act(ctrl_raw)
                    steps.append(ctrl)
            if len(steps) > 1:
                # Intermediate stages, (B, S-1, K, 2), for their own loss terms
                # (losses.compute: L_pts_step<i>). The last stage is ``ctrl``.
                result["ctrl_steps"] = torch.stack(steps[:-1], dim=1)
        result["ctrl"] = ctrl
        if self.vis_pts_head is not None:
            result["vis_pts_logits"] = self.vis_pts_head(rfeat, ctrl.detach())[..., 0]
        if self.time_heads is not None:
            base, c_det = ctrl_raw.detach(), ctrl.detach()
            tfeat = self.time_proj(hm_feat)
            # dt in units of 10 ms so 100-200 fps reads as 0.5-1.0
            e = None if dt is None else (dt.float().view(-1, 1) * 100.0)
            result["ctrl_prev"] = _act(base + self.time_heads[0](tfeat, c_det, e))
            result["ctrl_next"] = _act(base + self.time_heads[1](tfeat, c_det, e))
        if self.presence_head is not None:
            result["presence_logit"] = self.presence_head(c4, hm_feat)
        if self.temporal is not None and "ctrl_planes" in self.backbone.aux_out:
            # model.temporal.plane_points: every plane's curve, (B, P, plane_points, 2) centre-crop coords
            result["ctrl_planes"] = self.backbone.aux_out["ctrl_planes"]
        if self.temporal is not None and "mem_corrupt_logit" in self.backbone.aux_out:
            # model.temporal.memory.aux: per memory token "the drawn curve is wrong here" (+ its target)
            for k in ("mem_corrupt_logit", "mem_corrupt_tgt", "mem_corrupt_w"):
                result[k] = self.backbone.aux_out[k]
        return result

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Backbone params (for the low-LR optimizer group). model.temporal: only the pretrained
        ConvNeXt and the centre stem -- the fusion / attention / plane head are new and take the
        heads' learning rate."""
        if self.temporal is not None:
            return itertools.chain(self.backbone.net.parameters(), self.backbone.centre_stem.parameters())
        return self.backbone.parameters()

    def head_parameters(self) -> Iterator[nn.Parameter]:
        """Head params — disjoint from :meth:`backbone_parameters`, union = all."""
        heads = (
            self.reg_proj, self.integral, self.reg_mlp, self.reg_head, self.hm_head,
            self.refine_proj, self.refiners, self.vis_pts_head, self.time_heads, self.time_proj,
            self.presence_head,
        )
        own = itertools.chain.from_iterable(m.parameters() for m in heads if m is not None)
        if self.temporal is not None:
            return itertools.chain(own, self.fusion_parameters())
        return own

    def fusion_parameters(self) -> Iterator[nn.Parameter]:
        """model.temporal: the NEW layers (token encoder, cross-attention, plane head) -- a subset of
        :meth:`head_parameters`, so optim.head_lr_mult can give the pretrained heads their own rate;
        empty without model.temporal."""
        if self.temporal is None:
            return iter(())
        conv = {id(p) for p in itertools.chain(self.backbone.net.parameters(), self.backbone.centre_stem.parameters())}
        return (p for p in self.backbone.parameters() if id(p) not in conv)

    @classmethod
    def from_config(cls, cfg_model: dict, cfg_crop: dict | None = None) -> CenterlineNet:
        """Build from a config ``model.*`` block (see configs/base.yaml).

        ``cfg_crop`` is the ``crop.*`` block: the spatial regression head has to size
        its flattened feature grid from the crop dimensions.

        A config with no ``reg_source`` key predates the flag, so it means ``"gap"`` —
        that is what those weights were trained with, and ``LitCenterline
        .load_from_checkpoint`` rebuilds the architecture from the cfg saved inside the
        checkpoint. Defaulting to the constructor's ``"spatial"`` here would make every
        pre-flag checkpoint fail to load on a shape mismatch. configs/base.yaml always
        writes the key, so no new run can pick up the old head by omission.
        """
        crop = cfg_crop or {}
        return cls(
            backbone=cfg_model.get("backbone", "convnext_tiny"),
            pretrained=cfg_model.get("pretrained", True),
            out_indices=tuple(cfg_model.get("out_indices", (1, 3))),
            n_ctrl=cfg_model.get("n_ctrl", 33),
            n_aux_pts=cfg_model.get("n_aux_pts", 32),
            dropout=cfg_model.get("dropout", 0.1),
            reg_source=cfg_model.get("reg_source", "gap"),
            reg_proj_ch=int(cfg_model.get("reg_proj_ch", 128)),
            crop_hw=(int(crop.get("height", 128)), int(crop.get("width", 384))),
            # Missing key means a pre-flag checkpoint, which had no refinement. Same
            # reasoning as reg_source above.
            refine_steps=int(cfg_model.get("refine_steps", 0)),
            refine_ch=int(cfg_model.get("refine_ch", 128)),
            # Missing key: a checkpoint from before the patch refiner, whose refiner
            # weights have the single-point shapes. configs/base.yaml writes "patch".
            refine_kind=str(cfg_model.get("refine_kind", "point")),
            refine_feat_ch=int(cfg_model.get("refine_feat_ch", 32)),
            refine_patch=int(cfg_model.get("refine_patch", 5)),
            refine_spacing=tuple(cfg_model.get("refine_spacing", (2.0, 1.0, 0.5))),
            integral_ch=int(cfg_model.get("integral_ch", 128)),
            integral_ctx_ch=int(cfg_model.get("integral_ctx_ch", 64)),
            integral_prior_sigma=float(cfg_model.get("integral_prior_sigma", 4.0)),
            # Missing key = every checkpoint up to v12: the unrestricted mean.
            integral_decode=str(cfg_model.get("integral_decode", "global")),
            integral_decode_radius=float(cfg_model.get("integral_decode_radius", 5.0)),
            # Missing key = every run up to v13, which had only the 1x1 conv readout.
            integral_head=str(cfg_model.get("integral_head", "conv")),
            query_dim=int(cfg_model.get("query_dim", 192)),
            query_layers=int(cfg_model.get("query_layers", 3)),
            query_heads=int(cfg_model.get("query_heads", 6)),
            query_points=int(cfg_model.get("query_points", 8)),
            query_dropout=float(cfg_model.get("query_dropout", 0.0)),
            # The integral head's grid is the heatmap grid plus the extended range, so
            # both come from the crop block the datamodule and generator read.
            heatmap_stride=int(crop.get("heatmap_stride", 4)),
            extended_range=float(crop.get("extended_range", 0.1)),
            # Missing key: a checkpoint from before the per-point visibility head.
            vis_head=bool(cfg_model.get("vis_head", False)),
            in_frames=int(cfg_model.get("in_frames", 1)),
            prev_channel=bool(cfg_model.get("prev_channel", False)),
            prev_planes=len(cfg_model.get("prev_lags") or [0]),
            time_heads=bool(cfg_model.get("time_heads", True)),
            time_spacing=float(cfg_model.get("time_spacing", 4.0)),
            # Missing key: every checkpoint before 2026-10-23 (no presence output).
            presence_head=bool(cfg_model.get("presence_head", False)),
            # Missing key: every checkpoint before data_v21 (no head point output).
            head_point=bool(cfg_model.get("head_point", False)),
            head_prior_xy=tuple(float(v) for v in (cfg_model.get("head_prior_xy") or (0.02, 0.5))),
            # v24 (temporal_model_design.md); absent = every checkpoint before it
            temporal=cfg_model.get("temporal"),
        )
