"""Pure-PyTorch gauge loading, validation, calibration, and nested codec tables for IsoIndex.

Kept free of ``cutlass`` imports so CPU-only configuration, CLI validation, and
unit tests run without requiring CUDA or CUTLASS DSL bindings.
"""

from __future__ import annotations

import hashlib
import math
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

COARSE_EDGE = 0.981599  # Exact 4-level N(0,1) Lloyd-Max threshold
D_IDX = 128
D_IDX_ROT = 64
D_IDX_NOPE = 64
GAUGE_FORMAT_VERSION = "isoindex_gauge_v1"
MOMENTS_FORMAT_VERSION = "isoindex_moments_v1"
GAUGE_SHAPES: dict[str, tuple[int, ...]] = {
    "mu_k_nope": (64,),
    "gq_rope": (64,),
    "gk_rope": (64,),
    "GQ_nope": (64, 64),
    "GK_nope": (64, 64),
    "rad128": (128,),
}
GAUGE_FIELDS: tuple[str, ...] = tuple(GAUGE_SHAPES)
MOMENT_SHAPES: dict[str, tuple[int, ...]] = {
    "mu_k_nope": (64,),
    "cov_k_nope": (64, 64),
    "k_pair": (32,),
    "cov_q_nope": (64, 64),
    "q_pair": (32,),
}
MOMENT_TENSOR_FIELDS: tuple[str, ...] = tuple(MOMENT_SHAPES)


def compute_nested_tables(
    lsb_bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute conditional Lloyd-Max centroids and thresholds inside the 4 coarse bins.

    Returns ``(lut_flat, sub_thresh)`` in float32 matching ``_cutedsl.compute_nested_tables``.
    """
    if lsb_bits not in (2, 4):
        raise ValueError(f"IsoIndex lsb_bits must be 2 or 4, got {lsb_bits}")

    def _cdf(x: torch.Tensor) -> torch.Tensor:
        return torch.special.ndtr(x)

    def _ppf(p: torch.Tensor) -> torch.Tensor:
        return torch.special.ndtri(p)

    def _pdf(x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    edges = [-10.0, -COARSE_EDGE, 0.0, COARSE_EDGE, 10.0]
    levels = 1 << lsb_bits
    all_centroids = []
    all_thresholds = []
    for bin_idx in range(4):
        lo = torch.tensor(edges[bin_idx], dtype=torch.float64)
        hi = torch.tensor(edges[bin_idx + 1], dtype=torch.float64)
        quantiles = torch.linspace(
            _cdf(lo).item(), _cdf(hi).item(), levels + 1, dtype=torch.float64
        )
        thresholds = _ppf(quantiles[1:-1].clamp(1e-12, 1.0 - 1e-12))
        centroids = torch.zeros(levels, dtype=torch.float64)
        for _ in range(60):
            bounds = torch.cat([lo.unsqueeze(0), thresholds, hi.unsqueeze(0)])
            left, right = bounds[:-1], bounds[1:]
            mass = (_cdf(right) - _cdf(left)).clamp(min=1e-15)
            centroids = (_pdf(left) - _pdf(right)) / mass
            thresholds = 0.5 * (centroids[:-1] + centroids[1:])
        all_centroids.append(centroids)
        all_thresholds.append(thresholds)
    lut = (
        torch.stack(all_centroids, dim=0)
        .reshape(-1)
        .to(device=device, dtype=torch.float32)
        .contiguous()
    )
    sub_thresh = (
        torch.stack(all_thresholds, dim=0)
        .to(device=device, dtype=torch.float32)
        .contiguous()
    )
    return lut, sub_thresh


def make_rademacher_128(
    device: torch.device | str, *, seed: int = 2026
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (128,), generator=generator, dtype=torch.int8) * 2 - 1)
    return signs.float().to(device).contiguous()


@dataclass(frozen=True)
class IsoIndexGauge:
    """Per-layer Mean-Centered Block Bures-Wasserstein dual gauge (33 KiB/layer).

    ``GQ_nope`` and ``GK_nope`` must be bitwise-symmetric contiguous ``[64, 64]``
    float32 tensors aligned to 16 bytes so CuTeDSL 128-bit vector loads execute
    without misalignment faults.
    """

    mu_k_nope: torch.Tensor
    gq_rope: torch.Tensor
    gk_rope: torch.Tensor
    GQ_nope: torch.Tensor
    GK_nope: torch.Tensor
    rad128: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.mu_k_nope, torch.Tensor):
            raise TypeError("IsoIndexGauge.mu_k_nope must be a torch.Tensor")
        dev0 = self.mu_k_nope.device
        for name in GAUGE_FIELDS:
            tensor = getattr(self, name)
            expected_shape = GAUGE_SHAPES[name]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"IsoIndexGauge.{name} must be a torch.Tensor")
            if tensor.dtype != torch.float32:
                raise ValueError(
                    f"IsoIndexGauge.{name} must be float32, got {tensor.dtype}"
                )
            if tensor.device != dev0:
                raise ValueError(
                    f"IsoIndexGauge.{name} device ({tensor.device}) != "
                    f"mu_k_nope device ({dev0})"
                )
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"IsoIndexGauge.{name} shape {tuple(tensor.shape)} != {expected_shape}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"IsoIndexGauge.{name} must be contiguous")
        if dev0.type != "meta":
            if (self.GQ_nope.data_ptr() % 16) != 0 or (self.GK_nope.data_ptr() % 16) != 0:
                raise ValueError(
                    "IsoIndexGauge.GQ_nope and GK_nope must be 16-byte aligned"
                )
        capturing = False
        if dev0.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev0):
                capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and dev0.type != "meta":
            if not torch.equal(
                self.GQ_nope.view(torch.int32),
                self.GQ_nope.T.contiguous().view(torch.int32),
            ):
                raise ValueError(
                    "IsoIndexGauge.GQ_nope must be bitwise symmetric (GQ_nope == GQ_nope.T)"
                )
            if not torch.equal(
                self.GK_nope.view(torch.int32),
                self.GK_nope.T.contiguous().view(torch.int32),
            ):
                raise ValueError(
                    "IsoIndexGauge.GK_nope must be bitwise symmetric (GK_nope == GK_nope.T)"
                )

    @classmethod
    def from_validated(
        cls,
        *,
        mu_k_nope: torch.Tensor,
        gq_rope: torch.Tensor,
        gk_rope: torch.Tensor,
        GQ_nope: torch.Tensor,
        GK_nope: torch.Tensor,
        rad128: torch.Tensor,
    ) -> IsoIndexGauge:
        """Construct a zero-sync runtime view for tensors validated at load/bind time."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "mu_k_nope", mu_k_nope)
        object.__setattr__(obj, "gq_rope", gq_rope)
        object.__setattr__(obj, "gk_rope", gk_rope)
        object.__setattr__(obj, "GQ_nope", GQ_nope)
        object.__setattr__(obj, "GK_nope", GK_nope)
        object.__setattr__(obj, "rad128", rad128)
        return obj

    def to(self, device: torch.device | str) -> IsoIndexGauge:
        # Preserves already-validated bitwise symmetry without redundant GPU D2H syncs.
        target = torch.device(device)
        moved = {
            name: getattr(self, name).to(device=target, dtype=torch.float32).contiguous()
            for name in GAUGE_FIELDS
        }
        if target.type != "meta" and (
            (moved["GQ_nope"].data_ptr() % 16) != 0
            or (moved["GK_nope"].data_ptr() % 16) != 0
        ):
            raise ValueError(
                "IsoIndexGauge.GQ_nope and GK_nope must be 16-byte aligned"
            )
        return IsoIndexGauge.from_validated(**moved)

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in GAUGE_FIELDS}


def build_identity_gauge(
    device: torch.device | str = "cpu",
    *,
    seed: int = 2026,
) -> IsoIndexGauge:
    """Build an explicit uncalibrated identity dual gauge with Rademacher-Hadamard mixing."""
    return IsoIndexGauge(
        mu_k_nope=torch.zeros((64,), dtype=torch.float32, device=device),
        gq_rope=torch.ones((64,), dtype=torch.float32, device=device),
        gk_rope=torch.ones((64,), dtype=torch.float32, device=device),
        GQ_nope=torch.eye(64, dtype=torch.float32, device=device).contiguous(),
        GK_nope=torch.eye(64, dtype=torch.float32, device=device).contiguous(),
        rad128=make_rademacher_128(device, seed=seed),
    )


@dataclass(frozen=True)
class IsoIndexMoments:
    """Per-layer exact float64 sufficient statistics for streaming IsoIndex calibration.

    Stores compressed-key NoPE mean/covariance, RoPE pair energies, and query second
    moments so independent documents and domains combine via the exact parallel-axis
    mixture covariance identity with decoupled NoPE and RoPE mixture weights.
    """

    n_k: float
    mu_k_nope: torch.Tensor
    cov_k_nope: torch.Tensor
    k_pair: torch.Tensor
    n_q: float
    cov_q_nope: torch.Tensor
    q_pair: torch.Tensor

    def __post_init__(self) -> None:
        if (
            not isinstance(self.n_k, (int, float))
            or isinstance(self.n_k, bool)
            or not math.isfinite(float(self.n_k))
            or float(self.n_k) <= 0.0
        ):
            raise ValueError(f"IsoIndexMoments.n_k must be a finite positive float, got {self.n_k!r}")
        if (
            not isinstance(self.n_q, (int, float))
            or isinstance(self.n_q, bool)
            or not math.isfinite(float(self.n_q))
            or float(self.n_q) <= 0.0
        ):
            raise ValueError(f"IsoIndexMoments.n_q must be a finite positive float, got {self.n_q!r}")
        if not isinstance(self.mu_k_nope, torch.Tensor):
            raise TypeError("IsoIndexMoments.mu_k_nope must be a torch.Tensor")
        dev0 = self.mu_k_nope.device
        for name in MOMENT_TENSOR_FIELDS:
            tensor = getattr(self, name)
            expected_shape = MOMENT_SHAPES[name]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"IsoIndexMoments.{name} must be a torch.Tensor")
            if tensor.dtype != torch.float64:
                raise ValueError(
                    f"IsoIndexMoments.{name} must be float64, got {tensor.dtype}"
                )
            if tensor.device != dev0:
                raise ValueError(
                    f"IsoIndexMoments.{name} device ({tensor.device}) != "
                    f"mu_k_nope device ({dev0})"
                )
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"IsoIndexMoments.{name} shape {tuple(tensor.shape)} != {expected_shape}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"IsoIndexMoments.{name} must be contiguous")

    def to(self, device: torch.device | str) -> IsoIndexMoments:
        target = torch.device(device)
        return IsoIndexMoments(
            n_k=float(self.n_k),
            n_q=float(self.n_q),
            **{
                name: getattr(self, name).to(device=target, dtype=torch.float64).contiguous()
                for name in MOMENT_TENSOR_FIELDS
            },
        )


@torch.no_grad()
def compute_gauge_moments(
    Q_fit: torch.Tensor,
    K_fit: torch.Tensor,
    *,
    q_weights: torch.Tensor | None = None,
) -> IsoIndexMoments:
    """Compute exact float64 sufficient statistics from raw ``(Q_fit, K_fit)``.

    Optional ``q_weights`` (broadcastable to ``Q_fit.shape[:-1]``, e.g., ``|w_h|`` for
    weighted DSA) scales query rows before accumulating second moments so high-weight
    heads dominate ``cov_q_nope`` and ``q_pair``.
    """
    if Q_fit.ndim < 1 or int(Q_fit.shape[-1]) != D_IDX:
        raise ValueError(
            f"Q_fit trailing dimension must be {D_IDX}, got shape {tuple(Q_fit.shape)}"
        )
    if K_fit.ndim < 1 or int(K_fit.shape[-1]) != D_IDX:
        raise ValueError(
            f"K_fit trailing dimension must be {D_IDX}, got shape {tuple(K_fit.shape)}"
        )
    qf = Q_fit.reshape(-1, D_IDX).double()
    kf = K_fit.reshape(-1, D_IDX).double()
    n_k = float(kf.shape[0])
    if n_k <= 0.0:
        raise ValueError("K_fit must contain at least one vector")

    mu_k_nope = kf[:, D_IDX_ROT:].mean(dim=0)
    kn = kf[:, D_IDX_ROT:] - mu_k_nope.unsqueeze(0)
    cov_k_nope = (kn.T @ kn) / n_k
    cov_k_nope = 0.5 * (cov_k_nope + cov_k_nope.T)
    k_r2 = kf[:, :D_IDX_ROT].pow(2).mean(dim=0)
    k_pair = 0.5 * (k_r2[:32] + k_r2[32:])

    if q_weights is not None:
        if qf.shape[0] <= 0:
            raise ValueError("Q_fit must contain at least one vector")
        w_raw = q_weights.to(device=qf.device, dtype=torch.float64).abs()
        prefix_shape = tuple(Q_fit.shape[:-1])
        if w_raw.ndim == 1 and w_raw.numel() == qf.shape[0] and len(prefix_shape) != 1:
            w = w_raw
        else:
            try:
                w = torch.broadcast_to(w_raw, prefix_shape).reshape(-1)
            except RuntimeError as exc:
                raise ValueError(
                    f"q_weights shape {tuple(q_weights.shape)} is not broadcastable "
                    f"to Q_fit prefix shape {prefix_shape}"
                ) from exc
        if w.shape[0] != qf.shape[0]:
            raise ValueError(f"q_weights length {w.shape[0]} != Q_fit rows {qf.shape[0]}")
        w2 = w * w
        n_q = float(w2.sum().item())
        if not math.isfinite(n_q) or n_q <= 0.0:
            raise ValueError("q_weights must have finite positive squared norm")
        qw = qf * w.unsqueeze(-1)
        qn = qw[:, D_IDX_ROT:]
        cov_q_nope = (qn.T @ qn) / n_q
        q_r2 = qw[:, :D_IDX_ROT].pow(2).sum(dim=0) / n_q
    else:
        n_q = float(qf.shape[0])
        if n_q <= 0.0:
            raise ValueError("Q_fit must contain at least one vector")
        qn = qf[:, D_IDX_ROT:]
        cov_q_nope = (qn.T @ qn) / n_q
        q_r2 = qf[:, :D_IDX_ROT].pow(2).mean(dim=0)
    cov_q_nope = 0.5 * (cov_q_nope + cov_q_nope.T)
    q_pair = 0.5 * (q_r2[:32] + q_r2[32:])

    return IsoIndexMoments(
        n_k=n_k,
        mu_k_nope=mu_k_nope.contiguous(),
        cov_k_nope=cov_k_nope.contiguous(),
        k_pair=k_pair.contiguous(),
        n_q=n_q,
        cov_q_nope=cov_q_nope.contiguous(),
        q_pair=q_pair.contiguous(),
    )


@torch.no_grad()
def merge_gauge_moments(
    moments_list: Sequence[IsoIndexMoments],
    weights: Sequence[float] | None = None,
) -> IsoIndexMoments:
    """Merge ``IsoIndexMoments`` via the exact parallel-axis mixture covariance identity.

    When ``weights`` is ``None``, merges by exact sample counts (equivalent to fitting
    on the concatenated raw ``Q`` and ``K`` tensors).
    """
    if not moments_list:
        raise ValueError("moments_list must be non-empty")
    if len(moments_list) == 1:
        if weights is not None:
            if (
                len(weights) != 1
                or not math.isfinite(float(weights[0]))
                or float(weights[0]) <= 0.0
            ):
                raise ValueError(
                    "weights must have one finite positive entry for a single moment"
                )
        return moments_list[0]

    dev = moments_list[0].mu_k_nope.device
    ms = [m.to(dev) for m in moments_list]
    tot_k = sum(m.n_k for m in ms)
    tot_q = sum(m.n_q for m in ms)

    if weights is None:
        wk = [m.n_k / tot_k for m in ms]
        wq = [m.n_q / tot_q for m in ms]
    else:
        if len(weights) != len(ms):
            raise ValueError(
                f"weights length {len(weights)} != moments_list length {len(ms)}"
            )
        if any(float(w) < 0.0 or not math.isfinite(float(w)) for w in weights):
            raise ValueError("weights must be finite and non-negative")
        sw = float(sum(float(w) for w in weights))
        if sw <= 0.0:
            raise ValueError("sum(weights) must be > 0")
        wk = [float(w) / sw for w in weights]
        wq = wk

    mu_k = torch.zeros(D_IDX_NOPE, device=dev, dtype=torch.float64)
    k_pair = torch.zeros(32, device=dev, dtype=torch.float64)
    for w, m in zip(wk, ms):
        if w > 0.0:
            mu_k = mu_k + w * m.mu_k_nope
            k_pair = k_pair + w * m.k_pair

    cov_k = torch.zeros((D_IDX_NOPE, D_IDX_NOPE), device=dev, dtype=torch.float64)
    for w, m in zip(wk, ms):
        if w > 0.0:
            diff = m.mu_k_nope - mu_k
            cov_k = cov_k + w * (m.cov_k_nope + torch.outer(diff, diff))
    cov_k = 0.5 * (cov_k + cov_k.T)

    cov_q = torch.zeros((D_IDX_NOPE, D_IDX_NOPE), device=dev, dtype=torch.float64)
    q_pair = torch.zeros(32, device=dev, dtype=torch.float64)
    for w, m in zip(wq, ms):
        if w > 0.0:
            cov_q = cov_q + w * m.cov_q_nope
            q_pair = q_pair + w * m.q_pair
    cov_q = 0.5 * (cov_q + cov_q.T)

    return IsoIndexMoments(
        n_k=tot_k,
        mu_k_nope=mu_k.contiguous(),
        cov_k_nope=cov_k.contiguous(),
        k_pair=k_pair.contiguous(),
        n_q=tot_q,
        cov_q_nope=cov_q.contiguous(),
        q_pair=q_pair.contiguous(),
    )


@torch.no_grad()
def blend_nope_moments(
    base_moments: IsoIndexMoments,
    target_moments: IsoIndexMoments,
    *,
    w_nope: float = 0.5,
    w_rope: float = 0.0,
) -> IsoIndexMoments:
    """Offline NoPE-focused mixture blending between ``base_moments`` and ``target_moments``.

    Defaults to ``w_rope=0.0`` (freezing RoPE pair energies from ``base_moments`` while
    blending NoPE mean and covariances via the exact parallel-axis mixture identity).
    """
    if not (0.0 <= w_nope <= 1.0) or not (0.0 <= w_rope <= 1.0):
        raise ValueError(
            f"Blend weights must lie in [0, 1], got w_nope={w_nope}, w_rope={w_rope}"
        )
    dev = base_moments.mu_k_nope.device
    return blend_domain_moments(
        {"base": base_moments.to(dev), "target": target_moments.to(dev)},
        nope_weights={"base": 1.0 - w_nope, "target": w_nope},
        rope_weights={"base": 1.0 - w_rope, "target": w_rope},
    )


@torch.no_grad()
def blend_domain_moments(
    domain_moments: Mapping[str, IsoIndexMoments],
    *,
    nope_weights: Mapping[str, float] | None = None,
    rope_weights: Mapping[str, float] | None = None,
) -> IsoIndexMoments:
    """Combine per-domain ``IsoIndexMoments`` with decoupled NoPE and RoPE mixture weights.

    NoPE statistics (``mu_k_nope``, ``cov_k_nope``, ``cov_q_nope``) combine via the exact
    parallel-axis mixture using ``nope_weights`` (or sample counts when ``None``). RoPE
    pair energies (``k_pair``, ``q_pair``) pool across all calibration samples by default
    (``rope_weights=None``) for minimum variance, or use explicit ``rope_weights``.
    """
    if not domain_moments:
        raise ValueError("domain_moments must be non-empty")
    doms = sorted(domain_moments.keys())
    ms = [domain_moments[d] for d in doms]

    if nope_weights is None:
        wn = None
    else:
        unknown_nope = sorted(set(nope_weights) - set(domain_moments))
        if unknown_nope:
            raise ValueError(
                f"nope_weights contains unknown domains {unknown_nope}; "
                f"available domains are {doms}"
            )
        wn = [float(nope_weights.get(d, 0.0)) for d in doms]
        if sum(wn) <= 0.0:
            raise ValueError(
                f"nope_weights {dict(nope_weights)} has zero mass on available domains {doms}"
            )
    nope_m = merge_gauge_moments(ms, weights=wn)

    if rope_weights is None:
        rope_m = merge_gauge_moments(ms, weights=None)
    else:
        unknown_rope = sorted(set(rope_weights) - set(domain_moments))
        if unknown_rope:
            raise ValueError(
                f"rope_weights contains unknown domains {unknown_rope}; "
                f"available domains are {doms}"
            )
        wr = [float(rope_weights.get(d, 0.0)) for d in doms]
        if sum(wr) <= 0.0:
            raise ValueError(
                f"rope_weights {dict(rope_weights)} has zero mass on available domains {doms}"
            )
        rope_m = merge_gauge_moments(ms, weights=wr)

    return IsoIndexMoments(
        n_k=nope_m.n_k,
        mu_k_nope=nope_m.mu_k_nope,
        cov_k_nope=nope_m.cov_k_nope,
        k_pair=rope_m.k_pair,
        n_q=nope_m.n_q,
        cov_q_nope=nope_m.cov_q_nope,
        q_pair=rope_m.q_pair,
    )


@torch.no_grad()
def fit_centered_bures_gauge_from_moments(
    moments: IsoIndexMoments,
    *,
    reg_frac: float = 1e-4,
    seed: int = 2026,
    device: torch.device | str | None = None,
) -> IsoIndexGauge:
    """Fit Mean-Centered Block Bures-Wasserstein dual gauge directly from ``IsoIndexMoments``."""
    if (
        not isinstance(reg_frac, (int, float))
        or isinstance(reg_frac, bool)
        or not math.isfinite(float(reg_frac))
        or float(reg_frac) < 0.0
    ):
        raise ValueError(
            f"reg_frac must be a finite non-negative float, got {reg_frac!r}"
        )
    dev = torch.device(device) if device is not None else moments.mu_k_nope.device
    m = moments.to(dev)

    q_pair = m.q_pair + 1e-8
    k_pair = m.k_pair + 1e-8
    gk_rope = (q_pair / k_pair).pow(0.25)
    gk_rope = torch.cat([gk_rope, gk_rope], dim=0)
    gq_rope = 1.0 / gk_rope

    eye = torch.eye(D_IDX_NOPE, device=dev, dtype=torch.float64)
    sig_q = m.cov_q_nope + (reg_frac * torch.trace(m.cov_q_nope) / float(D_IDX_NOPE)) * eye
    sig_k = m.cov_k_nope + (reg_frac * torch.trace(m.cov_k_nope) / float(D_IDX_NOPE)) * eye
    sig_q = 0.5 * (sig_q + sig_q.T)
    sig_k = 0.5 * (sig_k + sig_k.T)

    ek, uk = torch.linalg.eigh(sig_k)
    ek = ek.clamp(min=1e-12)
    sk_half = uk @ torch.diag(ek.sqrt()) @ uk.T
    sk_invh = uk @ torch.diag(ek.rsqrt()) @ uk.T
    mid = sk_half @ sig_q @ sk_half
    mid = 0.5 * (mid + mid.T)
    em, um = torch.linalg.eigh(mid)
    em = em.clamp(min=1e-12)
    mid_half = um @ torch.diag(em.sqrt()) @ um.T
    m_bw = sk_invh @ mid_half @ sk_invh
    m_bw = 0.5 * (m_bw + m_bw.T)

    eb, ub = torch.linalg.eigh(m_bw)
    eb = eb.clamp(min=1e-12)
    gk_nope = ub @ torch.diag(eb.sqrt()) @ ub.T
    gq_nope = ub @ torch.diag(eb.rsqrt()) @ ub.T
    gk_nope = (0.5 * (gk_nope + gk_nope.T)).float().contiguous()
    gq_nope = (0.5 * (gq_nope + gq_nope.T)).float().contiguous()

    return IsoIndexGauge(
        mu_k_nope=m.mu_k_nope.float().contiguous(),
        gq_rope=gq_rope.float().contiguous(),
        gk_rope=gk_rope.float().contiguous(),
        GQ_nope=gq_nope,
        GK_nope=gk_nope,
        rad128=make_rademacher_128(dev, seed=seed),
    )


@torch.no_grad()
def fit_centered_bures_gauge(
    Q_fit: torch.Tensor,
    K_fit: torch.Tensor,
    *,
    reg_frac: float = 1e-4,
    seed: int = 2026,
    q_weights: torch.Tensor | None = None,
) -> IsoIndexGauge:
    """Fit Mean-Centered Block Bures-Wasserstein dual gauge on ``[64 RoPE; 64 NoPE]``."""
    moments = compute_gauge_moments(Q_fit, K_fit, q_weights=q_weights)
    return fit_centered_bures_gauge_from_moments(
        moments, reg_frac=reg_frac, seed=seed, device=K_fit.device
    )


def validate_gauge_numerics(
    gauge: IsoIndexGauge,
    *,
    layer_label: str = "",
    max_dual_error: float = 1e-3,
    max_symmetry_error: float = 1e-6,
) -> None:
    """Validate finiteness, Rademacher signs, symmetry, and dual-inverse accuracy on CPU."""
    prefix = f"IsoIndex gauge {layer_label}: " if layer_label else "IsoIndex gauge: "
    for name in GAUGE_FIELDS:
        tensor = getattr(gauge, name)
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{prefix}{name} contains NaN or Inf")
    rad = gauge.rad128
    if not bool(((rad == 1.0) | (rad == -1.0)).all().item()):
        raise ValueError(f"{prefix}rad128 entries must be strictly +1.0 or -1.0")
    for name in ("GQ_nope", "GK_nope"):
        mat = getattr(gauge, name)
        sym_err = float((mat - mat.T).abs().max().item())
        if sym_err > max_symmetry_error:
            raise ValueError(
                f"{prefix}{name} asymmetry {sym_err:.3e} exceeds {max_symmetry_error:.3e}"
            )
    rope_dual_err = float(
        (gauge.gq_rope.double() * gauge.gk_rope.double() - 1.0).abs().max().item()
    )
    if rope_dual_err > max_dual_error:
        raise ValueError(
            f"{prefix}max |gq_rope * gk_rope - 1| = {rope_dual_err:.3e} "
            f"exceeds {max_dual_error:.3e}"
        )
    eye = torch.eye(64, dtype=torch.float64, device=gauge.GQ_nope.device)
    nope_dual_err = float(
        (gauge.GQ_nope.double() @ gauge.GK_nope.double() - eye).abs().max().item()
    )
    if nope_dual_err > max_dual_error:
        raise ValueError(
            f"{prefix}max |GQ_nope @ GK_nope - I| = {nope_dual_err:.3e} "
            f"exceeds {max_dual_error:.3e}"
        )


def _parse_layer_id(raw_key: object) -> int:
    if isinstance(raw_key, int) and not isinstance(raw_key, bool) and raw_key >= 0:
        return raw_key
    if isinstance(raw_key, str):
        stripped = raw_key.strip()
        if stripped.startswith("layer_"):
            stripped = stripped[len("layer_") :]
        elif stripped.startswith("layers."):
            stripped = stripped[len("layers.") :]
        if stripped.isascii() and stripped.isdigit():
            return int(stripped)
    raise ValueError(f"unrecognized IsoIndex gauge layer key: {raw_key!r}")


def _extract_raw_layer_maps(path: Path) -> dict[int, dict[str, torch.Tensor]]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        flat = load_file(str(path), device="cpu")
        grouped: dict[int, dict[str, torch.Tensor]] = {}
        for full_key, tensor in flat.items():
            if "." not in full_key:
                raise ValueError(
                    f"safetensors IsoIndex gauge key {full_key!r} must have '<layer>.<field>' format"
                )
            layer_part, field_name = full_key.rsplit(".", 1)
            layer_idx = _parse_layer_id(layer_part)
            grouped.setdefault(layer_idx, {})[field_name] = tensor
        if not grouped:
            raise ValueError(
                f"IsoIndex gauge file {path} contains no per-layer entries"
            )
        return grouped

    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"IsoIndex gauge file {path} must deserialize to a mapping keyed by layer index"
        )
    for container_key in ("gauges", "moments"):
        if container_key in payload and isinstance(payload[container_key], Mapping):
            payload = payload[container_key]
            break
    grouped = {}
    for raw_layer, entry in payload.items():
        if raw_layer == "metadata" or not isinstance(entry, Mapping):
            continue
        layer_idx = _parse_layer_id(raw_layer)
        grouped[layer_idx] = dict(entry)
    if not grouped:
        raise ValueError(f"IsoIndex gauge file {path} contains no per-layer gauge entries")
    return grouped


def _select_layers(
    raw_layers: Mapping[int, Mapping[str, object]],
    resolved: Path,
    expected_layers: Iterable[int] | None,
    *,
    file_label: str,
    missing_label: str,
) -> tuple[int, ...]:
    if expected_layers is None:
        return tuple(sorted(raw_layers))
    expected_tuple = tuple(int(layer) for layer in expected_layers)
    missing = [layer for layer in expected_tuple if layer not in raw_layers]
    if missing:
        raise ValueError(f"{file_label} {resolved} is missing {missing_label} {missing}")
    return expected_tuple


def _atomic_write_tensors(
    resolved: Path,
    *,
    safetensors_flat: dict[str, torch.Tensor] | None,
    safetensors_meta: dict[str, str] | None,
    pt_payload: object,
) -> Path:
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(resolved)
    try:
        if resolved.suffix.lower() == ".safetensors":
            from safetensors.torch import save_file

            assert safetensors_flat is not None
            save_file(safetensors_flat, str(tmp), metadata=safetensors_meta)
        else:
            torch.save(pt_payload, str(tmp))
        os.replace(tmp, resolved)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return resolved


def load_gauges(
    path: str | Path,
    *,
    expected_layers: Iterable[int] | None = None,
    device: torch.device | str = "cpu",
    max_dual_error: float = 1e-3,
) -> dict[int, IsoIndexGauge]:
    """Load and strictly validate per-layer IsoIndex gauges from ``.pt`` or ``.safetensors``."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"IsoIndex gauge file does not exist: {resolved}")
    raw_layers = _extract_raw_layer_maps(resolved)
    target_layers = _select_layers(
        raw_layers,
        resolved,
        expected_layers,
        file_label="IsoIndex gauge file",
        missing_label="QSA layers",
    )

    result: dict[int, IsoIndexGauge] = {}
    for layer_idx in target_layers:
        entry = raw_layers[layer_idx]
        missing_fields = [name for name in GAUGE_FIELDS if name not in entry]
        if missing_fields:
            raise ValueError(
                f"IsoIndex gauge layer {layer_idx} in {resolved} is missing fields {missing_fields}"
            )
        tensors: dict[str, torch.Tensor] = {}
        for name in GAUGE_FIELDS:
            raw_tensor = entry[name]
            if not isinstance(raw_tensor, torch.Tensor):
                raise TypeError(
                    f"IsoIndex gauge layer {layer_idx}.{name} must be a tensor, "
                    f"got {type(raw_tensor).__name__}"
                )
            tensor = (
                raw_tensor.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .clone()
            )
            if tuple(tensor.shape) != GAUGE_SHAPES[name]:
                raise ValueError(
                    f"IsoIndex gauge layer {layer_idx}.{name} shape {tuple(tensor.shape)} "
                    f"!= expected {GAUGE_SHAPES[name]}"
                )
            tensors[name] = tensor
        for mat_name in ("GQ_nope", "GK_nope"):
            mat = tensors[mat_name]
            sym_err = float((mat - mat.T).abs().max().item())
            if not math.isfinite(sym_err) or sym_err > 1e-6:
                raise ValueError(
                    f"IsoIndex gauge layer {layer_idx}.{mat_name} is not symmetric "
                    f"(max |G - G^T| = {sym_err:.3e})"
                )
            if not torch.equal(
                mat.view(torch.int32), mat.T.contiguous().view(torch.int32)
            ):
                tensors[mat_name] = (0.5 * (mat + mat.T)).contiguous()
        cpu_gauge = IsoIndexGauge(**tensors)
        validate_gauge_numerics(
            cpu_gauge,
            layer_label=f"layer {layer_idx}",
            max_dual_error=max_dual_error,
        )
        target_device = torch.device(device)
        result[layer_idx] = (
            cpu_gauge if target_device.type == "cpu" else cpu_gauge.to(target_device)
        )
    return result


def _atomic_tmp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _normalize_layer_items(
    mapping: Mapping[int, object],
    *,
    fn_name: str,
) -> list[tuple[int, object]]:
    seen: set[int] = set()
    items: list[tuple[int, object]] = []
    for raw_key, value in mapping.items():
        if isinstance(raw_key, bool) or not isinstance(raw_key, int) or raw_key < 0:
            raise ValueError(
                f"{fn_name} layer key must be a non-negative integer, got {raw_key!r}"
            )
        if raw_key in seen:
            raise ValueError(f"{fn_name} received duplicate layer key {raw_key}")
        seen.add(raw_key)
        items.append((raw_key, value))
    items.sort(key=lambda item: item[0])
    return items


def save_gauges(
    gauges: Mapping[int, IsoIndexGauge],
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
    max_dual_error: float = 1e-3,
) -> Path:
    """Validate and atomically save per-layer ``IsoIndexGauge`` mapping to ``.safetensors`` or ``.pt``."""
    if not gauges:
        raise ValueError("save_gauges requires at least one layer gauge")
    resolved = Path(path)
    ordered_items = _normalize_layer_items(gauges, fn_name="save_gauges")
    ordered_layers = [li for li, _ in ordered_items]
    cpu_gauges: dict[int, IsoIndexGauge] = {}
    for li, raw_g in ordered_items:
        if not isinstance(raw_g, IsoIndexGauge):
            raise TypeError(
                f"save_gauges layer {li} must be IsoIndexGauge, got {type(raw_g).__name__}"
            )
        cpu_g = raw_g if raw_g.mu_k_nope.device.type == "cpu" else raw_g.to("cpu")
        validate_gauge_numerics(
            cpu_g, layer_label=f"layer {li}", max_dual_error=max_dual_error
        )
        cpu_gauges[li] = cpu_g

    meta = {
        "format": GAUGE_FORMAT_VERSION,
        "layers": ",".join(str(li) for li in ordered_layers),
        **({str(k): str(v) for k, v in metadata.items()} if metadata else {}),
    }
    if resolved.suffix.lower() == ".safetensors":
        flat = {
            f"layer_{li}.{fld}": getattr(cpu_gauges[li], fld).detach().contiguous()
            for li in ordered_layers
            for fld in GAUGE_FIELDS
        }
        return _atomic_write_tensors(
            resolved, safetensors_flat=flat, safetensors_meta=meta, pt_payload=None
        )
    layer_payload = {
        li: {
            fld: getattr(cpu_gauges[li], fld).detach().contiguous()
            for fld in GAUGE_FIELDS
        }
        for li in ordered_layers
    }
    pt_payload: object = (
        {"metadata": meta, "gauges": layer_payload}
        if metadata is not None
        else layer_payload
    )
    return _atomic_write_tensors(
        resolved, safetensors_flat=None, safetensors_meta=None, pt_payload=pt_payload
    )


def save_moments(
    moments: Mapping[int, IsoIndexMoments],
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically save per-layer float64 ``IsoIndexMoments`` to ``.safetensors`` or ``.pt``."""
    if not moments:
        raise ValueError("save_moments requires at least one layer")
    resolved = Path(path)
    ordered_items = _normalize_layer_items(moments, fn_name="save_moments")
    ordered_layers = [li for li, _ in ordered_items]
    cpu_moments: dict[int, IsoIndexMoments] = {}
    for li, raw_m in ordered_items:
        if not isinstance(raw_m, IsoIndexMoments):
            raise TypeError(
                f"save_moments layer {li} must be IsoIndexMoments, got {type(raw_m).__name__}"
            )
        cpu_m = raw_m if raw_m.mu_k_nope.device.type == "cpu" else raw_m.to("cpu")
        for fld in MOMENT_TENSOR_FIELDS:
            if not bool(torch.isfinite(getattr(cpu_m, fld)).all().item()):
                raise ValueError(f"IsoIndexMoments layer {li}.{fld} contains NaN or Inf")
        cpu_moments[li] = cpu_m

    meta = {
        "format": MOMENTS_FORMAT_VERSION,
        "layers": ",".join(str(li) for li in ordered_layers),
        **({str(k): str(v) for k, v in metadata.items()} if metadata else {}),
    }
    if resolved.suffix.lower() == ".safetensors":
        flat: dict[str, torch.Tensor] = {}
        for li in ordered_layers:
            m = cpu_moments[li]
            for fld in MOMENT_TENSOR_FIELDS:
                flat[f"layer_{li}.{fld}"] = (
                    getattr(m, fld).detach().to(dtype=torch.float64).contiguous()
                )
            flat[f"layer_{li}.counts"] = torch.tensor(
                [float(m.n_k), float(m.n_q)], dtype=torch.float64
            )
        return _atomic_write_tensors(
            resolved, safetensors_flat=flat, safetensors_meta=meta, pt_payload=None
        )
    layer_payload = {
        li: {
            "n_k": float(cpu_moments[li].n_k),
            "n_q": float(cpu_moments[li].n_q),
            **{
                fld: getattr(cpu_moments[li], fld)
                .detach()
                .to(dtype=torch.float64)
                .contiguous()
                for fld in MOMENT_TENSOR_FIELDS
            },
        }
        for li in ordered_layers
    }
    pt_payload: object = (
        {"metadata": meta, "moments": layer_payload}
        if metadata is not None
        else layer_payload
    )
    return _atomic_write_tensors(
        resolved, safetensors_flat=None, safetensors_meta=None, pt_payload=pt_payload
    )


def load_moments(
    path: str | Path,
    *,
    expected_layers: Iterable[int] | None = None,
    device: torch.device | str = "cpu",
) -> dict[int, IsoIndexMoments]:
    """Load and validate per-layer float64 ``IsoIndexMoments`` from ``.safetensors`` or ``.pt``."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"IsoIndex moments file does not exist: {resolved}")
    raw_layers = _extract_raw_layer_maps(resolved)
    target_layers = _select_layers(
        raw_layers,
        resolved,
        expected_layers,
        file_label="IsoIndex moments file",
        missing_label="layers",
    )

    target_device = torch.device(device)
    result: dict[int, IsoIndexMoments] = {}
    for layer_idx in target_layers:
        entry = raw_layers[layer_idx]
        missing_fields = [name for name in MOMENT_TENSOR_FIELDS if name not in entry]
        if missing_fields:
            raise ValueError(
                f"IsoIndex moments layer {layer_idx} in {resolved} is missing fields {missing_fields}"
            )
        if "counts" in entry:
            counts_tensor = entry["counts"]
            if not isinstance(counts_tensor, torch.Tensor) or counts_tensor.numel() != 2:
                raise ValueError(
                    f"IsoIndex moments layer {layer_idx}.counts must be a 2-element tensor"
                )
            counts = counts_tensor.detach().cpu().tolist()
            n_k, n_q = float(counts[0]), float(counts[1])
        elif "n_k" in entry and "n_q" in entry:
            n_k, n_q = float(entry["n_k"]), float(entry["n_q"])
        else:
            raise ValueError(
                f"IsoIndex moments layer {layer_idx} in {resolved} is missing counts / (n_k, n_q)"
            )
        tensors: dict[str, torch.Tensor] = {}
        for name in MOMENT_TENSOR_FIELDS:
            raw_tensor = entry[name]
            if not isinstance(raw_tensor, torch.Tensor):
                raise TypeError(
                    f"IsoIndex moments layer {layer_idx}.{name} must be a tensor, "
                    f"got {type(raw_tensor).__name__}"
                )
            tensor = raw_tensor.detach().to(device="cpu", dtype=torch.float64).contiguous().clone()
            if tuple(tensor.shape) != MOMENT_SHAPES[name]:
                raise ValueError(
                    f"IsoIndex moments layer {layer_idx}.{name} shape {tuple(tensor.shape)} "
                    f"!= expected {MOMENT_SHAPES[name]}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(
                    f"IsoIndex moments layer {layer_idx}.{name} contains NaN or Inf"
                )
            tensors[name] = tensor
        cpu_moment = IsoIndexMoments(n_k=n_k, n_q=n_q, **tensors)
        result[layer_idx] = (
            cpu_moment if target_device.type == "cpu" else cpu_moment.to(target_device)
        )
    return result


def gauge_file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a calibrated IsoIndex gauge file."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"IsoIndex gauge file does not exist: {resolved}")
    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


__all__ = [
    "COARSE_EDGE",
    "D_IDX",
    "D_IDX_NOPE",
    "D_IDX_ROT",
    "GAUGE_FIELDS",
    "GAUGE_FORMAT_VERSION",
    "GAUGE_SHAPES",
    "IsoIndexGauge",
    "IsoIndexMoments",
    "MOMENTS_FORMAT_VERSION",
    "MOMENT_SHAPES",
    "MOMENT_TENSOR_FIELDS",
    "blend_domain_moments",
    "blend_nope_moments",
    "build_identity_gauge",
    "compute_gauge_moments",
    "compute_nested_tables",
    "fit_centered_bures_gauge",
    "fit_centered_bures_gauge_from_moments",
    "gauge_file_sha256",
    "load_gauges",
    "load_moments",
    "make_rademacher_128",
    "merge_gauge_moments",
    "save_gauges",
    "save_moments",
    "validate_gauge_numerics",
]
