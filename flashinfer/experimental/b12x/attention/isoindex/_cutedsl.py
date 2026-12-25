"""
IsoIndex: Pure CuTeDSL Bit-Plane Indexer for Native ReLU-Indexed Sparse Attention (QSA).

Implements:
  1. Mean-Centered Block Bures-Wasserstein Dual Gauge + H128 (position-commuting on [RoPE; NoPE])
  2. True Bit-Plane Nested 2+4b (24.5 B/tok/L VRAM) and 2+2b (16.5 B/tok/L VRAM) MMA-Lane Paged Codecs
     with zero-storage Gaussian residual scale e2 = 0.3428 * s2 (8.5 B/tok/L Pass-1 read)
  3. Kink-Corrected Bachelier-Stein Two-Sided Safe Top-512 Screening via SM120 FP8-MMA
     (mma_m16n8k32_f32_e4m3 + prmt.b32 0x4234B4C2) + IEEE-754 1024-bin Histogram
  4. Warp-Uniform L2-Resident Filter -> Load-Balanced Vectorized 8-Lane Refine -> Parallel
     8-Warp Prefix Compact Top-512 + Fused Group-to-Token Expansion -> Direct `b12x` Stage-2 Handoff

100% pure CuTeDSL (built on `b12x._lib.intrinsics`, zero C++/.cu files).
100% CUDAGraph-compatible across uniform and ragged multi-request batches.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

# Ensure b12x / flashinfer is importable when FLASHINFER_PATH is set or default sibling path exists
_fi_path = os.environ.get("FLASHINFER_PATH", "/home/repne/flashinfer")
if os.path.isdir(_fi_path):
    if _fi_path not in sys.path:
        sys.path.insert(0, _fi_path)
    _compat = os.path.join(_fi_path, "flashinfer", "experimental", "b12x", "_compat")
    if os.path.isdir(_compat) and _compat not in sys.path:
        sys.path.insert(0, _compat)

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_v4_f32,
    red_add_global_i32,
    red_add_shared_i32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v2_u32,
    ld_global_nc_v4_f32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import (
    byte_perm,
    f32_to_raw_bits,
    pack_f32x2_to_half2,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

# Architecture constants (Qwen4 QSA geometry: d_I=128, d_rot=64, H_I=4, ratio=4, budget=2048)
D_IDX = 128
D_IDX_ROT = 64
H_IDX = 4
GROUP_SIZE = 4
BUDGET_GROUPS = 512
SELECTION_WIDTH = BUDGET_GROUPS * GROUP_SIZE + (GROUP_SIZE - 1)  # 2051
PAGE_SIZE_GROUPS = 32  # 128 tokens / page (matches b12x compressed_page_size=32)

# Histogram constants: IEEE-754 log-linear bins [0.015625 .. 1008.0], 64 bins/octave (1.56% rel res)
HIST_BINS = 1024
HIST_BASE_BITS = 0x3C800000
HIST_SHIFT = 17

# FP8-snapped 2-bit levels packed in one u32: [-2.5 (0xC2), -0.75 (0xB4), +0.75 (0x34), +2.5 (0x42)]
FP8_2B_PALETTE = 0x4234B4C2
ALPHA_2B = 1.6553
COARSE_EDGE = 0.981599  # Exact 4-level N(0,1) Lloyd-Max threshold
DERIVED_E2_RATIO = 0.3428  # Exact Gaussian residual RMS / s2 for 2-bit FP8-snapped quantizer
INV_SQRT_128 = 0.08838834764831845


# =============================================================================
# PTX Inline-Asm Helpers
# =============================================================================

@dsl_user_op
def ex2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;", "=f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def sqrt_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.ftz.f32 $0, $1;", "=f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def rsqrt_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;", "=f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_global_cs_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Streaming 32-bit load with .cs (cache-streaming evict-first) hint to preserve L2 for lu_scratch.
    has_side_effects=True prevents MLIR/LLVM from hoisting guarded loads above bounds/page>=0 checks."""
    return Uint32(
        llvm.inline_asm(
            T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];", "=r,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_global_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Read-only cached 32-bit load (.nc) for multi-query prefill key reuse in L1/L2.
    has_side_effects=True prevents MLIR/LLVM from hoisting guarded loads above bounds/page>=0 checks."""
    return Uint32(
        llvm.inline_asm(
            T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];", "=r,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def u32_as_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(), [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;", "=f,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def unpack_half2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ballot_sync_all(pred: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(), [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def popc_u32(x: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(), [Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;", "=r,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_f32x2_to_e4m3x2_u32(hi: Float32, lo: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack (lo -> [7:0], hi -> [15:8]) as FP8 E4M3FN."""
    return Uint32(
        llvm.inline_asm(
            T.i32(), [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, $1, $2; cvt.u32.u16 $0, r; }",
            "=r,f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def smem_ptr_to_u32(ptr) -> Int32:
    return shared_ptr_to_u32(ptr).to(Int32)


@cute.jit
def unpack_2bx4_to_fp8x4(byte_val: Uint32) -> Uint32:
    t = ((byte_val & Uint32(0xF0)) << Uint32(4)) | (byte_val & Uint32(0x0F))
    sel = (((t & Uint32(0x0C0C)) << Uint32(2)) | (t & Uint32(0x0303))).to(Int32)
    return byte_perm(Uint32(FP8_2B_PALETTE), Uint32(0), sel)


@cute.jit
def f32_to_hist_bin(x: Float32) -> Int32:
    bits = f32_to_raw_bits(fmax_f32(x, Float32(0.0)))
    b = Int32(0)
    if bits >= Uint32(HIST_BASE_BITS):
        b = ((bits - Uint32(HIST_BASE_BITS)) >> Uint32(HIST_SHIFT)).to(Int32) + Int32(1)
        if b > Int32(HIST_BINS - 1):
            b = Int32(HIST_BINS - 1)
    return b


@cute.jit
def hist_bin_to_f32_lo(b: Int32) -> Float32:
    res = Float32(0.0)
    if b > Int32(0):
        bits = Uint32(HIST_BASE_BITS) + ((b - Int32(1)).to(Uint32) << Uint32(HIST_SHIFT))
        res = u32_as_f32(bits)
    return res


@cute.jit
def hist_bin_to_f32_hi(b: Int32) -> Float32:
    res = Float32(1e30)
    if b < Int32(HIST_BINS - 1):
        bits = Uint32(HIST_BASE_BITS) + (b.to(Uint32) << Uint32(HIST_SHIFT))
        res = u32_as_f32(bits)
    return res


@cute.jit
def fast_phi_Phi(z_in: Float32):
    z = fmin_f32(fmax_f32(z_in, Float32(-6.0)), Float32(6.0))
    z2 = z * z
    pdf = Float32(0.39894228) * ex2_approx_ftz(Float32(-0.72134752) * z2)
    poly = z * (Float32(1.59576912) + Float32(0.0713548) * z2)
    cdf = rcp_approx_ftz(Float32(1.0) + ex2_approx_ftz(Float32(-1.44269504) * poly))
    return pdf, cdf


# =============================================================================
# Pure PyTorch Calibration & Nested Codec Table Builders (Zero SciPy Dependency)
# =============================================================================

def compute_nested_tables(lsb_bits: int, device: torch.device):
    """
    Compute exact conditional Lloyd-Max centroids & thresholds inside the 4 coarse bins
    [-inf, -0.981599, 0, +0.981599, +inf] for N(0, 1).
    Returns:
      lut_flat:   [4 * 2^lsb_bits] float32 (16 for 2+2b, 64 for 2+4b)
      sub_thresh: [4, 2^lsb_bits - 1] float32
    """
    assert lsb_bits in (2, 4)

    def _cdf(x):
        return torch.special.ndtr(x)

    def _ppf(p):
        return torch.special.ndtri(p)

    def _pdf(x):
        return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    edges = [-10.0, -COARSE_EDGE, 0.0, COARSE_EDGE, 10.0]
    K = 1 << lsb_bits
    all_c, all_t = [], []
    for b in range(4):
        lo = torch.tensor(edges[b], dtype=torch.float64)
        hi = torch.tensor(edges[b + 1], dtype=torch.float64)
        qs = torch.linspace(_cdf(lo).item(), _cdf(hi).item(), K + 1, dtype=torch.float64)
        t = _ppf(qs[1:-1].clamp(1e-12, 1.0 - 1e-12))
        c = torch.zeros(K, dtype=torch.float64)
        for _ in range(60):
            bounds = torch.cat([lo.unsqueeze(0), t, hi.unsqueeze(0)])
            a, bb = bounds[:-1], bounds[1:]
            mass = (_cdf(bb) - _cdf(a)).clamp(min=1e-15)
            c = (_pdf(a) - _pdf(bb)) / mass
            t = 0.5 * (c[:-1] + c[1:])
        all_c.append(c)
        all_t.append(t)
    lut = torch.stack(all_c, dim=0).reshape(-1).to(device=device, dtype=torch.float32).contiguous()
    sub_t = torch.stack(all_t, dim=0).to(device=device, dtype=torch.float32).contiguous()
    return lut, sub_t


def make_rademacher_128(device: torch.device, seed: int = 2026) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (128,), generator=g, dtype=torch.int8) * 2 - 1).float().to(device).contiguous()


@dataclass(frozen=True)
class IsoIndexGauge:
    """Per-layer Mean-Centered Block Bures-Wasserstein gauge (33 KB/layer).
    Invariant: GQ_nope and GK_nope MUST be bitwise symmetric [64, 64] float32 (16B-aligned)."""
    mu_k_nope: torch.Tensor   # [64] f32
    gq_rope: torch.Tensor     # [64] f32
    gk_rope: torch.Tensor     # [64] f32
    GQ_nope: torch.Tensor     # [64, 64] f32 (strictly symmetric SPD)
    GK_nope: torch.Tensor     # [64, 64] f32 (strictly symmetric SPD)
    rad128: torch.Tensor      # [128] f32

    def __post_init__(self):
        dev0 = self.mu_k_nope.device
        for nm, t, shp in (
            ("mu_k_nope", self.mu_k_nope, (64,)),
            ("gq_rope", self.gq_rope, (64,)),
            ("gk_rope", self.gk_rope, (64,)),
            ("GQ_nope", self.GQ_nope, (64, 64)),
            ("GK_nope", self.GK_nope, (64, 64)),
            ("rad128", self.rad128, (128,)),
        ):
            if t.dtype != torch.float32:
                raise ValueError(f"IsoIndexGauge.{nm} must be float32, got {t.dtype}")
            if t.device != dev0:
                raise ValueError(f"IsoIndexGauge.{nm} device ({t.device}) != mu_k_nope device ({dev0})")
            if tuple(t.shape) != shp:
                raise ValueError(f"IsoIndexGauge.{nm} shape {tuple(t.shape)} != {shp}")
            if not t.is_contiguous():
                raise ValueError(f"IsoIndexGauge.{nm} must be contiguous")
        if (self.GQ_nope.data_ptr() % 16) != 0 or (self.GK_nope.data_ptr() % 16) != 0:
            raise ValueError("IsoIndexGauge.GQ_nope and GK_nope must be 16-byte aligned for v4 loads")
        capturing = (self.GQ_nope.is_cuda or self.GK_nope.is_cuda) and torch.cuda.is_current_stream_capturing()
        if not capturing:
            if not torch.equal(self.GQ_nope.view(torch.int32), self.GQ_nope.T.contiguous().view(torch.int32)):
                raise ValueError("IsoIndexGauge.GQ_nope must be bitwise symmetric (GQ_nope == GQ_nope.T)")
            if not torch.equal(self.GK_nope.view(torch.int32), self.GK_nope.T.contiguous().view(torch.int32)):
                raise ValueError("IsoIndexGauge.GK_nope must be bitwise symmetric (GK_nope == GK_nope.T)")

    def to(self, device: torch.device) -> "IsoIndexGauge":
        return IsoIndexGauge(
            mu_k_nope=self.mu_k_nope.to(device).contiguous(),
            gq_rope=self.gq_rope.to(device).contiguous(),
            gk_rope=self.gk_rope.to(device).contiguous(),
            GQ_nope=self.GQ_nope.to(device).contiguous(),
            GK_nope=self.GK_nope.to(device).contiguous(),
            rad128=self.rad128.to(device).contiguous(),
        )


@torch.no_grad()
def fit_centered_bures_gauge(
    Q_fit: torch.Tensor,
    K_fit: torch.Tensor,
    reg_frac: float = 1e-4,
    seed: int = 2026,
) -> IsoIndexGauge:
    """
    Fit Mean-Centered Block Bures-Wasserstein Dual Gauge on [64 RoPE; 64 NoPE]:
      - Subtracts mu_k_nope = mean(K_fit[:, 64:])
      - RoPE (32 pairs): pair-isotropic Cauchy-Schwarz lambda_p = (E[q_p^2]/E[k_p^2])^(1/4)
      - NoPE (64 dims): symmetric SPD M* = Sig_K^{-1/2}(Sig_K^{1/2} Sig_Q Sig_K^{1/2})^{1/2} Sig_K^{-1/2}
        with GK_nope = M*^{1/2}, GQ_nope = M*^{-1/2} (strictly symmetric: GQ_nope @ GK_nope = I).
    """
    dev = K_fit.device
    qf = Q_fit.reshape(-1, 128).double()
    kf = K_fit.reshape(-1, 128).double()

    mu_k_nope = kf[:, 64:].mean(dim=0)  # [64] f64
    kf_cen = kf.clone()
    kf_cen[:, 64:] = kf_cen[:, 64:] - mu_k_nope.unsqueeze(0)

    # RoPE pair-isotropic gauge (matches rotate_half (j, j+32))
    q_r2 = qf[:, :64].pow(2).mean(dim=0)
    k_r2 = kf_cen[:, :64].pow(2).mean(dim=0)
    q_pair = 0.5 * (q_r2[:32] + q_r2[32:]) + 1e-8
    k_pair = 0.5 * (k_r2[:32] + k_r2[32:]) + 1e-8
    gk_rope = (q_pair / k_pair).pow(0.25)
    gk_rope = torch.cat([gk_rope, gk_rope], dim=0)
    gq_rope = 1.0 / gk_rope

    # NoPE full Bures-Wasserstein geometric mean
    qn = qf[:, 64:]
    kn = kf_cen[:, 64:]
    Sig_Q = (qn.T @ qn) / qn.shape[0]
    Sig_K = (kn.T @ kn) / kn.shape[0]
    eye = torch.eye(64, device=dev, dtype=torch.float64)
    Sig_Q = Sig_Q + (reg_frac * torch.trace(Sig_Q) / 64.0) * eye
    Sig_K = Sig_K + (reg_frac * torch.trace(Sig_K) / 64.0) * eye

    ek, Uk = torch.linalg.eigh(Sig_K)
    ek = ek.clamp(min=1e-12)
    Sk_half = Uk @ torch.diag(ek.sqrt()) @ Uk.T
    Sk_invh = Uk @ torch.diag(ek.rsqrt()) @ Uk.T
    mid = Sk_half @ Sig_Q @ Sk_half
    mid = 0.5 * (mid + mid.T)
    em, Um = torch.linalg.eigh(mid)
    em = em.clamp(min=1e-12)
    mid_half = Um @ torch.diag(em.sqrt()) @ Um.T
    M_bw = Sk_invh @ mid_half @ Sk_invh
    M_bw = 0.5 * (M_bw + M_bw.T)

    eb, Ub = torch.linalg.eigh(M_bw)
    eb = eb.clamp(min=1e-12)
    GK_nope = (Ub @ torch.diag(eb.sqrt()) @ Ub.T)
    GQ_nope = (Ub @ torch.diag(eb.rsqrt()) @ Ub.T)
    # Enforce exact symmetry
    GK_nope = (0.5 * (GK_nope + GK_nope.T)).float().contiguous()
    GQ_nope = (0.5 * (GQ_nope + GQ_nope.T)).float().contiguous()

    return IsoIndexGauge(
        mu_k_nope=mu_k_nope.float().contiguous(),
        gq_rope=gq_rope.float().contiguous(),
        gk_rope=gk_rope.float().contiguous(),
        GQ_nope=GQ_nope,
        GK_nope=GK_nope,
        rad128=make_rademacher_128(dev, seed=seed),
    )


# =============================================================================
# Kernel A: IsoIndexPackKernel (Fused Compress/Pack -> Paged MMA-Lane 2+4b or 2+2b)
# Handles BOTH prefill (n_groups = T//4) AND live 1-group decode append (n_groups = 1)!
#   from_raw=True:  takes raw BF16 [n_groups, 4, 128] -> mean-4 -> Gemma (1+w) k_layernorm
#                   -> group-start partial RoPE -> center -> Bures GK + H128 -> pack!
#   from_raw=False: takes pre-compressed BF16 [n_groups, 128] -> center -> Bures GK + H128 -> pack!
# =============================================================================

class IsoIndexPackKernel:
    def __init__(self, lsb_bits: int = 4, from_raw: bool = True):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)
        self.from_raw = bool(from_raw)

    @cute.jit
    def __call__(
        self, ptrs: tuple, n_groups: Int32, rms_eps: Float32, stream: cuda.CUstream
    ):
        # 1 warp (32 threads) per group, 4 warps (128 threads) per CTA!
        blocks = (n_groups + Int32(3)) // Int32(4)
        self.kernel(ptrs, n_groups, rms_eps).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, n_groups: Int32, rms_eps: Float32):
        (
            k_in,          # BF16: [n_groups, 4, 128] if from_raw else [n_groups, 128]
            group_pos,     # [n_groups] i64 (token start pos g*4 for RoPE; unused if not from_raw)
            slot_mapping,  # [n_groups] i32 (physical group slot = page*32 + off)
            k_norm_w,      # [128] f32 (Gemma 1+w weight; unused if not from_raw)
            rope_cos,      # [max_seq, 32] f32 (unused if not from_raw)
            rope_sin,      # [max_seq, 32] f32 (unused if not from_raw)
            mu_k_nope,     # [64] f32
            gk_rope,       # [64] f32
            gk_nope,       # [64, 64] f32 (symmetric)
            rad128,        # [128] f32
            sub_thresh,    # [4, (1<<lsb_bits)-1] f32
            msb_u8,        # [num_pages, 32, 32] u8
            lsb_u8,        # [num_pages, 32, 32 or 64] u8
            scale_s2,      # [num_pages, 32] f16
        ) = ptrs

        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g_idx = bid * Int32(4) + warp

        # SMEM: g_sm[4096] f32 (16 KB, cooperative v4 preload of symmetric GK_nope)
        #     + k_sm[512] f32 (2 KB) + sh_t[64] f32 (256 B)
        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        k_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
        n_sub_t = 4 * ((1 << self.lsb_bits) - 1)
        sh_t = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)

        g_sm_addr = smem_ptr_to_u32(g_sm.iterator)
        gk_base_ptr = gk_nope.toint()
        # Issue all 8 v4 loads of GK_nope cooperatively across 128 threads (2 overlapped waves of 4)
        for wave in cutlass.range_constexpr(2):
            off0 = Int32((wave * 4 + 0) * 512) + tid * Int32(4)
            off1 = Int32((wave * 4 + 1) * 512) + tid * Int32(4)
            off2 = Int32((wave * 4 + 2) * 512) + tid * Int32(4)
            off3 = Int32((wave * 4 + 3) * 512) + tid * Int32(4)
            a0, a1, a2, a3 = ld_global_nc_v4_f32(gk_base_ptr + off0.to(Int64) * Int64(4))
            b0, b1, b2, b3 = ld_global_nc_v4_f32(gk_base_ptr + off1.to(Int64) * Int64(4))
            c0, c1, c2, c3 = ld_global_nc_v4_f32(gk_base_ptr + off2.to(Int64) * Int64(4))
            d0, d1, d2, d3 = ld_global_nc_v4_f32(gk_base_ptr + off3.to(Int64) * Int64(4))
            st_shared_v4_f32(g_sm_addr + off0 * Int32(4), a0, a1, a2, a3)
            st_shared_v4_f32(g_sm_addr + off1 * Int32(4), b0, b1, b2, b3)
            st_shared_v4_f32(g_sm_addr + off2 * Int32(4), c0, c1, c2, c3)
            st_shared_v4_f32(g_sm_addr + off3 * Int32(4), d0, d1, d2, d3)
        if tid < Int32(n_sub_t):
            sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])
        cute.arch.sync_threads()

        # Warp-uniform guard (all 32 lanes in warp share g_idx!)
        if g_idx < n_groups:
            w_off = warp * Int32(128)
            # 1. Load & (if from_raw) mean-4 -> Gemma RMSNorm -> partial RoPE
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.from_raw):
                base = g_idx.to(Int64) * Int64(512)
                for r in cutlass.range_constexpr(4):
                    rb = base + Int64(r * 128)
                    v0 = v0 + Float32(k_in[rb + lane.to(Int64)])
                    v1 = v1 + Float32(k_in[rb + (lane + Int32(32)).to(Int64)])
                    v2 = v2 + Float32(k_in[rb + (lane + Int32(64)).to(Int64)])
                    v3 = v3 + Float32(k_in[rb + (lane + Int32(96)).to(Int64)])
                # Match HF: mean in fp32 -> round to bf16 -> fp32 RMSNorm (keep fp32, <1e-4 diff)
                v0 = v0 * Float32(0.25)
                v1 = v1 * Float32(0.25)
                v2 = v2 * Float32(0.25)
                v3 = v3 * Float32(0.25)
                ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                for sh in cutlass.range_constexpr(5):
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=16 >> sh)
                inv_rms = rsqrt_approx_ftz(ss * Float32(1.0 / 128.0) + rms_eps)
                v0 = v0 * inv_rms * (Float32(1.0) + Float32(k_norm_w[lane.to(Int64)]))
                v1 = v1 * inv_rms * (Float32(1.0) + Float32(k_norm_w[(lane + Int32(32)).to(Int64)]))
                v2 = v2 * inv_rms * (Float32(1.0) + Float32(k_norm_w[(lane + Int32(64)).to(Int64)]))
                v3 = v3 * inv_rms * (Float32(1.0) + Float32(k_norm_w[(lane + Int32(96)).to(Int64)]))
                # Partial RoPE on first 64 dims (pairs: lane, lane+32)
                gp = Int64(group_pos[g_idx.to(Int64)])
                c_r = Float32(rope_cos[gp * Int64(32) + lane.to(Int64)])
                s_r = Float32(rope_sin[gp * Int64(32) + lane.to(Int64)])
                rv0 = v0 * c_r - v1 * s_r
                rv1 = v1 * c_r + v0 * s_r
                v0, v1 = rv0, rv1
            else:
                base = g_idx.to(Int64) * Int64(128)
                v0 = Float32(k_in[base + lane.to(Int64)])
                v1 = Float32(k_in[base + (lane + Int32(32)).to(Int64)])
                v2 = Float32(k_in[base + (lane + Int32(64)).to(Int64)])
                v3 = Float32(k_in[base + (lane + Int32(96)).to(Int64)])

            # 2. Subtract mu_k_nope from NoPE dims [64..127] and store in warp's SMEM slice
            v2 = v2 - Float32(mu_k_nope[lane.to(Int64)])
            v3 = v3 - Float32(mu_k_nope[(lane + Int32(32)).to(Int64)])
            k_sm[w_off + Int32(64) + lane] = v2
            k_sm[w_off + Int32(96) + lane] = v3
            cute.arch.sync_warp()

            # 3. Apply Block Bures GK (RoPE diag + symmetric 64x64 GK_nope in SMEM) + Rademacher + FWHT-128
            r0 = v0 * Float32(gk_rope[lane.to(Int64)])
            r1 = v1 * Float32(gk_rope[(lane + Int32(32)).to(Int64)])
            n0, n1 = Float32(0.0), Float32(0.0)
            for k0 in cutlass.range_constexpr(16):
                k_base = k0 * 4
                kv0 = Float32(k_sm[w_off + Int32(64 + k_base + 0)])
                kv1 = Float32(k_sm[w_off + Int32(64 + k_base + 1)])
                kv2 = Float32(k_sm[w_off + Int32(64 + k_base + 2)])
                kv3 = Float32(k_sm[w_off + Int32(64 + k_base + 3)])
                n0 = (
                    n0
                    + kv0 * Float32(g_sm[Int32((k_base + 0) * 64) + lane])
                    + kv1 * Float32(g_sm[Int32((k_base + 1) * 64) + lane])
                    + kv2 * Float32(g_sm[Int32((k_base + 2) * 64) + lane])
                    + kv3 * Float32(g_sm[Int32((k_base + 3) * 64) + lane])
                )
                n1 = (
                    n1
                    + kv0 * Float32(g_sm[Int32((k_base + 0) * 64 + 32) + lane])
                    + kv1 * Float32(g_sm[Int32((k_base + 1) * 64 + 32) + lane])
                    + kv2 * Float32(g_sm[Int32((k_base + 2) * 64 + 32) + lane])
                    + kv3 * Float32(g_sm[Int32((k_base + 3) * 64 + 32) + lane])
                )

            r0 = r0 * Float32(rad128[lane.to(Int64)])
            r1 = r1 * Float32(rad128[(lane + Int32(32)).to(Int64)])
            n0 = n0 * Float32(rad128[(lane + Int32(64)).to(Int64)])
            n1 = n1 * Float32(rad128[(lane + Int32(96)).to(Int64)])

            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                p0 = cute.arch.shuffle_sync_bfly(r0, offset=off)
                p1 = cute.arch.shuffle_sync_bfly(r1, offset=off)
                p2 = cute.arch.shuffle_sync_bfly(n0, offset=off)
                p3 = cute.arch.shuffle_sync_bfly(n1, offset=off)
                r0 = p0 + r0 if ((lane & Int32(off)) == Int32(0)) else p0 - r0
                r1 = p1 + r1 if ((lane & Int32(off)) == Int32(0)) else p1 - r1
                n0 = p2 + n0 if ((lane & Int32(off)) == Int32(0)) else p2 - n0
                n1 = p3 + n1 if ((lane & Int32(off)) == Int32(0)) else p3 - n1
            a0, a1 = r0 + r1, r0 - r1
            a2, a3 = n0 + n1, n0 - n1
            y0 = (a0 + a2) * Float32(INV_SQRT_128)
            y1 = (a1 + a3) * Float32(INV_SQRT_128)
            y2 = (a0 - a2) * Float32(INV_SQRT_128)
            y3 = (a1 - a3) * Float32(INV_SQRT_128)

            # RMS scale s2 (clamped to finite FP16 range to prevent +Inf/NaN poisoning!)
            ss2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
            for sh in cutlass.range_constexpr(5):
                ss2 = ss2 + cute.arch.shuffle_sync_bfly(ss2, offset=16 >> sh)
            s2_f32 = fmin_f32(fmax_f32(sqrt_approx_ftz(ss2 * Float32(1.0 / 128.0)), Float32(1e-6)), Float32(65504.0))
            s2_f16 = s2_f32.to(Float16)
            inv_s2 = rcp_approx_ftz(s2_f16.to(Float32))

            # Store normalized y0..y3 into k_sm so lane `byte_idx` can pack exact 4 MMA-lane coords!
            k_sm[w_off + lane] = y0 * inv_s2
            k_sm[w_off + lane + Int32(32)] = y1 * inv_s2
            k_sm[w_off + lane + Int32(64)] = y2 * inv_s2
            k_sm[w_off + lane + Int32(96)] = y3 * inv_s2
            cute.arch.sync_warp()

            # Lane `lane` (0..31) owns MMA byte_idx `lane`:
            # d_base = (lane & 3)*32 + ((lane >> 4) & 1)*16 + ((lane >> 2) & 3)*4
            d_base = (lane & Int32(3)) * Int32(32) + ((lane >> Int32(4)) & Int32(1)) * Int32(16) + ((lane >> Int32(2)) & Int32(3)) * Int32(4)
            slot = Int64(slot_mapping[g_idx.to(Int64)])

            if slot >= Int64(0):
                if lane == Int32(0):
                    scale_s2[slot] = s2_f16

                msb_byte = Uint32(0)
                lsb_pack = Uint32(0)
                n_t = (1 << self.lsb_bits) - 1
                for q_i in cutlass.range_constexpr(4):
                    xv = Float32(k_sm[w_off + d_base + Int32(q_i)])
                    # Coarse 2-bit bin in {0, 1, 2, 3}
                    cb = Int32(0)
                    if xv >= Float32(-COARSE_EDGE):
                        cb = cb + Int32(1)
                    if xv >= Float32(0.0):
                        cb = cb + Int32(1)
                    if xv >= Float32(COARSE_EDGE):
                        cb = cb + Int32(1)
                    msb_byte = msb_byte | (cb.to(Uint32) << Uint32(q_i * 2))

                    # Fine lsb_bits bin inside cb via linear threshold count (3 or 15 compares in SMEM)
                    fb = Int32(0)
                    t_off = cb * Int32(n_t)
                    for tj in cutlass.range_constexpr(n_t):
                        if xv >= Float32(sh_t[t_off + Int32(tj)]):
                            fb = fb + Int32(1)
                    lsb_pack = lsb_pack | (fb.to(Uint32) << Uint32(q_i * self.lsb_bits))

                msb_u8[slot * Int64(32) + lane.to(Int64)] = msb_byte.to(Uint8)
                if cutlass.const_expr(self.lsb_bits == 4):
                    lsb_u8[slot * Int64(64) + (lane * Int32(2)).to(Int64)] = (lsb_pack & Uint32(0xFF)).to(Uint8)
                    lsb_u8[slot * Int64(64) + (lane * Int32(2) + Int32(1)).to(Int64)] = ((lsb_pack >> Uint32(8)) & Uint32(0xFF)).to(Uint8)
                else:
                    lsb_u8[slot * Int64(32) + lane.to(Int64)] = (lsb_pack & Uint32(0xFF)).to(Uint8)


# =============================================================================
# Shared Mixin for Prep + Online Decode Ring Commit & Closing-Group Pack
# Single source of truth shared by IsoIndexCommitAndPackKernel, IsoIndexPrepKernel,
# and horizontally fused IsoIndexCommitAndPrepKernel (eliminates kernel duplication).
# =============================================================================

class _IsoIndexCommitPrepMixin:
    @cute.jit
    def _run_commit_pack_cta(
        self,
        raw_index_key,          # [B, 128] BF16
        request_ids,            # [B] i64
        query_positions,        # [B] i64
        raw_state_slot_ids,     # [num_reqs] i64
        raw_k_ring,             # [max_slots, ring_cap, 128] BF16
        raw_logical_positions,  # [max_slots, ring_cap] i64
        raw_rope_positions,     # [max_slots, ring_cap] i64
        comp_block_table,       # [num_reqs, table_stride] i32
        k_norm_w,               # [128] f32
        rope_cos,               # [max_seq, 32] f32
        rope_sin,               # [max_seq, 32] f32
        mu_k_nope,              # [64] f32
        gk_rope,                # [64] f32
        gk_nope,                # [64, 64] f32 (strictly symmetric, 16B-aligned)
        rad128,                 # [128] f32
        sub_thresh,             # [4, (1<<lsb_bits)-1] f32
        msb_u8,                 # [num_pages, 32, 32] u8
        lsb_u8,                 # [num_pages, 32, 32 or 64] u8
        scale_s2,               # [num_pages, 32] f16
        cp_bid, tid, warp, lane,
        B, ring_cap, table_stride, rms_eps,
        g_sm, k_sm, sh_t, sh_close,
    ):
        b = cp_bid * Int32(4) + warp
        n_sub_t = 4 * ((1 << self.lsb_bits) - 1)

        # Phase 1: Commit raw_index_key into raw_k_ring and determine exact per-warp closing status.
        req_id = Int64(-1)
        pos = Int64(-1)
        state_slot = Int64(-1)
        page = Int64(-1)
        g_id = Int64(0)
        g_first = Int64(0)
        k0_bf = BFloat16(0.0)
        k1_bf = BFloat16(0.0)
        k2_bf = BFloat16(0.0)
        k3_bf = BFloat16(0.0)
        is_closing = Int32(0)

        if b < B:
            req_id = Int64(request_ids[b.to(Int64)])
            pos = Int64(query_positions[b.to(Int64)])
            if (req_id >= Int64(0)) & (pos >= Int64(0)):
                state_slot = Int64(raw_state_slot_ids[req_id])
                if state_slot >= Int64(0):
                    rk_base = b.to(Int64) * Int64(128)
                    k0_bf = BFloat16(raw_index_key[rk_base + lane.to(Int64)])
                    k1_bf = BFloat16(raw_index_key[rk_base + (lane + Int32(32)).to(Int64)])
                    k2_bf = BFloat16(raw_index_key[rk_base + (lane + Int32(64)).to(Int64)])
                    k3_bf = BFloat16(raw_index_key[rk_base + (lane + Int32(96)).to(Int64)])

                    cur_ring_slot = pos % ring_cap
                    ring_entry = state_slot * ring_cap + cur_ring_slot
                    ring_k_base = ring_entry * Int64(128)
                    raw_k_ring[ring_k_base + lane.to(Int64)] = k0_bf
                    raw_k_ring[ring_k_base + (lane + Int32(32)).to(Int64)] = k1_bf
                    raw_k_ring[ring_k_base + (lane + Int32(64)).to(Int64)] = k2_bf
                    raw_k_ring[ring_k_base + (lane + Int32(96)).to(Int64)] = k3_bf
                    if lane == Int32(0):
                        raw_logical_positions[ring_entry] = pos
                        raw_rope_positions[ring_entry] = pos

                    if ((pos + Int64(1)) & Int64(3)) == Int64(0):
                        g_id = pos // Int64(4)
                        g_first = pos - Int64(3)
                        page = Int64(comp_block_table[req_id * table_stride + (g_id // Int64(32))])
                        if page >= Int64(0):
                            is_closing = Int32(1)

        # Race-free per-warp closing reduction (1 writer per slot sh_close[0..3], single barrier).
        if lane == Int32(0):
            sh_close[warp] = is_closing
        cute.arch.sync_threads()

        any_closing = (
            Int32(sh_close[0])
            | Int32(sh_close[1])
            | Int32(sh_close[2])
            | Int32(sh_close[3])
        )

        # Phase 2: Only if >=1 warp in CTA closes a valid paged group, cooperatively load
        # GK_nope (16KB) & sub_thresh OVERLAPPED with closing warp's 3 prior ring entries + vectors!
        if any_closing != Int32(0):
            g_sm_addr = smem_ptr_to_u32(g_sm.iterator)
            gk_base_ptr = gk_nope.toint()
            for wave in cutlass.range_constexpr(2):
                off0 = Int32((wave * 4 + 0) * 512) + tid * Int32(4)
                off1 = Int32((wave * 4 + 1) * 512) + tid * Int32(4)
                off2 = Int32((wave * 4 + 2) * 512) + tid * Int32(4)
                off3 = Int32((wave * 4 + 3) * 512) + tid * Int32(4)
                a0, a1, a2, a3 = ld_global_nc_v4_f32(gk_base_ptr + off0.to(Int64) * Int64(4))
                b0, b1, b2, b3 = ld_global_nc_v4_f32(gk_base_ptr + off1.to(Int64) * Int64(4))
                c0, c1, c2, c3 = ld_global_nc_v4_f32(gk_base_ptr + off2.to(Int64) * Int64(4))
                d0, d1, d2, d3 = ld_global_nc_v4_f32(gk_base_ptr + off3.to(Int64) * Int64(4))
                st_shared_v4_f32(g_sm_addr + off0 * Int32(4), a0, a1, a2, a3)
                st_shared_v4_f32(g_sm_addr + off1 * Int32(4), b0, b1, b2, b3)
                st_shared_v4_f32(g_sm_addr + off2 * Int32(4), c0, c1, c2, c3)
                st_shared_v4_f32(g_sm_addr + off3 * Int32(4), d0, d1, d2, d3)
            if tid < Int32(n_sub_t):
                sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])

            # Overlap closing warp's ring + vector loads BEFORE sync_threads!
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            knw0, knw1, knw2, knw3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            c_r, s_r = Float32(0.0), Float32(0.0)
            mu0, mu1 = Float32(0.0), Float32(0.0)
            gkr0, gkr1 = Float32(0.0), Float32(0.0)
            rad0, rad1, rad2, rad3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if is_closing != Int32(0):
                knw0 = Float32(1.0) + Float32(k_norm_w[lane.to(Int64)])
                knw1 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(32)).to(Int64)])
                knw2 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(64)).to(Int64)])
                knw3 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(96)).to(Int64)])
                c_r = Float32(rope_cos[g_first * Int64(32) + lane.to(Int64)])
                s_r = Float32(rope_sin[g_first * Int64(32) + lane.to(Int64)])
                mu0 = Float32(mu_k_nope[lane.to(Int64)])
                mu1 = Float32(mu_k_nope[(lane + Int32(32)).to(Int64)])
                gkr0 = Float32(gk_rope[lane.to(Int64)])
                gkr1 = Float32(gk_rope[(lane + Int32(32)).to(Int64)])
                rad0 = Float32(rad128[lane.to(Int64)])
                rad1 = Float32(rad128[(lane + Int32(32)).to(Int64)])
                rad2 = Float32(rad128[(lane + Int32(64)).to(Int64)])
                rad3 = Float32(rad128[(lane + Int32(96)).to(Int64)])

                v0 = Float32(k0_bf)
                v1 = Float32(k1_bf)
                v2 = Float32(k2_bf)
                v3 = Float32(k3_bf)
                for r in cutlass.range_constexpr(3):
                    p_slot = (g_first + Int64(r)) % ring_cap
                    rb = (state_slot * ring_cap + p_slot) * Int64(128)
                    v0 = v0 + Float32(raw_k_ring[rb + lane.to(Int64)])
                    v1 = v1 + Float32(raw_k_ring[rb + (lane + Int32(32)).to(Int64)])
                    v2 = v2 + Float32(raw_k_ring[rb + (lane + Int32(64)).to(Int64)])
                    v3 = v3 + Float32(raw_k_ring[rb + (lane + Int32(96)).to(Int64)])
                v0 = v0 * Float32(0.25)
                v1 = v1 * Float32(0.25)
                v2 = v2 * Float32(0.25)
                v3 = v3 * Float32(0.25)

                ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                for sh in cutlass.range_constexpr(5):
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=16 >> sh)
                inv_rms = rsqrt_approx_ftz(ss * Float32(1.0 / 128.0) + rms_eps)
                v0 = v0 * inv_rms * knw0
                v1 = v1 * inv_rms * knw1
                v2 = v2 * inv_rms * knw2
                v3 = v3 * inv_rms * knw3

                rv0 = v0 * c_r - v1 * s_r
                rv1 = v1 * c_r + v0 * s_r
                v0, v1 = rv0, rv1

                w_off = warp * Int32(128)
                v2 = v2 - mu0
                v3 = v3 - mu1
                k_sm[w_off + Int32(64) + lane] = v2
                k_sm[w_off + Int32(96) + lane] = v3

            cute.arch.sync_threads()

            if is_closing != Int32(0):
                w_off = warp * Int32(128)
                r0 = v0 * gkr0
                r1 = v1 * gkr1
                n0, n1 = Float32(0.0), Float32(0.0)
                for k0 in cutlass.range_constexpr(16):
                    k_base = k0 * 4
                    kv0 = Float32(k_sm[w_off + Int32(64 + k_base + 0)])
                    kv1 = Float32(k_sm[w_off + Int32(64 + k_base + 1)])
                    kv2 = Float32(k_sm[w_off + Int32(64 + k_base + 2)])
                    kv3 = Float32(k_sm[w_off + Int32(64 + k_base + 3)])
                    n0 = (
                        n0
                        + kv0 * Float32(g_sm[Int32((k_base + 0) * 64) + lane])
                        + kv1 * Float32(g_sm[Int32((k_base + 1) * 64) + lane])
                        + kv2 * Float32(g_sm[Int32((k_base + 2) * 64) + lane])
                        + kv3 * Float32(g_sm[Int32((k_base + 3) * 64) + lane])
                    )
                    n1 = (
                        n1
                        + kv0 * Float32(g_sm[Int32((k_base + 0) * 64 + 32) + lane])
                        + kv1 * Float32(g_sm[Int32((k_base + 1) * 64 + 32) + lane])
                        + kv2 * Float32(g_sm[Int32((k_base + 2) * 64 + 32) + lane])
                        + kv3 * Float32(g_sm[Int32((k_base + 3) * 64 + 32) + lane])
                    )

                r0 = r0 * rad0
                r1 = r1 * rad1
                n0 = n0 * rad2
                n1 = n1 * rad3

                for sh in cutlass.range_constexpr(5):
                    off = 1 << sh
                    p0 = cute.arch.shuffle_sync_bfly(r0, offset=off)
                    p1 = cute.arch.shuffle_sync_bfly(r1, offset=off)
                    p2 = cute.arch.shuffle_sync_bfly(n0, offset=off)
                    p3 = cute.arch.shuffle_sync_bfly(n1, offset=off)
                    r0 = p0 + r0 if ((lane & Int32(off)) == Int32(0)) else p0 - r0
                    r1 = p1 + r1 if ((lane & Int32(off)) == Int32(0)) else p1 - r1
                    n0 = p2 + n0 if ((lane & Int32(off)) == Int32(0)) else p2 - n0
                    n1 = p3 + n1 if ((lane & Int32(off)) == Int32(0)) else p3 - n1
                a0, a1 = r0 + r1, r0 - r1
                a2, a3 = n0 + n1, n0 - n1
                y0 = (a0 + a2) * Float32(INV_SQRT_128)
                y1 = (a1 + a3) * Float32(INV_SQRT_128)
                y2 = (a0 - a2) * Float32(INV_SQRT_128)
                y3 = (a1 - a3) * Float32(INV_SQRT_128)

                ss2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
                for sh in cutlass.range_constexpr(5):
                    ss2 = ss2 + cute.arch.shuffle_sync_bfly(ss2, offset=16 >> sh)
                s2_f32 = fmin_f32(fmax_f32(sqrt_approx_ftz(ss2 * Float32(1.0 / 128.0)), Float32(1e-6)), Float32(65504.0))
                s2_f16 = s2_f32.to(Float16)
                inv_s2 = rcp_approx_ftz(s2_f16.to(Float32))

                k_sm[w_off + lane] = y0 * inv_s2
                k_sm[w_off + lane + Int32(32)] = y1 * inv_s2
                k_sm[w_off + lane + Int32(64)] = y2 * inv_s2
                k_sm[w_off + lane + Int32(96)] = y3 * inv_s2
                cute.arch.sync_warp()

                d_base = (lane & Int32(3)) * Int32(32) + ((lane >> Int32(4)) & Int32(1)) * Int32(16) + ((lane >> Int32(2)) & Int32(3)) * Int32(4)
                slot = page * Int64(32) + (g_id & Int64(31))
                if lane == Int32(0):
                    scale_s2[slot] = s2_f16

                msb_byte = Uint32(0)
                lsb_pack = Uint32(0)
                n_t = (1 << self.lsb_bits) - 1
                for q_i in cutlass.range_constexpr(4):
                    xv = Float32(k_sm[w_off + d_base + Int32(q_i)])
                    cb = Int32(0)
                    if xv >= Float32(-COARSE_EDGE):
                        cb = cb + Int32(1)
                    if xv >= Float32(0.0):
                        cb = cb + Int32(1)
                    if xv >= Float32(COARSE_EDGE):
                        cb = cb + Int32(1)
                    msb_byte = msb_byte | (cb.to(Uint32) << Uint32(q_i * 2))

                    fb = Int32(0)
                    t_off = cb * Int32(n_t)
                    for tj in cutlass.range_constexpr(n_t):
                        if xv >= Float32(sh_t[t_off + Int32(tj)]):
                            fb = fb + Int32(1)
                    lsb_pack = lsb_pack | (fb.to(Uint32) << Uint32(q_i * self.lsb_bits))

                msb_u8[slot * Int64(32) + lane.to(Int64)] = msb_byte.to(Uint8)
                if cutlass.const_expr(self.lsb_bits == 4):
                    lsb_u8[slot * Int64(64) + (lane * Int32(2)).to(Int64)] = (lsb_pack & Uint32(0xFF)).to(Uint8)
                    lsb_u8[slot * Int64(64) + (lane * Int32(2) + Int32(1)).to(Int64)] = ((lsb_pack >> Uint32(8)) & Uint32(0xFF)).to(Uint8)
                else:
                    lsb_u8[slot * Int64(32) + lane.to(Int64)] = (lsb_pack & Uint32(0xFF)).to(Uint8)

    @cute.jit
    def _run_prep_cta(
        self,
        q_in,          # [B, 4, 128] BF16 (raw pre-norm/RoPE if apply_norm_rope else post-norm/RoPE)
        q_positions,   # [B] i64 (for partial RoPE; unused if not apply_norm_rope)
        q_norm_w,      # [128] f32 (Gemma 1+w; unused if not apply_norm_rope)
        rope_cos,      # [max_seq, 32] f32
        rope_sin,      # [max_seq, 32] f32
        mu_k_nope,     # [64] f32
        gq_rope,       # [64] f32
        gq_nope,       # [64, 64] f32 (strictly symmetric, 16B-aligned)
        rad128,        # [128] f32
        q_tilde_out,   # [B, 4, 128] f32
        q_fp8_out,     # [B, 4, 128] u8
        q_meta_out,    # [B, 28] f32
        hist_L,        # [B, 1024] i32
        hist_U,        # [B, 1024] i32
        counters,      # [B, 2] i32
        b, tid, h, lane, rms_eps,
        g_sm, q_sm,
    ):
        # 1. Cooperative v4 preload of GQ_nope (16KB) overlapped with hist zeroing & vector loads.
        g_sm_addr = smem_ptr_to_u32(g_sm.iterator)
        gq_base_ptr = gq_nope.toint()
        for wave in cutlass.range_constexpr(2):
            off0 = Int32((wave * 4 + 0) * 512) + tid * Int32(4)
            off1 = Int32((wave * 4 + 1) * 512) + tid * Int32(4)
            off2 = Int32((wave * 4 + 2) * 512) + tid * Int32(4)
            off3 = Int32((wave * 4 + 3) * 512) + tid * Int32(4)
            a0, a1, a2, a3 = ld_global_nc_v4_f32(gq_base_ptr + off0.to(Int64) * Int64(4))
            b0, b1, b2, b3 = ld_global_nc_v4_f32(gq_base_ptr + off1.to(Int64) * Int64(4))
            c0, c1, c2, c3 = ld_global_nc_v4_f32(gq_base_ptr + off2.to(Int64) * Int64(4))
            d0, d1, d2, d3 = ld_global_nc_v4_f32(gq_base_ptr + off3.to(Int64) * Int64(4))
            st_shared_v4_f32(g_sm_addr + off0 * Int32(4), a0, a1, a2, a3)
            st_shared_v4_f32(g_sm_addr + off1 * Int32(4), b0, b1, b2, b3)
            st_shared_v4_f32(g_sm_addr + off2 * Int32(4), c0, c1, c2, c3)
            st_shared_v4_f32(g_sm_addr + off3 * Int32(4), d0, d1, d2, d3)

        hb = b.to(Int64) * Int64(HIST_BINS)
        for k in cutlass.range_constexpr(HIST_BINS // 128):
            idx = tid + Int32(k * 128)
            hist_L[hb + idx.to(Int64)] = Int32(0)
            hist_U[hb + idx.to(Int64)] = Int32(0)
        if tid < Int32(2):
            counters[b.to(Int64) * Int64(2) + tid.to(Int64)] = Int32(0)

        q_base = (b.to(Int64) * Int64(4) + h.to(Int64)) * Int64(128)
        v0 = Float32(q_in[q_base + lane.to(Int64)])
        v1 = Float32(q_in[q_base + (lane + Int32(32)).to(Int64)])
        v2 = Float32(q_in[q_base + (lane + Int32(64)).to(Int64)])
        v3 = Float32(q_in[q_base + (lane + Int32(96)).to(Int64)])
        mu0 = Float32(mu_k_nope[lane.to(Int64)])
        mu1 = Float32(mu_k_nope[(lane + Int32(32)).to(Int64)])
        gqr0 = Float32(gq_rope[lane.to(Int64)])
        gqr1 = Float32(gq_rope[(lane + Int32(32)).to(Int64)])
        rad0 = Float32(rad128[lane.to(Int64)])
        rad1 = Float32(rad128[(lane + Int32(32)).to(Int64)])
        rad2 = Float32(rad128[(lane + Int32(64)).to(Int64)])
        rad3 = Float32(rad128[(lane + Int32(96)).to(Int64)])

        if cutlass.const_expr(self.apply_norm_rope):
            qnw0 = Float32(1.0) + Float32(q_norm_w[lane.to(Int64)])
            qnw1 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(32)).to(Int64)])
            qnw2 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(64)).to(Int64)])
            qnw3 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(96)).to(Int64)])
            qp = Int64(q_positions[b.to(Int64)])
            c_r = Float32(rope_cos[qp * Int64(32) + lane.to(Int64)])
            s_r = Float32(rope_sin[qp * Int64(32) + lane.to(Int64)])
            ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
            for sh in cutlass.range_constexpr(5):
                ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=16 >> sh)
            inv_rms = rsqrt_approx_ftz(ss * Float32(1.0 / 128.0) + rms_eps)
            v0 = v0 * inv_rms * qnw0
            v1 = v1 * inv_rms * qnw1
            v2 = v2 * inv_rms * qnw2
            v3 = v3 * inv_rms * qnw3
            rv0 = v0 * c_r - v1 * s_r
            rv1 = v1 * c_r + v0 * s_r
            v0, v1 = rv0, rv1

        q_sm[h * Int32(128) + Int32(64) + lane] = v2
        q_sm[h * Int32(128) + Int32(96) + lane] = v3
        cute.arch.sync_threads()

        # Bias b_h = <q_nope, mu_k_nope>
        b_part = v2 * mu0 + v3 * mu1
        for sh in cutlass.range_constexpr(5):
            b_part = b_part + cute.arch.shuffle_sync_bfly(b_part, offset=16 >> sh)

        # Apply Block Bures GQ (symmetric, in SMEM -> 0 bank conflicts, 0 global loads!) + Rademacher + FWHT-128
        r0 = v0 * gqr0
        r1 = v1 * gqr1
        n0, n1 = Float32(0.0), Float32(0.0)
        for k0 in cutlass.range_constexpr(16):
            k_base = k0 * 4
            qv0 = Float32(q_sm[h * Int32(128) + Int32(64 + k_base + 0)])
            qv1 = Float32(q_sm[h * Int32(128) + Int32(64 + k_base + 1)])
            qv2 = Float32(q_sm[h * Int32(128) + Int32(64 + k_base + 2)])
            qv3 = Float32(q_sm[h * Int32(128) + Int32(64 + k_base + 3)])
            n0 = (
                n0
                + qv0 * Float32(g_sm[Int32((k_base + 0) * 64) + lane])
                + qv1 * Float32(g_sm[Int32((k_base + 1) * 64) + lane])
                + qv2 * Float32(g_sm[Int32((k_base + 2) * 64) + lane])
                + qv3 * Float32(g_sm[Int32((k_base + 3) * 64) + lane])
            )
            n1 = (
                n1
                + qv0 * Float32(g_sm[Int32((k_base + 0) * 64 + 32) + lane])
                + qv1 * Float32(g_sm[Int32((k_base + 1) * 64 + 32) + lane])
                + qv2 * Float32(g_sm[Int32((k_base + 2) * 64 + 32) + lane])
                + qv3 * Float32(g_sm[Int32((k_base + 3) * 64 + 32) + lane])
            )

        r0 = r0 * rad0
        r1 = r1 * rad1
        n0 = n0 * rad2
        n1 = n1 * rad3

        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            p0 = cute.arch.shuffle_sync_bfly(r0, offset=off)
            p1 = cute.arch.shuffle_sync_bfly(r1, offset=off)
            p2 = cute.arch.shuffle_sync_bfly(n0, offset=off)
            p3 = cute.arch.shuffle_sync_bfly(n1, offset=off)
            r0 = p0 + r0 if ((lane & Int32(off)) == Int32(0)) else p0 - r0
            r1 = p1 + r1 if ((lane & Int32(off)) == Int32(0)) else p1 - r1
            n0 = p2 + n0 if ((lane & Int32(off)) == Int32(0)) else p2 - n0
            n1 = p3 + n1 if ((lane & Int32(off)) == Int32(0)) else p3 - n1
        a0, a1 = r0 + r1, r0 - r1
        a2, a3 = n0 + n1, n0 - n1
        y0 = (a0 + a2) * Float32(INV_SQRT_128)
        y1 = (a1 + a3) * Float32(INV_SQRT_128)
        y2 = (a0 - a2) * Float32(INV_SQRT_128)
        y3 = (a1 - a3) * Float32(INV_SQRT_128)

        q_sm[h * Int32(128) + lane] = y0
        q_sm[h * Int32(128) + lane + Int32(32)] = y1
        q_sm[h * Int32(128) + lane + Int32(64)] = y2
        q_sm[h * Int32(128) + lane + Int32(96)] = y3

        q_tilde_out[q_base + lane.to(Int64)] = y0
        q_tilde_out[q_base + (lane + Int32(32)).to(Int64)] = y1
        q_tilde_out[q_base + (lane + Int32(64)).to(Int64)] = y2
        q_tilde_out[q_base + (lane + Int32(96)).to(Int64)] = y3

        am = fmax_f32(fmax_f32(fabs_f32(y0), fabs_f32(y1)), fmax_f32(fabs_f32(y2), fabs_f32(y3)))
        n2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
        for sh in cutlass.range_constexpr(5):
            am = fmax_f32(am, cute.arch.shuffle_sync_bfly(am, offset=16 >> sh))
            n2 = n2 + cute.arch.shuffle_sync_bfly(n2, offset=16 >> sh)
        sq = fmax_f32(am * Float32(1.0 / 448.0), Float32(1e-6))
        inv_sq = rcp_approx_ftz(sq)

        p01 = cvt_f32x2_to_e4m3x2_u32(y1 * inv_sq, y0 * inv_sq)
        p23 = cvt_f32x2_to_e4m3x2_u32(y3 * inv_sq, y2 * inv_sq)
        q_fp8_out[q_base + lane.to(Int64)] = (p01 & Uint32(0xFF)).to(Uint8)
        q_fp8_out[q_base + (lane + Int32(32)).to(Int64)] = ((p01 >> Uint32(8)) & Uint32(0xFF)).to(Uint8)
        q_fp8_out[q_base + (lane + Int32(64)).to(Int64)] = (p23 & Uint32(0xFF)).to(Uint8)
        q_fp8_out[q_base + (lane + Int32(96)).to(Int64)] = ((p23 >> Uint32(8)) & Uint32(0xFF)).to(Uint8)

        cute.arch.sync_threads()

        mb = b.to(Int64) * Int64(28)
        if lane == Int32(0):
            q_meta_out[mb + h.to(Int64)] = sq * Float32(1.0 / ALPHA_2B)
            q_meta_out[mb + Int64(4) + h.to(Int64)] = b_part
            q_meta_out[mb + Int64(8) + h.to(Int64)] = sqrt_approx_ftz(n2)
        for h2 in cutlass.range_constexpr(4):
            dot = (
                y0 * Float32(q_sm[Int32(h2 * 128) + lane])
                + y1 * Float32(q_sm[Int32(h2 * 128) + lane + Int32(32)])
                + y2 * Float32(q_sm[Int32(h2 * 128) + lane + Int32(64)])
                + y3 * Float32(q_sm[Int32(h2 * 128) + lane + Int32(96)])
            )
            for sh in cutlass.range_constexpr(5):
                dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=16 >> sh)
            if lane == Int32(0):
                q_meta_out[mb + Int64(12) + (h * Int32(4) + Int32(h2)).to(Int64)] = dot


# =============================================================================
# Kernel A2: IsoIndexCommitAndPackKernel (Drop-in Online Decode Ring Commit + Closing-Group Pack)
# Exact API & raw-ring layout match to `b12x.attention.qsa` (`commit_raw_ring` + `compress_completed_groups`):
#   1. Commits `raw_index_key[b]` into `raw_k_ring[state_slot, pos % ring_cap]` + position tags.
#   2. For any request where `(pos + 1) % 4 == 0`, reads the 3 prior keys from `raw_k_ring`,
#      computes mean-4 -> Gemma RMSNorm -> partial RoPE -> center -> Bures GK + H128 -> MMA-lane
#      2+4b/2+2b pack, and writes via `comp_block_table[req_id, group_id // 32]`!
# =============================================================================

class IsoIndexCommitAndPackKernel(_IsoIndexCommitPrepMixin):
    def __init__(self, lsb_bits: int = 4):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)

    @cute.jit
    def __call__(
        self, ptrs: tuple, B: Int32, ring_cap: Int64, table_stride: Int64,
        rms_eps: Float32, stream: cuda.CUstream,
    ):
        blocks = (B + Int32(3)) // Int32(4)
        self.kernel(ptrs, B, ring_cap, table_stride, rms_eps).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, B: Int32, ring_cap: Int64, table_stride: Int64, rms_eps: Float32):
        (
            raw_index_key, request_ids, query_positions, raw_state_slot_ids,
            raw_k_ring, raw_logical_positions, raw_rope_positions,
            comp_block_table, k_norm_w, rope_cos, rope_sin,
            mu_k_nope, gk_rope, gk_nope, rad128, sub_thresh,
            msb_u8, lsb_u8, scale_s2,
        ) = ptrs

        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        k_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
        sh_t = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        sh_close = alloc.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        self._run_commit_pack_cta(
            raw_index_key, request_ids, query_positions, raw_state_slot_ids,
            raw_k_ring, raw_logical_positions, raw_rope_positions,
            comp_block_table, k_norm_w, rope_cos, rope_sin,
            mu_k_nope, gk_rope, gk_nope, rad128, sub_thresh,
            msb_u8, lsb_u8, scale_s2,
            bid, tid, warp, lane,
            B, ring_cap, table_stride, rms_eps,
            g_sm, k_sm, sh_t, sh_close,
        )


# =============================================================================
# Kernel 0: IsoIndexPrepKernel (1 CTA/req, 128 threads = 4 warps = 1 warp/head)
# Fuses: optional Gemma (1+w) q_layernorm + partial RoPE -> bias_h -> Centered Bures GQ + H128
#        -> FP8 E4M3 quant -> 4x4 Gram -> zeroes hist_L, hist_U, counters!
# =============================================================================

class IsoIndexPrepKernel(_IsoIndexCommitPrepMixin):
    def __init__(self, apply_norm_rope: bool = True):
        self.apply_norm_rope = bool(apply_norm_rope)

    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, rms_eps: Float32, stream: cuda.CUstream):
        self.kernel(ptrs, rms_eps).launch(grid=(B, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple, rms_eps: Float32):
        (
            q_in, q_positions, q_norm_w, rope_cos, rope_sin,
            mu_k_nope, gq_rope, gq_nope, rad128,
            q_tilde_out, q_fp8_out, q_meta_out, hist_L, hist_U, counters,
        ) = ptrs

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h = tid // Int32(32)
        lane = tid % Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        q_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)

        self._run_prep_cta(
            q_in, q_positions, q_norm_w, rope_cos, rope_sin,
            mu_k_nope, gq_rope, gq_nope, rad128,
            q_tilde_out, q_fp8_out, q_meta_out, hist_L, hist_U, counters,
            b, tid, h, lane, rms_eps,
            g_sm, q_sm,
        )


# =============================================================================
# Kernel 0B: IsoIndexCommitAndPrepKernel (Horizontal CTA Fusion of Prep + CommitAndPack)
# Runs Prep on CTAs [0 .. B-1] and CommitAndPack on CTAs [B .. B + (B+3)//4 - 1]
# 100% CONCURRENTLY on separate SMs in 1 single launch (zero data dependency between them)!
# =============================================================================

class IsoIndexCommitAndPrepKernel(_IsoIndexCommitPrepMixin):
    def __init__(self, lsb_bits: int = 4, apply_norm_rope: bool = True):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)
        self.apply_norm_rope = bool(apply_norm_rope)

    @cute.jit
    def __call__(
        self, prep_ptrs: tuple, cp_ptrs: tuple, B: Int32, ring_cap: Int64,
        table_stride: Int64, rms_eps: Float32, stream: cuda.CUstream,
    ):
        total_blocks = B + (B + Int32(3)) // Int32(4)
        self.kernel(prep_ptrs, cp_ptrs, B, ring_cap, table_stride, rms_eps).launch(
            grid=(total_blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, prep_ptrs: tuple, cp_ptrs: tuple, B: Int32, ring_cap: Int64,
        table_stride: Int64, rms_eps: Float32,
    ):
        (
            q_in, q_positions, q_norm_w, rope_cos, rope_sin,
            mu_k_nope, gq_rope, gq_nope, rad128,
            q_tilde_out, q_fp8_out, q_meta_out, hist_L, hist_U, counters,
        ) = prep_ptrs
        (
            raw_index_key, request_ids, raw_state_slot_ids,
            raw_k_ring, raw_logical_positions, raw_rope_positions,
            comp_block_table, k_norm_w, gk_rope, gk_nope, sub_thresh,
            msb_u8, lsb_u8, scale_s2,
        ) = cp_ptrs

        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        k_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
        sh_t = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        sh_close = alloc.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        if bid < B:
            self._run_prep_cta(
                q_in, q_positions, q_norm_w, rope_cos, rope_sin,
                mu_k_nope, gq_rope, gq_nope, rad128,
                q_tilde_out, q_fp8_out, q_meta_out, hist_L, hist_U, counters,
                bid, tid, warp, lane, rms_eps,
                g_sm, k_sm,
            )
        else:
            self._run_commit_pack_cta(
                raw_index_key, request_ids, q_positions, raw_state_slot_ids,
                raw_k_ring, raw_logical_positions, raw_rope_positions,
                comp_block_table, k_norm_w, rope_cos, rope_sin,
                mu_k_nope, gk_rope, gk_nope, rad128, sub_thresh,
                msb_u8, lsb_u8, scale_s2,
                bid - B, tid, warp, lane,
                B, ring_cap, table_stride, rms_eps,
                g_sm, k_sm, sh_t, sh_close,
            )


# =============================================================================
# Kernel 1: IsoIndexPass1Kernel (Ragged-Aware Paged 2-bit FP8-MMA + Bachelier-Stein + Histogram)
# =============================================================================

class IsoIndexPass1Kernel:
    @cute.jit
    def __call__(
        self, ptrs: tuple, B: Int32, lu_stride: Int64, table_stride: Int64,
        ctas_per_req: Int32, z_param: Float32, stream: cuda.CUstream,
    ):
        self.kernel(ptrs, lu_stride, table_stride, ctas_per_req, z_param).launch(
            grid=(ctas_per_req, B, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, ptrs: tuple, lu_stride: Int64, table_stride: Int64,
        ctas_per_req: Int32, z_param: Float32,
    ):
        (
            q_fp8_u32, q_meta, msb_u32, scale_s2, comp_bt,
            request_ids, query_positions, sequence_lengths, lu_scratch, hist_L, hist_U,
        ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        # Per-query row `b` maps to request `req_id = request_ids[b]` (matches b12x Stage-2!)
        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GROUP_SIZE)).to(Int32)
        lu_cap = lu_stride.to(Int32)
        if G_b > lu_cap:
            G_b = lu_cap

        # CTA-uniform early exit when G_b <= BUDGET_GROUPS or this CTA has no work!
        if (G_b > Int32(BUDGET_GROUPS)) & (bid * Int32(64) < G_b):
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            t_row = lane // Int32(4)
            t_col = lane % Int32(4)

            alloc = cutlass.memory.SmemAllocator()
            sh_L = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
            sh_U = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
            sh_L_addr = smem_ptr_to_u32(sh_L.iterator)
            sh_U_addr = smem_ptr_to_u32(sh_U.iterator)

            for k in cutlass.range_constexpr(HIST_BINS // 128):
                idx = tid + Int32(k * 128)
                sh_L[idx] = Int32(0)
                sh_U[idx] = Int32(0)
            cute.arch.sync_threads()

            mb = b.to(Int64) * Int64(28)
            sq0 = Float32(q_meta[mb + Int64(0)])
            sq1 = Float32(q_meta[mb + Int64(1)])
            sq2 = Float32(q_meta[mb + Int64(2)])
            sq3 = Float32(q_meta[mb + Int64(3)])
            bi0 = Float32(q_meta[mb + Int64(4)])
            bi1 = Float32(q_meta[mb + Int64(5)])
            bi2 = Float32(q_meta[mb + Int64(6)])
            bi3 = Float32(q_meta[mb + Int64(7)])
            qn0 = Float32(q_meta[mb + Int64(8)])
            qn1 = Float32(q_meta[mb + Int64(9)])
            qn2 = Float32(q_meta[mb + Int64(10)])
            qn3 = Float32(q_meta[mb + Int64(11)])
            g00 = Float32(q_meta[mb + Int64(12)])
            g01 = Float32(q_meta[mb + Int64(13)])
            g02 = Float32(q_meta[mb + Int64(14)])
            g03 = Float32(q_meta[mb + Int64(15)])
            g11 = Float32(q_meta[mb + Int64(17)])
            g12 = Float32(q_meta[mb + Int64(18)])
            g13 = Float32(q_meta[mb + Int64(19)])
            g22 = Float32(q_meta[mb + Int64(22)])
            g23 = Float32(q_meta[mb + Int64(23)])
            g33 = Float32(q_meta[mb + Int64(27)])

            b0_0, b1_0 = Uint32(0), Uint32(0)
            b0_1, b1_1 = Uint32(0), Uint32(0)
            b0_2, b1_2 = Uint32(0), Uint32(0)
            b0_3, b1_3 = Uint32(0), Uint32(0)
            if t_row < Int32(4):
                qb = (b.to(Int64) * Int64(4) + t_row.to(Int64)) * Int64(32)
                tc64 = t_col.to(Int64)
                b0_0 = Uint32(q_fp8_u32[qb + Int64(0) + tc64])
                b1_0 = Uint32(q_fp8_u32[qb + Int64(4) + tc64])
                b0_1 = Uint32(q_fp8_u32[qb + Int64(8) + tc64])
                b1_1 = Uint32(q_fp8_u32[qb + Int64(12) + tc64])
                b0_2 = Uint32(q_fp8_u32[qb + Int64(16) + tc64])
                b1_2 = Uint32(q_fp8_u32[qb + Int64(20) + tc64])
                b0_3 = Uint32(q_fp8_u32[qb + Int64(24) + tc64])
                b1_3 = Uint32(q_fp8_u32[qb + Int64(28) + tc64])

            bt_row = req_id * table_stride
            lu_row = b.to(Int64) * lu_stride
            msb_base_ptr = msb_u32.toint()
            step = ctas_per_req * Int32(64)
            base_g = bid * Int32(64) + warp * Int32(16)
            zero_L = Int32(0)
            zero_U = Int32(0)
            t_col64 = t_col.to(Int64)

            while base_g < G_b:
                g0 = base_g + t_row
                g1 = g0 + Int32(8)

                page = Int64(comp_bt[bt_row + (base_g // Int32(32)).to(Int64)])
                p_off0 = (g0 & Int32(31)).to(Int64)
                p_off1 = (g1 & Int32(31)).to(Int64)
                p_base = page * Int64(32)

                w0_lo, w0_hi = Uint32(0), Uint32(0)
                w1_lo, w1_hi = Uint32(0), Uint32(0)
                if (g0 < G_b) & (page >= Int64(0)):
                    m0 = (p_base + p_off0) * Int64(8)
                    w0_lo = ld_global_cs_u32(msb_base_ptr + (m0 + t_col64) * Int64(4))
                    w0_hi = ld_global_cs_u32(msb_base_ptr + (m0 + Int64(4) + t_col64) * Int64(4))
                if (g1 < G_b) & (page >= Int64(0)):
                    m1 = (p_base + p_off1) * Int64(8)
                    w1_lo = ld_global_cs_u32(msb_base_ptr + (m1 + t_col64) * Int64(4))
                    w1_hi = ld_global_cs_u32(msb_base_ptr + (m1 + Int64(4) + t_col64) * Int64(4))

                # Only t_col < 2 owns a group in the epilogue -> 4x fewer scale_s2 global loads!
                s_own = Float32(0.0)
                g_own = g0 if t_col == Int32(0) else g1
                if (t_col < Int32(2)) & (g_own < G_b) & (page >= Int64(0)):
                    p_off_own = p_off0 if t_col == Int32(0) else p_off1
                    s_own = Float32(scale_s2[p_base + p_off_own])

                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                a0 = unpack_2bx4_to_fp8x4(w0_lo & Uint32(0xFF))
                a1 = unpack_2bx4_to_fp8x4(w1_lo & Uint32(0xFF))
                a2 = unpack_2bx4_to_fp8x4(w0_hi & Uint32(0xFF))
                a3 = unpack_2bx4_to_fp8x4(w1_hi & Uint32(0xFF))
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0)

                a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(8)) & Uint32(0xFF))
                a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(8)) & Uint32(0xFF))
                a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(8)) & Uint32(0xFF))
                a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(8)) & Uint32(0xFF))
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_1, b1_1)

                a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(16)) & Uint32(0xFF))
                a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(16)) & Uint32(0xFF))
                a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(16)) & Uint32(0xFF))
                a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(16)) & Uint32(0xFF))
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_2, b1_2)

                a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(24)) & Uint32(0xFF))
                a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(24)) & Uint32(0xFF))
                a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(24)) & Uint32(0xFF))
                a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(24)) & Uint32(0xFF))
                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_3, b1_3)

                partner = lane ^ Int32(1)
                p_d0 = cute.arch.shuffle_sync(d0, partner)
                p_d1 = cute.arch.shuffle_sync(d1, partner)
                p_d2 = cute.arch.shuffle_sync(d2, partner)
                p_d3 = cute.arch.shuffle_sync(d3, partner)

                if t_col < Int32(2):
                    if g_own < G_b:
                        r_h0 = d0 if t_col == Int32(0) else p_d2
                        r_h1 = d1 if t_col == Int32(0) else p_d3
                        r_h2 = p_d0 if t_col == Int32(0) else d2
                        r_h3 = p_d1 if t_col == Int32(0) else d3

                        mu0 = r_h0 * (s_own * sq0) + bi0
                        mu1 = r_h1 * (s_own * sq1) + bi1
                        mu2 = r_h2 * (s_own * sq2) + bi2
                        mu3 = r_h3 * (s_own * sq3) + bi3

                        e_own = Float32(DERIVED_E2_RATIO) * s_own
                        sig0 = fmax_f32(e_own * qn0, Float32(1e-6))
                        sig1 = fmax_f32(e_own * qn1, Float32(1e-6))
                        sig2 = fmax_f32(e_own * qn2, Float32(1e-6))
                        sig3 = fmax_f32(e_own * qn3, Float32(1e-6))

                        phi0, Phi0 = fast_phi_Phi(mu0 * rcp_approx_ftz(sig0))
                        phi1, Phi1 = fast_phi_Phi(mu1 * rcp_approx_ftz(sig1))
                        phi2, Phi2 = fast_phi_Phi(mu2 * rcp_approx_ftz(sig2))
                        phi3, Phi3 = fast_phi_Phi(mu3 * rcp_approx_ftz(sig3))

                        m1d0 = mu0 * Phi0 + sig0 * phi0
                        m1d1 = mu1 * Phi1 + sig1 * phi1
                        m1d2 = mu2 * Phi2 + sig2 * phi2
                        m1d3 = mu3 * Phi3 + sig3 * phi3
                        I_bach = (m1d0 + m1d1 + m1d2 + m1d3) * Float32(INV_SQRT_128)

                        g_quad = (
                            g00 * Phi0 * Phi0 + g11 * Phi1 * Phi1 + g22 * Phi2 * Phi2 + g33 * Phi3 * Phi3
                            + Float32(2.0) * (
                                g01 * Phi0 * Phi1 + g02 * Phi0 * Phi2 + g03 * Phi0 * Phi3
                                + g12 * Phi1 * Phi2 + g13 * Phi1 * Phi3 + g23 * Phi2 * Phi3
                            )
                        )
                        v0 = fmax_f32((mu0 * mu0 + sig0 * sig0) * Phi0 + mu0 * sig0 * phi0 - m1d0 * m1d0, Float32(0.0))
                        v1 = fmax_f32((mu1 * mu1 + sig1 * sig1) * Phi1 + mu1 * sig1 * phi1 - m1d1 * m1d1, Float32(0.0))
                        v2 = fmax_f32((mu2 * mu2 + sig2 * sig2) * Phi2 + mu2 * sig2 * phi2 - m1d2 * m1d2, Float32(0.0))
                        v3 = fmax_f32((mu3 * mu3 + sig3 * sig3) * Phi3 + mu3 * sig3 * phi3 - m1d3 * m1d3, Float32(0.0))
                        beta_sq = (
                            fmax_f32(v0 - (sig0 * Phi0) * (sig0 * Phi0), Float32(0.0))
                            + fmax_f32(v1 - (sig1 * Phi1) * (sig1 * Phi1), Float32(0.0))
                            + fmax_f32(v2 - (sig2 * Phi2) * (sig2 * Phi2), Float32(0.0))
                            + fmax_f32(v3 - (sig3 * Phi3) * (sig3 * Phi3), Float32(0.0))
                        )
                        var_tot = fmax_f32(
                            (e_own * e_own * fmax_f32(g_quad, Float32(0.0)) + beta_sq) * Float32(1.0 / 128.0),
                            Float32(1e-12),
                        )
                        sig_k = sqrt_approx_ftz(var_tot)

                        # Clamp to finite FP16 range [0, 65504] to prevent +Inf saturation (Audit M6!)
                        L_n = fmin_f32(fmax_f32(I_bach - z_param * sig_k, Float32(0.0)), Float32(65504.0))
                        U_n = fmin_f32(fmax_f32(I_bach + z_param * sig_k, Float32(0.0)), Float32(65504.0))

                        lu_scratch[lu_row + g_own.to(Int64)] = pack_f32x2_to_half2(L_n, U_n)

                        bL = f32_to_hist_bin(L_n)
                        bU = f32_to_hist_bin(U_n)
                        if bL == Int32(0):
                            zero_L = zero_L + Int32(1)
                        else:
                            red_add_shared_i32(sh_L_addr + bL * Int32(4), Int32(1))
                        if bU == Int32(0):
                            zero_U = zero_U + Int32(1)
                        else:
                            red_add_shared_i32(sh_U_addr + bU * Int32(4), Int32(1))

                base_g = base_g + step

            # Fold warp's register-accumulated bin-0 counts into sh_L[0] / sh_U[0] once!
            for sh in cutlass.range_constexpr(5):
                zero_L = zero_L + cute.arch.shuffle_sync_bfly(zero_L, offset=16 >> sh)
                zero_U = zero_U + cute.arch.shuffle_sync_bfly(zero_U, offset=16 >> sh)
            if lane == Int32(0):
                if zero_L > Int32(0):
                    red_add_shared_i32(sh_L_addr, zero_L)
                if zero_U > Int32(0):
                    red_add_shared_i32(sh_U_addr, zero_U)

            cute.arch.sync_threads()
            hb = b.to(Int64) * Int64(HIST_BINS)
            hL_base = hist_L.toint() + hb * Int64(4)
            hU_base = hist_U.toint() + hb * Int64(4)
            for k in cutlass.range_constexpr(HIST_BINS // 128):
                idx = tid + Int32(k * 128)
                vL = Int32(sh_L[idx])
                vU = Int32(sh_U[idx])
                if vL > Int32(0):
                    red_add_global_i32(hL_base + idx.to(Int64) * Int64(4), vL)
                if vU > Int32(0):
                    red_add_global_i32(hU_base + idx.to(Int64) * Int64(4), vU)


# =============================================================================
# Kernel 1B: IsoIndexPass1QuadKernel (Prefill 4-Query / 2-Pair Key-Reuse Tiling)
# Loads comp_bt + msb_u32 + scale_s2 and runs 16x prmt.b32 unpack ONCE per 4 queries
# (2 pairs of mma_m16n8k32_f32_e4m3), exact 1-wave (2 CTAs/SM = 376 CTAs on SM120).
# 100% bit-exact to IsoIndexPass1Kernel & general for arbitrary/ragged request_ids!
# =============================================================================

class IsoIndexPass1QuadKernel:
    @cute.jit
    def __call__(
        self, ptrs: tuple, B: Int32, lu_stride: Int64, table_stride: Int64,
        ctas_per_quad: Int32, z_param: Float32, stream: cuda.CUstream,
    ):
        num_quads = (B + Int32(3)) // Int32(4)
        self.kernel(ptrs, B, lu_stride, table_stride, ctas_per_quad, z_param).launch(
            grid=(ctas_per_quad, num_quads, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def _epilogue_pair(
        self,
        d0, d1, d2, d3, s_own, g_own, G_my,
        is_g1, lane, z_param, sh_qm, qm_idx_off,
        lu_scratch, lu_row_my, sh_L_addr, sh_U_addr, sh_off,
        zero_L, zero_U,
    ):
        partner = lane ^ Int32(1)
        p_d0 = cute.arch.shuffle_sync(d0, partner)
        p_d1 = cute.arch.shuffle_sync(d1, partner)
        p_d2 = cute.arch.shuffle_sync(d2, partner)
        p_d3 = cute.arch.shuffle_sync(d3, partner)

        if g_own < G_my:
            r_h0 = d0 if is_g1 == Int32(0) else p_d2
            r_h1 = d1 if is_g1 == Int32(0) else p_d3
            r_h2 = p_d0 if is_g1 == Int32(0) else d2
            r_h3 = p_d1 if is_g1 == Int32(0) else d3

            e_own = Float32(DERIVED_E2_RATIO) * s_own

            mu = r_h0 * (s_own * Float32(sh_qm[qm_idx_off + Int32(0)])) + Float32(sh_qm[qm_idx_off + Int32(4)])
            sig = fmax_f32(e_own * Float32(sh_qm[qm_idx_off + Int32(8)]), Float32(1e-6))
            phi, Phi0 = fast_phi_Phi(mu * rcp_approx_ftz(sig))
            m1d = mu * Phi0 + sig * phi
            I_sum = m1d
            vv = fmax_f32((mu * mu + sig * sig) * Phi0 + mu * sig * phi - m1d * m1d, Float32(0.0))
            beta_sq = fmax_f32(vv - (sig * Phi0) * (sig * Phi0), Float32(0.0))

            mu = r_h1 * (s_own * Float32(sh_qm[qm_idx_off + Int32(1)])) + Float32(sh_qm[qm_idx_off + Int32(5)])
            sig = fmax_f32(e_own * Float32(sh_qm[qm_idx_off + Int32(9)]), Float32(1e-6))
            phi, Phi1 = fast_phi_Phi(mu * rcp_approx_ftz(sig))
            m1d = mu * Phi1 + sig * phi
            I_sum = I_sum + m1d
            vv = fmax_f32((mu * mu + sig * sig) * Phi1 + mu * sig * phi - m1d * m1d, Float32(0.0))
            beta_sq = beta_sq + fmax_f32(vv - (sig * Phi1) * (sig * Phi1), Float32(0.0))

            mu = r_h2 * (s_own * Float32(sh_qm[qm_idx_off + Int32(2)])) + Float32(sh_qm[qm_idx_off + Int32(6)])
            sig = fmax_f32(e_own * Float32(sh_qm[qm_idx_off + Int32(10)]), Float32(1e-6))
            phi, Phi2 = fast_phi_Phi(mu * rcp_approx_ftz(sig))
            m1d = mu * Phi2 + sig * phi
            I_sum = I_sum + m1d
            vv = fmax_f32((mu * mu + sig * sig) * Phi2 + mu * sig * phi - m1d * m1d, Float32(0.0))
            beta_sq = beta_sq + fmax_f32(vv - (sig * Phi2) * (sig * Phi2), Float32(0.0))

            mu = r_h3 * (s_own * Float32(sh_qm[qm_idx_off + Int32(3)])) + Float32(sh_qm[qm_idx_off + Int32(7)])
            sig = fmax_f32(e_own * Float32(sh_qm[qm_idx_off + Int32(11)]), Float32(1e-6))
            phi, Phi3 = fast_phi_Phi(mu * rcp_approx_ftz(sig))
            m1d = mu * Phi3 + sig * phi
            I_sum = I_sum + m1d
            vv = fmax_f32((mu * mu + sig * sig) * Phi3 + mu * sig * phi - m1d * m1d, Float32(0.0))
            beta_sq = beta_sq + fmax_f32(vv - (sig * Phi3) * (sig * Phi3), Float32(0.0))

            I_bach = I_sum * Float32(INV_SQRT_128)
            g_quad = (
                Float32(sh_qm[qm_idx_off + Int32(12)]) * Phi0 * Phi0
                + Float32(sh_qm[qm_idx_off + Int32(13)]) * Phi1 * Phi1
                + Float32(sh_qm[qm_idx_off + Int32(14)]) * Phi2 * Phi2
                + Float32(sh_qm[qm_idx_off + Int32(15)]) * Phi3 * Phi3
                + Float32(2.0) * (
                    Float32(sh_qm[qm_idx_off + Int32(16)]) * Phi0 * Phi1
                    + Float32(sh_qm[qm_idx_off + Int32(17)]) * Phi0 * Phi2
                    + Float32(sh_qm[qm_idx_off + Int32(18)]) * Phi0 * Phi3
                    + Float32(sh_qm[qm_idx_off + Int32(19)]) * Phi1 * Phi2
                    + Float32(sh_qm[qm_idx_off + Int32(20)]) * Phi1 * Phi3
                    + Float32(sh_qm[qm_idx_off + Int32(21)]) * Phi2 * Phi3
                )
            )
            var_tot = fmax_f32(
                (e_own * e_own * fmax_f32(g_quad, Float32(0.0)) + beta_sq) * Float32(1.0 / 128.0),
                Float32(1e-12),
            )
            sig_k = sqrt_approx_ftz(var_tot)

            L_n = fmin_f32(fmax_f32(I_bach - z_param * sig_k, Float32(0.0)), Float32(65504.0))
            U_n = fmin_f32(fmax_f32(I_bach + z_param * sig_k, Float32(0.0)), Float32(65504.0))

            lu_scratch[lu_row_my + g_own.to(Int64)] = pack_f32x2_to_half2(L_n, U_n)

            bL = f32_to_hist_bin(L_n)
            bU = f32_to_hist_bin(U_n)
            if bL == Int32(0):
                zero_L = zero_L + Int32(1)
            else:
                red_add_shared_i32(sh_L_addr + (sh_off + bL) * Int32(4), Int32(1))
            if bU == Int32(0):
                zero_U = zero_U + Int32(1)
            else:
                red_add_shared_i32(sh_U_addr + (sh_off + bU) * Int32(4), Int32(1))
        return zero_L, zero_U

    @cute.kernel
    def kernel(
        self, ptrs: tuple, B: Int32, lu_stride: Int64, table_stride: Int64,
        ctas_per_quad: Int32, z_param: Float32,
    ):
        (
            q_fp8_u32, q_meta, msb_u32, scale_s2, comp_bt,
            request_ids, query_positions, sequence_lengths, lu_scratch, hist_L, hist_U,
        ) = ptrs

        bid, quad_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        b0 = quad_idx * Int32(4)
        b1 = b0 + Int32(1)
        b2 = b0 + Int32(2)
        b3 = b0 + Int32(3)

        lu_cap = lu_stride.to(Int32)
        r0, G0_all = Int64(-1), Int32(0)
        r1, G1_all = Int64(-1), Int32(0)
        r2, G2_all = Int64(-1), Int32(0)
        r3, G3_all = Int64(-1), Int32(0)
        if b0 < B:
            r0 = Int64(request_ids[b0.to(Int64)])
            qc = Int64(query_positions[b0.to(Int64)]) + Int64(1)
            sl = Int64(sequence_lengths[r0])
            gt = ((qc if qc < sl else sl) // Int64(GROUP_SIZE)).to(Int32)
            if gt > lu_cap:
                gt = lu_cap
            G0_all = gt if gt > Int32(BUDGET_GROUPS) else Int32(0)
        if b1 < B:
            r1 = Int64(request_ids[b1.to(Int64)])
            qc = Int64(query_positions[b1.to(Int64)]) + Int64(1)
            sl = Int64(sequence_lengths[r1])
            gt = ((qc if qc < sl else sl) // Int64(GROUP_SIZE)).to(Int32)
            if gt > lu_cap:
                gt = lu_cap
            G1_all = gt if gt > Int32(BUDGET_GROUPS) else Int32(0)
        if b2 < B:
            r2 = Int64(request_ids[b2.to(Int64)])
            qc = Int64(query_positions[b2.to(Int64)]) + Int64(1)
            sl = Int64(sequence_lengths[r2])
            gt = ((qc if qc < sl else sl) // Int64(GROUP_SIZE)).to(Int32)
            if gt > lu_cap:
                gt = lu_cap
            G2_all = gt if gt > Int32(BUDGET_GROUPS) else Int32(0)
        if b3 < B:
            r3 = Int64(request_ids[b3.to(Int64)])
            qc = Int64(query_positions[b3.to(Int64)]) + Int64(1)
            sl = Int64(sequence_lengths[r3])
            gt = ((qc if qc < sl else sl) // Int64(GROUP_SIZE)).to(Int32)
            if gt > lu_cap:
                gt = lu_cap
            G3_all = gt if gt > Int32(BUDGET_GROUPS) else Int32(0)

        G_m01 = G0_all if G0_all >= G1_all else G1_all
        G_m23 = G2_all if G2_all >= G3_all else G3_all
        G_max = G_m01 if G_m01 >= G_m23 else G_m23

        if (G_max > Int32(0)) & (bid * Int32(128) < G_max):
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            t_row = lane // Int32(4)
            t_col = lane % Int32(4)
            is_g1 = t_col & Int32(1)
            is_q1 = t_col >> Int32(1)
            b_my0 = b0 if is_q1 == Int32(0) else b1
            b_my1 = b2 if is_q1 == Int32(0) else b3
            lu_row0 = b_my0.to(Int64) * lu_stride
            lu_row1 = b_my1.to(Int64) * lu_stride
            sh_off0 = is_q1 * Int32(HIST_BINS)
            sh_off1 = (Int32(2) + is_q1) * Int32(HIST_BINS)
            qm_idx0 = is_q1 * Int32(24)
            qm_idx1 = (Int32(2) + is_q1) * Int32(24)
            msb_base_ptr = msb_u32.toint()
            step = ctas_per_quad * Int32(128)
            t_col64 = t_col.to(Int64)
            s_src_lane = lane & Int32(29)

            alloc = cutlass.memory.SmemAllocator()
            sh_L = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS * 4,)), byte_alignment=16)
            sh_U = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS * 4,)), byte_alignment=16)
            sh_qm = alloc.allocate_tensor(Float32, cute.make_layout((96,)), byte_alignment=16)
            sh_L_addr = smem_ptr_to_u32(sh_L.iterator)
            sh_U_addr = smem_ptr_to_u32(sh_U.iterator)

            if tid < Int32(4):
                q_bi = b0 if tid == Int32(0) else (b1 if tid == Int32(1) else (b2 if tid == Int32(2) else b3))
                q_ga = G0_all if tid == Int32(0) else (G1_all if tid == Int32(1) else (G2_all if tid == Int32(2) else G3_all))
                if q_ga > Int32(0):
                    q_mb = q_bi.to(Int64) * Int64(28)
                    q_dst = tid * Int32(24)
                    for ii_m in cutlass.range_constexpr(12):
                        sh_qm[q_dst + Int32(ii_m)] = Float32(q_meta[q_mb + Int64(ii_m)])
                    sh_qm[q_dst + Int32(12)] = Float32(q_meta[q_mb + Int64(12)])
                    sh_qm[q_dst + Int32(13)] = Float32(q_meta[q_mb + Int64(17)])
                    sh_qm[q_dst + Int32(14)] = Float32(q_meta[q_mb + Int64(22)])
                    sh_qm[q_dst + Int32(15)] = Float32(q_meta[q_mb + Int64(27)])
                    sh_qm[q_dst + Int32(16)] = Float32(q_meta[q_mb + Int64(13)])
                    sh_qm[q_dst + Int32(17)] = Float32(q_meta[q_mb + Int64(14)])
                    sh_qm[q_dst + Int32(18)] = Float32(q_meta[q_mb + Int64(15)])
                    sh_qm[q_dst + Int32(19)] = Float32(q_meta[q_mb + Int64(18)])
                    sh_qm[q_dst + Int32(20)] = Float32(q_meta[q_mb + Int64(19)])
                    sh_qm[q_dst + Int32(21)] = Float32(q_meta[q_mb + Int64(23)])
                    sh_qm[q_dst + Int32(22)] = Float32(0.0)
                    sh_qm[q_dst + Int32(23)] = Float32(0.0)

            # Check if all active queries in this quad share the same req_id
            req_ref = r0 if G0_all > Int32(0) else (r1 if G1_all > Int32(0) else (r2 if G2_all > Int32(0) else r3))
            same_all = Int32(1)
            if (G0_all > Int32(0)) & (r0 != req_ref):
                same_all = Int32(0)
            if (G1_all > Int32(0)) & (r1 != req_ref):
                same_all = Int32(0)
            if (G2_all > Int32(0)) & (r2 != req_ref):
                same_all = Int32(0)
            if (G3_all > Int32(0)) & (r3 != req_ref):
                same_all = Int32(0)

            n_passes = Int32(1) if same_all != Int32(0) else Int32(4)
            pass_i = Int32(0)
            while pass_i < n_passes:
                G0_e = G0_all if ((same_all != Int32(0)) | (pass_i == Int32(0))) else Int32(0)
                G1_e = G1_all if ((same_all != Int32(0)) | (pass_i == Int32(1))) else Int32(0)
                G2_e = G2_all if ((same_all != Int32(0)) | (pass_i == Int32(2))) else Int32(0)
                G3_e = G3_all if ((same_all != Int32(0)) | (pass_i == Int32(3))) else Int32(0)
                req_eff = req_ref if same_all != Int32(0) else (r0 if pass_i == Int32(0) else (r1 if pass_i == Int32(1) else (r2 if pass_i == Int32(2) else r3)))
                G_e01 = G0_e if G0_e >= G1_e else G1_e
                G_e23 = G2_e if G2_e >= G3_e else G3_e
                G_eff = G_e01 if G_e01 >= G_e23 else G_e23

                if (G_eff > Int32(0)) & (bid * Int32(128) < G_eff):
                    for k in cutlass.range_constexpr((HIST_BINS * 4) // 256):
                        idx = tid + Int32(k * 256)
                        sh_L[idx] = Int32(0)
                        sh_U[idx] = Int32(0)
                    cute.arch.sync_threads()

                    h_idx = t_row & Int32(3)
                    # Load Pair 0 (b0, b1) and Pair 1 (b2, b3) FP8 B-fragments into registers!
                    q_idx0 = b0 if t_row < Int32(4) else b1
                    q_act0 = G0_e if t_row < Int32(4) else G1_e
                    b0_0, b1_0 = Uint32(0), Uint32(0)
                    b0_1, b1_1 = Uint32(0), Uint32(0)
                    b0_2, b1_2 = Uint32(0), Uint32(0)
                    b0_3, b1_3 = Uint32(0), Uint32(0)
                    if q_act0 > Int32(0):
                        qb = (q_idx0.to(Int64) * Int64(4) + h_idx.to(Int64)) * Int64(32)
                        b0_0 = Uint32(q_fp8_u32[qb + Int64(0) + t_col64])
                        b1_0 = Uint32(q_fp8_u32[qb + Int64(4) + t_col64])
                        b0_1 = Uint32(q_fp8_u32[qb + Int64(8) + t_col64])
                        b1_1 = Uint32(q_fp8_u32[qb + Int64(12) + t_col64])
                        b0_2 = Uint32(q_fp8_u32[qb + Int64(16) + t_col64])
                        b1_2 = Uint32(q_fp8_u32[qb + Int64(20) + t_col64])
                        b0_3 = Uint32(q_fp8_u32[qb + Int64(24) + t_col64])
                        b1_3 = Uint32(q_fp8_u32[qb + Int64(28) + t_col64])

                    q_idx1 = b2 if t_row < Int32(4) else b3
                    q_act1 = G2_e if t_row < Int32(4) else G3_e
                    c0_0, c1_0 = Uint32(0), Uint32(0)
                    c0_1, c1_1 = Uint32(0), Uint32(0)
                    c0_2, c1_2 = Uint32(0), Uint32(0)
                    c0_3, c1_3 = Uint32(0), Uint32(0)
                    if q_act1 > Int32(0):
                        qb = (q_idx1.to(Int64) * Int64(4) + h_idx.to(Int64)) * Int64(32)
                        c0_0 = Uint32(q_fp8_u32[qb + Int64(0) + t_col64])
                        c1_0 = Uint32(q_fp8_u32[qb + Int64(4) + t_col64])
                        c0_1 = Uint32(q_fp8_u32[qb + Int64(8) + t_col64])
                        c1_1 = Uint32(q_fp8_u32[qb + Int64(12) + t_col64])
                        c0_2 = Uint32(q_fp8_u32[qb + Int64(16) + t_col64])
                        c1_2 = Uint32(q_fp8_u32[qb + Int64(20) + t_col64])
                        c0_3 = Uint32(q_fp8_u32[qb + Int64(24) + t_col64])
                        c1_3 = Uint32(q_fp8_u32[qb + Int64(28) + t_col64])

                    G_my0 = G0_e if is_q1 == Int32(0) else G1_e
                    G_my1 = G2_e if is_q1 == Int32(0) else G3_e
                    bt_row = req_eff * table_stride
                    base_g = bid * Int32(128) + warp * Int32(16)
                    zL0, zU0 = Int32(0), Int32(0)
                    zL1, zU1 = Int32(0), Int32(0)

                    while base_g < G_eff:
                        g0 = base_g + t_row
                        g1 = g0 + Int32(8)

                        page = Int64(comp_bt[bt_row + (base_g // Int32(32)).to(Int64)])
                        p_off0 = (g0 & Int32(31)).to(Int64)
                        p_off1 = (g1 & Int32(31)).to(Int64)
                        p_base = page * Int64(32)

                        w0_lo, w0_hi = Uint32(0), Uint32(0)
                        w1_lo, w1_hi = Uint32(0), Uint32(0)
                        if (g0 < G_eff) & (page >= Int64(0)):
                            m0 = (p_base + p_off0) * Int64(8)
                            w0_lo = ld_global_nc_u32(msb_base_ptr + (m0 + t_col64) * Int64(4))
                            w0_hi = ld_global_nc_u32(msb_base_ptr + (m0 + Int64(4) + t_col64) * Int64(4))
                        if (g1 < G_eff) & (page >= Int64(0)):
                            m1 = (p_base + p_off1) * Int64(8)
                            w1_lo = ld_global_nc_u32(msb_base_ptr + (m1 + t_col64) * Int64(4))
                            w1_hi = ld_global_nc_u32(msb_base_ptr + (m1 + Int64(4) + t_col64) * Int64(4))

                        s_own = Float32(0.0)
                        g_own = g0 if is_g1 == Int32(0) else g1
                        if (t_col < Int32(2)) & (g_own < G_eff) & (page >= Int64(0)):
                            p_off_own = p_off0 if is_g1 == Int32(0) else p_off1
                            s_own = Float32(scale_s2[p_base + p_off_own])
                        s_own = cute.arch.shuffle_sync(s_own, s_src_lane)

                        d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        e0, e1, e2, e3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                        # Unpack each k-slice ONCE and feed BOTH Pair 0 and Pair 1 MMAs!
                        a0 = unpack_2bx4_to_fp8x4(w0_lo & Uint32(0xFF))
                        a1 = unpack_2bx4_to_fp8x4(w1_lo & Uint32(0xFF))
                        a2 = unpack_2bx4_to_fp8x4(w0_hi & Uint32(0xFF))
                        a3 = unpack_2bx4_to_fp8x4(w1_hi & Uint32(0xFF))
                        d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0)
                        e0, e1, e2, e3 = mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, c0_0, c1_0)

                        a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(8)) & Uint32(0xFF))
                        a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(8)) & Uint32(0xFF))
                        a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(8)) & Uint32(0xFF))
                        a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(8)) & Uint32(0xFF))
                        d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_1, b1_1)
                        e0, e1, e2, e3 = mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, c0_1, c1_1)

                        a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(16)) & Uint32(0xFF))
                        a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(16)) & Uint32(0xFF))
                        a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(16)) & Uint32(0xFF))
                        a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(16)) & Uint32(0xFF))
                        d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_2, b1_2)
                        e0, e1, e2, e3 = mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, c0_2, c1_2)

                        a0 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(24)) & Uint32(0xFF))
                        a1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(24)) & Uint32(0xFF))
                        a2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(24)) & Uint32(0xFF))
                        a3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(24)) & Uint32(0xFF))
                        d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_3, b1_3)
                        e0, e1, e2, e3 = mma_m16n8k32_f32_e4m3(e0, e1, e2, e3, a0, a1, a2, a3, c0_3, c1_3)

                        if G_e01 > Int32(0):
                            zL0, zU0 = self._epilogue_pair(
                                d0, d1, d2, d3, s_own, g_own, G_my0,
                                is_g1, lane, z_param, sh_qm, qm_idx0,
                                lu_scratch, lu_row0, sh_L_addr, sh_U_addr, sh_off0,
                                zL0, zU0,
                            )
                        if G_e23 > Int32(0):
                            zL1, zU1 = self._epilogue_pair(
                                e0, e1, e2, e3, s_own, g_own, G_my1,
                                is_g1, lane, z_param, sh_qm, qm_idx1,
                                lu_scratch, lu_row1, sh_L_addr, sh_U_addr, sh_off1,
                                zL1, zU1,
                            )

                        base_g = base_g + step

                    if G_e01 > Int32(0):
                        for off_b in cutlass.range_constexpr(4):
                            sh_b = 16 if off_b == 0 else (8 if off_b == 1 else (4 if off_b == 2 else 1))
                            zL0 = zL0 + cute.arch.shuffle_sync_bfly(zL0, offset=sh_b)
                            zU0 = zU0 + cute.arch.shuffle_sync_bfly(zU0, offset=sh_b)
                        if (lane == Int32(0)) & (G0_e > Int32(0)):
                            if zL0 > Int32(0):
                                red_add_shared_i32(sh_L_addr, zL0)
                            if zU0 > Int32(0):
                                red_add_shared_i32(sh_U_addr, zU0)
                        if (lane == Int32(2)) & (G1_e > Int32(0)):
                            if zL0 > Int32(0):
                                red_add_shared_i32(sh_L_addr + Int32(HIST_BINS * 4), zL0)
                            if zU0 > Int32(0):
                                red_add_shared_i32(sh_U_addr + Int32(HIST_BINS * 4), zU0)

                    if G_e23 > Int32(0):
                        for off_b in cutlass.range_constexpr(4):
                            sh_b = 16 if off_b == 0 else (8 if off_b == 1 else (4 if off_b == 2 else 1))
                            zL1 = zL1 + cute.arch.shuffle_sync_bfly(zL1, offset=sh_b)
                            zU1 = zU1 + cute.arch.shuffle_sync_bfly(zU1, offset=sh_b)
                        if (lane == Int32(0)) & (G2_e > Int32(0)):
                            if zL1 > Int32(0):
                                red_add_shared_i32(sh_L_addr + Int32(HIST_BINS * 8), zL1)
                            if zU1 > Int32(0):
                                red_add_shared_i32(sh_U_addr + Int32(HIST_BINS * 8), zU1)
                        if (lane == Int32(2)) & (G3_e > Int32(0)):
                            if zL1 > Int32(0):
                                red_add_shared_i32(sh_L_addr + Int32(HIST_BINS * 12), zL1)
                            if zU1 > Int32(0):
                                red_add_shared_i32(sh_U_addr + Int32(HIST_BINS * 12), zU1)

                    cute.arch.sync_threads()
                    for qi in cutlass.range_constexpr(4):
                        q_ge = G0_e if qi == 0 else (G1_e if qi == 1 else (G2_e if qi == 2 else G3_e))
                        if q_ge > Int32(0):
                            q_bi = b0 + Int32(qi)
                            hbq = q_bi.to(Int64) * Int64(HIST_BINS)
                            hL_bq = hist_L.toint() + hbq * Int64(4)
                            hU_bq = hist_U.toint() + hbq * Int64(4)
                            for k in cutlass.range_constexpr(HIST_BINS // 256):
                                idx = tid + Int32(k * 256)
                                vL = Int32(sh_L[Int32(qi * HIST_BINS) + idx])
                                vU = Int32(sh_U[Int32(qi * HIST_BINS) + idx])
                                if vL > Int32(0):
                                    red_add_global_i32(hL_bq + idx.to(Int64) * Int64(4), vL)
                                if vU > Int32(0):
                                    red_add_global_i32(hU_bq + idx.to(Int64) * Int64(4), vU)
                    if pass_i + Int32(1) < n_passes:
                        cute.arch.sync_threads()

                pass_i = pass_i + Int32(1)


# =============================================================================
# Kernel 2: IsoIndexHistThreshKernel (256-thread / 8-warp single-wave v4 reverse scan)
# Loads all 1024 bins of hist_L & hist_U in ONE coherent 128-bit wave (4 bins/thread).
# =============================================================================

class IsoIndexHistThreshKernel:
    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, stream: cuda.CUstream):
        self.kernel(ptrs).launch(grid=(B, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple):
        hist_L, hist_U, thresh_out = ptrs
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        # tid=0 owns highest bins [1020..1023], tid=255 owns lowest bins [0..3]
        chunk_idx = Int32(255) - tid
        byte_off = (b.to(Int64) * Int64(HIST_BINS) + (chunk_idx * Int32(4)).to(Int64)) * Int64(4)
        l0_u, l1_u, l2_u, l3_u = ld_global_v4_u32(hist_L.toint() + byte_off)
        u0_u, u1_u, u2_u, u3_u = ld_global_v4_u32(hist_U.toint() + byte_off)

        l0, l1, l2, l3 = l0_u.to(Int32), l1_u.to(Int32), l2_u.to(Int32), l3_u.to(Int32)
        u0, u1, u2, u3 = u0_u.to(Int32), u1_u.to(Int32), u2_u.to(Int32), u3_u.to(Int32)
        sL = l0 + l1 + l2 + l3
        sU = u0 + u1 + u2 + u3

        wpL, wpU = sL, sU
        for sh in cutlass.range_constexpr(5):
            d = Int32(1 << sh)
            src = lane - d if lane >= d else Int32(0)
            tL = cute.arch.shuffle_sync(wpL, src)
            tU = cute.arch.shuffle_sync(wpU, src)
            if lane >= d:
                wpL = wpL + tL
                wpU = wpU + tU

        alloc = cutlass.memory.SmemAllocator()
        sh_wL = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        sh_wU = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        if lane == Int32(31):
            sh_wL[warp] = wpL
            sh_wU[warp] = wpU
        cute.arch.sync_threads()

        wbL, wbU = Int32(0), Int32(0)
        for w in cutlass.range_constexpr(8):
            if Int32(w) < warp:
                wbL = wbL + Int32(sh_wL[w])
                wbU = wbU + Int32(sh_wU[w])

        incl_L = wbL + wpL
        excl_L = incl_L - sL
        if (excl_L < Int32(BUDGET_GROUPS)) & (incl_L >= Int32(BUDGET_GROUPS)):
            base_bin = chunk_idx * Int32(4)
            found_L = base_bin
            if (excl_L + l3) >= Int32(BUDGET_GROUPS):
                found_L = base_bin + Int32(3)
            elif (excl_L + l3 + l2) >= Int32(BUDGET_GROUPS):
                found_L = base_bin + Int32(2)
            elif (excl_L + l3 + l2 + l1) >= Int32(BUDGET_GROUPS):
                found_L = base_bin + Int32(1)
            thresh_out[b.to(Int64) * Int64(2) + Int64(0)] = hist_bin_to_f32_lo(found_L)
        elif (tid == Int32(255)) & (incl_L < Int32(BUDGET_GROUPS)):
            thresh_out[b.to(Int64) * Int64(2) + Int64(0)] = Float32(0.0)

        incl_U = wbU + wpU
        excl_U = incl_U - sU
        if (excl_U < Int32(BUDGET_GROUPS)) & (incl_U >= Int32(BUDGET_GROUPS)):
            base_bin = chunk_idx * Int32(4)
            found_U = base_bin
            if (excl_U + u3) >= Int32(BUDGET_GROUPS):
                found_U = base_bin + Int32(3)
            elif (excl_U + u3 + u2) >= Int32(BUDGET_GROUPS):
                found_U = base_bin + Int32(2)
            elif (excl_U + u3 + u2 + u1) >= Int32(BUDGET_GROUPS):
                found_U = base_bin + Int32(1)
            thresh_out[b.to(Int64) * Int64(2) + Int64(1)] = hist_bin_to_f32_hi(found_U)
        elif (tid == Int32(255)) & (incl_U < Int32(BUDGET_GROUPS)):
            thresh_out[b.to(Int64) * Int64(2) + Int64(1)] = hist_bin_to_f32_hi(Int32(0))


# =============================================================================
# Kernel 3A: IsoIndexFilterKernel (Strictly WARP-UNIFORM L2-Resident Filter — Audit C1 Fixed!)
# =============================================================================

class IsoIndexFilterKernel:
    def __init__(self, vec4: bool = False):
        self.vec4 = bool(vec4)

    @cute.jit
    def __call__(
        self, ptrs: tuple, B: Int32, lu_stride: Int64, max_cands: Int32,
        ctas_per_req: Int32, stream: cuda.CUstream,
    ):
        self.kernel(ptrs, lu_stride, max_cands, ctas_per_req).launch(
            grid=(ctas_per_req, B, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, lu_stride: Int64, max_cands: Int32, ctas_per_req: Int32):
        (
            lu_scratch, thresh_out, request_ids, query_positions, sequence_lengths,
            surv_ids, cand_ids, cand_scores, counters,
        ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GROUP_SIZE)).to(Int32)
        lu_cap = lu_stride.to(Int32)
        if G_b > lu_cap:
            G_b = lu_cap

        cta_span = Int32(1024) if cutlass.const_expr(self.vec4) else Int32(256)
        if (G_b > Int32(BUDGET_GROUPS)) & (bid * cta_span < G_b):
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

            tau_lo = Float32(thresh_out[b.to(Int64) * Int64(2) + Int64(0)])
            tau_hi = Float32(thresh_out[b.to(Int64) * Int64(2) + Int64(1)])

            lu_row = b.to(Int64) * lu_stride
            cand_row = b.to(Int64) * max_cands.to(Int64)
            surv_cnt_addr = counters.toint() + (b.to(Int64) * Int64(2) + Int64(0)) * Int64(4)
            cand_cnt_addr = counters.toint() + (b.to(Int64) * Int64(2) + Int64(1)) * Int64(4)

            if cutlass.const_expr(self.vec4):
                lu_row_ptr = lu_scratch.toint() + lu_row * Int64(4)
                aligned16 = (lu_row_ptr & Int64(15)) == Int64(0)
                step = ctas_per_req * Int32(1024)
                base_g = bid * Int32(1024) + warp * Int32(128)
                while base_g < G_b:
                    g0 = base_g + lane * Int32(4)
                    p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if aligned16 & (base_g + Int32(128) <= G_b):
                        p0, p1, p2, p3 = ld_global_v4_u32(lu_row_ptr + g0.to(Int64) * Int64(4))
                    else:
                        p0 = Uint32(lu_scratch[lu_row + g0.to(Int64)]) if g0 < G_b else Uint32(0)
                        p1 = Uint32(lu_scratch[lu_row + (g0 + Int32(1)).to(Int64)]) if (g0 + Int32(1)) < G_b else Uint32(0)
                        p2 = Uint32(lu_scratch[lu_row + (g0 + Int32(2)).to(Int64)]) if (g0 + Int32(2)) < G_b else Uint32(0)
                        p3 = Uint32(lu_scratch[lu_row + (g0 + Int32(3)).to(Int64)]) if (g0 + Int32(3)) < G_b else Uint32(0)

                    is_c0, is_s0, L0 = Int32(0), Int32(0), Float32(0.0)
                    if g0 < G_b:
                        L0, U0 = unpack_half2_to_f32x2(p0)
                        if L0 > tau_hi:
                            is_c0 = Int32(1)
                        elif U0 >= tau_lo:
                            is_s0 = Int32(1)
                    is_c1, is_s1, L1 = Int32(0), Int32(0), Float32(0.0)
                    if (g0 + Int32(1)) < G_b:
                        L1, U1 = unpack_half2_to_f32x2(p1)
                        if L1 > tau_hi:
                            is_c1 = Int32(1)
                        elif U1 >= tau_lo:
                            is_s1 = Int32(1)
                    is_c2, is_s2, L2 = Int32(0), Int32(0), Float32(0.0)
                    if (g0 + Int32(2)) < G_b:
                        L2, U2 = unpack_half2_to_f32x2(p2)
                        if L2 > tau_hi:
                            is_c2 = Int32(1)
                        elif U2 >= tau_lo:
                            is_s2 = Int32(1)
                    is_c3, is_s3, L3 = Int32(0), Int32(0), Float32(0.0)
                    if (g0 + Int32(3)) < G_b:
                        L3, U3 = unpack_half2_to_f32x2(p3)
                        if L3 > tau_hi:
                            is_c3 = Int32(1)
                        elif U3 >= tau_lo:
                            is_s3 = Int32(1)

                    ms0 = ballot_sync_all(is_s0)
                    ms1 = ballot_sync_all(is_s1)
                    ms2 = ballot_sync_all(is_s2)
                    ms3 = ballot_sync_all(is_s3)
                    if (ms0 | ms1 | ms2 | ms3) != Uint32(0):
                        cs0 = popc_u32(ms0)
                        cs1 = cs0 + popc_u32(ms1)
                        cs2 = cs1 + popc_u32(ms2)
                        tot_s = cs2 + popc_u32(ms3)
                        base_s = Int32(0)
                        if lane == Int32(0):
                            base_s = atomic_add_global_i32(surv_cnt_addr, tot_s)
                        base_s = cute.arch.shuffle_sync(base_s, Int32(0))
                        if is_s0 != Int32(0):
                            slot = base_s + popc_u32(ms0 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g0
                        if is_s1 != Int32(0):
                            slot = base_s + cs0 + popc_u32(ms1 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g0 + Int32(1)
                        if is_s2 != Int32(0):
                            slot = base_s + cs1 + popc_u32(ms2 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g0 + Int32(2)
                        if is_s3 != Int32(0):
                            slot = base_s + cs2 + popc_u32(ms3 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g0 + Int32(3)

                    mc0 = ballot_sync_all(is_c0)
                    mc1 = ballot_sync_all(is_c1)
                    mc2 = ballot_sync_all(is_c2)
                    mc3 = ballot_sync_all(is_c3)
                    if (mc0 | mc1 | mc2 | mc3) != Uint32(0):
                        cc0 = popc_u32(mc0)
                        cc1 = cc0 + popc_u32(mc1)
                        cc2 = cc1 + popc_u32(mc2)
                        tot_c = cc2 + popc_u32(mc3)
                        base_c = Int32(0)
                        if lane == Int32(0):
                            base_c = atomic_add_global_i32(cand_cnt_addr, tot_c)
                        base_c = cute.arch.shuffle_sync(base_c, Int32(0))
                        if is_c0 != Int32(0):
                            slot = base_c + popc_u32(mc0 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g0
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L0
                        if is_c1 != Int32(0):
                            slot = base_c + cc0 + popc_u32(mc1 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g0 + Int32(1)
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L1
                        if is_c2 != Int32(0):
                            slot = base_c + cc1 + popc_u32(mc2 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g0 + Int32(2)
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L2
                        if is_c3 != Int32(0):
                            slot = base_c + cc2 + popc_u32(mc3 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g0 + Int32(3)
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L3

                    base_g = base_g + step
            else:
                step = ctas_per_req * Int32(256)
                step2 = step * Int32(2)
                # Strictly WARP-UNIFORM 2x-step unrolled loop: preserves full SM spread at B=1 AND 2x latency hiding at B>=8!
                base_g = bid * Int32(256) + warp * Int32(32)
                while base_g < G_b:
                    g0 = base_g + lane
                    g1 = base_g + step + lane

                    # Fire both coalesced loads simultaneously for 2x latency hiding
                    p0 = Uint32(lu_scratch[lu_row + g0.to(Int64)]) if g0 < G_b else Uint32(0)
                    p1 = Uint32(lu_scratch[lu_row + g1.to(Int64)]) if g1 < G_b else Uint32(0)

                    is_c0, is_s0, L0 = Int32(0), Int32(0), Float32(0.0)
                    if g0 < G_b:
                        L0, U0 = unpack_half2_to_f32x2(p0)
                        if L0 > tau_hi:
                            is_c0 = Int32(1)
                        elif U0 >= tau_lo:
                            is_s0 = Int32(1)

                    is_c1, is_s1, L1 = Int32(0), Int32(0), Float32(0.0)
                    if g1 < G_b:
                        L1, U1 = unpack_half2_to_f32x2(p1)
                        if L1 > tau_hi:
                            is_c1 = Int32(1)
                        elif U1 >= tau_lo:
                            is_s1 = Int32(1)

                    # Single warp-coalesced atomic for survivors across both steps
                    ms0 = ballot_sync_all(is_s0)
                    ms1 = ballot_sync_all(is_s1)
                    if (ms0 | ms1) != Uint32(0):
                        cs0 = popc_u32(ms0)
                        tot_s = cs0 + popc_u32(ms1)
                        base_s = Int32(0)
                        if lane == Int32(0):
                            base_s = atomic_add_global_i32(surv_cnt_addr, tot_s)
                        base_s = cute.arch.shuffle_sync(base_s, Int32(0))
                        if is_s0 != Int32(0):
                            slot = base_s + popc_u32(ms0 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g0
                        if is_s1 != Int32(0):
                            slot = base_s + cs0 + popc_u32(ms1 & lane_mask)
                            if slot < max_cands:
                                surv_ids[cand_row + slot.to(Int64)] = g1

                    # Single warp-coalesced atomic for certains across both steps
                    mc0 = ballot_sync_all(is_c0)
                    mc1 = ballot_sync_all(is_c1)
                    if (mc0 | mc1) != Uint32(0):
                        cc0 = popc_u32(mc0)
                        tot_c = cc0 + popc_u32(mc1)
                        base_c = Int32(0)
                        if lane == Int32(0):
                            base_c = atomic_add_global_i32(cand_cnt_addr, tot_c)
                        base_c = cute.arch.shuffle_sync(base_c, Int32(0))
                        if is_c0 != Int32(0):
                            slot = base_c + popc_u32(mc0 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g0
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L0
                        if is_c1 != Int32(0):
                            slot = base_c + cc0 + popc_u32(mc1 & lane_mask)
                            if slot < max_cands:
                                cand_ids[cand_row + slot.to(Int64)] = g1
                                cand_scores[cand_row + slot.to(Int64)] = Float32(1e6) + L1

                    base_g = base_g + step2


# =============================================================================
# Kernel 3B: IsoIndexBalancedRefineKernel (Strictly WARP-UNIFORM 8-Lane Refine — Audit C2 Fixed!)
# Supports both lsb_bits=4 (2+4b, 64-entry LUT) and lsb_bits=2 (2+2b, 16-entry LUT)!
# =============================================================================

class IsoIndexBalancedRefineKernel:
    def __init__(self, lsb_bits: int = 4, cache_nc: bool = False):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)
        self.cache_nc = bool(cache_nc)

    @cute.jit
    def __call__(
        self, ptrs: tuple, B: Int32, table_stride: Int64, max_cands: Int32,
        ctas_per_req: Int32, stream: cuda.CUstream,
    ):
        self.kernel(ptrs, table_stride, max_cands, ctas_per_req).launch(
            grid=(ctas_per_req, B, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, table_stride: Int64, max_cands: Int32, ctas_per_req: Int32):
        (
            surv_ids, counters, q_tilde, q_meta, lut,
            msb_u32, lsb_u32, scale_s2, comp_bt, request_ids, cand_ids, cand_scores,
        ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        req_id = Int64(request_ids[b.to(Int64)])
        n_surv = Int32(counters[b.to(Int64) * Int64(2) + Int64(0)])
        if n_surv > max_cands:
            n_surv = max_cands

        if (n_surv > Int32(0)) & (bid * Int32(16) < n_surv):
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            sub_in_warp = lane // Int32(8)  # 0..3
            sub_lane = lane & Int32(7)      # 0..7 (word index)
            lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

            lut_size = 4 * (1 << self.lsb_bits)  # 64 or 16
            alloc = cutlass.memory.SmemAllocator()
            sh_lut = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
            sh_q = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
            sh_q_addr = smem_ptr_to_u32(sh_q.iterator)
            if tid < Int32(lut_size):
                sh_lut[tid] = Float32(lut[tid.to(Int64)])
            # Load all 512 floats of q_tilde[b] in ONE single 128-bit v4 wave across 128 threads!
            q_ptr = q_tilde.toint() + (b.to(Int64) * Int64(512) + (tid * Int32(4)).to(Int64)) * Int64(4)
            qa0, qa1, qa2, qa3 = ld_global_nc_v4_f32(q_ptr)
            st_shared_v4_f32(sh_q_addr + tid * Int32(16), qa0, qa1, qa2, qa3)
            cute.arch.sync_threads()

            mb = b.to(Int64) * Int64(28)
            bi0 = Float32(q_meta[mb + Int64(4)])
            bi1 = Float32(q_meta[mb + Int64(5)])
            bi2 = Float32(q_meta[mb + Int64(6)])
            bi3 = Float32(q_meta[mb + Int64(7)])

            half = sub_lane >> Int32(2)
            t_col = sub_lane & Int32(3)
            base_d = half * Int32(16) + t_col * Int32(4)

            cand_row = b.to(Int64) * max_cands.to(Int64)
            bt_row = req_id * table_stride
            cand_cnt_addr = counters.toint() + (b.to(Int64) * Int64(2) + Int64(1)) * Int64(4)
            msb_base_ptr = msb_u32.toint()
            lsb_base_ptr = lsb_u32.toint()

            step = ctas_per_req * Int32(16)
            # Strictly WARP-UNIFORM loop (all 4 subgroups in the warp execute shuffles together!)
            w_base = bid * Int32(16) + warp * Int32(4)

            while w_base < n_surv:
                s_idx = w_base + sub_in_warp
                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                g_s = Int32(0)
                p_idx = Int64(0)
                page = Int64(-1)
                sc = Float32(0.0)

                if s_idx < n_surv:
                    g_s = Int32(surv_ids[cand_row + s_idx.to(Int64)])
                    page = Int64(comp_bt[bt_row + (g_s // Int32(32)).to(Int64)])
                    if page >= Int64(0):
                        p_idx = page * Int64(32) + (g_s & Int32(31)).to(Int64)
                        if sub_lane == Int32(0):
                            sc = Float32(scale_s2[p_idx])

                        if cutlass.const_expr(self.cache_nc):
                            mw = ld_global_nc_u32(msb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4))
                        else:
                            mw = ld_global_cs_u32(msb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4))
                        if cutlass.const_expr(self.lsb_bits == 4):
                            lw0, lw1 = ld_global_nc_v2_u32(lsb_base_ptr + (p_idx * Int64(16) + (sub_lane * Int32(2)).to(Int64)) * Int64(4))
                            for tile in cutlass.range_constexpr(4):
                                mb_b = (mw >> Uint32(tile * 8)) & Uint32(0xFF)
                                lw_use = lw0 if tile < 2 else lw1
                                l_sh = (tile & 1) * 16
                                c0 = (((mb_b >> Uint32(0)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 0)) & Uint32(0xF))
                                c1 = (((mb_b >> Uint32(2)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 4)) & Uint32(0xF))
                                c2 = (((mb_b >> Uint32(4)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 8)) & Uint32(0xF))
                                c3 = (((mb_b >> Uint32(6)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 12)) & Uint32(0xF))

                                v0 = Float32(sh_lut[c0.to(Int32)])
                                v1 = Float32(sh_lut[c1.to(Int32)])
                                v2 = Float32(sh_lut[c2.to(Int32)])
                                v3 = Float32(sh_lut[c3.to(Int32)])

                                dd_b = (Int32(tile * 32) + base_d) * Int32(4)
                                q00, q01, q02, q03 = ld_shared_v4_f32(sh_q_addr + dd_b)
                                q10, q11, q12, q13 = ld_shared_v4_f32(sh_q_addr + Int32(512) + dd_b)
                                q20, q21, q22, q23 = ld_shared_v4_f32(sh_q_addr + Int32(1024) + dd_b)
                                q30, q31, q32, q33 = ld_shared_v4_f32(sh_q_addr + Int32(1536) + dd_b)
                                d0 = d0 + q00 * v0 + q01 * v1 + q02 * v2 + q03 * v3
                                d1 = d1 + q10 * v0 + q11 * v1 + q12 * v2 + q13 * v3
                                d2 = d2 + q20 * v0 + q21 * v1 + q22 * v2 + q23 * v3
                                d3 = d3 + q30 * v0 + q31 * v1 + q32 * v2 + q33 * v3
                        else:
                            if cutlass.const_expr(self.cache_nc):
                                lw = ld_global_nc_u32(lsb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4))
                            else:
                                lw = ld_global_cs_u32(lsb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4))
                            for tile in cutlass.range_constexpr(4):
                                mb_b = (mw >> Uint32(tile * 8)) & Uint32(0xFF)
                                lb_b = (lw >> Uint32(tile * 8)) & Uint32(0xFF)
                                c0 = (((mb_b >> Uint32(0)) & Uint32(3)) << Uint32(2)) | ((lb_b >> Uint32(0)) & Uint32(3))
                                c1 = (((mb_b >> Uint32(2)) & Uint32(3)) << Uint32(2)) | ((lb_b >> Uint32(2)) & Uint32(3))
                                c2 = (((mb_b >> Uint32(4)) & Uint32(3)) << Uint32(2)) | ((lb_b >> Uint32(4)) & Uint32(3))
                                c3 = (((mb_b >> Uint32(6)) & Uint32(3)) << Uint32(2)) | ((lb_b >> Uint32(6)) & Uint32(3))

                                v0 = Float32(sh_lut[c0.to(Int32)])
                                v1 = Float32(sh_lut[c1.to(Int32)])
                                v2 = Float32(sh_lut[c2.to(Int32)])
                                v3 = Float32(sh_lut[c3.to(Int32)])

                                dd_b = (Int32(tile * 32) + base_d) * Int32(4)
                                q00, q01, q02, q03 = ld_shared_v4_f32(sh_q_addr + dd_b)
                                q10, q11, q12, q13 = ld_shared_v4_f32(sh_q_addr + Int32(512) + dd_b)
                                q20, q21, q22, q23 = ld_shared_v4_f32(sh_q_addr + Int32(1024) + dd_b)
                                q30, q31, q32, q33 = ld_shared_v4_f32(sh_q_addr + Int32(1536) + dd_b)
                                d0 = d0 + q00 * v0 + q01 * v1 + q02 * v2 + q03 * v3
                                d1 = d1 + q10 * v0 + q11 * v1 + q12 * v2 + q13 * v3
                                d2 = d2 + q20 * v0 + q21 * v1 + q22 * v2 + q23 * v3
                                d3 = d3 + q30 * v0 + q31 * v1 + q32 * v2 + q33 * v3

                # All 32 lanes execute butterfly shuffles uniformly!
                for sh in cutlass.range_constexpr(3):
                    off = 4 >> sh
                    d0 = d0 + cute.arch.shuffle_sync_bfly(d0, offset=off)
                    d1 = d1 + cute.arch.shuffle_sync_bfly(d1, offset=off)
                    d2 = d2 + cute.arch.shuffle_sync_bfly(d2, offset=off)
                    d3 = d3 + cute.arch.shuffle_sync_bfly(d3, offset=off)

                # Warp-aggregated global atomic (1 atomic per warp instead of 4!)
                valid_w = Int32(1) if ((s_idx < n_surv) & (sub_lane == Int32(0)) & (page >= Int64(0))) else Int32(0)
                m_w = ballot_sync_all(valid_w)
                if m_w != Uint32(0):
                    cnt_w = popc_u32(m_w)
                    base_w = Int32(0)
                    if lane == Int32(0):
                        base_w = atomic_add_global_i32(cand_cnt_addr, cnt_w)
                    base_w = cute.arch.shuffle_sync(base_w, Int32(0))
                    if valid_w != Int32(0):
                        s_tot = (
                            fmax_f32(d0 * sc + bi0, Float32(0.0))
                            + fmax_f32(d1 * sc + bi1, Float32(0.0))
                            + fmax_f32(d2 * sc + bi2, Float32(0.0))
                            + fmax_f32(d3 * sc + bi3, Float32(0.0))
                        ) * Float32(INV_SQRT_128)
                        slot = base_w + popc_u32(m_w & lane_mask)
                        if slot < max_cands:
                            cand_ids[cand_row + slot.to(Int64)] = g_s
                            cand_scores[cand_row + slot.to(Int64)] = s_tot

                w_base = w_base + step


# =============================================================================
# Kernel 4: IsoIndexTopK512ExpandKernel (Handles G_b <= 512, N <= 512, Compact Radix Top-512,
#           AND Fused Expansion -> selected_positions[B, 2051] for b12x Stage-2!)
# =============================================================================

class IsoIndexTopK512ExpandKernel:
    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, max_cands: Int32, stream: cuda.CUstream):
        self.kernel(ptrs, max_cands).launch(grid=(B, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple, max_cands: Int32):
        (
            cand_ids, cand_scores, counters, request_ids, query_positions, sequence_lengths,
            out_group_ids, selected_positions,
        ) = ptrs

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = (q_cnt if q_cnt < s_len else s_len).to(Int32)
        G_b_raw = eff_toks // Int32(GROUP_SIZE)
        G_b = G_b_raw if G_b_raw <= max_cands else max_cands

        o_grp_row = b.to(Int64) * Int64(BUDGET_GROUPS)
        sel_row = b.to(Int64) * Int64(SELECTION_WIDTH)

        # Unfinished tail tokens [G_b_raw*4 .. eff_toks - 1] (up to 3 slots at [2048..2050])
        if tid < Int32(3):
            t_tok = G_b_raw * Int32(GROUP_SIZE) + tid
            selected_positions[sel_row + Int64(BUDGET_GROUPS * GROUP_SIZE) + tid.to(Int64)] = (
                t_tok if t_tok < eff_toks else Int32(-1)
            )

        # Fast-path: G_b <= 512 (short sequences <= 2051 tokens -> select ALL causal groups!)
        if G_b <= Int32(BUDGET_GROUPS):
            for part in cutlass.range_constexpr(2):
                pos = tid + Int32(part * 256)
                gid = pos if pos < G_b else Int32(-1)
                out_group_ids[o_grp_row + pos.to(Int64)] = gid
                base_t = pos * Int32(GROUP_SIZE)
                for r in cutlass.range_constexpr(4):
                    selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (
                        (gid * Int32(GROUP_SIZE) + Int32(r)) if gid >= Int32(0) else Int32(-1)
                    )
        else:
            N = Int32(counters[b.to(Int64) * Int64(2) + Int64(1)])
            if N > max_cands:
                N = max_cands
            c_row = b.to(Int64) * max_cands.to(Int64)

            if N <= Int32(BUDGET_GROUPS):
                # Defensive fallback: copy all N candidates and pad remaining slots with -1 (Audit C3!)
                for part in cutlass.range_constexpr(2):
                    pos = tid + Int32(part * 256)
                    gid = Int32(cand_ids[c_row + pos.to(Int64)]) if pos < N else Int32(-1)
                    out_group_ids[o_grp_row + pos.to(Int64)] = gid
                    base_t = pos * Int32(GROUP_SIZE)
                    for r in cutlass.range_constexpr(4):
                        selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (
                            (gid * Int32(GROUP_SIZE) + Int32(r)) if gid >= Int32(0) else Int32(-1)
                        )
            else:
                alloc = cutlass.memory.SmemAllocator()
                sh_bits = alloc.allocate_tensor(Uint32, cute.make_layout((4096,)), byte_alignment=16)
                sh_ids = alloc.allocate_tensor(Int32, cute.make_layout((4096,)), byte_alignment=16)
                sh_hist = alloc.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
                sh_hist_addr = smem_ptr_to_u32(sh_hist.iterator)
                sh_wsum = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_wgt = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_weq = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_state = alloc.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

                use_smem = Int32(1) if N <= Int32(4096) else Int32(0)

                sh_hist[tid] = Int32(0)
                if tid == Int32(0):
                    sh_state[0] = Int32(0)
                    sh_state[1] = Int32(BUDGET_GROUPS)
                cute.arch.sync_threads()

                # Exact 4-pass 8-bit MSB radix select; when N <= 4096, issue 4x-unrolled
                # overlapped loads of BOTH cand_scores and cand_ids into SMEM on pass 0!
                for p in cutlass.range_constexpr(4):
                    shift = Int32(24 - p * 8)
                    mask_py = ((0xFFFFFFFF << (32 - p * 8)) & 0xFFFFFFFF) if p > 0 else 0
                    prefix_mask = Uint32(mask_py)
                    prefix_val = Uint32(sh_state[0])
                    rem = Int32(sh_state[1])

                    if cutlass.const_expr(p == 0):
                        if use_smem != Int32(0):
                            base_i = Int32(0)
                            while base_i < N:
                                i0 = base_i + tid
                                i1 = i0 + Int32(256)
                                i2 = i0 + Int32(512)
                                i3 = i0 + Int32(768)
                                # Fire 8 independent coalesced loads (4 scores + 4 ids) in flight simultaneously!
                                sc0 = Float32(cand_scores[c_row + i0.to(Int64)]) if i0 < N else Float32(0.0)
                                sc1 = Float32(cand_scores[c_row + i1.to(Int64)]) if i1 < N else Float32(0.0)
                                sc2 = Float32(cand_scores[c_row + i2.to(Int64)]) if i2 < N else Float32(0.0)
                                sc3 = Float32(cand_scores[c_row + i3.to(Int64)]) if i3 < N else Float32(0.0)
                                id0 = Int32(cand_ids[c_row + i0.to(Int64)]) if i0 < N else Int32(-1)
                                id1 = Int32(cand_ids[c_row + i1.to(Int64)]) if i1 < N else Int32(-1)
                                id2 = Int32(cand_ids[c_row + i2.to(Int64)]) if i2 < N else Int32(-1)
                                id3 = Int32(cand_ids[c_row + i3.to(Int64)]) if i3 < N else Int32(-1)
                                if i0 < N:
                                    b0 = f32_to_raw_bits(fmax_f32(sc0, Float32(0.0)))
                                    sh_bits[i0] = b0
                                    sh_ids[i0] = id0
                                    red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if i1 < N:
                                    b1 = f32_to_raw_bits(fmax_f32(sc1, Float32(0.0)))
                                    sh_bits[i1] = b1
                                    sh_ids[i1] = id1
                                    red_add_shared_i32(sh_hist_addr + ((b1 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if i2 < N:
                                    b2 = f32_to_raw_bits(fmax_f32(sc2, Float32(0.0)))
                                    sh_bits[i2] = b2
                                    sh_ids[i2] = id2
                                    red_add_shared_i32(sh_hist_addr + ((b2 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if i3 < N:
                                    b3 = f32_to_raw_bits(fmax_f32(sc3, Float32(0.0)))
                                    sh_bits[i3] = b3
                                    sh_ids[i3] = id3
                                    red_add_shared_i32(sh_hist_addr + ((b3 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                base_i = base_i + Int32(1024)
                        else:
                            i = tid
                            while i < N:
                                sc = Float32(cand_scores[c_row + i.to(Int64)])
                                bits = f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                                bucket = ((bits >> Uint32(24)) & Uint32(0xFF)).to(Int32)
                                red_add_shared_i32(sh_hist_addr + bucket * Int32(4), Int32(1))
                                i = i + Int32(256)
                    else:
                        if use_smem != Int32(0):
                            i = tid
                            while i < N:
                                bits = Uint32(sh_bits[i])
                                if (bits & prefix_mask) == prefix_val:
                                    bucket = ((bits >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32)
                                    red_add_shared_i32(sh_hist_addr + bucket * Int32(4), Int32(1))
                                i = i + Int32(256)
                        else:
                            i = tid
                            while i < N:
                                sc = Float32(cand_scores[c_row + i.to(Int64)])
                                bits = f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                                if (bits & prefix_mask) == prefix_val:
                                    bucket = ((bits >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32)
                                    red_add_shared_i32(sh_hist_addr + bucket * Int32(4), Int32(1))
                                i = i + Int32(256)
                    cute.arch.sync_threads()

                    desc_bin = Int32(255) - tid
                    my_cnt = Int32(sh_hist[desc_bin])
                    wp = my_cnt
                    for sh in cutlass.range_constexpr(5):
                        d = Int32(1 << sh)
                        src = lane - d if lane >= d else Int32(0)
                        t = cute.arch.shuffle_sync(wp, src)
                        if lane >= d:
                            wp = wp + t
                    if lane == Int32(31):
                        sh_wsum[warp] = wp
                    cute.arch.sync_threads()

                    w_before = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        if Int32(w) < warp:
                            w_before = w_before + Int32(sh_wsum[w])
                    tot_incl = w_before + wp
                    tot_excl = tot_incl - my_cnt
                    if (tot_excl < rem) & (tot_incl >= rem):
                        sh_state[1] = rem - tot_excl
                        sh_state[0] = (prefix_val | (desc_bin.to(Uint32) << shift.to(Uint32))).to(Int32)
                    if cutlass.const_expr(p < 3):
                        sh_hist[tid] = Int32(0)
                    cute.arch.sync_threads()

                thresh_bits = Uint32(sh_state[0])

                tiles = (N + Int32(255)) // Int32(256)
                span = tiles * Int32(32)
                w_start = warp * span

                ng, nt = Int32(0), Int32(0)
                if use_smem != Int32(0):
                    for t in cutlass.range(tiles):
                        col = w_start + t * Int32(32) + lane
                        if col < N:
                            bits = Uint32(sh_bits[col])
                            if bits > thresh_bits:
                                ng = ng + Int32(1)
                            elif bits == thresh_bits:
                                nt = nt + Int32(1)
                else:
                    for t in cutlass.range(tiles):
                        col = w_start + t * Int32(32) + lane
                        if col < N:
                            sc = Float32(cand_scores[c_row + col.to(Int64)])
                            bits = f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                            if bits > thresh_bits:
                                ng = ng + Int32(1)
                            elif bits == thresh_bits:
                                nt = nt + Int32(1)
                for sh in cutlass.range_constexpr(5):
                    ng = ng + cute.arch.shuffle_sync_bfly(ng, offset=16 >> sh)
                    nt = nt + cute.arch.shuffle_sync_bfly(nt, offset=16 >> sh)
                if lane == Int32(0):
                    sh_wgt[warp] = ng
                    sh_weq[warp] = nt
                cute.arch.sync_threads()

                gt_before, eq_before, total_gt = Int32(0), Int32(0), Int32(0)
                for w in cutlass.range_constexpr(8):
                    c_g = Int32(sh_wgt[w])
                    total_gt = total_gt + c_g
                    if Int32(w) < warp:
                        gt_before = gt_before + c_g
                        eq_before = eq_before + Int32(sh_weq[w])
                need_eq = Int32(BUDGET_GROUPS) - total_gt

                for t in cutlass.range(tiles):
                    col = w_start + t * Int32(32) + lane
                    is_g, is_e = Int32(0), Int32(0)
                    if col < N:
                        bits = Uint32(sh_bits[col]) if (use_smem != Int32(0)) else f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + col.to(Int64)]), Float32(0.0)))
                        if bits > thresh_bits:
                            is_g = Int32(1)
                        elif bits == thresh_bits:
                            is_e = Int32(1)
                    mg = ballot_sync_all(is_g)
                    me = ballot_sync_all(is_e)
                    pos = Int32(-1)
                    if is_g != Int32(0):
                        p_tmp = gt_before + popc_u32(mg & lane_mask)
                        if p_tmp < Int32(BUDGET_GROUPS):
                            pos = p_tmp
                    elif is_e != Int32(0):
                        erank = eq_before + popc_u32(me & lane_mask)
                        if erank < need_eq:
                            pos = total_gt + erank

                    if pos >= Int32(0):
                        gid = Int32(sh_ids[col]) if (use_smem != Int32(0)) else Int32(cand_ids[c_row + col.to(Int64)])
                        out_group_ids[o_grp_row + pos.to(Int64)] = gid
                        base_t = pos * Int32(GROUP_SIZE)
                        for r in cutlass.range_constexpr(4):
                            selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (
                                gid * Int32(GROUP_SIZE) + Int32(r)
                            )

                    gt_before = gt_before + popc_u32(mg)
                    eq_before = eq_before + popc_u32(me)


# =============================================================================
# Kernel Compilation Cache & Clean Python Runtime Wrapper
# =============================================================================

_COMPILED_CACHE: dict[tuple, object] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device_idx: int) -> int:
    if device_idx not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[device_idx] = int(torch.cuda.get_device_properties(device_idx).multi_processor_count)
    return _SM_COUNT_CACHE[device_idx]


def _ptr(t: torch.Tensor, dt):
    return make_ptr(dt, t.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=max(1, dt.width // 8))


def _dummy_ptrs():
    return (
        make_ptr(Float32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cutlass.AddressSpace.gmem, assumed_align=2),
        make_ptr(Float16, 16, cutlass.AddressSpace.gmem, assumed_align=2),
        make_ptr(Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int64, 16, cutlass.AddressSpace.gmem, assumed_align=8),
        make_ptr(Uint32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, 16, cutlass.AddressSpace.gmem, assumed_align=1),
    )


def _get_pack_kernel(device_idx: int, lsb_bits: int, pack_from_raw: bool):
    key = ("pack", int(device_idx), int(lsb_bits), bool(pack_from_raw))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, d_bf16, d_f16, d_i32, d_i64, _, d_u8 = _dummy_ptrs()
        k_pack = cute.compile(
            IsoIndexPackKernel(lsb_bits=lsb_bits, from_raw=pack_from_raw),
            (d_bf16, d_i64, d_i32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_u8, d_u8, d_f16),
            Int32(1), Float32(1e-6), st,
        )
        _COMPILED_CACHE[key] = k_pack
        return k_pack


def _get_commit_pack_kernel(device_idx: int, lsb_bits: int):
    key = ("commit_pack", int(device_idx), int(lsb_bits))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, d_bf16, d_f16, d_i32, d_i64, _, d_u8 = _dummy_ptrs()
        k_cp = cute.compile(
            IsoIndexCommitAndPackKernel(lsb_bits=lsb_bits),
            (
                d_bf16, d_i64, d_i64, d_i64, d_bf16, d_i64, d_i64, d_i32,
                d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32,
                d_u8, d_u8, d_f16,
            ),
            Int32(1), Int64(4), Int64(2), Float32(1e-6), st,
        )
        _COMPILED_CACHE[key] = k_cp
        return k_cp


def _get_prep_kernel(device_idx: int, apply_norm_rope: bool):
    key = ("prep", int(device_idx), bool(apply_norm_rope))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, d_bf16, _, d_i32, d_i64, _, d_u8 = _dummy_ptrs()
        k_prep = cute.compile(
            IsoIndexPrepKernel(apply_norm_rope=apply_norm_rope),
            (d_bf16, d_i64, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_u8, d_f32, d_i32, d_i32, d_i32),
            Int32(1), Float32(1e-6), st,
        )
        _COMPILED_CACHE[key] = k_prep
        return k_prep


def _get_commit_prep_kernel(device_idx: int, lsb_bits: int, apply_norm_rope: bool):
    key = ("commit_prep", int(device_idx), int(lsb_bits), bool(apply_norm_rope))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, d_bf16, d_f16, d_i32, d_i64, _, d_u8 = _dummy_ptrs()
        k_cp_prep = cute.compile(
            IsoIndexCommitAndPrepKernel(lsb_bits=lsb_bits, apply_norm_rope=apply_norm_rope),
            (d_bf16, d_i64, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_f32, d_u8, d_f32, d_i32, d_i32, d_i32),
            (d_bf16, d_i64, d_i64, d_bf16, d_i64, d_i64, d_i32, d_f32, d_f32, d_f32, d_f32, d_u8, d_u8, d_f16),
            Int32(1), Int64(4), Int64(2), Float32(1e-6), st,
        )
        _COMPILED_CACHE[key] = k_cp_prep
        return k_cp_prep


def _get_select_common_kernels(device_idx: int):
    key = ("sel_common", int(device_idx))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, _, d_f16, d_i32, d_i64, d_u32, _ = _dummy_ptrs()
        k_p1 = cute.compile(
            IsoIndexPass1Kernel(),
            (d_u32, d_f32, d_u32, d_f16, d_i32, d_i64, d_i64, d_i32, d_u32, d_i32, d_i32),
            Int32(1), Int64(64), Int64(2), Int32(1), Float32(1.0), st,
        )
        k_th = cute.compile(
            IsoIndexHistThreshKernel(),
            (d_i32, d_i32, d_f32),
            Int32(1), st,
        )
        k_flt = cute.compile(
            IsoIndexFilterKernel(),
            (d_u32, d_f32, d_i64, d_i64, d_i32, d_i32, d_i32, d_f32, d_i32),
            Int32(1), Int64(64), Int32(64), Int32(1), st,
        )
        k_tk = cute.compile(
            IsoIndexTopK512ExpandKernel(),
            (d_i32, d_f32, d_i32, d_i64, d_i64, d_i32, d_i32, d_i32),
            Int32(1), Int32(64), st,
        )
        bundle = (k_p1, k_th, k_flt, k_tk)
        _COMPILED_CACHE[key] = bundle
        return bundle


def _get_pass1_quad_kernel(device_idx: int):
    key = ("pass1_quad", int(device_idx))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, _, d_f16, d_i32, d_i64, d_u32, _ = _dummy_ptrs()
        k_p1q = cute.compile(
            IsoIndexPass1QuadKernel(),
            (d_u32, d_f32, d_u32, d_f16, d_i32, d_i64, d_i64, d_i32, d_u32, d_i32, d_i32),
            Int32(4), Int64(64), Int64(2), Int32(1), Float32(1.0), st,
        )
        _COMPILED_CACHE[key] = k_p1q
        return k_p1q


def _get_filter_vec4_kernel(device_idx: int):
    key = ("filter_vec4", int(device_idx))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, _, _, d_i32, d_i64, d_u32, _ = _dummy_ptrs()
        k_flt = cute.compile(
            IsoIndexFilterKernel(vec4=True),
            (d_u32, d_f32, d_i64, d_i64, d_i32, d_i32, d_i32, d_f32, d_i32),
            Int32(1), Int64(64), Int32(64), Int32(1), st,
        )
        _COMPILED_CACHE[key] = k_flt
        return k_flt


def _get_refine_kernel(device_idx: int, lsb_bits: int, cache_nc: bool = False):
    key = ("refine", int(device_idx), int(lsb_bits), bool(cache_nc))
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    with torch.cuda.device(device_idx):
        st = current_cuda_stream()
        d_f32, _, d_f16, d_i32, d_i64, d_u32, _ = _dummy_ptrs()
        k_ref = cute.compile(
            IsoIndexBalancedRefineKernel(lsb_bits=lsb_bits, cache_nc=cache_nc),
            (d_i32, d_i32, d_f32, d_f32, d_f32, d_u32, d_u32, d_f16, d_i32, d_i64, d_i32, d_f32),
            Int32(1), Int64(2), Int32(64), Int32(1), st,
        )
        _COMPILED_CACHE[key] = k_ref
        return k_ref


class IsoIndexPagedPool:
    """Paged MMA-lane 2+4b (24.5 B/tok/L) or 2+2b (16.5 B/tok/L) indexer cache pool."""

    def __init__(self, num_pages: int, lsb_bits: int, device: torch.device):
        if lsb_bits not in (2, 4):
            raise ValueError(f"lsb_bits must be 2 or 4, got {lsb_bits}")
        if int(num_pages) <= 0:
            raise ValueError(f"num_pages must be > 0, got {num_pages}")
        self.num_pages = int(num_pages)
        self.lsb_bits = int(lsb_bits)
        self.msb_u8 = torch.empty((num_pages, PAGE_SIZE_GROUPS, 32), device=device, dtype=torch.uint8)
        self.device = self.msb_u8.device
        self.msb_u32 = self.msb_u8.view(torch.uint32).view(num_pages, PAGE_SIZE_GROUPS, 8)
        lsb_bytes = 64 if lsb_bits == 4 else 32
        self.lsb_u8 = torch.empty((num_pages, PAGE_SIZE_GROUPS, lsb_bytes), device=self.device, dtype=torch.uint8)
        self.lsb_u32 = self.lsb_u8.view(torch.uint32).view(num_pages, PAGE_SIZE_GROUPS, lsb_bytes // 4)
        self.scale_s2 = torch.empty((num_pages, PAGE_SIZE_GROUPS), device=self.device, dtype=torch.float16)

    @property
    def nbytes(self) -> int:
        return (
            self.msb_u8.numel() * self.msb_u8.element_size()
            + self.lsb_u8.numel() * self.lsb_u8.element_size()
            + self.scale_s2.numel() * self.scale_s2.element_size()
        )

    @property
    def bytes_per_token(self) -> float:
        return self.nbytes / (self.num_pages * PAGE_SIZE_GROUPS * GROUP_SIZE)


class IsoIndexWorkspace:
    """Reusable CUDAGraph-safe workspace for a (max_batch, max_groups) configuration."""

    def __init__(
        self,
        max_batch: int,
        max_groups: int,
        lsb_bits: int,
        device: torch.device,
        max_batch_groups: int | None = None,
        allocate_selected_positions: bool = True,
    ):
        if lsb_bits not in (2, 4):
            raise ValueError(f"lsb_bits must be 2 or 4, got {lsb_bits}")
        if int(max_batch) <= 0 or int(max_groups) <= 0:
            raise ValueError(f"max_batch ({max_batch}) and max_groups ({max_groups}) must be > 0")
        self.max_batch = int(max_batch)
        self.max_groups = int(max_groups)
        self.lsb_bits = int(lsb_bits)
        self.max_batch_groups = (
            self.max_batch * self.max_groups if max_batch_groups is None else int(max_batch_groups)
        )
        if self.max_batch_groups < self.max_groups:
            raise ValueError(
                f"max_batch_groups ({self.max_batch_groups}) must be >= max_groups ({self.max_groups})"
            )

        self.q_tilde = torch.empty((max_batch, 4, 128), device=device, dtype=torch.float32)
        self.device = self.q_tilde.device
        self.q_fp8 = torch.empty((max_batch, 4, 128), device=self.device, dtype=torch.uint8)
        self.q_fp8_u32 = self.q_fp8.view(torch.uint32)
        self.q_meta = torch.empty((max_batch, 28), device=self.device, dtype=torch.float32)
        self.hist_L = torch.empty((max_batch, HIST_BINS), device=self.device, dtype=torch.int32)
        self.hist_U = torch.empty((max_batch, HIST_BINS), device=self.device, dtype=torch.int32)
        bg_shape = (max_batch, max_groups) if max_batch_groups is None else (self.max_batch_groups,)
        self.lu_scratch = torch.empty(bg_shape, device=self.device, dtype=torch.uint32)
        self.thresh = torch.empty((max_batch, 2), device=self.device, dtype=torch.float32)
        # Always allocate capacity >= slice_batch * eff_groups so candidate overflow is impossible (Audit M4!)
        self.surv_ids = torch.empty(bg_shape, device=self.device, dtype=torch.int32)
        self.cand_ids = torch.empty(bg_shape, device=self.device, dtype=torch.int32)
        self.cand_scores = torch.empty(bg_shape, device=self.device, dtype=torch.float32)
        self.counters = torch.empty((max_batch, 2), device=self.device, dtype=torch.int32)
        self.out_group_ids = torch.empty((max_batch, BUDGET_GROUPS), device=self.device, dtype=torch.int32)
        self.selected_positions = (
            torch.empty((max_batch, SELECTION_WIDTH), device=self.device, dtype=torch.int32)
            if allocate_selected_positions
            else None
        )
        self.lut, self.sub_thresh = compute_nested_tables(lsb_bits, self.device)
        self._dummy_f32 = torch.zeros((128,), device=self.device, dtype=torch.float32)
        self._dummy_i64 = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self._identity_req_ids = torch.arange(max_batch, device=self.device, dtype=torch.int64)

    @property
    def nbytes(self) -> int:
        tot = 0
        for t in (
            self.q_tilde, self.q_fp8, self.q_meta, self.hist_L, self.hist_U,
            self.lu_scratch, self.thresh, self.surv_ids, self.cand_ids,
            self.cand_scores, self.counters, self.out_group_ids,
            self.selected_positions, self.lut, self.sub_thresh,
        ):
            if t is not None:
                tot += t.numel() * t.element_size()
        return tot


def _require_tensor(t: torch.Tensor, name: str, dtype: torch.dtype, device: torch.device):
    if t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
    if t.device != device:
        raise ValueError(f"{name} must be on device {device}, got {t.device}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _require_gauge(gauge: IsoIndexGauge, device: torch.device):
    for nm, t, shp in (
        ("gauge.mu_k_nope", gauge.mu_k_nope, (64,)),
        ("gauge.gq_rope", gauge.gq_rope, (64,)),
        ("gauge.gk_rope", gauge.gk_rope, (64,)),
        ("gauge.GQ_nope", gauge.GQ_nope, (64, 64)),
        ("gauge.GK_nope", gauge.GK_nope, (64, 64)),
        ("gauge.rad128", gauge.rad128, (128,)),
    ):
        _require_tensor(t, nm, torch.float32, device)
        if tuple(t.shape) != shp:
            raise ValueError(f"{nm} shape {tuple(t.shape)} != {shp}")
    if (gauge.GQ_nope.data_ptr() % 16) != 0 or (gauge.GK_nope.data_ptr() % 16) != 0:
        raise ValueError("gauge.GQ_nope and gauge.GK_nope must be 16-byte aligned for v4 loads")


def _require_rope_tables(rope_cos: torch.Tensor, rope_sin: torch.Tensor, device: torch.device):
    _require_tensor(rope_cos, "rope_cos", torch.float32, device)
    _require_tensor(rope_sin, "rope_sin", torch.float32, device)
    if rope_cos.ndim != 2 or int(rope_cos.shape[0]) <= 0 or int(rope_cos.shape[1]) != (D_IDX_ROT // 2):
        raise ValueError(f"rope_cos shape {tuple(rope_cos.shape)} must be [max_seq>0, {D_IDX_ROT // 2}]")
    if tuple(rope_sin.shape) != tuple(rope_cos.shape):
        raise ValueError(f"rope_sin shape {tuple(rope_sin.shape)} != rope_cos shape {tuple(rope_cos.shape)}")


def _require_commit_inputs(
    B: int,
    dev: torch.device,
    raw_index_key: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
):
    _require_tensor(raw_index_key, "raw_index_key", torch.bfloat16, dev)
    if tuple(raw_index_key.shape) != (B, D_IDX):
        raise ValueError(f"raw_index_key shape {tuple(raw_index_key.shape)} != ({B}, {D_IDX})")
    _require_tensor(raw_state_slot_ids, "raw_state_slot_ids", torch.int64, dev)
    if raw_state_slot_ids.ndim != 1:
        raise ValueError(f"raw_state_slot_ids must be 1D, got shape {tuple(raw_state_slot_ids.shape)}")
    _require_tensor(raw_k_ring, "raw_k_ring", torch.bfloat16, dev)
    if raw_k_ring.ndim != 3 or int(raw_k_ring.shape[2]) != D_IDX or int(raw_k_ring.shape[1]) < GROUP_SIZE:
        raise ValueError(
            f"raw_k_ring shape {tuple(raw_k_ring.shape)} must be [max_slots, ring_cap>={GROUP_SIZE}, {D_IDX}]"
        )
    max_slots, ring_cap = int(raw_k_ring.shape[0]), int(raw_k_ring.shape[1])
    _require_tensor(raw_logical_positions, "raw_logical_positions", torch.int64, dev)
    if tuple(raw_logical_positions.shape) != (max_slots, ring_cap):
        raise ValueError(
            f"raw_logical_positions shape {tuple(raw_logical_positions.shape)} != ({max_slots}, {ring_cap})"
        )
    _require_tensor(raw_rope_positions, "raw_rope_positions", torch.int64, dev)
    if tuple(raw_rope_positions.shape) not in ((max_slots, ring_cap), (max_slots, ring_cap, 1)):
        raise ValueError(
            f"raw_rope_positions shape {tuple(raw_rope_positions.shape)} != ({max_slots}, {ring_cap}[, 1])"
        )
    _require_tensor(k_norm_w, "k_norm_w", torch.float32, dev)
    if tuple(k_norm_w.shape) != (D_IDX,):
        raise ValueError(f"k_norm_w shape {tuple(k_norm_w.shape)} != ({D_IDX},)")
    _require_rope_tables(rope_cos, rope_sin, dev)


def pack_groups_cutedsl(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexWorkspace,
    gauge: IsoIndexGauge,
    k_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    from_raw: bool = True,
    group_pos: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
):
    """Pack n_groups raw [n_groups, 4, 128] or pre-compressed [n_groups, 128] BF16 keys into `pool`."""
    if slot_mapping.ndim != 1:
        raise ValueError(f"slot_mapping must be 1D, got shape {tuple(slot_mapping.shape)}")
    n_groups = int(slot_mapping.shape[0])
    if n_groups == 0:
        return
    if pool.lsb_bits != ws.lsb_bits:
        raise ValueError(f"pool.lsb_bits ({pool.lsb_bits}) != ws.lsb_bits ({ws.lsb_bits})")
    if pool.device != ws.device:
        raise ValueError(f"pool.device ({pool.device}) != ws.device ({ws.device})")
    dev = pool.device
    _require_gauge(gauge, dev)
    _require_tensor(k_in, "k_in", torch.bfloat16, dev)
    _require_tensor(slot_mapping, "slot_mapping", torch.int32, dev)
    if from_raw:
        if tuple(k_in.shape) != (n_groups, GROUP_SIZE, D_IDX):
            raise ValueError(f"k_in shape {tuple(k_in.shape)} != ({n_groups}, {GROUP_SIZE}, {D_IDX})")
        if group_pos is None or k_norm_w is None or rope_cos is None or rope_sin is None:
            raise ValueError("from_raw=True requires group_pos, k_norm_w, rope_cos, rope_sin")
        _require_tensor(group_pos, "group_pos", torch.int64, dev)
        if tuple(group_pos.shape) != (n_groups,):
            raise ValueError(f"group_pos shape {tuple(group_pos.shape)} != ({n_groups},)")
        _require_tensor(k_norm_w, "k_norm_w", torch.float32, dev)
        if tuple(k_norm_w.shape) != (D_IDX,):
            raise ValueError(f"k_norm_w shape {tuple(k_norm_w.shape)} != ({D_IDX},)")
        _require_rope_tables(rope_cos, rope_sin, dev)
    else:
        if tuple(k_in.shape) != (n_groups, D_IDX):
            raise ValueError(f"k_in shape {tuple(k_in.shape)} != ({n_groups}, {D_IDX})")

    dev_idx = dev.index
    k_pack = _get_pack_kernel(dev_idx, pool.lsb_bits, from_raw)
    gp = group_pos if group_pos is not None else ws._dummy_i64
    kw = k_norm_w if k_norm_w is not None else ws._dummy_f32
    rc = rope_cos if rope_cos is not None else ws._dummy_f32
    rs = rope_sin if rope_sin is not None else ws._dummy_f32
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_pack(
            (
                _ptr(k_in, BFloat16),
                _ptr(gp, Int64),
                _ptr(slot_mapping, Int32),
                _ptr(kw, Float32),
                _ptr(rc, Float32),
                _ptr(rs, Float32),
                _ptr(gauge.mu_k_nope, Float32),
                _ptr(gauge.gk_rope, Float32),
                _ptr(gauge.GK_nope, Float32),
                _ptr(gauge.rad128, Float32),
                _ptr(ws.sub_thresh, Float32),
                _ptr(pool.msb_u8, Uint8),
                _ptr(pool.lsb_u8, Uint8),
                _ptr(pool.scale_s2, Float16),
            ),
            Int32(n_groups),
            Float32(rms_eps),
            st,
        )


def commit_and_pack_cutedsl(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexWorkspace,
    gauge: IsoIndexGauge,
    raw_index_key: torch.Tensor,          # [B, 128] BF16
    request_ids: torch.Tensor,            # [B] i64
    query_positions: torch.Tensor,        # [B] i64
    raw_state_slot_ids: torch.Tensor,     # [num_reqs] i64
    raw_k_ring: torch.Tensor,             # [max_slots, ring_cap, 128] BF16
    raw_logical_positions: torch.Tensor,  # [max_slots, ring_cap] i64
    raw_rope_positions: torch.Tensor,     # [max_slots, ring_cap] or [max_slots, ring_cap, 1] i64
    comp_block_table: torch.Tensor,       # [num_reqs, table_stride] i32
    k_norm_w: torch.Tensor,               # [128] f32
    rope_cos: torch.Tensor,               # [max_seq, 32] f32
    rope_sin: torch.Tensor,               # [max_seq, 32] f32
    rms_eps: float = 1e-6,
):
    """
    Fused 1-kernel drop-in equivalent of `b12x` `commit_raw_ring` + `compress_completed_groups`:
    Commits every row's raw key into `raw_k_ring` and compresses+packs any closing group
    (`(pos + 1) % 4 == 0`) directly from `raw_k_ring` into `pool` via `comp_block_table`.
    100% CUDAGraph-capturable. Assumes at most one row per active `request_id` per launch
    (standard 1-token-per-request decode; duplicate `req_id` commits in one launch are unsynchronized).
    """
    B = int(raw_index_key.shape[0])
    if B <= 0:
        return
    if pool.lsb_bits != ws.lsb_bits:
        raise ValueError(f"pool.lsb_bits ({pool.lsb_bits}) != ws.lsb_bits ({ws.lsb_bits})")
    if pool.device != ws.device:
        raise ValueError(f"pool.device ({pool.device}) != ws.device ({ws.device})")
    dev = pool.device
    _require_gauge(gauge, dev)
    _require_tensor(request_ids, "request_ids", torch.int64, dev)
    if tuple(request_ids.shape) != (B,):
        raise ValueError(f"request_ids shape {tuple(request_ids.shape)} != ({B},)")
    _require_tensor(query_positions, "query_positions", torch.int64, dev)
    if tuple(query_positions.shape) != (B,):
        raise ValueError(f"query_positions shape {tuple(query_positions.shape)} != ({B},)")
    _require_tensor(comp_block_table, "comp_block_table", torch.int32, dev)
    if comp_block_table.ndim != 2:
        raise ValueError(f"comp_block_table must be 2D, got shape {tuple(comp_block_table.shape)}")
    _require_commit_inputs(
        B, dev, raw_index_key, raw_state_slot_ids, raw_k_ring,
        raw_logical_positions, raw_rope_positions, k_norm_w, rope_cos, rope_sin,
    )

    ring_cap = int(raw_k_ring.shape[1])
    table_stride = int(comp_block_table.shape[1])
    dev_idx = dev.index
    k_cp = _get_commit_pack_kernel(dev_idx, pool.lsb_bits)
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_cp(
            (
                _ptr(raw_index_key, BFloat16),
                _ptr(request_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(raw_state_slot_ids, Int64),
                _ptr(raw_k_ring, BFloat16),
                _ptr(raw_logical_positions, Int64),
                _ptr(raw_rope_positions, Int64),
                _ptr(comp_block_table, Int32),
                _ptr(k_norm_w, Float32),
                _ptr(rope_cos, Float32),
                _ptr(rope_sin, Float32),
                _ptr(gauge.mu_k_nope, Float32),
                _ptr(gauge.gk_rope, Float32),
                _ptr(gauge.GK_nope, Float32),
                _ptr(gauge.rad128, Float32),
                _ptr(ws.sub_thresh, Float32),
                _ptr(pool.msb_u8, Uint8),
                _ptr(pool.lsb_u8, Uint8),
                _ptr(pool.scale_s2, Float16),
            ),
            Int32(B),
            Int64(ring_cap),
            Int64(table_stride),
            Float32(rms_eps),
            st,
        )


def select_positions_cutedsl(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexWorkspace,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,         # [B, 4, 128] BF16
    comp_block_table: torch.Tensor,    # [num_reqs, table_stride] i32
    query_positions: torch.Tensor,     # [B] i64
    sequence_lengths: torch.Tensor,    # [num_reqs] i32
    request_ids: torch.Tensor | None = None,  # [B] i64 (defaults to arange(B))
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    z_param: float = 1.0,
    apply_norm_rope: bool = True,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    ctas_p1: int | None = None,
    ctas_flt: int | None = None,
    ctas_ref: int | None = None,
) -> torch.Tensor:
    """
    Run full IsoIndex Stage 1 ([optional horizontal-fused CommitAndPack || Prep] -> Pass1 ->
    HistThresh -> Filter -> Refine -> TopK512Expand) and return `ws.selected_positions[:B]`
    (`int32 [B, 2051]`). 100% CUDAGraph-capturable. Supports arbitrary non-identity `request_ids`
    (when `raw_index_key` is provided, assumes at most one commit row per active `request_id`).
    """
    B = int(index_query.shape[0])
    if B <= 0 or B > ws.max_batch:
        raise ValueError(f"Batch size B={B} out of workspace bounds [1, {ws.max_batch}]")
    if ws.selected_positions is None:
        raise ValueError("select_positions_cutedsl requires ws.selected_positions (allocate_selected_positions=True)")
    if B * ws.max_groups > ws.max_batch_groups:
        raise ValueError(
            f"B * ws.max_groups ({B * ws.max_groups}) exceeds ws.max_batch_groups ({ws.max_batch_groups})"
        )
    if pool.lsb_bits != ws.lsb_bits:
        raise ValueError(f"pool.lsb_bits ({pool.lsb_bits}) != ws.lsb_bits ({ws.lsb_bits})")
    if pool.device != ws.device:
        raise ValueError(f"pool.device ({pool.device}) != ws.device ({ws.device})")
    dev = pool.device
    _require_gauge(gauge, dev)
    _require_tensor(index_query, "index_query", torch.bfloat16, dev)
    if tuple(index_query.shape) != (B, H_IDX, D_IDX):
        raise ValueError(f"index_query shape {tuple(index_query.shape)} != ({B}, {H_IDX}, {D_IDX})")
    _require_tensor(comp_block_table, "comp_block_table", torch.int32, dev)
    if comp_block_table.ndim != 2:
        raise ValueError(f"comp_block_table must be 2D, got shape {tuple(comp_block_table.shape)}")
    _require_tensor(query_positions, "query_positions", torch.int64, dev)
    if tuple(query_positions.shape) != (B,):
        raise ValueError(f"query_positions shape {tuple(query_positions.shape)} != ({B},)")
    _require_tensor(sequence_lengths, "sequence_lengths", torch.int32, dev)
    if sequence_lengths.ndim != 1:
        raise ValueError(f"sequence_lengths must be 1D, got shape {tuple(sequence_lengths.shape)}")
    if request_ids is None:
        req_ids = ws._identity_req_ids
    else:
        _require_tensor(request_ids, "request_ids", torch.int64, dev)
        if tuple(request_ids.shape) != (B,):
            raise ValueError(f"request_ids shape {tuple(request_ids.shape)} != ({B},)")
        req_ids = request_ids
    if apply_norm_rope:
        if q_norm_w is None or rope_cos is None or rope_sin is None:
            raise ValueError("apply_norm_rope=True requires q_norm_w, rope_cos, rope_sin")
        _require_tensor(q_norm_w, "q_norm_w", torch.float32, dev)
        if tuple(q_norm_w.shape) != (D_IDX,):
            raise ValueError(f"q_norm_w shape {tuple(q_norm_w.shape)} != ({D_IDX},)")
        _require_rope_tables(rope_cos, rope_sin, dev)

    # Validate optional online ring commit + closing-group pack (100% symmetric with b12x.attention.qsa.run!)
    has_commit = raw_index_key is not None
    if has_commit:
        if (
            raw_state_slot_ids is None or raw_k_ring is None
            or raw_logical_positions is None or raw_rope_positions is None
            or k_norm_w is None or rope_cos is None or rope_sin is None
        ):
            raise ValueError(
                "raw_index_key requires raw_state_slot_ids, raw_k_ring, raw_logical_positions, "
                "raw_rope_positions, k_norm_w, rope_cos, rope_sin"
            )
        _require_commit_inputs(
            B, dev, raw_index_key, raw_state_slot_ids, raw_k_ring,
            raw_logical_positions, raw_rope_positions, k_norm_w, rope_cos, rope_sin,
        )

    dev_idx = dev.index
    k_p1, k_th, k_flt, k_tk = _get_select_common_kernels(dev_idx)
    k_ref = _get_refine_kernel(dev_idx, pool.lsb_bits)

    sm_cnt = _get_sm_count(dev_idx)
    max_G = ws.max_groups
    table_stride = int(comp_block_table.shape[1])
    if ctas_p1 is None:
        ctas_p1 = min((max_G + 63) // 64, max(1, (6 * sm_cnt) // B))
    if ctas_flt is None:
        ctas_flt = min((max_G + 255) // 256, max(1, (6 * sm_cnt) // B))
    if ctas_ref is None:
        ctas_ref = max(1, (8 * sm_cnt) // B)
    if ctas_p1 <= 0 or ctas_flt <= 0 or ctas_ref <= 0:
        raise ValueError(f"CTA counts must be > 0, got ctas_p1={ctas_p1}, ctas_flt={ctas_flt}, ctas_ref={ctas_ref}")

    qw = q_norm_w if q_norm_w is not None else ws._dummy_f32
    rc = rope_cos if rope_cos is not None else ws._dummy_f32
    rs = rope_sin if rope_sin is not None else ws._dummy_f32

    prep_ptrs = (
        _ptr(index_query, BFloat16),
        _ptr(query_positions, Int64),
        _ptr(qw, Float32),
        _ptr(rc, Float32),
        _ptr(rs, Float32),
        _ptr(gauge.mu_k_nope, Float32),
        _ptr(gauge.gq_rope, Float32),
        _ptr(gauge.GQ_nope, Float32),
        _ptr(gauge.rad128, Float32),
        _ptr(ws.q_tilde, Float32),
        _ptr(ws.q_fp8, Uint8),
        _ptr(ws.q_meta, Float32),
        _ptr(ws.hist_L, Int32),
        _ptr(ws.hist_U, Int32),
        _ptr(ws.counters, Int32),
    )

    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        if has_commit:
            k_cp_prep = _get_commit_prep_kernel(dev_idx, pool.lsb_bits, apply_norm_rope)
            cp_ptrs = (
                _ptr(raw_index_key, BFloat16),
                _ptr(req_ids, Int64),
                _ptr(raw_state_slot_ids, Int64),
                _ptr(raw_k_ring, BFloat16),
                _ptr(raw_logical_positions, Int64),
                _ptr(raw_rope_positions, Int64),
                _ptr(comp_block_table, Int32),
                _ptr(k_norm_w, Float32),
                _ptr(gauge.gk_rope, Float32),
                _ptr(gauge.GK_nope, Float32),
                _ptr(ws.sub_thresh, Float32),
                _ptr(pool.msb_u8, Uint8),
                _ptr(pool.lsb_u8, Uint8),
                _ptr(pool.scale_s2, Float16),
            )
            k_cp_prep(
                prep_ptrs, cp_ptrs, Int32(B), Int64(int(raw_k_ring.shape[1])),
                Int64(table_stride), Float32(rms_eps), st,
            )
        else:
            k_prep = _get_prep_kernel(dev_idx, apply_norm_rope)
            k_prep(prep_ptrs, Int32(B), Float32(rms_eps), st)
        k_p1(
            (
                _ptr(ws.q_fp8_u32, Uint32),
                _ptr(ws.q_meta, Float32),
                _ptr(pool.msb_u32, Uint32),
                _ptr(pool.scale_s2, Float16),
                _ptr(comp_block_table, Int32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.lu_scratch, Uint32),
                _ptr(ws.hist_L, Int32),
                _ptr(ws.hist_U, Int32),
            ),
            Int32(B),
            Int64(max_G),
            Int64(table_stride),
            Int32(ctas_p1),
            Float32(z_param),
            st,
        )
        k_th(
            (_ptr(ws.hist_L, Int32), _ptr(ws.hist_U, Int32), _ptr(ws.thresh, Float32)),
            Int32(B),
            st,
        )
        k_flt(
            (
                _ptr(ws.lu_scratch, Uint32),
                _ptr(ws.thresh, Float32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.surv_ids, Int32),
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
                _ptr(ws.counters, Int32),
            ),
            Int32(B),
            Int64(max_G),
            Int32(max_G),
            Int32(ctas_flt),
            st,
        )
        k_ref(
            (
                _ptr(ws.surv_ids, Int32),
                _ptr(ws.counters, Int32),
                _ptr(ws.q_tilde, Float32),
                _ptr(ws.q_meta, Float32),
                _ptr(ws.lut, Float32),
                _ptr(pool.msb_u32, Uint32),
                _ptr(pool.lsb_u32, Uint32),
                _ptr(pool.scale_s2, Float16),
                _ptr(comp_block_table, Int32),
                _ptr(req_ids, Int64),
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
            ),
            Int32(B),
            Int64(table_stride),
            Int32(max_G),
            Int32(ctas_ref),
            st,
        )
        k_tk(
            (
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
                _ptr(ws.counters, Int32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.out_group_ids, Int32),
                _ptr(ws.selected_positions, Int32),
            ),
            Int32(B),
            Int32(max_G),
            st,
        )
    return ws.selected_positions[:B]


def select_positions_prefill_cutedsl(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexWorkspace,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,            # [T_q, 4, 128] BF16
    comp_block_table: torch.Tensor,       # [num_reqs, table_stride] i32
    query_positions: torch.Tensor,        # [T_q] i64
    sequence_lengths: torch.Tensor,       # [num_reqs] i32
    selected_positions_out: torch.Tensor, # [T_q, 2051] i32 (written directly, zero copy!)
    request_ids: torch.Tensor | None = None,
    z_param: float = 1.0,
    apply_norm_rope: bool = True,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    q_blk: int | None = None,
    cur_max_groups: int | None = None,
) -> torch.Tensor:
    """
    High-throughput pure-CuTeDSL chunked prefill Stage-1 selector (100% bit-exact to select_positions_cutedsl):
      - Validates all inputs and builds invariant pointers ONCE per chunk (zero per-slice validation overhead).
      - Uses IsoIndexPass1QuadKernel (4-query / 2-pair key-reuse tiling + 1-wave SM alignment) +
        128-bit vec4 Filter + L1/L2-cached BalancedRefine.
      - Writes directly into `selected_positions_out` (zero slice `.copy_()`).
      - Optional `cur_max_groups`: host-known upper bound on every query's effective group count
        `min(query_position + 1, seq_len) // 4` in this call (e.g., `chunk_end // 4` during causal
        chunked prefill). Enables zero-sync dynamic L2-resident `lu_stride` and adaptive wave-aligned `q_blk`.
      - All entries of `request_ids` must be valid request indices in `[0, sequence_lengths.shape[0])`.
    """
    T_q = int(index_query.shape[0])
    if T_q <= 0:
        return selected_positions_out
    if pool.lsb_bits != ws.lsb_bits:
        raise ValueError(f"pool.lsb_bits ({pool.lsb_bits}) != ws.lsb_bits ({ws.lsb_bits})")
    if pool.device != ws.device:
        raise ValueError(f"pool.device ({pool.device}) != ws.device ({ws.device})")
    dev = pool.device
    _require_gauge(gauge, dev)
    _require_tensor(index_query, "index_query", torch.bfloat16, dev)
    if tuple(index_query.shape) != (T_q, H_IDX, D_IDX):
        raise ValueError(f"index_query shape {tuple(index_query.shape)} != ({T_q}, {H_IDX}, {D_IDX})")
    _require_tensor(comp_block_table, "comp_block_table", torch.int32, dev)
    if comp_block_table.ndim != 2:
        raise ValueError(f"comp_block_table must be 2D, got shape {tuple(comp_block_table.shape)}")
    _require_tensor(query_positions, "query_positions", torch.int64, dev)
    if tuple(query_positions.shape) != (T_q,):
        raise ValueError(f"query_positions shape {tuple(query_positions.shape)} != ({T_q},)")
    _require_tensor(sequence_lengths, "sequence_lengths", torch.int32, dev)
    if sequence_lengths.ndim != 1:
        raise ValueError(f"sequence_lengths must be 1D, got shape {tuple(sequence_lengths.shape)}")
    _require_tensor(selected_positions_out, "selected_positions_out", torch.int32, dev)
    if tuple(selected_positions_out.shape) != (T_q, SELECTION_WIDTH):
        raise ValueError(
            f"selected_positions_out shape {tuple(selected_positions_out.shape)} != ({T_q}, {SELECTION_WIDTH})"
        )
    if request_ids is None:
        if T_q > ws.max_batch:
            raise ValueError(f"request_ids=None requires T_q ({T_q}) <= ws.max_batch ({ws.max_batch})")
        if int(sequence_lengths.shape[0]) < T_q or int(comp_block_table.shape[0]) < T_q:
            raise ValueError(
                f"request_ids=None requires sequence_lengths ({sequence_lengths.shape[0]}) and "
                f"comp_block_table ({comp_block_table.shape[0]}) to have >= T_q ({T_q}) rows"
            )
        req_ids = ws._identity_req_ids
    else:
        _require_tensor(request_ids, "request_ids", torch.int64, dev)
        if tuple(request_ids.shape) != (T_q,):
            raise ValueError(f"request_ids shape {tuple(request_ids.shape)} != ({T_q},)")
        req_ids = request_ids
    if apply_norm_rope:
        if q_norm_w is None or rope_cos is None or rope_sin is None:
            raise ValueError("apply_norm_rope=True requires q_norm_w, rope_cos, rope_sin")
        _require_tensor(q_norm_w, "q_norm_w", torch.float32, dev)
        if tuple(q_norm_w.shape) != (D_IDX,):
            raise ValueError(f"q_norm_w shape {tuple(q_norm_w.shape)} != ({D_IDX},)")
        _require_rope_tables(rope_cos, rope_sin, dev)

    dev_idx = dev.index
    k_prep = _get_prep_kernel(dev_idx, apply_norm_rope)
    _, k_th, _, k_tk = _get_select_common_kernels(dev_idx)
    k_p1q = _get_pass1_quad_kernel(dev_idx)
    k_flt = _get_filter_vec4_kernel(dev_idx)
    k_ref = _get_refine_kernel(dev_idx, pool.lsb_bits, cache_nc=True)

    sm_cnt = _get_sm_count(dev_idx)
    table_stride = int(comp_block_table.shape[1])
    if cur_max_groups is None:
        eff_G = ws.max_groups
    else:
        cmg = int(cur_max_groups)
        if cmg <= 0 or cmg > ws.max_groups:
            raise ValueError(f"cur_max_groups ({cmg}) out of bounds [1, {ws.max_groups}]")
        # Round up to multiple of 4 for 16B-aligned vec4 Filter (never exceeding ws.max_groups)
        eff_G = min(ws.max_groups, ((cmg + 3) // 4) * 4)

    max_q_fit = min(T_q, ws.max_batch, 65535, ws.max_batch_groups // eff_G)
    if max_q_fit <= 0:
        raise ValueError(
            f"Workspace capacity max_batch_groups={ws.max_batch_groups} too small for eff_G={eff_G}"
        )
    if q_blk is None:
        # Keep lu_scratch <= 100 MiB (L2-resident on SM120 128 MiB L2) & wave-aligned to 2*SM!
        l2_q_cap = max(1, (25 * 1024 * 1024) // eff_G)
        q_cap = min(max_q_fit, l2_q_cap)
        wave_q = max(4, ((2 * sm_cnt) // 4) * 4)  # 376 on RTX PRO 6000 (94 quads -> 4*94 = 376 CTAs = 1.00 wave!)
        if q_cap >= T_q:
            q_blk = T_q
        elif q_cap >= wave_q:
            q_blk = (q_cap // wave_q) * wave_q
        else:
            q_blk = max(1, (q_cap // 4) * 4) if q_cap >= 4 else q_cap
    else:
        if int(q_blk) <= 0:
            raise ValueError(f"q_blk must be > 0, got {q_blk}")
        q_blk = min(int(q_blk), max_q_fit)

    qw = q_norm_w if q_norm_w is not None else ws._dummy_f32
    rc = rope_cos if rope_cos is not None else ws._dummy_f32
    rs = rope_sin if rope_sin is not None else ws._dummy_f32

    # Build ALL invariant device pointers ONCE outside the slice loop!
    p_qw = _ptr(qw, Float32)
    p_rc = _ptr(rc, Float32)
    p_rs = _ptr(rs, Float32)
    p_mu = _ptr(gauge.mu_k_nope, Float32)
    p_gqr = _ptr(gauge.gq_rope, Float32)
    p_gqn = _ptr(gauge.GQ_nope, Float32)
    p_rad = _ptr(gauge.rad128, Float32)
    p_qtilde = _ptr(ws.q_tilde, Float32)
    p_qfp8_u8 = _ptr(ws.q_fp8, Uint8)
    p_qfp8_u32 = _ptr(ws.q_fp8_u32, Uint32)
    p_qmeta = _ptr(ws.q_meta, Float32)
    p_hL = _ptr(ws.hist_L, Int32)
    p_hU = _ptr(ws.hist_U, Int32)
    p_cnt = _ptr(ws.counters, Int32)
    p_msb = _ptr(pool.msb_u32, Uint32)
    p_lsb = _ptr(pool.lsb_u32, Uint32)
    p_s2 = _ptr(pool.scale_s2, Float16)
    p_bt = _ptr(comp_block_table, Int32)
    p_seql = _ptr(sequence_lengths, Int32)
    p_lu = _ptr(ws.lu_scratch, Uint32)
    p_thr = _ptr(ws.thresh, Float32)
    p_surv = _ptr(ws.surv_ids, Int32)
    p_cids = _ptr(ws.cand_ids, Int32)
    p_csc = _ptr(ws.cand_scores, Float32)
    p_lut = _ptr(ws.lut, Float32)
    p_outg = _ptr(ws.out_group_ids, Int32)

    iq_base = index_query.data_ptr()
    qp_base = query_positions.data_ptr()
    rq_base = req_ids.data_ptr()
    sel_base = selected_positions_out.data_ptr()

    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        for qs in range(0, T_q, q_blk):
            nb = min(q_blk, T_q - qs)
            p_iq = make_ptr(BFloat16, iq_base + qs * H_IDX * D_IDX * 2, cutlass.AddressSpace.gmem, assumed_align=2)
            p_qp = make_ptr(Int64, qp_base + qs * 8, cutlass.AddressSpace.gmem, assumed_align=8)
            p_rq = make_ptr(Int64, rq_base + qs * 8, cutlass.AddressSpace.gmem, assumed_align=8)
            p_sel = make_ptr(Int32, sel_base + qs * SELECTION_WIDTH * 4, cutlass.AddressSpace.gmem, assumed_align=4)

            n_quads = (nb + 3) // 4
            ctas_p1 = min((eff_G + 127) // 128, max(1, (2 * sm_cnt) // n_quads))
            ctas_flt = min((eff_G + 1023) // 1024, max(1, (6 * sm_cnt) // nb))
            ctas_ref = max(1, (16 * sm_cnt) // nb)

            k_prep(
                (p_iq, p_qp, p_qw, p_rc, p_rs, p_mu, p_gqr, p_gqn, p_rad,
                 p_qtilde, p_qfp8_u8, p_qmeta, p_hL, p_hU, p_cnt),
                Int32(nb), Float32(rms_eps), st,
            )
            k_p1q(
                (p_qfp8_u32, p_qmeta, p_msb, p_s2, p_bt, p_rq, p_qp, p_seql, p_lu, p_hL, p_hU),
                Int32(nb), Int64(eff_G), Int64(table_stride), Int32(ctas_p1), Float32(z_param), st,
            )
            k_th((p_hL, p_hU, p_thr), Int32(nb), st)
            k_flt(
                (p_lu, p_thr, p_rq, p_qp, p_seql, p_surv, p_cids, p_csc, p_cnt),
                Int32(nb), Int64(eff_G), Int32(eff_G), Int32(ctas_flt), st,
            )
            k_ref(
                (p_surv, p_cnt, p_qtilde, p_qmeta, p_lut, p_msb, p_lsb, p_s2, p_bt, p_rq, p_cids, p_csc),
                Int32(nb), Int64(table_stride), Int32(eff_G), Int32(ctas_ref), st,
            )
            k_tk(
                (p_cids, p_csc, p_cnt, p_rq, p_qp, p_seql, p_outg, p_sel),
                Int32(nb), Int32(eff_G), st,
            )
    return selected_positions_out


def run_isoindex_qsa_e2e(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexWorkspace,
    gauge: IsoIndexGauge,
    query: torch.Tensor,               # [B, 16, 256] BF16
    index_query: torch.Tensor,         # [B, 4, 128] BF16
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_block_table: torch.Tensor,    # [num_reqs, main_table_w] i32
    comp_block_table: torch.Tensor,    # [num_reqs, comp_table_w] i32
    request_ids: torch.Tensor,         # [B] i64
    query_positions: torch.Tensor,     # [B] i64
    sequence_lengths: torch.Tensor,    # [num_reqs] i32
    output: torch.Tensor,              # [B, 16, 256] BF16
    partial_output: torch.Tensor,      # [B, splits, 16, 256] f32
    partial_lse: torch.Tensor,         # [B, splits, 16] f32
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    softmax_scale: float = 1.0 / 16.0,
    attention_splits: int = 16,
    direct: bool = False,
    z_param: float = 1.0,
    apply_norm_rope: bool = True,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    ctas_p1: int | None = None,
    ctas_flt: int | None = None,
    ctas_ref: int | None = None,
) -> torch.Tensor:
    """Full end-to-end QSA decode: IsoIndex CuTeDSL Stage-1 -> b12x Stage-2 Sparse Paged GQA."""
    from b12x.attention import qsa

    sel_pos = select_positions_cutedsl(
        pool=pool, ws=ws, gauge=gauge,
        index_query=index_query, comp_block_table=comp_block_table,
        query_positions=query_positions, sequence_lengths=sequence_lengths,
        request_ids=request_ids,
        raw_index_key=raw_index_key, raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring, raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions, k_norm_w=k_norm_w,
        z_param=z_param, apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w, rope_cos=rope_cos, rope_sin=rope_sin, rms_eps=rms_eps,
        ctas_p1=ctas_p1, ctas_flt=ctas_flt, ctas_ref=ctas_ref,
    )
    return qsa.launch_sparse_paged_gqa(
        query=query,
        key_cache=main_k_cache,
        value_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        key_scales=main_k_scales,
        value_scales=main_v_scales,
        block_table=main_block_table,
        request_ids=request_ids,
        selected_positions=sel_pos,
        query_positions=query_positions,
        output=output,
        output_lse=None,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=softmax_scale,
        block_n=16,
        splits=attention_splits,
        direct=direct,
    )
