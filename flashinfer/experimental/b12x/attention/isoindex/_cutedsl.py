"""IsoIndex: Pure CuTeDSL Bit-Plane Indexer for Native ReLU-Indexed Sparse Attention (QSA).

Implements:
  1. Mean-Centered Block Bures-Wasserstein Dual Gauge + H128 (position-commuting on [RoPE; NoPE])
  2. True Bit-Plane Nested 2+4b (24.5 B/tok/L) and 2+2b (16.5 B/tok/L) MMA-Lane Paged Codecs
     with zero-storage Gaussian residual scale e2 = 0.3428 * s2 (8.5 B/tok/L Pass-1 read)
  3. Kink-Corrected Bachelier-Stein Two-Sided Safe Top-512 Screening via SM12x FP8-MMA
     (mma_m16n8k32_f32_e4m3 + prmt.b32 0x4234B4C2) + IEEE-754 1024-bin Histogram
  4. Warp-Uniform L2-Resident Filter -> Load-Balanced Vectorized 8-Lane Refine -> Parallel
     8-Warp Prefix Compact Top-512 + Fused Group-to-Token Expansion -> b12x Stage-2 Handoff

All kernels compile through ``b12x._lib.compiler`` (disk-cached, worker-compilable,
and freeze-checked) and are CUDA-graph capturable across uniform and ragged batches.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    planning,
    program_keys,
    record_program,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    atomic_add_shared_i32,
    ld_shared_v4_f32,
    red_add_global_i32,
    red_add_shared_i32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.conversion import f16x2_to_f32x2
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v2_u32,
    ld_global_nc_v4_f32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import (
    byte_perm,
    f32_to_raw_bits,
    pack_f32x2_to_half2,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.l2 import get_l2_cache_size
from b12x._lib.utils.pointers import make_ptr

from ._gauges import COARSE_EDGE, D_IDX, IsoIndexGauge

# Architecture constants (Qwen4 QSA geometry: d_I=128, d_rot=64, H_I=4, ratio=4, budget=2048)
H_IDX = 4
GROUP_SIZE = 4
BUDGET_GROUPS = 512
SELECTION_WIDTH = BUDGET_GROUPS * GROUP_SIZE + (GROUP_SIZE - 1)  # 2051
PAGE_SIZE_GROUPS = 32  # 128 tokens / page (matches b12x compressed_page_size=32)

# Histogram constants: IEEE-754 log-linear bins [0.015625 .. 1008.0], 64 bins/octave (1.56% rel res)
HIST_BINS = 1024
HIST_BASE_BITS = 0x3C800000
HIST_SHIFT = 17
# TopK512Expand SMEM candidate cache cap: 7168*4 (sh_bits) + 1024*4 (sh_hist) + 112 = 32,880 B <= 33,109 B
# (3 CTAs/SM boundary on SM120/SM121 with 100 KiB SMEM/SM and 1 KiB reserved/CTA).
TOPK_SMEM_CAP = 7168

# FP8-snapped 2-bit levels packed in one u32: [-2.5 (0xC2), -0.75 (0xB4), +0.75 (0x34), +2.5 (0x42)]
FP8_2B_PALETTE = 0x4234B4C2
ALPHA_2B = 1.6553
DERIVED_E2_RATIO = 0.3428  # Exact Gaussian residual RMS / s2 for 2-bit FP8-snapped quantizer
INV_SQRT_128 = 0.08838834764831845


# =============================================================================
# PTX Inline-Asm Helpers
# =============================================================================


@dsl_user_op
def ex2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sqrt_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rsqrt_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cs_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Streaming 32-bit load (.cs) with side effects to prevent speculative hoisting past guards."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_u32_guarded(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Read-only cached 32-bit load (.nc) with side effects so LLVM cannot hoist it past bounds guards."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_i32_guarded(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Read-only cached 32-bit signed load (.nc) pinned against hoisting or sinking across stores."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_f16_as_f32_guarded(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Read-only cached fp16 load (.nc) widened to f32, pinned against hoisting or sinking."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.nc.b16 h, [$1]; cvt.f32.f16 $0, h; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ballot_sync_all(pred: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc_u32(x: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32x2_to_e4m3x2_u32(hi: Float32, lo: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack (lo -> [7:0], hi -> [15:8]) as FP8 E4M3FN."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, $1, $2; cvt.u32.u16 $0, r; }",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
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
# Shared Device Helpers (Bures Gauge + FWHT-128 + Bit-Plane Pack + Bachelier-Stein)
# =============================================================================


class _IsoIndexTransformMixin:
    """Shared device primitives for Pack, Prep, and horizontally fused CommitAndPrep."""

    @cute.jit
    def _load_64x64_smem_v4(self, g_ptr, g_sm, tid):
        """Cooperatively preload a 16B-aligned [64, 64] f32 matrix into SMEM across 128 threads."""
        g_sm_addr = smem_ptr_to_u32(g_sm.iterator)
        base_ptr = g_ptr.toint()
        for wave in cutlass.range_constexpr(2):
            off0 = Int32((wave * 4 + 0) * 512) + tid * Int32(4)
            off1 = Int32((wave * 4 + 1) * 512) + tid * Int32(4)
            off2 = Int32((wave * 4 + 2) * 512) + tid * Int32(4)
            off3 = Int32((wave * 4 + 3) * 512) + tid * Int32(4)
            a0, a1, a2, a3 = ld_global_nc_v4_f32(base_ptr + off0.to(Int64) * Int64(4))
            b0, b1, b2, b3 = ld_global_nc_v4_f32(base_ptr + off1.to(Int64) * Int64(4))
            c0, c1, c2, c3 = ld_global_nc_v4_f32(base_ptr + off2.to(Int64) * Int64(4))
            d0, d1, d2, d3 = ld_global_nc_v4_f32(base_ptr + off3.to(Int64) * Int64(4))
            st_shared_v4_f32(g_sm_addr + off0 * Int32(4), a0, a1, a2, a3)
            st_shared_v4_f32(g_sm_addr + off1 * Int32(4), b0, b1, b2, b3)
            st_shared_v4_f32(g_sm_addr + off2 * Int32(4), c0, c1, c2, c3)
            st_shared_v4_f32(g_sm_addr + off3 * Int32(4), d0, d1, d2, d3)

    @cute.jit
    def _matvec_nope64(self, vec_sm, g_sm, base_off, lane):
        """Multiply a 64-element NoPE vector in SMEM by a symmetric [64, 64] gauge in SMEM."""
        n0, n1 = Float32(0.0), Float32(0.0)
        for k0 in cutlass.range_constexpr(16):
            k_base = k0 * 4
            xv0 = Float32(vec_sm[base_off + Int32(k_base + 0)])
            xv1 = Float32(vec_sm[base_off + Int32(k_base + 1)])
            xv2 = Float32(vec_sm[base_off + Int32(k_base + 2)])
            xv3 = Float32(vec_sm[base_off + Int32(k_base + 3)])
            n0 = (
                n0
                + xv0 * Float32(g_sm[Int32((k_base + 0) * 64) + lane])
                + xv1 * Float32(g_sm[Int32((k_base + 1) * 64) + lane])
                + xv2 * Float32(g_sm[Int32((k_base + 2) * 64) + lane])
                + xv3 * Float32(g_sm[Int32((k_base + 3) * 64) + lane])
            )
            n1 = (
                n1
                + xv0 * Float32(g_sm[Int32((k_base + 0) * 64 + 32) + lane])
                + xv1 * Float32(g_sm[Int32((k_base + 1) * 64 + 32) + lane])
                + xv2 * Float32(g_sm[Int32((k_base + 2) * 64 + 32) + lane])
                + xv3 * Float32(g_sm[Int32((k_base + 3) * 64 + 32) + lane])
            )
        return n0, n1

    @cute.jit
    def _fwht128_warp(self, r0, r1, n0, n1, lane):
        """Normalized orthogonal 128-point Walsh-Hadamard transform across 32 lanes (4 elems/lane)."""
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
        return y0, y1, y2, y3

    @cute.jit
    def _transform_and_pack_key_warp(
        self,
        v0,
        v1,
        gkr0,
        gkr1,
        rad0,
        rad1,
        rad2,
        rad3,
        g_sm,
        k_sm,
        sh_t,
        w_off,
        lane,
        slot,
        scale_s2,
        msb_u8,
        lsb_u8,
    ):
        """Apply GK + Rademacher + FWHT-128 + RMS scale and write MMA-lane 2+4b/2+2b bit-planes.

        Expects centered NoPE dims [64..127] already stored in ``k_sm[w_off + 64 .. w_off + 127]``.
        """
        r0 = v0 * gkr0
        r1 = v1 * gkr1
        n0, n1 = self._matvec_nope64(k_sm, g_sm, w_off + Int32(64), lane)
        y0, y1, y2, y3 = self._fwht128_warp(
            r0 * rad0, r1 * rad1, n0 * rad2, n1 * rad3, lane
        )

        ss2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
        for sh in cutlass.range_constexpr(5):
            ss2 = ss2 + cute.arch.shuffle_sync_bfly(ss2, offset=16 >> sh)
        s2_f32 = fmin_f32(
            fmax_f32(sqrt_approx_ftz(ss2 * Float32(1.0 / 128.0)), Float32(1e-6)),
            Float32(65504.0),
        )
        s2_f16 = s2_f32.to(Float16)
        inv_s2 = rcp_approx_ftz(s2_f16.to(Float32))

        k_sm[w_off + lane] = y0 * inv_s2
        k_sm[w_off + lane + Int32(32)] = y1 * inv_s2
        k_sm[w_off + lane + Int32(64)] = y2 * inv_s2
        k_sm[w_off + lane + Int32(96)] = y3 * inv_s2
        cute.arch.sync_warp()

        d_base = (
            (lane & Int32(3)) * Int32(32)
            + ((lane >> Int32(4)) & Int32(1)) * Int32(16)
            + ((lane >> Int32(2)) & Int32(3)) * Int32(4)
        )
        if slot >= Int64(0):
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
                lsb_u8[slot * Int64(64) + (lane * Int32(2)).to(Int64)] = (
                    lsb_pack & Uint32(0xFF)
                ).to(Uint8)
                lsb_u8[slot * Int64(64) + (lane * Int32(2) + Int32(1)).to(Int64)] = (
                    (lsb_pack >> Uint32(8)) & Uint32(0xFF)
                ).to(Uint8)
            else:
                lsb_u8[slot * Int64(32) + lane.to(Int64)] = (
                    lsb_pack & Uint32(0xFF)
                ).to(Uint8)

    @cute.jit
    def _finish_pool_norm_rope_to_smem(
        self,
        v0,
        v1,
        v2,
        v3,
        g_first_rpos,
        k_norm_w,
        rope_cos,
        rope_sin,
        mu_k_nope,
        gk_rope,
        rad128,
        k_sm,
        w_off,
        lane,
        rope_cos_rows,
        rms_eps,
    ):
        """Pool 4 summed raw keys, apply RMSNorm + 1-axis RoPE, and stage centered NoPE in SMEM."""
        knw0 = Float32(1.0) + Float32(k_norm_w[lane.to(Int64)])
        knw1 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(32)).to(Int64)])
        knw2 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(64)).to(Int64)])
        knw3 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(96)).to(Int64)])
        c_r = Float32(1.0)
        s_r = Float32(0.0)
        if (g_first_rpos >= Int64(0)) & (g_first_rpos < rope_cos_rows):
            c_r = Float32(rope_cos[g_first_rpos * Int64(32) + lane.to(Int64)])
            s_r = Float32(rope_sin[g_first_rpos * Int64(32) + lane.to(Int64)])
        mu0 = Float32(mu_k_nope[lane.to(Int64)])
        mu1 = Float32(mu_k_nope[(lane + Int32(32)).to(Int64)])
        gkr0 = Float32(gk_rope[lane.to(Int64)])
        gkr1 = Float32(gk_rope[(lane + Int32(32)).to(Int64)])
        rad0 = Float32(rad128[lane.to(Int64)])
        rad1 = Float32(rad128[(lane + Int32(32)).to(Int64)])
        rad2 = Float32(rad128[(lane + Int32(64)).to(Int64)])
        rad3 = Float32(rad128[(lane + Int32(96)).to(Int64)])

        v0 = (v0 * Float32(0.25)).to(BFloat16).to(Float32)
        v1 = (v1 * Float32(0.25)).to(BFloat16).to(Float32)
        v2 = (v2 * Float32(0.25)).to(BFloat16).to(Float32)
        v3 = (v3 * Float32(0.25)).to(BFloat16).to(Float32)

        ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
        for sh in cutlass.range_constexpr(5):
            ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=16 >> sh)
        inv_rms = rsqrt_approx_ftz(ss * Float32(1.0 / 128.0) + rms_eps)
        v0 = (v0 * inv_rms * knw0).to(BFloat16).to(Float32)
        v1 = (v1 * inv_rms * knw1).to(BFloat16).to(Float32)
        v2 = (v2 * inv_rms * knw2).to(BFloat16).to(Float32)
        v3 = (v3 * inv_rms * knw3).to(BFloat16).to(Float32)

        rv0 = (v0 * c_r - v1 * s_r).to(BFloat16).to(Float32)
        rv1 = (v1 * c_r + v0 * s_r).to(BFloat16).to(Float32)
        k_sm[w_off + Int32(64) + lane] = v2 - mu0
        k_sm[w_off + Int32(96) + lane] = v3 - mu1
        return rv0, rv1, gkr0, gkr1, rad0, rad1, rad2, rad3

    @cute.jit
    def _run_commit_pack_cta(
        self,
        raw_index_key,                # [B, 128] BF16
        request_ids,                  # [B] i64
        query_positions,              # [B] i64
        q_rope_positions,             # [B, 1] i64 (stride rope_pos_row_stride)
        raw_state_slot_ids,           # [max_batch+1] i64
        raw_k_ring,                   # [max_slots, ring_cap, 128] BF16
        raw_logical_positions,        # [max_slots, ring_cap] i64
        raw_rope_positions,           # [max_slots, ring_cap] i64
        raw_interval_start_positions, # [max_slots] i64
        is_prefilling,                # [max_batch] u8/bool
        sequence_lengths,             # [max_batch+1] i32
        comp_block_table,             # [max_batch, table_stride] i32
        k_norm_w,                     # [128] f32
        rope_cos,                     # [rope_cos_rows, 32] f32
        rope_sin,                     # [rope_cos_rows, 32] f32
        mu_k_nope,                    # [64] f32
        gk_rope,                      # [64] f32
        gk_nope,                      # [64, 64] f32 (strictly symmetric, 16B-aligned)
        rad128,                       # [128] f32
        sub_thresh,                   # [4, (1<<lsb_bits)-1] f32
        msb_u8,                       # [num_pages, 32, 32] u8
        lsb_u8,                       # [num_pages, 32, 32 or 64] u8
        scale_s2,                     # [num_pages, 32] f16
        cp_bid,
        tid,
        warp,
        lane,
        B,
        ring_cap,
        table_stride,
        rope_pos_row_stride,
        rope_cos_rows,
        rk_row_stride,
        rms_eps,
        g_sm,
        k_sm,
        sh_t,
        sh_close,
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

        if cutlass.const_expr(getattr(self, "use_pdl", False)):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if b < B:
            req_id = Int64(request_ids[b.to(Int64)])
            pos = Int64(query_positions[b.to(Int64)])
            if (req_id >= Int64(0)) & (pos >= Int64(0)):
                state_slot = Int64(raw_state_slot_ids[req_id])
                if state_slot >= Int64(0):
                    rpos = Int64(q_rope_positions[b.to(Int64) * rope_pos_row_stride])
                    rk_base = b.to(Int64) * rk_row_stride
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
                        raw_rope_positions[ring_entry] = rpos
                        prefill_flag = Int32(Uint8(is_prefilling[req_id]))
                        anchor = (
                            Int64(sequence_lengths[req_id]) - Int64(1)
                            if prefill_flag != Int32(0)
                            else pos
                        )
                        raw_interval_start_positions[state_slot] = anchor

                    if ((pos + Int64(1)) & Int64(3)) == Int64(0):
                        g_id = pos // Int64(4)
                        g_first = pos - Int64(3)
                        logical_page = g_id // Int64(32)
                        if (logical_page >= Int64(0)) & (logical_page < table_stride):
                            page = Int64(
                                comp_block_table[req_id * table_stride + logical_page]
                            )
                            if page >= Int64(0):
                                is_closing = Int32(1)

        if lane == Int32(0):
            sh_close[warp] = is_closing
        cute.arch.sync_threads()

        any_closing = (
            Int32(sh_close[0])
            | Int32(sh_close[1])
            | Int32(sh_close[2])
            | Int32(sh_close[3])
        )

        # Phase 2: Only if >=1 warp closes a valid paged group, load GK_nope & sub_thresh
        # overlapped with the closing warp's 3 prior ring entries and vectors.
        if any_closing != Int32(0):
            self._load_64x64_smem_v4(gk_nope, g_sm, tid)
            if tid < Int32(n_sub_t):
                sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])

            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            gkr0, gkr1 = Float32(0.0), Float32(0.0)
            rad0, rad1, rad2, rad3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if is_closing != Int32(0):
                knw0 = Float32(1.0) + Float32(k_norm_w[lane.to(Int64)])
                knw1 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(32)).to(Int64)])
                knw2 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(64)).to(Int64)])
                knw3 = Float32(1.0) + Float32(k_norm_w[(lane + Int32(96)).to(Int64)])
                g_first_ring = state_slot * ring_cap + (g_first % ring_cap)
                g_first_rpos = Int64(raw_rope_positions[g_first_ring])
                c_r = Float32(1.0)
                s_r = Float32(0.0)
                if (g_first_rpos >= Int64(0)) & (g_first_rpos < rope_cos_rows):
                    c_r = Float32(rope_cos[g_first_rpos * Int64(32) + lane.to(Int64)])
                    s_r = Float32(rope_sin[g_first_rpos * Int64(32) + lane.to(Int64)])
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
                v0 = (v0 * Float32(0.25)).to(BFloat16).to(Float32)
                v1 = (v1 * Float32(0.25)).to(BFloat16).to(Float32)
                v2 = (v2 * Float32(0.25)).to(BFloat16).to(Float32)
                v3 = (v3 * Float32(0.25)).to(BFloat16).to(Float32)

                ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                for sh in cutlass.range_constexpr(5):
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=16 >> sh)
                inv_rms = rsqrt_approx_ftz(ss * Float32(1.0 / 128.0) + rms_eps)
                v0 = (v0 * inv_rms * knw0).to(BFloat16).to(Float32)
                v1 = (v1 * inv_rms * knw1).to(BFloat16).to(Float32)
                v2 = (v2 * inv_rms * knw2).to(BFloat16).to(Float32)
                v3 = (v3 * inv_rms * knw3).to(BFloat16).to(Float32)

                rv0 = (v0 * c_r - v1 * s_r).to(BFloat16).to(Float32)
                rv1 = (v1 * c_r + v0 * s_r).to(BFloat16).to(Float32)
                v0, v1 = rv0, rv1

                w_off = warp * Int32(128)
                k_sm[w_off + Int32(64) + lane] = v2 - mu0
                k_sm[w_off + Int32(96) + lane] = v3 - mu1

            cute.arch.sync_threads()

            if is_closing != Int32(0):
                w_off = warp * Int32(128)
                slot = page * Int64(32) + (g_id & Int64(31))
                self._transform_and_pack_key_warp(
                    v0,
                    v1,
                    gkr0,
                    gkr1,
                    rad0,
                    rad1,
                    rad2,
                    rad3,
                    g_sm,
                    k_sm,
                    sh_t,
                    w_off,
                    lane,
                    slot,
                    scale_s2,
                    msb_u8,
                    lsb_u8,
                )

    @cute.jit
    def _run_prep_cta(
        self,
        q_in,              # [B, 4, 128] BF16
        q_rope_positions,  # [B, 1] i64 (stride rope_pos_row_stride; unused if not apply_norm_rope)
        q_norm_w,          # [128] f32 (Gemma 1+w; unused if not apply_norm_rope)
        rope_cos,          # [rope_cos_rows, 32] f32
        rope_sin,          # [rope_cos_rows, 32] f32
        mu_k_nope,         # [64] f32
        gq_rope,           # [64] f32
        gq_nope,           # [64, 64] f32 (strictly symmetric, 16B-aligned)
        rad128,            # [128] f32
        q_tilde_out,       # [B, 4, 128] f32
        q_fp8_out,         # [B, 4, 128] u8
        q_meta_out,        # [B, 28] f32
        hist_L,            # [B, 1024] i32
        hist_U,            # [B, 1024] i32
        counters,          # [B, 3] i32: [n_surv, n_cand, n_cert]
        b,
        tid,
        h,
        lane,
        rope_pos_row_stride,
        rope_cos_rows,
        q_row_stride,
        rms_eps,
        g_sm,
        q_sm,
    ):
        self._load_64x64_smem_v4(gq_nope, g_sm, tid)

        q_in_base = b.to(Int64) * q_row_stride + h.to(Int64) * Int64(128)
        q_out_base = (b.to(Int64) * Int64(4) + h.to(Int64)) * Int64(128)
        mu0 = Float32(mu_k_nope[lane.to(Int64)])
        mu1 = Float32(mu_k_nope[(lane + Int32(32)).to(Int64)])
        gqr0 = Float32(gq_rope[lane.to(Int64)])
        gqr1 = Float32(gq_rope[(lane + Int32(32)).to(Int64)])
        rad0 = Float32(rad128[lane.to(Int64)])
        rad1 = Float32(rad128[(lane + Int32(32)).to(Int64)])
        rad2 = Float32(rad128[(lane + Int32(64)).to(Int64)])
        rad3 = Float32(rad128[(lane + Int32(96)).to(Int64)])
        qnw0 = Float32(1.0)
        qnw1 = Float32(1.0)
        qnw2 = Float32(1.0)
        qnw3 = Float32(1.0)
        if cutlass.const_expr(self.apply_norm_rope):
            qnw0 = Float32(1.0) + Float32(q_norm_w[lane.to(Int64)])
            qnw1 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(32)).to(Int64)])
            qnw2 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(64)).to(Int64)])
            qnw3 = Float32(1.0) + Float32(q_norm_w[(lane + Int32(96)).to(Int64)])

        if cutlass.const_expr(getattr(self, "use_pdl", False)):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        hb = b.to(Int64) * Int64(HIST_BINS)
        for k in cutlass.range_constexpr(HIST_BINS // 128):
            idx = tid + Int32(k * 128)
            hist_L[hb + idx.to(Int64)] = Int32(0)
            hist_U[hb + idx.to(Int64)] = Int32(0)
        if tid < Int32(3):
            counters[b.to(Int64) * Int64(3) + tid.to(Int64)] = Int32(0)

        v0 = Float32(q_in[q_in_base + lane.to(Int64)])
        v1 = Float32(q_in[q_in_base + (lane + Int32(32)).to(Int64)])
        v2 = Float32(q_in[q_in_base + (lane + Int32(64)).to(Int64)])
        v3 = Float32(q_in[q_in_base + (lane + Int32(96)).to(Int64)])

        if cutlass.const_expr(self.apply_norm_rope):
            qp = Int64(q_rope_positions[b.to(Int64) * rope_pos_row_stride])
            c_r = Float32(1.0)
            s_r = Float32(0.0)
            if (qp >= Int64(0)) & (qp < rope_cos_rows):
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

        b_part = v2 * mu0 + v3 * mu1
        for sh in cutlass.range_constexpr(5):
            b_part = b_part + cute.arch.shuffle_sync_bfly(b_part, offset=16 >> sh)

        r0 = v0 * gqr0
        r1 = v1 * gqr1
        n0, n1 = self._matvec_nope64(q_sm, g_sm, h * Int32(128) + Int32(64), lane)
        y0, y1, y2, y3 = self._fwht128_warp(
            r0 * rad0, r1 * rad1, n0 * rad2, n1 * rad3, lane
        )

        q_sm[h * Int32(128) + lane] = y0
        q_sm[h * Int32(128) + lane + Int32(32)] = y1
        q_sm[h * Int32(128) + lane + Int32(64)] = y2
        q_sm[h * Int32(128) + lane + Int32(96)] = y3

        q_tilde_out[q_out_base + lane.to(Int64)] = y0
        q_tilde_out[q_out_base + (lane + Int32(32)).to(Int64)] = y1
        q_tilde_out[q_out_base + (lane + Int32(64)).to(Int64)] = y2
        q_tilde_out[q_out_base + (lane + Int32(96)).to(Int64)] = y3

        am = fmax_f32(
            fmax_f32(fabs_f32(y0), fabs_f32(y1)),
            fmax_f32(fabs_f32(y2), fabs_f32(y3)),
        )
        n2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
        for sh in cutlass.range_constexpr(5):
            am = fmax_f32(am, cute.arch.shuffle_sync_bfly(am, offset=16 >> sh))
            n2 = n2 + cute.arch.shuffle_sync_bfly(n2, offset=16 >> sh)
        sq = fmax_f32(am * Float32(1.0 / 448.0), Float32(1e-6))
        inv_sq = rcp_approx_ftz(sq)

        p01 = cvt_f32x2_to_e4m3x2_u32(y1 * inv_sq, y0 * inv_sq)
        p23 = cvt_f32x2_to_e4m3x2_u32(y3 * inv_sq, y2 * inv_sq)
        q_fp8_out[q_out_base + lane.to(Int64)] = (p01 & Uint32(0xFF)).to(Uint8)
        q_fp8_out[q_out_base + (lane + Int32(32)).to(Int64)] = (
            (p01 >> Uint32(8)) & Uint32(0xFF)
        ).to(Uint8)
        q_fp8_out[q_out_base + (lane + Int32(64)).to(Int64)] = (p23 & Uint32(0xFF)).to(Uint8)
        q_fp8_out[q_out_base + (lane + Int32(96)).to(Int64)] = (
            (p23 >> Uint32(8)) & Uint32(0xFF)
        ).to(Uint8)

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


class _IsoIndexPass1Mixin:
    """Shared FP8 query tile load and Bachelier-Stein bound + histogram update."""

    @cute.jit
    def _load_q_fp8_tiles(self, q_fp8_u32, q_idx, h_idx, t_col64, active):
        b0_0, b1_0 = Uint32(0), Uint32(0)
        b0_1, b1_1 = Uint32(0), Uint32(0)
        b0_2, b1_2 = Uint32(0), Uint32(0)
        b0_3, b1_3 = Uint32(0), Uint32(0)
        if active:
            qb = (q_idx.to(Int64) * Int64(4) + h_idx.to(Int64)) * Int64(32)
            b0_0 = Uint32(q_fp8_u32[qb + Int64(0) + t_col64])
            b1_0 = Uint32(q_fp8_u32[qb + Int64(4) + t_col64])
            b0_1 = Uint32(q_fp8_u32[qb + Int64(8) + t_col64])
            b1_1 = Uint32(q_fp8_u32[qb + Int64(12) + t_col64])
            b0_2 = Uint32(q_fp8_u32[qb + Int64(16) + t_col64])
            b1_2 = Uint32(q_fp8_u32[qb + Int64(20) + t_col64])
            b0_3 = Uint32(q_fp8_u32[qb + Int64(24) + t_col64])
            b1_3 = Uint32(q_fp8_u32[qb + Int64(28) + t_col64])
        return b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3

    @cute.jit
    def _score_and_histogram_group(
        self,
        r_h0,
        r_h1,
        r_h2,
        r_h3,
        s_own,
        sq0,
        sq1,
        sq2,
        sq3,
        bi0,
        bi1,
        bi2,
        bi3,
        qn0,
        qn1,
        qn2,
        qn3,
        g00,
        g11,
        g22,
        g33,
        g01,
        g02,
        g03,
        g12,
        g13,
        g23,
        z_param,
        lu_scratch,
        lu_idx,
        sh_L_addr,
        sh_U_addr,
        sh_off,
        zero_L,
        zero_U,
    ):
        e_own = Float32(DERIVED_E2_RATIO) * s_own

        mu0 = r_h0 * (s_own * sq0) + bi0
        mu1 = r_h1 * (s_own * sq1) + bi1
        mu2 = r_h2 * (s_own * sq2) + bi2
        mu3 = r_h3 * (s_own * sq3) + bi3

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
            g00 * Phi0 * Phi0
            + g11 * Phi1 * Phi1
            + g22 * Phi2 * Phi2
            + g33 * Phi3 * Phi3
            + Float32(2.0)
            * (
                g01 * Phi0 * Phi1
                + g02 * Phi0 * Phi2
                + g03 * Phi0 * Phi3
                + g12 * Phi1 * Phi2
                + g13 * Phi1 * Phi3
                + g23 * Phi2 * Phi3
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

        L_n = fmin_f32(fmax_f32(I_bach - z_param * sig_k, Float32(0.0)), Float32(65504.0))
        U_n = fmin_f32(fmax_f32(I_bach + z_param * sig_k, Float32(0.0)), Float32(65504.0))

        lu_scratch[lu_idx] = pack_f32x2_to_half2(L_n, U_n)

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


# =============================================================================
# Kernel A: IsoIndexPackKernel (Pre-compressed BF16 [n_groups, 128] -> Paged 2+4b/2+2b)
# =============================================================================


class IsoIndexPackKernel(_IsoIndexTransformMixin):
    def __init__(self, lsb_bits: int = 4):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)

    @cute.jit
    def __call__(self, ptrs: tuple, n_groups: Int32, stream: cuda.CUstream):
        blocks = (n_groups + Int32(3)) // Int32(4)
        self.kernel(ptrs, n_groups).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, n_groups: Int32):
        (
            k_in,          # BF16 [n_groups, 128]
            slot_mapping,  # [n_groups] i32 (physical group slot = page*32 + off, or -1)
            mu_k_nope,     # [64] f32
            gk_rope,       # [64] f32
            gk_nope,       # [64, 64] f32 (symmetric, 16B-aligned)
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

        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        k_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
        n_sub_t = 4 * ((1 << self.lsb_bits) - 1)
        sh_t = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)

        g_base = bid * Int32(4)
        s0 = Int64(slot_mapping[g_base.to(Int64)]) if g_base < n_groups else Int64(-1)
        s1 = (
            Int64(slot_mapping[(g_base + Int32(1)).to(Int64)])
            if (g_base + Int32(1)) < n_groups
            else Int64(-1)
        )
        s2 = (
            Int64(slot_mapping[(g_base + Int32(2)).to(Int64)])
            if (g_base + Int32(2)) < n_groups
            else Int64(-1)
        )
        s3 = (
            Int64(slot_mapping[(g_base + Int32(3)).to(Int64)])
            if (g_base + Int32(3)) < n_groups
            else Int64(-1)
        )

        # Skip 16 KB GK_nope SMEM staging + barrier completely when all 4 CTA slots are -1.
        if (s0 >= Int64(0)) | (s1 >= Int64(0)) | (s2 >= Int64(0)) | (s3 >= Int64(0)):
            self._load_64x64_smem_v4(gk_nope, g_sm, tid)
            if tid < Int32(n_sub_t):
                sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])

            slot = (
                s0
                if warp == Int32(0)
                else (s1 if warp == Int32(1) else (s2 if warp == Int32(2) else s3))
            )
            v0, v1 = Float32(0.0), Float32(0.0)
            if slot >= Int64(0):
                w_off = warp * Int32(128)
                base = g_idx.to(Int64) * Int64(128)
                v0 = Float32(k_in[base + lane.to(Int64)])
                v1 = Float32(k_in[base + (lane + Int32(32)).to(Int64)])
                v2 = Float32(k_in[base + (lane + Int32(64)).to(Int64)]) - Float32(
                    mu_k_nope[lane.to(Int64)]
                )
                v3 = Float32(k_in[base + (lane + Int32(96)).to(Int64)]) - Float32(
                    mu_k_nope[(lane + Int32(32)).to(Int64)]
                )
                k_sm[w_off + Int32(64) + lane] = v2
                k_sm[w_off + Int32(96) + lane] = v3

            cute.arch.sync_threads()

            if slot >= Int64(0):
                w_off = warp * Int32(128)
                self._transform_and_pack_key_warp(
                    v0,
                    v1,
                    Float32(gk_rope[lane.to(Int64)]),
                    Float32(gk_rope[(lane + Int32(32)).to(Int64)]),
                    Float32(rad128[lane.to(Int64)]),
                    Float32(rad128[(lane + Int32(32)).to(Int64)]),
                    Float32(rad128[(lane + Int32(64)).to(Int64)]),
                    Float32(rad128[(lane + Int32(96)).to(Int64)]),
                    g_sm,
                    k_sm,
                    sh_t,
                    w_off,
                    lane,
                    slot,
                    scale_s2,
                    msb_u8,
                    lsb_u8,
                )


# =============================================================================
# Kernel 0: IsoIndexPrepKernel (1 CTA/req, 128 threads = 4 warps = 1 warp/head)
# =============================================================================


class IsoIndexPrepKernel(_IsoIndexTransformMixin):
    def __init__(self, apply_norm_rope: bool = True, use_pdl: bool = False):
        self.apply_norm_rope = bool(apply_norm_rope)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rms_eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, rope_pos_row_stride, rope_cos_rows, q_row_stride, rms_eps).launch(
            grid=(B, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rms_eps: Float32,
    ):
        (
            q_in,
            q_rope_positions,
            q_norm_w,
            rope_cos,
            rope_sin,
            mu_k_nope,
            gq_rope,
            gq_nope,
            rad128,
            q_tilde_out,
            q_fp8_out,
            q_meta_out,
            hist_L,
            hist_U,
            counters,
        ) = ptrs

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h = tid // Int32(32)
        lane = tid % Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        g_sm = alloc.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        q_sm = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)

        self._run_prep_cta(
            q_in,
            q_rope_positions,
            q_norm_w,
            rope_cos,
            rope_sin,
            mu_k_nope,
            gq_rope,
            gq_nope,
            rad128,
            q_tilde_out,
            q_fp8_out,
            q_meta_out,
            hist_L,
            hist_U,
            counters,
            b,
            tid,
            h,
            lane,
            rope_pos_row_stride,
            rope_cos_rows,
            q_row_stride,
            rms_eps,
            g_sm,
            q_sm,
        )


# =============================================================================
# Kernel 0B: IsoIndexCommitAndPrepKernel (Horizontal CTA Fusion of Prep || CommitAndPack)
# =============================================================================


class IsoIndexCommitAndPrepKernel(_IsoIndexTransformMixin):
    def __init__(self, lsb_bits: int = 4, apply_norm_rope: bool = True, use_pdl: bool = False):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)
        self.apply_norm_rope = bool(apply_norm_rope)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        prep_ptrs: tuple,
        cp_ptrs: tuple,
        B: Int32,
        ring_cap: Int64,
        table_stride: Int64,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rk_row_stride: Int64,
        rms_eps: Float32,
        stream: cuda.CUstream,
    ):
        total_blocks = B + (B + Int32(3)) // Int32(4)
        self.kernel(
            prep_ptrs,
            cp_ptrs,
            B,
            ring_cap,
            table_stride,
            rope_pos_row_stride,
            rope_cos_rows,
            q_row_stride,
            rk_row_stride,
            rms_eps,
        ).launch(grid=(total_blocks, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        prep_ptrs: tuple,
        cp_ptrs: tuple,
        B: Int32,
        ring_cap: Int64,
        table_stride: Int64,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rk_row_stride: Int64,
        rms_eps: Float32,
    ):
        (
            q_in,
            q_rope_positions,
            q_norm_w,
            rope_cos,
            rope_sin,
            mu_k_nope,
            gq_rope,
            gq_nope,
            rad128,
            q_tilde_out,
            q_fp8_out,
            q_meta_out,
            hist_L,
            hist_U,
            counters,
        ) = prep_ptrs
        (
            raw_index_key,
            request_ids,
            query_positions,
            raw_state_slot_ids,
            raw_k_ring,
            raw_logical_positions,
            raw_rope_positions,
            raw_interval_start_positions,
            is_prefilling,
            sequence_lengths,
            comp_block_table,
            k_norm_w,
            gk_rope,
            gk_nope,
            sub_thresh,
            msb_u8,
            lsb_u8,
            scale_s2,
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
                q_in,
                q_rope_positions,
                q_norm_w,
                rope_cos,
                rope_sin,
                mu_k_nope,
                gq_rope,
                gq_nope,
                rad128,
                q_tilde_out,
                q_fp8_out,
                q_meta_out,
                hist_L,
                hist_U,
                counters,
                bid,
                tid,
                warp,
                lane,
                rope_pos_row_stride,
                rope_cos_rows,
                q_row_stride,
                rms_eps,
                g_sm,
                k_sm,
            )
        else:
            self._run_commit_pack_cta(
                raw_index_key,
                request_ids,
                query_positions,
                q_rope_positions,
                raw_state_slot_ids,
                raw_k_ring,
                raw_logical_positions,
                raw_rope_positions,
                raw_interval_start_positions,
                is_prefilling,
                sequence_lengths,
                comp_block_table,
                k_norm_w,
                rope_cos,
                rope_sin,
                mu_k_nope,
                gk_rope,
                gk_nope,
                rad128,
                sub_thresh,
                msb_u8,
                lsb_u8,
                scale_s2,
                bid - B,
                tid,
                warp,
                lane,
                B,
                ring_cap,
                table_stride,
                rope_pos_row_stride,
                rope_cos_rows,
                rk_row_stride,
                rms_eps,
                g_sm,
                k_sm,
                sh_t,
                sh_close,
            )


# =============================================================================
# Kernel 0C: IsoIndexMultiCommitAndPrepKernel (Multi-Token 1-Axis Verify Fusion)
# =============================================================================


class IsoIndexMultiCommitAndPrepKernel(_IsoIndexTransformMixin):
    """Horizontally fuses Query Prep || Per-Request Ring Commit (+ Boundary Pack) || Interior Pack.

    Eliminates the 3 serial multi-token cache-update launches (_extract_completed_groups,
    IsoIndexPackKernel, _commit_raw_ring) and overlaps them with IsoIndexPrepKernel in one
    launch for 1-axis multi-token verification batches (rows <= 128).
    """

    def __init__(self, lsb_bits: int = 4, apply_norm_rope: bool = True, use_pdl: bool = False):
        assert lsb_bits in (2, 4)
        self.lsb_bits = int(lsb_bits)
        self.apply_norm_rope = bool(apply_norm_rope)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        prep_ptrs: tuple,
        cp_ptrs: tuple,
        B: Int32,
        max_batch: Int32,
        ring_cap: Int64,
        table_stride: Int64,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rk_row_stride: Int64,
        rms_eps: Float32,
        stream: cuda.CUstream,
    ):
        total_blocks = B + max_batch + (B + Int32(3)) // Int32(4)
        self.kernel(
            prep_ptrs,
            cp_ptrs,
            B,
            max_batch,
            ring_cap,
            table_stride,
            rope_pos_row_stride,
            rope_cos_rows,
            q_row_stride,
            rk_row_stride,
            rms_eps,
        ).launch(grid=(total_blocks, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        prep_ptrs: tuple,
        cp_ptrs: tuple,
        B: Int32,
        max_batch: Int32,
        ring_cap: Int64,
        table_stride: Int64,
        rope_pos_row_stride: Int64,
        rope_cos_rows: Int64,
        q_row_stride: Int64,
        rk_row_stride: Int64,
        rms_eps: Float32,
    ):
        (
            q_in,
            q_rope_positions,
            q_norm_w,
            rope_cos,
            rope_sin,
            mu_k_nope,
            gq_rope,
            gq_nope,
            rad128,
            q_tilde_out,
            q_fp8_out,
            q_meta_out,
            hist_L,
            hist_U,
            counters,
        ) = prep_ptrs
        (
            raw_index_key,
            request_ids,
            query_positions,
            query_start_loc,
            raw_state_slot_ids,
            raw_k_ring,
            raw_logical_positions,
            raw_rope_positions,
            raw_interval_start_positions,
            is_prefilling,
            sequence_lengths,
            comp_block_table,
            k_norm_w,
            gk_rope,
            gk_nope,
            sub_thresh,
            msb_u8,
            lsb_u8,
            scale_s2,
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
        n_sub_t = 4 * ((1 << self.lsb_bits) - 1)
        B64 = B.to(Int64)
        mb64 = max_batch.to(Int64)

        if bid < B:
            # Role 1: Query preparation CTA for query row b = bid.
            self._run_prep_cta(
                q_in,
                q_rope_positions,
                q_norm_w,
                rope_cos,
                rope_sin,
                mu_k_nope,
                gq_rope,
                gq_nope,
                rad128,
                q_tilde_out,
                q_fp8_out,
                q_meta_out,
                hist_L,
                hist_U,
                counters,
                bid,
                tid,
                warp,
                lane,
                rope_pos_row_stride,
                rope_cos_rows,
                q_row_stride,
                rms_eps,
                g_sm,
                k_sm,
            )
        elif bid < B + max_batch:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            # Role 2: Per-request CTA: read boundary closing group (if any) BEFORE committing
            # suffix to raw_k_ring (eliminates any ring read/write hazard), then pack boundary.
            r = (bid - B).to(Int64)
            req_start = Int64(query_start_loc[r])
            req_end = Int64(query_start_loc[r + Int64(1)])
            q_len = req_end - req_start
            state_slot = Int64(raw_state_slot_ids[r])

            bnd_emit = Int32(0)
            bnd_page = Int64(-1)
            bnd_gid = Int64(0)
            bnd_rpos = Int64(-1)
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            if (warp == Int32(0)) & (q_len > Int64(0)) & (state_slot >= Int64(0)):
                req_start_valid = (
                    (req_start >= Int64(0))
                    & (req_start < B64)
                    & (Int64(request_ids[req_start]) == r)
                )
                cur_first = Int64(query_positions[req_start]) if req_start_valid else Int64(-1)
                has_cur_base = req_start_valid & (cur_first >= Int64(0))

                bnd_found = Int32(0)
                bnd_pos = Int64(-1)
                for k_off in cutlass.range_constexpr(3):
                    cand_row = req_start + Int64(k_off)
                    if (cand_row >= Int64(0)) & (cand_row < req_end) & (cand_row < B64):
                        c_req = Int64(request_ids[cand_row])
                        c_pos = Int64(query_positions[cand_row])
                        if (
                            (c_req == r)
                            & (c_pos >= Int64(0))
                            & (((c_pos + Int64(1)) & Int64(3)) == Int64(0))
                        ):
                            gf_c = c_pos - Int64(3)
                            all_curr = (
                                has_cur_base
                                & (gf_c >= cur_first)
                                & (req_start + gf_c - cur_first >= Int64(0))
                                & (req_start + c_pos - cur_first < B64)
                            )
                            if not all_curr:
                                bnd_found = Int32(1)
                                bnd_pos = c_pos

                if bnd_found != Int32(0):
                    bnd_gid = bnd_pos // Int64(4)
                    logical_page = bnd_gid // Int64(32)
                    if (logical_page >= Int64(0)) & (logical_page < table_stride):
                        bnd_page = Int64(comp_block_table[r * table_stride + logical_page])
                        if bnd_page >= Int64(0):
                            bnd_emit = Int32(1)

                if bnd_emit != Int32(0):
                    g_first = bnd_pos - Int64(3)
                    for off in cutlass.range_constexpr(4):
                        src_pos = g_first + Int64(off)
                        cur_row = req_start + src_pos - cur_first
                        from_cur = (
                            has_cur_base
                            & (src_pos >= cur_first)
                            & (cur_row >= Int64(0))
                            & (cur_row < B64)
                        )
                        if from_cur:
                            rk_b = cur_row * rk_row_stride
                            v0 = v0 + Float32(raw_index_key[rk_b + lane.to(Int64)])
                            v1 = v1 + Float32(raw_index_key[rk_b + (lane + Int32(32)).to(Int64)])
                            v2 = v2 + Float32(raw_index_key[rk_b + (lane + Int32(64)).to(Int64)])
                            v3 = v3 + Float32(raw_index_key[rk_b + (lane + Int32(96)).to(Int64)])
                        else:
                            r_slot = src_pos % ring_cap
                            rb = (state_slot * ring_cap + r_slot) * Int64(128)
                            v0 = v0 + Float32(raw_k_ring[rb + lane.to(Int64)])
                            v1 = v1 + Float32(raw_k_ring[rb + (lane + Int32(32)).to(Int64)])
                            v2 = v2 + Float32(raw_k_ring[rb + (lane + Int32(64)).to(Int64)])
                            v3 = v3 + Float32(raw_k_ring[rb + (lane + Int32(96)).to(Int64)])

                    first_cur_row = req_start + g_first - cur_first
                    first_from_cur = (
                        has_cur_base
                        & (g_first >= cur_first)
                        & (first_cur_row >= Int64(0))
                        & (first_cur_row < B64)
                    )
                    if first_from_cur:
                        bnd_rpos = Int64(q_rope_positions[first_cur_row * rope_pos_row_stride])
                    else:
                        bnd_rpos = Int64(
                            raw_rope_positions[state_slot * ring_cap + (g_first % ring_cap)]
                        )

            if tid == Int32(0):
                sh_close[0] = bnd_emit
            cute.arch.sync_threads()

            # Phase 2B: Cooperatively commit the last min(q_len, ring_cap) tokens into raw_k_ring.
            if (q_len > Int64(0)) & (state_slot >= Int64(0)):
                suffix_len = q_len if q_len < ring_cap else ring_cap
                s_off = warp.to(Int64)
                while s_off < suffix_len:
                    row_c = req_end - suffix_len + s_off
                    if (row_c >= Int64(0)) & (row_c < B64):
                        if Int64(request_ids[row_c]) == r:
                            pos_c = Int64(query_positions[row_c])
                            r_slot = pos_c % ring_cap
                            ring_entry = state_slot * ring_cap + r_slot
                            ring_kb = ring_entry * Int64(128)
                            rk_b = row_c * rk_row_stride
                            raw_k_ring[ring_kb + lane.to(Int64)] = BFloat16(
                                raw_index_key[rk_b + lane.to(Int64)]
                            )
                            raw_k_ring[ring_kb + (lane + Int32(32)).to(Int64)] = BFloat16(
                                raw_index_key[rk_b + (lane + Int32(32)).to(Int64)]
                            )
                            raw_k_ring[ring_kb + (lane + Int32(64)).to(Int64)] = BFloat16(
                                raw_index_key[rk_b + (lane + Int32(64)).to(Int64)]
                            )
                            raw_k_ring[ring_kb + (lane + Int32(96)).to(Int64)] = BFloat16(
                                raw_index_key[rk_b + (lane + Int32(96)).to(Int64)]
                            )
                            if lane == Int32(0):
                                raw_logical_positions[ring_entry] = pos_c
                                raw_rope_positions[ring_entry] = Int64(
                                    q_rope_positions[row_c * rope_pos_row_stride]
                                )
                                if s_off == Int64(0):
                                    prefill_flag = Int32(Uint8(is_prefilling[r]))
                                    anchor = (
                                        Int64(sequence_lengths[r]) - Int64(1)
                                        if prefill_flag != Int32(0)
                                        else pos_c
                                    )
                                    raw_interval_start_positions[state_slot] = anchor
                    s_off = s_off + Int64(4)

            # Phase 2C: Pack boundary closing group if present.
            if Int32(sh_close[0]) != Int32(0):
                self._load_64x64_smem_v4(gk_nope, g_sm, tid)
                if tid < Int32(n_sub_t):
                    sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])

                rv0, rv1 = Float32(0.0), Float32(0.0)
                gkr0, gkr1 = Float32(0.0), Float32(0.0)
                rad0, rad1, rad2, rad3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if (warp == Int32(0)) & (bnd_emit != Int32(0)):
                    rv0, rv1, gkr0, gkr1, rad0, rad1, rad2, rad3 = (
                        self._finish_pool_norm_rope_to_smem(
                            v0,
                            v1,
                            v2,
                            v3,
                            bnd_rpos,
                            k_norm_w,
                            rope_cos,
                            rope_sin,
                            mu_k_nope,
                            gk_rope,
                            rad128,
                            k_sm,
                            Int32(0),
                            lane,
                            rope_cos_rows,
                            rms_eps,
                        )
                    )
                cute.arch.sync_threads()

                if (warp == Int32(0)) & (bnd_emit != Int32(0)):
                    slot = bnd_page * Int64(32) + (bnd_gid & Int64(31))
                    self._transform_and_pack_key_warp(
                        rv0,
                        rv1,
                        gkr0,
                        gkr1,
                        rad0,
                        rad1,
                        rad2,
                        rad3,
                        g_sm,
                        k_sm,
                        sh_t,
                        Int32(0),
                        lane,
                        slot,
                        scale_s2,
                        msb_u8,
                        lsb_u8,
                    )
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            # Role 3: Interior closing group pack CTAs (all 4 tokens live in read-only raw_index_key).
            ip_bid = bid - B - max_batch
            row = (ip_bid * Int32(4) + warp).to(Int64)
            is_interior = Int32(0)
            page = Int64(-1)
            g_id = Int64(0)
            first_row = Int64(0)

            if row < B64:
                req = Int64(request_ids[row])
                pos = Int64(query_positions[row])
                if (
                    (req >= Int64(0))
                    & (req < mb64)
                    & (pos >= Int64(0))
                    & (((pos + Int64(1)) & Int64(3)) == Int64(0))
                ):
                    state_slot = Int64(raw_state_slot_ids[req])
                    if state_slot >= Int64(0):
                        req_start = Int64(query_start_loc[req])
                        req_start_valid = (
                            (req_start >= Int64(0))
                            & (req_start < B64)
                            & (Int64(request_ids[req_start]) == req)
                        )
                        cur_first = (
                            Int64(query_positions[req_start])
                            if req_start_valid
                            else Int64(-1)
                        )
                        g_first = pos - Int64(3)
                        first_row = req_start + g_first - cur_first
                        last_row = req_start + pos - cur_first
                        all_curr = (
                            req_start_valid
                            & (cur_first >= Int64(0))
                            & (g_first >= cur_first)
                            & (first_row >= Int64(0))
                            & (last_row < B64)
                        )
                        if all_curr:
                            g_id = pos // Int64(4)
                            logical_page = g_id // Int64(32)
                            if (logical_page >= Int64(0)) & (logical_page < table_stride):
                                page = Int64(
                                    comp_block_table[req * table_stride + logical_page]
                                )
                                if page >= Int64(0):
                                    is_interior = Int32(1)

            if lane == Int32(0):
                sh_close[warp] = is_interior
            cute.arch.sync_threads()

            any_interior = (
                Int32(sh_close[0])
                | Int32(sh_close[1])
                | Int32(sh_close[2])
                | Int32(sh_close[3])
            )
            if any_interior != Int32(0):
                self._load_64x64_smem_v4(gk_nope, g_sm, tid)
                if tid < Int32(n_sub_t):
                    sh_t[tid] = Float32(sub_thresh[tid.to(Int64)])

                rv0, rv1 = Float32(0.0), Float32(0.0)
                gkr0, gkr1 = Float32(0.0), Float32(0.0)
                rad0, rad1, rad2, rad3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if is_interior != Int32(0):
                    v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    for off in cutlass.range_constexpr(4):
                        rk_b = (first_row + Int64(off)) * rk_row_stride
                        v0 = v0 + Float32(raw_index_key[rk_b + lane.to(Int64)])
                        v1 = v1 + Float32(raw_index_key[rk_b + (lane + Int32(32)).to(Int64)])
                        v2 = v2 + Float32(raw_index_key[rk_b + (lane + Int32(64)).to(Int64)])
                        v3 = v3 + Float32(raw_index_key[rk_b + (lane + Int32(96)).to(Int64)])
                    g_first_rpos = Int64(q_rope_positions[first_row * rope_pos_row_stride])
                    w_off = warp * Int32(128)
                    rv0, rv1, gkr0, gkr1, rad0, rad1, rad2, rad3 = (
                        self._finish_pool_norm_rope_to_smem(
                            v0,
                            v1,
                            v2,
                            v3,
                            g_first_rpos,
                            k_norm_w,
                            rope_cos,
                            rope_sin,
                            mu_k_nope,
                            gk_rope,
                            rad128,
                            k_sm,
                            w_off,
                            lane,
                            rope_cos_rows,
                            rms_eps,
                        )
                    )
                cute.arch.sync_threads()

                if is_interior != Int32(0):
                    w_off = warp * Int32(128)
                    slot = page * Int64(32) + (g_id & Int64(31))
                    self._transform_and_pack_key_warp(
                        rv0,
                        rv1,
                        gkr0,
                        gkr1,
                        rad0,
                        rad1,
                        rad2,
                        rad3,
                        g_sm,
                        k_sm,
                        sh_t,
                        w_off,
                        lane,
                        slot,
                        scale_s2,
                        msb_u8,
                        lsb_u8,
                    )


# =============================================================================
# Kernel 1: IsoIndexPass1Kernel (Ragged-Aware Paged 2-bit FP8-MMA + Bachelier-Stein + Histogram)
# =============================================================================


@cute.jit
def _strided_local_groups(g_global, rank, ws: cutlass.Constexpr[int]):
    """Map global eligible group count to rank-local striped-page group count."""
    g_pos = g_global if g_global > Int32(0) else Int32(0)
    shift = 6 if ws == 2 else 7
    round_mask = PAGE_SIZE_GROUPS * ws - 1
    rem = g_pos & Int32(round_mask)
    rem_r = rem - (rank << Int32(5))
    tail = Int32(0)
    if rem_r > Int32(0):
        tail = Int32(PAGE_SIZE_GROUPS) if rem_r >= Int32(PAGE_SIZE_GROUPS) else rem_r
    return ((g_pos >> Int32(shift)) << Int32(5)) + tail


class IsoIndexPass1Kernel(_IsoIndexPass1Mixin):
    def __init__(self, use_pdl: bool = False, page_shard_world: int = 1):
        assert page_shard_world in (1, 2, 4)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        lu_stride: Int64,
        table_stride: Int64,
        ctas_per_req: Int32,
        z_param: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, lu_stride, table_stride, ctas_per_req, z_param).launch(
            grid=(ctas_per_req, B, 1), block=(256, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        lu_stride: Int64,
        table_stride: Int64,
        ctas_per_req: Int32,
        z_param: Float32,
    ):
        if cutlass.const_expr(self.page_shard_world > 1):
            (
                q_fp8_u32,
                q_meta,
                msb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                query_positions,
                sequence_lengths,
                lu_scratch,
                hist_L,
                hist_U,
                shard_rank,
            ) = ptrs
        else:
            (
                q_fp8_u32,
                q_meta,
                msb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                query_positions,
                sequence_lengths,
                lu_scratch,
                hist_L,
                hist_U,
            ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        rank = Int32(0)
        if cutlass.const_expr(self.page_shard_world > 1):
            rank = Int64(shard_rank[Int64(0)]).to(Int32)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GROUP_SIZE)).to(Int32)
        if cutlass.const_expr(self.page_shard_world > 1):
            G_b = _strided_local_groups(G_b, rank, self.page_shard_world)
        lu_cap = lu_stride.to(Int32)
        if G_b > lu_cap:
            G_b = lu_cap

        if (G_b > Int32(BUDGET_GROUPS)) & (bid * Int32(128) < G_b):
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            t_row = lane // Int32(4)
            t_col = lane % Int32(4)

            alloc = cutlass.memory.SmemAllocator()
            sh_L = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
            sh_U = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
            sh_unpack = alloc.allocate_tensor(Uint32, cute.make_layout((256,)), byte_alignment=16)
            sh_L_addr = smem_ptr_to_u32(sh_L.iterator)
            sh_U_addr = smem_ptr_to_u32(sh_U.iterator)

            for k in cutlass.range_constexpr(HIST_BINS // 256):
                idx = tid + Int32(k * 256)
                sh_L[idx] = Int32(0)
                sh_U[idx] = Int32(0)
            sh_unpack[tid] = unpack_2bx4_to_fp8x4(tid.to(Uint32))
            cute.arch.sync_threads()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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

            t_col64 = t_col.to(Int64)
            b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3 = self._load_q_fp8_tiles(
                q_fp8_u32, b, t_row, t_col64, t_row < Int32(4)
            )

            bt_row = req_id * table_stride
            bt_row_ptr = comp_bt.toint() + bt_row * Int64(4)
            lu_row = b.to(Int64) * lu_stride
            msb_base_ptr = msb_u32.toint()
            step = ctas_per_req * Int32(128)
            base_g = bid * Int32(128) + warp * Int32(16)
            zero_L = Int32(0)
            zero_U = Int32(0)
            p_off0 = ((warp & Int32(1)) * Int32(16) + t_row).to(Int64)
            p_off1 = p_off0 + Int64(8)
            p_off_own = p_off0 if t_col == Int32(0) else p_off1
            msb_off0_lo = msb_base_ptr + (p_off0 * Int64(8) + t_col64) * Int64(4)
            msb_off0_hi = msb_off0_lo + Int64(16)
            msb_off1_lo = msb_base_ptr + (p_off1 * Int64(8) + t_col64) * Int64(4)
            msb_off1_hi = msb_off1_lo + Int64(16)
            s2_off_own = scale_s2.toint() + p_off_own * Int64(2)
            b_tiles = ((b0_0, b1_0), (b0_1, b1_1), (b0_2, b1_2), (b0_3, b1_3))

            if base_g < G_b:
                lp0 = (
                    ((base_g >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                    if cutlass.const_expr(self.page_shard_world > 1)
                    else (base_g >> Int32(5)).to(Int64)
                )
                page0 = (
                    ld_global_nc_i32_guarded(bt_row_ptr + lp0 * Int64(4))
                    if lp0 < table_stride
                    else Int32(-1)
                )
                g1_step = base_g + step
                page1 = Int32(-1)
                if g1_step < G_b:
                    lp1 = (
                        ((g1_step >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                        if cutlass.const_expr(self.page_shard_world > 1)
                        else (g1_step >> Int32(5)).to(Int64)
                    )
                    if lp1 < table_stride:
                        page1 = ld_global_nc_i32_guarded(bt_row_ptr + lp1 * Int64(4))

                w0_lo, w0_hi = Uint32(0), Uint32(0)
                w1_lo, w1_hi = Uint32(0), Uint32(0)
                s_own = Float32(0.0)
                if page0 >= Int32(0):
                    g0_i = base_g + t_row
                    g1_i = g0_i + Int32(8)
                    p0_64 = page0.to(Int64)
                    p_bytes = p0_64 * Int64(1024)
                    if g0_i < G_b:
                        w0_lo = ld_global_cs_u32(p_bytes + msb_off0_lo)
                        w0_hi = ld_global_cs_u32(p_bytes + msb_off0_hi)
                    if g1_i < G_b:
                        w1_lo = ld_global_cs_u32(p_bytes + msb_off1_lo)
                        w1_hi = ld_global_cs_u32(p_bytes + msb_off1_hi)
                    g_own_i = g0_i if t_col == Int32(0) else g1_i
                    if (t_col < Int32(2)) & (g_own_i < G_b):
                        s_own = ld_global_nc_f16_as_f32_guarded(p0_64 * Int64(64) + s2_off_own)

                while base_g < G_b:
                    next_g = base_g + step
                    next2_g = next_g + step

                    d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    for kt in cutlass.range_constexpr(4):
                        p_sel = Int32(0x4440 | kt)
                        a0 = Uint32(sh_unpack[byte_perm(w0_lo, Uint32(0), p_sel).to(Int32)])
                        a1 = Uint32(sh_unpack[byte_perm(w1_lo, Uint32(0), p_sel).to(Int32)])
                        a2 = Uint32(sh_unpack[byte_perm(w0_hi, Uint32(0), p_sel).to(Int32)])
                        a3 = Uint32(sh_unpack[byte_perm(w1_hi, Uint32(0), p_sel).to(Int32)])
                        d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(
                            d0, d1, d2, d3, a0, a1, a2, a3, b_tiles[kt][0], b_tiles[kt][1]
                        )

                    s_cur = s_own
                    w0_lo, w0_hi = Uint32(0), Uint32(0)
                    w1_lo, w1_hi = Uint32(0), Uint32(0)
                    s_own = Float32(0.0)
                    if page1 >= Int32(0):
                        ng0 = next_g + t_row
                        ng1 = ng0 + Int32(8)
                        p1_64 = page1.to(Int64)
                        np_bytes = p1_64 * Int64(1024)
                        if ng0 < G_b:
                            w0_lo = ld_global_cs_u32(np_bytes + msb_off0_lo)
                            w0_hi = ld_global_cs_u32(np_bytes + msb_off0_hi)
                        if ng1 < G_b:
                            w1_lo = ld_global_cs_u32(np_bytes + msb_off1_lo)
                            w1_hi = ld_global_cs_u32(np_bytes + msb_off1_hi)
                        ng_own = ng0 if t_col == Int32(0) else ng1
                        if (t_col < Int32(2)) & (ng_own < G_b):
                            s_own = ld_global_nc_f16_as_f32_guarded(p1_64 * Int64(64) + s2_off_own)

                    page2 = Int32(-1)
                    if next2_g < G_b:
                        lp2 = (
                            ((next2_g >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                            if cutlass.const_expr(self.page_shard_world > 1)
                            else (next2_g >> Int32(5)).to(Int64)
                        )
                        if lp2 < table_stride:
                            page2 = ld_global_nc_i32_guarded(bt_row_ptr + lp2 * Int64(4))

                    partner = lane ^ Int32(1)
                    p_d0 = cute.arch.shuffle_sync(d0, partner)
                    p_d1 = cute.arch.shuffle_sync(d1, partner)
                    p_d2 = cute.arch.shuffle_sync(d2, partner)
                    p_d3 = cute.arch.shuffle_sync(d3, partner)

                    g_own = (base_g + t_row) if t_col == Int32(0) else (base_g + t_row + Int32(8))
                    if t_col < Int32(2):
                        if g_own < G_b:
                            if page0 >= Int32(0):
                                r_h0 = d0 if t_col == Int32(0) else p_d2
                                r_h1 = d1 if t_col == Int32(0) else p_d3
                                r_h2 = p_d0 if t_col == Int32(0) else d2
                                r_h3 = p_d1 if t_col == Int32(0) else d3
                                zero_L, zero_U = self._score_and_histogram_group(
                                    r_h0,
                                    r_h1,
                                    r_h2,
                                    r_h3,
                                    s_cur,
                                    sq0,
                                    sq1,
                                    sq2,
                                    sq3,
                                    bi0,
                                    bi1,
                                    bi2,
                                    bi3,
                                    qn0,
                                    qn1,
                                    qn2,
                                    qn3,
                                    g00,
                                    g11,
                                    g22,
                                    g33,
                                    g01,
                                    g02,
                                    g03,
                                    g12,
                                    g13,
                                    g23,
                                    z_param,
                                    lu_scratch,
                                    lu_row + g_own.to(Int64),
                                    sh_L_addr,
                                    sh_U_addr,
                                    Int32(0),
                                    zero_L,
                                    zero_U,
                                )
                            else:
                                # Unmapped page: U=-1 < tau_lo (>=0) and L=0 <= tau_hi (>0),
                                # so Filter skips it without polluting histograms.
                                lu_scratch[lu_row + g_own.to(Int64)] = pack_f32x2_to_half2(
                                    Float32(0.0), Float32(-1.0)
                                )

                    base_g = next_g
                    page0 = page1
                    page1 = page2

            for sh in cutlass.range_constexpr(5):
                zero_L = zero_L + cute.arch.shuffle_sync_bfly(zero_L, offset=16 >> sh)
                zero_U = zero_U + cute.arch.shuffle_sync_bfly(zero_U, offset=16 >> sh)
            if lane == Int32(0):
                if zero_L > Int32(0):
                    red_add_shared_i32(sh_L_addr, zero_L)
                if zero_U > Int32(0):
                    red_add_shared_i32(sh_U_addr, zero_U)

            cute.arch.sync_threads()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            hb = b.to(Int64) * Int64(HIST_BINS)
            hL_base = hist_L.toint() + hb * Int64(4)
            hU_base = hist_U.toint() + hb * Int64(4)
            for k in cutlass.range_constexpr(HIST_BINS // 256):
                idx = tid + Int32(k * 256)
                vL = Int32(sh_L[idx])
                vU = Int32(sh_U[idx])
                if vL > Int32(0):
                    red_add_global_i32(hL_base + idx.to(Int64) * Int64(4), vL)
                if vU > Int32(0):
                    red_add_global_i32(hU_base + idx.to(Int64) * Int64(4), vU)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Kernel 1B: IsoIndexPass1QuadKernel (Prefill 4-Query / 2-Pair Key-Reuse Tiling)
# =============================================================================


class IsoIndexPass1QuadKernel(_IsoIndexPass1Mixin):
    def __init__(self, use_pdl: bool = False, page_shard_world: int = 1):
        assert page_shard_world in (1, 2, 4)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        lu_stride: Int64,
        table_stride: Int64,
        ctas_per_quad: Int32,
        z_param: Float32,
        stream: cuda.CUstream,
    ):
        num_quads = (B + Int32(3)) // Int32(4)
        self.kernel(ptrs, B, lu_stride, table_stride, ctas_per_quad, z_param).launch(
            grid=(ctas_per_quad, num_quads, 1), block=(256, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.jit
    def _epilogue_pair(
        self,
        d0,
        d1,
        d2,
        d3,
        s_own,
        page,
        g_own,
        G_my,
        is_g1,
        lane,
        z_param,
        sh_qm,
        qm_idx_off,
        lu_scratch,
        lu_row_my,
        sh_L_addr,
        sh_U_addr,
        sh_off,
        zero_L,
        zero_U,
    ):
        partner = lane ^ Int32(1)
        p_d0 = cute.arch.shuffle_sync(d0, partner)
        p_d1 = cute.arch.shuffle_sync(d1, partner)
        p_d2 = cute.arch.shuffle_sync(d2, partner)
        p_d3 = cute.arch.shuffle_sync(d3, partner)

        if g_own < G_my:
            if page >= Int64(0):
                r_h0 = d0 if is_g1 == Int32(0) else p_d2
                r_h1 = d1 if is_g1 == Int32(0) else p_d3
                r_h2 = p_d0 if is_g1 == Int32(0) else d2
                r_h3 = p_d1 if is_g1 == Int32(0) else d3
                zero_L, zero_U = self._score_and_histogram_group(
                    r_h0,
                    r_h1,
                    r_h2,
                    r_h3,
                    s_own,
                    Float32(sh_qm[qm_idx_off + Int32(0)]),
                    Float32(sh_qm[qm_idx_off + Int32(1)]),
                    Float32(sh_qm[qm_idx_off + Int32(2)]),
                    Float32(sh_qm[qm_idx_off + Int32(3)]),
                    Float32(sh_qm[qm_idx_off + Int32(4)]),
                    Float32(sh_qm[qm_idx_off + Int32(5)]),
                    Float32(sh_qm[qm_idx_off + Int32(6)]),
                    Float32(sh_qm[qm_idx_off + Int32(7)]),
                    Float32(sh_qm[qm_idx_off + Int32(8)]),
                    Float32(sh_qm[qm_idx_off + Int32(9)]),
                    Float32(sh_qm[qm_idx_off + Int32(10)]),
                    Float32(sh_qm[qm_idx_off + Int32(11)]),
                    Float32(sh_qm[qm_idx_off + Int32(12)]),
                    Float32(sh_qm[qm_idx_off + Int32(13)]),
                    Float32(sh_qm[qm_idx_off + Int32(14)]),
                    Float32(sh_qm[qm_idx_off + Int32(15)]),
                    Float32(sh_qm[qm_idx_off + Int32(16)]),
                    Float32(sh_qm[qm_idx_off + Int32(17)]),
                    Float32(sh_qm[qm_idx_off + Int32(18)]),
                    Float32(sh_qm[qm_idx_off + Int32(19)]),
                    Float32(sh_qm[qm_idx_off + Int32(20)]),
                    Float32(sh_qm[qm_idx_off + Int32(21)]),
                    z_param,
                    lu_scratch,
                    lu_row_my + g_own.to(Int64),
                    sh_L_addr,
                    sh_U_addr,
                    sh_off,
                    zero_L,
                    zero_U,
                )
            else:
                lu_scratch[lu_row_my + g_own.to(Int64)] = pack_f32x2_to_half2(
                    Float32(0.0), Float32(-1.0)
                )
        return zero_L, zero_U

    @cute.jit
    def _load_req_groups(
        self, b_idx, B, lu_cap, request_ids, query_positions, sequence_lengths, rank
    ):
        r, G_all = Int64(-1), Int32(0)
        if b_idx < B:
            r = Int64(request_ids[b_idx.to(Int64)])
            qc = Int64(query_positions[b_idx.to(Int64)]) + Int64(1)
            sl = Int64(sequence_lengths[r])
            gt = ((qc if qc < sl else sl) // Int64(GROUP_SIZE)).to(Int32)
            if cutlass.const_expr(self.page_shard_world > 1):
                gt = _strided_local_groups(gt, rank, self.page_shard_world)
            if gt > lu_cap:
                gt = lu_cap
            G_all = gt if gt > Int32(BUDGET_GROUPS) else Int32(0)
        return r, G_all

    @cute.jit
    def _reduce_zero_bins(
        self,
        zL,
        zU,
        lane,
        G_lo,
        G_hi,
        sh_L_addr,
        sh_U_addr,
        bin_off_lo: cutlass.Constexpr[int],
        bin_off_hi: cutlass.Constexpr[int],
    ):
        for off_b in cutlass.range_constexpr(4):
            sh_b = 16 if off_b == 0 else (8 if off_b == 1 else (4 if off_b == 2 else 1))
            zL = zL + cute.arch.shuffle_sync_bfly(zL, offset=sh_b)
            zU = zU + cute.arch.shuffle_sync_bfly(zU, offset=sh_b)
        if (lane == Int32(0)) & (G_lo > Int32(0)):
            if zL > Int32(0):
                red_add_shared_i32(sh_L_addr + Int32(bin_off_lo), zL)
            if zU > Int32(0):
                red_add_shared_i32(sh_U_addr + Int32(bin_off_lo), zU)
        if (lane == Int32(2)) & (G_hi > Int32(0)):
            if zL > Int32(0):
                red_add_shared_i32(sh_L_addr + Int32(bin_off_hi), zL)
            if zU > Int32(0):
                red_add_shared_i32(sh_U_addr + Int32(bin_off_hi), zU)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        B: Int32,
        lu_stride: Int64,
        table_stride: Int64,
        ctas_per_quad: Int32,
        z_param: Float32,
    ):
        if cutlass.const_expr(self.page_shard_world > 1):
            (
                q_fp8_u32,
                q_meta,
                msb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                query_positions,
                sequence_lengths,
                lu_scratch,
                hist_L,
                hist_U,
                shard_rank,
            ) = ptrs
        else:
            (
                q_fp8_u32,
                q_meta,
                msb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                query_positions,
                sequence_lengths,
                lu_scratch,
                hist_L,
                hist_U,
            ) = ptrs

        bid, quad_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        b0 = quad_idx * Int32(4)
        b1 = b0 + Int32(1)
        b2 = b0 + Int32(2)
        b3 = b0 + Int32(3)

        rank = Int32(0)
        if cutlass.const_expr(self.page_shard_world > 1):
            rank = Int64(shard_rank[Int64(0)]).to(Int32)

        lu_cap = lu_stride.to(Int32)
        r0, G0_all = self._load_req_groups(
            b0, B, lu_cap, request_ids, query_positions, sequence_lengths, rank
        )
        r1, G1_all = self._load_req_groups(
            b1, B, lu_cap, request_ids, query_positions, sequence_lengths, rank
        )
        r2, G2_all = self._load_req_groups(
            b2, B, lu_cap, request_ids, query_positions, sequence_lengths, rank
        )
        r3, G3_all = self._load_req_groups(
            b3, B, lu_cap, request_ids, query_positions, sequence_lengths, rank
        )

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
            sh_unpack = alloc.allocate_tensor(Uint32, cute.make_layout((256,)), byte_alignment=16)
            sh_L_addr = smem_ptr_to_u32(sh_L.iterator)
            sh_U_addr = smem_ptr_to_u32(sh_U.iterator)
            sh_unpack[tid] = unpack_2bx4_to_fp8x4(tid.to(Uint32))
            for k in cutlass.range_constexpr((HIST_BINS * 4) // 256):
                idx = tid + Int32(k * 256)
                sh_L[idx] = Int32(0)
                sh_U[idx] = Int32(0)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
                req_eff = (
                    req_ref
                    if same_all != Int32(0)
                    else (
                        r0
                        if pass_i == Int32(0)
                        else (r1 if pass_i == Int32(1) else (r2 if pass_i == Int32(2) else r3))
                    )
                )
                G_e01 = G0_e if G0_e >= G1_e else G1_e
                G_e23 = G2_e if G2_e >= G3_e else G3_e
                G_eff = G_e01 if G_e01 >= G_e23 else G_e23

                if (G_eff > Int32(0)) & (bid * Int32(128) < G_eff):
                    if pass_i > Int32(0):
                        for k in cutlass.range_constexpr((HIST_BINS * 4) // 256):
                            idx = tid + Int32(k * 256)
                            sh_L[idx] = Int32(0)
                            sh_U[idx] = Int32(0)
                    cute.arch.sync_threads()

                    h_idx = t_row & Int32(3)
                    q_idx0 = b0 if t_row < Int32(4) else b1
                    q_act0 = G0_e if t_row < Int32(4) else G1_e
                    b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3 = self._load_q_fp8_tiles(
                        q_fp8_u32, q_idx0, h_idx, t_col64, q_act0 > Int32(0)
                    )

                    q_idx1 = b2 if t_row < Int32(4) else b3
                    q_act1 = G2_e if t_row < Int32(4) else G3_e
                    c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3 = self._load_q_fp8_tiles(
                        q_fp8_u32, q_idx1, h_idx, t_col64, q_act1 > Int32(0)
                    )

                    G_my0 = G0_e if is_q1 == Int32(0) else G1_e
                    G_my1 = G2_e if is_q1 == Int32(0) else G3_e
                    bt_row = req_eff * table_stride
                    bt_row_ptr = comp_bt.toint() + bt_row * Int64(4)
                    base_g = bid * Int32(128) + warp * Int32(16)
                    zL0, zU0 = Int32(0), Int32(0)
                    zL1, zU1 = Int32(0), Int32(0)
                    p_off0 = ((warp & Int32(1)) * Int32(16) + t_row).to(Int64)
                    p_off1 = p_off0 + Int64(8)
                    p_off_own = p_off0 if is_g1 == Int32(0) else p_off1
                    msb_off0_lo = msb_base_ptr + (p_off0 * Int64(8) + t_col64) * Int64(4)
                    msb_off0_hi = msb_off0_lo + Int64(16)
                    msb_off1_lo = msb_base_ptr + (p_off1 * Int64(8) + t_col64) * Int64(4)
                    msb_off1_hi = msb_off1_lo + Int64(16)
                    s2_off_own = scale_s2.toint() + p_off_own * Int64(2)
                    b_tiles = ((b0_0, b1_0), (b0_1, b1_1), (b0_2, b1_2), (b0_3, b1_3))
                    c_tiles = ((c0_0, c1_0), (c0_1, c1_1), (c0_2, c1_2), (c0_3, c1_3))

                    if base_g < G_eff:
                        lp0 = (
                            ((base_g >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                            if cutlass.const_expr(self.page_shard_world > 1)
                            else (base_g >> Int32(5)).to(Int64)
                        )
                        page0 = (
                            ld_global_nc_i32_guarded(bt_row_ptr + lp0 * Int64(4))
                            if lp0 < table_stride
                            else Int32(-1)
                        )
                        g1_step = base_g + step
                        page1 = Int32(-1)
                        if g1_step < G_eff:
                            lp1 = (
                                ((g1_step >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                                if cutlass.const_expr(self.page_shard_world > 1)
                                else (g1_step >> Int32(5)).to(Int64)
                            )
                            if lp1 < table_stride:
                                page1 = ld_global_nc_i32_guarded(bt_row_ptr + lp1 * Int64(4))

                        w0_lo, w0_hi = Uint32(0), Uint32(0)
                        w1_lo, w1_hi = Uint32(0), Uint32(0)
                        s_own = Float32(0.0)
                        if page0 >= Int32(0):
                            g0_i = base_g + t_row
                            g1_i = g0_i + Int32(8)
                            p0_64 = page0.to(Int64)
                            p_bytes = p0_64 * Int64(1024)
                            if g0_i < G_eff:
                                w0_lo = ld_global_nc_u32_guarded(p_bytes + msb_off0_lo)
                                w0_hi = ld_global_nc_u32_guarded(p_bytes + msb_off0_hi)
                            if g1_i < G_eff:
                                w1_lo = ld_global_nc_u32_guarded(p_bytes + msb_off1_lo)
                                w1_hi = ld_global_nc_u32_guarded(p_bytes + msb_off1_hi)
                            g_own_i = g0_i if is_g1 == Int32(0) else g1_i
                            if (t_col < Int32(2)) & (g_own_i < G_eff):
                                s_own = ld_global_nc_f16_as_f32_guarded(p0_64 * Int64(64) + s2_off_own)

                        while base_g < G_eff:
                            next_g = base_g + step
                            next2_g = next_g + step

                            d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                            e0, e1, e2, e3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                            for kt in cutlass.range_constexpr(4):
                                p_sel = Int32(0x4440 | kt)
                                a0 = Uint32(sh_unpack[byte_perm(w0_lo, Uint32(0), p_sel).to(Int32)])
                                a1 = Uint32(sh_unpack[byte_perm(w1_lo, Uint32(0), p_sel).to(Int32)])
                                a2 = Uint32(sh_unpack[byte_perm(w0_hi, Uint32(0), p_sel).to(Int32)])
                                a3 = Uint32(sh_unpack[byte_perm(w1_hi, Uint32(0), p_sel).to(Int32)])
                                d0, d1, d2, d3 = mma_m16n8k32_f32_e4m3(
                                    d0, d1, d2, d3, a0, a1, a2, a3, b_tiles[kt][0], b_tiles[kt][1]
                                )
                                e0, e1, e2, e3 = mma_m16n8k32_f32_e4m3(
                                    e0, e1, e2, e3, a0, a1, a2, a3, c_tiles[kt][0], c_tiles[kt][1]
                                )

                            s_cur = cute.arch.shuffle_sync(s_own, s_src_lane)

                            # 3-stage decoupled prefetch pinned via .nc inline asm before both
                            # Bachelier-Stein epilogues: page1 was fetched 1 full iteration
                            # earlier; issue iter i+1 msb/scale in place AND iter i+2 comp_bt.
                            w0_lo, w0_hi = Uint32(0), Uint32(0)
                            w1_lo, w1_hi = Uint32(0), Uint32(0)
                            s_own = Float32(0.0)
                            if page1 >= Int32(0):
                                ng0 = next_g + t_row
                                ng1 = ng0 + Int32(8)
                                p1_64 = page1.to(Int64)
                                np_bytes = p1_64 * Int64(1024)
                                if ng0 < G_eff:
                                    w0_lo = ld_global_nc_u32_guarded(np_bytes + msb_off0_lo)
                                    w0_hi = ld_global_nc_u32_guarded(np_bytes + msb_off0_hi)
                                if ng1 < G_eff:
                                    w1_lo = ld_global_nc_u32_guarded(np_bytes + msb_off1_lo)
                                    w1_hi = ld_global_nc_u32_guarded(np_bytes + msb_off1_hi)
                                ng_own = ng0 if is_g1 == Int32(0) else ng1
                                if (t_col < Int32(2)) & (ng_own < G_eff):
                                    s_own = ld_global_nc_f16_as_f32_guarded(p1_64 * Int64(64) + s2_off_own)

                            page2 = Int32(-1)
                            if next2_g < G_eff:
                                lp2 = (
                                    ((next2_g >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                                    if cutlass.const_expr(self.page_shard_world > 1)
                                    else (next2_g >> Int32(5)).to(Int64)
                                )
                                if lp2 < table_stride:
                                    page2 = ld_global_nc_i32_guarded(bt_row_ptr + lp2 * Int64(4))

                            g_own = (base_g + t_row) if is_g1 == Int32(0) else (base_g + t_row + Int32(8))
                            page_cur64 = page0.to(Int64)
                            if G_e01 > Int32(0):
                                zL0, zU0 = self._epilogue_pair(
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                    s_cur,
                                    page_cur64,
                                    g_own,
                                    G_my0,
                                    is_g1,
                                    lane,
                                    z_param,
                                    sh_qm,
                                    qm_idx0,
                                    lu_scratch,
                                    lu_row0,
                                    sh_L_addr,
                                    sh_U_addr,
                                    sh_off0,
                                    zL0,
                                    zU0,
                                )
                            if G_e23 > Int32(0):
                                zL1, zU1 = self._epilogue_pair(
                                    e0,
                                    e1,
                                    e2,
                                    e3,
                                    s_cur,
                                    page_cur64,
                                    g_own,
                                    G_my1,
                                    is_g1,
                                    lane,
                                    z_param,
                                    sh_qm,
                                    qm_idx1,
                                    lu_scratch,
                                    lu_row1,
                                    sh_L_addr,
                                    sh_U_addr,
                                    sh_off1,
                                    zL1,
                                    zU1,
                                )

                            base_g = next_g
                            page0 = page1
                            page1 = page2

                    if G_e01 > Int32(0):
                        self._reduce_zero_bins(
                            zL0, zU0, lane, G0_e, G1_e, sh_L_addr, sh_U_addr, 0, HIST_BINS * 4
                        )
                    if G_e23 > Int32(0):
                        self._reduce_zero_bins(
                            zL1, zU1, lane, G2_e, G3_e, sh_L_addr, sh_U_addr, HIST_BINS * 8, HIST_BINS * 12
                        )

                    cute.arch.sync_threads()
                    if cutlass.const_expr(self.use_pdl):
                        if pass_i + Int32(1) == n_passes:
                            cute.arch.griddepcontrol_launch_dependents()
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
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Kernel 2: IsoIndexHistThreshKernel (256-thread / 8-warp single-wave v4 reverse scan)
# =============================================================================


class IsoIndexHistThreshKernel:
    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, stream: cuda.CUstream):
        self.kernel(ptrs).launch(grid=(B, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _emit_thresh(
        self,
        excl,
        incl,
        c1,
        c2,
        c3,
        chunk_idx,
        tid,
        thresh_out,
        out_idx,
        is_upper: cutlass.Constexpr[bool],
    ):
        if (excl < Int32(BUDGET_GROUPS)) & (incl >= Int32(BUDGET_GROUPS)):
            base_bin = chunk_idx * Int32(4)
            found = base_bin
            if (excl + c3) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(3)
            elif (excl + c3 + c2) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(2)
            elif (excl + c3 + c2 + c1) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(1)
            thresh_out[out_idx] = (
                hist_bin_to_f32_hi(found)
                if cutlass.const_expr(is_upper)
                else hist_bin_to_f32_lo(found)
            )
        elif (tid == Int32(255)) & (incl < Int32(BUDGET_GROUPS)):
            thresh_out[out_idx] = (
                hist_bin_to_f32_hi(Int32(0))
                if cutlass.const_expr(is_upper)
                else Float32(0.0)
            )

    @cute.kernel
    def kernel(self, ptrs: tuple):
        hist_L, hist_U, thresh_out = ptrs
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)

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
        self._emit_thresh(
            incl_L - sL,
            incl_L,
            l1,
            l2,
            l3,
            chunk_idx,
            tid,
            thresh_out,
            b.to(Int64) * Int64(2) + Int64(0),
            False,
        )
        incl_U = wbU + wpU
        self._emit_thresh(
            incl_U - sU,
            incl_U,
            u1,
            u2,
            u3,
            chunk_idx,
            tid,
            thresh_out,
            b.to(Int64) * Int64(2) + Int64(1),
            True,
        )


# =============================================================================
# Kernel 3A: IsoIndexFilterKernel (Strictly Warp-Uniform L2-Resident Filter)
# =============================================================================


class IsoIndexFilterKernel:
    def __init__(
        self,
        vec4: bool = False,
        refine_certain: bool = False,
        use_pdl: bool = False,
        page_shard_world: int = 1,
    ):
        assert page_shard_world in (1, 2, 4)
        self.vec4 = bool(vec4)
        self.refine_certain = bool(refine_certain)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def _emit_thresh_smem(
        self,
        excl,
        incl,
        c1,
        c2,
        c3,
        chunk_idx,
        tid,
        sh_tau,
        out_idx: cutlass.Constexpr[int],
        is_upper: cutlass.Constexpr[bool],
    ):
        if (excl < Int32(BUDGET_GROUPS)) & (incl >= Int32(BUDGET_GROUPS)):
            base_bin = chunk_idx * Int32(4)
            found = base_bin
            if (excl + c3) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(3)
            elif (excl + c3 + c2) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(2)
            elif (excl + c3 + c2 + c1) >= Int32(BUDGET_GROUPS):
                found = base_bin + Int32(1)
            sh_tau[out_idx] = (
                hist_bin_to_f32_hi(found)
                if cutlass.const_expr(is_upper)
                else hist_bin_to_f32_lo(found)
            )
        elif (tid == Int32(255)) & (incl < Int32(BUDGET_GROUPS)):
            sh_tau[out_idx] = (
                hist_bin_to_f32_hi(Int32(0))
                if cutlass.const_expr(is_upper)
                else Float32(0.0)
            )

    @cute.jit
    def _compute_thresholds(self, hist_L, hist_U, b, tid, warp, lane):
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
        sh_tau = alloc.allocate_tensor(Float32, cute.make_layout((2,)), byte_alignment=16)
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
        self._emit_thresh_smem(incl_L - sL, incl_L, l1, l2, l3, chunk_idx, tid, sh_tau, 0, False)
        incl_U = wbU + wpU
        self._emit_thresh_smem(incl_U - sU, incl_U, u1, u2, u3, chunk_idx, tid, sh_tau, 1, True)
        cute.arch.sync_threads()
        return Float32(sh_tau[0]), Float32(sh_tau[1])

    @cute.jit
    def _classify_lu(self, packed, valid, tau_lo, tau_hi, split_certain):
        is_c, is_s, L = Int32(0), Int32(0), Float32(0.0)
        if valid:
            L, U = f16x2_to_f32x2(packed)
            if cutlass.const_expr(not self.refine_certain):
                if L > tau_hi:
                    is_c = Int32(1)
                elif U >= tau_lo:
                    is_s = Int32(1)
            else:
                if split_certain != Int32(0):
                    if L > tau_hi:
                        is_c = Int32(1)
                    elif U >= tau_lo:
                        is_s = Int32(1)
                else:
                    if U >= tau_lo:
                        is_s = Int32(1)
        return is_c, is_s, L

    @cute.jit
    def _compact(
        self,
        items: tuple,
        lane,
        lane_mask,
        cnt_addr,
        out_ids,
        out_scores,
        out_row,
        out_limit,
        write_scores: cutlass.Constexpr[bool],
    ):
        masks = tuple(ballot_sync_all(item[0]) for item in items)
        any_mask = masks[0]
        for idx in cutlass.range_constexpr(1, len(items)):
            any_mask = any_mask | masks[idx]
        if any_mask != Uint32(0):
            offs = []
            running = Int32(0)
            for idx in cutlass.range_constexpr(len(items)):
                offs.append(running)
                running = running + popc_u32(masks[idx])
            base = Int32(0)
            if lane == Int32(0):
                base = atomic_add_global_i32(cnt_addr, running)
            base = cute.arch.shuffle_sync(base, Int32(0))
            for idx in cutlass.range_constexpr(len(items)):
                fl, gid_i, sc_i = items[idx]
                if fl != Int32(0):
                    slot = base + offs[idx] + popc_u32(masks[idx] & lane_mask)
                    if slot < out_limit:
                        out_ids[out_row + slot.to(Int64)] = gid_i
                        if cutlass.const_expr(write_scores):
                            out_scores[out_row + slot.to(Int64)] = Float32(1e6) + sc_i

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        lu_stride: Int64,
        max_cands: Int32,
        surv_lim: Int32,
        ctas_per_req: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, lu_stride, max_cands, surv_lim, ctas_per_req).launch(
            grid=(ctas_per_req, B, 1), block=(256, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        lu_stride: Int64,
        max_cands: Int32,
        surv_lim: Int32,
        ctas_per_req: Int32,
    ):
        if cutlass.const_expr(self.page_shard_world > 1):
            (
                lu_scratch,
                hist_L,
                hist_U,
                thresh_out,
                request_ids,
                query_positions,
                sequence_lengths,
                surv_ids,
                cand_ids,
                cand_scores,
                counters,
                shard_rank,
            ) = ptrs
        else:
            (
                lu_scratch,
                hist_L,
                hist_U,
                thresh_out,
                request_ids,
                query_positions,
                sequence_lengths,
                surv_ids,
                cand_ids,
                cand_scores,
                counters,
            ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        rank = Int32(0)
        if cutlass.const_expr(self.page_shard_world > 1):
            rank = Int64(shard_rank[Int64(0)]).to(Int32)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GROUP_SIZE)).to(Int32)
        if cutlass.const_expr(self.page_shard_world > 1):
            G_b = _strided_local_groups(G_b, rank, self.page_shard_world)
        lu_cap = lu_stride.to(Int32)
        if G_b > lu_cap:
            G_b = lu_cap

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        cta_span = Int32(1024) if cutlass.const_expr(self.vec4) else Int32(256)
        if (G_b <= Int32(BUDGET_GROUPS)) & (bid == Int32(0)):
            if tid == Int32(0):
                thresh_out[b.to(Int64) * Int64(2) + Int64(0)] = Float32(0.0)
                thresh_out[b.to(Int64) * Int64(2) + Int64(1)] = hist_bin_to_f32_hi(Int32(0))
            if cutlass.const_expr(self.refine_certain):
                if G_b > Int32(0):
                    cand_row = b.to(Int64) * max_cands.to(Int64)
                    g0 = tid
                    g1 = tid + Int32(256)
                    if g0 < G_b:
                        surv_ids[cand_row + g0.to(Int64)] = g0
                    if g1 < G_b:
                        surv_ids[cand_row + g1.to(Int64)] = g1
                    if tid == Int32(0):
                        counters[b.to(Int64) * Int64(3) + Int64(0)] = G_b
        if (G_b > Int32(BUDGET_GROUPS)) & (bid * cta_span < G_b):
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

            tau_lo, tau_hi = self._compute_thresholds(hist_L, hist_U, b, tid, warp, lane)
            if (bid == Int32(0)) & (tid == Int32(0)):
                thresh_out[b.to(Int64) * Int64(2) + Int64(0)] = tau_lo
                thresh_out[b.to(Int64) * Int64(2) + Int64(1)] = tau_hi

            lu_row = b.to(Int64) * lu_stride
            cand_row = b.to(Int64) * max_cands.to(Int64)
            surv_cnt_addr = counters.toint() + (b.to(Int64) * Int64(3) + Int64(0)) * Int64(4)
            cand_cnt_addr = counters.toint() + (b.to(Int64) * Int64(3) + Int64(1)) * Int64(4)
            cert_cnt_addr = counters.toint() + (b.to(Int64) * Int64(3) + Int64(2)) * Int64(4)
            cert_cap = max_cands - surv_lim
            cert_row = cand_row + surv_lim.to(Int64)
            split_certain = Int32(1) if surv_lim < max_cands else Int32(0)

            if cutlass.const_expr(self.vec4):
                lu_row_ptr = lu_scratch.toint() + lu_row * Int64(4)
                aligned16 = (lu_row_ptr & Int64(15)) == Int64(0)
                step = ctas_per_req * Int32(1024)
                base_g = bid * Int32(1024) + warp * Int32(128)
                while base_g < G_b:
                    g0 = base_g + lane * Int32(4)
                    g1 = g0 + Int32(1)
                    g2 = g0 + Int32(2)
                    g3 = g0 + Int32(3)
                    p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if aligned16 & (base_g + Int32(128) <= G_b):
                        p0, p1, p2, p3 = ld_global_v4_u32(lu_row_ptr + g0.to(Int64) * Int64(4))
                    else:
                        p0 = Uint32(lu_scratch[lu_row + g0.to(Int64)]) if g0 < G_b else Uint32(0)
                        p1 = Uint32(lu_scratch[lu_row + g1.to(Int64)]) if g1 < G_b else Uint32(0)
                        p2 = Uint32(lu_scratch[lu_row + g2.to(Int64)]) if g2 < G_b else Uint32(0)
                        p3 = Uint32(lu_scratch[lu_row + g3.to(Int64)]) if g3 < G_b else Uint32(0)

                    is_c0, is_s0, L0 = self._classify_lu(p0, g0 < G_b, tau_lo, tau_hi, split_certain)
                    is_c1, is_s1, L1 = self._classify_lu(p1, g1 < G_b, tau_lo, tau_hi, split_certain)
                    is_c2, is_s2, L2 = self._classify_lu(p2, g2 < G_b, tau_lo, tau_hi, split_certain)
                    is_c3, is_s3, L3 = self._classify_lu(p3, g3 < G_b, tau_lo, tau_hi, split_certain)

                    self._compact(
                        ((is_s0, g0, L0), (is_s1, g1, L1), (is_s2, g2, L2), (is_s3, g3, L3)),
                        lane, lane_mask, surv_cnt_addr, surv_ids, cand_scores,
                        cand_row, surv_lim, False,
                    )
                    if cutlass.const_expr(not self.refine_certain):
                        self._compact(
                            ((is_c0, g0, L0), (is_c1, g1, L1), (is_c2, g2, L2), (is_c3, g3, L3)),
                            lane, lane_mask, cand_cnt_addr, cand_ids, cand_scores,
                            cand_row, max_cands, True,
                        )
                    else:
                        if split_certain != Int32(0):
                            self._compact(
                                ((is_c0, g0, L0), (is_c1, g1, L1), (is_c2, g2, L2), (is_c3, g3, L3)),
                                lane, lane_mask, cert_cnt_addr, surv_ids, cand_scores,
                                cert_row, cert_cap, False,
                            )
                    base_g = base_g + step
            else:
                step = ctas_per_req * Int32(256)
                step2 = step * Int32(2)
                base_g = bid * Int32(256) + warp * Int32(32)
                while base_g < G_b:
                    g0 = base_g + lane
                    g1 = base_g + step + lane

                    p0 = Uint32(lu_scratch[lu_row + g0.to(Int64)]) if g0 < G_b else Uint32(0)
                    p1 = Uint32(lu_scratch[lu_row + g1.to(Int64)]) if g1 < G_b else Uint32(0)

                    is_c0, is_s0, L0 = self._classify_lu(p0, g0 < G_b, tau_lo, tau_hi, split_certain)
                    is_c1, is_s1, L1 = self._classify_lu(p1, g1 < G_b, tau_lo, tau_hi, split_certain)

                    self._compact(
                        ((is_s0, g0, L0), (is_s1, g1, L1)),
                        lane, lane_mask, surv_cnt_addr, surv_ids, cand_scores,
                        cand_row, surv_lim, False,
                    )
                    if cutlass.const_expr(not self.refine_certain):
                        self._compact(
                            ((is_c0, g0, L0), (is_c1, g1, L1)),
                            lane, lane_mask, cand_cnt_addr, cand_ids, cand_scores,
                            cand_row, max_cands, True,
                        )
                    else:
                        if split_certain != Int32(0):
                            self._compact(
                                ((is_c0, g0, L0), (is_c1, g1, L1)),
                                lane, lane_mask, cert_cnt_addr, surv_ids, cand_scores,
                                cert_row, cert_cap, False,
                            )
                    base_g = base_g + step2

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Kernel 3B: IsoIndexBalancedRefineKernel (Strictly Warp-Uniform 8-Lane Refine)
# =============================================================================


class IsoIndexBalancedRefineKernel:
    def __init__(
        self,
        lsb_bits: int = 4,
        cache_nc: bool = False,
        use_pdl: bool = False,
        page_shard_world: int = 1,
    ):
        assert lsb_bits in (2, 4)
        assert page_shard_world in (1, 2, 4)
        self.lsb_bits = int(lsb_bits)
        self.cache_nc = bool(cache_nc)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def _load_surv_gid(self, s_idx, n_total, n_cert, surv_lim, cand_row, surv_ids):
        g_s = Int32(0)
        if s_idx < n_total:
            src_idx = surv_lim + s_idx if s_idx < n_cert else (s_idx - n_cert)
            g_s = Int32(surv_ids[cand_row + src_idx.to(Int64)])
        return g_s

    @cute.jit
    def _load_page(self, s_idx, n_total, g_s, table_stride, bt_row, comp_bt, rank):
        page = Int32(-1)
        if s_idx < n_total:
            logical_page = (
                ((g_s >> Int32(5)) * Int32(self.page_shard_world) + rank).to(Int64)
                if cutlass.const_expr(self.page_shard_world > 1)
                else (g_s >> Int32(5)).to(Int64)
            )
            if (logical_page >= Int64(0)) & (logical_page < table_stride):
                page = Int32(comp_bt[bt_row + logical_page])
        return page

    @cute.jit
    def _load_group_planes(
        self,
        s_idx,
        n_total,
        g_s,
        page,
        sub_lane,
        scale_s2,
        msb_base_ptr,
        lsb_base_ptr,
    ):
        sc = Float32(0.0)
        mw = Uint32(0)
        lw0 = Uint32(0)
        lw1 = Uint32(0)
        if (s_idx < n_total) & (page >= Int32(0)):
            p_idx = page.to(Int64) * Int64(32) + (g_s & Int32(31)).to(Int64)
            if sub_lane == Int32(0):
                sc = Float32(scale_s2[p_idx])
            if cutlass.const_expr(self.cache_nc):
                mw = ld_global_nc_u32_guarded(
                    msb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4)
                )
            else:
                mw = ld_global_cs_u32(
                    msb_base_ptr + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4)
                )
            if cutlass.const_expr(self.lsb_bits == 4):
                lw0, lw1 = ld_global_nc_v2_u32(
                    lsb_base_ptr
                    + (p_idx * Int64(16) + (sub_lane * Int32(2)).to(Int64)) * Int64(4)
                )
            else:
                if cutlass.const_expr(self.cache_nc):
                    lw0 = ld_global_nc_u32_guarded(
                        lsb_base_ptr
                        + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4)
                    )
                else:
                    lw0 = ld_global_cs_u32(
                        lsb_base_ptr
                        + (p_idx * Int64(8) + sub_lane.to(Int64)) * Int64(4)
                    )
        return sc, mw, lw0, lw1

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        table_stride: Int64,
        max_cands: Int32,
        surv_lim: Int32,
        ctas_per_req: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, table_stride, max_cands, surv_lim, ctas_per_req).launch(
            grid=(ctas_per_req, B, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        table_stride: Int64,
        max_cands: Int32,
        surv_lim: Int32,
        ctas_per_req: Int32,
    ):
        if cutlass.const_expr(self.page_shard_world > 1):
            (
                surv_ids,
                counters,
                q_tilde,
                q_meta,
                lut,
                msb_u32,
                lsb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                cand_ids,
                cand_scores,
                shard_rank,
            ) = ptrs
        else:
            (
                surv_ids,
                counters,
                q_tilde,
                q_meta,
                lut,
                msb_u32,
                lsb_u32,
                scale_s2,
                comp_bt,
                request_ids,
                cand_ids,
                cand_scores,
            ) = ptrs

        bid, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        rank = Int32(0)
        if cutlass.const_expr(self.page_shard_world > 1):
            rank = Int64(shard_rank[Int64(0)]).to(Int32)

        req_id = Int64(request_ids[b.to(Int64)])
        lut_size = 4 * (1 << self.lsb_bits)
        alloc = cutlass.memory.SmemAllocator()
        sh_lut = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        sh_q = alloc.allocate_tensor(Float32, cute.make_layout((512,)), byte_alignment=16)
        sh_q_addr = smem_ptr_to_u32(sh_q.iterator)
        if tid < Int32(lut_size):
            sh_lut[tid] = Float32(lut[tid.to(Int64)])
        mb = b.to(Int64) * Int64(28)
        bi0 = Float32(q_meta[mb + Int64(4)])
        bi1 = Float32(q_meta[mb + Int64(5)])
        bi2 = Float32(q_meta[mb + Int64(6)])
        bi3 = Float32(q_meta[mb + Int64(7)])

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        n_surv = Int32(counters[b.to(Int64) * Int64(3) + Int64(0)])
        if n_surv > surv_lim:
            n_surv = surv_lim
        cert_cap = max_cands - surv_lim
        n_cert = Int32(counters[b.to(Int64) * Int64(3) + Int64(2)])
        if n_cert > cert_cap:
            n_cert = cert_cap
        n_total = n_cert + n_surv

        if (n_total > Int32(0)) & (bid * Int32(16) < n_total):
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            sub_in_warp = lane // Int32(8)
            sub_lane = lane & Int32(7)
            lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

            q_ptr = q_tilde.toint() + (b.to(Int64) * Int64(512) + (tid * Int32(4)).to(Int64)) * Int64(4)
            qa0, qa1, qa2, qa3 = ld_global_nc_v4_f32(q_ptr)
            st_shared_v4_f32(sh_q_addr + tid * Int32(16), qa0, qa1, qa2, qa3)
            cute.arch.sync_threads()

            half = sub_lane >> Int32(2)
            t_col = sub_lane & Int32(3)
            base_d = half * Int32(16) + t_col * Int32(4)

            cand_row = b.to(Int64) * max_cands.to(Int64)
            bt_row = req_id * table_stride
            cand_cnt_addr = counters.toint() + (b.to(Int64) * Int64(3) + Int64(1)) * Int64(4)
            msb_base_ptr = msb_u32.toint()
            lsb_base_ptr = lsb_u32.toint()

            step = ctas_per_req * Int32(16)
            w_base = bid * Int32(16) + warp * Int32(4)

            # 3-stage decoupled software pipeline across the surv_ids -> comp_bt -> bit-planes chase:
            # Stage 0 holds ready bit-planes for s0, Stage 1 holds resolved page for s1,
            # Stage 2 holds loaded group ID for s2.
            s0_init = w_base + sub_in_warp
            s1_init = s0_init + step
            s2_init = s1_init + step
            g0 = self._load_surv_gid(s0_init, n_total, n_cert, surv_lim, cand_row, surv_ids)
            g1 = self._load_surv_gid(s1_init, n_total, n_cert, surv_lim, cand_row, surv_ids)
            g2 = self._load_surv_gid(s2_init, n_total, n_cert, surv_lim, cand_row, surv_ids)
            p0 = self._load_page(s0_init, n_total, g0, table_stride, bt_row, comp_bt, rank)
            p1 = self._load_page(s1_init, n_total, g1, table_stride, bt_row, comp_bt, rank)
            sc0, mw0, lw0_0, lw1_0 = self._load_group_planes(
                s0_init, n_total, g0, p0, sub_lane, scale_s2, msb_base_ptr, lsb_base_ptr
            )

            while w_base < n_total:
                s0 = w_base + sub_in_warp
                s1 = s0 + step
                s2 = s1 + step
                s3 = s2 + step

                # Issue all three independent next-stage loads before compute so L2 latency
                # overlaps completely with the 4-tile dequant/dot loop and epilogue reduction.
                sc1, mw1, lw0_1, lw1_1 = self._load_group_planes(
                    s1, n_total, g1, p1, sub_lane, scale_s2, msb_base_ptr, lsb_base_ptr
                )
                p2 = self._load_page(s2, n_total, g2, table_stride, bt_row, comp_bt, rank)
                g3 = self._load_surv_gid(s3, n_total, n_cert, surv_lim, cand_row, surv_ids)

                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if (s0 < n_total) & (p0 >= Int32(0)):
                    for tile in cutlass.range_constexpr(4):
                        mb_b = (mw0 >> Uint32(tile * 8)) & Uint32(0xFF)
                        if cutlass.const_expr(self.lsb_bits == 4):
                            lw_use = lw0_0 if tile < 2 else lw1_0
                            l_sh = (tile & 1) * 16
                            c0 = (((mb_b >> Uint32(0)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 0)) & Uint32(0xF))
                            c1 = (((mb_b >> Uint32(2)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 4)) & Uint32(0xF))
                            c2 = (((mb_b >> Uint32(4)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 8)) & Uint32(0xF))
                            c3 = (((mb_b >> Uint32(6)) & Uint32(3)) << Uint32(4)) | ((lw_use >> Uint32(l_sh + 12)) & Uint32(0xF))
                        else:
                            lb_b = (lw0_0 >> Uint32(tile * 8)) & Uint32(0xFF)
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

                for sh in cutlass.range_constexpr(3):
                    off = 4 >> sh
                    d0 = d0 + cute.arch.shuffle_sync_bfly(d0, offset=off)
                    d1 = d1 + cute.arch.shuffle_sync_bfly(d1, offset=off)
                    d2 = d2 + cute.arch.shuffle_sync_bfly(d2, offset=off)
                    d3 = d3 + cute.arch.shuffle_sync_bfly(d3, offset=off)

                valid_w = (
                    Int32(1)
                    if ((s0 < n_total) & (sub_lane == Int32(0)) & (p0 >= Int32(0)))
                    else Int32(0)
                )
                m_w = ballot_sync_all(valid_w)
                if m_w != Uint32(0):
                    cnt_w = popc_u32(m_w)
                    base_w = Int32(0)
                    if lane == Int32(0):
                        base_w = atomic_add_global_i32(cand_cnt_addr, cnt_w)
                    base_w = cute.arch.shuffle_sync(base_w, Int32(0))
                    if valid_w != Int32(0):
                        s_tot = (
                            fmax_f32(d0 * sc0 + bi0, Float32(0.0))
                            + fmax_f32(d1 * sc0 + bi1, Float32(0.0))
                            + fmax_f32(d2 * sc0 + bi2, Float32(0.0))
                            + fmax_f32(d3 * sc0 + bi3, Float32(0.0))
                        ) * Float32(INV_SQRT_128)
                        slot = base_w + popc_u32(m_w & lane_mask)
                        if slot < max_cands:
                            cand_ids[cand_row + slot.to(Int64)] = g0
                            cand_scores[cand_row + slot.to(Int64)] = s_tot

                g0, p0, sc0, mw0, lw0_0, lw1_0 = g1, p1, sc1, mw1, lw0_1, lw1_1
                g1, p1 = g2, p2
                g2 = g3
                w_base = w_base + step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Kernel 4: IsoIndexTopK512ExpandKernel (Compact Radix Top-512 + Group-to-Token Expand)
# =============================================================================


class _IsoIndexTopK512Mixin:
    @cute.jit
    def _score_bits(self, raw_u32: Uint32) -> Uint32:
        return f32_to_raw_bits(fmax_f32(u32_as_f32(raw_u32), Float32(0.0))) & Uint32(0x7FFFFFFF)

    @cute.jit
    def _scan_hist1024(
        self,
        sh_hist_addr: Int32,
        sh_wsum,
        sh_state,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        prefix_val: Uint32,
        rem: Int32,
        shift: Uint32,
    ):
        chunk_idx = Int32(255) - tid
        c0_f, c1_f, c2_f, c3_f = ld_shared_v4_f32(sh_hist_addr + chunk_idx * Int32(16))
        c0 = f32_to_raw_bits(c0_f).to(Int32)
        c1 = f32_to_raw_bits(c1_f).to(Int32)
        c2 = f32_to_raw_bits(c2_f).to(Int32)
        c3 = f32_to_raw_bits(c3_f).to(Int32)
        s = c0 + c1 + c2 + c3
        wp = s
        for sh in cutlass.range_constexpr(5):
            d = Int32(1 << sh)
            src = lane - d if lane >= d else Int32(0)
            t = cute.arch.shuffle_sync(wp, src)
            if lane >= d:
                wp = wp + t
        if lane == Int32(31):
            sh_wsum[warp] = wp
        cute.arch.sync_threads()

        wb = Int32(0)
        for w in cutlass.range_constexpr(8):
            if Int32(w) < warp:
                wb = wb + Int32(sh_wsum[w])
        incl = wb + wp
        excl = incl - s
        if (excl < rem) & (incl >= rem):
            base_bin = chunk_idx * Int32(4)
            found = base_bin
            f_excl = excl + c3 + c2 + c1
            f_cnt = c0
            if (excl + c3) >= rem:
                found = base_bin + Int32(3)
                f_excl = excl
                f_cnt = c3
            elif (excl + c3 + c2) >= rem:
                found = base_bin + Int32(2)
                f_excl = excl + c3
                f_cnt = c2
            elif (excl + c3 + c2 + c1) >= rem:
                found = base_bin + Int32(1)
                f_excl = excl + c3 + c2
                f_cnt = c1
            rem_next = rem - f_excl
            sh_state[0] = (prefix_val | (found.to(Uint32) << shift)).to(Int32)
            sh_state[1] = rem_next
            sh_state[2] = Int32(1) if (rem_next == f_cnt) else Int32(0)
        cute.arch.sync_threads()

    @cute.jit
    def _scan_hist256_asc(
        self,
        sh_hist,
        sh_wsum,
        sh_state,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        prefix_val: Uint32,
        rem: Int32,
        shift: Uint32,
        low_mask: Uint32,
    ):
        c = Int32(sh_hist[Int32(BUDGET_GROUPS) + tid])
        wp = c
        for sh in cutlass.range_constexpr(5):
            d = Int32(1 << sh)
            src = lane - d if lane >= d else Int32(0)
            t = cute.arch.shuffle_sync(wp, src)
            if lane >= d:
                wp = wp + t
        if lane == Int32(31):
            sh_wsum[warp] = wp
        cute.arch.sync_threads()

        wb = Int32(0)
        for w in cutlass.range_constexpr(8):
            if Int32(w) < warp:
                wb = wb + Int32(sh_wsum[w])
        incl = wb + wp
        excl = incl - c
        if (excl < rem) & (incl >= rem):
            rem_next = rem - excl
            is_done = rem_next == c
            next_val = prefix_val | (tid.to(Uint32) << shift)
            if is_done:
                next_val = next_val | low_mask
            sh_state[5] = next_val.to(Int32)
            sh_state[6] = rem_next
            sh_state[7] = Int32(1) if is_done else Int32(0)
        cute.arch.sync_threads()

    @cute.jit
    def _compact_winner_cols(
        self,
        items: tuple,
        lane: Int32,
        lane_mask: Uint32,
        gt_cnt_addr: Int32,
        eq_cnt_addr: Int32,
        sh_hist,
    ):
        # Warp-uniform single-pass compaction of winning candidate indices into reused sh_hist:
        # sh_hist[0..511] stores strictly-greater indices, sh_hist[512..1023] stores tie indices.
        mg = tuple(ballot_sync_all(item[0]) for item in items)
        any_g = mg[0]
        for idx in cutlass.range_constexpr(1, len(items)):
            any_g = any_g | mg[idx]
        if any_g != Uint32(0):
            g_offs = []
            tot_g = Int32(0)
            for idx in cutlass.range_constexpr(len(items)):
                g_offs.append(tot_g)
                tot_g = tot_g + popc_u32(mg[idx])
            base_g = Int32(0)
            if lane == Int32(0):
                base_g = atomic_add_shared_i32(gt_cnt_addr, tot_g)
            base_g = cute.arch.shuffle_sync(base_g, Int32(0))
            for idx in cutlass.range_constexpr(len(items)):
                is_g, _, col_i = items[idx]
                if is_g != Int32(0):
                    slot = base_g + g_offs[idx] + popc_u32(mg[idx] & lane_mask)
                    if slot < Int32(BUDGET_GROUPS):
                        sh_hist[slot] = col_i

        me = tuple(ballot_sync_all(item[1]) for item in items)
        any_e = me[0]
        for idx in cutlass.range_constexpr(1, len(items)):
            any_e = any_e | me[idx]
        if any_e != Uint32(0):
            e_offs = []
            tot_e = Int32(0)
            for idx in cutlass.range_constexpr(len(items)):
                e_offs.append(tot_e)
                tot_e = tot_e + popc_u32(me[idx])
            base_e = Int32(0)
            if lane == Int32(0):
                base_e = atomic_add_shared_i32(eq_cnt_addr, tot_e)
            base_e = cute.arch.shuffle_sync(base_e, Int32(0))
            if base_e < Int32(BUDGET_GROUPS):
                for idx in cutlass.range_constexpr(len(items)):
                    _, is_e, col_i = items[idx]
                    if is_e != Int32(0):
                        slot = base_e + e_offs[idx] + popc_u32(me[idx] & lane_mask)
                        if slot < Int32(BUDGET_GROUPS):
                            sh_hist[Int32(BUDGET_GROUPS) + slot] = col_i

    @cute.jit
    def _radix_select_512(
        self,
        cand_ids,
        cand_scores,
        c_row: Int64,
        N: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        lane_mask: Uint32,
        sh_bits,
        sh_bits_addr: Int32,
        sh_hist,
        sh_hist_addr: Int32,
        sh_wsum,
        sh_state,
        sh_state_addr: Int32,
    ):
        use_smem = Int32(1) if N <= Int32(TOPK_SMEM_CAP) else Int32(0)
        cand_scores_row_ptr = cand_scores.toint() + c_row * Int64(4)
        aligned16 = (cand_scores_row_ptr & Int64(15)) == Int64(0)
        n_vec4 = (N & Int32(-4)) if aligned16 else Int32(0)
        n_smem_vec4 = N & Int32(-4)

        for k in cutlass.range_constexpr(4):
            sh_hist[tid + Int32(k * 256)] = Int32(0)
        if tid == Int32(0):
            sh_state[0] = Int32(0)
            sh_state[1] = Int32(BUDGET_GROUPS)
            sh_state[2] = Int32(0)
            sh_state[3] = Int32(0)  # gt_cnt
            sh_state[4] = Int32(0)  # eq_cnt
        cute.arch.sync_threads()

        # Pass 0: 10-bit radix on bits [30:21] (8-bit exponent + top 2 mantissa bits).
        i = tid * Int32(4)
        while i < n_vec4:
            r0, r1, r2, r3 = ld_global_v4_u32(cand_scores_row_ptr + i.to(Int64) * Int64(4))
            b0 = self._score_bits(r0)
            b1 = self._score_bits(r1)
            b2 = self._score_bits(r2)
            b3 = self._score_bits(r3)
            if use_smem != Int32(0):
                st_shared_v4_f32(
                    sh_bits_addr + i * Int32(4),
                    u32_as_f32(b0),
                    u32_as_f32(b1),
                    u32_as_f32(b2),
                    u32_as_f32(b3),
                )
            red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(21)) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
            red_add_shared_i32(sh_hist_addr + ((b1 >> Uint32(21)) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
            red_add_shared_i32(sh_hist_addr + ((b2 >> Uint32(21)) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
            red_add_shared_i32(sh_hist_addr + ((b3 >> Uint32(21)) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
            i = i + Int32(1024)
        i = n_vec4 + tid
        while i < N:
            sc = Float32(cand_scores[c_row + i.to(Int64)])
            bv = f32_to_raw_bits(fmax_f32(sc, Float32(0.0))) & Uint32(0x7FFFFFFF)
            if use_smem != Int32(0):
                sh_bits[i] = bv
            red_add_shared_i32(sh_hist_addr + ((bv >> Uint32(21)) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
            i = i + Int32(256)
        cute.arch.sync_threads()

        self._scan_hist1024(
            sh_hist_addr, sh_wsum, sh_state, tid, warp, lane,
            Uint32(0), Int32(BUDGET_GROUPS), Uint32(21),
        )

        # Passes 1 & 2: 10-bit radix on [20:11] and [10:1] (skipped on exact boundary / unique hit).
        for p_step in cutlass.range_constexpr(2):
            shift_py = 11 if p_step == 0 else 1
            pmask_py = 0xFFE00000 if p_step == 0 else 0xFFFFF800
            if Int32(sh_state[2]) == Int32(0):
                prefix_mask = Uint32(pmask_py)
                prefix_val = Uint32(sh_state[0])
                rem = Int32(sh_state[1])
                shift_u = Uint32(shift_py)
                for k in cutlass.range_constexpr(4):
                    sh_hist[tid + Int32(k * 256)] = Int32(0)
                cute.arch.sync_threads()

                if use_smem != Int32(0):
                    j = tid * Int32(4)
                    while j < n_smem_vec4:
                        f0, f1, f2, f3 = ld_shared_v4_f32(sh_bits_addr + j * Int32(4))
                        b0 = f32_to_raw_bits(f0)
                        b1 = f32_to_raw_bits(f1)
                        b2 = f32_to_raw_bits(f2)
                        b3 = f32_to_raw_bits(f3)
                        if (b0 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b0 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b1 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b1 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b2 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b2 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b3 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b3 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        j = j + Int32(1024)
                    j = n_smem_vec4 + tid
                    while j < N:
                        bv = Uint32(sh_bits[j])
                        if (bv & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((bv >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        j = j + Int32(256)
                else:
                    j = tid * Int32(4)
                    while j < n_vec4:
                        r0, r1, r2, r3 = ld_global_v4_u32(cand_scores_row_ptr + j.to(Int64) * Int64(4))
                        b0 = self._score_bits(r0)
                        b1 = self._score_bits(r1)
                        b2 = self._score_bits(r2)
                        b3 = self._score_bits(r3)
                        if (b0 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b0 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b1 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b1 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b2 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b2 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        if (b3 & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((b3 >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        j = j + Int32(1024)
                    j = n_vec4 + tid
                    while j < N:
                        sc = Float32(cand_scores[c_row + j.to(Int64)])
                        bv = f32_to_raw_bits(fmax_f32(sc, Float32(0.0))) & Uint32(0x7FFFFFFF)
                        if (bv & prefix_mask) == prefix_val:
                            red_add_shared_i32(sh_hist_addr + ((bv >> shift_u) & Uint32(0x3FF)).to(Int32) * Int32(4), Int32(1))
                        j = j + Int32(256)
                cute.arch.sync_threads()

                self._scan_hist1024(
                    sh_hist_addr, sh_wsum, sh_state, tid, warp, lane,
                    prefix_val, rem, shift_u,
                )

        # Final 1-bit check on bit 0 (only when 1-ULP neighbors straddle rank 512).
        if Int32(sh_state[2]) == Int32(0):
            prefix_mask = Uint32(0xFFFFFFFE)
            prefix_val = Uint32(sh_state[0])
            rem = Int32(sh_state[1])
            my_odd = Int32(0)
            if use_smem != Int32(0):
                j = tid
                while j < N:
                    bv = Uint32(sh_bits[j])
                    if ((bv & prefix_mask) == prefix_val) & ((bv & Uint32(1)) != Uint32(0)):
                        my_odd = my_odd + Int32(1)
                    j = j + Int32(256)
            else:
                j = tid
                while j < N:
                    sc = Float32(cand_scores[c_row + j.to(Int64)])
                    bv = f32_to_raw_bits(fmax_f32(sc, Float32(0.0))) & Uint32(0x7FFFFFFF)
                    if ((bv & prefix_mask) == prefix_val) & ((bv & Uint32(1)) != Uint32(0)):
                        my_odd = my_odd + Int32(1)
                    j = j + Int32(256)
            for sh in cutlass.range_constexpr(5):
                my_odd = my_odd + cute.arch.shuffle_sync_bfly(my_odd, offset=16 >> sh)
            if lane == Int32(0):
                sh_wsum[warp] = my_odd
            cute.arch.sync_threads()
            if tid == Int32(0):
                tot_odd = Int32(0)
                for w in cutlass.range_constexpr(8):
                    tot_odd = tot_odd + Int32(sh_wsum[w])
                if tot_odd >= rem:
                    sh_state[0] = (prefix_val | Uint32(1)).to(Int32)
            cute.arch.sync_threads()

        thresh_bits = Uint32(sh_state[0])
        gt_cnt_addr = sh_state_addr + Int32(12)
        eq_cnt_addr = sh_state_addr + Int32(16)

        # Single warp-convergent vectorized pass compacting winning indices into sh_hist
        # (zero global cand_ids loads during scan; eliminates separate count pass).
        n_v4_cur = n_smem_vec4 if (use_smem != Int32(0)) else n_vec4
        base_j = Int32(0)
        while base_j < n_v4_cur:
            j = base_j + tid * Int32(4)
            gt0, gt1, gt2, gt3 = Int32(0), Int32(0), Int32(0), Int32(0)
            eq0, eq1, eq2, eq3 = Int32(0), Int32(0), Int32(0), Int32(0)
            if j < n_v4_cur:
                b0, b1, b2, b3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if use_smem != Int32(0):
                    f0, f1, f2, f3 = ld_shared_v4_f32(sh_bits_addr + j * Int32(4))
                    b0 = f32_to_raw_bits(f0)
                    b1 = f32_to_raw_bits(f1)
                    b2 = f32_to_raw_bits(f2)
                    b3 = f32_to_raw_bits(f3)
                else:
                    r0, r1, r2, r3 = ld_global_v4_u32(cand_scores_row_ptr + j.to(Int64) * Int64(4))
                    b0 = self._score_bits(r0)
                    b1 = self._score_bits(r1)
                    b2 = self._score_bits(r2)
                    b3 = self._score_bits(r3)
                gt0 = Int32(1) if b0 > thresh_bits else Int32(0)
                eq0 = Int32(1) if b0 == thresh_bits else Int32(0)
                gt1 = Int32(1) if b1 > thresh_bits else Int32(0)
                eq1 = Int32(1) if b1 == thresh_bits else Int32(0)
                gt2 = Int32(1) if b2 > thresh_bits else Int32(0)
                eq2 = Int32(1) if b2 == thresh_bits else Int32(0)
                gt3 = Int32(1) if b3 > thresh_bits else Int32(0)
                eq3 = Int32(1) if b3 == thresh_bits else Int32(0)
            self._compact_winner_cols(
                (
                    (gt0, eq0, j),
                    (gt1, eq1, j + Int32(1)),
                    (gt2, eq2, j + Int32(2)),
                    (gt3, eq3, j + Int32(3)),
                ),
                lane,
                lane_mask,
                gt_cnt_addr,
                eq_cnt_addr,
                sh_hist,
            )
            base_j = base_j + Int32(1024)

        tail_rem = N - n_v4_cur
        tail_off = Int32(0)
        while tail_off < tail_rem:
            j = n_v4_cur + tail_off + tid
            gt_t, eq_t = Int32(0), Int32(0)
            if j < N:
                bv = (
                    Uint32(sh_bits[j])
                    if (use_smem != Int32(0))
                    else (f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + j.to(Int64)]), Float32(0.0))) & Uint32(0x7FFFFFFF))
                )
                gt_t = Int32(1) if bv > thresh_bits else Int32(0)
                eq_t = Int32(1) if bv == thresh_bits else Int32(0)
            self._compact_winner_cols(
                ((gt_t, eq_t, j),),
                lane,
                lane_mask,
                gt_cnt_addr,
                eq_cnt_addr,
                sh_hist,
            )
            tail_off = tail_off + Int32(256)

        cute.arch.sync_threads()

        total_gt = Int32(sh_state[3])
        if total_gt > Int32(BUDGET_GROUPS):
            total_gt = Int32(BUDGET_GROUPS)
        total_eq = Int32(sh_state[4])
        need_eq = Int32(BUDGET_GROUPS) - total_gt

        # Deterministic cutoff tie-breaking: when more candidates tie at thresh_bits than
        # remaining budget slots, select the need_eq smallest logical group IDs via an
        # exact 4-pass 8-bit ascending radix select in sh_hist[512..767] (zero extra SMEM,
        # preserving sh_hist[0..total_gt-1] untouched and zero overhead on non-tie rows).
        if (need_eq > Int32(0)) & (total_eq > need_eq):
            sh_tie_hist_addr = sh_hist_addr + Int32(BUDGET_GROUPS * 4)
            if tid == Int32(0):
                sh_state[5] = Int32(0)
                sh_state[6] = need_eq
                sh_state[7] = Int32(0)
            cute.arch.sync_threads()

            for p_step in cutlass.range_constexpr(4):
                shift_py = 24 - 8 * p_step
                pmask_py = (0xFFFFFFFF << (shift_py + 8)) & 0xFFFFFFFF if p_step > 0 else 0
                low_mask_py = (1 << shift_py) - 1
                if Int32(sh_state[7]) == Int32(0):
                    prefix_mask = Uint32(pmask_py)
                    prefix_val = Int32(sh_state[5]).to(Uint32)
                    rem_g = Int32(sh_state[6])
                    shift_u = Uint32(shift_py)
                    sh_hist[Int32(BUDGET_GROUPS) + tid] = Int32(0)
                    cute.arch.sync_threads()

                    j = tid
                    while j < N:
                        bv = (
                            Uint32(sh_bits[j])
                            if (use_smem != Int32(0))
                            else (f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + j.to(Int64)]), Float32(0.0))) & Uint32(0x7FFFFFFF))
                        )
                        if bv == thresh_bits:
                            gk = Int32(cand_ids[c_row + j.to(Int64)]).to(Uint32) ^ Uint32(0x80000000)
                            if (gk & prefix_mask) == prefix_val:
                                bin_idx = ((gk >> shift_u) & Uint32(0xFF)).to(Int32)
                                red_add_shared_i32(sh_tie_hist_addr + bin_idx * Int32(4), Int32(1))
                        j = j + Int32(256)
                    cute.arch.sync_threads()

                    self._scan_hist256_asc(
                        sh_hist,
                        sh_wsum,
                        sh_state,
                        tid,
                        warp,
                        lane,
                        prefix_val,
                        rem_g,
                        shift_u,
                        Uint32(low_mask_py),
                    )

            gid_thresh = Int32(sh_state[5]).to(Uint32)
            if tid == Int32(0):
                sh_state[4] = Int32(0)
            cute.arch.sync_threads()

            # Compact strictly-smaller tie group IDs first, then fill any remaining slots
            # with gid_key == gid_thresh (handles both distinct and duplicate cand_ids).
            j_base = Int32(0)
            while j_base < N:
                j = j_base + tid
                is_lt = Int32(0)
                if j < N:
                    bv = (
                        Uint32(sh_bits[j])
                        if (use_smem != Int32(0))
                        else (f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + j.to(Int64)]), Float32(0.0))) & Uint32(0x7FFFFFFF))
                    )
                    if bv == thresh_bits:
                        gk = Int32(cand_ids[c_row + j.to(Int64)]).to(Uint32) ^ Uint32(0x80000000)
                        if gk < gid_thresh:
                            is_lt = Int32(1)
                m_lt = ballot_sync_all(is_lt)
                if m_lt != Uint32(0):
                    tot_lt = popc_u32(m_lt)
                    base_lt = Int32(0)
                    if lane == Int32(0):
                        base_lt = atomic_add_shared_i32(eq_cnt_addr, tot_lt)
                    base_lt = cute.arch.shuffle_sync(base_lt, Int32(0))
                    if is_lt != Int32(0):
                        slot = base_lt + popc_u32(m_lt & lane_mask)
                        if slot < need_eq:
                            sh_hist[Int32(BUDGET_GROUPS) + slot] = j
                j_base = j_base + Int32(256)
            cute.arch.sync_threads()

            if Int32(sh_state[4]) < need_eq:
                j_base = Int32(0)
                while j_base < N:
                    j = j_base + tid
                    is_eqg = Int32(0)
                    if j < N:
                        bv = (
                            Uint32(sh_bits[j])
                            if (use_smem != Int32(0))
                            else (f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + j.to(Int64)]), Float32(0.0))) & Uint32(0x7FFFFFFF))
                        )
                        if bv == thresh_bits:
                            gk = Int32(cand_ids[c_row + j.to(Int64)]).to(Uint32) ^ Uint32(0x80000000)
                            if gk == gid_thresh:
                                is_eqg = Int32(1)
                    m_eqg = ballot_sync_all(is_eqg)
                    if m_eqg != Uint32(0):
                        tot_eqg = popc_u32(m_eqg)
                        base_eqg = Int32(0)
                        if lane == Int32(0):
                            base_eqg = atomic_add_shared_i32(eq_cnt_addr, tot_eqg)
                        base_eqg = cute.arch.shuffle_sync(base_eqg, Int32(0))
                        if is_eqg != Int32(0):
                            slot = base_eqg + popc_u32(m_eqg & lane_mask)
                            if slot < need_eq:
                                sh_hist[Int32(BUDGET_GROUPS) + slot] = j
                    j_base = j_base + Int32(256)
                cute.arch.sync_threads()

        return use_smem, total_gt


class IsoIndexTopK512ExpandKernel(_IsoIndexTopK512Mixin):
    def __init__(self, use_pdl: bool = False, page_shard_world: int = 1):
        assert page_shard_world in (1, 2, 4)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        max_cands: Int32,
        write_selected: Int32,
        write_scores: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, max_cands, write_selected, write_scores).launch(
            grid=(B, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.jit
    def _expand_short(
        self,
        tid,
        count,
        cand_ids,
        cand_scores,
        c_row,
        o_grp_row,
        sel_row,
        write_selected,
        write_scores,
        out_group_ids,
        out_group_scores,
        selected_positions,
        from_cands: cutlass.Constexpr[bool],
    ):
        for part in cutlass.range_constexpr(2):
            pos = tid + Int32(part * 256)
            gid = (
                (Int32(cand_ids[c_row + pos.to(Int64)]) if pos < count else Int32(-1))
                if cutlass.const_expr(from_cands)
                else (pos if pos < count else Int32(-1))
            )
            out_group_ids[o_grp_row + pos.to(Int64)] = gid
            if write_scores != Int32(0):
                sc_val = Float32(0.0)
                if cutlass.const_expr(from_cands):
                    if pos < count:
                        sc_val = fmax_f32(
                            Float32(cand_scores[c_row + pos.to(Int64)]), Float32(0.0)
                        )
                out_group_scores[o_grp_row + pos.to(Int64)] = sc_val
            if write_selected != Int32(0):
                base_t = pos * Int32(GROUP_SIZE)
                for r in cutlass.range_constexpr(4):
                    selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (
                        (gid * Int32(GROUP_SIZE) + Int32(r)) if gid >= Int32(0) else Int32(-1)
                    )

    @cute.kernel
    def kernel(self, ptrs: tuple, max_cands: Int32, write_selected: Int32, write_scores: Int32):
        if cutlass.const_expr(self.page_shard_world > 1):
            (
                cand_ids,
                cand_scores,
                counters,
                request_ids,
                query_positions,
                sequence_lengths,
                out_group_ids,
                out_group_scores,
                selected_positions,
                shard_rank,
            ) = ptrs
        else:
            (
                cand_ids,
                cand_scores,
                counters,
                request_ids,
                query_positions,
                sequence_lengths,
                out_group_ids,
                out_group_scores,
                selected_positions,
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
        if eff_toks < Int32(0):
            eff_toks = Int32(0)
        G_b_raw = eff_toks // Int32(GROUP_SIZE)
        if cutlass.const_expr(self.page_shard_world > 1):
            rank = Int64(shard_rank[Int64(0)]).to(Int32)
            G_b_raw = _strided_local_groups(G_b_raw, rank, self.page_shard_world)
        G_b = G_b_raw if G_b_raw <= max_cands else max_cands

        o_grp_row = b.to(Int64) * Int64(BUDGET_GROUPS)
        sel_row = b.to(Int64) * Int64(SELECTION_WIDTH)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if (write_selected != Int32(0)) & (tid < Int32(3)):
            t_tok = G_b_raw * Int32(GROUP_SIZE) + tid
            selected_positions[sel_row + Int64(BUDGET_GROUPS * GROUP_SIZE) + tid.to(Int64)] = (
                t_tok if t_tok < eff_toks else Int32(-1)
            )

        if (G_b <= Int32(BUDGET_GROUPS)) & (write_scores == Int32(0)):
            self._expand_short(
                tid,
                G_b,
                cand_ids,
                cand_scores,
                Int64(0),
                o_grp_row,
                sel_row,
                write_selected,
                write_scores,
                out_group_ids,
                out_group_scores,
                selected_positions,
                False,
            )
        elif G_b == Int32(0):
            self._expand_short(
                tid,
                Int32(0),
                cand_ids,
                cand_scores,
                Int64(0),
                o_grp_row,
                sel_row,
                write_selected,
                write_scores,
                out_group_ids,
                out_group_scores,
                selected_positions,
                False,
            )
        else:
            N = Int32(counters[b.to(Int64) * Int64(3) + Int64(1)])
            if N > max_cands:
                N = max_cands
            c_row = b.to(Int64) * max_cands.to(Int64)

            if N <= Int32(BUDGET_GROUPS):
                self._expand_short(
                    tid,
                    N,
                    cand_ids,
                    cand_scores,
                    c_row,
                    o_grp_row,
                    sel_row,
                    write_selected,
                    write_scores,
                    out_group_ids,
                    out_group_scores,
                    selected_positions,
                    True,
                )
            else:
                alloc = cutlass.memory.SmemAllocator()
                sh_bits = alloc.allocate_tensor(Uint32, cute.make_layout((TOPK_SMEM_CAP,)), byte_alignment=16)
                sh_hist = alloc.allocate_tensor(Int32, cute.make_layout((1024,)), byte_alignment=16)
                sh_bits_addr = smem_ptr_to_u32(sh_bits.iterator)
                sh_hist_addr = smem_ptr_to_u32(sh_hist.iterator)
                sh_wsum = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_state = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_state_addr = smem_ptr_to_u32(sh_state.iterator)

                use_smem, total_gt = self._radix_select_512(
                    cand_ids,
                    cand_scores,
                    c_row,
                    N,
                    tid,
                    warp,
                    lane,
                    lane_mask,
                    sh_bits,
                    sh_bits_addr,
                    sh_hist,
                    sh_hist_addr,
                    sh_wsum,
                    sh_state,
                    sh_state_addr,
                )

                # Parallel 512-way gather of winning cand_ids (2 waves of 256 threads) +
                # coalesced outputs + SMEM-transposed contiguous selected_positions expansion.
                p0 = tid
                p1 = tid + Int32(256)
                col0 = (
                    Int32(sh_hist[p0])
                    if p0 < total_gt
                    else Int32(sh_hist[Int32(BUDGET_GROUPS) + (p0 - total_gt)])
                )
                col1 = (
                    Int32(sh_hist[p1])
                    if p1 < total_gt
                    else Int32(sh_hist[Int32(BUDGET_GROUPS) + (p1 - total_gt)])
                )
                gid0 = Int32(cand_ids[c_row + col0.to(Int64)])
                gid1 = Int32(cand_ids[c_row + col1.to(Int64)])

                sc0 = Float32(0.0)
                sc1 = Float32(0.0)
                if write_scores != Int32(0):
                    if use_smem != Int32(0):
                        sc0 = u32_as_f32(Uint32(sh_bits[col0]))
                        sc1 = u32_as_f32(Uint32(sh_bits[col1]))
                    else:
                        sc0 = fmax_f32(Float32(cand_scores[c_row + col0.to(Int64)]), Float32(0.0))
                        sc1 = fmax_f32(Float32(cand_scores[c_row + col1.to(Int64)]), Float32(0.0))

                out_group_ids[o_grp_row + p0.to(Int64)] = gid0
                out_group_ids[o_grp_row + p1.to(Int64)] = gid1
                if write_scores != Int32(0):
                    out_group_scores[o_grp_row + p0.to(Int64)] = sc0
                    out_group_scores[o_grp_row + p1.to(Int64)] = sc1
                if write_selected != Int32(0):
                    if (write_scores != Int32(0)) & (use_smem != Int32(0)):
                        cute.arch.sync_threads()
                    b0_t = gid0 * Int32(GROUP_SIZE)
                    b1_t = gid1 * Int32(GROUP_SIZE)
                    st_shared_v4_f32(
                        sh_bits_addr + p0 * Int32(16),
                        u32_as_f32((b0_t + Int32(0)).to(Uint32)),
                        u32_as_f32((b0_t + Int32(1)).to(Uint32)),
                        u32_as_f32((b0_t + Int32(2)).to(Uint32)),
                        u32_as_f32((b0_t + Int32(3)).to(Uint32)),
                    )
                    st_shared_v4_f32(
                        sh_bits_addr + p1 * Int32(16),
                        u32_as_f32((b1_t + Int32(0)).to(Uint32)),
                        u32_as_f32((b1_t + Int32(1)).to(Uint32)),
                        u32_as_f32((b1_t + Int32(2)).to(Uint32)),
                        u32_as_f32((b1_t + Int32(3)).to(Uint32)),
                    )
                    cute.arch.sync_threads()
                    for k in cutlass.range_constexpr(8):
                        idx_s = tid + Int32(k * 256)
                        selected_positions[sel_row + idx_s.to(Int64)] = Uint32(sh_bits[idx_s]).to(Int32)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class IsoIndexTopK512PackKernel(_IsoIndexTopK512Mixin):
    """Fused Radix Top-512 + rank-invariant global-group remap + descending bitonic pack.

    Emits ``packed_out[b, 0:512] = orderable_score_i32`` and
    ``packed_out[b, 512:1024] = global_group_id_i32`` sorted by
    ``(score desc, global_group_id asc)`` directly into the AllGather send buffer,
    reading ``shard_rank`` from device memory so compiled binaries stay rank-invariant.
    """

    def __init__(self, use_pdl: bool = False, page_shard_world: int = 1):
        assert page_shard_world in (1, 2, 4)
        self.use_pdl = bool(use_pdl)
        self.page_shard_world = int(page_shard_world)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        max_cands: Int32,
        page_groups: Int32,
        world_size: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, max_cands, page_groups, world_size).launch(
            grid=(B, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.jit
    def _pair_gt(self, a_hi: Int32, a_lo: Int32, b_hi: Int32, b_lo: Int32) -> Int32:
        return Int32(1) if ((a_hi > b_hi) | ((a_hi == b_hi) & (a_lo > b_lo))) else Int32(0)

    @cute.jit
    def _shfl_cas(self, hi: Int32, lo: Int32, offset: cutlass.Constexpr[int], keep_max: Int32):
        p_hi = cute.arch.shuffle_sync_bfly(hi, offset=offset)
        p_lo = cute.arch.shuffle_sync_bfly(lo, offset=offset)
        gt = self._pair_gt(hi, lo, p_hi, p_lo)
        take_partner = (gt == Int32(0)) if (keep_max != Int32(0)) else (gt != Int32(0))
        return (p_hi if take_partner else hi), (p_lo if take_partner else lo)

    @cute.jit
    def _reg_cas_pair(self, a_hi: Int32, a_lo: Int32, b_hi: Int32, b_lo: Int32, asc: Int32):
        a_gt_b = self._pair_gt(a_hi, a_lo, b_hi, b_lo)
        swap = (a_gt_b != Int32(0)) if (asc != Int32(0)) else (a_gt_b == Int32(0))
        return (
            (b_hi if swap else a_hi),
            (b_lo if swap else a_lo),
            (a_hi if swap else b_hi),
            (a_lo if swap else b_lo),
        )

    @cute.jit
    def _encode_key(
        self,
        local_gid: Int32,
        score_bits: Uint32,
        rank: Int32,
        page_groups: Int32,
        round_groups: Int32,
    ):
        hi = Uint32(0x80000000).to(Int32)
        lo = Int32(0)
        if local_gid >= Int32(0):
            global_id = (
                (local_gid // page_groups) * round_groups
                + rank * page_groups
                + (local_gid % page_groups)
            )
            hi = score_bits.to(Int32)
            lo = Int32(0x7FFFFFFF) - global_id
        return hi, lo

    @cute.jit
    def _sort_and_store_packed_512(
        self,
        a_hi: Int32,
        a_lo: Int32,
        b_hi: Int32,
        b_lo: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        sh_bits,
        packed_out,
        pack_row: Int64,
    ):
        idx_a = warp * Int32(64) + lane
        idx_b = idx_a + Int32(32)

        # Intra-warp stages k = 2, 4, 8, 16 (zero SMEM, zero sync_threads).
        for log_k in cutlass.range_constexpr(1, 5):
            k_val = 1 << log_k
            asc = Int32(1) if (lane & Int32(k_val)) != Int32(0) else Int32(0)
            for s_j in cutlass.range_constexpr(log_k):
                j_val = 1 << (log_k - 1 - s_j)
                is_hi = Int32(1) if (lane & Int32(j_val)) != Int32(0) else Int32(0)
                keep_max = Int32(1) if is_hi == asc else Int32(0)
                a_hi, a_lo = self._shfl_cas(a_hi, a_lo, j_val, keep_max)
                b_hi, b_lo = self._shfl_cas(b_hi, b_lo, j_val, keep_max)

        # Intra-warp stage k = 32: a-half is descending (asc=0), b-half is ascending (asc=1).
        for s_j in cutlass.range_constexpr(5):
            j_val = 16 >> s_j
            is_hi = Int32(1) if (lane & Int32(j_val)) != Int32(0) else Int32(0)
            a_hi, a_lo = self._shfl_cas(a_hi, a_lo, j_val, Int32(1) - is_hi)
            b_hi, b_lo = self._shfl_cas(b_hi, b_lo, j_val, is_hi)

        # Intra-warp stage k = 64: j = 32 in registers, j = 16..1 via warp shuffles.
        asc64 = warp & Int32(1)
        a_hi, a_lo, b_hi, b_lo = self._reg_cas_pair(a_hi, a_lo, b_hi, b_lo, asc64)
        for s_j in cutlass.range_constexpr(5):
            j_val = 16 >> s_j
            is_hi = Int32(1) if (lane & Int32(j_val)) != Int32(0) else Int32(0)
            keep_max = Int32(1) if is_hi == asc64 else Int32(0)
            a_hi, a_lo = self._shfl_cas(a_hi, a_lo, j_val, keep_max)
            b_hi, b_lo = self._shfl_cas(b_hi, b_lo, j_val, keep_max)

        # Cross-warp stages k = 128, 256, 512 using bank-conflict-free SMEM for j >= 64
        # and pure register/shuffle completion for j = 32..1.
        for log_k in cutlass.range_constexpr(7, 10):
            k_val = 1 << log_k
            sh_bits[idx_a] = a_hi.to(Uint32)
            sh_bits[Int32(512) + idx_a] = a_lo.to(Uint32)
            sh_bits[idx_b] = b_hi.to(Uint32)
            sh_bits[Int32(512) + idx_b] = b_lo.to(Uint32)
            cute.arch.sync_threads()

            for s_j in cutlass.range_constexpr(log_k - 6):
                j_val = 1 << (log_k - 1 - s_j)
                j_mask = j_val - 1
                i0 = ((tid & Int32(~j_mask)) << Int32(1)) | (tid & Int32(j_mask))
                i1 = i0 + Int32(j_val)
                if cutlass.const_expr(k_val == 512):
                    asc_p = Int32(0)
                else:
                    asc_p = Int32(1) if (i0 & Int32(k_val)) != Int32(0) else Int32(0)
                h0 = Uint32(sh_bits[i0]).to(Int32)
                l0 = Uint32(sh_bits[Int32(512) + i0]).to(Int32)
                h1 = Uint32(sh_bits[i1]).to(Int32)
                l1 = Uint32(sh_bits[Int32(512) + i1]).to(Int32)
                nh0, nl0, nh1, nl1 = self._reg_cas_pair(h0, l0, h1, l1, asc_p)
                sh_bits[i0] = nh0.to(Uint32)
                sh_bits[Int32(512) + i0] = nl0.to(Uint32)
                sh_bits[i1] = nh1.to(Uint32)
                sh_bits[Int32(512) + i1] = nl1.to(Uint32)
                cute.arch.sync_threads()

            a_hi = Uint32(sh_bits[idx_a]).to(Int32)
            a_lo = Uint32(sh_bits[Int32(512) + idx_a]).to(Int32)
            b_hi = Uint32(sh_bits[idx_b]).to(Int32)
            b_lo = Uint32(sh_bits[Int32(512) + idx_b]).to(Int32)

            if cutlass.const_expr(k_val == 512):
                asc_w = Int32(0)
            elif cutlass.const_expr(k_val == 128):
                asc_w = (warp >> Int32(1)) & Int32(1)
            else:
                asc_w = (warp >> Int32(2)) & Int32(1)
            a_hi, a_lo, b_hi, b_lo = self._reg_cas_pair(a_hi, a_lo, b_hi, b_lo, asc_w)
            for s_j in cutlass.range_constexpr(5):
                j_s = 16 >> s_j
                is_hi = Int32(1) if (lane & Int32(j_s)) != Int32(0) else Int32(0)
                keep_max = Int32(1) if is_hi == asc_w else Int32(0)
                a_hi, a_lo = self._shfl_cas(a_hi, a_lo, j_s, keep_max)
                b_hi, b_lo = self._shfl_cas(b_hi, b_lo, j_s, keep_max)

        packed_out[pack_row + idx_a.to(Int64)] = a_hi
        packed_out[pack_row + idx_b.to(Int64)] = b_hi
        packed_out[pack_row + Int64(BUDGET_GROUPS) + idx_a.to(Int64)] = (
            (Int32(0x7FFFFFFF) - a_lo) if a_hi >= Int32(0) else Int32(-1)
        )
        packed_out[pack_row + Int64(BUDGET_GROUPS) + idx_b.to(Int64)] = (
            (Int32(0x7FFFFFFF) - b_lo) if b_hi >= Int32(0) else Int32(-1)
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, max_cands: Int32, page_groups: Int32, world_size: Int32):
        (
            cand_ids,
            cand_scores,
            counters,
            request_ids,
            query_positions,
            sequence_lengths,
            shard_rank,
            packed_out,
        ) = ptrs

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)
        idx_a = warp * Int32(64) + lane
        idx_b = idx_a + Int32(32)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = (q_cnt if q_cnt < s_len else s_len).to(Int32)
        if eff_toks < Int32(0):
            eff_toks = Int32(0)
        rank = Int64(shard_rank[Int64(0)]).to(Int32)
        G_b_raw = eff_toks // Int32(GROUP_SIZE)
        if cutlass.const_expr(self.page_shard_world > 1):
            G_b_raw = _strided_local_groups(G_b_raw, rank, self.page_shard_world)
        G_b = G_b_raw if G_b_raw <= max_cands else max_cands

        pack_row = b.to(Int64) * Int64(BUDGET_GROUPS * 2)
        min_i32 = Uint32(0x80000000).to(Int32)
        round_groups = page_groups * world_size

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if G_b == Int32(0):
            packed_out[pack_row + idx_a.to(Int64)] = min_i32
            packed_out[pack_row + idx_b.to(Int64)] = min_i32
            packed_out[pack_row + Int64(BUDGET_GROUPS) + idx_a.to(Int64)] = Int32(-1)
            packed_out[pack_row + Int64(BUDGET_GROUPS) + idx_b.to(Int64)] = Int32(-1)
        else:
            alloc = cutlass.memory.SmemAllocator()
            sh_bits = alloc.allocate_tensor(Uint32, cute.make_layout((TOPK_SMEM_CAP,)), byte_alignment=16)
            sh_hist = alloc.allocate_tensor(Int32, cute.make_layout((1024,)), byte_alignment=16)
            sh_bits_addr = smem_ptr_to_u32(sh_bits.iterator)
            sh_hist_addr = smem_ptr_to_u32(sh_hist.iterator)
            sh_wsum = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
            sh_state = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
            sh_state_addr = smem_ptr_to_u32(sh_state.iterator)

            N = Int32(counters[b.to(Int64) * Int64(3) + Int64(1)])
            if N > max_cands:
                N = max_cands
            c_row = b.to(Int64) * max_cands.to(Int64)

            gid_a = Int32(-1)
            gid_b = Int32(-1)
            sc_a_bits = Uint32(0)
            sc_b_bits = Uint32(0)

            if N <= Int32(BUDGET_GROUPS):
                if idx_a < N:
                    gid_a = Int32(cand_ids[c_row + idx_a.to(Int64)])
                    sc_a_bits = (
                        f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + idx_a.to(Int64)]), Float32(0.0)))
                        & Uint32(0x7FFFFFFF)
                    )
                if idx_b < N:
                    gid_b = Int32(cand_ids[c_row + idx_b.to(Int64)])
                    sc_b_bits = (
                        f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + idx_b.to(Int64)]), Float32(0.0)))
                        & Uint32(0x7FFFFFFF)
                    )
            else:
                use_smem, total_gt = self._radix_select_512(
                    cand_ids,
                    cand_scores,
                    c_row,
                    N,
                    tid,
                    warp,
                    lane,
                    lane_mask,
                    sh_bits,
                    sh_bits_addr,
                    sh_hist,
                    sh_hist_addr,
                    sh_wsum,
                    sh_state,
                    sh_state_addr,
                )
                col_a = (
                    Int32(sh_hist[idx_a])
                    if idx_a < total_gt
                    else Int32(sh_hist[Int32(BUDGET_GROUPS) + (idx_a - total_gt)])
                )
                col_b = (
                    Int32(sh_hist[idx_b])
                    if idx_b < total_gt
                    else Int32(sh_hist[Int32(BUDGET_GROUPS) + (idx_b - total_gt)])
                )
                gid_a = Int32(cand_ids[c_row + col_a.to(Int64)])
                gid_b = Int32(cand_ids[c_row + col_b.to(Int64)])
                if use_smem != Int32(0):
                    sc_a_bits = Uint32(sh_bits[col_a])
                    sc_b_bits = Uint32(sh_bits[col_b])
                    cute.arch.sync_threads()
                else:
                    sc_a_bits = (
                        f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + col_a.to(Int64)]), Float32(0.0)))
                        & Uint32(0x7FFFFFFF)
                    )
                    sc_b_bits = (
                        f32_to_raw_bits(fmax_f32(Float32(cand_scores[c_row + col_b.to(Int64)]), Float32(0.0)))
                        & Uint32(0x7FFFFFFF)
                    )

            a_hi, a_lo = self._encode_key(gid_a, sc_a_bits, rank, page_groups, round_groups)
            b_hi, b_lo = self._encode_key(gid_b, sc_b_bits, rank, page_groups, round_groups)
            self._sort_and_store_packed_512(
                a_hi,
                a_lo,
                b_hi,
                b_lo,
                tid,
                warp,
                lane,
                sh_bits,
                packed_out,
                pack_row,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# b12x Compiler Integration, Device Geometry, and Zero-Copy Runtime Views
# =============================================================================

_CACHE_LOCK = threading.RLock()
_COMPILED_CACHE: dict[tuple, object] = {}
register_program_cache(_COMPILED_CACHE, lock=_CACHE_LOCK)


def clear_caches() -> None:
    """Clear process-local compiled kernel cache (live prepared plans keep their own references)."""
    with _CACHE_LOCK:
        _COMPILED_CACHE.clear()


def _active_sms(device_idx: int) -> int:
    return max(1, int(get_active_sm_count(torch.device("cuda", int(device_idx)))))


def _l2_lu_scratch_budget_entries(device_idx: int) -> int:
    """Target ~75% of the device's L2 cache for lu_scratch (4 B/entry)."""
    l2_bytes = int(get_l2_cache_size(torch.device("cuda", int(device_idx))))
    return max(1, int(l2_bytes * 0.75) // 4)


def compute_prefill_q_blk(
    rows: int,
    eff_G: int,
    max_q_fit: int,
    device_idx: int,
) -> int:
    """Choose a wave-aligned, L2-resident query slice width for prefill selection."""
    sm_cnt = _active_sms(device_idx)
    # Static 1M-context plans declare eff_G = 262,144 even when runtime prompts are 8K-256K
    # and Pass1Quad/Filter only touch lu_scratch[0..G_b). Bound the L2 sizing heuristic to
    # 256K active groups (65,536) so static plans preserve full-wave q_blk on SM120.
    l2_eff_G = min(max(1, int(eff_G)), 65536)
    l2_q_cap = max(1, _l2_lu_scratch_budget_entries(device_idx) // l2_eff_G)
    q_cap = min(int(rows), int(max_q_fit), l2_q_cap)
    # Pass1Quad processes 4 queries per quad: 4*sm_cnt rows (= sm_cnt quads) launches full
    # integer waves of CTAs per SM (2*sm_cnt for k=1, k*sm_cnt for k>=2), whereas odd
    # multiples of 2*sm_cnt >= 3 would launch (k/2)*sm_cnt half-waves.
    wave_q = max(4, ((2 * sm_cnt) // 4) * 4)
    quad_wave_q = max(4, 4 * sm_cnt)
    if q_cap >= rows:
        return int(rows)
    if q_cap >= quad_wave_q:
        return (q_cap // quad_wave_q) * quad_wave_q
    if q_cap >= wave_q:
        return (q_cap // wave_q) * wave_q
    return max(1, (q_cap // 4) * 4) if q_cap >= 4 else max(1, q_cap)


def _ptr(t: torch.Tensor, dt):
    return make_ptr(dt, t.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=max(1, dt.width // 8))


def _fake_ptr(dt):
    return make_ptr(dt, 16, cutlass.AddressSpace.gmem, assumed_align=max(1, dt.width // 8))


def _compile_cached(
    device_idx: int,
    kernel_id: str,
    version: int,
    spec_key: tuple,
    kernel_factory,
    args_factory,
):
    cache_key = (int(device_idx), kernel_id, int(version), spec_key)
    with _CACHE_LOCK:
        compiled = _COMPILED_CACHE.get(cache_key)
    if compiled is not None and (
        planning()
        or not isinstance(compiled, DeferredCuTeKernel)
        or compiled._resolved is not None
    ):
        if not planning() and isinstance(compiled, DeferredCuTeKernel):
            compiled = compiled._resolved
            with _CACHE_LOCK:
                _COMPILED_CACHE[cache_key] = compiled
        for program in program_keys(compiled):
            record_program(program, compiled)
        return compiled
    kernel = kernel_factory()
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    with torch.cuda.device(int(device_idx)):
        st = current_cuda_stream()
        compiled = b12x_compile(
            kernel,
            *args_factory(st),
            compile_spec=KernelCompileSpec.from_key(
                f"attention.isoindex.{kernel_id}",
                int(version),
                spec_key,
            ),
        )
    with _CACHE_LOCK:
        _COMPILED_CACHE[cache_key] = compiled
    return compiled


def _get_pack_kernel(device_idx: int, lsb_bits: int):
    d_f32, d_bf16, d_f16, d_i32, d_u8 = (
        _fake_ptr(Float32),
        _fake_ptr(BFloat16),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Uint8),
    )
    return _compile_cached(
        device_idx,
        "pack",
        3,
        (int(lsb_bits),),
        lambda: IsoIndexPackKernel(lsb_bits=int(lsb_bits)),
        lambda st: (
            (d_bf16, d_i32, d_f32, d_f32, d_f32, d_f32, d_f32, d_u8, d_u8, d_f16),
            Int32(1),
            st,
        ),
    )


def _get_prep_kernel(device_idx: int, apply_norm_rope: bool, *, use_pdl: bool = False):
    d_f32, d_bf16, d_i32, d_i64, d_u8 = (
        _fake_ptr(Float32),
        _fake_ptr(BFloat16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint8),
    )
    return _compile_cached(
        device_idx,
        "prep",
        5,
        (bool(apply_norm_rope), bool(use_pdl)),
        lambda: IsoIndexPrepKernel(apply_norm_rope=bool(apply_norm_rope), use_pdl=bool(use_pdl)),
        lambda st: (
            (
                d_bf16,
                d_i64,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_f32,
                d_i32,
                d_i32,
                d_i32,
            ),
            Int32(1),
            Int64(1),
            Int64(1),
            Int64(H_IDX * D_IDX),
            Float32(1e-6),
            st,
        ),
    )


def _get_commit_prep_kernel(
    device_idx: int, lsb_bits: int, apply_norm_rope: bool, *, use_pdl: bool = False
):
    d_f32, d_bf16, d_f16, d_i32, d_i64, d_u8 = (
        _fake_ptr(Float32),
        _fake_ptr(BFloat16),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint8),
    )
    return _compile_cached(
        device_idx,
        "commit_prep",
        6,
        (int(lsb_bits), bool(apply_norm_rope), bool(use_pdl)),
        lambda: IsoIndexCommitAndPrepKernel(
            lsb_bits=int(lsb_bits), apply_norm_rope=bool(apply_norm_rope), use_pdl=bool(use_pdl)
        ),
        lambda st: (
            (
                d_bf16,
                d_i64,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_f32,
                d_i32,
                d_i32,
                d_i32,
            ),
            (
                d_bf16,
                d_i64,
                d_i64,
                d_i64,
                d_bf16,
                d_i64,
                d_i64,
                d_i64,
                d_u8,
                d_i32,
                d_i32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_u8,
                d_f16,
            ),
            Int32(1),
            Int64(4),
            Int64(2),
            Int64(1),
            Int64(1),
            Int64(H_IDX * D_IDX),
            Int64(D_IDX),
            Float32(1e-6),
            st,
        ),
    )


def _get_multi_commit_prep_kernel(
    device_idx: int, lsb_bits: int, apply_norm_rope: bool, *, use_pdl: bool = False
):
    d_f32, d_bf16, d_f16, d_i32, d_i64, d_u8 = (
        _fake_ptr(Float32),
        _fake_ptr(BFloat16),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint8),
    )
    return _compile_cached(
        device_idx,
        "multi_commit_prep",
        2,
        (int(lsb_bits), bool(apply_norm_rope), bool(use_pdl)),
        lambda: IsoIndexMultiCommitAndPrepKernel(
            lsb_bits=int(lsb_bits), apply_norm_rope=bool(apply_norm_rope), use_pdl=bool(use_pdl)
        ),
        lambda st: (
            (
                d_bf16,
                d_i64,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_f32,
                d_i32,
                d_i32,
                d_i32,
            ),
            (
                d_bf16,
                d_i64,
                d_i64,
                d_i32,
                d_i64,
                d_bf16,
                d_i64,
                d_i64,
                d_i64,
                d_u8,
                d_i32,
                d_i32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_u8,
                d_f16,
            ),
            Int32(1),
            Int32(1),
            Int64(4),
            Int64(2),
            Int64(1),
            Int64(1),
            Int64(H_IDX * D_IDX),
            Int64(D_IDX),
            Float32(1e-6),
            st,
        ),
    )


def _get_pass1_kernel(
    device_idx: int, *, use_pdl: bool = False, page_shard_world: int = 1
):
    d_f32, d_f16, d_i32, d_i64, d_u32 = (
        _fake_ptr(Float32),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint32),
    )
    rank_tail = (d_i64,) if int(page_shard_world) > 1 else ()
    return _compile_cached(
        device_idx,
        "pass1",
        9,
        (bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexPass1Kernel(
            use_pdl=bool(use_pdl), page_shard_world=int(page_shard_world)
        ),
        lambda st: (
            (d_u32, d_f32, d_u32, d_f16, d_i32, d_i64, d_i64, d_i32, d_u32, d_i32, d_i32, *rank_tail),
            Int32(1),
            Int64(64),
            Int64(2),
            Int32(1),
            Float32(1.0),
            st,
        ),
    )


def _get_pass1_quad_kernel(
    device_idx: int, *, use_pdl: bool = False, page_shard_world: int = 1
):
    d_f32, d_f16, d_i32, d_i64, d_u32 = (
        _fake_ptr(Float32),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint32),
    )
    rank_tail = (d_i64,) if int(page_shard_world) > 1 else ()
    return _compile_cached(
        device_idx,
        "pass1_quad",
        12,
        (bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexPass1QuadKernel(
            use_pdl=bool(use_pdl), page_shard_world=int(page_shard_world)
        ),
        lambda st: (
            (d_u32, d_f32, d_u32, d_f16, d_i32, d_i64, d_i64, d_i32, d_u32, d_i32, d_i32, *rank_tail),
            Int32(4),
            Int64(64),
            Int64(2),
            Int32(1),
            Float32(1.0),
            st,
        ),
    )


def _get_hist_thresh_kernel(device_idx: int):
    d_f32, d_i32 = _fake_ptr(Float32), _fake_ptr(Int32)
    return _compile_cached(
        device_idx,
        "hist_thresh",
        1,
        (),
        IsoIndexHistThreshKernel,
        lambda st: ((d_i32, d_i32, d_f32), Int32(1), st),
    )


def _get_filter_kernel(
    device_idx: int,
    *,
    vec4: bool,
    refine_certain: bool = False,
    use_pdl: bool = False,
    page_shard_world: int = 1,
):
    d_f32, d_i32, d_i64, d_u32 = (
        _fake_ptr(Float32),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint32),
    )
    rank_tail = (d_i64,) if int(page_shard_world) > 1 else ()
    return _compile_cached(
        device_idx,
        "filter",
        9,
        (bool(vec4), bool(refine_certain), bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexFilterKernel(
            vec4=bool(vec4),
            refine_certain=bool(refine_certain),
            use_pdl=bool(use_pdl),
            page_shard_world=int(page_shard_world),
        ),
        lambda st: (
            (d_u32, d_i32, d_i32, d_f32, d_i64, d_i64, d_i32, d_i32, d_i32, d_f32, d_i32, *rank_tail),
            Int32(1),
            Int64(64),
            Int32(64),
            Int32(64),
            Int32(1),
            st,
        ),
    )


def _get_refine_kernel(
    device_idx: int,
    lsb_bits: int,
    *,
    cache_nc: bool,
    use_pdl: bool = False,
    page_shard_world: int = 1,
):
    d_f32, d_f16, d_i32, d_i64, d_u32 = (
        _fake_ptr(Float32),
        _fake_ptr(Float16),
        _fake_ptr(Int32),
        _fake_ptr(Int64),
        _fake_ptr(Uint32),
    )
    rank_tail = (d_i64,) if int(page_shard_world) > 1 else ()
    return _compile_cached(
        device_idx,
        "refine",
        7,
        (int(lsb_bits), bool(cache_nc), bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexBalancedRefineKernel(
            lsb_bits=int(lsb_bits),
            cache_nc=bool(cache_nc),
            use_pdl=bool(use_pdl),
            page_shard_world=int(page_shard_world),
        ),
        lambda st: (
            (d_i32, d_i32, d_f32, d_f32, d_f32, d_u32, d_u32, d_f16, d_i32, d_i64, d_i32, d_f32, *rank_tail),
            Int32(1),
            Int64(2),
            Int32(64),
            Int32(64),
            Int32(1),
            st,
        ),
    )


def _get_topk_expand_kernel(
    device_idx: int, *, use_pdl: bool = False, page_shard_world: int = 1
):
    d_f32, d_i32, d_i64 = _fake_ptr(Float32), _fake_ptr(Int32), _fake_ptr(Int64)
    rank_tail = (d_i64,) if int(page_shard_world) > 1 else ()
    return _compile_cached(
        device_idx,
        "topk_expand",
        11,
        (bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexTopK512ExpandKernel(
            use_pdl=bool(use_pdl), page_shard_world=int(page_shard_world)
        ),
        lambda st: (
            (d_i32, d_f32, d_i32, d_i64, d_i64, d_i32, d_i32, d_f32, d_i32, *rank_tail),
            Int32(1),
            Int32(64),
            Int32(1),
            Int32(0),
            st,
        ),
    )


def _get_topk_pack_kernel(
    device_idx: int, *, use_pdl: bool = False, page_shard_world: int = 1
):
    d_f32, d_i32, d_i64 = _fake_ptr(Float32), _fake_ptr(Int32), _fake_ptr(Int64)
    return _compile_cached(
        device_idx,
        "topk_pack",
        4,
        (bool(use_pdl), int(page_shard_world)),
        lambda: IsoIndexTopK512PackKernel(
            use_pdl=bool(use_pdl), page_shard_world=int(page_shard_world)
        ),
        lambda st: (
            (d_i32, d_f32, d_i32, d_i64, d_i64, d_i32, d_i64, d_i32),
            Int32(1),
            Int32(64),
            Int32(PAGE_SIZE_GROUPS),
            Int32(2),
            st,
        ),
    )


def compile_cutedsl_kernels(
    device_idx: int,
    *,
    lsb_bits: int,
    position_axes: int,
    single_token_per_request: bool,
    include_prefill: bool = True,
    include_multi_commit_prep: bool = False,
    include_topk_pack: bool = False,
    use_pdl: bool = False,
    page_shard_world: int = 1,
) -> dict[str, object]:
    """Compile or plan every reachable CuTeDSL kernel required by one IsoIndex plan."""
    apply_norm_rope = int(position_axes) == 1
    pdl = bool(use_pdl) and int(get_sm_version(device_idx)) >= 120
    psw = int(page_shard_world)
    programs: dict[str, object] = {
        "pack": _get_pack_kernel(device_idx, lsb_bits),
        "prep": _get_prep_kernel(device_idx, apply_norm_rope, use_pdl=pdl),
        "pass1": _get_pass1_kernel(device_idx, use_pdl=pdl, page_shard_world=psw),
        "filter_vec4": _get_filter_kernel(
            device_idx, vec4=True, refine_certain=False, use_pdl=pdl, page_shard_world=psw
        ),
        "filter_vec4_scores": _get_filter_kernel(
            device_idx, vec4=True, refine_certain=True, use_pdl=pdl, page_shard_world=psw
        ),
        "refine_cs": _get_refine_kernel(
            device_idx, lsb_bits, cache_nc=False, use_pdl=pdl, page_shard_world=psw
        ),
        "topk_expand": _get_topk_expand_kernel(
            device_idx, use_pdl=pdl, page_shard_world=psw
        ),
    }
    if include_topk_pack:
        programs["topk_pack"] = _get_topk_pack_kernel(
            device_idx, use_pdl=pdl, page_shard_world=psw
        )
    if include_prefill:
        programs["pass1_quad"] = _get_pass1_quad_kernel(
            device_idx, use_pdl=pdl, page_shard_world=psw
        )
        programs["refine_nc"] = _get_refine_kernel(
            device_idx, lsb_bits, cache_nc=True, use_pdl=pdl, page_shard_world=psw
        )
    if apply_norm_rope and single_token_per_request:
        programs["commit_prep"] = _get_commit_prep_kernel(device_idx, lsb_bits, True, use_pdl=pdl)
    if apply_norm_rope and include_multi_commit_prep:
        programs["multi_commit_prep"] = _get_multi_commit_prep_kernel(
            device_idx, lsb_bits, True, use_pdl=pdl
        )
    return programs


@dataclass(frozen=True)
class IsoIndexPoolView:
    """Zero-copy view of caller-owned paged bit-plane tensors."""

    num_pages: int
    lsb_bits: int
    device: torch.device
    msb_u8: torch.Tensor
    msb_u32: torch.Tensor
    lsb_u8: torch.Tensor
    lsb_u32: torch.Tensor
    scale_s2: torch.Tensor


@dataclass(frozen=True)
class IsoIndexWorkspaceView:
    """Zero-copy view of IsoIndex scratch buffers carved out of b12x scratch memory."""

    max_batch: int
    max_groups: int
    lsb_bits: int
    max_batch_groups: int
    device: torch.device
    q_tilde: torch.Tensor
    q_fp8: torch.Tensor
    q_fp8_u32: torch.Tensor
    q_meta: torch.Tensor
    hist_L: torch.Tensor
    hist_U: torch.Tensor
    lu_scratch: torch.Tensor
    thresh: torch.Tensor
    surv_ids: torch.Tensor
    cand_ids: torch.Tensor
    cand_scores: torch.Tensor
    counters: torch.Tensor
    out_group_ids: torch.Tensor
    selected_positions: torch.Tensor | None
    lut: torch.Tensor
    sub_thresh: torch.Tensor
    max_cands_per_row: int | None = None
    out_group_scores: torch.Tensor | None = None


def _validate_strided_q(index_query: torch.Tensor) -> int:
    if (
        index_query.ndim != 3
        or int(index_query.shape[1]) != H_IDX
        or int(index_query.shape[2]) != D_IDX
        or int(index_query.stride(1)) != D_IDX
        or int(index_query.stride(2)) != 1
        or int(index_query.stride(0)) < H_IDX * D_IDX
    ):
        raise ValueError(
            "index_query must have shape [rows, 4, 128] with dense head rows"
        )
    return int(index_query.stride(0))


def _validate_strided_k(raw_index_key: torch.Tensor) -> int:
    if (
        raw_index_key.ndim != 2
        or int(raw_index_key.shape[1]) != D_IDX
        or int(raw_index_key.stride(1)) != 1
        or int(raw_index_key.stride(0)) < D_IDX
    ):
        raise ValueError(
            "raw_index_key must have shape [rows, 128] with unit inner stride"
        )
    return int(raw_index_key.stride(0))


def _device_index(device: torch.device) -> int:
    return int(device.index) if device.index is not None else int(torch.cuda.current_device())


def pack_groups_cutedsl(
    *,
    pool: IsoIndexPoolView,
    ws: IsoIndexWorkspaceView,
    gauge: IsoIndexGauge,
    k_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    programs: Mapping[str, object] | None = None,
) -> None:
    """Pack pre-compressed [n_groups, 128] BF16 keys into ``pool``."""
    n_groups = int(slot_mapping.shape[0])
    if n_groups == 0:
        return
    if int(k_in.shape[0]) < n_groups:
        raise ValueError(
            f"k_in rows ({k_in.shape[0]}) < slot_mapping entries ({n_groups})"
        )
    dev_idx = _device_index(pool.device)
    k_pack = (
        programs["pack"]
        if programs is not None
        else _get_pack_kernel(dev_idx, pool.lsb_bits)
    )
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_pack(
            (
                _ptr(k_in, BFloat16),
                _ptr(slot_mapping, Int32),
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
            st,
        )


def _selector_capacity(
    ws: IsoIndexWorkspaceView, rows: int, *, write_scores: bool
) -> tuple[int, int, int, int]:
    """Compute ``(max_G, max_cands, surv_lim, max_q_fit)`` for a Stage-1 selector."""
    max_G = int(ws.max_groups)
    max_cands = (
        min(max_G, int(ws.max_cands_per_row))
        if ws.max_cands_per_row is not None
        else max_G
    )
    # When return_scores=True and per-row candidate arrays are capped below max_G,
    # reserve the top BUDGET_GROUPS slots of surv_ids exclusively for Certain groups
    # (L > tau_hi, strictly < 512) so a wide survivor flood (e.g. tau_lo == 0) never
    # drops high-score Certain groups before Refine.
    surv_lim = (
        max_cands - BUDGET_GROUPS
        if (write_scores and max_cands < max_G and max_cands >= 2 * BUDGET_GROUPS)
        else max_cands
    )
    max_q_fit = min(
        rows,
        ws.max_batch,
        65535,
        ws.max_batch_groups // max_G,
        int(ws.surv_ids.numel()) // max_cands,
        int(ws.cand_ids.numel()) // max_cands,
        int(ws.cand_scores.numel()) // max_cands,
    )
    if max_q_fit <= 0:
        raise ValueError(
            f"Workspace capacity max_batch_groups={ws.max_batch_groups} too small for max_groups={max_G}"
        )
    return max_G, max_cands, surv_lim, max_q_fit


def _run_selector_loop(
    *,
    prefill: bool,
    pool: IsoIndexPoolView,
    ws: IsoIndexWorkspaceView,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor | None,
    q_row_stride: int,
    max_G: int,
    max_cands: int,
    surv_lim: int,
    q_blk: int,
    selected_positions: torch.Tensor | None,
    outg_tensor: torch.Tensor,
    outs_tensor: torch.Tensor | None,
    write_scores: bool,
    advance_outg: bool,
    z_param: float,
    apply_norm_rope: bool,
    q_norm_w: torch.Tensor | None,
    rope_cos: torch.Tensor | None,
    rope_sin: torch.Tensor | None,
    rms_eps: float,
    programs: Mapping[str, object] | None,
    raw_index_key: torch.Tensor | None = None,
    rk_row_stride: int = D_IDX,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    raw_interval_start_positions: torch.Tensor | None = None,
    is_prefilling: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    commit_comp_block_table: torch.Tensor | None = None,
    commit_request_ids: torch.Tensor | None = None,
    commit_query_positions: torch.Tensor | None = None,
    commit_sequence_lengths: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_batch: int | None = None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    page_shard_world: int = 1,
) -> None:
    rows = int(index_query.shape[0])
    write_sel = selected_positions is not None
    pack_sharded = packed_out is not None
    psw = int(page_shard_world)
    if pack_sharded:
        assert shard_rank is not None and shard_page_groups > 0 and shard_world_size >= 1
    if psw > 1:
        assert shard_rank is not None and psw in (2, 4)
    has_commit = raw_index_key is not None
    has_multi_commit = has_commit and (query_start_loc is not None)
    if has_multi_commit and rows > q_blk:
        raise ValueError(
            f"multi-token fused commit requires single-slice q_blk >= rows ({q_blk} < {rows})"
        )
    dev_idx = _device_index(pool.device)
    pdl_fallback = (rows <= 128) and (int(get_sm_version(dev_idx)) >= 120)
    if programs is not None:
        k_p1 = programs["pass1_quad" if prefill else "pass1"]
        k_flt = programs["filter_vec4_scores" if (write_scores or pack_sharded) else "filter_vec4"]
        k_ref = programs["refine_nc" if prefill else "refine_cs"]
        k_tk = programs["topk_pack"] if pack_sharded else programs["topk_expand"]
    else:
        k_p1 = (
            _get_pass1_quad_kernel(dev_idx, use_pdl=pdl_fallback, page_shard_world=psw)
            if prefill
            else _get_pass1_kernel(dev_idx, use_pdl=pdl_fallback, page_shard_world=psw)
        )
        k_flt = _get_filter_kernel(
            dev_idx,
            vec4=True,
            refine_certain=(write_scores or pack_sharded),
            use_pdl=pdl_fallback,
            page_shard_world=psw,
        )
        k_ref = _get_refine_kernel(
            dev_idx, pool.lsb_bits, cache_nc=prefill, use_pdl=pdl_fallback, page_shard_world=psw
        )
        k_tk = (
            _get_topk_pack_kernel(dev_idx, use_pdl=pdl_fallback, page_shard_world=psw)
            if pack_sharded
            else _get_topk_expand_kernel(dev_idx, use_pdl=pdl_fallback, page_shard_world=psw)
        )

    sm_cnt = _active_sms(dev_idx)
    table_stride = int(comp_block_table.shape[1])
    rope_cos_rows = int(rope_cos.shape[0]) if rope_cos is not None else 0

    p_qw = _ptr(q_norm_w, Float32) if q_norm_w is not None else _fake_ptr(Float32)
    p_rc = _ptr(rope_cos, Float32) if rope_cos is not None else _fake_ptr(Float32)
    p_rs = _ptr(rope_sin, Float32) if rope_sin is not None else _fake_ptr(Float32)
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

    iq_base = index_query.data_ptr()
    qp_base = query_positions.data_ptr()
    rq_base = request_ids.data_ptr()
    sel_base = selected_positions.data_ptr() if write_sel else 0
    outg_base = outg_tensor.data_ptr()
    outs_base = outs_tensor.data_ptr() if write_scores and outs_tensor is not None else 0
    packed_base = packed_out.data_ptr() if pack_sharded else 0
    p_rank = _ptr(shard_rank, Int64) if (pack_sharded or psw > 1) else _fake_ptr(Int64)
    if rope_positions is not None:
        rp_base = rope_positions.data_ptr()
        rp_row_stride = int(rope_positions.stride(0))
    else:
        rp_base = qp_base
        rp_row_stride = 1

    if has_commit:
        assert (
            raw_state_slot_ids is not None
            and raw_k_ring is not None
            and raw_logical_positions is not None
            and raw_rope_positions is not None
            and raw_interval_start_positions is not None
            and is_prefilling is not None
            and k_norm_w is not None
        )
        if has_multi_commit:
            assert query_start_loc is not None and max_batch is not None
            k_cp_prep = (
                programs["multi_commit_prep"]
                if programs is not None
                else _get_multi_commit_prep_kernel(
                    dev_idx, pool.lsb_bits, apply_norm_rope, use_pdl=pdl_fallback
                )
            )
            p_qsl = _ptr(query_start_loc, Int32)
        else:
            k_cp_prep = (
                programs["commit_prep"]
                if programs is not None
                else _get_commit_prep_kernel(
                    dev_idx, pool.lsb_bits, apply_norm_rope, use_pdl=pdl_fallback
                )
            )
            p_qsl = _fake_ptr(Int32)
        rk_base = raw_index_key.data_ptr()
        ring_cap = int(raw_k_ring.shape[1])
        commit_bt = (
            commit_comp_block_table
            if commit_comp_block_table is not None
            else comp_block_table
        )
        commit_table_stride = int(commit_bt.shape[1])
        commit_rq_base = (
            commit_request_ids if commit_request_ids is not None else request_ids
        ).data_ptr()
        commit_qp_base = (
            commit_query_positions
            if commit_query_positions is not None
            else query_positions
        ).data_ptr()
        p_commit_seql = (
            _ptr(commit_sequence_lengths, Int32)
            if commit_sequence_lengths is not None
            else p_seql
        )
        p_commit_bt = (
            _ptr(commit_bt, Int32)
            if commit_comp_block_table is not None
            else p_bt
        )
        cp_static_ptrs = (
            _ptr(raw_state_slot_ids, Int64),
            _ptr(raw_k_ring, BFloat16),
            _ptr(raw_logical_positions, Int64),
            _ptr(raw_rope_positions, Int64),
            _ptr(raw_interval_start_positions, Int64),
            _ptr(is_prefilling, Uint8),
            p_commit_seql,
            p_commit_bt,
            _ptr(k_norm_w, Float32),
            _ptr(gauge.gk_rope, Float32),
            _ptr(gauge.GK_nope, Float32),
            _ptr(ws.sub_thresh, Float32),
            _ptr(pool.msb_u8, Uint8),
            _ptr(pool.lsb_u8, Uint8),
            p_s2,
        )
    else:
        k_prep = (
            programs["prep"]
            if programs is not None
            else _get_prep_kernel(dev_idx, apply_norm_rope, use_pdl=pdl_fallback)
        )

    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        for qs in range(0, rows, q_blk):
            nb = min(q_blk, rows - qs)
            p_iq = make_ptr(
                BFloat16,
                iq_base + qs * q_row_stride * 2,
                cutlass.AddressSpace.gmem,
                assumed_align=2,
            )
            p_qp = make_ptr(Int64, qp_base + qs * 8, cutlass.AddressSpace.gmem, assumed_align=8)
            p_rp = make_ptr(
                Int64,
                rp_base + qs * rp_row_stride * 8,
                cutlass.AddressSpace.gmem,
                assumed_align=8,
            )
            p_rq = make_ptr(Int64, rq_base + qs * 8, cutlass.AddressSpace.gmem, assumed_align=8)
            p_sel = (
                make_ptr(
                    Int32,
                    sel_base + qs * SELECTION_WIDTH * 4,
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                if write_sel
                else _fake_ptr(Int32)
            )
            p_outg = make_ptr(
                Int32,
                outg_base + (qs * BUDGET_GROUPS * 4 if advance_outg else 0),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            p_outs = (
                make_ptr(
                    Float32,
                    outs_base + qs * BUDGET_GROUPS * 4,
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                if write_scores
                else _fake_ptr(Float32)
            )

            ctas_flt = min((max_G + 1023) // 1024, max(1, (6 * sm_cnt) // nb))
            if prefill:
                n_quads = (nb + 3) // 4
                ctas_p1 = min((max_G + 127) // 128, max(1, (2 * sm_cnt) // n_quads))
                ref_mult = 48 if nb > 128 else 8
                ctas_ref = min((max_cands + 15) // 16, max(1, (ref_mult * sm_cnt) // nb))
            else:
                ctas_p1 = min((max_G + 127) // 128, max(1, (3 * sm_cnt) // nb))
                ctas_ref = min((max_cands + 15) // 16, max(1, (8 * sm_cnt) // nb))

            prep_ptrs = (
                p_iq,
                p_rp,
                p_qw,
                p_rc,
                p_rs,
                p_mu,
                p_gqr,
                p_gqn,
                p_rad,
                p_qtilde,
                p_qfp8_u8,
                p_qmeta,
                p_hL,
                p_hU,
                p_cnt,
            )
            if has_commit:
                p_rk = make_ptr(
                    BFloat16,
                    rk_base + qs * rk_row_stride * 2,
                    cutlass.AddressSpace.gmem,
                    assumed_align=2,
                )
                p_commit_rq = (
                    make_ptr(
                        Int64,
                        commit_rq_base + qs * 8,
                        cutlass.AddressSpace.gmem,
                        assumed_align=8,
                    )
                    if commit_request_ids is not None
                    else p_rq
                )
                p_commit_qp = (
                    make_ptr(
                        Int64,
                        commit_qp_base + qs * 8,
                        cutlass.AddressSpace.gmem,
                        assumed_align=8,
                    )
                    if commit_query_positions is not None
                    else p_qp
                )
                if has_multi_commit:
                    assert max_batch is not None
                    k_cp_prep(
                        prep_ptrs,
                        (p_rk, p_commit_rq, p_commit_qp, p_qsl, *cp_static_ptrs),
                        Int32(nb),
                        Int32(max_batch),
                        Int64(ring_cap),
                        Int64(commit_table_stride),
                        Int64(rp_row_stride),
                        Int64(rope_cos_rows),
                        Int64(q_row_stride),
                        Int64(rk_row_stride),
                        Float32(rms_eps),
                        st,
                    )
                else:
                    k_cp_prep(
                        prep_ptrs,
                        (p_rk, p_commit_rq, p_commit_qp, *cp_static_ptrs),
                        Int32(nb),
                        Int64(ring_cap),
                        Int64(commit_table_stride),
                        Int64(rp_row_stride),
                        Int64(rope_cos_rows),
                        Int64(q_row_stride),
                        Int64(rk_row_stride),
                        Float32(rms_eps),
                        st,
                    )
            else:
                k_prep(
                    prep_ptrs,
                    Int32(nb),
                    Int64(rp_row_stride),
                    Int64(rope_cos_rows),
                    Int64(q_row_stride),
                    Float32(rms_eps),
                    st,
                )
            rank_tail = (p_rank,) if psw > 1 else ()
            k_p1(
                (p_qfp8_u32, p_qmeta, p_msb, p_s2, p_bt, p_rq, p_qp, p_seql, p_lu, p_hL, p_hU, *rank_tail),
                Int32(nb),
                Int64(max_G),
                Int64(table_stride),
                Int32(ctas_p1),
                Float32(z_param),
                st,
            )
            k_flt(
                (p_lu, p_hL, p_hU, p_thr, p_rq, p_qp, p_seql, p_surv, p_cids, p_csc, p_cnt, *rank_tail),
                Int32(nb),
                Int64(max_G),
                Int32(max_cands),
                Int32(surv_lim),
                Int32(ctas_flt),
                st,
            )
            k_ref(
                (p_surv, p_cnt, p_qtilde, p_qmeta, p_lut, p_msb, p_lsb, p_s2, p_bt, p_rq, p_cids, p_csc, *rank_tail),
                Int32(nb),
                Int64(table_stride),
                Int32(max_cands),
                Int32(surv_lim),
                Int32(ctas_ref),
                st,
            )
            if pack_sharded:
                p_pack = make_ptr(
                    Int32,
                    packed_base + qs * BUDGET_GROUPS * 2 * 4,
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                k_tk(
                    (p_cids, p_csc, p_cnt, p_rq, p_qp, p_seql, p_rank, p_pack),
                    Int32(nb),
                    Int32(max_cands),
                    Int32(shard_page_groups),
                    Int32(shard_world_size),
                    st,
                )
            else:
                k_tk(
                    (p_cids, p_csc, p_cnt, p_rq, p_qp, p_seql, p_outg, p_outs, p_sel, *rank_tail),
                    Int32(nb),
                    Int32(max_cands),
                    Int32(1 if write_sel else 0),
                    Int32(1 if write_scores else 0),
                    st,
                )


def select_positions_cutedsl(
    *,
    pool: IsoIndexPoolView,
    ws: IsoIndexWorkspaceView,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor | None = None,
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    raw_interval_start_positions: torch.Tensor | None = None,
    is_prefilling: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    commit_comp_block_table: torch.Tensor | None = None,
    commit_request_ids: torch.Tensor | None = None,
    commit_query_positions: torch.Tensor | None = None,
    commit_sequence_lengths: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_batch: int | None = None,
    z_param: float = 1.0,
    apply_norm_rope: bool = True,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    out_group_ids_out: torch.Tensor | None = None,
    out_group_scores_out: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    page_shard_world: int = 1,
    programs: Mapping[str, object] | None = None,
) -> torch.Tensor:
    """Run IsoIndex Stage 1 ([optional CommitAndPack || Prep] -> Pass1 -> HistThresh -> Filter -> Refine -> TopK512Expand)."""
    B = int(index_query.shape[0])
    pack_sharded = packed_out is not None
    write_sel = (ws.selected_positions is not None) and (not pack_sharded)
    write_scores = bool(return_scores) or pack_sharded
    outg_tensor = out_group_ids_out if out_group_ids_out is not None else ws.out_group_ids
    outs_tensor = out_group_scores_out if out_group_scores_out is not None else ws.out_group_scores
    if B <= 0:
        return ws.selected_positions[:0] if write_sel else outg_tensor[:0]
    if B > ws.max_batch:
        raise ValueError(
            f"query batch ({B}) exceeds workspace max_batch ({ws.max_batch})"
        )
    max_G, max_cands, surv_lim, max_q_fit = _selector_capacity(
        ws, B, write_scores=write_scores
    )
    if write_sel and int(ws.selected_positions.shape[0]) < B:
        raise ValueError(
            f"selected_positions capacity ({ws.selected_positions.shape[0]}) < query rows ({B})"
        )
    if (not pack_sharded) and int(outg_tensor.shape[0]) < B:
        raise ValueError(
            f"out_group_ids capacity ({outg_tensor.shape[0]}) < query rows ({B})"
        )
    if (not pack_sharded) and write_scores and (outs_tensor is None or int(outs_tensor.shape[0]) < B):
        raise ValueError(
            f"out_group_scores capacity ({0 if outs_tensor is None else outs_tensor.shape[0]}) < query rows ({B})"
        )
    q_row_stride = _validate_strided_q(index_query)
    rk_row_stride = _validate_strided_k(raw_index_key) if raw_index_key is not None else D_IDX
    _run_selector_loop(
        prefill=False,
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        request_ids=request_ids,
        rope_positions=rope_positions,
        q_row_stride=q_row_stride,
        max_G=max_G,
        max_cands=max_cands,
        surv_lim=surv_lim,
        q_blk=max_q_fit,
        selected_positions=ws.selected_positions if write_sel else None,
        outg_tensor=outg_tensor,
        outs_tensor=outs_tensor,
        write_scores=write_scores,
        advance_outg=True,
        z_param=z_param,
        apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
        programs=programs,
        raw_index_key=raw_index_key,
        rk_row_stride=rk_row_stride,
        raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        is_prefilling=is_prefilling,
        k_norm_w=k_norm_w,
        commit_comp_block_table=commit_comp_block_table,
        commit_request_ids=commit_request_ids,
        commit_query_positions=commit_query_positions,
        commit_sequence_lengths=commit_sequence_lengths,
        query_start_loc=query_start_loc,
        max_batch=max_batch,
        packed_out=packed_out,
        shard_rank=shard_rank,
        shard_page_groups=shard_page_groups,
        shard_world_size=shard_world_size,
        page_shard_world=page_shard_world,
    )
    return ws.selected_positions[:B] if write_sel else outg_tensor[:B]


def select_positions_prefill_cutedsl(
    *,
    pool: IsoIndexPoolView,
    ws: IsoIndexWorkspaceView,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    selected_positions_out: torch.Tensor | None = None,
    out_group_ids_out: torch.Tensor | None = None,
    out_group_scores_out: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    page_shard_world: int = 1,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor | None = None,
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    raw_interval_start_positions: torch.Tensor | None = None,
    is_prefilling: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    commit_comp_block_table: torch.Tensor | None = None,
    commit_request_ids: torch.Tensor | None = None,
    commit_query_positions: torch.Tensor | None = None,
    commit_sequence_lengths: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_batch: int | None = None,
    z_param: float = 1.0,
    apply_norm_rope: bool = True,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    q_blk: int | None = None,
    programs: Mapping[str, object] | None = None,
) -> torch.Tensor:
    """Chunked prefill Stage-1 selector (Pass1Quad + vec4 Filter + L1/L2-cached Refine)."""
    T_q = int(index_query.shape[0])
    pack_sharded = packed_out is not None
    write_sel = (selected_positions_out is not None) and (not pack_sharded)
    write_scores = bool(return_scores) or pack_sharded
    outg_tensor = out_group_ids_out if out_group_ids_out is not None else ws.out_group_ids
    outs_tensor = out_group_scores_out if out_group_scores_out is not None else ws.out_group_scores
    if T_q <= 0:
        return selected_positions_out if write_sel else outg_tensor[:0]
    if write_sel and int(selected_positions_out.shape[0]) < T_q:
        raise ValueError(
            f"selected_positions capacity ({selected_positions_out.shape[0]}) < query rows ({T_q})"
        )
    if (not pack_sharded) and (not write_sel or write_scores) and int(outg_tensor.shape[0]) < T_q:
        raise ValueError(
            f"out_group_ids capacity ({outg_tensor.shape[0]}) < query rows ({T_q})"
        )
    if (not pack_sharded) and write_scores and (outs_tensor is None or int(outs_tensor.shape[0]) < T_q):
        raise ValueError(
            f"out_group_scores capacity ({0 if outs_tensor is None else outs_tensor.shape[0]}) < query rows ({T_q})"
        )
    q_row_stride = _validate_strided_q(index_query)
    rk_row_stride = _validate_strided_k(raw_index_key) if raw_index_key is not None else D_IDX
    if q_blk is not None and int(q_blk) <= 0:
        raise ValueError(f"q_blk must be positive, got {q_blk}")

    eff_G, max_cands, surv_lim, max_q_fit = _selector_capacity(
        ws, T_q, write_scores=write_scores
    )
    dev_idx = _device_index(pool.device)
    has_multi_commit = (raw_index_key is not None) and (query_start_loc is not None)
    if q_blk is None:
        if has_multi_commit and T_q <= max_q_fit:
            # Multi-token fused commit executes one unchunked IsoIndexMultiCommitAndPrepKernel
            # over all T_q rows before Pass1Quad; bypass L2-based prefill chunking whenever
            # the full batch fits in scratch (e.g. 80-128 rows on SM121's 24 MiB L2).
            q_blk = T_q
        else:
            q_blk = compute_prefill_q_blk(T_q, eff_G, max_q_fit, dev_idx)
    else:
        q_blk = min(int(q_blk), max_q_fit)
    if (not pack_sharded) and int(outg_tensor.shape[0]) < min(T_q, q_blk):
        raise ValueError(
            f"out_group_ids capacity ({outg_tensor.shape[0]}) < prefill chunk ({min(T_q, q_blk)})"
        )
    _run_selector_loop(
        prefill=True,
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        request_ids=request_ids,
        rope_positions=rope_positions,
        q_row_stride=q_row_stride,
        max_G=eff_G,
        max_cands=max_cands,
        surv_lim=surv_lim,
        q_blk=q_blk,
        selected_positions=selected_positions_out if write_sel else None,
        outg_tensor=outg_tensor,
        outs_tensor=outs_tensor,
        write_scores=write_scores,
        advance_outg=int(outg_tensor.shape[0]) >= T_q,
        z_param=z_param,
        apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
        programs=programs,
        raw_index_key=raw_index_key,
        rk_row_stride=rk_row_stride,
        raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        is_prefilling=is_prefilling,
        k_norm_w=k_norm_w,
        commit_comp_block_table=commit_comp_block_table,
        commit_request_ids=commit_request_ids,
        commit_query_positions=commit_query_positions,
        commit_sequence_lengths=commit_sequence_lengths,
        query_start_loc=query_start_loc,
        max_batch=max_batch,
        packed_out=packed_out,
        shard_rank=shard_rank,
        shard_page_groups=shard_page_groups,
        shard_world_size=shard_world_size,
        page_shard_world=page_shard_world,
    )
    return selected_positions_out if write_sel else outg_tensor[:T_q]


__all__ = [
    "BUDGET_GROUPS",
    "COARSE_EDGE",
    "D_IDX",
    "GROUP_SIZE",
    "HIST_BINS",
    "H_IDX",
    "IsoIndexGauge",
    "IsoIndexPoolView",
    "IsoIndexWorkspaceView",
    "PAGE_SIZE_GROUPS",
    "SELECTION_WIDTH",
    "clear_caches",
    "compile_cutedsl_kernels",
    "compute_prefill_q_blk",
    "pack_groups_cutedsl",
    "select_positions_cutedsl",
    "select_positions_prefill_cutedsl",
]
