"""Minimal Triton bridge kernels for IsoIndex multi-token, 3-axis MRoPE, and sentinel paths.

All kernels launch through ``b12x._lib.compile_plan.launch_triton`` and retain
their compiled executables inside ``IsoIndexPrograms.support``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    launch_triton as _jit_launch,
    register_native_triton_jit,
)


def _launch_support(
    support: Mapping[str, object] | None,
    key: str,
    kernel,
    grid: tuple[int, ...],
    *args,
    **kwargs,
):
    if compile_only_launches_enabled():
        compiled = _jit_launch(kernel, grid, *args, **kwargs)
        if support is not None:
            if not isinstance(support, dict):
                raise TypeError(
                    "IsoIndex support compilation requires a mutable program map"
                )
            support[key] = compiled
        return compiled
    if support is not None:
        try:
            compiled = support[key]
        except KeyError:
            raise RuntimeError(
                f"prepared IsoIndex support programs are missing {key!r}"
            ) from None
        grid3 = (
            int(grid[0]),
            int(grid[1]) if len(grid) > 1 else 1,
            int(grid[2]) if len(grid) > 2 else 1,
        )
        return compiled[grid3](*args)
    return _jit_launch(kernel, grid, *args, **kwargs)


@register_native_triton_jit
@triton.jit(do_not_specialize=["rows", "raw_state_slot_stride"])
def _sanitize_isoindex_metadata_kernel(
    request_ids,
    query_positions,
    sequence_lengths,
    raw_state_slot_ids,
    safe_request_ids,
    safe_query_positions,
    safe_sequence_lengths,
    safe_raw_state_slot_ids,
    raw_state_slot_stride,
    rows,
    MAX_BATCH: tl.constexpr,
    HAS_RAW_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)

    row_mask = idx < rows
    req = tl.load(request_ids + idx, mask=row_mask, other=-1).to(tl.int64)
    pos = tl.load(query_positions + idx, mask=row_mask, other=-1).to(tl.int64)
    valid = (req >= 0) & (req < MAX_BATCH) & (pos >= 0)
    safe_req = tl.where(valid, req, MAX_BATCH)
    safe_pos = tl.where(valid, pos, 0)
    tl.store(safe_request_ids + idx, safe_req, mask=row_mask)
    tl.store(safe_query_positions + idx, safe_pos, mask=row_mask)

    batch_mask = idx <= MAX_BATCH
    live_batch = idx < MAX_BATCH
    seq_len = tl.load(sequence_lengths + idx, mask=live_batch, other=0)
    tl.store(
        safe_sequence_lengths + idx,
        tl.where(live_batch, seq_len, 0),
        mask=batch_mask,
    )
    if HAS_RAW_SLOTS:
        raw_slot = tl.load(
            raw_state_slot_ids + idx.to(tl.int64) * raw_state_slot_stride,
            mask=live_batch,
            other=-1,
        ).to(tl.int64)
        tl.store(
            safe_raw_state_slot_ids + idx,
            tl.where(live_batch, raw_slot, -1),
            mask=batch_mask,
        )


@register_native_triton_jit
@triton.jit(do_not_specialize=["index_query_row_stride", "raw_key_row_stride"])
def _stage_strided_qk_kernel(
    index_query,
    raw_index_key,
    out_index_query,
    out_raw_index_key,
    index_query_row_stride,
    raw_key_row_stride,
    STAGE_KEY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dims = tl.arange(0, 128)
    for head in tl.static_range(4):
        src = row * index_query_row_stride + head * 128 + dims
        dst = (row * 4 + head) * 128 + dims
        tl.store(out_index_query + dst, tl.load(index_query + src))
    if STAGE_KEY:
        k_src = row * raw_key_row_stride + dims
        k_dst = row * 128 + dims
        tl.store(out_raw_index_key + k_dst, tl.load(raw_index_key + k_src))


@register_native_triton_jit
@triton.jit(
    do_not_specialize=[
        "rows",
        "rope_position_rows",
        "rope_position_row_stride",
        "rope_position_axis_stride",
        "raw_state_slot_stride",
        "raw_key_row_stride",
    ]
)
def _extract_completed_groups_kernel(
    raw_index_key,
    query_positions,
    rope_positions,
    request_ids,
    query_start_loc,
    raw_state_slot_ids,
    raw_k_ring,
    raw_rope_positions,
    key_norm_weight,
    rope_cos,
    rope_sin,
    compressed_block_table,
    out_k,
    out_slot_mapping,
    rows,
    rope_position_rows,
    rope_position_row_stride,
    rope_position_axis_stride,
    rope_cos_row_stride,
    rope_sin_row_stride,
    raw_state_slot_stride,
    raw_k_slot_stride,
    raw_k_ring_stride,
    raw_rope_slot_stride,
    raw_rope_ring_stride,
    compressed_table_stride,
    compressed_table_width,
    eps,
    raw_key_row_stride,
    MAX_BATCH: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
    MROPE_SECTION_0: tl.constexpr,
    MROPE_SECTION_1: tl.constexpr,
    COLLAPSE_BY_4: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if COLLAPSE_BY_4:
        base_row = pid * 4
        found_row = tl.full((), -1, tl.int64)
        found_req = tl.full((), -1, tl.int64)
        found_pos = tl.full((), -1, tl.int64)
        for off in tl.static_range(4):
            cand_row = base_row + off
            in_bounds = cand_row < rows
            cand_req = tl.load(request_ids + cand_row, mask=in_bounds, other=-1).to(
                tl.int64
            )
            cand_pos = tl.load(query_positions + cand_row, mask=in_bounds, other=-1).to(
                tl.int64
            )
            is_close = (
                in_bounds
                & (cand_req >= 0)
                & (cand_req < MAX_BATCH)
                & (cand_pos >= 0)
                & (((cand_pos + 1) % 4) == 0)
            )
            found_row = tl.where(is_close, cand_row, found_row)
            found_req = tl.where(is_close, cand_req, found_req)
            found_pos = tl.where(is_close, cand_pos, found_pos)
        row = found_row
        request = found_req
        position = found_pos
    else:
        row = pid
        request = tl.load(request_ids + row).to(tl.int64)
        position = tl.load(query_positions + row).to(tl.int64)

    real_request = (row >= 0) & (request >= 0) & (request < MAX_BATCH) & (position >= 0)
    complete = real_request & (((position + 1) % 4) == 0)
    state_slot = tl.load(
        raw_state_slot_ids + request * raw_state_slot_stride,
        mask=complete,
        other=-1,
    ).to(tl.int64)
    group_id = position // 4
    logical_page = group_id // 32
    page_offset = group_id % 32
    valid_page = (
        complete
        & (state_slot >= 0)
        & (logical_page >= 0)
        & (logical_page < compressed_table_width)
    )
    physical_page = tl.load(
        compressed_block_table + request * compressed_table_stride + logical_page,
        mask=valid_page,
        other=-1,
    ).to(tl.int64)
    emit = valid_page & (physical_page >= 0)
    slot = tl.where(emit, (physical_page * 32 + page_offset).to(tl.int32), -1)
    tl.store(out_slot_mapping + pid, slot)

    if emit:
        request_start = tl.load(query_start_loc + request).to(tl.int64)
        request_start_valid = (request_start >= 0) & (request_start < rows)
        current_first = tl.load(
            query_positions + request_start,
            mask=request_start_valid,
            other=-1,
        ).to(tl.int64)
        has_current_base = request_start_valid & (current_first >= 0)
        group_first = position - 3

        dims = tl.arange(0, 128)
        half_rotary = 32
        in_rotary = dims < 64
        partner_dim = tl.where(dims < half_rotary, dims + half_rotary, dims - half_rotary)
        total = tl.zeros((128,), tl.float32)
        partner_total = tl.zeros((128,), tl.float32)
        for offset in tl.static_range(0, 4):
            source_position = group_first + offset
            current_row = request_start + source_position - current_first
            from_current = (
                has_current_base
                & (source_position >= current_first)
                & (current_row >= 0)
                & (current_row < rows)
            )
            current = tl.load(
                raw_index_key + current_row * raw_key_row_stride + dims,
                mask=from_current,
                other=0.0,
            ).to(tl.float32)
            current_partner = tl.load(
                raw_index_key + current_row * raw_key_row_stride + partner_dim,
                mask=from_current & in_rotary,
                other=0.0,
            ).to(tl.float32)
            ring_slot = source_position % RING_CAPACITY
            key_base = (
                state_slot * raw_k_slot_stride + ring_slot * raw_k_ring_stride
            ).to(tl.int64)
            prior = tl.load(
                raw_k_ring + key_base + dims,
                mask=~from_current,
                other=0.0,
            ).to(tl.float32)
            prior_partner = tl.load(
                raw_k_ring + key_base + partner_dim,
                mask=(~from_current) & in_rotary,
                other=0.0,
            ).to(tl.float32)
            total += tl.where(from_current, current, prior)
            partner_total += tl.where(from_current, current_partner, prior_partner)

        pooled = (total * 0.25).to(tl.bfloat16)
        pooled_fp32 = pooled.to(tl.float32)
        variance = tl.sum(pooled_fp32 * pooled_fp32, axis=0) / 128.0
        inv_rms = tl.rsqrt(variance + eps)
        weight = tl.load(key_norm_weight + dims).to(tl.float32)
        normalized = (
            (pooled_fp32 * inv_rms * (1.0 + weight)).to(tl.bfloat16).to(tl.float32)
        )

        pair = dims % half_rotary
        partner_pooled = (partner_total * 0.25).to(tl.bfloat16).to(tl.float32)
        partner_weight = tl.load(
            key_norm_weight + partner_dim, mask=in_rotary, other=0.0
        ).to(tl.float32)
        partner = (
            (partner_pooled * inv_rms * (1.0 + partner_weight))
            .to(tl.bfloat16)
            .to(tl.float32)
        )

        if POSITION_AXES == 1:
            axis = tl.zeros((128,), tl.int32)
        elif MROPE_INTERLEAVED:
            is_height = (pair % 3 == 1) & (pair < 3 * MROPE_SECTION_1)
            is_width = (pair % 3 == 2) & (
                pair < 3 * (32 - MROPE_SECTION_0 - MROPE_SECTION_1)
            )
            axis = tl.where(is_height, 1, tl.where(is_width, 2, 0))
        else:
            axis = tl.where(
                pair < MROPE_SECTION_0,
                0,
                tl.where(pair < MROPE_SECTION_0 + MROPE_SECTION_1, 1, 2),
            )
        first_current_row = request_start + group_first - current_first
        first_from_current = (
            has_current_base
            & (group_first >= current_first)
            & (first_current_row >= 0)
            & (first_current_row < rows)
        )
        first_ring_slot = group_first % RING_CAPACITY
        rope_base = (
            state_slot * raw_rope_slot_stride + first_ring_slot * raw_rope_ring_stride
        ).to(tl.int64)
        current_rope = tl.load(
            rope_positions
            + first_current_row * rope_position_row_stride
            + axis.to(tl.int64) * rope_position_axis_stride,
            mask=first_from_current & in_rotary,
            other=0,
        ).to(tl.int64)
        ring_rope = tl.load(
            raw_rope_positions + rope_base + axis,
            mask=(~first_from_current) & in_rotary,
            other=0,
        ).to(tl.int64)
        first_rope_position = tl.where(first_from_current, current_rope, ring_rope)
        valid_position = (first_rope_position >= 0) & (
            first_rope_position < rope_position_rows
        )
        cosine = tl.load(
            rope_cos + first_rope_position * rope_cos_row_stride + pair,
            mask=in_rotary & valid_position,
            other=1.0,
        ).to(tl.float32)
        sine = tl.load(
            rope_sin + first_rope_position * rope_sin_row_stride + pair,
            mask=in_rotary & valid_position,
            other=0.0,
        ).to(tl.float32)
        rotated_partner = tl.where(dims < half_rotary, -partner, partner)
        rotated = normalized * cosine + rotated_partner * sine
        representative = tl.where(in_rotary, rotated, normalized).to(tl.bfloat16)
        tl.store(out_k + pid * 128 + dims, representative)


def launch_sanitize_metadata(
    *,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    raw_state_slot_ids: torch.Tensor | None,
    safe_request_ids: torch.Tensor,
    safe_query_positions: torch.Tensor,
    safe_sequence_lengths: torch.Tensor,
    safe_raw_state_slot_ids: torch.Tensor,
    max_batch: int,
    support: Mapping[str, object] | None = None,
) -> None:
    rows = int(request_ids.shape[0])
    block = 256
    n_items = max(rows, int(max_batch) + 1)
    grid = (math.ceil(n_items / block),)
    has_raw = raw_state_slot_ids is not None
    raw_slots_arg = (
        raw_state_slot_ids if has_raw else safe_raw_state_slot_ids
    )
    raw_stride = int(raw_slots_arg.stride(0)) if has_raw else 1
    key = f"sanitize_raw{int(has_raw)}_{request_ids.dtype}_{raw_slots_arg.dtype}"
    _launch_support(
        support,
        key,
        _sanitize_isoindex_metadata_kernel,
        grid,
        request_ids,
        query_positions,
        sequence_lengths,
        raw_slots_arg,
        safe_request_ids,
        safe_query_positions,
        safe_sequence_lengths,
        safe_raw_state_slot_ids,
        raw_stride,
        rows,
        MAX_BATCH=int(max_batch),
        HAS_RAW_SLOTS=has_raw,
        BLOCK=block,
        num_warps=4,
    )


def launch_stage_strided_qk(
    *,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor | None,
    out_index_query: torch.Tensor,
    out_raw_index_key: torch.Tensor | None,
    support: Mapping[str, object] | None = None,
) -> None:
    rows = int(index_query.shape[0])
    stage_key = raw_index_key is not None
    if stage_key:
        if out_raw_index_key is None:
            raise ValueError("out_raw_index_key is required when staging raw_index_key")
        key_arg = raw_index_key
        out_key_arg = out_raw_index_key
        key_stride = int(raw_index_key.stride(0))
    else:
        key_arg = out_index_query
        out_key_arg = out_index_query
        key_stride = 128
    _launch_support(
        support,
        f"stage_qk_{int(stage_key)}",
        _stage_strided_qk_kernel,
        (rows,),
        index_query,
        key_arg,
        out_index_query,
        out_key_arg,
        int(index_query.stride(0)),
        key_stride,
        STAGE_KEY=stage_key,
        num_warps=4,
    )


def launch_extract_completed_groups(
    *,
    raw_index_key: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    request_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    key_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    compressed_block_table: torch.Tensor,
    out_k: torch.Tensor,
    out_slot_mapping: torch.Tensor,
    max_batch: int,
    ring_capacity: int,
    position_axes: int,
    mrope_sections: tuple[int, int, int] | None,
    mrope_interleaved: bool,
    rms_norm_eps: float,
    collapse_by_4: bool,
    support: Mapping[str, object] | None = None,
) -> int:
    rows = int(raw_index_key.shape[0])
    n_slots = math.ceil(rows / 4) if collapse_by_4 else rows
    sections = mrope_sections or (0, 0, 0)
    key = (
        f"extract_groups_c{int(collapse_by_4)}_ax{int(position_axes)}_"
        f"{request_ids.dtype}_{raw_state_slot_ids.dtype}"
    )
    _launch_support(
        support,
        key,
        _extract_completed_groups_kernel,
        (n_slots,),
        raw_index_key,
        query_positions,
        rope_positions,
        request_ids,
        query_start_loc,
        raw_state_slot_ids,
        raw_k_ring,
        raw_rope_positions,
        key_norm_weight,
        rope_cos,
        rope_sin,
        compressed_block_table,
        out_k,
        out_slot_mapping,
        rows,
        int(rope_cos.shape[0]),
        int(rope_positions.stride(0)),
        int(rope_positions.stride(1)),
        int(rope_cos.stride(0)),
        int(rope_sin.stride(0)),
        int(raw_state_slot_ids.stride(0)),
        int(raw_k_ring.stride(0)),
        int(raw_k_ring.stride(1)),
        int(raw_rope_positions.stride(0)),
        int(raw_rope_positions.stride(1)),
        int(compressed_block_table.stride(0)),
        int(compressed_block_table.shape[1]),
        float(rms_norm_eps),
        int(raw_index_key.stride(0)),
        MAX_BATCH=int(max_batch),
        RING_CAPACITY=int(ring_capacity),
        POSITION_AXES=int(position_axes),
        MROPE_INTERLEAVED=bool(mrope_interleaved),
        MROPE_SECTION_0=int(sections[0]),
        MROPE_SECTION_1=int(sections[1]),
        COLLAPSE_BY_4=bool(collapse_by_4),
        num_warps=4,
    )
    return n_slots


__all__ = [
    "launch_extract_completed_groups",
    "launch_sanitize_metadata",
    "launch_stage_strided_qk",
]
