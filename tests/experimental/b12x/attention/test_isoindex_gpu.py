"""SM120/SM121 GPU numerical, lifecycle, and CUDA-graph tests for b12x.attention.isoindex."""

from __future__ import annotations

import math
from contextlib import ExitStack
from contextvars import ContextVar

import pytest
import torch

from b12x._lib.program_cache import evict_unretained
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import isoindex
from b12x.attention.isoindex._contract import (
    BUDGET_GROUPS,
    COMPRESS_RATIO,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_ROTARY_DIM,
    PAGE_SIZE_GROUPS,
    PAGE_TOKENS,
    SELECTION_WIDTH,
    _canonical_abi,
)
from b12x.attention.isoindex._gauges import (
    IsoIndexGauge,
    build_identity_gauge,
    fit_centered_bures_gauge,
)
from b12x.attention.qsa.reference import sparse_paged_gqa_reference
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


_test_resources: ContextVar[ExitStack | None] = ContextVar(
    "isoindex_test_resources", default=None
)


@pytest.fixture(autouse=True)
def _retain_isoindex_test_resources():
    with ExitStack() as resources:
        token = _test_resources.set(resources)
        try:
            yield
        finally:
            _test_resources.reset(token)


def _resources() -> ExitStack:
    resources = _test_resources.get()
    if resources is None:
        raise RuntimeError("IsoIndex GPU test resources require the test scope")
    return resources


def _require_isoindex_device() -> torch.device:
    device = require_b12x()
    if not isoindex.is_supported(device):
        pytest.skip("b12x.attention.isoindex requires SM120/SM121 with CuTeDSL and Triton")
    return device


# ---------------------------------------------------------------------------
# Pure-PyTorch numerical reference helpers
# ---------------------------------------------------------------------------


def _gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * (1.0 + weight.float())


def _apply_rope_1d(
    x: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    out = x.float().clone()
    half = INDEX_ROTARY_DIM // 2
    valid = (pos >= 0) & (pos < cos.shape[0])
    safe_pos = pos.clamp(0, cos.shape[0] - 1)
    c = torch.where(valid.unsqueeze(-1), cos[safe_pos].float(), torch.ones((1, half), device=x.device))
    s = torch.where(valid.unsqueeze(-1), sin[safe_pos].float(), torch.zeros((1, half), device=x.device))
    while c.ndim < out.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    x0 = out[..., :half].clone()
    x1 = out[..., half:INDEX_ROTARY_DIM].clone()
    out[..., :half] = x0 * c - x1 * s
    out[..., half:INDEX_ROTARY_DIM] = x1 * c + x0 * s
    return out


def _apply_mrope_3d(
    x: torch.Tensor,
    pos_3: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sections: tuple[int, int, int],
    interleaved: bool,
) -> torch.Tensor:
    out = x.float().clone()
    half = INDEX_ROTARY_DIM // 2
    pair = torch.arange(half, device=x.device)
    if interleaved:
        s0, s1, s2 = sections
        axis = torch.where(
            (pair % 3 == 1) & (pair < 3 * s1),
            torch.ones_like(pair),
            torch.where((pair % 3 == 2) & (pair < 3 * s2), torch.full_like(pair, 2), torch.zeros_like(pair)),
        )
    else:
        s0, s1, _ = sections
        axis = torch.where(
            pair < s0,
            torch.zeros_like(pair),
            torch.where(pair < s0 + s1, torch.ones_like(pair), torch.full_like(pair, 2)),
        )
    pos_per_pair = pos_3[..., axis]  # [..., 32]
    valid = (pos_per_pair >= 0) & (pos_per_pair < cos.shape[0])
    safe_pos = pos_per_pair.clamp(0, cos.shape[0] - 1)
    pair_idx = pair.expand_as(safe_pos)
    c = torch.where(valid, cos[safe_pos, pair_idx].float(), torch.ones_like(safe_pos, dtype=torch.float32))
    s = torch.where(valid, sin[safe_pos, pair_idx].float(), torch.zeros_like(safe_pos, dtype=torch.float32))
    while c.ndim < out.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    x0 = out[..., :half].clone()
    x1 = out[..., half:INDEX_ROTARY_DIM].clone()
    out[..., :half] = x0 * c - x1 * s
    out[..., half:INDEX_ROTARY_DIM] = x1 * c + x0 * s
    return out


def _make_rope_tables(num_positions: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half = INDEX_ROTARY_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(num_positions, dtype=torch.float32, device=device)
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cos(angles).contiguous(), torch.sin(angles).contiguous()


def _ref_group_scores(
    *,
    q_raw: torch.Tensor,          # [4, 128]
    q_rope: torch.Tensor,         # [axes]
    k_raw_seq: torch.Tensor,      # [num_groups * 4, 128]
    k_rope_seq: torch.Tensor,     # [num_groups * 4, axes]
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    position_axes: int,
    mrope_sections: tuple[int, int, int] | None,
    mrope_interleaved: bool,
) -> torch.Tensor:
    num_groups = k_raw_seq.shape[0] // COMPRESS_RATIO
    q_norm = _gemma_rmsnorm(q_raw, q_norm_w, eps)
    k_pooled = k_raw_seq[: num_groups * COMPRESS_RATIO].view(num_groups, COMPRESS_RATIO, INDEX_HEAD_DIM).float().mean(dim=1)
    k_norm = _gemma_rmsnorm(k_pooled, k_norm_w, eps)
    k_first_rope = k_rope_seq[0 : num_groups * COMPRESS_RATIO : COMPRESS_RATIO]
    if position_axes == 1:
        q_rot = _apply_rope_1d(q_norm, q_rope[0:1].squeeze(0), cos, sin)
        k_rot = _apply_rope_1d(k_norm, k_first_rope[:, 0], cos, sin)
    else:
        assert mrope_sections is not None
        q_rot = _apply_mrope_3d(q_norm, q_rope, cos, sin, mrope_sections, mrope_interleaved)
        k_rot = _apply_mrope_3d(k_norm, k_first_rope, cos, sin, mrope_sections, mrope_interleaved)
    dots = torch.einsum("hd,gd->gh", q_rot, k_rot)
    return torch.relu(dots).sum(dim=-1) / math.sqrt(INDEX_HEAD_DIM)


def _reference_stage2_bf16(
    binding: isoindex.Binding,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    selected_positions: torch.Tensor,
) -> torch.Tensor:
    rows = int(query.shape[0])
    k_cache = binding.main_k_cache.float().cpu()
    v_cache = binding.main_v_cache.float().cpu()
    if binding.k_descale is not None:
        k_cache = k_cache * float(binding.k_descale.item())
    if binding.v_descale is not None:
        v_cache = v_cache * float(binding.v_descale.item())
    out = sparse_paged_gqa_reference(
        query=query.cpu(),
        key_cache=k_cache,
        value_cache=v_cache,
        block_table=binding.main_block_table.cpu(),
        request_ids=request_ids.cpu(),
        selected_positions=selected_positions[:rows].cpu(),
        query_positions=query_positions.cpu(),
    )
    return out.to(device=query.device, dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# Session + Binding + Dynamic input fixture helpers
# ---------------------------------------------------------------------------


def _build_binding(
    caps: isoindex.Caps,
    *,
    gauge: IsoIndexGauge | None = None,
    rope_table_rows: int | None = None,
    invocation_overrides: dict[str, dict[str, object]] | None = None,
    selection_stream: torch.cuda.Stream | None = None,
    freeze_session: bool = False,
    autotune: bool = False,
    cache_dir=None,
) -> tuple[isoindex.Binding, PreparationSession, isoindex.Plan]:
    device = caps.device
    abi_ops = dict(_canonical_abi(caps))
    if invocation_overrides:
        abi_ops.update(invocation_overrides)
    invocation = isoindex.invocation_from_descriptors(caps, operands=abi_ops)
    declaration = isoindex.plan(caps, invocation=invocation)
    req = caps.cache_requirements

    if caps.kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        main_k = torch.randint(
            0, 256, (caps.num_main_cache_pages, *req.main_k_page_shape),
            dtype=torch.uint8, device=device,
        )
        main_v = torch.randint(
            0, 256, (caps.num_main_cache_pages, *req.main_v_page_shape),
            dtype=torch.uint8, device=device,
        )
        assert req.main_k_scale_page_shape is not None
        main_k_scales = torch.full(
            (caps.num_main_cache_pages, *req.main_k_scale_page_shape),
            0x38, dtype=torch.uint8, device=device,
        )
        main_v_scales = torch.full(
            (caps.num_main_cache_pages, *req.main_v_scale_page_shape),
            0x38, dtype=torch.uint8, device=device,
        )
        k_descale = None
        v_descale = None
    else:
        main_k = torch.randn(
            (caps.num_main_cache_pages, *req.main_k_page_shape),
            dtype=torch.bfloat16,
            device=device,
        ) * 0.25
        main_v = torch.randn_like(main_k) * 0.25
        main_k_scales = None
        main_v_scales = None
        if caps.kv_dtype == torch.float8_e4m3fn:
            main_k = main_k.to(torch.float8_e4m3fn)
            main_v = main_v.to(torch.float8_e4m3fn)
            k_descale = torch.ones((1,), dtype=torch.float32, device=device)
            v_descale = torch.ones((1,), dtype=torch.float32, device=device)
        else:
            k_descale = None
            v_descale = None

    main_bt = torch.full((caps.max_batch, caps.main_table_width), -1, dtype=torch.int32, device=device)
    comp_bt = torch.full((caps.max_batch, caps.compressed_table_width), -1, dtype=torch.int32, device=device)
    isoindex_msb = torch.zeros(
        (caps.num_compressed_cache_pages, *req.isoindex_msb_page_shape),
        dtype=torch.uint8,
        device=device,
    )
    isoindex_lsb = torch.zeros(
        (caps.num_compressed_cache_pages, *req.isoindex_lsb_page_shape),
        dtype=torch.uint8,
        device=device,
    )
    isoindex_scale = torch.ones(
        (caps.num_compressed_cache_pages, *req.isoindex_scale_page_shape),
        dtype=torch.float16,
        device=device,
    )
    raw_k_ring = torch.zeros(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_logical = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity), -1, dtype=torch.int64, device=device
    )
    raw_rope = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_interval = torch.full(
        (caps.max_raw_state_slots,), -1, dtype=torch.int64, device=device
    )
    slot_dtype = getattr(torch, abi_ops["raw_state_slot_ids"]["dtype"])
    slot_stride = int(abi_ops["raw_state_slot_ids"]["strides"][0])
    if slot_stride == 1:
        raw_slots = torch.arange(caps.max_batch, dtype=slot_dtype, device=device)
        raw_slots_owner = raw_slots
    else:
        raw_slots_owner = torch.zeros((caps.max_batch * slot_stride,), dtype=slot_dtype, device=device)
        raw_slots = raw_slots_owner.as_strided((caps.max_batch,), (slot_stride,))
        raw_slots.copy_(torch.arange(caps.max_batch, dtype=slot_dtype, device=device))
    q_norm = torch.linspace(-0.15, 0.15, INDEX_HEAD_DIM, dtype=torch.float32, device=device)
    k_norm = torch.linspace(0.10, -0.10, INDEX_HEAD_DIM, dtype=torch.float32, device=device)
    n_rope = int(rope_table_rows if rope_table_rows is not None else caps.max_seq_len)
    rope_cos, rope_sin = _make_rope_tables(n_rope, device)
    gauge_obj = build_identity_gauge(device) if gauge is None else gauge.to(device)
    tables = isoindex.allocate_tables(caps.lsb_bits, device)
    output = torch.zeros((caps.max_q_rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device)
    selected = torch.full((caps.max_q_rows, SELECTION_WIDTH), -1, dtype=torch.int32, device=device)

    binding_kwargs = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=k_descale,
        v_descale=v_descale,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        main_block_table=main_bt,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=comp_bt,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_interval,
        raw_state_slot_ids=raw_slots,
        index_q_norm_weight=q_norm,
        index_k_norm_weight=k_norm,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge=gauge_obj,
        tables=tables,
        output=output,
        selected_positions=selected,
    )

    req_dtype = getattr(torch, abi_ops["request_ids"]["dtype"])
    iq_strides = tuple(abi_ops["index_query"]["strides"])
    ik_strides = tuple(abi_ops["raw_index_key"]["strides"])
    rp_strides = tuple(abi_ops["rope_positions"]["strides"])

    def _make_dummy_dynamic(rows: int = 1) -> dict[str, torch.Tensor]:
        iq = torch.empty_strided((rows, INDEX_HEADS, INDEX_HEAD_DIM), iq_strides, dtype=torch.bfloat16, device=device)
        iq.zero_()
        ik = torch.empty_strided((rows, INDEX_HEAD_DIM), ik_strides, dtype=torch.bfloat16, device=device)
        ik.zero_()
        rp = torch.empty_strided((rows, caps.position_axes), rp_strides, dtype=torch.int64, device=device)
        rp.zero_()
        qsl = torch.zeros((caps.max_batch + 1,), dtype=torch.int32, device=device)
        qsl[1:] = rows
        return dict(
            query=torch.zeros((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
            index_query=iq,
            raw_index_key=ik,
            request_ids=torch.zeros((rows,), dtype=req_dtype, device=device),
            query_positions=torch.zeros((rows,), dtype=torch.int64, device=device),
            rope_positions=rp,
            sequence_lengths=torch.ones((caps.max_batch,), dtype=torch.int32, device=device),
            query_start_loc=qsl,
            num_accepted_tokens=torch.ones((caps.max_batch,), dtype=torch.int32, device=device),
            is_prefilling=torch.zeros((caps.max_batch,), dtype=torch.bool, device=device),
        )

    prepared_spec: dict[str, object] = {}

    def prepare_call(state: object) -> PreparedCall:
        spec = state.scratch_specs()[0]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        prep_binding = state.bind_for_preparation(scratch=scratch, **binding_kwargs)
        restore_tensors = (
            prep_binding.isoindex_msb,
            prep_binding.isoindex_lsb,
            prep_binding.isoindex_scale,
            prep_binding.raw_k_ring,
            prep_binding.raw_logical_positions,
            prep_binding.raw_rope_positions,
            prep_binding.raw_interval_start_positions,
            prep_binding.output,
            prep_binding.selected_positions,
        )
        snaps = tuple(t.clone() for t in restore_tensors)
        dyn = _make_dummy_dynamic(rows=1)

        def restore() -> None:
            for t, s in zip(restore_tensors, snaps, strict=True):
                t.copy_(s)

        prepared_spec["spec"] = spec
        return PreparedCall(
            run=lambda: state.run_for_preparation(prep_binding, **dyn),
            produce=(lambda: None) if autotune else None,
            reset=restore,
            restore=restore,
            owners=(scratch, prep_binding, snaps, dyn, raw_slots_owner),
        )

    resources = _resources()
    session = resources.enter_context(
        PreparationSession(device=device, autotune=autotune, cache_dir=cache_dir)
    )
    result = session.prepare(
        (
            declaration.request(
                name="isoindex-gpu-test",
                prepare_call=prepare_call,
                benchmark_call=prepare_call if autotune else None,
            ),
        )
    )
    resources.callback(result.close)
    if freeze_session:
        session.freeze()
    spec = prepared_spec["spec"]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    binding = isoindex.bind(
        declaration,
        scratch=scratch,
        selection_stream=selection_stream,
        **binding_kwargs,
    )
    return binding, session, declaration


def _assign_contiguous_pages(binding: isoindex.Binding, seq_lens: list[int]) -> None:
    """Assign distinct physical pages per request across both main and compressed tables."""
    next_page = 0
    for req_id, slen in enumerate(seq_lens):
        n_pages = math.ceil(slen / PAGE_TOKENS)
        pages = torch.arange(next_page, next_page + n_pages, dtype=torch.int32, device=binding.main_block_table.device)
        binding.main_block_table[req_id, :n_pages] = pages
        binding.compressed_block_table[req_id, :n_pages] = pages
        next_page += n_pages


def _populate_history_sharing_caches(
    binding: isoindex.Binding,
    k_seqs: list[torch.Tensor],
    rope_seqs: list[torch.Tensor],
    *,
    chunk_rows: int = 512,
) -> None:
    """Fast history ingestion for single-token bindings via a shared-cache prefill helper."""
    caps = binding.state.caps
    if not caps.single_token_per_request:
        _populate_history_via_cache_only(binding, k_seqs, rope_seqs)
        return
    device = caps.device
    pop_caps = isoindex.Caps(
        device=device,
        max_batch=caps.max_batch,
        max_raw_state_slots=caps.max_raw_state_slots,
        max_q_rows=chunk_rows,
        max_seq_len=caps.max_seq_len,
        num_main_cache_pages=caps.num_main_cache_pages,
        num_compressed_cache_pages=caps.num_compressed_cache_pages,
        q_heads=caps.q_heads,
        kv_heads=caps.kv_heads,
        lsb_bits=caps.lsb_bits,
        single_token_per_request=False,
        position_axes=caps.position_axes,
        mrope_sections=caps.mrope_sections,
        mrope_interleaved=caps.mrope_interleaved,
        kv_dtype=caps.kv_dtype if caps.kv_format not in ("nvfp4_4o6k", "nvfp4_4o6kv") else None,
        kv_format=caps.kv_format if caps.kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv") else None,
    )
    pop_plan = isoindex.plan(pop_caps)
    resources = _resources()
    pop_sess = resources.enter_context(PreparationSession(device=device, autotune=False))
    pop_spec: dict[str, object] = {}
    shared_kwargs = dict(
        main_k_cache=binding.main_k_cache,
        main_v_cache=binding.main_v_cache,
        k_descale=binding.k_descale,
        v_descale=binding.v_descale,
        main_k_scales=binding.main_k_scales,
        main_v_scales=binding.main_v_scales,
        main_block_table=binding.main_block_table,
        isoindex_msb=binding.isoindex_msb,
        isoindex_lsb=binding.isoindex_lsb,
        isoindex_scale=binding.isoindex_scale,
        compressed_block_table=binding.compressed_block_table,
        raw_k_ring=binding.raw_k_ring,
        raw_logical_positions=binding.raw_logical_positions,
        raw_rope_positions=binding.raw_rope_positions,
        raw_interval_start_positions=binding.raw_interval_start_positions,
        raw_state_slot_ids=binding.raw_state_slot_ids,
        index_q_norm_weight=binding.index_q_norm_weight,
        index_k_norm_weight=binding.index_k_norm_weight,
        rope_cos=binding.rope_cos,
        rope_sin=binding.rope_sin,
        gauge=binding.gauge,
        tables=binding.tables,
    )

    def _prep_pop(state):
        spec = state.scratch_specs()[0]
        pop_spec["spec"] = spec
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        b = state.bind_for_preparation(
            scratch=scr,
            output=torch.empty((chunk_rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
            selected_positions=torch.full((chunk_rows, SELECTION_WIDTH), -1, dtype=torch.int32, device=device),
            **shared_kwargs,
        )
        qsl = torch.zeros((caps.max_batch + 1,), dtype=torch.int32, device=device)
        qsl[1:] = 1
        return PreparedCall(
            run=lambda: state.run_for_preparation(
                b,
                query=torch.zeros((1, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
                index_query=torch.zeros((1, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
                raw_index_key=torch.zeros((1, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
                request_ids=torch.zeros((1,), dtype=torch.int64, device=device),
                query_positions=torch.zeros((1,), dtype=torch.int64, device=device),
                rope_positions=torch.zeros((1, caps.position_axes), dtype=torch.int64, device=device),
                sequence_lengths=torch.ones((caps.max_batch,), dtype=torch.int32, device=device),
                query_start_loc=qsl,
                num_accepted_tokens=torch.ones((caps.max_batch,), dtype=torch.int32, device=device),
                is_prefilling=torch.ones((caps.max_batch,), dtype=torch.bool, device=device),
                cache_only=True,
            ),
            owners=(scr, b, qsl),
        )

    pop_res = pop_sess.prepare((pop_plan.request(name="pop", prepare_call=_prep_pop),))
    resources.callback(pop_res.close)
    pop_scr = torch.empty(pop_spec["spec"].shape, dtype=pop_spec["spec"].dtype, device=device)
    pop_binding = isoindex.bind(
        pop_plan,
        scratch=pop_scr,
        output=torch.empty((chunk_rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
        selected_positions=torch.full((chunk_rows, SELECTION_WIDTH), -1, dtype=torch.int32, device=device),
        **shared_kwargs,
    )
    _populate_history_via_cache_only(pop_binding, k_seqs, rope_seqs)


def _populate_history_via_cache_only(
    binding: isoindex.Binding,
    k_seqs: list[torch.Tensor],          # list of [L_r, 128] bf16
    rope_seqs: list[torch.Tensor],       # list of [L_r, axes] i64
) -> None:
    """Ingest per-request key histories into IsoIndex bit-plane pool + raw ring."""
    caps = binding.state.caps
    device = caps.device
    max_batch = caps.max_batch
    max_q_rows = caps.max_q_rows
    operands = binding.state.abi["operands"]
    req_dtype = getattr(torch, operands["request_ids"]["dtype"])
    iq_strides = tuple(operands["index_query"]["strides"])
    ik_strides = tuple(operands["raw_index_key"]["strides"])

    for req_id, (k_seq, rp_seq) in enumerate(zip(k_seqs, rope_seqs, strict=True)):
        L = int(k_seq.shape[0])
        for start in range(0, L, max_q_rows):
            end = min(L, start + max_q_rows)
            cnt = end - start
            q_dummy = torch.zeros((cnt, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device)
            if iq_strides == (INDEX_HEADS * INDEX_HEAD_DIM, INDEX_HEAD_DIM, 1):
                iq_dummy = torch.zeros((cnt, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
            else:
                iq_dummy = torch.zeros((cnt, iq_strides[0]), dtype=torch.bfloat16, device=device).as_strided(
                    (cnt, INDEX_HEADS, INDEX_HEAD_DIM), iq_strides
                )
            if ik_strides == (INDEX_HEAD_DIM, 1):
                ik_chunk = k_seq[start:end].contiguous()
            else:
                ik_buf = torch.zeros((cnt, ik_strides[0]), dtype=torch.bfloat16, device=device)
                ik_buf[:, :INDEX_HEAD_DIM].copy_(k_seq[start:end])
                ik_chunk = ik_buf.as_strided((cnt, INDEX_HEAD_DIM), ik_strides)
            req_ids = torch.full((cnt,), req_id, dtype=req_dtype, device=device)
            q_pos = torch.arange(start, end, dtype=torch.int64, device=device)
            seq_lens = torch.zeros((max_batch,), dtype=torch.int32, device=device)
            seq_lens[req_id] = end
            qsl = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
            qsl[req_id + 1 :] = cnt
            isoindex.run(
                binding,
                query=q_dummy,
                index_query=iq_dummy,
                raw_index_key=ik_chunk,
                request_ids=req_ids,
                query_positions=q_pos,
                rope_positions=rp_seq[start:end].contiguous(),
                sequence_lengths=seq_lens,
                query_start_loc=qsl,
                num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
                is_prefilling=torch.ones((max_batch,), dtype=torch.bool, device=device),
                cache_only=True,
            )


def _recall_at_k(ref_scores: torch.Tensor, selected_groups: torch.Tensor, k: int = BUDGET_GROUPS) -> float:
    ref_top = set(torch.topk(ref_scores, k).indices.tolist())
    got = set(int(g) for g in selected_groups.tolist() if int(g) >= 0)
    return len(ref_top & got) / float(k)


def _selected_groups_from_positions(selected_positions_row: torch.Tensor) -> torch.Tensor:
    # First 2048 slots hold 512 groups expanded to 4 consecutive tokens each.
    first_tok = selected_positions_row[: BUDGET_GROUPS * COMPRESS_RATIO : COMPRESS_RATIO]
    return torch.where(first_tok >= 0, first_tok // COMPRESS_RATIO, torch.full_like(first_tok, -1))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lsb_bits", "position_axes", "single_token_per_request", "kv_dtype"),
    [
        (4, 1, True, torch.bfloat16),      # Hero fused decode 2+4b BF16
        (2, 1, True, torch.float8_e4m3fn), # Hero fused decode 2+2b FP8
        (4, 3, False, torch.bfloat16),     # 3-axis interleaved MRoPE multi-token
        (2, 1, False, torch.bfloat16),     # Chunked prefill Pass1Quad (rows > 128) ragged
    ],
)
def test_decode_and_prefill_parity(
    lsb_bits: int,
    position_axes: int,
    single_token_per_request: bool,
    kv_dtype: torch.dtype,
):
    device = _require_isoindex_device()
    torch.manual_seed(100 + lsb_bits * 10 + position_axes + int(single_token_per_request))

    is_prefill_quad = (not single_token_per_request) and position_axes == 1
    max_batch = 2
    max_q_rows = 2 if single_token_per_request else (144 if is_prefill_quad else 8)
    seq_lens_hist = [2399, 2299]  # Req 0 closes group 599 on next decode token (pos=2399)!
    max_seq_len = 3072
    total_pages = sum(math.ceil(max_seq_len / PAGE_TOKENS) for _ in range(max_batch))

    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=lsb_bits,
        z_param=1.0,
        single_token_per_request=single_token_per_request,
        position_axes=position_axes,
        mrope_sections=(11, 11, 10) if position_axes == 3 else None,
        mrope_interleaved=(position_axes == 3),
        kv_dtype=kv_dtype,
    )

    # Fit a real centered Bures gauge on synthetic non-isotropic NoPE/RoPE distributions.
    fit_k = torch.randn((512, INDEX_HEAD_DIM), device=device) * 0.8
    fit_k[:, 64:] += 0.6
    fit_q = torch.randn((256, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.8
    gauge = fit_centered_bures_gauge(fit_q, fit_k)

    # Populate history via a temporary multi-token plan or directly via same plan when non-single-token.
    binding, _, _ = _build_binding(caps, gauge=gauge)
    _assign_contiguous_pages(binding, [max_seq_len, max_seq_len])

    # Build histories with strong structured signal in ~200 groups so top-512 is well-separated.
    k_seqs: list[torch.Tensor] = []
    rope_seqs: list[torch.Tensor] = []
    for r, L in enumerate(seq_lens_hist):
        k_seq = (torch.randn((L + max_q_rows, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
        k_seq[:, 64:] += 0.5
        # Boost specific groups to create clean score separation.
        signal_dir = torch.randn((INDEX_HEAD_DIM,), device=device)
        signal_dir = (signal_dir / signal_dir.norm() * 2.5).to(torch.bfloat16)
        for g in range(0, L // 4, 3):
            k_seq[g * 4 : g * 4 + 4] += signal_dir
        k_seqs.append(k_seq)
        pos_1d = torch.arange(L + max_q_rows, dtype=torch.int64, device=device)
        if position_axes == 1:
            rope_seqs.append(pos_1d[:, None])
        else:
            rope_seqs.append(torch.stack([pos_1d, (pos_1d * 2) % max_seq_len, (pos_1d + 7) % max_seq_len], dim=-1))

    # Populate history using cache_only=True (via shared-cache prefill helper when single-token).
    _populate_history_sharing_caches(
        binding,
        [k_seqs[0][: seq_lens_hist[0]], k_seqs[1][: seq_lens_hist[1]]],
        [rope_seqs[0][: seq_lens_hist[0]], rope_seqs[1][: seq_lens_hist[1]]],
    )

    # Now build the live decode / multi-token / chunked-prefill step.
    if single_token_per_request:
        per_req_new = [1, 1]
    elif is_prefill_quad:
        # 136 rows across 2 requests -> triggers Pass1Quad (rows > 128) with mixed-request quads (same_all == 0)!
        per_req_new = [69, 67]
    else:
        per_req_new = [4, 4]
    total_rows = sum(per_req_new)

    req_ids = torch.cat([torch.full((n,), r, dtype=torch.int64, device=device) for r, n in enumerate(per_req_new)])
    q_pos = torch.cat([
        torch.arange(seq_lens_hist[r], seq_lens_hist[r] + n, dtype=torch.int64, device=device)
        for r, n in enumerate(per_req_new)
    ])
    r_pos = torch.cat([
        rope_seqs[r][seq_lens_hist[r] : seq_lens_hist[r] + n]
        for r, n in enumerate(per_req_new)
    ])
    new_k = torch.cat([
        k_seqs[r][seq_lens_hist[r] : seq_lens_hist[r] + n]
        for r, n in enumerate(per_req_new)
    ])
    seq_lens = torch.tensor(
        [seq_lens_hist[r] + per_req_new[r] for r in range(max_batch)],
        dtype=torch.int32,
        device=device,
    )
    qsl = torch.tensor([0, per_req_new[0], total_rows], dtype=torch.int32, device=device)
    is_pref = torch.tensor([not single_token_per_request] * max_batch, dtype=torch.bool, device=device)
    query = (torch.randn((total_rows, caps.q_heads, caps.head_dim), device=device) * 0.5).to(torch.bfloat16)
    index_query = (torch.randn((total_rows, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.8).to(torch.bfloat16)
    index_query[:, :, 64:] += 0.3

    out = isoindex.run(
        binding,
        query=query,
        index_query=index_query,
        raw_index_key=new_k,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seq_lens,
        query_start_loc=qsl,
        num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=is_pref,
    )
    assert out is not None and out.shape == (total_rows, caps.q_heads, caps.head_dim)
    torch.cuda.synchronize(device)

    # 1. Verify raw_interval_start_positions updated properly in both hero and non-hero paths!
    for r in range(max_batch):
        expected_anchor = (
            seq_lens_hist[r] + per_req_new[r] - 1
            if not single_token_per_request
            else seq_lens_hist[r]
        )
        assert int(binding.raw_interval_start_positions[r].item()) == expected_anchor

    # 2. Verify Stage-1 recall@512 and exact tail tokens against pure-PyTorch reference.
    min_recall = 0.90 if lsb_bits == 4 else 0.82
    sample_rows = [0, total_rows - 1] if total_rows > 2 else list(range(total_rows))
    for row in sample_rows:
        r = int(req_ids[row].item())
        p = int(q_pos[row].item())
        eff_toks = min(p + 1, int(seq_lens[r].item()))
        n_groups = eff_toks // COMPRESS_RATIO
        ref_scores = _ref_group_scores(
            q_raw=index_query[row],
            q_rope=r_pos[row],
            k_raw_seq=k_seqs[r][: n_groups * COMPRESS_RATIO],
            k_rope_seq=rope_seqs[r][: n_groups * COMPRESS_RATIO],
            q_norm_w=binding.index_q_norm_weight,
            k_norm_w=binding.index_k_norm_weight,
            cos=binding.rope_cos,
            sin=binding.rope_sin,
            eps=caps.rms_norm_eps,
            position_axes=position_axes,
            mrope_sections=caps.mrope_sections,
            mrope_interleaved=caps.mrope_interleaved,
        )
        sel_groups = _selected_groups_from_positions(binding.selected_positions[row])
        # Verify Binding.topk_group_ids is populated by isoindex.run() in lockstep with selected_positions.
        assert torch.equal(binding.topk_group_ids[row], sel_groups)
        recall = _recall_at_k(ref_scores, sel_groups)
        assert recall >= min_recall, f"row {row} recall={recall:.3f} < {min_recall}"
        # Verify exact tail tokens in slots [2048..2050].
        expected_tail = [
            n_groups * COMPRESS_RATIO + t if (n_groups * COMPRESS_RATIO + t) < eff_toks else -1
            for t in range(3)
        ]
        assert binding.selected_positions[row, 2048:2051].tolist() == expected_tail

    # 3. Verify Stage-2 sparse GQA output matches exact PyTorch reference over selected_positions.
    ref_out = _reference_stage2_bf16(binding, query, req_ids, q_pos, binding.selected_positions)
    torch.testing.assert_close(out, ref_out, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.parametrize("single_token_per_request", [True, False])
def test_scalar_rope_offset_parity(single_token_per_request: bool):
    """Verify position_axes=1 uses rope_positions[:, 0] (not query_positions) for Q and K RoPE."""
    device = _require_isoindex_device()
    torch.manual_seed(2026)

    max_batch = 1
    max_q_rows = 1 if single_token_per_request else 136
    hist_len = 2200  # 550 groups (> 512)
    rope_offset = 173  # Deliberately distinct from logical query_positions!
    max_seq_len = 3072
    n_pages = math.ceil(max_seq_len / PAGE_TOKENS)

    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=1,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=n_pages,
        num_compressed_cache_pages=n_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=single_token_per_request,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps, rope_table_rows=max_seq_len + rope_offset + 128)
    _assign_contiguous_pages(binding, [max_seq_len])

    # Build background keys with small amplitude, plus a planted target group at group 549
    # (tokens 2196..2199) whose RoPE angle ONLY aligns with the query at rope_positions (NOT query_positions).
    total_k = hist_len + max_q_rows
    k_seq = (torch.randn((total_k, INDEX_HEAD_DIM), device=device) * 0.15).to(torch.bfloat16)
    rope_seq = (torch.arange(total_k, dtype=torch.int64, device=device) + rope_offset)[:, None]

    # Put pure rotary signal in dims [0:64] for closing group 549 (tokens 2196..2199).
    target_group = 549
    target_base = target_group * 4
    k_seq[target_base : target_base + 4] = 0
    k_seq[target_base : target_base + 4, :64] = 3.0  # Strong rotary-only key

    # Populate tokens 0..2198 (leaving token 2199 to close group 549 on the live hero decode step!).
    init_len = target_base + 3 if single_token_per_request else hist_len
    _populate_history_sharing_caches(binding, [k_seq[:init_len]], [rope_seq[:init_len]])

    # Choose live query rope position = target_base + rope_offset (EXACTLY matching group 549's first rope pos!)
    # while logical query_position = init_len (far from target_base if rope_offset were ignored).
    rows = 1 if single_token_per_request else 136
    q_pos = torch.arange(init_len, init_len + rows, dtype=torch.int64, device=device)
    # Give every query row the exact RoPE angle of group 549's first token!
    q_rope = torch.full((rows, 1), target_base + rope_offset, dtype=torch.int64, device=device)
    if single_token_per_request:
        # Note: token 2199 itself closes group 549 (g_first = 2196, already stored in raw_rope_positions with 2196+rope_offset).
        live_k = k_seq[init_len : init_len + rows]
    else:
        live_k = k_seq[init_len : init_len + rows]

    # Query aligned in rotary dims [0:64] -> huge positive dot product ONLY if Q & K both use rope_positions!
    iq = torch.zeros((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
    iq[:, :, :64] = 3.0
    query = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2

    isoindex.run(
        binding,
        query=query,
        index_query=iq,
        raw_index_key=live_k,
        request_ids=torch.zeros((rows,), dtype=torch.int64, device=device),
        query_positions=q_pos,
        rope_positions=q_rope,
        sequence_lengths=torch.tensor([init_len + rows], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([not single_token_per_request], dtype=torch.bool, device=device),
    )
    torch.cuda.synchronize(device)

    for row in (0, rows - 1):
        sel_groups = _selected_groups_from_positions(binding.selected_positions[row])
        assert target_group in sel_groups.tolist(), (
            f"planted RoPE-offset target group {target_group} missing in row {row} "
            f"(single_token={single_token_per_request})"
        )

    # Also verify select_groups() respects offset rope_positions.
    local_sel = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=torch.zeros((rows,), dtype=torch.int64, device=device),
        query_positions=q_pos,
        rope_positions=q_rope,
        sequence_lengths=torch.tensor([init_len + rows], dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize(device)
    for row in (0, rows - 1):
        assert target_group in local_sel.group_ids[row].tolist()


def test_unmapped_pages_boundaries_padded_rows_int32_and_strided():
    """Cover unmapped -1 pages, G_b<=512/==512/==513, odd rows, padded sentinels, int32 reqs, strided Q/K, short rope_cos."""
    device = _require_isoindex_device()
    torch.manual_seed(303)

    max_batch = 5
    max_q_rows = 144
    max_seq_len = 2560  # 640 groups, 20 pages
    n_pages = max_batch * math.ceil(max_seq_len / PAGE_TOKENS)

    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=n_pages,
        num_compressed_cache_pages=n_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    # Use int32 request_ids and strided index_query/raw_index_key via invocation descriptors,
    # plus short rope_cos (shape[0] < max_seq_len) to exercise RoPE bounds checks.
    iq_row_stride = INDEX_HEADS * INDEX_HEAD_DIM + 64
    ik_row_stride = INDEX_HEAD_DIM + 32
    binding, _, _ = _build_binding(
        caps,
        rope_table_rows=1024,  # Deliberately < max_seq_len=2560!
        invocation_overrides={
            "request_ids": {"dtype": "int32", "strides": (1,)},
            "index_query": {"dtype": "bfloat16", "strides": (iq_row_stride, INDEX_HEAD_DIM, 1)},
            "raw_index_key": {"dtype": "bfloat16", "strides": (ik_row_stride, 1)},
        },
    )
    _assign_contiguous_pages(binding, [max_seq_len] * max_batch)

    # Mark logical pages 2 and 5 of req 4 as UNMAPPED (-1) in compressed_block_table!
    unmapped_pages = {2, 5}
    for lp in unmapped_pages:
        binding.compressed_block_table[4, lp] = -1
    unmapped_groups = {lp * PAGE_SIZE_GROUPS + off for lp in unmapped_pages for off in range(PAGE_SIZE_GROUPS)}

    # Populate non-zero bit-plane cache across mapped pages for req 0..4.
    hist_lens = [500, 2047, 2050, 2051, 2199]
    k_seqs = [
        (torch.randn((L, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
        for L in hist_lens
    ]
    rp_seqs = [torch.arange(L, dtype=torch.int64, device=device)[:, None] for L in hist_lens]

    # Helper to create strided Q/K views matching declared ABI.
    def _strided_qk(rows: int, k_data: torch.Tensor):
        iq_buf = torch.randn((rows, iq_row_stride), dtype=torch.bfloat16, device=device) * 0.5
        iq_view = iq_buf.as_strided((rows, INDEX_HEADS, INDEX_HEAD_DIM), (iq_row_stride, INDEX_HEAD_DIM, 1))
        ik_buf = torch.zeros((rows, ik_row_stride), dtype=torch.bfloat16, device=device)
        ik_view = ik_buf.as_strided((rows, INDEX_HEAD_DIM), (ik_row_stride, 1))
        ik_view.copy_(k_data)
        return iq_view, ik_view

    # Ingest in chunks of 64 via cache_only.
    for req_id, (k_seq, rp_seq) in enumerate(zip(k_seqs, rp_seqs, strict=True)):
        L = k_seq.shape[0]
        for s in range(0, L, 64):
            e = min(L, s + 64)
            cnt = e - s
            iq_v, ik_v = _strided_qk(cnt, k_seq[s:e])
            qsl = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
            qsl[req_id + 1 :] = cnt
            seql = torch.zeros((max_batch,), dtype=torch.int32, device=device)
            seql[req_id] = e
            isoindex.run(
                binding,
                query=torch.zeros((cnt, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
                index_query=iq_v,
                raw_index_key=ik_v,
                request_ids=torch.full((cnt,), req_id, dtype=torch.int32, device=device),
                query_positions=torch.arange(s, e, dtype=torch.int64, device=device),
                rope_positions=rp_seq[s:e],
                sequence_lengths=seql,
                query_start_loc=qsl,
                num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
                is_prefilling=torch.ones((max_batch,), dtype=torch.bool, device=device),
                cache_only=True,
            )

    # Test 1: Decode selector (rows=7, not divisible by 16) with valid per-request qsl covering:
    # - row 0 (req 0): G_b < 512 (pos=500 -> 125 groups + 1 tail token)
    # - row 1 (req 1): G_b == 512 exact (pos=2047 -> 512 groups + 0 tail)
    # - row 2 (req 2): G_b == 512 + 3 tail (pos=2050 -> 512 groups + 3 tail)
    # - row 3 (req 3): G_b == 513 (pos=2051 -> 513 groups, enters Pass1!)
    # - row 4 (req 4): unmapped pages (pos=2199 -> 550 groups, pages 2 & 5 unmapped)
    # - row 5, 6: padded sentinel rows (request_ids=-1, query_positions=-1)!
    rows = 7
    iq_v, ik_v = _strided_qk(rows, torch.zeros((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device))
    req_ids = torch.tensor([0, 1, 2, 3, 4, -1, -1], dtype=torch.int32, device=device)
    q_pos = torch.tensor([500, 2047, 2050, 2051, 2199, -1, -1], dtype=torch.int64, device=device)
    r_pos = torch.tensor([[500], [2047], [2050], [2051], [2199], [-1], [-1]], dtype=torch.int64, device=device)
    seql = torch.tensor([501, 2048, 2051, 2052, 2200], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device=device)
    isoindex.run(
        binding,
        query=torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2,
        index_query=iq_v,
        raw_index_key=ik_v,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((max_batch,), dtype=torch.bool, device=device),
        selection_only=True,
    )
    torch.cuda.synchronize(device)

    # Row 0 (G_b = 125, tail = 500): groups 0..124 then -1, tail [500, -1, -1].
    assert _selected_groups_from_positions(binding.selected_positions[0])[:125].tolist() == list(range(125))
    assert (binding.selected_positions[0, 500:2048] == -1).all()
    assert binding.selected_positions[0, 2048:2051].tolist() == [500, -1, -1]
    # Row 1 (G_b = 512, 0 tail): groups 0..511, tail [-1, -1, -1].
    assert _selected_groups_from_positions(binding.selected_positions[1]).tolist() == list(range(512))
    assert binding.selected_positions[1, 2048:2051].tolist() == [-1, -1, -1]
    # Row 2 (G_b = 512, 3 tail): groups 0..511, tail [2048, 2049, 2050].
    assert _selected_groups_from_positions(binding.selected_positions[2]).tolist() == list(range(512))
    assert binding.selected_positions[2, 2048:2051].tolist() == [2048, 2049, 2050]
    # Row 3 (G_b = 513): 512 unique valid groups in [0, 513), tail [-1, -1, -1].
    g3 = _selected_groups_from_positions(binding.selected_positions[3]).tolist()
    assert len(set(g3)) == 512 and all(0 <= g < 513 for g in g3)
    # Row 4 (req 4 with unmapped pages 2 and 5): ZERO unmapped groups selected!
    g4 = [g for g in _selected_groups_from_positions(binding.selected_positions[4]).tolist() if g >= 0]
    assert len(g4) == 550 - len(unmapped_groups)  # Only 486 mapped groups exist out of 550!
    assert not (set(g4) & unmapped_groups)
    # Rows 5 & 6 (padded sentinels): all -1.
    assert (binding.selected_positions[5] == -1).all()
    assert (binding.selected_positions[6] == -1).all()
    # Verify Binding.topk_group_ids matches selected_positions on every row.
    for row in range(rows):
        assert torch.equal(
            binding.topk_group_ids[row],
            _selected_groups_from_positions(binding.selected_positions[row]),
        )

    # Test 2: Prefill Pass1Quad path (rows=136 > 128) with unmapped pages on req 4!
    q_rows = 136
    iq_q, ik_q = _strided_qk(q_rows, torch.zeros((q_rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device))
    req_q = torch.full((q_rows,), 4, dtype=torch.int32, device=device)
    req_q[-2:] = -1
    pos_q = torch.full((q_rows,), 2199, dtype=torch.int64, device=device)
    pos_q[-2:] = -1
    qsl_q = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
    qsl_q[5] = q_rows - 2
    isoindex.run(
        binding,
        query=torch.zeros((q_rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
        index_query=iq_q,
        raw_index_key=ik_q,
        request_ids=req_q,
        query_positions=pos_q,
        rope_positions=pos_q[:, None],
        sequence_lengths=seql,
        query_start_loc=qsl_q,
        num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((max_batch,), dtype=torch.bool, device=device),
        selection_only=True,
    )
    torch.cuda.synchronize(device)
    for row in (0, 33, 67, 133):
        g_row = [g for g in _selected_groups_from_positions(binding.selected_positions[row]).tolist() if g >= 0]
        assert len(g_row) == 550 - len(unmapped_groups)
        assert not (set(g_row) & unmapped_groups)
    assert (binding.selected_positions[134] == -1).all()
    assert (binding.selected_positions[135] == -1).all()

    # Test 3: Deliberately misaligned query_start_loc must stay memcheck-safe (no OOB reads).
    bad_qsl = torch.tensor([0, 0, 0, 0, 0, 7], dtype=torch.int32, device=device)
    isoindex.run(
        binding,
        query=torch.zeros((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device),
        index_query=iq_v,
        raw_index_key=ik_v,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=bad_qsl,
        num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((max_batch,), dtype=torch.bool, device=device),
        cache_only=True,
    )
    torch.cuda.synchronize(device)


def test_sentinel_overrides_validation_and_alias_contracts():
    """Verify pre-sanitized iso_* parity and fail-closed validation/aliasing/alignment checks."""
    device = _require_isoindex_device()
    torch.manual_seed(404)

    caps = isoindex.Caps(
        device=device,
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=4,
        max_seq_len=2560,
        num_main_cache_pages=80,
        num_compressed_cache_pages=80,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, declaration = _build_binding(caps)
    _assign_contiguous_pages(binding, [2560, 2560, 2560, 2560])

    rows = 4
    query = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2
    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
    req_ids = torch.tensor([0, 1, -1, -1], dtype=torch.int64, device=device)
    q_pos = torch.tensor([10, 11, -1, -1], dtype=torch.int64, device=device)
    r_pos = q_pos[:, None].contiguous()
    seql = torch.tensor([11, 12, 0, 0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device)
    acc = torch.ones((4,), dtype=torch.int32, device=device)
    pref = torch.zeros((4,), dtype=torch.bool, device=device)

    out_auto = isoindex.run(
        binding,
        query=query,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    ).clone()
    sel_auto = binding.selected_positions[:rows].clone()

    iso_req = torch.tensor([0, 1, 4, 4], dtype=torch.int64, device=device)
    iso_pos = torch.tensor([10, 11, 0, 0], dtype=torch.int64, device=device)
    iso_seq = torch.tensor([11, 12, 0, 0, 0], dtype=torch.int32, device=device)
    iso_raw = torch.tensor([0, 1, 2, 3, -1], dtype=torch.int64, device=device)
    out_pre = isoindex.run(
        binding,
        query=query,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
        iso_request_ids=iso_req,
        iso_query_positions=iso_pos,
        iso_sequence_lengths=iso_seq,
        iso_raw_state_slot_ids=iso_raw,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(binding.selected_positions[:rows], sel_auto)
    assert torch.equal(out_pre, out_auto)

    # Partial iso_* overrides fail closed.
    with pytest.raises(ValueError, match="sentinel metadata overrides"):
        isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            iso_request_ids=iso_req,
        )

    # Missing iso_raw_state_slot_ids on hero_fused_decode fails closed.
    with pytest.raises(ValueError, match="iso_raw_state_slot_ids"):
        isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            iso_request_ids=iso_req,
            iso_query_positions=iso_pos,
            iso_sequence_lengths=iso_seq,
        )

    # Wrong dtype or short length fails closed.
    with pytest.raises((TypeError, ValueError)):
        isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            iso_request_ids=iso_req.to(torch.int32),
            iso_query_positions=iso_pos,
            iso_sequence_lengths=iso_seq,
            iso_raw_state_slot_ids=iso_raw,
        )
    with pytest.raises(ValueError, match="length at least"):
        isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            iso_request_ids=iso_req,
            iso_query_positions=iso_pos,
            iso_sequence_lengths=iso_seq[:4],
            iso_raw_state_slot_ids=iso_raw,
        )

    # Aliasing mutable output with read-only query fails closed.
    with pytest.raises(ValueError, match="overlap"):
        isoindex.run(
            binding,
            query=binding.output[:rows],
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        )

    # Overlapping/broadcast main_k_cache fails closed in bind().
    bad_main_k = binding.main_k_cache.as_strided(
        tuple(binding.main_k_cache.shape),
        (
            binding.main_k_cache.stride(0),
            0,
            binding.main_k_cache.stride(2),
            1,
        ),
    )
    with pytest.raises(ValueError, match="non-overlapping"):
        isoindex.bind(
            declaration,
            scratch=binding.scratch,
            main_k_cache=bad_main_k,
            main_v_cache=binding.main_v_cache,
            main_block_table=binding.main_block_table,
            isoindex_msb=binding.isoindex_msb,
            isoindex_lsb=binding.isoindex_lsb,
            isoindex_scale=binding.isoindex_scale,
            compressed_block_table=binding.compressed_block_table,
            raw_k_ring=binding.raw_k_ring,
            raw_logical_positions=binding.raw_logical_positions,
            raw_rope_positions=binding.raw_rope_positions,
            raw_interval_start_positions=binding.raw_interval_start_positions,
            raw_state_slot_ids=binding.raw_state_slot_ids,
            index_q_norm_weight=binding.index_q_norm_weight,
            index_k_norm_weight=binding.index_k_norm_weight,
            rope_cos=binding.rope_cos,
            rope_sin=binding.rope_sin,
            gauge=binding.gauge,
            tables=binding.tables,
            output=binding.output,
            selected_positions=binding.selected_positions,
        )

    # Misaligned isoindex_lsb fails closed in bind().
    unaligned_buf = torch.zeros(
        (binding.isoindex_lsb.numel() + 16,), dtype=torch.uint8, device=device
    )
    bad_lsb = unaligned_buf[1 : 1 + binding.isoindex_lsb.numel()].view_as(binding.isoindex_lsb)
    with pytest.raises(ValueError, match="8-byte aligned"):
        isoindex.bind(
            declaration,
            scratch=binding.scratch,
            main_k_cache=binding.main_k_cache,
            main_v_cache=binding.main_v_cache,
            main_block_table=binding.main_block_table,
            isoindex_msb=binding.isoindex_msb,
            isoindex_lsb=bad_lsb,
            isoindex_scale=binding.isoindex_scale,
            compressed_block_table=binding.compressed_block_table,
            raw_k_ring=binding.raw_k_ring,
            raw_logical_positions=binding.raw_logical_positions,
            raw_rope_positions=binding.raw_rope_positions,
            raw_interval_start_positions=binding.raw_interval_start_positions,
            raw_state_slot_ids=binding.raw_state_slot_ids,
            index_q_norm_weight=binding.index_q_norm_weight,
            index_k_norm_weight=binding.index_k_norm_weight,
            rope_cos=binding.rope_cos,
            rope_sin=binding.rope_sin,
            gauge=binding.gauge,
            tables=binding.tables,
            output=binding.output,
            selected_positions=binding.selected_positions,
        )


def test_execution_modes_and_stream_overlap():
    """Verify selection_only, select_groups + run_sharded_attention, and selection_stream overlap."""
    device = _require_isoindex_device()
    torch.manual_seed(505)

    caps = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=136,
        max_seq_len=2560,
        num_main_cache_pages=20,
        num_compressed_cache_pages=20,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, declaration = _build_binding(caps)
    _assign_contiguous_pages(binding, [2560])

    k_seq = (torch.randn((2400, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
    rp_seq = torch.arange(2400, dtype=torch.int64, device=device)[:, None]
    _populate_history_via_cache_only(binding, [k_seq[:2200]], [rp_seq[:2200]])

    for rows in (4, 136):
        query = (torch.randn((rows, caps.q_heads, caps.head_dim), device=device) * 0.25).to(torch.bfloat16)
        iq = (torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
        ik = k_seq[2200 : 2200 + rows]
        req_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
        q_pos = torch.arange(2200, 2200 + rows, dtype=torch.int64, device=device)
        r_pos = rp_seq[2200 : 2200 + rows]
        seql = torch.tensor([2200 + rows], dtype=torch.int32, device=device)
        qsl = torch.tensor([0, rows], dtype=torch.int32, device=device)
        acc = torch.ones((1,), dtype=torch.int32, device=device)
        pref = torch.ones((1,), dtype=torch.bool, device=device)

        # selection_only leaves output untouched.
        binding.output.fill_(7.0)
        res_sel = isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            selection_only=True,
        )
        assert res_sel is None
        assert bool((binding.output == 7.0).all().item())
        sel_after_run = binding.selected_positions[:rows].clone()

        # select_groups matches selected groups from run() and run_sharded_attention matches Stage 2.
        local_sel = isoindex.select_groups(
            binding,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
        )
        assert local_sel.group_ids.shape == (rows, BUDGET_GROUPS)
        assert local_sel.scores is None
        for r in (0, rows - 1):
            g_run = set(_selected_groups_from_positions(sel_after_run[r]).tolist())
            g_sel = set(local_sel.group_ids[r].tolist())
            assert g_run == g_sel

        out_sharded = isoindex.run_sharded_attention(
            binding,
            query=query,
            request_ids=req_ids,
            query_positions=q_pos,
        ).clone()
        out_full = isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        ).clone()
        torch.testing.assert_close(out_sharded, out_full, atol=1e-2, rtol=1e-2)

    # Stream-overlapped binding with selection_stream + index_ready event.
    sel_stream = torch.cuda.Stream(device=device)
    overlap_binding = isoindex.bind(
        declaration,
        scratch=binding.scratch,
        main_k_cache=binding.main_k_cache,
        main_v_cache=binding.main_v_cache,
        main_block_table=binding.main_block_table,
        isoindex_msb=binding.isoindex_msb,
        isoindex_lsb=binding.isoindex_lsb,
        isoindex_scale=binding.isoindex_scale,
        compressed_block_table=binding.compressed_block_table,
        raw_k_ring=binding.raw_k_ring,
        raw_logical_positions=binding.raw_logical_positions,
        raw_rope_positions=binding.raw_rope_positions,
        raw_interval_start_positions=binding.raw_interval_start_positions,
        raw_state_slot_ids=binding.raw_state_slot_ids,
        index_q_norm_weight=binding.index_q_norm_weight,
        index_k_norm_weight=binding.index_k_norm_weight,
        rope_cos=binding.rope_cos,
        rope_sin=binding.rope_sin,
        gauge=binding.gauge,
        tables=binding.tables,
        output=binding.output,
        selected_positions=binding.selected_positions,
        selection_stream=sel_stream,
    )
    rows = 4
    query = (torch.randn((rows, caps.q_heads, caps.head_dim), device=device) * 0.25).to(torch.bfloat16)
    iq = (torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
    ik = k_seq[2200 : 2200 + rows]
    req_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    q_pos = torch.arange(2200, 2200 + rows, dtype=torch.int64, device=device)
    r_pos = rp_seq[2200 : 2200 + rows]
    seql = torch.tensor([2200 + rows], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, rows], dtype=torch.int32, device=device)
    acc = torch.ones((1,), dtype=torch.int32, device=device)
    pref = torch.ones((1,), dtype=torch.bool, device=device)

    out_sync = isoindex.run(
        binding,
        query=query,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    ).clone()
    sel_sync = binding.selected_positions[:rows].clone()
    index_ready = torch.cuda.Event()
    index_ready.record(torch.cuda.current_stream(device))
    out_overlap = isoindex.run(
        overlap_binding,
        query=query,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
        index_ready=index_ready,
    ).clone()
    sel_overlap = overlap_binding.selected_positions[:rows].clone()
    torch.cuda.synchronize(device)
    for r in range(rows):
        assert sorted(sel_overlap[r].tolist()) == sorted(sel_sync[r].tolist())
    # Atomic candidate compaction may permute the top-512 order, causing <=1 BF16 ULP summation drift.
    torch.testing.assert_close(out_overlap, out_sync, atol=2e-3, rtol=2e-3)


def test_freeze_clear_caches_and_cuda_graph_replay():
    """Verify frozen session + clear_all_caches() execution and CUDA graph capture/replay parity."""
    device = _require_isoindex_device()
    torch.manual_seed(606)

    caps = isoindex.Caps(
        device=device,
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=4,
        max_seq_len=2560,
        num_main_cache_pages=80,
        num_compressed_cache_pages=80,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps, freeze_session=True)
    _assign_contiguous_pages(binding, [2560, 2560, 2560, 2560])

    # Populate distinct random bit-plane codes and scales, plus positive mean offset
    # in mu_k_nope and iq so every group has a strictly positive distinct score (no exact-zero ties).
    binding.isoindex_msb.random_(0, 256)
    binding.isoindex_lsb.random_(0, 256)
    binding.isoindex_scale.copy_(
        torch.empty_like(binding.isoindex_scale, dtype=torch.float32)
        .uniform_(0.2, 2.5)
        .to(torch.float16)
    )
    binding.gauge.mu_k_nope.fill_(0.5)

    # Clear process-local caches AFTER session.freeze()!
    # The prepared plan must retain and execute its compiled Triton + CuTeDSL executables
    # with zero recompilation and zero kernel-resolution-frozen errors.
    isoindex.clear_caches()
    evict_unretained(frozenset())

    rows = 4
    query = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.25
    iq = (torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.5 + 0.4).to(torch.bfloat16)
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
    req_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    q_pos = torch.tensor([2203, 2211, 100, 2207], dtype=torch.int64, device=device)
    r_pos = q_pos[:, None].contiguous()
    seql = torch.tensor([2204, 2212, 101, 2208], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
    acc = torch.ones((4,), dtype=torch.int32, device=device)
    pref = torch.zeros((4,), dtype=torch.bool, device=device)

    with kernel_resolution_guard("isoindex-frozen-test"):
        out_eager_1 = isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        ).clone()

        # Snapshot persistent cache state before graph capture so replay compares identical inputs.
        snap = (
            binding.isoindex_msb.clone(),
            binding.isoindex_lsb.clone(),
            binding.isoindex_scale.clone(),
            binding.raw_k_ring.clone(),
            binding.raw_logical_positions.clone(),
            binding.raw_rope_positions.clone(),
            binding.raw_interval_start_positions.clone(),
        )

        def _restore():
            for dst, src in zip(
                (
                    binding.isoindex_msb,
                    binding.isoindex_lsb,
                    binding.isoindex_scale,
                    binding.raw_k_ring,
                    binding.raw_logical_positions,
                    binding.raw_rope_positions,
                    binding.raw_interval_start_positions,
                ),
                snap,
                strict=True,
            ):
                dst.copy_(src)

        graph = torch.cuda.CUDAGraph()
        _resources().callback(graph.reset)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph):
            isoindex.run(
                binding,
                query=query,
                index_query=iq,
                raw_index_key=ik,
                request_ids=req_ids,
                query_positions=q_pos,
                rope_positions=r_pos,
                sequence_lengths=seql,
                query_start_loc=qsl,
                num_accepted_tokens=acc,
                is_prefilling=pref,
            )

        # Replay on mutated inputs and compare against eager run from identical initial state.
        query.copy_(torch.randn_like(query) * 0.25)
        iq.copy_((torch.randn_like(iq, dtype=torch.float32) * 0.5 + 0.4).to(torch.bfloat16))
        ik.copy_(torch.randn_like(ik) * 0.5)
        q_pos.copy_(torch.tensor([2207, 2215, 103, 2211], dtype=torch.int64, device=device))
        r_pos.copy_(q_pos[:, None])
        seql.copy_(torch.tensor([2208, 2216, 104, 2212], dtype=torch.int32, device=device))

        _restore()
        graph.replay()
        torch.cuda.synchronize(device)
        out_graph = binding.output[:rows].clone()
        sel_graph = binding.selected_positions[:rows].clone()

        _restore()
        out_eager_2 = isoindex.run(
            binding,
            query=query,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        ).clone()
        sel_eager_2 = binding.selected_positions[:rows].clone()
        torch.cuda.synchronize(device)

    assert torch.isfinite(out_eager_1).all()
    for r in range(rows):
        assert sorted(sel_graph[r].tolist()) == sorted(sel_eager_2[r].tolist())
    torch.testing.assert_close(out_graph, out_eager_2, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    ("kv_format", "kv_dtype", "selected_forward_fp8"),
    [
        ("nvfp4_4o6k", None, None),
        ("nvfp4_4o6kv", None, None),
        (None, torch.float8_e4m3fn, True),
    ],
)
def test_nvfp4_and_selected_forward_fp8_end_to_end(
    kv_format: str | None,
    kv_dtype: torch.dtype | None,
    selected_forward_fp8: bool | None,
):
    """Verify NVFP4 KV formats and selected_forward_fp8 execute cleanly end-to-end."""
    device = _require_isoindex_device()
    torch.manual_seed(601)

    caps = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        kv_dtype=kv_dtype,
        kv_format=kv_format,
        selected_forward_fp8=selected_forward_fp8,
    )
    binding, _, _ = _build_binding(caps)
    if binding.k_descale is not None and binding.v_descale is not None:
        binding.k_descale.fill_(0.5)
        binding.v_descale.fill_(2.0)
    _assign_contiguous_pages(binding, [2560, 2560])
    binding.isoindex_msb.random_(0, 256)
    binding.isoindex_lsb.random_(0, 256)
    binding.isoindex_scale.uniform_(0.3, 1.2)

    q_in = torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    req_ids = torch.tensor([0, 1], dtype=torch.int64, device=device)
    q_pos = torch.tensor([2203, 2207], dtype=torch.int64, device=device)
    out = isoindex.run(
        binding,
        query=q_in,
        index_query=torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device) * 0.5,
        raw_index_key=torch.randn((2, 128), dtype=torch.bfloat16, device=device) * 0.5,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=torch.tensor([[2203], [2207]], dtype=torch.int64, device=device),
        sequence_lengths=torch.tensor([2204, 2208], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((2,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((2,), dtype=torch.bool, device=device),
    )
    torch.cuda.synchronize(device)
    assert out is not None and out.shape == (2, 16, 256) and torch.isfinite(out).all()
    for r in range(2):
        assert torch.equal(
            binding.topk_group_ids[r],
            _selected_groups_from_positions(binding.selected_positions[r]),
        )
    if selected_forward_fp8:
        ref_out = _reference_stage2_bf16(
            binding, q_in, req_ids, q_pos, binding.selected_positions
        )
        torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)


def test_autotune_and_torch_compile_fullgraph(tmp_path):
    """Verify PreparationSession(autotune=True) and torch.compile(fullgraph=True) across entry points."""
    device = _require_isoindex_device()
    torch.manual_seed(602)

    caps = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps, autotune=True, cache_dir=tmp_path)
    _assign_contiguous_pages(binding, [2560, 2560])
    binding.isoindex_msb.random_(0, 256)
    binding.isoindex_lsb.random_(0, 256)

    @torch.compile(fullgraph=True)
    def compiled_run(q, iq, ik, req, pos, rp, seql, qsl, acc, pref):
        return isoindex.run(
            binding,
            query=q,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req,
            query_positions=pos,
            rope_positions=rp,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        )

    @torch.compile(fullgraph=True)
    def compiled_select(iq, req, pos, rp, seql):
        return isoindex.select_groups(
            binding,
            index_query=iq,
            request_ids=req,
            query_positions=pos,
            rope_positions=rp,
            sequence_lengths=seql,
        ).group_ids

    @torch.compile(fullgraph=True)
    def compiled_attn(q, req, pos):
        return isoindex.run_sharded_attention(
            binding, query=q, request_ids=req, query_positions=pos
        )

    q = torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device) * 0.2
    iq = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device) * 0.4
    ik = torch.randn((2, 128), dtype=torch.bfloat16, device=device) * 0.4
    req = torch.tensor([0, 1], dtype=torch.int64, device=device)
    pos = torch.tensor([2203, 2207], dtype=torch.int64, device=device)
    rp = pos[:, None].contiguous()
    seql = torch.tensor([2204, 2208], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    acc = torch.ones((2,), dtype=torch.int32, device=device)
    pref = torch.zeros((2,), dtype=torch.bool, device=device)

    out_run = compiled_run(q, iq, ik, req, pos, rp, seql, qsl, acc, pref)
    gids = compiled_select(iq, req, pos, rp, seql)
    out_attn = compiled_attn(q, req, pos)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_run).all()
    assert gids.shape == (2, BUDGET_GROUPS)
    assert torch.isfinite(out_attn).all()


def test_splits_wide_gqa_strided_rope_non_interleaved_and_spec_decode():
    """Verify fixed attention_splits, wide GQA (32:1), strided rope/raw slots,
    non-interleaved 3-axis MRoPE, and speculative decoding ring capacity + rollback."""
    device = _require_isoindex_device()
    torch.manual_seed(603)

    # 1. Fixed splits=16, wide GQA 32:1, strided rope_positions (3,1) and raw_state_slot_ids (2,).
    caps_wide = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=32,
        kv_heads=1,
        lsb_bits=4,
        single_token_per_request=True,
        attention_splits=16,
        kv_dtype=torch.bfloat16,
    )
    b_wide, _, _ = _build_binding(
        caps_wide,
        invocation_overrides={
            "rope_positions": {"dtype": "int64", "strides": (3, 1)},
            "raw_state_slot_ids": {"dtype": "int32", "strides": (2,)},
        },
    )
    _assign_contiguous_pages(b_wide, [2560, 2560])
    rp_buf = torch.tensor([[2203, 99, 88], [2207, 77, 66]], dtype=torch.int64, device=device)
    out_wide = isoindex.run(
        b_wide,
        query=torch.randn((2, 32, 256), dtype=torch.bfloat16, device=device) * 0.2,
        index_query=torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device) * 0.4,
        raw_index_key=torch.randn((2, 128), dtype=torch.bfloat16, device=device) * 0.4,
        request_ids=torch.tensor([0, 1], dtype=torch.int64, device=device),
        query_positions=torch.tensor([2203, 2207], dtype=torch.int64, device=device),
        rope_positions=rp_buf[:, :1],
        sequence_lengths=torch.tensor([2204, 2208], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((2,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((2,), dtype=torch.bool, device=device),
    )
    assert torch.isfinite(out_wide).all()

    # 2. Non-interleaved 3-axis MRoPE + speculative decoding (ring_cap=8, collapse_by_4=False) + rollback.
    caps_spec = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=16,
        max_seq_len=2560,
        num_main_cache_pages=24,
        num_compressed_cache_pages=24,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        max_speculative_tokens=3,
        position_axes=3,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=False,
        attention_splits=1,
        kv_dtype=torch.bfloat16,
    )
    assert caps_spec.raw_ring_capacity == 8
    b_spec, _, _ = _build_binding(caps_spec)
    _assign_contiguous_pages(b_spec, [2560])

    k_hist = (torch.randn((2198, INDEX_HEAD_DIM), device=device) * 0.3).to(torch.bfloat16)
    pos_h = torch.arange(2198, dtype=torch.int64, device=device)
    rp_hist = torch.stack([pos_h, (pos_h * 2) % 2560, (pos_h + 5) % 2560], dim=-1)
    _populate_history_via_cache_only(b_spec, [k_hist], [rp_hist])

    def _run_draft(k_draft: torch.Tensor):
        pos_d = torch.arange(2198, 2202, dtype=torch.int64, device=device)
        rp_d = torch.stack([pos_d, (pos_d * 2) % 2560, (pos_d + 5) % 2560], dim=-1)
        return isoindex.run(
            b_spec,
            query=torch.randn((4, 16, 256), dtype=torch.bfloat16, device=device) * 0.2,
            index_query=torch.randn((4, 4, 128), dtype=torch.bfloat16, device=device) * 0.4,
            raw_index_key=k_draft,
            request_ids=torch.zeros((4,), dtype=torch.int64, device=device),
            query_positions=pos_d,
            rope_positions=rp_d,
            sequence_lengths=torch.tensor([2202], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
            is_prefilling=torch.tensor([False], dtype=torch.bool, device=device),
        )

    out_draft1 = _run_draft(torch.full((4, 128), 3.0, dtype=torch.bfloat16, device=device))
    msb_before = b_spec.isoindex_msb.clone()
    out_draft2 = _run_draft(torch.full((4, 128), -2.0, dtype=torch.bfloat16, device=device))
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_draft1).all() and torch.isfinite(out_draft2).all()
    assert not torch.equal(msb_before, b_spec.isoindex_msb)


def test_workspace_limits_global_topk_fallback_and_large_rows():
    """Verify multi-slice prefill under small score_workspace_bytes, global-memory TopK
    fallback (N > TOPK_SMEM_CAP = 7168), and rows > _PREFILL_WORKSPACE_MAX_ROWS (4096)."""
    device = _require_isoindex_device()
    torch.manual_seed(604)

    # 1. Small score_workspace_bytes forcing multi-slice prefill (rows=144 > 128, q_blk=16 < rows).
    rows_small = 144
    caps_small = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_small,
        max_seq_len=2560,
        num_main_cache_pages=24,
        num_compressed_cache_pages=24,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        score_workspace_bytes=16 * 640 * 16,  # Fits 16 query rows per Pass1Quad slice
        kv_dtype=torch.bfloat16,
    )
    b_small, _, _ = _build_binding(caps_small)
    _assign_contiguous_pages(b_small, [2560])
    b_small.isoindex_msb.random_(0, 256)
    b_small.isoindex_lsb.random_(0, 256)
    pos_s = torch.arange(2200, 2200 + rows_small, dtype=torch.int64, device=device)
    iq_s = (torch.randn((rows_small, 4, 128), device=device) * 0.6 + 0.4).to(torch.bfloat16)
    isoindex.run(
        b_small,
        query=torch.randn((rows_small, 16, 256), dtype=torch.bfloat16, device=device) * 0.2,
        index_query=iq_s,
        raw_index_key=torch.randn((rows_small, 128), dtype=torch.bfloat16, device=device) * 0.2,
        request_ids=torch.zeros((rows_small,), dtype=torch.int64, device=device),
        query_positions=pos_s,
        rope_positions=pos_s[:, None],
        sequence_lengths=torch.tensor([2200 + rows_small], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, rows_small], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
        selection_only=True,
    )
    torch.cuda.synchronize(device)
    for row in (0, 15, 64, rows_small - 1):
        assert torch.equal(
            b_small.topk_group_ids[row],
            _selected_groups_from_positions(b_small.selected_positions[row]),
        )
    sel_small = isoindex.select_groups(
        b_small,
        index_query=iq_s,
        request_ids=torch.zeros((rows_small,), dtype=torch.int64, device=device),
        query_positions=pos_s,
        rope_positions=pos_s[:, None],
        sequence_lengths=torch.tensor([2200 + rows_small], dtype=torch.int32, device=device),
    )
    assert sel_small.group_ids.shape == (rows_small, BUDGET_GROUPS)

    # 2. Global-memory TopK fallback (N > TOPK_SMEM_CAP = 7168 candidates -> use_smem == 0).
    caps_big_n = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=2,
        max_seq_len=32768,
        num_main_cache_pages=256,
        num_compressed_cache_pages=256,
        q_heads=16,
        kv_heads=2,
        lsb_bits=2,
        z_param=5.0,
        single_token_per_request=False,
        kv_dtype=torch.bfloat16,
    )
    b_bign, _, _ = _build_binding(caps_big_n)
    _assign_contiguous_pages(b_bign, [32768])
    b_bign.isoindex_msb.fill_(0xFF)
    b_bign.isoindex_lsb.fill_(0x55)
    b_bign.isoindex_scale.fill_(1.0)
    iq_bn = torch.ones((2, 4, 128), dtype=torch.bfloat16, device=device)
    isoindex.run(
        b_bign,
        query=torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device) * 0.2,
        index_query=iq_bn,
        raw_index_key=torch.zeros((2, 128), dtype=torch.bfloat16, device=device),
        request_ids=torch.zeros((2,), dtype=torch.int64, device=device),
        query_positions=torch.tensor([32766, 32767], dtype=torch.int64, device=device),
        rope_positions=torch.tensor([[32766], [32767]], dtype=torch.int64, device=device),
        sequence_lengths=torch.tensor([32768], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
        selection_only=True,
    )
    torch.cuda.synchronize(device)
    for row in range(2):
        g = _selected_groups_from_positions(b_bign.selected_positions[row]).tolist()
        assert len(set(g)) == BUDGET_GROUPS and all(0 <= x < 8191 + row for x in g)
        assert torch.equal(
            b_bign.topk_group_ids[row],
            _selected_groups_from_positions(b_bign.selected_positions[row]),
        )

    # 3. rows > _PREFILL_WORKSPACE_MAX_ROWS (4096): verify chunked topk_group_ids & selected_positions.
    rows_xl = 4200
    caps_xl = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_xl,
        max_seq_len=4352,
        num_main_cache_pages=34,
        num_compressed_cache_pages=34,
        q_heads=16,
        kv_heads=2,
        lsb_bits=2,
        single_token_per_request=False,
        kv_dtype=torch.bfloat16,
    )
    b_xl, _, _ = _build_binding(caps_xl)
    _assign_contiguous_pages(b_xl, [4352])
    b_xl.isoindex_msb.random_(0, 256)
    b_xl.isoindex_lsb.random_(0, 256)
    pos_xl = torch.arange(rows_xl, dtype=torch.int64, device=device)
    isoindex.run(
        b_xl,
        query=torch.zeros((rows_xl, 16, 256), dtype=torch.bfloat16, device=device),
        index_query=torch.randn((rows_xl, 4, 128), dtype=torch.bfloat16, device=device) * 0.4,
        raw_index_key=torch.randn((rows_xl, 128), dtype=torch.bfloat16, device=device) * 0.4,
        request_ids=torch.zeros((rows_xl,), dtype=torch.int64, device=device),
        query_positions=pos_xl,
        rope_positions=pos_xl[:, None],
        sequence_lengths=torch.tensor([rows_xl], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, rows_xl], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
        selection_only=True,
    )
    torch.cuda.synchronize(device)
    for row in (0, 2048, 4095, 4096, rows_xl - 1):
        assert torch.equal(
            b_xl.topk_group_ids[row],
            _selected_groups_from_positions(b_xl.selected_positions[row]),
        )


def test_prefill_cuda_graph_transitions_and_select_groups_capture():
    """Verify CUDA graph capture/replay of Pass1Quad across G_b<=512 -> >512 + page unmapping,
    select_groups(return_scores=True) capture, and selection_stream overlap capture."""
    device = _require_isoindex_device()
    torch.manual_seed(605)

    rows = 136
    half_rows = rows // 2
    caps = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=rows,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        kv_dtype=torch.bfloat16,
    )
    b, _, _ = _build_binding(caps, freeze_session=False)
    _assign_contiguous_pages(b, [2560, 2560])
    b.isoindex_msb.random_(0, 256)
    b.isoindex_lsb.random_(0, 256)
    b.isoindex_scale.copy_(
        torch.linspace(0.25, 2.5, b.isoindex_scale.numel(), device=device)
        .view_as(b.isoindex_scale)
        .to(torch.float16)
    )

    q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    iq = (torch.randn((rows, 4, 128), device=device) * 0.6 + 0.6).to(torch.bfloat16)
    ik = torch.randn((rows, 128), dtype=torch.bfloat16, device=device) * 0.3
    req = torch.cat([
        torch.zeros(half_rows, dtype=torch.int64, device=device),
        torch.ones(half_rows, dtype=torch.int64, device=device),
    ])
    pos = torch.cat([
        torch.arange(100, 100 + half_rows, dtype=torch.int64, device=device),
        torch.arange(200, 200 + half_rows, dtype=torch.int64, device=device),
    ])
    rp = pos[:, None].contiguous()
    seql = torch.tensor([100 + half_rows, 200 + half_rows], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, half_rows, rows], dtype=torch.int32, device=device)
    acc = torch.ones((2,), dtype=torch.int32, device=device)
    pref = torch.ones((2,), dtype=torch.bool, device=device)

    with kernel_resolution_guard("isoindex-prefill-graph-test"):
        isoindex.run(
            b, query=q, index_query=iq, raw_index_key=ik, request_ids=req,
            query_positions=pos, rope_positions=rp, sequence_lengths=seql,
            query_start_loc=qsl, num_accepted_tokens=acc, is_prefilling=pref,
        )
        g_prefill = torch.cuda.CUDAGraph()
        _resources().callback(g_prefill.reset)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(g_prefill):
            isoindex.run(
                b, query=q, index_query=iq, raw_index_key=ik, request_ids=req,
                query_positions=pos, rope_positions=rp, sequence_lengths=seql,
                query_start_loc=qsl, num_accepted_tokens=acc, is_prefilling=pref,
            )

        pos.copy_(torch.cat([
            torch.arange(2200, 2200 + half_rows, dtype=torch.int64, device=device),
            torch.arange(2100, 2100 + half_rows, dtype=torch.int64, device=device),
        ]))
        rp.copy_(pos[:, None])
        seql.copy_(torch.tensor([2200 + half_rows, 2100 + half_rows], dtype=torch.int32, device=device))
        b.compressed_block_table[0, 0] = -1

        g_prefill.replay()
        torch.cuda.synchronize(device)
        out_g = b.output[:rows].clone()
        g0_sel = [x for x in _selected_groups_from_positions(b.selected_positions[0]).tolist() if x >= 0]
        assert len(g0_sel) == BUDGET_GROUPS
        assert not (set(g0_sel) & set(range(PAGE_SIZE_GROUPS)))
        assert torch.equal(b.topk_group_ids[0], _selected_groups_from_positions(b.selected_positions[0]))
        assert torch.isfinite(out_g).all()

        isoindex.select_groups(
            b, index_query=iq, request_ids=req, query_positions=pos,
            rope_positions=rp, sequence_lengths=seql, return_scores=True,
        )
        g_sel = torch.cuda.CUDAGraph()
        _resources().callback(g_sel.reset)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(g_sel):
            local_sel = isoindex.select_groups(
                b, index_query=iq, request_ids=req, query_positions=pos,
                rope_positions=rp, sequence_lengths=seql, return_scores=True,
            )
        g_sel.replay()
        torch.cuda.synchronize(device)
        assert local_sel.group_ids.shape == (rows, BUDGET_GROUPS)
        assert local_sel.scores is not None and local_sel.scores.shape == (rows, BUDGET_GROUPS)
        assert bool(torch.isfinite(local_sel.scores).all().item())
        assert float(local_sel.scores.max().item()) < 1e5
        g0_local = [x for x in local_sel.group_ids[0].tolist() if x >= 0]
        assert len(g0_local) == BUDGET_GROUPS
        assert not (set(g0_local) & set(range(PAGE_SIZE_GROUPS)))

    sel_stream = torch.cuda.Stream(device=device)
    caps_ov = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        kv_dtype=torch.bfloat16,
    )
    b_ov, _, _ = _build_binding(caps_ov, selection_stream=sel_stream, freeze_session=True)
    _assign_contiguous_pages(b_ov, [2560, 2560])
    q_ov = torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    iq_ov = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device) * 0.4
    ik_ov = torch.randn((2, 128), dtype=torch.bfloat16, device=device) * 0.4
    req_ov = torch.tensor([0, 1], dtype=torch.int64, device=device)
    pos_ov = torch.tensor([2203, 2207], dtype=torch.int64, device=device)
    rp_ov = pos_ov[:, None].contiguous()
    seql_ov = torch.tensor([2204, 2208], dtype=torch.int32, device=device)
    qsl_ov = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    acc_ov = torch.ones((2,), dtype=torch.int32, device=device)
    pref_ov = torch.zeros((2,), dtype=torch.bool, device=device)
    ready_ev = torch.cuda.Event()

    with kernel_resolution_guard("isoindex-prefill-graph-test"):
        ready_ev.record()
        isoindex.run(
            b_ov, query=q_ov, index_query=iq_ov, raw_index_key=ik_ov,
            request_ids=req_ov, query_positions=pos_ov, rope_positions=rp_ov,
            sequence_lengths=seql_ov, query_start_loc=qsl_ov,
            num_accepted_tokens=acc_ov, is_prefilling=pref_ov, index_ready=ready_ev,
        )
        g_ov = torch.cuda.CUDAGraph()
        _resources().callback(g_ov.reset)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(g_ov):
            ready_ev.record()
            isoindex.run(
                b_ov, query=q_ov, index_query=iq_ov, raw_index_key=ik_ov,
                request_ids=req_ov, query_positions=pos_ov, rope_positions=rp_ov,
                sequence_lengths=seql_ov, query_start_loc=qsl_ov,
                num_accepted_tokens=acc_ov, is_prefilling=pref_ov, index_ready=ready_ev,
            )
        g_ov.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(b_ov.output[:2]).all()


def test_hero_strided_qk_3axis_prefill_unaligned_lu_and_all_unmapped():
    """Cover hero decode native strided Q/K loads, non-interleaved 3-axis MRoPE
    in Pass1Quad prefill with recall parity, odd lu_stride scalar fallback in Filter(vec4),
    and 100% unmapped pages (N == 0)."""
    device = _require_isoindex_device()
    torch.manual_seed(607)

    # 1. Hero fused decode with strided index_query AND strided raw_index_key.
    iq_stride = INDEX_HEADS * INDEX_HEAD_DIM + 64
    ik_stride = INDEX_HEAD_DIM + 32
    caps_hero = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    b_hero, _, _ = _build_binding(
        caps_hero,
        invocation_overrides={
            "index_query": {"dtype": "bfloat16", "strides": (iq_stride, INDEX_HEAD_DIM, 1)},
            "raw_index_key": {"dtype": "bfloat16", "strides": (ik_stride, 1)},
        },
    )
    _assign_contiguous_pages(b_hero, [2560, 2560])
    hist_lens = [2199, 2195]  # Both close a group on the live hero decode step!
    k_seqs = []
    rp_seqs = []
    for L in hist_lens:
        ks = (torch.randn((L + 1, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
        sig = (torch.randn((INDEX_HEAD_DIM,), device=device) * 2.0).to(torch.bfloat16)
        for g in range(0, L // 4, 3):
            ks[g * 4 : g * 4 + 4] += sig
        k_seqs.append(ks)
        rp_seqs.append(torch.arange(L + 1, dtype=torch.int64, device=device)[:, None])
    _populate_history_sharing_caches(
        b_hero, [k_seqs[0][: hist_lens[0]], k_seqs[1][: hist_lens[1]]],
        [rp_seqs[0][: hist_lens[0]], rp_seqs[1][: hist_lens[1]]],
    )

    iq_buf = torch.randn((2, iq_stride), dtype=torch.bfloat16, device=device) * 0.6
    iq_strided = iq_buf.as_strided((2, INDEX_HEADS, INDEX_HEAD_DIM), (iq_stride, INDEX_HEAD_DIM, 1))
    ik_buf = torch.zeros((2, ik_stride), dtype=torch.bfloat16, device=device)
    ik_strided = ik_buf.as_strided((2, INDEX_HEAD_DIM), (ik_stride, 1))
    ik_strided[0].copy_(k_seqs[0][hist_lens[0]])
    ik_strided[1].copy_(k_seqs[1][hist_lens[1]])
    q_hero = torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    req_hero = torch.tensor([0, 1], dtype=torch.int64, device=device)
    pos_hero = torch.tensor(hist_lens, dtype=torch.int64, device=device)
    rp_hero = pos_hero[:, None].contiguous()
    seql_hero = torch.tensor([L + 1 for L in hist_lens], dtype=torch.int32, device=device)

    out_hero = isoindex.run(
        b_hero,
        query=q_hero,
        index_query=iq_strided,
        raw_index_key=ik_strided,
        request_ids=req_hero,
        query_positions=pos_hero,
        rope_positions=rp_hero,
        sequence_lengths=seql_hero,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((2,), dtype=torch.int32, device=device),
        is_prefilling=torch.zeros((2,), dtype=torch.bool, device=device),
    )
    torch.cuda.synchronize(device)
    for r in range(2):
        ref_sc = _ref_group_scores(
            q_raw=iq_strided[r],
            q_rope=rp_hero[r],
            k_raw_seq=k_seqs[r][: ((hist_lens[r] + 1) // 4) * 4],
            k_rope_seq=rp_seqs[r][: ((hist_lens[r] + 1) // 4) * 4],
            q_norm_w=b_hero.index_q_norm_weight,
            k_norm_w=b_hero.index_k_norm_weight,
            cos=b_hero.rope_cos,
            sin=b_hero.rope_sin,
            eps=caps_hero.rms_norm_eps,
            position_axes=1,
            mrope_sections=None,
            mrope_interleaved=False,
        )
        sel_g = _selected_groups_from_positions(b_hero.selected_positions[r])
        assert _recall_at_k(ref_sc, sel_g) >= 0.90
        assert torch.equal(b_hero.topk_group_ids[r], sel_g)
    ref_out_hero = _reference_stage2_bf16(
        b_hero, q_hero, req_hero, pos_hero, b_hero.selected_positions
    )
    torch.testing.assert_close(out_hero, ref_out_hero, atol=2.5e-2, rtol=2.5e-2)

    sel_hero = isoindex.select_groups(
        b_hero,
        index_query=iq_strided,
        request_ids=req_hero,
        query_positions=pos_hero,
        rope_positions=rp_hero,
        sequence_lengths=seql_hero,
    )
    for r in range(2):
        assert set(sel_hero.group_ids[r].tolist()) == set(
            _selected_groups_from_positions(b_hero.selected_positions[r]).tolist()
        )

    # 2. Non-interleaved 3-axis MRoPE in Pass1Quad prefill (rows = 136 > 128) with
    # odd max_groups = 641 (max_seq_len = 2564 -> non-16B-aligned lu_stride in Filter(vec4))!
    max_seq_odd = 2564  # max_groups = 641 (odd -> exercises unaligned scalar Filter(vec4) branch)
    rows_pref = 136
    n_pages_odd = math.ceil(max_seq_odd / PAGE_TOKENS)
    caps_3ax = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_pref,
        max_seq_len=max_seq_odd,
        num_main_cache_pages=n_pages_odd,
        num_compressed_cache_pages=n_pages_odd,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=3,
        mrope_sections=(10, 12, 10),
        mrope_interleaved=False,
        kv_dtype=torch.bfloat16,
    )
    assert caps_3ax.max_groups == 641
    b_3ax, _, _ = _build_binding(caps_3ax)
    _assign_contiguous_pages(b_3ax, [max_seq_odd])

    hist_3 = 2200
    k_3 = (torch.randn((hist_3 + rows_pref, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
    sig3 = (torch.randn((INDEX_HEAD_DIM,), device=device) * 2.0).to(torch.bfloat16)
    for g in range(0, hist_3 // 4, 3):
        k_3[g * 4 : g * 4 + 4] += sig3
    p_all = torch.arange(hist_3 + rows_pref, dtype=torch.int64, device=device)
    rp_3 = torch.stack([p_all, (p_all * 3) % max_seq_odd, (p_all + 11) % max_seq_odd], dim=-1)
    _populate_history_via_cache_only(b_3ax, [k_3[:hist_3]], [rp_3[:hist_3]])

    iq_3 = (torch.randn((rows_pref, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.6).to(torch.bfloat16)
    q_3 = (torch.randn((rows_pref, 16, 256), device=device) * 0.25).to(torch.bfloat16)
    req_3 = torch.zeros((rows_pref,), dtype=torch.int64, device=device)
    pos_3 = torch.arange(hist_3, hist_3 + rows_pref, dtype=torch.int64, device=device)
    seql_3 = torch.tensor([hist_3 + rows_pref], dtype=torch.int32, device=device)
    out_3 = isoindex.run(
        b_3ax,
        query=q_3,
        index_query=iq_3,
        raw_index_key=k_3[hist_3 : hist_3 + rows_pref],
        request_ids=req_3,
        query_positions=pos_3,
        rope_positions=rp_3[hist_3 : hist_3 + rows_pref],
        sequence_lengths=seql_3,
        query_start_loc=torch.tensor([0, rows_pref], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
    )
    torch.cuda.synchronize(device)
    for row in (0, 1, 37, rows_pref - 1):
        n_g = (int(pos_3[row].item()) + 1) // 4
        ref_sc = _ref_group_scores(
            q_raw=iq_3[row],
            q_rope=rp_3[hist_3 + row],
            k_raw_seq=k_3[: n_g * 4],
            k_rope_seq=rp_3[: n_g * 4],
            q_norm_w=b_3ax.index_q_norm_weight,
            k_norm_w=b_3ax.index_k_norm_weight,
            cos=b_3ax.rope_cos,
            sin=b_3ax.rope_sin,
            eps=caps_3ax.rms_norm_eps,
            position_axes=3,
            mrope_sections=(10, 12, 10),
            mrope_interleaved=False,
        )
        sel_g = _selected_groups_from_positions(b_3ax.selected_positions[row])
        assert _recall_at_k(ref_sc, sel_g) >= 0.90
        assert torch.equal(b_3ax.topk_group_ids[row], sel_g)
    ref_out_3 = _reference_stage2_bf16(b_3ax, q_3, req_3, pos_3, b_3ax.selected_positions)
    torch.testing.assert_close(out_3, ref_out_3, atol=2.5e-2, rtol=2.5e-2)

    sel_3 = isoindex.select_groups(
        b_3ax,
        index_query=iq_3,
        request_ids=req_3,
        query_positions=pos_3,
        rope_positions=rp_3[hist_3 : hist_3 + rows_pref],
        sequence_lengths=seql_3,
    )
    sel_3_ids_a = sel_3.group_ids.clone()
    sel_3_b = isoindex.select_groups(
        b_3ax,
        index_query=iq_3,
        request_ids=req_3,
        query_positions=pos_3,
        rope_positions=rp_3[hist_3 : hist_3 + rows_pref],
        sequence_lengths=seql_3,
    )
    torch.cuda.synchronize(device)
    for row in range(rows_pref):
        expected_set = set(_selected_groups_from_positions(b_3ax.selected_positions[row]).tolist())
        assert set(sel_3_ids_a[row].tolist()) == expected_set
        assert set(sel_3_b.group_ids[row].tolist()) == expected_set

    # 3. 100% unmapped compressed pages (G_b > 512, N == 0) across both decode and prefill paths.
    b_3ax.compressed_block_table.fill_(-1)
    for n_rows in (2, rows_pref):
        isoindex.run(
            b_3ax,
            query=q_3[:n_rows],
            index_query=iq_3[:n_rows],
            raw_index_key=k_3[hist_3 : hist_3 + n_rows],
            request_ids=req_3[:n_rows],
            query_positions=pos_3[:n_rows],
            rope_positions=rp_3[hist_3 : hist_3 + n_rows],
            sequence_lengths=seql_3,
            query_start_loc=torch.tensor([0, n_rows], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
            is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
            selection_only=True,
        )
        torch.cuda.synchronize(device)
        assert bool((b_3ax.topk_group_ids[:n_rows] == -1).all().item())
        assert bool((b_3ax.selected_positions[:n_rows, :2048] == -1).all().item())


def test_zero_score_bin0_size1_strided_extract_and_stage2_over_4096_rows():
    """Cover bin-0 all-zero/negative scores (decode + prefill), size-1 strided
    raw_state_slot_ids/rope_positions in extract_completed_groups (do_not_specialize),
    and full Stage-2 attention spanning 4096 direct + split tail rows."""
    device = _require_isoindex_device()
    torch.manual_seed(613)

    # 1. All-zero/negative dot-product scores (bin-0 edge case with G_b > 512).
    rows_z = 136
    caps_z = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_z,
        max_seq_len=2560,
        num_main_cache_pages=20,
        num_compressed_cache_pages=20,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    b_z, _, _ = _build_binding(caps_z)
    _assign_contiguous_pages(b_z, [2560])
    hist_z = 2200
    k_z = (torch.randn((hist_z + rows_z, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
    rp_z = torch.arange(hist_z + rows_z, dtype=torch.int64, device=device)[:, None]
    _populate_history_via_cache_only(b_z, [k_z[:hist_z]], [rp_z[:hist_z]])

    iq_zero = torch.zeros((rows_z, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
    q_z = torch.randn((rows_z, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    req_z = torch.zeros((rows_z,), dtype=torch.int64, device=device)
    pos_z = torch.arange(hist_z, hist_z + rows_z, dtype=torch.int64, device=device)
    seql_z = torch.tensor([hist_z + rows_z], dtype=torch.int32, device=device)
    for n_rows in (2, rows_z):
        isoindex.run(
            b_z,
            query=q_z[:n_rows],
            index_query=iq_zero[:n_rows],
            raw_index_key=k_z[hist_z : hist_z + n_rows],
            request_ids=req_z[:n_rows],
            query_positions=pos_z[:n_rows],
            rope_positions=rp_z[hist_z : hist_z + n_rows],
            sequence_lengths=seql_z,
            query_start_loc=torch.tensor([0, n_rows], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
            is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
            selection_only=True,
        )
        torch.cuda.synchronize(device)
        for row in (0, n_rows - 1):
            n_g = (int(pos_z[row].item()) + 1) // 4
            sel_g = _selected_groups_from_positions(b_z.selected_positions[row])
            assert sel_g.numel() == 512
            assert int(sel_g.min().item()) >= 0
            assert int(sel_g.max().item()) < n_g
            assert len(set(sel_g.tolist())) == 512
            assert torch.equal(b_z.topk_group_ids[row], sel_g)

    # 2. Size-1 strided raw_state_slot_ids & rope_positions on extract_completed_groups
    #    (compiled with canonical stride 1, invoked with stride > 1).
    caps_s1 = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=1,
        max_seq_len=256,
        num_main_cache_pages=2,
        num_compressed_cache_pages=2,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    b_s1_base, _, decl_s1 = _build_binding(caps_s1)
    slot_buf = torch.tensor([0, -1, -1, -1], dtype=torch.int64, device=device)
    strided_slots = slot_buf.as_strided((1,), (4,))
    b_s1 = isoindex.bind(
        decl_s1,
        scratch=b_s1_base.scratch,
        main_k_cache=b_s1_base.main_k_cache,
        main_v_cache=b_s1_base.main_v_cache,
        main_block_table=b_s1_base.main_block_table,
        isoindex_msb=b_s1_base.isoindex_msb,
        isoindex_lsb=b_s1_base.isoindex_lsb,
        isoindex_scale=b_s1_base.isoindex_scale,
        compressed_block_table=b_s1_base.compressed_block_table,
        raw_k_ring=b_s1_base.raw_k_ring,
        raw_logical_positions=b_s1_base.raw_logical_positions,
        raw_rope_positions=b_s1_base.raw_rope_positions,
        raw_interval_start_positions=b_s1_base.raw_interval_start_positions,
        raw_state_slot_ids=strided_slots,
        index_q_norm_weight=b_s1_base.index_q_norm_weight,
        index_k_norm_weight=b_s1_base.index_k_norm_weight,
        rope_cos=b_s1_base.rope_cos,
        rope_sin=b_s1_base.rope_sin,
        gauge=b_s1_base.gauge,
        tables=b_s1_base.tables,
        output=b_s1_base.output,
        selected_positions=b_s1_base.selected_positions,
    )
    _assign_contiguous_pages(b_s1, [256])
    b_s1.isoindex_scale.zero_()
    k_s1 = (torch.randn((4, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
    for t in range(4):
        rp_buf = torch.full((16,), -99, dtype=torch.int64, device=device)
        rp_buf[0] = t
        rp_strided = rp_buf.as_strided((1, 1), (8, 2))
        isoindex.run(
            b_s1,
            query=torch.zeros((1, 16, 256), dtype=torch.bfloat16, device=device),
            index_query=torch.zeros((1, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
            raw_index_key=k_s1[t : t + 1],
            request_ids=torch.zeros((1,), dtype=torch.int64, device=device),
            query_positions=torch.tensor([t], dtype=torch.int64, device=device),
            rope_positions=rp_strided,
            sequence_lengths=torch.tensor([t + 1], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
            is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
            cache_only=True,
        )
    torch.cuda.synchronize(device)
    assert float(b_s1.isoindex_scale[0, 0].item()) > 0.0

    # 3. Full Stage-2 attention with rows = 4100 (4096 direct chunk + 4-row split tail).
    rows_xl = 4100
    max_seq_xl = 4224
    n_pages_xl = math.ceil(max_seq_xl / PAGE_TOKENS)
    caps_xl = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_xl,
        max_seq_len=max_seq_xl,
        num_main_cache_pages=n_pages_xl,
        num_compressed_cache_pages=n_pages_xl,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    b_xl, _, _ = _build_binding(caps_xl)
    _assign_contiguous_pages(b_xl, [max_seq_xl])
    q_xl = (torch.randn((rows_xl, 16, 256), device=device) * 0.25).to(torch.bfloat16)
    iq_xl = (torch.randn((rows_xl, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
    k_xl = (torch.randn((rows_xl, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
    req_xl = torch.zeros((rows_xl,), dtype=torch.int64, device=device)
    pos_xl = torch.arange(rows_xl, dtype=torch.int64, device=device)
    rp_xl = pos_xl[:, None].contiguous()
    seql_xl = torch.tensor([rows_xl], dtype=torch.int32, device=device)
    out_xl = isoindex.run(
        b_xl,
        query=q_xl,
        index_query=iq_xl,
        raw_index_key=k_xl,
        request_ids=req_xl,
        query_positions=pos_xl,
        rope_positions=rp_xl,
        sequence_lengths=seql_xl,
        query_start_loc=torch.tensor([0, rows_xl], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.ones((1,), dtype=torch.bool, device=device),
    )
    torch.cuda.synchronize(device)
    assert out_xl.shape == (rows_xl, 16, 256)
    assert bool(torch.isfinite(out_xl).all().item())
    # Verify sampled rows from both the 4096-row direct chunk and the 4-row split tail.
    sample_idx = torch.tensor([0, 2048, 4095, 4096, 4097, 4099], dtype=torch.int64, device=device)
    ref_xl = _reference_stage2_bf16(
        b_xl,
        q_xl[sample_idx],
        req_xl[sample_idx],
        pos_xl[sample_idx],
        b_xl.selected_positions[sample_idx],
    )
    torch.testing.assert_close(out_xl[sample_idx], ref_xl, atol=2.5e-2, rtol=2.5e-2)


def test_select_groups_return_scores_and_chunked_decode():
    """Verify exact comparable scores from select_groups(return_scores=True) across short
    (G_b <= 512) and long (G_b > 512) sequences, plus chunked decode selector for rows <= 128."""
    device = _require_isoindex_device()
    torch.manual_seed(709)

    max_seq_len = 4096  # 1,024 groups (32 pages)
    n_pages = math.ceil(max_seq_len / PAGE_TOKENS)
    # Tight score_workspace_bytes forces multi-chunk row execution inside select_positions_cutedsl
    # even at rows = 80 <= 128.
    caps = isoindex.Caps(
        device=device,
        max_batch=3,
        max_raw_state_slots=3,
        max_q_rows=80,
        max_seq_len=max_seq_len,
        num_main_cache_pages=3 * n_pages,
        num_compressed_cache_pages=3 * n_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
        score_workspace_bytes=16 * (max_seq_len // 4) * 16,  # 16 rows per decode chunk
    )
    iq_row_stride = INDEX_HEADS * INDEX_HEAD_DIM + 128
    binding, _, _ = _build_binding(
        caps,
        invocation_overrides={
            "index_query": {"dtype": "bfloat16", "strides": (iq_row_stride, INDEX_HEAD_DIM, 1)},
        },
    )
    _assign_contiguous_pages(binding, [max_seq_len, max_seq_len, max_seq_len])

    # Req 0: 3,200 tokens (800 groups > 512); Req 1: 1,280 tokens (320 groups <= 512); Req 2: empty (0 groups).
    hist_lens = [3200, 1280, 0]
    k_seqs = []
    rp_seqs = []
    for L in hist_lens:
        ks = (torch.randn((L, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
        sig = (torch.randn((INDEX_HEAD_DIM,), device=device) * 2.0).to(torch.bfloat16)
        for g in range(0, L // 4, 5):
            ks[g * 4 : g * 4 + 4] += sig
        k_seqs.append(ks)
        rp_seqs.append(torch.arange(L, dtype=torch.int64, device=device)[:, None])
    _populate_history_via_cache_only(binding, k_seqs, rp_seqs)

    rows = 80
    iq_buf = torch.randn((rows, iq_row_stride), dtype=torch.bfloat16, device=device) * 0.6
    iq = iq_buf[:, : INDEX_HEADS * INDEX_HEAD_DIM].view(rows, INDEX_HEADS, INDEX_HEAD_DIM)
    req_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    req_ids[30:60] = 1
    req_ids[60:70] = 2
    req_ids[70:] = -1
    q_pos = torch.full((rows,), 3199, dtype=torch.int64, device=device)
    q_pos[30:60] = 1279
    q_pos[60:70] = 0
    q_pos[70:] = -1
    r_pos = q_pos.clamp_min(0)[:, None].contiguous()
    seql = torch.tensor(hist_lens, dtype=torch.int32, device=device)

    sel = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=True,
    )
    torch.cuda.synchronize(device)
    assert sel.scores is not None
    assert sel.group_ids.shape == (rows, BUDGET_GROUPS)
    assert sel.scores.shape == (rows, BUDGET_GROUPS)
    assert bool(torch.isfinite(sel.scores).all().item())
    # No 1e6 Certain sentinel bias may leak into comparable scores.
    assert float(sel.scores.max().item()) < 1e5

    # Long row (G_b = 800 > 512): 512 valid distinct groups with close score match vs exact BF16 reference.
    for row in (0, 29):
        ref_sc = _ref_group_scores(
            q_raw=iq[row],
            q_rope=r_pos[row],
            k_raw_seq=k_seqs[0],
            k_rope_seq=rp_seqs[0],
            q_norm_w=binding.index_q_norm_weight,
            k_norm_w=binding.index_k_norm_weight,
            cos=binding.rope_cos,
            sin=binding.rope_sin,
            eps=caps.rms_norm_eps,
            position_axes=1,
            mrope_sections=None,
            mrope_interleaved=False,
        )
        gids = sel.group_ids[row]
        assert bool((gids >= 0).all().item())
        assert _recall_at_k(ref_sc, gids) >= 0.90
        torch.testing.assert_close(sel.scores[row], ref_sc[gids.long()], atol=0.35, rtol=0.08)

    # Short row (G_b = 320 <= 512): all 320 groups scored and returned, padded tail == -1 / 0.0.
    for row in (30, 59):
        ref_sc = _ref_group_scores(
            q_raw=iq[row],
            q_rope=r_pos[row],
            k_raw_seq=k_seqs[1],
            k_rope_seq=rp_seqs[1],
            q_norm_w=binding.index_q_norm_weight,
            k_norm_w=binding.index_k_norm_weight,
            cos=binding.rope_cos,
            sin=binding.rope_sin,
            eps=caps.rms_norm_eps,
            position_axes=1,
            mrope_sections=None,
            mrope_interleaved=False,
        )
        gids = sel.group_ids[row]
        valid = gids >= 0
        assert int(valid.sum().item()) == 320
        assert set(gids[valid].tolist()) == set(range(320))
        torch.testing.assert_close(sel.scores[row, valid], ref_sc[gids[valid].long()], atol=0.35, rtol=0.08)
        assert bool((sel.scores[row, ~valid] == 0.0).all().item())

    # Empty and inactive rows produce all -1 group IDs and 0.0 scores.
    for row in (60, 75):
        assert bool((sel.group_ids[row] == -1).all().item())
        assert bool((sel.scores[row] == 0.0).all().item())


def test_select_groups_return_scores_prefill_compile_and_capped_certain_preservation():
    """Verify select_groups(return_scores=True) on:
    1. Pass1Quad prefill (rows > 128) + torch.compile(fullgraph=True) parity.
    2. Capped per-row candidate buffers (G_b > max_cands = 32,768) under a bin-0 survivor
       flood (tau_lo == 0.0), proving late high-score Certain groups are never dropped."""
    device = _require_isoindex_device()
    torch.manual_seed(719)

    # 1. Prefill Pass1Quad + torch.compile(fullgraph=True) with return_scores=True.
    rows_pref = 136
    max_seq_pref = 3072
    n_pages_pref = math.ceil(max_seq_pref / PAGE_TOKENS)
    caps_pref = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows_pref,
        max_seq_len=max_seq_pref,
        num_main_cache_pages=n_pages_pref,
        num_compressed_cache_pages=n_pages_pref,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    b_pref, _, _ = _build_binding(caps_pref)
    _assign_contiguous_pages(b_pref, [max_seq_pref])
    hist_pref = 2400
    k_pref = (torch.randn((hist_pref, INDEX_HEAD_DIM), device=device) * 0.4).to(torch.bfloat16)
    sig = (torch.randn((INDEX_HEAD_DIM,), device=device) * 2.0).to(torch.bfloat16)
    for g in range(0, hist_pref // 4, 5):
        k_pref[g * 4 : g * 4 + 4] += sig
    rp_pref = torch.arange(hist_pref, dtype=torch.int64, device=device)[:, None]
    _populate_history_via_cache_only(b_pref, [k_pref], [rp_pref])

    iq_pref = (torch.randn((rows_pref, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.6).to(torch.bfloat16)
    req_pref = torch.zeros((rows_pref,), dtype=torch.int64, device=device)
    pos_pref = torch.full((rows_pref,), hist_pref - 1, dtype=torch.int64, device=device)
    rpos_pref = pos_pref[:, None].contiguous()
    seql_pref = torch.tensor([hist_pref], dtype=torch.int32, device=device)

    sel_eager = isoindex.select_groups(
        b_pref,
        index_query=iq_pref,
        request_ids=req_pref,
        query_positions=pos_pref,
        rope_positions=rpos_pref,
        sequence_lengths=seql_pref,
        return_scores=True,
    )
    assert sel_eager.scores is not None
    eager_ids = sel_eager.group_ids.clone()
    eager_scores = sel_eager.scores.clone()

    for row in (0, rows_pref - 1):
        ref_sc = _ref_group_scores(
            q_raw=iq_pref[row],
            q_rope=rpos_pref[row],
            k_raw_seq=k_pref,
            k_rope_seq=rp_pref,
            q_norm_w=b_pref.index_q_norm_weight,
            k_norm_w=b_pref.index_k_norm_weight,
            cos=b_pref.rope_cos,
            sin=b_pref.rope_sin,
            eps=caps_pref.rms_norm_eps,
            position_axes=1,
            mrope_sections=None,
            mrope_interleaved=False,
        )
        assert _recall_at_k(ref_sc, eager_ids[row]) >= 0.90
        torch.testing.assert_close(eager_scores[row], ref_sc[eager_ids[row].long()], atol=0.35, rtol=0.08)

    def _compiled_select_scores(iq_t, req_t, pos_t, rp_t, seql_t):
        out = isoindex.select_groups(
            b_pref,
            index_query=iq_t,
            request_ids=req_t,
            query_positions=pos_t,
            rope_positions=rp_t,
            sequence_lengths=seql_t,
            return_scores=True,
        )
        assert out.scores is not None
        return out.group_ids.clone(), out.scores.clone()

    compiled_fn = torch.compile(_compiled_select_scores, fullgraph=True)
    comp_ids, comp_scores = compiled_fn(iq_pref, req_pref, pos_pref, rpos_pref, seql_pref)
    torch.cuda.synchronize(device)
    for row in (0, rows_pref - 1):
        assert set(comp_ids[row].tolist()) == set(eager_ids[row].tolist())
        torch.testing.assert_close(
            torch.sort(comp_scores[row]).values,
            torch.sort(eager_scores[row]).values,
            atol=1e-5,
            rtol=1e-5,
        )

    # 2. Capped candidate arrays (max_groups=65536, max_cands_per_row=32768) under a
    #    sparse needle-in-a-haystack where 39,990 background groups clamp to 0 (tau_lo=0.0)
    #    and 10 high-score Certain needles sit at indices 39,980..39,989 (> 32,768).
    max_seq_cap = 262144  # 65,536 groups, 2,048 compressed pages
    n_pages_cap = math.ceil(max_seq_cap / PAGE_TOKENS)
    caps_cap = isoindex.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=136,
        max_seq_len=max_seq_cap,
        num_main_cache_pages=n_pages_cap,
        num_compressed_cache_pages=n_pages_cap,
        q_heads=16,
        kv_heads=2,
        lsb_bits=2,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.float8_e4m3fn,
        score_workspace_bytes=32 << 20,  # Forces max_cands_per_row = 32,768 < 65,536
    )
    gauge_id = build_identity_gauge(device)
    b_cap, _, _ = _build_binding(caps_cap, gauge=gauge_id)
    assert b_cap.state._layout.max_cands_per_row == 32768
    _assign_contiguous_pages(b_cap, [max_seq_cap])
    b_cap.index_q_norm_weight.zero_()

    # Background: all-negative quantized keys (msb=0x00, lsb=0x00, scale=1.0) -> ReLU score = 0.0.
    b_cap.isoindex_msb.zero_()
    b_cap.isoindex_lsb.zero_()
    b_cap.isoindex_scale.fill_(1.0)
    # Plant 10 strongly positive Certain needle groups well past max_cands=32,768.
    needle_groups = list(range(39980, 39990))
    for g in needle_groups:
        b_cap.isoindex_msb[g // PAGE_SIZE_GROUPS, g % PAGE_SIZE_GROUPS].fill_(0xFF)
        b_cap.isoindex_lsb[g // PAGE_SIZE_GROUPS, g % PAGE_SIZE_GROUPS].fill_(0xFF)
        b_cap.isoindex_scale[g // PAGE_SIZE_GROUPS, g % PAGE_SIZE_GROUPS] = 4.0

    # At rope_pos=0 (cos=1, sin=0) with identity gauge and q_norm_w=0, a query nonzero only
    # in dim 0 with sign rad128[0] maps via FWHT-128 to a uniform strictly positive q_tilde.
    q_sign = float(gauge_id.rad128[0].item())
    active_toks = 40000 * COMPRESS_RATIO
    for n_rows in (4, 136):
        iq_cap = torch.zeros((n_rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        iq_cap[:, :, 0] = 10.0 * q_sign
        sel_cap = isoindex.select_groups(
            b_cap,
            index_query=iq_cap,
            request_ids=torch.zeros((n_rows,), dtype=torch.int64, device=device),
            query_positions=torch.full((n_rows,), active_toks - 1, dtype=torch.int64, device=device),
            rope_positions=torch.zeros((n_rows, 1), dtype=torch.int64, device=device),
            sequence_lengths=torch.tensor([active_toks], dtype=torch.int32, device=device),
            return_scores=True,
        )
        torch.cuda.synchronize(device)
        assert sel_cap.scores is not None
        for row in (0, n_rows - 1):
            g_set = set(sel_cap.group_ids[row].tolist())
            assert set(needle_groups).issubset(g_set), (
                f"Certain needle groups dropped under survivor flood (n_rows={n_rows}, row={row})"
            )
            needle_mask = torch.tensor(
                [int(g) in needle_groups for g in sel_cap.group_ids[row].tolist()],
                device=device,
            )
            assert float(sel_cap.scores[row, needle_mask].min().item()) > 10.0
            assert float(sel_cap.scores[row, ~needle_mask].max().item()) == 0.0


def test_commit_and_select_groups_sharded_parity():
    """Verify commit_and_select_groups matches cache_only + select_groups with separate full/half block tables."""
    device = _require_isoindex_device()
    torch.manual_seed(2027)

    max_batch = 2
    full_seq_len = 6144  # 48 pages -> 24 striped pages per TP2 rank
    half_seq_len = full_seq_len // 2
    total_pages = max_batch * (full_seq_len // PAGE_TOKENS)

    # Full-table plan for reference cache_only commit.
    full_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=full_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    # Half-table single-token plan for fused commit_and_select_groups (mirrors TP2 group-split).
    half_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=half_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )

    gauge = build_identity_gauge(device)
    b_ref_full, _, _ = _build_binding(full_caps, gauge=gauge)
    _assign_contiguous_pages(b_ref_full, [full_seq_len, full_seq_len])

    # Req 0 closes group 1279 on token 5119 (5120 % 4 == 0); Req 1 is non-closing at token 5000.
    hist_lens = [5119, 5000]
    k_seqs = [
        (torch.randn((L + 1, INDEX_HEAD_DIM), device=device) * 0.5).to(torch.bfloat16)
        for L in hist_lens
    ]
    rp_seqs = [
        torch.arange(L + 1, dtype=torch.int64, device=device)[:, None].contiguous()
        for L in hist_lens
    ]
    _populate_history_via_cache_only(
        b_ref_full,
        [k_seqs[0][: hist_lens[0]], k_seqs[1][: hist_lens[1]]],
        [rp_seqs[0][: hist_lens[0]], rp_seqs[1][: hist_lens[1]]],
    )

    # Clone cache state for the fused path so both start from identical history.
    b_fused, _, _ = _build_binding(half_caps, gauge=gauge)
    b_fused.isoindex_msb.copy_(b_ref_full.isoindex_msb)
    b_fused.isoindex_lsb.copy_(b_ref_full.isoindex_lsb)
    b_fused.isoindex_scale.copy_(b_ref_full.isoindex_scale)
    b_fused.raw_k_ring.copy_(b_ref_full.raw_k_ring)
    b_fused.raw_logical_positions.copy_(b_ref_full.raw_logical_positions)
    b_fused.raw_rope_positions.copy_(b_ref_full.raw_rope_positions)
    b_fused.raw_interval_start_positions.copy_(b_ref_full.raw_interval_start_positions)
    b_fused.raw_state_slot_ids.copy_(b_ref_full.raw_state_slot_ids)
    b_fused.index_q_norm_weight.copy_(b_ref_full.index_q_norm_weight)
    b_fused.index_k_norm_weight.copy_(b_ref_full.index_k_norm_weight)
    b_fused.rope_cos.copy_(b_ref_full.rope_cos[:half_seq_len])
    b_fused.rope_sin.copy_(b_ref_full.rope_sin[:half_seq_len])
    # Striped even pages (rank 0 of TP2) in half table; keep full table for commit.
    full_table = b_ref_full.compressed_block_table.clone()
    half_table = full_table[:, 0::2].contiguous()
    b_fused.main_block_table.copy_(half_table)
    b_fused.compressed_block_table.copy_(half_table)
    # Use full-length rope_cos/rope_sin so pos=5119 is in-range.
    b_fused_full_rope = isoindex.bind(
        b_fused.plan,
        scratch=b_fused.scratch,
        main_k_cache=b_fused.main_k_cache,
        main_v_cache=b_fused.main_v_cache,
        main_block_table=half_table,
        isoindex_msb=b_fused.isoindex_msb,
        isoindex_lsb=b_fused.isoindex_lsb,
        isoindex_scale=b_fused.isoindex_scale,
        compressed_block_table=half_table,
        raw_k_ring=b_fused.raw_k_ring,
        raw_logical_positions=b_fused.raw_logical_positions,
        raw_rope_positions=b_fused.raw_rope_positions,
        raw_interval_start_positions=b_fused.raw_interval_start_positions,
        raw_state_slot_ids=b_fused.raw_state_slot_ids,
        index_q_norm_weight=b_fused.index_q_norm_weight,
        index_k_norm_weight=b_fused.index_k_norm_weight,
        rope_cos=b_ref_full.rope_cos,
        rope_sin=b_ref_full.rope_sin,
        gauge=b_fused.gauge,
        tables=b_fused.tables,
        output=b_fused.output,
        selected_positions=b_fused.selected_positions,
    )
    b_ref_half = isoindex.bind(
        b_fused.plan,
        scratch=b_fused.scratch.clone(),
        main_k_cache=b_ref_full.main_k_cache,
        main_v_cache=b_ref_full.main_v_cache,
        main_block_table=half_table,
        isoindex_msb=b_ref_full.isoindex_msb,
        isoindex_lsb=b_ref_full.isoindex_lsb,
        isoindex_scale=b_ref_full.isoindex_scale,
        compressed_block_table=half_table,
        raw_k_ring=b_ref_full.raw_k_ring,
        raw_logical_positions=b_ref_full.raw_logical_positions,
        raw_rope_positions=b_ref_full.raw_rope_positions,
        raw_interval_start_positions=b_ref_full.raw_interval_start_positions,
        raw_state_slot_ids=b_ref_full.raw_state_slot_ids,
        index_q_norm_weight=b_ref_full.index_q_norm_weight,
        index_k_norm_weight=b_ref_full.index_k_norm_weight,
        rope_cos=b_ref_full.rope_cos,
        rope_sin=b_ref_full.rope_sin,
        gauge=b_ref_full.gauge,
        tables=b_ref_full.tables,
        output=b_fused.output.clone(),
        selected_positions=b_fused.selected_positions.clone(),
    )

    req_ids = torch.tensor([0, 1], dtype=torch.int64, device=device)
    global_pos = torch.tensor(hist_lens, dtype=torch.int64, device=device)
    global_seq = torch.tensor([L + 1 for L in hist_lens], dtype=torch.int32, device=device)
    rope_pos = global_pos[:, None].contiguous()
    new_k = torch.stack([k_seqs[0][hist_lens[0]], k_seqs[1][hist_lens[1]]], dim=0)
    iq = (torch.randn((max_batch, INDEX_HEADS, INDEX_HEAD_DIM), device=device) * 0.7).to(torch.bfloat16)
    is_pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)

    # Local rank-0 eligible groups (even 32-group pages).
    local_groups = [
        ((L + 1) // 4 // 64) * 32 + min(((L + 1) // 4) % 64, 32)
        for L in hist_lens
    ]
    local_pos = torch.tensor([g * 4 - 1 for g in local_groups], dtype=torch.int64, device=device)
    local_seq = torch.tensor([g * 4 for g in local_groups], dtype=torch.int32, device=device)

    # Reference: cache_only on full table + select_groups on half table.
    isoindex.run(
        b_ref_full,
        query=torch.zeros((max_batch, full_caps.q_heads, full_caps.head_dim), dtype=torch.bfloat16, device=device),
        index_query=iq,
        raw_index_key=new_k,
        request_ids=req_ids,
        query_positions=global_pos,
        rope_positions=rope_pos,
        sequence_lengths=global_seq,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=is_pref,
        cache_only=True,
    )
    ref_sel = isoindex.select_groups(
        b_ref_half,
        index_query=iq,
        request_ids=req_ids,
        query_positions=local_pos,
        rope_positions=rope_pos,
        sequence_lengths=local_seq,
        return_scores=True,
    )
    assert ref_sel.scores is not None
    ref_ids = ref_sel.group_ids.clone()
    ref_scores = ref_sel.scores.clone()

    # Fused: single commit_and_select_groups call with explicit global/local sentinels.
    local_iso_req = req_ids.clone()
    local_iso_seq = torch.cat((local_seq, torch.zeros((1,), dtype=torch.int32, device=device)))
    global_iso_seq = torch.cat((global_seq, torch.zeros((1,), dtype=torch.int32, device=device)))
    global_iso_raw = torch.cat(
        (b_fused.raw_state_slot_ids, torch.full((1,), -1, dtype=torch.int64, device=device))
    )
    fused_sel = isoindex.commit_and_select_groups(
        b_fused_full_rope,
        index_query=iq,
        raw_index_key=new_k,
        request_ids=req_ids,
        query_positions=local_pos,
        rope_positions=rope_pos,
        sequence_lengths=local_seq,
        commit_compressed_block_table=full_table,
        commit_query_positions=global_pos,
        commit_sequence_lengths=global_seq,
        is_prefilling=is_pref,
        iso_request_ids=local_iso_req,
        iso_query_positions=local_pos,
        iso_sequence_lengths=local_iso_seq,
        commit_iso_request_ids=local_iso_req,
        commit_iso_query_positions=global_pos,
        commit_iso_sequence_lengths=global_iso_seq,
        commit_iso_raw_state_slot_ids=global_iso_raw,
        return_scores=True,
    )
    torch.cuda.synchronize(device)
    assert fused_sel.scores is not None
    assert torch.equal(b_fused.isoindex_msb, b_ref_full.isoindex_msb)
    assert torch.equal(b_fused.isoindex_lsb, b_ref_full.isoindex_lsb)
    assert torch.equal(b_fused.isoindex_scale, b_ref_full.isoindex_scale)
    assert torch.equal(b_fused.raw_k_ring, b_ref_full.raw_k_ring)
    assert torch.equal(b_fused.raw_logical_positions, b_ref_full.raw_logical_positions)
    assert torch.equal(b_fused.raw_rope_positions, b_ref_full.raw_rope_positions)
    assert torch.equal(b_fused.raw_interval_start_positions, b_ref_full.raw_interval_start_positions)
    for r in range(max_batch):
        ref_ord = torch.argsort(ref_ids[r])
        fus_ord = torch.argsort(fused_sel.group_ids[r])
        assert torch.equal(fused_sel.group_ids[r, fus_ord], ref_ids[r, ref_ord])
        assert torch.equal(
            fused_sel.scores[r, fus_ord].view(torch.int32),
            ref_scores[r, ref_ord].view(torch.int32),
        )


@pytest.mark.parametrize("lsb_bits", [4, 2])
def test_commit_and_select_groups_multi_token_sharded_parity(lsb_bits: int):
    """Verify multi-token commit_and_select_groups matches cache_only + select_groups across
    boundary-straddling alignments, q_len > ring_capacity, is_prefilling, and inactive rows."""
    device = _require_isoindex_device()
    max_batch, max_q_rows, num_pages = 6, 48, 32
    max_seq_len = num_pages * 128

    caps_full = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=8,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=num_pages,
        num_compressed_cache_pages=num_pages,
        max_speculative_tokens=7,
        lsb_bits=lsb_bits,
        position_axes=1,
        single_token_per_request=False,
        kv_dtype=torch.float8_e4m3fn,
    )
    caps_half = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=8,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len // 2,
        num_main_cache_pages=num_pages,
        num_compressed_cache_pages=num_pages,
        max_speculative_tokens=7,
        lsb_bits=lsb_bits,
        position_axes=1,
        single_token_per_request=False,
        kv_dtype=torch.float8_e4m3fn,
    )

    gauge = build_identity_gauge(device)
    b_ref_full, _, _ = _build_binding(caps_full, gauge=gauge)
    b_fused_base, _, _ = _build_binding(caps_half, gauge=gauge)

    gen = torch.Generator(device="cpu").manual_seed(9100 + lsb_bits)
    ring_cap = caps_full.raw_ring_capacity  # 16
    b_ref_full.raw_k_ring.copy_((torch.randn((8, ring_cap, 128), generator=gen) * 0.5).bfloat16().to(device))
    b_ref_full.raw_logical_positions.copy_(torch.randint(0, 100, (8, ring_cap), generator=gen, dtype=torch.int64).to(device))
    b_ref_full.raw_rope_positions.copy_(torch.randint(17, 900, (8, ring_cap, 1), generator=gen, dtype=torch.int64).to(device))
    b_ref_full.raw_interval_start_positions.fill_(-1)
    for fld in (
        "isoindex_msb", "isoindex_lsb", "isoindex_scale",
        "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
    ):
        getattr(b_fused_base, fld).copy_(getattr(b_ref_full, fld))

    full_bt = torch.arange(max_batch * 4, dtype=torch.int32, device=device).view(max_batch, 4)
    full_bt = torch.cat(
        [full_bt, torch.full((max_batch, num_pages - 4), -1, dtype=torch.int32, device=device)],
        dim=1,
    ).contiguous()
    half_bt = full_bt[:, 0::2].contiguous()
    raw_slots = torch.tensor([1, 2, 3, 4, 5, -1], dtype=torch.int64, device=device)
    b_ref_full.main_block_table.copy_(full_bt)
    b_ref_full.compressed_block_table.copy_(full_bt)
    b_ref_full.raw_state_slot_ids.copy_(raw_slots)
    b_fused_base.main_block_table.copy_(half_bt)
    b_fused_base.compressed_block_table.copy_(half_bt)
    b_fused_base.raw_state_slot_ids.copy_(raw_slots)

    def rebind_half(src_binding):
        return isoindex.bind(
            b_fused_base.plan,
            scratch=b_fused_base.scratch.clone(),
            main_k_cache=src_binding.main_k_cache,
            main_v_cache=src_binding.main_v_cache,
            k_descale=src_binding.k_descale,
            v_descale=src_binding.v_descale,
            main_block_table=half_bt,
            isoindex_msb=src_binding.isoindex_msb,
            isoindex_lsb=src_binding.isoindex_lsb,
            isoindex_scale=src_binding.isoindex_scale,
            compressed_block_table=half_bt,
            raw_k_ring=src_binding.raw_k_ring,
            raw_logical_positions=src_binding.raw_logical_positions,
            raw_rope_positions=src_binding.raw_rope_positions,
            raw_interval_start_positions=src_binding.raw_interval_start_positions,
            raw_state_slot_ids=raw_slots,
            index_q_norm_weight=b_ref_full.index_q_norm_weight,
            index_k_norm_weight=b_ref_full.index_k_norm_weight,
            rope_cos=b_ref_full.rope_cos,
            rope_sin=b_ref_full.rope_sin,
            gauge=b_ref_full.gauge,
            tables=b_ref_full.tables,
            output=b_fused_base.output.clone(),
            selected_positions=b_fused_base.selected_positions.clone(),
        )

    b_ref_half = rebind_half(b_ref_full)
    b_fused = rebind_half(b_fused_base)

    # All 4 alignments (cur_first % 4 in {0,1,2,3}), q_len=20 > ring_cap=16, is_prefilling, inactive rows.
    specs = [(0, 20, 13, False), (1, 6, 22, False), (2, 5, 31, False), (3, 8, 40, True), (4, 2, 50, False), (5, 0, 0, False)]
    req_ids = torch.full((max_q_rows,), -1, dtype=torch.int64, device=device)
    global_pos = torch.full((max_q_rows,), -1, dtype=torch.int64, device=device)
    rope_pos = torch.full((max_q_rows, 1), -1, dtype=torch.int64, device=device)
    global_seq = torch.zeros((max_batch,), dtype=torch.int32, device=device)
    is_pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)
    qsl = [0]
    cur = 0
    for r, n, p0, pf in specs:
        if n > 0:
            req_ids[cur : cur + n] = r
            pos = torch.arange(p0, p0 + n, dtype=torch.int64, device=device)
            global_pos[cur : cur + n] = pos
            rope_pos[cur : cur + n, 0] = pos + 137 + r * 29
            global_seq[r] = p0 + n
            is_pref[r] = pf
            cur += n
        qsl.append(cur)
    qsl_t = torch.tensor(qsl, dtype=torch.int32, device=device)

    valid = (req_ids >= 0) & (global_pos >= 0)
    g_elig = torch.where(valid, torch.minimum((global_pos + 1) // 4, global_seq[req_ids.clamp_min(0)].long() // 4), 0)
    l_elig = (g_elig // 64) * 32 + (g_elig % 64).clamp_max(32)
    local_pos = torch.where(valid, torch.where(l_elig > 0, l_elig * 4 - 1, 0), -1)
    seq_g = global_seq.long() // 4
    local_seq = (((seq_g // 64) * 32 + (seq_g % 64).clamp_max(32)) * 4).to(torch.int32)

    iq = (torch.randn((max_q_rows, 4, 128), generator=gen) * 0.5).bfloat16().to(device)
    rk = (torch.randn((max_q_rows, 128), generator=gen) * 0.7).bfloat16().to(device)
    dummy_q = torch.zeros((max_q_rows, 16, 256), dtype=torch.bfloat16, device=device)

    isoindex.run(
        b_ref_full,
        query=dummy_q, index_query=iq, raw_index_key=rk, request_ids=req_ids,
        query_positions=global_pos, rope_positions=rope_pos, sequence_lengths=global_seq,
        query_start_loc=qsl_t, num_accepted_tokens=torch.ones((max_batch,), dtype=torch.int32, device=device),
        is_prefilling=is_pref, cache_only=True,
    )
    ref_sel = isoindex.select_groups(
        b_ref_half,
        index_query=iq, request_ids=req_ids, query_positions=local_pos,
        rope_positions=rope_pos, sequence_lengths=local_seq, return_scores=True,
    )
    assert ref_sel.scores is not None
    ref_ids, ref_scores = ref_sel.group_ids.clone(), ref_sel.scores.clone()

    local_iso_req = torch.where(valid, req_ids, max_batch)
    local_iso_pos = torch.where(valid, local_pos, 0)
    local_iso_seq = torch.cat((local_seq, torch.zeros((1,), dtype=torch.int32, device=device)))
    global_iso_pos = torch.where(valid, global_pos, 0)
    global_iso_seq = torch.cat((global_seq, torch.zeros((1,), dtype=torch.int32, device=device)))
    global_iso_raw = torch.cat((raw_slots, torch.full((1,), -1, dtype=torch.int64, device=device)))

    fused_sel = isoindex.commit_and_select_groups(
        b_fused,
        index_query=iq, raw_index_key=rk, request_ids=req_ids,
        query_positions=local_pos, rope_positions=rope_pos, sequence_lengths=local_seq,
        commit_compressed_block_table=full_bt, commit_query_positions=global_pos,
        commit_sequence_lengths=global_seq, is_prefilling=is_pref,
        iso_request_ids=local_iso_req, iso_query_positions=local_iso_pos,
        iso_sequence_lengths=local_iso_seq,
        commit_iso_request_ids=local_iso_req, commit_iso_query_positions=global_iso_pos,
        commit_iso_sequence_lengths=global_iso_seq, commit_iso_raw_state_slot_ids=global_iso_raw,
        return_scores=True, query_start_loc=qsl_t,
    )
    torch.cuda.synchronize(device)
    assert fused_sel.scores is not None
    for fld in (
        "isoindex_msb", "isoindex_lsb", "isoindex_scale",
        "raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
    ):
        assert torch.equal(getattr(b_fused, fld), getattr(b_ref_full, fld)), f"mismatch on {fld}"
    for r in range(max_q_rows):
        ref_ord = torch.argsort(ref_ids[r])
        fus_ord = torch.argsort(fused_sel.group_ids[r])
        assert torch.equal(fused_sel.group_ids[r, fus_ord], ref_ids[r, ref_ord])
        assert torch.equal(
            fused_sel.scores[r, fus_ord].view(torch.int32),
            ref_scores[r, ref_ord].view(torch.int32),
        )


def test_select_groups_packed_out_parity():
    """Verify fused TopK512Pack matches unpacked selection + exact descending pack across ranks."""
    device = _require_isoindex_device()
    from b12x.attention.isoindex import _cutedsl

    torch.manual_seed(777)
    k_expand = _cutedsl._get_topk_expand_kernel(device.index or 0)
    k_pack = _cutedsl._get_topk_pack_kernel(device.index or 0)
    stream = _cutedsl.current_cuda_stream()

    max_cands = 9000
    n_list = [0, 1, 17, 511, 512, 513, 1024, 2048, 7168, 8192, 9000]
    rows = len(n_list)
    cand_ids = torch.zeros((rows, max_cands), dtype=torch.int32, device=device)
    cand_scores = torch.zeros((rows, max_cands), dtype=torch.float32, device=device)
    counters = torch.zeros((rows, 3), dtype=torch.int32, device=device)
    req_ids = torch.arange(rows, dtype=torch.int64, device=device)
    q_pos = torch.full((rows,), 400000, dtype=torch.int64, device=device)
    seq_len = torch.full((rows,), 400004, dtype=torch.int32, device=device)
    q_pos[0] = 2
    seq_len[0] = 3
    for b, n_val in enumerate(n_list):
        counters[b, 1] = n_val
        if n_val > 0:
            cand_ids[b, :n_val] = torch.randperm(max_cands * 2, device=device, dtype=torch.int32)[:n_val]
            sc = torch.arange(1, n_val + 1, device=device, dtype=torch.float32) * 0.01
            if n_val <= 512 and n_val >= 10:
                sc[:3] = 0.0
                sc[3:5] = -0.0
                sc[5:7] = -3.0
            elif n_val == 1024:
                # Multi-warp concurrent eqg tie-break stress: 400 strictly greater, 100 strictly
                # smaller tie IDs, and 524 duplicate cand_ids tied at gid_thresh across all 8 warps.
                cand_ids[b, :400] = torch.arange(1000, 1400, dtype=torch.int32, device=device)
                cand_ids[b, 400:500] = torch.arange(0, 100, dtype=torch.int32, device=device)
                cand_ids[b, 500:1024] = 250
                sc[:400] = torch.linspace(2.0, 5.0, 400, device=device)
                sc[400:1024] = 1.0
            elif n_val == 2048:
                # 300 strictly greater, remaining 1748 tied at 0.0 cutoff.
                sc[:] = 0.0
                sc[:300] = torch.linspace(0.5, 5.0, 300, device=device)
            elif n_val == 7168:
                # Positive cutoff tie straddling rank 512 (490 strictly greater + 64 tied at cutoff)
                # plus above-cutoff ties.
                sc[:] = 0.1
                sc[:490] = torch.linspace(2.0, 6.0, 490, device=device)
                sc[:16] = 7.5
                sc[490:554] = 1.25
            elif n_val == 8192:
                # All candidates tied at 0.0 on the global-memory spill path (N > TOPK_SMEM_CAP).
                sc[:] = 0.0
            elif n_val == 9000:
                # Global-memory spill path with positive cutoff ties straddling rank 512.
                sc[:] = 0.05
                sc[:500] = torch.linspace(2.0, 8.0, 500, device=device)
                sc[500:580] = 1.5
            perm = torch.randperm(n_val, device=device)
            cand_ids[b, :n_val] = cand_ids[b, :n_val][perm]
            sc = sc[perm]
            cand_scores[b, :n_val] = sc

    # Build permuted copy to verify independence from multi-CTA candidate emission order.
    cand_ids_perm = cand_ids.clone()
    cand_scores_perm = cand_scores.clone()
    for b, n_val in enumerate(n_list):
        if n_val > 1:
            p = torch.randperm(n_val, device=device)
            cand_ids_perm[b, :n_val] = cand_ids[b, :n_val][p]
            cand_scores_perm[b, :n_val] = cand_scores[b, :n_val][p]

    out_ids = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_ids_perm = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_sc = torch.empty((rows, 512), dtype=torch.float32, device=device)
    sel_pos = torch.empty((rows, 2051), dtype=torch.int32, device=device)
    for cids_cur, csc_cur, oids_cur in (
        (cand_ids, cand_scores, out_ids),
        (cand_ids_perm, cand_scores_perm, out_ids_perm),
    ):
        k_expand(
            (
                _cutedsl._ptr(cids_cur, _cutedsl.Int32),
                _cutedsl._ptr(csc_cur, _cutedsl.Float32),
                _cutedsl._ptr(counters, _cutedsl.Int32),
                _cutedsl._ptr(req_ids, _cutedsl.Int64),
                _cutedsl._ptr(q_pos, _cutedsl.Int64),
                _cutedsl._ptr(seq_len, _cutedsl.Int32),
                _cutedsl._ptr(oids_cur, _cutedsl.Int32),
                _cutedsl._ptr(out_sc, _cutedsl.Float32),
                _cutedsl._ptr(sel_pos, _cutedsl.Int32),
            ),
            _cutedsl.Int32(rows),
            _cutedsl.Int32(max_cands),
            _cutedsl.Int32(0),
            _cutedsl.Int32(1),
            stream,
        )
    torch.cuda.synchronize(device)

    # Verify Expand selects the exact deterministic top-512 set breaking cutoff ties by ascending group_id.
    for b, n_val in enumerate(n_list):
        if n_val == 0:
            assert bool((out_ids[b] == -1).all().item())
            continue
        ids_b = cand_ids[b, :n_val].to(torch.int64)
        sc_b = torch.clamp(cand_scores[b, :n_val], min=0.0)
        bits_b = (sc_b + 0.0).view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        keys_b = (bits_b << 32) | (0x7FFFFFFF - ids_b)
        take = min(n_val, 512)
        ref_top_ids = ids_b[torch.argsort(keys_b, descending=True)[:take]].tolist()
        expected_sorted = sorted(ref_top_ids + [-1] * (512 - take))
        assert sorted(out_ids[b].tolist()) == expected_sorted, f"expand tie mismatch row={b} n={n_val}"
        assert sorted(out_ids_perm[b].tolist()) == expected_sorted, f"expand perm mismatch row={b} n={n_val}"

    for world in (2, 4):
        for rank in range(world):
            rank_t = torch.tensor([rank], dtype=torch.int64, device=device)
            got_packed = torch.empty((rows, 1024), dtype=torch.int32, device=device)
            got_packed_perm = torch.empty((rows, 1024), dtype=torch.int32, device=device)
            for cids_cur, csc_cur, pout_cur in (
                (cand_ids, cand_scores, got_packed),
                (cand_ids_perm, cand_scores_perm, got_packed_perm),
            ):
                k_pack(
                    (
                        _cutedsl._ptr(cids_cur, _cutedsl.Int32),
                        _cutedsl._ptr(csc_cur, _cutedsl.Float32),
                        _cutedsl._ptr(counters, _cutedsl.Int32),
                        _cutedsl._ptr(req_ids, _cutedsl.Int64),
                        _cutedsl._ptr(q_pos, _cutedsl.Int64),
                        _cutedsl._ptr(seq_len, _cutedsl.Int32),
                        _cutedsl._ptr(rank_t, _cutedsl.Int64),
                        _cutedsl._ptr(pout_cur, _cutedsl.Int32),
                    ),
                    _cutedsl.Int32(rows),
                    _cutedsl.Int32(max_cands),
                    _cutedsl.Int32(32),
                    _cutedsl.Int32(world),
                    stream,
                )
            torch.cuda.synchronize(device)
            assert torch.equal(got_packed, got_packed_perm), (
                f"packed permutation mismatch world={world} rank={rank}"
            )
            # Build exact reference packed buffer on GPU directly from cand_ids/cand_scores.
            ref_packed = torch.empty((rows, 1024), dtype=torch.int32, device=device)
            for b, n_val in enumerate(n_list):
                if n_val == 0:
                    ref_packed[b, :512].fill_(-(1 << 31))
                    ref_packed[b, 512:].fill_(-1)
                    continue
                lg = cand_ids[b, :n_val].to(torch.int64)
                global_id = (lg // 32) * (32 * world) + rank * 32 + (lg % 32)
                sc_b = torch.clamp(cand_scores[b, :n_val], min=0.0)
                ord_sc = (sc_b + 0.0).view(torch.int32).to(torch.int64) & 0x7FFFFFFF
                keys = (ord_sc << 32) | (0x7FFFFFFF - global_id)
                sorted_keys, _ = torch.sort(keys, descending=True)
                take = min(n_val, 512)
                ref_packed[b, :take] = (sorted_keys[:take] >> 32).to(torch.int32)
                ref_packed[b, 512 : 512 + take] = (
                    0x7FFFFFFF - (sorted_keys[:take] & 0xFFFFFFFF)
                ).to(torch.int32)
                if take < 512:
                    ref_packed[b, take:512].fill_(-(1 << 31))
                    ref_packed[b, 512 + take :].fill_(-1)
            assert torch.equal(got_packed, ref_packed), f"packed mismatch world={world} rank={rank}"


def test_gb10_24mib_l2_fused_multi_verify_and_commit_select_groups(monkeypatch):
    """Multi-token fused verify (rows=128) does not crash when L2=24 MiB (SM121/GB10)."""
    device = _require_isoindex_device()
    from b12x.attention.isoindex import _cutedsl

    torch.manual_seed(2031)
    monkeypatch.setattr(_cutedsl, "get_l2_cache_size", lambda _dev: 24 << 20)

    # 256K context (65,536 groups) makes compute_prefill_q_blk chunk below rows=128 on 24 MiB L2
    # (72 on 48+/188 SMs, 60 on 30 SMs).
    assert 0 < _cutedsl.compute_prefill_q_blk(128, 65536, 128, device.index or 0) < 128

    rows = 128
    max_batch = 16
    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=rows,
        max_seq_len=262144,
        num_main_cache_pages=2048,
        num_compressed_cache_pages=2048,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps)
    binding.main_block_table.fill_(-1)
    binding.compressed_block_table.fill_(-1)
    for b in range(max_batch):
        binding.main_block_table[b, :4].copy_(torch.arange(b * 4, b * 4 + 4, dtype=torch.int32, device=device))
        binding.compressed_block_table[b, :4].copy_(torch.arange(b * 4, b * 4 + 4, dtype=torch.int32, device=device))

    q = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2
    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    req_ids = torch.arange(max_batch, dtype=torch.int64, device=device).repeat_interleave(8)
    q_pos = torch.arange(8, dtype=torch.int64, device=device).repeat(max_batch) + 128
    r_pos = q_pos[:, None].contiguous()
    seql = torch.full((max_batch,), 136, dtype=torch.int32, device=device)
    qsl = torch.arange(0, rows + 1, 8, dtype=torch.int32, device=device)
    acc = torch.ones((max_batch,), dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)

    out = isoindex.run(
        binding,
        query=q,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    )
    torch.cuda.synchronize(device)
    assert out.shape == (rows, caps.q_heads, caps.head_dim)
    assert torch.isfinite(out).all()

    packed = torch.empty((rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    rank_t = torch.tensor([0], dtype=torch.int64, device=device)
    sel_ret = isoindex.commit_and_select_groups(
        binding,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        commit_compressed_block_table=binding.compressed_block_table,
        commit_query_positions=q_pos,
        commit_sequence_lengths=seql,
        is_prefilling=pref,
        return_scores=True,
        query_start_loc=qsl,
        packed_out=packed,
        shard_rank=rank_t,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    torch.cuda.synchronize(device)
    assert sel_ret is None
    assert bool((packed[:, 512] >= 0).all().item())


def test_single_token_large_batch_small_runtime_rows_sanitize_raw1():
    """single_token_per_request=True with max_q_rows > 128 compiles sanitize_raw1 for rows <= 128."""
    device = _require_isoindex_device()
    torch.manual_seed(2032)

    max_batch = 256
    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=1024,
        num_main_cache_pages=256,
        num_compressed_cache_pages=256,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps)
    binding.main_block_table.fill_(-1)
    binding.compressed_block_table.fill_(-1)
    rows = 32
    for b in range(rows):
        binding.main_block_table[b, 0] = b
        binding.compressed_block_table[b, 0] = b

    q = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2
    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    req_ids = torch.arange(rows, dtype=torch.int64, device=device)
    req_ids[-4:] = -1
    q_pos = torch.full((rows,), 15, dtype=torch.int64, device=device)
    q_pos[-4:] = -1
    r_pos = q_pos[:, None].contiguous()
    seql = torch.zeros((max_batch,), dtype=torch.int32, device=device)
    seql[: rows - 4] = 16
    qsl = torch.arange(max_batch + 1, dtype=torch.int32, device=device).clamp(max=rows - 4)
    acc = torch.ones((max_batch,), dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)

    out_auto = isoindex.run(
        binding,
        query=q,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    ).clone()
    sel_auto = binding.selected_positions[:rows].clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_auto[: rows - 4]).all()

    iso_req = torch.where(req_ids >= 0, req_ids, torch.full_like(req_ids, max_batch))
    iso_pos = torch.where(req_ids >= 0, q_pos, torch.zeros_like(q_pos))
    iso_seq = torch.cat([seql, torch.zeros((1,), dtype=torch.int32, device=device)])
    iso_raw = torch.cat(
        [binding.raw_state_slot_ids, torch.full((1,), -1, dtype=torch.int64, device=device)]
    )
    out_pre = isoindex.run(
        binding,
        query=q,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
        iso_request_ids=iso_req,
        iso_query_positions=iso_pos,
        iso_sequence_lengths=iso_seq,
        iso_raw_state_slot_ids=iso_raw,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(binding.selected_positions[:rows], sel_auto)
    assert torch.equal(out_pre, out_auto)


def test_fused_multi_verify_sentinel_validation_packed_return_none_and_aliases():
    """Verify fused multi-verify sentinel validation, packed_out None return, and persistent alias rejection."""
    device = _require_isoindex_device()
    torch.manual_seed(2033)

    max_batch, rows = 2, 8
    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=rows,
        max_seq_len=2560,
        num_main_cache_pages=40,
        num_compressed_cache_pages=40,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps)
    _assign_contiguous_pages(binding, [2560, 2560])

    q = torch.randn((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device) * 0.2
    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    req_ids = torch.tensor([0, 0, 0, 0, 1, 1, -1, -1], dtype=torch.int64, device=device)
    q_pos = torch.tensor([16, 17, 18, 19, 12, 13, -1, -1], dtype=torch.int64, device=device)
    r_pos = q_pos[:, None].contiguous()
    seql = torch.tensor([20, 14], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 4, 6], dtype=torch.int32, device=device)
    acc = torch.ones((max_batch,), dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)

    iso_req = torch.tensor([0, 0, 0, 0, 1, 1, max_batch, max_batch], dtype=torch.int64, device=device)
    iso_pos = torch.tensor([16, 17, 18, 19, 12, 13, 0, 0], dtype=torch.int64, device=device)
    iso_seq = torch.tensor([20, 14, 0], dtype=torch.int32, device=device)
    iso_raw = torch.tensor([0, 1, -1], dtype=torch.int64, device=device)

    # 3-tensor sentinel override without iso_raw_state_slot_ids must fail closed on fused multi-verify run().
    with pytest.raises(ValueError, match="iso_raw_state_slot_ids"):
        isoindex.run(
            binding,
            query=q,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
            iso_request_ids=iso_req,
            iso_query_positions=iso_pos,
            iso_sequence_lengths=iso_seq,
        )

    # 4-tensor sentinel override succeeds and matches auto.
    out_auto = isoindex.run(
        binding,
        query=q,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    ).clone()
    sel_auto = binding.selected_positions[:rows].clone()
    out_pre = isoindex.run(
        binding,
        query=q,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
        iso_request_ids=iso_req,
        iso_query_positions=iso_pos,
        iso_sequence_lengths=iso_seq,
        iso_raw_state_slot_ids=iso_raw,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(binding.selected_positions[:rows], sel_auto)
    assert torch.equal(out_pre, out_auto)

    # packed_out returns None instead of stale scratch LocalSelection.
    packed = torch.empty((rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    rank_t = torch.tensor([0], dtype=torch.int64, device=device)
    ret_sel = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=True,
        packed_out=packed,
        shard_rank=rank_t,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    assert ret_sel is None
    ret_csel = isoindex.commit_and_select_groups(
        binding,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        commit_compressed_block_table=binding.compressed_block_table,
        commit_query_positions=q_pos,
        commit_sequence_lengths=seql,
        is_prefilling=pref,
        return_scores=True,
        query_start_loc=qsl,
        packed_out=packed,
        shard_rank=rank_t,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    assert ret_csel is None

    # packed_out / out_group_ids aliasing persistent read-only bound buffers must fail closed.
    alias_msb_packed = binding.isoindex_msb.view(-1)[: rows * BUDGET_GROUPS * 2 * 4].view(torch.int32).view(rows, BUDGET_GROUPS * 2)
    with pytest.raises(ValueError, match="alias|overlap"):
        isoindex.select_groups(
            binding,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=True,
            packed_out=alias_msb_packed,
            shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=2,
        )
    alias_msb_gids = binding.isoindex_msb.view(-1)[: rows * BUDGET_GROUPS * 4].view(torch.int32).view(rows, BUDGET_GROUPS)
    with pytest.raises(ValueError, match="alias|overlap"):
        isoindex.select_groups(
            binding,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            out_group_ids=alias_msb_gids,
        )
    alias_rope_packed = binding.rope_cos.view(-1)[: rows * BUDGET_GROUPS * 2].view(torch.int32).view(rows, BUDGET_GROUPS * 2)
    with pytest.raises(ValueError, match="alias|overlap"):
        isoindex.commit_and_select_groups(
            binding,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            commit_compressed_block_table=binding.compressed_block_table,
            commit_query_positions=q_pos,
            commit_sequence_lengths=seql,
            is_prefilling=pref,
            return_scores=True,
            query_start_loc=qsl,
            packed_out=alias_rope_packed,
            shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=2,
        )


def _ref_strided_local_groups(g_global: int, rank: int, world: int) -> int:
    if g_global <= 0 or rank < 0 or rank >= world:
        return 0
    round_groups = PAGE_SIZE_GROUPS * world
    full_rounds = g_global // round_groups
    rem = g_global % round_groups
    tail = max(0, min(PAGE_SIZE_GROUPS, rem - rank * PAGE_SIZE_GROUPS))
    return full_rounds * PAGE_SIZE_GROUPS + tail


def _make_shared_cache_binding(
    caps: isoindex.Caps,
    donor: isoindex.Binding,
    *,
    compressed_block_table: torch.Tensor,
    autotune: bool = False,
    cache_dir=None,
) -> isoindex.Binding:
    """Prepare and bind a plan reusing ``donor``'s populated bit-plane caches and gauge."""
    device = caps.device
    declaration = isoindex.plan(caps)
    resources = _resources()
    session = resources.enter_context(
        PreparationSession(device=device, autotune=autotune, cache_dir=cache_dir)
    )
    spec_box: dict[str, object] = {}
    req = caps.cache_requirements
    main_bt = torch.full(
        (caps.max_batch, caps.main_table_width), -1, dtype=torch.int32, device=device
    )
    raw_k = torch.zeros(
        (caps.max_raw_state_slots, req.raw_ring_capacity, INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_log = torch.full(
        (caps.max_raw_state_slots, req.raw_ring_capacity), -1, dtype=torch.int64, device=device
    )
    raw_rope = torch.full(
        (caps.max_raw_state_slots, req.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_anc = torch.full((caps.max_raw_state_slots,), -1, dtype=torch.int64, device=device)
    raw_slots = torch.arange(caps.max_batch, dtype=torch.int64, device=device)
    output = torch.zeros(
        (caps.max_q_rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device
    )
    selected = torch.full(
        (caps.max_q_rows, SELECTION_WIDTH), -1, dtype=torch.int32, device=device
    )
    shared = dict(
        main_k_cache=donor.main_k_cache,
        main_v_cache=donor.main_v_cache,
        k_descale=donor.k_descale,
        v_descale=donor.v_descale,
        main_k_scales=donor.main_k_scales,
        main_v_scales=donor.main_v_scales,
        main_block_table=main_bt,
        isoindex_msb=donor.isoindex_msb,
        isoindex_lsb=donor.isoindex_lsb,
        isoindex_scale=donor.isoindex_scale,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k,
        raw_logical_positions=raw_log,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_anc,
        raw_state_slot_ids=raw_slots,
        index_q_norm_weight=donor.index_q_norm_weight,
        index_k_norm_weight=donor.index_k_norm_weight,
        rope_cos=donor.rope_cos,
        rope_sin=donor.rope_sin,
        gauge=donor.gauge,
        tables=donor.tables,
    )

    def _prepare_call(state):
        spec = state.scratch_specs()[0]
        spec_box["spec"] = spec
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        b = state.bind_for_preparation(
            scratch=scr, output=output, selected_positions=selected, **shared
        )
        rows = caps.max_batch
        qsl = torch.arange(caps.max_batch + 1, dtype=torch.int32, device=device)
        restore_tensors = (
            b.isoindex_msb,
            b.isoindex_lsb,
            b.isoindex_scale,
            b.raw_k_ring,
            b.raw_logical_positions,
            b.raw_rope_positions,
            b.raw_interval_start_positions,
            b.output,
            b.selected_positions,
        )
        snaps = tuple(t.clone() for t in restore_tensors) if autotune else ()

        def _restore() -> None:
            for t, s in zip(restore_tensors, snaps, strict=True):
                t.copy_(s)

        dyn_q = torch.zeros((rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device)
        dyn_iq = torch.zeros((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        dyn_ik = torch.zeros((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        dyn_req = torch.arange(rows, dtype=torch.int64, device=device)
        dyn_pos = torch.zeros((rows,), dtype=torch.int64, device=device)
        dyn_rpos = torch.zeros((rows, caps.position_axes), dtype=torch.int64, device=device)
        dyn_seql = torch.ones((caps.max_batch,), dtype=torch.int32, device=device)
        dyn_acc = torch.ones((caps.max_batch,), dtype=torch.int32, device=device)
        dyn_pref = torch.zeros((caps.max_batch,), dtype=torch.bool, device=device)
        return PreparedCall(
            run=lambda: state.run_for_preparation(
                b,
                query=dyn_q,
                index_query=dyn_iq,
                raw_index_key=dyn_ik,
                request_ids=dyn_req,
                query_positions=dyn_pos,
                rope_positions=dyn_rpos,
                sequence_lengths=dyn_seql,
                query_start_loc=qsl,
                num_accepted_tokens=dyn_acc,
                is_prefilling=dyn_pref,
            ),
            produce=(lambda: None) if autotune else None,
            reset=_restore if autotune else None,
            restore=_restore if autotune else None,
            owners=(
                scr,
                b,
                qsl,
                snaps,
                dyn_q,
                dyn_iq,
                dyn_ik,
                dyn_req,
                dyn_pos,
                dyn_rpos,
                dyn_seql,
                dyn_acc,
                dyn_pref,
            ),
        )

    res = session.prepare(
        (
            declaration.request(
                name="shared",
                prepare_call=_prepare_call,
                benchmark_call=_prepare_call if autotune else None,
            ),
        )
    )
    resources.callback(res.close)
    scr = torch.empty(spec_box["spec"].shape, dtype=spec_box["spec"].dtype, device=device)
    return isoindex.bind(
        declaration, scratch=scr, output=output, selected_positions=selected, **shared
    )


@pytest.mark.parametrize("world", [2, 4])
def test_page_shard_world_select_commit_autotune_and_graph_parity(world: int, tmp_path):
    """End-to-end GPU parity for page_shard_world in (2, 4) across all ranks and entry points."""
    device = _require_isoindex_device()
    torch.manual_seed(2040 + world)

    max_batch = 4
    max_seq_len = 14336  # divisible by 128 * 4 = 512 -> 112 pages, 3584 groups
    total_pages = 300
    seq_lens = [10240, 600, 12800, 0]  # G_global = [2560, 150, 3200, 0]

    # Populate shared bit-plane pool using a standard page_shard_world=1 donor binding.
    donor_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    donor, _, _ = _build_binding(donor_caps)
    _assign_contiguous_pages(donor, [max(s, PAGE_TOKENS) for s in seq_lens])
    k_seqs = [
        torch.randn((s, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
        if s > 0
        else torch.empty((0, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        for s in seq_lens
    ]
    rope_seqs = [
        torch.arange(s, dtype=torch.int64, device=device)[:, None]
        for s in seq_lens
    ]
    _populate_history_sharing_caches(donor, k_seqs, rope_seqs)
    # Punch unmapped pages in request 2 across distinct ranks (page 1 -> rank 1, page 4 -> rank 0).
    donor.compressed_block_table[2, 1] = -1
    donor.compressed_block_table[2, 4] = -1

    # 1. Decode page_shard_world=W binding (autotune=True exercises zero-alloc prep_shard_rank).
    sharded_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        page_shard_world=world,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    sharded = _make_shared_cache_binding(
        sharded_caps,
        donor,
        compressed_block_table=donor.compressed_block_table.clone(),
        autotune=(world == 2),
        cache_dir=(tmp_path / f"autotune_w{world}") if world == 2 else None,
    )

    # run() must fail closed for page_shard_world > 1, while cache_only=True is permitted.
    dummy_q = torch.zeros((max_batch, 16, 256), dtype=torch.bfloat16, device=device)
    iq = torch.randn((max_batch, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
    ik = torch.randn((max_batch, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    req_ids = torch.tensor([0, 1, 2, -1], dtype=torch.int64, device=device)
    q_pos = torch.tensor([seq_lens[0] - 1, seq_lens[1] - 1, seq_lens[2] - 1, -1], dtype=torch.int64, device=device)
    r_pos = torch.tensor([[seq_lens[0] - 1], [seq_lens[1] - 1], [seq_lens[2] - 1], [0]], dtype=torch.int64, device=device)
    seql = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32, device=device)
    acc = torch.ones((max_batch,), dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)

    with pytest.raises(ValueError, match="requires page_shard_world=1"):
        isoindex.run(
            sharded,
            query=dummy_q,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=qsl,
            num_accepted_tokens=acc,
            is_prefilling=pref,
        )
    # cache_only=True runs without error.
    assert (
        isoindex.run(
            sharded,
            query=dummy_q,
            index_query=iq,
            raw_index_key=ik,
            request_ids=torch.tensor([-1, -1, -1, -1], dtype=torch.int64, device=device),
            query_positions=torch.tensor([-1, -1, -1, -1], dtype=torch.int64, device=device),
            rope_positions=r_pos,
            sequence_lengths=seql,
            query_start_loc=torch.zeros((max_batch + 1,), dtype=torch.int32, device=device),
            num_accepted_tokens=acc,
            is_prefilling=pref,
            cache_only=True,
        )
        is None
    )

    # Build a page_shard_world=1 reference binding whose table holds only rank's striped pages.
    ref_max_seq_len = max_seq_len // world
    ref_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_batch,
        max_seq_len=ref_max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        page_shard_world=1,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    ref_bt = torch.full(
        (max_batch, ref_caps.compressed_table_width), -1, dtype=torch.int32, device=device
    )
    ref_b = _make_shared_cache_binding(ref_caps, donor, compressed_block_table=ref_bt)

    for rank in range(world):
        rank_t = torch.tensor([rank], dtype=torch.int64, device=device)
        ref_bt.copy_(donor.compressed_block_table[:, rank::world])
        local_g = [
            _ref_strided_local_groups(s // COMPRESS_RATIO, rank, world)
            for s in seq_lens
        ]
        local_seql = torch.tensor([g * COMPRESS_RATIO for g in local_g], dtype=torch.int32, device=device)
        local_qpos = torch.tensor(
            [g * COMPRESS_RATIO - 1 if g > 0 else -1 for g in local_g],
            dtype=torch.int64,
            device=device,
        )
        local_req = torch.tensor(
            [r if local_g[r] > 0 else -1 for r in range(max_batch)],
            dtype=torch.int64,
            device=device,
        )

        # (a) packed_out with return_scores=True and return_scores=False (tests p_outs=None path).
        got_pack_t = torch.empty((max_batch, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
        got_pack_f = torch.empty((max_batch, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
        ref_pack = torch.empty((max_batch, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
        assert (
            isoindex.select_groups(
                sharded,
                index_query=iq,
                request_ids=req_ids,
                query_positions=q_pos,
                rope_positions=r_pos,
                sequence_lengths=seql,
                return_scores=True,
                packed_out=got_pack_t,
                shard_rank=rank_t,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
            is None
        )
        assert (
            isoindex.select_groups(
                sharded,
                index_query=iq,
                request_ids=req_ids,
                query_positions=q_pos,
                rope_positions=r_pos,
                sequence_lengths=seql,
                return_scores=False,
                packed_out=got_pack_f,
                shard_rank=rank_t,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
            is None
        )
        assert (
            isoindex.select_groups(
                ref_b,
                index_query=iq,
                request_ids=local_req,
                query_positions=local_qpos,
                rope_positions=r_pos,
                sequence_lengths=local_seql,
                return_scores=True,
                packed_out=ref_pack,
                shard_rank=rank_t,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
            is None
        )
        torch.cuda.synchronize(device)
        assert torch.equal(got_pack_t, ref_pack), f"packed(T) mismatch world={world} rank={rank}"
        assert torch.equal(got_pack_f, ref_pack), f"packed(F) mismatch world={world} rank={rank}"

        # (b) Unpacked return_scores=True parity.
        got_u = isoindex.select_groups(
            sharded,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=True,
            shard_rank=rank_t,
        )
        assert got_u is not None and got_u.scores is not None
        got_u_ids, got_u_sc = got_u.group_ids.clone(), got_u.scores.clone()
        ref_u = isoindex.select_groups(
            ref_b,
            index_query=iq,
            request_ids=local_req,
            query_positions=local_qpos,
            rope_positions=r_pos,
            sequence_lengths=local_seql,
            return_scores=True,
        )
        assert ref_u is not None and ref_u.scores is not None
        torch.cuda.synchronize(device)
        for row in range(max_batch):
            got_map = {int(g): float(s) for g, s in zip(got_u_ids[row].tolist(), got_u_sc[row].tolist())}
            ref_map = {int(g): float(s) for g, s in zip(ref_u.group_ids[row].tolist(), ref_u.scores[row].tolist())}
            assert got_map.keys() == ref_map.keys(), f"unpacked ids mismatch w={world} r={rank} row={row}"
            for gid in got_map:
                assert math.isclose(got_map[gid], ref_map[gid], rel_tol=1e-6, abs_tol=1e-6)

        # (c) Unpacked return_scores=False with caller-owned out_group_ids.
        out_gids = torch.full((max_batch, BUDGET_GROUPS), -99, dtype=torch.int32, device=device)
        got_o = isoindex.select_groups(
            sharded,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=False,
            shard_rank=rank_t,
            out_group_ids=out_gids,
        )
        assert got_o is not None and got_o.group_ids.data_ptr() == out_gids.data_ptr()
        ref_o = isoindex.select_groups(
            ref_b,
            index_query=iq,
            request_ids=local_req,
            query_positions=local_qpos,
            rope_positions=r_pos,
            sequence_lengths=local_seql,
            return_scores=False,
        )
        assert ref_o is not None
        torch.cuda.synchronize(device)
        for row in range(max_batch):
            assert set(out_gids[row].tolist()) == set(ref_o.group_ids[row].tolist())

    # 2. CUDA graph capture with rank mutated in-place between replays (verifies rank invariance).
    if world == 2:
        graph_rank = torch.tensor([0], dtype=torch.int64, device=device)
        graph_packed = torch.empty((max_batch, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
        # Warmup before capture
        isoindex.select_groups(
            sharded,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=True,
            packed_out=graph_packed,
            shard_rank=graph_rank,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=world,
        )
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            isoindex.select_groups(
                sharded,
                index_query=iq,
                request_ids=req_ids,
                query_positions=q_pos,
                rope_positions=r_pos,
                sequence_lengths=seql,
                return_scores=True,
                packed_out=graph_packed,
                shard_rank=graph_rank,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
        for rank in (0, 1):
            graph_rank.fill_(rank)
            g.replay()
            torch.cuda.synchronize(device)
            ref_bt.copy_(donor.compressed_block_table[:, rank::world])
            local_g = [_ref_strided_local_groups(s // COMPRESS_RATIO, rank, world) for s in seq_lens]
            local_seql = torch.tensor([g_ * COMPRESS_RATIO for g_ in local_g], dtype=torch.int32, device=device)
            local_qpos = torch.tensor([g_ * COMPRESS_RATIO - 1 if g_ > 0 else -1 for g_ in local_g], dtype=torch.int64, device=device)
            local_req = torch.tensor([r if local_g[r] > 0 else -1 for r in range(max_batch)], dtype=torch.int64, device=device)
            ref_pack = torch.empty_like(graph_packed)
            isoindex.select_groups(
                ref_b,
                index_query=iq,
                request_ids=local_req,
                query_positions=local_qpos,
                rope_positions=r_pos,
                sequence_lengths=local_seql,
                return_scores=True,
                packed_out=ref_pack,
                shard_rank=torch.tensor([rank], dtype=torch.int64, device=device),
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(graph_packed, ref_pack)

    # 3. Prefill Pass1Quad path (rows=136 > 128) with page_shard_world=W matches reference.
    pf_rows = 136
    pf_sharded_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=pf_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        page_shard_world=world,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    pf_ref_caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=pf_rows,
        max_seq_len=ref_max_seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        page_shard_world=1,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    pf_sharded = _make_shared_cache_binding(
        pf_sharded_caps, donor, compressed_block_table=donor.compressed_block_table.clone()
    )
    pf_ref_bt = torch.full(
        (max_batch, pf_ref_caps.compressed_table_width), -1, dtype=torch.int32, device=device
    )
    pf_ref = _make_shared_cache_binding(pf_ref_caps, donor, compressed_block_table=pf_ref_bt)

    pf_iq = torch.randn((pf_rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
    pf_req = torch.arange(pf_rows, dtype=torch.int64, device=device) % 3  # requests 0, 1, 2
    pf_qpos = torch.tensor(
        [seq_lens[int(r)] - 1 for r in pf_req.tolist()], dtype=torch.int64, device=device
    )
    pf_rpos = pf_qpos[:, None].contiguous()
    check_rank = world - 1
    pf_rank_t = torch.tensor([check_rank], dtype=torch.int64, device=device)
    pf_ref_bt.copy_(donor.compressed_block_table[:, check_rank::world])
    local_g_pf = [_ref_strided_local_groups(s // COMPRESS_RATIO, check_rank, world) for s in seq_lens]
    pf_local_seql = torch.tensor([g_ * COMPRESS_RATIO for g_ in local_g_pf], dtype=torch.int32, device=device)
    pf_local_qpos = torch.tensor(
        [local_g_pf[int(r)] * COMPRESS_RATIO - 1 for r in pf_req.tolist()],
        dtype=torch.int64,
        device=device,
    )
    pf_got = isoindex.select_groups(
        pf_sharded,
        index_query=pf_iq,
        request_ids=pf_req,
        query_positions=pf_qpos,
        rope_positions=pf_rpos,
        sequence_lengths=seql,
        return_scores=True,
        shard_rank=pf_rank_t,
    )
    assert pf_got is not None and pf_got.scores is not None
    pf_got_ids, pf_got_sc = pf_got.group_ids.clone(), pf_got.scores.clone()
    pf_expected = isoindex.select_groups(
        pf_ref,
        index_query=pf_iq,
        request_ids=pf_req,
        query_positions=pf_local_qpos,
        rope_positions=pf_rpos,
        sequence_lengths=pf_local_seql,
        return_scores=True,
    )
    assert pf_expected is not None and pf_expected.scores is not None
    torch.cuda.synchronize(device)
    for row in (0, 1, 2, 67, 135):
        got_map = {int(g): float(s) for g, s in zip(pf_got_ids[row].tolist(), pf_got_sc[row].tolist())}
        ref_map = {int(g): float(s) for g, s in zip(pf_expected.group_ids[row].tolist(), pf_expected.scores[row].tolist())}
        assert got_map.keys() == ref_map.keys(), f"Pass1Quad page_shard_world={world} row={row}"
        for gid in got_map:
            assert math.isclose(got_map[gid], ref_map[gid], rel_tol=1e-6, abs_tol=1e-6)

    # 4. commit_and_select_groups (hero single-token + multi-token verify) with page_shard_world=W.
    # Start both a fused binding and a cache_only+select_groups reference binding from identical state.
    if world == 2:
        for single_tok in (True, False):
            c_rows = 2 if single_tok else 8
            c_caps = isoindex.Caps(
                device=device,
                max_batch=2,
                max_raw_state_slots=2,
                max_q_rows=c_rows,
                max_seq_len=8192,
                num_main_cache_pages=160,
                num_compressed_cache_pages=160,
                q_heads=16,
                kv_heads=2,
                lsb_bits=4,
                page_shard_world=world,
                single_token_per_request=single_tok,
                position_axes=1,
                kv_dtype=torch.bfloat16,
            )
            b_fused, _, _ = _build_binding(c_caps)
            b_ref, _, _ = _build_binding(c_caps)
            _assign_contiguous_pages(b_fused, [6144, 6144])
            b_ref.main_block_table.copy_(b_fused.main_block_table)
            b_ref.compressed_block_table.copy_(b_fused.compressed_block_table)
            # Align weights/gauges/tables and ingest 4607 and 4605 tokens (close groups on next tokens).
            b_ref.index_q_norm_weight.copy_(b_fused.index_q_norm_weight)
            b_ref.index_k_norm_weight.copy_(b_fused.index_k_norm_weight)
            b_ref.rope_cos.copy_(b_fused.rope_cos)
            b_ref.rope_sin.copy_(b_fused.rope_sin)
            init_lens = [4607, 4607] if single_tok else [4606, 4605]
            hist_k = [
                torch.randn((ln, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.35
                for ln in init_lens
            ]
            hist_r = [torch.arange(ln, dtype=torch.int64, device=device)[:, None] for ln in init_lens]
            _populate_history_sharing_caches(b_fused, hist_k, hist_r)
            b_ref.isoindex_msb.copy_(b_fused.isoindex_msb)
            b_ref.isoindex_lsb.copy_(b_fused.isoindex_lsb)
            b_ref.isoindex_scale.copy_(b_fused.isoindex_scale)
            b_ref.raw_k_ring.copy_(b_fused.raw_k_ring)
            b_ref.raw_logical_positions.copy_(b_fused.raw_logical_positions)
            b_ref.raw_rope_positions.copy_(b_fused.raw_rope_positions)
            b_ref.raw_interval_start_positions.copy_(b_fused.raw_interval_start_positions)

            c_iq = torch.randn((c_rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
            c_ik = torch.randn((c_rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
            if single_tok:
                c_req = torch.tensor([0, 1], dtype=torch.int64, device=device)
                c_pos = torch.tensor([4607, 4607], dtype=torch.int64, device=device)
                c_seql = torch.tensor([4608, 4608], dtype=torch.int32, device=device)
                c_qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
            else:
                c_req = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64, device=device)
                c_pos = torch.tensor([4606, 4607, 4608, 4609, 4605, 4606, 4607, 4608], dtype=torch.int64, device=device)
                c_seql = torch.tensor([4610, 4609], dtype=torch.int32, device=device)
                c_qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
            c_rpos = c_pos[:, None].contiguous()
            c_pref = torch.zeros((2,), dtype=torch.bool, device=device)
            c_rank = torch.tensor([1], dtype=torch.int64, device=device)
            p_fused = torch.empty((c_rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
            p_ref = torch.empty((c_rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)

            assert (
                isoindex.commit_and_select_groups(
                    b_fused,
                    index_query=c_iq,
                    raw_index_key=c_ik,
                    request_ids=c_req,
                    query_positions=c_pos,
                    rope_positions=c_rpos,
                    sequence_lengths=c_seql,
                    commit_compressed_block_table=b_fused.compressed_block_table,
                    commit_query_positions=c_pos,
                    commit_sequence_lengths=c_seql,
                    is_prefilling=c_pref,
                    return_scores=True,
                    query_start_loc=None if single_tok else c_qsl,
                    packed_out=p_fused,
                    shard_rank=c_rank,
                    shard_page_groups=PAGE_SIZE_GROUPS,
                    shard_world_size=world,
                )
                is None
            )
            isoindex.run(
                b_ref,
                query=torch.zeros((c_rows, 16, 256), dtype=torch.bfloat16, device=device),
                index_query=c_iq,
                raw_index_key=c_ik,
                request_ids=c_req,
                query_positions=c_pos,
                rope_positions=c_rpos,
                sequence_lengths=c_seql,
                query_start_loc=c_qsl,
                num_accepted_tokens=torch.ones((2,), dtype=torch.int32, device=device),
                is_prefilling=c_pref,
                cache_only=True,
            )
            isoindex.select_groups(
                b_ref,
                index_query=c_iq,
                request_ids=c_req,
                query_positions=c_pos,
                rope_positions=c_rpos,
                sequence_lengths=c_seql,
                return_scores=True,
                packed_out=p_ref,
                shard_rank=c_rank,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=world,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(b_fused.raw_k_ring, b_ref.raw_k_ring)
            assert torch.equal(b_fused.isoindex_msb, b_ref.isoindex_msb)
            assert torch.equal(b_fused.isoindex_lsb, b_ref.isoindex_lsb)
            assert torch.equal(b_fused.isoindex_scale, b_ref.isoindex_scale)
            assert torch.equal(p_fused, p_ref), f"commit_and_select_groups mismatch single_tok={single_tok}"


def test_out_group_ids_commit_meta_mismatch_and_torch_compile_fullgraph():
    """Verify out_group_ids parity, distinct commit metadata guards, and fullgraph torch.compile."""
    device = _require_isoindex_device()
    torch.manual_seed(2045)

    max_batch, rows = 2, 8
    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=rows,
        max_seq_len=4096,
        num_main_cache_pages=80,
        num_compressed_cache_pages=80,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps)
    _assign_contiguous_pages(binding, [4096, 4096])
    hist_k = [
        torch.randn((2560, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4,
        torch.randn((2560, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4,
    ]
    hist_r = [torch.arange(2560, dtype=torch.int64, device=device)[:, None] for _ in range(2)]
    _populate_history_via_cache_only(binding, hist_k, hist_r)

    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    ik = torch.randn((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    req_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64, device=device)
    q_pos = torch.tensor([2560, 2561, 2562, 2563, 2560, 2561, 2562, 2563], dtype=torch.int64, device=device)
    r_pos = q_pos[:, None].contiguous()
    seql = torch.tensor([2564, 2564], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)
    rank_t = torch.tensor([0], dtype=torch.int64, device=device)

    # 1. out_group_ids parity vs scratch LocalSelection + mutual exclusion with packed_out.
    eager_scratch = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=True,
    )
    assert eager_scratch is not None and eager_scratch.scores is not None
    ref_ids, ref_sc = eager_scratch.group_ids.clone(), eager_scratch.scores.clone()

    caller_gids = torch.full((rows, BUDGET_GROUPS), -7, dtype=torch.int32, device=device)
    eager_caller = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=True,
        out_group_ids=caller_gids,
    )
    assert eager_caller is not None and eager_caller.scores is not None
    assert eager_caller.group_ids.data_ptr() == caller_gids.data_ptr()
    torch.cuda.synchronize(device)
    for row in range(rows):
        assert set(caller_gids[row].tolist()) == set(ref_ids[row].tolist())
    assert torch.allclose(
        torch.sort(eager_caller.scores, dim=-1).values,
        torch.sort(ref_sc, dim=-1).values,
    )

    packed_buf = torch.empty((rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="mutually exclusive"):
        isoindex.select_groups(
            binding,
            index_query=iq,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            packed_out=packed_buf,
            shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=2,
            out_group_ids=caller_gids,
        )

    # 2. commit_and_select_groups with distinct commit metadata fails closed without sentinel overrides,
    #    and succeeds when sentinel overrides are provided.
    with pytest.raises(ValueError, match="sentinel overrides"):
        isoindex.commit_and_select_groups(
            binding,
            index_query=iq,
            raw_index_key=ik,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            commit_compressed_block_table=binding.compressed_block_table,
            commit_query_positions=q_pos.clone(),
            commit_sequence_lengths=seql.clone(),
            is_prefilling=pref,
            query_start_loc=qsl,
        )

    iso_req = req_ids.clone()
    iso_pos = q_pos.clone()
    iso_seq = torch.cat([seql, torch.zeros((1,), dtype=torch.int32, device=device)])
    iso_raw = torch.cat([binding.raw_state_slot_ids, torch.full((1,), -1, dtype=torch.int64, device=device)])
    sel_override = isoindex.commit_and_select_groups(
        binding,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        commit_compressed_block_table=binding.compressed_block_table,
        commit_query_positions=q_pos.clone(),
        commit_sequence_lengths=seql.clone(),
        is_prefilling=pref,
        iso_request_ids=iso_req,
        iso_query_positions=iso_pos,
        iso_sequence_lengths=iso_seq,
        commit_iso_request_ids=iso_req,
        commit_iso_query_positions=iso_pos,
        commit_iso_sequence_lengths=iso_seq,
        commit_iso_raw_state_slot_ids=iso_raw,
        return_scores=True,
        query_start_loc=qsl,
    )
    assert sel_override is not None and sel_override.scores is not None
    override_ids = sel_override.group_ids.clone()

    # 3. torch.compile(fullgraph=True) for select_groups (out_group_ids & packed_out) and commit_and_select_groups.
    @torch.compile(fullgraph=True)
    def _compiled_select_out_gids(q_in, out_g):
        isoindex.select_groups(
            binding,
            index_query=q_in,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=False,
            out_group_ids=out_g,
        )
        return out_g

    @torch.compile(fullgraph=True)
    def _compiled_select_packed(q_in, p_out):
        isoindex.select_groups(
            binding,
            index_query=q_in,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            return_scores=False,
            packed_out=p_out,
            shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=2,
        )
        return p_out

    @torch.compile(fullgraph=True)
    def _compiled_commit_select_unpacked(q_in, k_in):
        sel = isoindex.commit_and_select_groups(
            binding,
            index_query=q_in,
            raw_index_key=k_in,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            commit_compressed_block_table=binding.compressed_block_table,
            commit_query_positions=q_pos,
            commit_sequence_lengths=seql,
            is_prefilling=pref,
            return_scores=True,
            query_start_loc=qsl,
        )
        assert sel is not None and sel.scores is not None
        return sel.group_ids.clone(), sel.scores.clone()

    @torch.compile(fullgraph=True)
    def _compiled_commit_select_packed(q_in, k_in, p_out):
        isoindex.commit_and_select_groups(
            binding,
            index_query=q_in,
            raw_index_key=k_in,
            request_ids=req_ids,
            query_positions=q_pos,
            rope_positions=r_pos,
            sequence_lengths=seql,
            commit_compressed_block_table=binding.compressed_block_table,
            commit_query_positions=q_pos,
            commit_sequence_lengths=seql,
            is_prefilling=pref,
            return_scores=False,
            query_start_loc=qsl,
            packed_out=p_out,
            shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS,
            shard_world_size=2,
        )
        return p_out

    cg_out = torch.empty((rows, BUDGET_GROUPS), dtype=torch.int32, device=device)
    _compiled_select_out_gids(iq, cg_out)
    ref_noscore = isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=False,
    )
    assert ref_noscore is not None
    ref_noscore_ids = ref_noscore.group_ids.clone()
    cp_out = torch.empty((rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    _compiled_select_packed(iq, cp_out)
    ref_packed = torch.empty_like(cp_out)
    isoindex.select_groups(
        binding,
        index_query=iq,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        return_scores=True,
        packed_out=ref_packed,
        shard_rank=rank_t,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    cc_ids, cc_sc = _compiled_commit_select_unpacked(iq, ik)
    ccp_out = torch.empty((rows, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    _compiled_commit_select_packed(iq, ik, ccp_out)
    torch.cuda.synchronize(device)

    for row in range(rows):
        assert set(cg_out[row].tolist()) == set(ref_noscore_ids[row].tolist())
        assert set(cc_ids[row].tolist()) == set(override_ids[row].tolist())
    assert torch.isfinite(cc_sc).all()
    assert torch.equal(cp_out, ref_packed)
    assert torch.equal(ccp_out, ref_packed)


def test_multi_commit_negative_pos_guard_and_pdl_kill_switch_gpu(monkeypatch):
    """Verify MultiCommit Phase 2B negative-position guard and B12X_SM120_CONSUMER_PDL=0 parity."""
    device = _require_isoindex_device()
    from b12x.attention.isoindex._contract import _query_from_caps, compile_isoindex
    from b12x.attention.isoindex._tuning import TUNING
    from b12x.preparation import FrozenMapping

    torch.manual_seed(2046)

    # 1. Negative query_position on a row whose request_id == r must not write OOB into raw_k_ring.
    max_batch, rows = 2, 4
    caps = isoindex.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=rows,
        max_seq_len=1024,
        num_main_cache_pages=16,
        num_compressed_cache_pages=16,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=False,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    binding, _, _ = _build_binding(caps)
    _assign_contiguous_pages(binding, [512, 512])
    binding.raw_k_ring.fill_(3.0)
    binding.raw_logical_positions.fill_(-99)
    binding.raw_rope_positions.fill_(-99)

    iq = torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.3
    ik = torch.ones((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 2.0
    req_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)
    # Row 3 has request_id=1 and negative commit_iso_query_positions=-5 (tests Phase 2B pos_c >= 0 guard).
    q_pos = torch.tensor([4, 5, 8, 9], dtype=torch.int64, device=device)
    bad_commit_pos = torch.tensor([4, 5, 8, -5], dtype=torch.int64, device=device)
    r_pos = torch.tensor([[4], [5], [8], [9]], dtype=torch.int64, device=device)
    seql = torch.tensor([6, 10], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    pref = torch.zeros((max_batch,), dtype=torch.bool, device=device)
    iso_seq = torch.tensor([6, 10, 0], dtype=torch.int32, device=device)
    iso_raw = torch.tensor([0, 1, -1], dtype=torch.int64, device=device)

    isoindex.commit_and_select_groups(
        binding,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=r_pos,
        sequence_lengths=seql,
        commit_compressed_block_table=binding.compressed_block_table,
        commit_query_positions=q_pos,
        commit_sequence_lengths=seql,
        is_prefilling=pref,
        iso_request_ids=req_ids,
        iso_query_positions=q_pos,
        iso_sequence_lengths=iso_seq,
        commit_iso_request_ids=req_ids,
        commit_iso_query_positions=bad_commit_pos,
        commit_iso_sequence_lengths=iso_seq,
        commit_iso_raw_state_slot_ids=iso_raw,
        query_start_loc=qsl,
    )
    torch.cuda.synchronize(device)
    # Valid rows (req 0 pos 4,5 -> slots 0,1; req 1 pos 8 -> slot 0) committed; untouched slots keep sentinel.
    assert binding.raw_logical_positions[0, 0].item() == 4
    assert binding.raw_logical_positions[0, 1].item() == 5
    assert binding.raw_logical_positions[1, 0].item() == 8
    assert binding.raw_logical_positions[1, 1].item() == -99
    assert binding.raw_logical_positions[1, 2].item() == -99
    assert binding.raw_logical_positions[1, 3].item() == -99

    # 2. B12X_SM120_CONSUMER_PDL=0 compiles distinct non-PDL programs and matches default PDL=ON parity.
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_ISOINDEX_PDL", raising=False)
    pdl_caps = isoindex.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=2,
        max_seq_len=4096,
        num_main_cache_pages=64,
        num_compressed_cache_pages=64,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.bfloat16,
    )
    query_payload = _query_from_caps(pdl_caps, FrozenMapping()).program_payload()
    cfg_payload = TUNING.encode_config(TUNING.default_config(_query_from_caps(pdl_caps, FrozenMapping()), None))
    ordinal = int(device.index if device.index is not None else torch.cuda.current_device())

    b_pdl_on, _, _ = _build_binding(pdl_caps)
    prog_on = compile_isoindex(query_payload, cfg_payload, ordinal)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    b_pdl_off = _make_shared_cache_binding(
        pdl_caps, b_pdl_on, compressed_block_table=b_pdl_on.compressed_block_table.clone()
    )
    prog_off = compile_isoindex(query_payload, cfg_payload, ordinal)
    assert prog_off is not prog_on
    assert prog_off.cutedsl["pass1"] is not prog_on.cutedsl["pass1"]
    assert prog_off.cutedsl["topk_expand"] is not prog_on.cutedsl["topk_expand"]

    _assign_contiguous_pages(b_pdl_on, [3072, 3072])
    b_pdl_off.compressed_block_table.copy_(b_pdl_on.compressed_block_table)
    hist_k = [
        torch.randn((3072, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
        for _ in range(2)
    ]
    hist_r = [torch.arange(3072, dtype=torch.int64, device=device)[:, None] for _ in range(2)]
    _populate_history_sharing_caches(b_pdl_on, hist_k, hist_r)

    test_iq = torch.randn((2, INDEX_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    test_req = torch.tensor([0, 1], dtype=torch.int64, device=device)
    test_pos = torch.tensor([3071, 3071], dtype=torch.int64, device=device)
    test_rpos = test_pos[:, None].contiguous()
    test_seql = torch.tensor([3072, 3072], dtype=torch.int32, device=device)
    test_rank = torch.tensor([0], dtype=torch.int64, device=device)
    p_on = torch.empty((2, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    p_off = torch.empty((2, BUDGET_GROUPS * 2), dtype=torch.int32, device=device)
    isoindex.select_groups(
        b_pdl_on,
        index_query=test_iq,
        request_ids=test_req,
        query_positions=test_pos,
        rope_positions=test_rpos,
        sequence_lengths=test_seql,
        return_scores=True,
        packed_out=p_on,
        shard_rank=test_rank,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    isoindex.select_groups(
        b_pdl_off,
        index_query=test_iq,
        request_ids=test_req,
        query_positions=test_pos,
        rope_positions=test_rpos,
        sequence_lengths=test_seql,
        return_scores=True,
        packed_out=p_off,
        shard_rank=test_rank,
        shard_page_groups=PAGE_SIZE_GROUPS,
        shard_world_size=2,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(p_on, p_off)
