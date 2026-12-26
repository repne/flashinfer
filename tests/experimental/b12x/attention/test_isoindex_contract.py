"""CPU-only contract, gauge, facade, and tuning tests for b12x.attention.isoindex."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import sys
from pathlib import Path

import pytest
import torch

from b12x.attention import isoindex
from b12x.attention.isoindex._contract import (
    BUDGET_GROUPS,
    PAGE_SIZE_GROUPS,
    PAGE_TOKENS,
    SELECTION_WIDTH,
    _DECODE_DIRECT_ROW_CAP,
    _MAX_CANDS_PER_ROW_CAP,
    _MaterializedPlan,
    _canonical_abi,
    _materialize,
    _query_from_caps,
    _scratch_layout,
    _use_decode_selector,
)
from b12x.attention.isoindex._gauges import (
    GAUGE_FIELDS,
    GAUGE_FORMAT_VERSION,
    MOMENTS_FORMAT_VERSION,
    MOMENT_TENSOR_FIELDS,
    IsoIndexGauge,
    IsoIndexMoments,
    blend_domain_moments,
    blend_nope_moments,
    build_identity_gauge,
    compute_gauge_moments,
    compute_nested_tables,
    fit_centered_bures_gauge,
    fit_centered_bures_gauge_from_moments,
    gauge_file_sha256,
    load_gauges,
    load_moments,
    merge_gauge_moments,
    save_gauges,
    save_moments,
    validate_gauge_numerics,
)
from b12x.attention.isoindex._tuning import IsoIndexConfig, IsoIndexQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping


def _make_caps(**overrides):
    defaults = dict(
        device="cuda:0",
        max_batch=8,
        max_raw_state_slots=16,
        max_q_rows=8,
        max_seq_len=262144,
        num_main_cache_pages=2048,
        num_compressed_cache_pages=2048,
        main_page_size=128,
        compressed_page_size=32,
        q_heads=16,
        kv_heads=2,
        lsb_bits=4,
        z_param=1.0,
        single_token_per_request=True,
        position_axes=1,
        kv_dtype=torch.float8_e4m3fn,
        selected_forward_fp8=False,
    )
    defaults.update(overrides)
    return isoindex.Caps(**defaults)


def test_cache_requirements_2p4b_and_2p2b():
    req4 = isoindex.cache_requirements(
        main_page_size=128, kv_heads=2, lsb_bits=4, kv_dtype=torch.float8_e4m3fn
    )
    assert req4.main_k_page_shape == (128, 2, 256)
    assert req4.main_k_page_nbytes == 65536
    assert req4.main_kv_page_nbytes == 131072
    assert req4.isoindex_msb_page_shape == (32, 32)
    assert req4.isoindex_lsb_page_shape == (32, 64)
    assert req4.isoindex_scale_page_shape == (32,)
    assert req4.isoindex_msb_page_nbytes == 1024
    assert req4.isoindex_lsb_page_nbytes == 2048
    assert req4.isoindex_scale_page_nbytes == 64
    assert req4.isoindex_page_nbytes == 3136  # 24.5 B/tok * 128 tok
    assert req4.raw_ring_capacity == 4
    assert req4.selection_width == 2051

    req2 = isoindex.cache_requirements(
        main_page_size=128, kv_heads=2, lsb_bits=2, kv_dtype=torch.float8_e4m3fn
    )
    assert req2.isoindex_lsb_page_shape == (32, 32)
    assert req2.isoindex_lsb_page_nbytes == 1024
    assert req2.isoindex_page_nbytes == 2112  # 16.5 B/tok * 128 tok

    req_spec = isoindex.cache_requirements(
        main_page_size=128,
        kv_heads=1,
        lsb_bits=4,
        position_axes=3,
        max_speculative_tokens=3,
        kv_dtype=torch.float8_e4m3fn,
    )
    assert req_spec.main_k_page_nbytes == 32768
    assert req_spec.raw_ring_capacity == 8
    assert req_spec.raw_rope_positions_shape == (8, 3)

    with pytest.raises(ValueError, match="main_page_size=128"):
        isoindex.cache_requirements(main_page_size=64, lsb_bits=4)
    with pytest.raises(ValueError, match="lsb_bits"):
        isoindex.cache_requirements(main_page_size=128, lsb_bits=3)


def test_caps_and_tuning_validation():
    caps = _make_caps()
    assert caps.max_groups == 262144 // 4
    assert caps.main_table_width == 2048
    assert caps.compressed_table_width == 2048
    assert caps.selection_width == SELECTION_WIDTH

    query = _query_from_caps(caps, FrozenMapping())
    assert isinstance(query, IsoIndexQuery)
    TUNING.validate_query(query, None)
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="rtx pro 6000",
    )
    cfg = TUNING.default_config(query, sm120)
    assert cfg == IsoIndexConfig(
        backend="cutedsl", sparse_gqa_direct_kv_warps=2, sparse_gqa_split_cta_cap=0
    )
    TUNING.validate_config(query, cfg, sm120)
    assert IsoIndexConfig.from_config(FrozenMapping(cfg.to_dict())) == cfg

    # Direct prefill (> split_row_limit) promotes to 4 direct KV warps on SM120.
    prefill_caps = _make_caps(
        max_batch=1,
        max_q_rows=2048,
        single_token_per_request=False,
    )
    prefill_query = _query_from_caps(prefill_caps, FrozenMapping())
    prefill_cfg = TUNING.default_config(prefill_query, sm120)
    assert prefill_cfg.sparse_gqa_direct_kv_warps == 4

    with pytest.raises(ValueError, match="single_token_per_request"):
        _make_caps(max_batch=4, max_q_rows=8, single_token_per_request=True)
    with pytest.raises(ValueError, match="z_param"):
        _make_caps(z_param=0.0)
    with pytest.raises(ValueError, match="mrope_sections"):
        _make_caps(position_axes=3, mrope_sections=None)


def test_plan_declaration_and_scratch_layout_alignment():
    caps = _make_caps(max_batch=16, max_q_rows=16, max_seq_len=262144)
    declared = isoindex.plan(caps)
    assert declared.contract is TUNING
    assert declared.query.lsb_bits == 4
    assert declared.query.single_token_per_request is True

    layout = _scratch_layout(caps)
    assert layout.max_batch_groups == 16 * (262144 // 4)
    assert layout.max_cands_per_row == 262144 // 4
    assert layout.max_cand_entries == layout.max_batch_groups
    assert layout.total_nbytes % 256 == 0
    assert layout.staging_q_offset is None
    for field_name in (
        "q_tilde_offset",
        "q_fp8_offset",
        "q_meta_offset",
        "hist_L_offset",
        "hist_U_offset",
        "lu_scratch_offset",
        "thresh_offset",
        "surv_ids_offset",
        "cand_ids_offset",
        "cand_scores_offset",
        "counters_offset",
        "pack_k_offset",
        "pack_slots_offset",
        "safe_req_offset",
        "safe_pos_offset",
        "safe_seq_offset",
        "safe_raw_slots_offset",
        "topk_group_ids_offset",
        "topk_group_scores_offset",
        "partial_output_offset",
        "partial_lse_offset",
    ):
        assert getattr(layout, field_name) % 256 == 0, field_name

    # 1-axis ABI reads index_query/raw_index_key natively with zero staging scratch;
    # 3-axis MRoPE allocates a 256B-aligned staging_q buffer for prepare_index_query.
    assert layout.staging_q_offset is None

    mrope_caps = _make_caps(
        max_batch=4,
        max_q_rows=8,
        max_seq_len=8192,
        single_token_per_request=False,
        position_axes=3,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=True,
    )
    mrope_layout = _scratch_layout(mrope_caps)
    assert mrope_layout.staging_q_offset is not None and mrope_layout.staging_q_offset % 256 == 0

    # Verify pairwise non-overlapping scratch regions inside total_nbytes.
    ws_rows = layout.workspace_q_rows
    bg = layout.max_batch_groups
    ce = layout.max_cand_entries
    intervals = [
        ("q_tilde", layout.q_tilde_offset, ws_rows * 4 * 128 * 4),
        ("q_fp8", layout.q_fp8_offset, ws_rows * 4 * 128 * 1),
        ("q_meta", layout.q_meta_offset, ws_rows * 28 * 4),
        ("hist_L", layout.hist_L_offset, ws_rows * 1024 * 4),
        ("hist_U", layout.hist_U_offset, ws_rows * 1024 * 4),
        ("lu_scratch", layout.lu_scratch_offset, bg * 4),
        ("thresh", layout.thresh_offset, ws_rows * 2 * 4),
        ("surv_ids", layout.surv_ids_offset, ce * 4),
        ("cand_ids", layout.cand_ids_offset, ce * 4),
        ("cand_scores", layout.cand_scores_offset, ce * 4),
        ("counters", layout.counters_offset, ws_rows * 3 * 4),
        ("pack_k", layout.pack_k_offset, layout.max_pack_groups * 128 * 2),
        ("pack_slots", layout.pack_slots_offset, layout.max_pack_groups * 4),
        ("safe_req", layout.safe_req_offset, caps.max_q_rows * 8),
        ("safe_pos", layout.safe_pos_offset, caps.max_q_rows * 8),
        ("safe_seq", layout.safe_seq_offset, (caps.max_batch + 1) * 4),
        ("safe_raw_slots", layout.safe_raw_slots_offset, (caps.max_batch + 1) * 8),
        ("topk_group_ids", layout.topk_group_ids_offset, caps.max_q_rows * BUDGET_GROUPS * 4),
        ("topk_group_scores", layout.topk_group_scores_offset, caps.max_q_rows * BUDGET_GROUPS * 4),
        (
            "partial_output",
            layout.partial_output_offset,
            layout.max_split_row_product * caps.q_heads * caps.head_dim * 4,
        ),
        (
            "partial_lse",
            layout.partial_lse_offset,
            layout.max_split_row_product * caps.q_heads * 4,
        ),
    ]
    intervals.sort(key=lambda item: item[1])
    prev_end = 0
    for name, start, nbytes in intervals:
        assert start >= prev_end, f"scratch overlap at {name}: {start} < {prev_end}"
        assert nbytes > 0, name
        end = start + nbytes
        assert end <= layout.total_nbytes, f"{name} exceeds total_nbytes"
        prev_end = end

    mat = _materialize(caps, _canonical_abi(caps), IsoIndexConfig())
    assert isinstance(mat, _MaterializedPlan)
    specs = mat.scratch_specs()
    assert len(specs) == 1
    assert specs[0].nbytes == layout.total_nbytes

    # Single-request prefill collapses pack_groups by 4x only when max_speculative_tokens == 0,
    # and caps per-row candidate arrays at 32,768 when full 16 B/entry scratch exceeds budget.
    prefill_caps = _make_caps(
        max_batch=1,
        max_q_rows=4096,
        max_seq_len=262144,
        single_token_per_request=False,
    )
    prefill_layout = _scratch_layout(prefill_caps)
    assert prefill_layout.max_pack_groups == 1024
    assert prefill_layout.max_cands_per_row == _MAX_CANDS_PER_ROW_CAP
    expected_rows_fit = (256 << 20) // (65536 * 4 + _MAX_CANDS_PER_ROW_CAP * 12)
    assert prefill_layout.max_batch_groups == expected_rows_fit * 65536
    assert prefill_layout.max_cand_entries == expected_rows_fit * _MAX_CANDS_PER_ROW_CAP

    # 1M-context decode/verification up to 128 rows stays on direct decode selector in 1 pass.
    verify_1m_caps = _make_caps(
        max_batch=16,
        max_raw_state_slots=16,
        max_q_rows=128,
        max_seq_len=1048576,
        num_main_cache_pages=8192,
        num_compressed_cache_pages=8192,
        single_token_per_request=False,
    )
    verify_1m_layout = _scratch_layout(verify_1m_caps)
    assert _DECODE_DIRECT_ROW_CAP == 128
    assert _use_decode_selector(128) is True
    assert _use_decode_selector(129) is False
    assert verify_1m_layout.max_batch_groups // verify_1m_caps.max_groups == 128
    assert verify_1m_layout.max_cands_per_row == _MAX_CANDS_PER_ROW_CAP

    # High z_param (> 3.0) keeps per-row candidate buffers uncapped and aligns
    # max_batch_groups to an exact multiple of max_groups (no wasted partial tail).
    high_z_caps = _make_caps(
        max_batch=1,
        max_q_rows=4096,
        max_seq_len=262144,
        z_param=4.0,
        score_workspace_bytes=1_500_000,
        single_token_per_request=False,
    )
    high_z_layout = _scratch_layout(high_z_caps)
    assert high_z_layout.max_cands_per_row == high_z_caps.max_groups
    assert high_z_layout.max_cand_entries == high_z_layout.max_batch_groups
    assert high_z_layout.max_batch_groups == high_z_caps.max_groups

    spec_caps = _make_caps(
        max_batch=1,
        max_q_rows=16,
        max_seq_len=8192,
        max_speculative_tokens=3,
        single_token_per_request=False,
    )
    assert _scratch_layout(spec_caps).max_pack_groups == 16


def test_tables_and_identity_gauge_cpu():
    for lsb_bits in (2, 4):
        tables = isoindex.allocate_tables(lsb_bits, "cpu")
        levels = 1 << lsb_bits
        assert tables.lut.shape == (4 * levels,)
        assert tables.sub_thresh.shape == (4, levels - 1)
        assert torch.isfinite(tables.lut).all()
        assert torch.isfinite(tables.sub_thresh).all()
        # Centroids are strictly increasing across all 4*levels bins.
        assert bool((tables.lut[1:] > tables.lut[:-1]).all().item())
        lut2, sub2 = compute_nested_tables(lsb_bits, "cpu")
        assert torch.equal(tables.lut, lut2)
        assert torch.equal(tables.sub_thresh, sub2)

    ident = build_identity_gauge("cpu")
    validate_gauge_numerics(ident)
    assert torch.equal(ident.mu_k_nope, torch.zeros(64))
    assert torch.equal(ident.gq_rope, torch.ones(64))
    assert torch.equal(ident.gk_rope, torch.ones(64))
    assert torch.equal(ident.GQ_nope, torch.eye(64))
    assert torch.equal(ident.GK_nope, torch.eye(64))


def test_fit_centered_bures_gauge_cpu_math():
    gen = torch.Generator(device="cpu").manual_seed(42)
    q = torch.randn((512, 128), generator=gen)
    k = torch.randn((512, 128), generator=gen) * 1.5
    k[:, 64:] += 0.75
    gauge = fit_centered_bures_gauge(q, k)
    validate_gauge_numerics(gauge, max_dual_error=1e-4)

    # Verify exact inner-product preservation on centered keys:
    # <G_Q q, G_K (k - mu)> == <q, k - mu>.
    kc = k.clone()
    kc[:, 64:] -= gauge.mu_k_nope
    exact_dots = (q[:16] * kc[:16]).sum(dim=-1)
    q_t = torch.cat([q[:16, :64] * gauge.gq_rope, q[:16, 64:] @ gauge.GQ_nope], dim=-1)
    k_t = torch.cat([kc[:16, :64] * gauge.gk_rope, kc[:16, 64:] @ gauge.GK_nope], dim=-1)
    dual_dots = (q_t * k_t).sum(dim=-1)
    assert torch.allclose(exact_dots, dual_dots, atol=1e-4, rtol=1e-4)


def test_load_gauges_pt_and_safetensors_and_errors(tmp_path: Path):
    layers = (3, 7, 11)
    g0 = build_identity_gauge("cpu")
    pt_path = tmp_path / "gauges.pt"
    torch.save({layer: g0.as_dict() for layer in layers}, pt_path)

    loaded = load_gauges(pt_path, expected_layers=layers, device="cpu")
    assert tuple(loaded.keys()) == layers
    for layer in layers:
        for field_name in GAUGE_FIELDS:
            assert torch.equal(getattr(loaded[layer], field_name), getattr(g0, field_name))

    expected_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    assert gauge_file_sha256(pt_path) == expected_sha

    # Missing expected layer fails closed.
    with pytest.raises(ValueError, match="missing QSA layers"):
        load_gauges(pt_path, expected_layers=(3, 7, 11, 15), device="cpu")

    # Asymmetric GQ_nope fails closed.
    bad = g0.as_dict()
    bad["GQ_nope"] = bad["GQ_nope"].clone()
    bad["GQ_nope"][0, 1] = 0.25
    bad_path = tmp_path / "bad_sym.pt"
    torch.save({3: bad}, bad_path)
    with pytest.raises(ValueError, match="not symmetric"):
        load_gauges(bad_path, expected_layers=(3,), device="cpu")

    # Non-dual (GQ @ GK != I) fails closed.
    bad_dual = g0.as_dict()
    bad_dual["GQ_nope"] = 2.0 * torch.eye(64)
    bad_dual_path = tmp_path / "bad_dual.pt"
    torch.save({3: bad_dual}, bad_dual_path)
    with pytest.raises(ValueError, match="GQ_nope @ GK_nope"):
        load_gauges(bad_dual_path, expected_layers=(3,), device="cpu")

    # Safetensors format roundtrip.
    safetensors = pytest.importorskip("safetensors.torch")
    st_path = tmp_path / "gauges.safetensors"
    flat = {
        f"layer_{layer}.{name}": getattr(g0, name).clone()
        for layer in layers
        for name in GAUGE_FIELDS
    }
    safetensors.save_file(flat, str(st_path))
    loaded_st = load_gauges(st_path, expected_layers=layers, device="cpu")
    assert tuple(loaded_st.keys()) == layers
    for layer in layers:
        for field_name in GAUGE_FIELDS:
            assert torch.equal(
                getattr(loaded_st[layer], field_name), getattr(g0, field_name)
            )


def test_streaming_moments_blending_dsa_weights_and_safetensors_roundtrip(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(777)
    q1 = torch.randn((120, 4, 128), generator=gen) * 1.1 + 0.2
    k1 = torch.randn((300, 128), generator=gen) * 0.9 + 0.6
    q2 = torch.randn((80, 4, 128), generator=gen) * 1.4 - 0.3
    k2 = torch.randn((200, 128), generator=gen) * 1.2 - 0.9

    # 1. Exact streaming parallel-axis equivalence vs raw concatenation
    g_cat = fit_centered_bures_gauge(torch.cat([q1, q2], dim=0), torch.cat([k1, k2], dim=0))
    m1 = compute_gauge_moments(q1, k1)
    m2 = compute_gauge_moments(q2, k2)
    m_merged = merge_gauge_moments([m1, m2], weights=None)
    g_stream = fit_centered_bures_gauge_from_moments(m_merged, device="cpu")
    for fld in GAUGE_FIELDS:
        diff = (getattr(g_cat, fld) - getattr(g_stream, fld)).abs().max().item()
        assert diff < 1e-5, f"streaming merge mismatch on {fld}: {diff}"

    # 2. Offline NoPE-only blending freezes RoPE exactly while mixing NoPE parallel-axis covariance
    g_base = fit_centered_bures_gauge_from_moments(m1, device="cpu")
    m_blend = blend_nope_moments(m1, m2, w_nope=0.35, w_rope=0.0)
    g_blend = fit_centered_bures_gauge_from_moments(m_blend, device="cpu")
    assert torch.equal(g_blend.gq_rope, g_base.gq_rope)
    assert torch.equal(g_blend.gk_rope, g_base.gk_rope)
    exp_mu = (0.65 * m1.mu_k_nope + 0.35 * m2.mu_k_nope).float()
    assert (g_blend.mu_k_nope - exp_mu).abs().max().item() < 1e-5
    validate_gauge_numerics(g_blend, max_dual_error=1e-4)

    # 3. Multi-domain blending: pooled RoPE matches global pool; NoPE follows explicit weights
    m_dom = blend_domain_moments(
        {"prose": m1, "code": m2},
        nope_weights={"prose": 0.7, "code": 0.3},
        rope_weights=None,
    )
    assert (m_dom.k_pair - m_merged.k_pair).abs().max().item() < 1e-12
    assert (m_dom.q_pair - m_merged.q_pair).abs().max().item() < 1e-12
    exp_mu_dom = 0.7 * m1.mu_k_nope + 0.3 * m2.mu_k_nope
    assert (m_dom.mu_k_nope - exp_mu_dom).abs().max().item() < 1e-12

    # 4. Weighted DSA query-head moments match manual |w_h|-weighted second moments
    weights = torch.randn((120, 4), generator=gen)
    m_weighted = compute_gauge_moments(q1, k1, q_weights=weights)
    qw = q1.reshape(-1, 128).double() * weights.reshape(-1, 1).double().abs()
    denom = (weights.reshape(-1).double() ** 2).sum()
    exp_sq = (qw[:, 64:].T @ qw[:, 64:]) / denom
    assert (m_weighted.cov_q_nope - exp_sq).abs().max().item() < 1e-12

    # 5. Atomic .safetensors + .pt round-trip bit-exact parity for gauges and moments
    safetensors = pytest.importorskip("safetensors")
    for ext in (".safetensors", ".pt"):
        gp = tmp_path / f"gauges{ext}"
        mp = tmp_path / f"moments{ext}"
        save_gauges({3: g_blend, 19: g_cat}, gp, metadata={"source": "unit_test"})
        g_loaded = load_gauges(gp, expected_layers=(3, 19), device="cpu")
        assert tuple(g_loaded.keys()) == (3, 19)
        for li, ref_g in ((3, g_blend), (19, g_cat)):
            for fld in GAUGE_FIELDS:
                assert torch.equal(getattr(g_loaded[li], fld), getattr(ref_g, fld))
        if ext == ".safetensors":
            with safetensors.safe_open(str(gp), framework="pt", device="cpu") as fh:
                meta = fh.metadata() or {}
                assert meta["format"] == GAUGE_FORMAT_VERSION
                assert meta["layers"] == "3,19"
                assert meta["source"] == "unit_test"

        save_moments({3: m_blend, 19: m_merged}, mp, metadata={"source": "unit_test"})
        m_loaded = load_moments(mp, expected_layers=(3, 19), device="cpu")
        assert tuple(m_loaded.keys()) == (3, 19)
        for li, ref_m in ((3, m_blend), (19, m_merged)):
            assert isinstance(m_loaded[li], IsoIndexMoments)
            assert abs(m_loaded[li].n_k - ref_m.n_k) < 1e-6
            assert abs(m_loaded[li].n_q - ref_m.n_q) < 1e-6
            for fld in MOMENT_TENSOR_FIELDS:
                assert torch.equal(getattr(m_loaded[li], fld), getattr(ref_m, fld))
        if ext == ".safetensors":
            with safetensors.safe_open(str(mp), framework="pt", device="cpu") as fh:
                meta = fh.metadata() or {}
                assert meta["format"] == MOMENTS_FORMAT_VERSION
                assert meta["layers"] == "3,19"
                assert meta["source"] == "unit_test"


def test_nvfp4_sm121_and_pool_invariance_tuning():
    from b12x.attention.paged._controls import FP8_DIRECT_KV_WARPS

    for kv_fmt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        req = isoindex.cache_requirements(
            main_page_size=128, kv_heads=2, lsb_bits=4, kv_format=kv_fmt
        )
        assert req.kv_format == kv_fmt
        assert req.kv_dtype == torch.uint8
        assert req.main_k_page_shape == (128, 2, 128)
        assert req.main_k_scale_page_shape == (128, 2, 16)
        assert req.main_scale_dtype == torch.uint8
        caps = _make_caps(kv_dtype=None, kv_format=kv_fmt)
        abi = _canonical_abi(caps)
        assert "main_k_scales" in abi and "main_v_scales" in abi
        q = _query_from_caps(caps, FrozenMapping())
        TUNING.validate_query(q, None)
        assert isoindex.plan(caps).query.kv_dtype == kv_fmt

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    small_caps = _make_caps(max_batch=4, max_q_rows=4, single_token_per_request=True)
    small_q = _query_from_caps(small_caps, FrozenMapping())
    assert TUNING.default_config(small_q, sm121).sparse_gqa_split_cta_cap == 96
    space = TUNING.parameters(small_q, sm121)
    assert len(list(space.configurations())) >= 1

    larger_caps = _make_caps(max_batch=8, max_q_rows=8, single_token_per_request=True)
    larger_q = _query_from_caps(larger_caps, FrozenMapping())
    assert TUNING.default_config(larger_q, sm121).sparse_gqa_split_cta_cap == 256

    fp8_fwd_caps = _make_caps(selected_forward_fp8=True)
    fp8_fwd_q = _query_from_caps(fp8_fwd_caps, FrozenMapping())
    assert (
        TUNING.default_config(fp8_fwd_q, sm121).sparse_gqa_direct_kv_warps
        == FP8_DIRECT_KV_WARPS
    )
    for choice in TUNING.parameters(fp8_fwd_q, sm121).configurations():
        assert choice["sparse_gqa_direct_kv_warps"] == FP8_DIRECT_KV_WARPS

    # Pool page counts are excluded from the tuning key.
    caps_a = _make_caps(num_main_cache_pages=2048, num_compressed_cache_pages=2048)
    caps_b = _make_caps(num_main_cache_pages=4096, num_compressed_cache_pages=8192)
    assert TUNING.encode_query(
        _query_from_caps(caps_a, FrozenMapping())
    ) == TUNING.encode_query(_query_from_caps(caps_b, FrozenMapping()))

    # Non-finite rms_norm_eps is rejected by tuning query validation.
    bad_q = IsoIndexQuery(**{**small_q.to_dict(), "rms_norm_eps": float("inf")})
    with pytest.raises(ValueError, match="epsilon"):
        TUNING.validate_query(bad_q, None)


def test_is_supported_gating_and_meta_requires(monkeypatch):
    from b12x._lib import gating

    # META.requires must only contain requirements recognized by default_is_supported.
    assert isoindex.META.requires == ("triton",)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *a, **kw: True)
    monkeypatch.setattr(gating, "has_triton", lambda: True)

    monkeypatch.setattr(gating, "get_compute_capability", lambda dev=None: (12, 0))
    assert gating.default_is_supported(None, requires=isoindex.META.requires) is True
    assert isoindex.is_supported(None) is True

    monkeypatch.setattr(gating, "get_compute_capability", lambda dev=None: (12, 1))
    assert isoindex.is_supported("cuda:0") is True

    for unsupported_cc in (None, (8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (10, 7), (11, 0), (12, 2)):
        monkeypatch.setattr(
            gating,
            "get_compute_capability",
            lambda dev=None, cc=unsupported_cc: cc,
        )
        assert isoindex.is_supported(None) is False
        assert isoindex.is_supported("cuda:0") is False

    # Missing Triton or CUTLASS DSL fails closed even on SM120.
    monkeypatch.setattr(gating, "get_compute_capability", lambda dev=None: (12, 0))
    monkeypatch.setattr(gating, "has_triton", lambda: False)
    assert isoindex.is_supported("cuda:0") is False
    monkeypatch.setattr(gating, "has_triton", lambda: True)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *a, **kw: False)
    assert isoindex.is_supported("cuda:0") is False


def test_gauges_validation_edge_cases(tmp_path: Path):
    g0 = build_identity_gauge("cpu")
    # Non-tensor fields raise TypeError rather than AttributeError.
    with pytest.raises(TypeError, match="mu_k_nope"):
        IsoIndexGauge(
            mu_k_nope=None,  # type: ignore[arg-type]
            gq_rope=g0.gq_rope,
            gk_rope=g0.gk_rope,
            GQ_nope=g0.GQ_nope,
            GK_nope=g0.GK_nope,
            rad128=g0.rad128,
        )
    with pytest.raises(TypeError, match="mu_k_nope"):
        IsoIndexMoments(
            mu_k_nope="bad",  # type: ignore[arg-type]
            cov_k_nope=torch.eye(64, dtype=torch.float64),
            cov_q_nope=torch.eye(64, dtype=torch.float64),
            k_pair=torch.ones(32, dtype=torch.float64),
            q_pair=torch.ones(32, dtype=torch.float64),
            n_k=1.0,
            n_q=1.0,
        )

    # IsoIndexGauge.to() preserves validated tensors.
    g_copy = g0.to("cpu")
    validate_gauge_numerics(g_copy)

    # q_weights broadcasts against Q_fit.shape[:-1] (e.g. [4] over [N, 4, 128]).
    gen = torch.Generator(device="cpu").manual_seed(123)
    q = torch.randn((16, 4, 128), generator=gen)
    k = torch.randn((32, 128), generator=gen)
    head_w = torch.tensor([0.5, 1.0, 1.5, 2.0])
    m_bcast = compute_gauge_moments(q, k, q_weights=head_w)
    m_full = compute_gauge_moments(q, k, q_weights=head_w.expand(16, 4))
    assert (m_bcast.cov_q_nope - m_full.cov_q_nope).abs().max().item() < 1e-12
    assert (m_bcast.q_pair - m_full.q_pair).abs().max().item() < 1e-12

    # Bad last dimensions and non-finite weights fail closed.
    with pytest.raises(ValueError, match="trailing dimension must be 128"):
        compute_gauge_moments(torch.randn(4, 64), k)
    with pytest.raises(ValueError, match="trailing dimension must be 128"):
        compute_gauge_moments(q, torch.randn(4, 64))
    with pytest.raises(ValueError, match="finite"):
        compute_gauge_moments(q, k, q_weights=torch.tensor([1.0, float("nan"), 1.0, 1.0]))

    # Single-element merge_gauge_moments rejects non-finite / non-positive weights.
    for bad_w in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            merge_gauge_moments([m_bcast], weights=[bad_w])

    # Unknown domain keys in blend_domain_moments fail closed.
    with pytest.raises(ValueError, match="unknown domains"):
        blend_domain_moments({"prose": m_bcast}, nope_weights={"typo": 1.0})
    with pytest.raises(ValueError, match="unknown domains"):
        blend_domain_moments(
            {"prose": m_bcast},
            nope_weights={"prose": 1.0},
            rope_weights={"typo": 1.0},
        )

    # Invalid reg_frac fails closed.
    for bad_reg in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="reg_frac"):
            fit_centered_bures_gauge_from_moments(m_bcast, reg_frac=bad_reg, device="cpu")

    # Negative and boolean layer keys fail closed in save_gauges / save_moments.
    for bad_key in (-1, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            save_gauges({bad_key: g0}, tmp_path / "bad_g.pt")
        with pytest.raises(ValueError, match="non-negative integer"):
            save_moments({bad_key: m_bcast}, tmp_path / "bad_m.pt")

    # Empty .safetensors files fail closed consistently with .pt files.
    safetensors_torch = pytest.importorskip("safetensors.torch")
    empty_st = tmp_path / "empty.safetensors"
    safetensors_torch.save_file({}, str(empty_st))
    with pytest.raises(ValueError, match="no per-layer"):
        load_gauges(empty_st)
    with pytest.raises(ValueError, match="no per-layer"):
        load_moments(empty_st)

    # NaN entries in GQ_nope/GK_nope fail closed in load_gauges (NaN symmetry error).
    nan_payload = {0: {k: v.clone() for k, v in g0.as_dict().items()}}
    nan_payload[0]["GQ_nope"][0, 1] = float("nan")
    nan_path = tmp_path / "nan_gauge.pt"
    torch.save(nan_payload, nan_path)
    with pytest.raises(ValueError, match="not symmetric"):
        load_gauges(nan_path, expected_layers=[0])

    # .pt files containing top-level metadata alongside gauges/moments load cleanly.
    pt_g = tmp_path / "wrapped_gauges.pt"
    torch.save({"metadata": {"source": "test"}, "gauges": {3: g0.as_dict()}}, pt_g)
    loaded_g = load_gauges(pt_g, expected_layers=(3,), device="cpu")
    assert torch.equal(loaded_g[3].GQ_nope, g0.GQ_nope)

    pt_m = tmp_path / "wrapped_moments.pt"
    raw_m = {
        "n_k": m_bcast.n_k,
        "n_q": m_bcast.n_q,
        **{fld: getattr(m_bcast, fld) for fld in MOMENT_TENSOR_FIELDS},
    }
    torch.save({"metadata": {"source": "test"}, "moments": {3: raw_m}}, pt_m)
    loaded_m = load_moments(pt_m, expected_layers=(3,), device="cpu")
    assert torch.equal(loaded_m[3].mu_k_nope, m_bcast.mu_k_nope)


def test_zero_copy_facades_on_cpu():
    pytest.importorskip("cutlass")
    from b12x.attention.isoindex._contract import _make_pool_facade, _make_ws_facade
    from b12x.attention.isoindex._cutedsl import IsoIndexPoolView, IsoIndexWorkspaceView

    num_pages = 4
    msb = torch.zeros((num_pages, PAGE_SIZE_GROUPS, 32), dtype=torch.uint8)
    lsb = torch.zeros((num_pages, PAGE_SIZE_GROUPS, 64), dtype=torch.uint8)
    scale = torch.ones((num_pages, PAGE_SIZE_GROUPS), dtype=torch.float16)
    pool = _make_pool_facade(msb, lsb, scale, 4)
    assert isinstance(pool, IsoIndexPoolView)
    assert pool.msb_u8.data_ptr() == msb.data_ptr()
    assert pool.msb_u32.data_ptr() == msb.data_ptr()
    assert pool.lsb_u8.data_ptr() == lsb.data_ptr()
    assert pool.lsb_u32.data_ptr() == lsb.data_ptr()
    assert pool.scale_s2.data_ptr() == scale.data_ptr()
    assert pool.msb_u32.shape == (num_pages, 32, 8)
    assert pool.lsb_u32.shape == (num_pages, 32, 16)

    caps = _make_caps(
        max_batch=4,
        max_q_rows=4,
        max_seq_len=1024,
        num_main_cache_pages=16,
        num_compressed_cache_pages=16,
    )
    layout = _scratch_layout(caps)
    scratch = torch.zeros((layout.total_nbytes,), dtype=torch.uint8)
    selected = torch.full((4, SELECTION_WIDTH), -1, dtype=torch.int32)
    tables = isoindex.allocate_tables(4, "cpu")
    ws = _make_ws_facade(
        scratch,
        layout,
        max_groups=caps.max_groups,
        lsb_bits=4,
        selected_positions=selected,
        out_group_ids=None,
        tables_lut=tables.lut,
        tables_sub_thresh=tables.sub_thresh,
    )
    assert isinstance(ws, IsoIndexWorkspaceView)
    # Zero-copy invariants: selected_positions points directly to caller buffer,
    # and every workspace view falls strictly inside scratch.
    assert ws.selected_positions.data_ptr() == selected.data_ptr()
    s0 = scratch.data_ptr()
    s1 = s0 + scratch.numel()
    for attr in (
        "q_tilde",
        "q_fp8",
        "q_fp8_u32",
        "q_meta",
        "hist_L",
        "hist_U",
        "lu_scratch",
        "thresh",
        "surv_ids",
        "cand_ids",
        "cand_scores",
        "counters",
        "out_group_ids",
    ):
        t = getattr(ws, attr)
        ptr = t.data_ptr()
        end = ptr + t.numel() * t.element_size()
        assert s0 <= ptr < end <= s1, attr
        assert ptr % 16 == 0, attr


def test_custom_op_fake_registrations_cpu():
    assert hasattr(torch.ops.b12x, "isoindex_run")
    assert hasattr(torch.ops.b12x, "isoindex_select_groups")
    assert hasattr(torch.ops.b12x, "isoindex_commit_and_select_groups")
    assert hasattr(torch.ops.b12x, "isoindex_attention")
    with torch._subclasses.fake_tensor.FakeTensorMode():
        q = torch.empty((2, 16, 256), dtype=torch.bfloat16)
        iq = torch.empty((2, 4, 128), dtype=torch.bfloat16)
        ik = torch.empty((2, 128), dtype=torch.bfloat16)
        req = torch.empty((2,), dtype=torch.int64)
        pos = torch.empty((2,), dtype=torch.int64)
        rpos = torch.empty((2, 1), dtype=torch.int64)
        seql = torch.empty((2,), dtype=torch.int32)
        qsl = torch.empty((3,), dtype=torch.int32)
        acc = torch.empty((2,), dtype=torch.int32)
        pref = torch.empty((2,), dtype=torch.bool)
        scr = torch.empty((4096,), dtype=torch.uint8)
        mk = torch.empty((4, PAGE_TOKENS, 2, 256), dtype=torch.float8_e4m3fn)
        mv = torch.empty((4, PAGE_TOKENS, 2, 256), dtype=torch.float8_e4m3fn)
        sc = torch.empty((1,), dtype=torch.float32)
        bt = torch.empty((2, 4), dtype=torch.int32)
        msb = torch.empty((4, 32, 32), dtype=torch.uint8)
        lsb = torch.empty((4, 32, 64), dtype=torch.uint8)
        s2 = torch.empty((4, 32), dtype=torch.float16)
        ring = torch.empty((4, 4, 128), dtype=torch.bfloat16)
        rlog = torch.empty((4, 4), dtype=torch.int64)
        rrope = torch.empty((4, 4, 1), dtype=torch.int64)
        ranc = torch.empty((4,), dtype=torch.int64)
        rslot = torch.empty((2,), dtype=torch.int64)
        nw = torch.empty((128,), dtype=torch.float32)
        rc = torch.empty((512, 32), dtype=torch.float32)
        rs = torch.empty((512, 32), dtype=torch.float32)
        g_mu = torch.empty((64,), dtype=torch.float32)
        g_gq = torch.empty((64, 64), dtype=torch.float32)
        g_rad = torch.empty((128,), dtype=torch.float32)
        lut = torch.empty((64,), dtype=torch.float32)
        sub = torch.empty((4, 15), dtype=torch.float32)
        out = torch.empty((2, 16, 256), dtype=torch.bfloat16)
        sel = torch.empty((2, SELECTION_WIDTH), dtype=torch.int32)
        packed = torch.empty((2, BUDGET_GROUPS * 2), dtype=torch.int32)
        out_gids = torch.empty((2, BUDGET_GROUPS), dtype=torch.int32)
        rank_t = torch.empty((1,), dtype=torch.int64)

        assert (
            torch.ops.b12x.isoindex_run(
                0, q, iq, ik, req, pos, rpos, seql, qsl, acc, pref, scr,
                mk, mv, sc, sc, bt, msb, lsb, s2, bt, ring, rlog, rrope, ranc, rslot,
                nw, nw, rc, rs, g_mu, g_mu, g_mu, g_gq, g_gq, g_rad,
                lut, sub, out, sel, False, False, None, None, None, None, None, None,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_select_groups(
                0, iq, req, pos, rpos, seql, scr, msb, lsb, s2, bt, nw, rc, rs,
                g_mu, g_mu, g_mu, g_gq, g_gq, g_rad, lut, sub, None, None, None,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_select_groups(
                0, iq, req, pos, rpos, seql, scr, msb, lsb, s2, bt, nw, rc, rs,
                g_mu, g_mu, g_mu, g_gq, g_gq, g_rad, lut, sub, None, None, None,
                True, packed, rank_t, PAGE_SIZE_GROUPS, 2, None,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_select_groups(
                0, iq, req, pos, rpos, seql, scr, msb, lsb, s2, bt, nw, rc, rs,
                g_mu, g_mu, g_mu, g_gq, g_gq, g_rad, lut, sub, None, None, None,
                False, None, None, 0, 1, out_gids,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_commit_and_select_groups(
                0, iq, ik, req, pos, rpos, seql, bt, pos, seql, pref, scr,
                msb, lsb, s2, bt, ring, rlog, rrope, ranc, rslot, nw, nw, rc, rs,
                g_mu, g_mu, g_mu, g_gq, g_gq, g_rad, lut, sub,
                None, None, None, None, None, None, None,
                True, qsl, packed, rank_t, PAGE_SIZE_GROUPS, 2,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_attention(
                0, q, req, pos, mk, mv, sc, sc, bt, sel, scr, out, None, None,
            )
            is None
        )


def test_catalog_registration_and_query_validation_parity():
    from dataclasses import replace

    from b12x.preparation.catalog import TUNING_COMPONENTS

    regs = [r for r in TUNING_COMPONENTS if r.op_qualname == "attention.isoindex"]
    assert len(regs) == 1
    assert regs[0].load() is TUNING

    caps = _make_caps(
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=8,
        max_seq_len=2048,
        num_main_cache_pages=32,
        num_compressed_cache_pages=32,
        single_token_per_request=False,
    )
    base_query = _query_from_caps(caps, FrozenMapping())
    TUNING.validate_query(base_query, None)

    # Non-multiple-of-4 max_seq_len uses floor(max_seq_len / compress_ratio) groups
    # consistently across Caps and TUNING.validate_query.
    odd_caps = _make_caps(
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=1,
        max_seq_len=129,
        num_main_cache_pages=2,
        num_compressed_cache_pages=1,
        single_token_per_request=True,
    )
    assert odd_caps.compressed_table_width == 1
    TUNING.validate_query(_query_from_caps(odd_caps, FrozenMapping()), None)

    # Speculative horizon exceeding main_page_size - compress_ratio fails eagerly.
    with pytest.raises(ValueError, match="raw_ring_capacity"):
        _make_caps(max_speculative_tokens=125)

    for bad_kwargs in (
        {"max_seq_len": 3},
        {"max_seq_len": (1 << 31)},
        {"max_raw_state_slots": 2},
        {"num_main_cache_pages": 1},
        {"num_main_cache_pages": (1 << 31) + 1},
        {"num_compressed_cache_pages": 1},
        {"num_compressed_cache_pages": (1 << 31) + 1},
        {"max_speculative_tokens": 125},
        {"position_axes": 1, "mrope_sections": (11, 11, 10)},
        {"position_axes": 3, "mrope_sections": None},
        {"position_axes": 3, "mrope_sections": (10, 10, 10)},
        {"position_axes": 3, "mrope_interleaved": True, "mrope_sections": (10, 10, 12)},
    ):
        with pytest.raises(ValueError):
            TUNING.validate_query(replace(base_query, **bad_kwargs), None)

    # Booleans must be rejected for integer geometry fields and eps across Caps & TUNING.
    for bad_bool in (
        {"position_axes": True},
        {"max_batch": True},
        {"lsb_bits": True},
        {"mrope_interleaved": 1},
    ):
        with pytest.raises(TypeError):
            TUNING.validate_query(replace(base_query, **bad_bool), None)
        with pytest.raises(TypeError):
            _make_caps(**bad_bool)
    with pytest.raises(ValueError, match="rms_norm_eps"):
        _make_caps(rms_norm_eps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mrope_sections"):
        _make_caps(position_axes=3, mrope_sections=(True, 11, 20))  # type: ignore[arg-type]


def test_cutedsl_host_wrapper_capacity_guards():
    pytest.importorskip("cutlass")
    from b12x.attention.isoindex import _cutedsl

    dev = torch.device("cpu")
    pool = _cutedsl.IsoIndexPoolView(
        num_pages=2,
        lsb_bits=4,
        device=dev,
        msb_u8=torch.zeros((2, 32, 32), dtype=torch.uint8),
        msb_u32=torch.zeros((2, 32, 8), dtype=torch.int32),
        lsb_u8=torch.zeros((2, 32, 64), dtype=torch.uint8),
        lsb_u32=torch.zeros((2, 32, 16), dtype=torch.int32),
        scale_s2=torch.ones((2, 32), dtype=torch.float16),
    )
    ws = _cutedsl.IsoIndexWorkspaceView(
        max_batch=2,
        max_groups=64,
        lsb_bits=4,
        max_batch_groups=64,
        device=dev,
        q_tilde=torch.zeros((2, 4, 128)),
        q_fp8=torch.zeros((2, 4, 128), dtype=torch.uint8),
        q_fp8_u32=torch.zeros((2, 4, 32), dtype=torch.int32),
        q_meta=torch.zeros((2, 28)),
        hist_L=torch.zeros((2, 1024), dtype=torch.int32),
        hist_U=torch.zeros((2, 1024), dtype=torch.int32),
        lu_scratch=torch.zeros((64,), dtype=torch.int32),
        thresh=torch.zeros((2, 2)),
        surv_ids=torch.zeros((64,), dtype=torch.int32),
        cand_ids=torch.zeros((64,), dtype=torch.int32),
        cand_scores=torch.zeros((64,)),
        counters=torch.zeros((2, 3), dtype=torch.int32),
        out_group_ids=torch.zeros((1, 512), dtype=torch.int32),
        selected_positions=None,
        lut=torch.zeros((64,)),
        sub_thresh=torch.zeros((4, 15)),
    )
    gauge = build_identity_gauge("cpu")

    with pytest.raises(ValueError, match="k_in rows"):
        _cutedsl.pack_groups_cutedsl(
            pool=pool,
            ws=ws,
            gauge=gauge,
            k_in=torch.zeros((1, 128), dtype=torch.bfloat16),
            slot_mapping=torch.zeros((2,), dtype=torch.int32),
        )

    common = dict(
        pool=pool,
        ws=ws,
        gauge=gauge,
        comp_block_table=torch.zeros((2, 2), dtype=torch.int32),
        query_positions=torch.zeros((3,), dtype=torch.int64),
        sequence_lengths=torch.zeros((3,), dtype=torch.int32),
        request_ids=torch.zeros((3,), dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="exceeds workspace max_batch"):
        _cutedsl.select_positions_cutedsl(
            **common,
            index_query=torch.zeros((3, 4, 128), dtype=torch.bfloat16),
        )
    tiny_ws = _cutedsl.IsoIndexWorkspaceView(
        **{**ws.__dict__, "max_batch_groups": 32}
    )
    with pytest.raises(ValueError, match="max_batch_groups"):
        _cutedsl.select_positions_cutedsl(
            **{**common, "ws": tiny_ws},
            index_query=torch.zeros((1, 4, 128), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out_group_ids capacity"):
        _cutedsl.select_positions_cutedsl(
            **common,
            index_query=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out_group_scores capacity"):
        _cutedsl.select_positions_cutedsl(
            **common,
            index_query=torch.zeros((1, 4, 128), dtype=torch.bfloat16),
            return_scores=True,
        )
    with pytest.raises(ValueError, match="selected_positions capacity"):
        _cutedsl.select_positions_prefill_cutedsl(
            **common,
            index_query=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            selected_positions_out=torch.zeros((1, 2051), dtype=torch.int32),
            out_group_ids_out=torch.zeros((2, 512), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="out_group_ids capacity"):
        _cutedsl.select_positions_prefill_cutedsl(
            **common,
            index_query=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            selected_positions_out=None,
            out_group_ids_out=torch.zeros((1, 512), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="out_group_ids capacity"):
        _cutedsl.select_positions_prefill_cutedsl(
            **common,
            index_query=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            selected_positions_out=torch.zeros((2, 2051), dtype=torch.int32),
            out_group_ids_out=torch.zeros((1, 512), dtype=torch.int32),
            out_group_scores_out=torch.zeros((2, 512), dtype=torch.float32),
            return_scores=True,
        )
    with pytest.raises(ValueError, match="q_blk must be positive"):
        _cutedsl.select_positions_prefill_cutedsl(
            **common,
            index_query=torch.zeros((1, 4, 128), dtype=torch.bfloat16),
            selected_positions_out=None,
            out_group_ids_out=torch.zeros((1, 512), dtype=torch.int32),
            q_blk=0,
            programs={
                "prep": None,
                "pass1_quad": None,
                "filter_vec4": None,
                "refine_nc": None,
                "topk_expand": None,
            },
        )

    # Verify Certain-lane reservation in _selector_capacity activates strictly when
    # return_scores=True and per-row candidate arrays are capped below max_groups.
    capped_ws = _cutedsl.IsoIndexWorkspaceView(
        **{
            **ws.__dict__,
            "max_batch": 4,
            "max_groups": 65536,
            "max_batch_groups": 65536 * 2,
            "max_cands_per_row": 32768,
            "surv_ids": torch.zeros((32768 * 2,), dtype=torch.int32),
            "cand_ids": torch.zeros((32768 * 2,), dtype=torch.int32),
            "cand_scores": torch.zeros((32768 * 2,)),
        }
    )
    assert _cutedsl._selector_capacity(capped_ws, 2, write_scores=False) == (65536, 32768, 32768, 2)
    assert _cutedsl._selector_capacity(capped_ws, 2, write_scores=True) == (65536, 32768, 32256, 2)
    uncapped_ws = _cutedsl.IsoIndexWorkspaceView(
        **{**capped_ws.__dict__, "max_groups": 1024, "max_batch_groups": 2048, "max_cands_per_row": 1024}
    )
    assert _cutedsl._selector_capacity(uncapped_ws, 2, write_scores=True) == (1024, 1024, 1024, 2)

    # TopK512Expand SMEM allocation must fit inside SM12x's 3-CTA/SM budget (33,109 B):
    # sh_bits (TOPK_SMEM_CAP * 4) + sh_hist (1024 * 4) + warp/state arrays (28 * 4).
    topk_smem_bytes = _cutedsl.TOPK_SMEM_CAP * 4 + 1024 * 4 + (8 + 8 + 8 + 4) * 4
    assert topk_smem_bytes <= 33109


def test_compute_prefill_q_blk_1m_sm120_wave_alignment(monkeypatch):
    pytest.importorskip("cutlass")
    from b12x.attention.isoindex import _cutedsl

    # RTX PRO 6000 Blackwell (SM120): 188 SMs, 128 MiB L2.
    monkeypatch.setattr(_cutedsl, "_active_sms", lambda _dev: 188)
    monkeypatch.setattr(_cutedsl, "get_l2_cache_size", lambda _dev: 128 << 20)

    # 520 MiB workspace at 1M context (262,144 groups) fits 378 rows -> wave-aligned q_blk = 376.
    max_q_fit_520m = ((32768 + 512) * 4096 * 4) // (262144 * 4 + 32768 * 12)
    assert max_q_fit_520m == 378
    assert _cutedsl.compute_prefill_q_blk(1024, 262144, max_q_fit_520m, 0) == 376
    assert _cutedsl.compute_prefill_q_blk(4096, 262144, max_q_fit_520m, 0) == 376
    # Default 256 MiB workspace fits 186 rows -> q_blk = 184 (vs 64 previously).
    max_q_fit_256m = (256 << 20) // (262144 * 4 + 32768 * 12)
    assert max_q_fit_256m == 186
    assert _cutedsl.compute_prefill_q_blk(1024, 262144, max_q_fit_256m, 0) == 184
    # At q_cap >= 4*sm_cnt (752), align to quad_wave_q = 752 to avoid 1.5x/2.5x half-waves
    # in Pass1Quad (e.g. 1128 -> 752, 2048 -> 1504 instead of 1880).
    assert _cutedsl.compute_prefill_q_blk(4096, 8192, 1200, 0) == 752
    assert _cutedsl.compute_prefill_q_blk(4096, 8192, 2048, 0) == 1504

    # SM121 (GB10): 48 SMs, 24 MiB L2 -> wave_q = 96, quad_wave_q = 192.
    monkeypatch.setattr(_cutedsl, "_active_sms", lambda _dev: 48)
    monkeypatch.setattr(_cutedsl, "get_l2_cache_size", lambda _dev: 24 << 20)
    assert _cutedsl.compute_prefill_q_blk(4096, 8192, 300, 0) == 192
    assert _cutedsl.compute_prefill_q_blk(4096, 8192, 420, 0) == 384


def test_gauge_parse_layer_id_rejects_negative_and_non_ascii():
    from b12x.attention.isoindex._gauges import _parse_layer_id

    assert _parse_layer_id(0) == 0
    assert _parse_layer_id("layer_7") == 7
    assert _parse_layer_id("layers.12") == 12
    for bad in (-1, True, "²", "layer_²", "layer_-1", ""):
        with pytest.raises(ValueError, match="unrecognized IsoIndex gauge layer key"):
            _parse_layer_id(bad)


def test_bridge_launch_support_fails_closed_on_missing_prepared_key():
    pytest.importorskip("triton")
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.attention.isoindex._bridge import _launch_support

    with pytest.raises(RuntimeError, match="prepared IsoIndex support programs are missing"):
        _launch_support({}, "missing_key", lambda: None, (1,))

    with compile_only_launches():
        with pytest.raises(TypeError, match="mutable program map"):
            _launch_support(
                FrozenMapping(),
                "k",
                type(
                    "_DummyKernel",
                    (),
                    {"warmup": staticmethod(lambda *a, **kw: None)},
                )(),
                (1,),
            )


def test_pt_save_preserves_metadata_for_gauges_and_moments(tmp_path: Path):
    g = build_identity_gauge("cpu")
    g_path = tmp_path / "gauges_meta.pt"
    save_gauges({0: g}, g_path, metadata={"model": "qwen4", "tag": "test"})
    raw_g = torch.load(g_path, map_location="cpu", weights_only=True)
    assert raw_g["metadata"]["model"] == "qwen4"
    assert raw_g["metadata"]["tag"] == "test"
    loaded_g = load_gauges(g_path, expected_layers=[0])
    assert torch.equal(loaded_g[0].GQ_nope, g.GQ_nope)

    q = torch.randn(32, 128)
    k = torch.randn(32, 128)
    m = compute_gauge_moments(q, k)
    m_path = tmp_path / "moments_meta.pt"
    save_moments({0: m}, m_path, metadata={"domain": "code"})
    raw_m = torch.load(m_path, map_location="cpu", weights_only=True)
    assert raw_m["metadata"]["domain"] == "code"
    loaded_m = load_moments(m_path, expected_layers=[0])
    torch.testing.assert_close(loaded_m[0].mu_k_nope, m.mu_k_nope)


def _offline_isoindex_plan_worker(
    single_token_per_request: bool,
    position_axes: int,
    max_q_rows: int,
    page_shard_world: int,
    cc: tuple[int, int],
    sm_count: int,
    smem_bytes: int,
    product_name: str,
    connection,
) -> None:
    try:
        from b12x._lib import compile_pool
        from b12x._lib.compile_pool import CompileJob, describe_compilation

        activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
        compile_pool._initialize_worker(
            0,
            cc,
            f"offline-{cc[0]}{cc[1]}-uuid",
            product_name,
            sm_count,
            smem_bytes,
            smem_bytes,
            activity,
        )
        identity = DeviceIdentity("nvidia", cc, sm_count, product_name)
        keys = {}
        for pages in (32, 64, 129):
            caps = _make_caps(
                max_batch=4 if single_token_per_request else 2,
                max_raw_state_slots=4,
                max_q_rows=max_q_rows,
                max_seq_len=4096,
                num_main_cache_pages=pages,
                num_compressed_cache_pages=pages,
                single_token_per_request=single_token_per_request,
                position_axes=position_axes,
                page_shard_world=page_shard_world,
                mrope_sections=(11, 11, 10) if position_axes == 3 else None,
                mrope_interleaved=(position_axes == 3),
            )
            query = _query_from_caps(caps, FrozenMapping())
            config = TUNING.default_config(query, identity)
            job = CompileJob.create(
                "b12x.attention.isoindex._contract:compile_isoindex",
                query.program_payload(),
                TUNING.encode_config(config),
                0,
            )
            planned = describe_compilation(job)
            keys[pages] = sorted(
                (program.dialect, program.key, program.name)
                for program in planned.programs
            )
        connection.send(("ok", keys))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def test_offline_compile_planning_retains_cutedsl_and_is_pool_invariant(tmp_path: Path):
    pytest.importorskip("cutlass")
    pytest.importorskip("triton")
    context = multiprocessing.get_context("spawn")
    # Cover SM120 decode-only (single-token, no pass1_quad), SM120 multi-token verify
    # (max_q_rows > max_batch <= 128, with pass1_quad), SM120 prefill 3-axis (> 128 rows,
    # with pass1_quad), SM120 page_shard_world=2, SM121 GB10 (101376 B SMEM) decode-only,
    # SM121 GB10 prefill 3-axis, and SM121 GB10 page_shard_world=4.
    cases = (
        (True, 1, 4, 1, (12, 0), 170, 232448, "NVIDIA GeForce RTX 5090", False),
        (False, 1, 72, 1, (12, 0), 170, 232448, "NVIDIA GeForce RTX 5090", True),
        (False, 3, 136, 1, (12, 0), 170, 232448, "NVIDIA GeForce RTX 5090", True),
        (True, 1, 4, 2, (12, 0), 170, 232448, "NVIDIA GeForce RTX 5090", False),
        (True, 1, 4, 1, (12, 1), 48, 101376, "NVIDIA GB10", False),
        (False, 3, 136, 1, (12, 1), 48, 101376, "NVIDIA GB10", True),
        (False, 1, 72, 4, (12, 1), 48, 101376, "NVIDIA GB10", True),
    )
    planned_refs: dict[tuple, list] = {}
    for case_idx, (
        single_token,
        axes,
        max_q_rows,
        psw,
        cc,
        sm_count,
        smem_bytes,
        product_name,
        expect_prefill,
    ) in enumerate(cases):
        parent, child = context.Pipe(duplex=False)
        repo_root = str(Path(__file__).resolve().parents[4])
        compat_root = str(Path(repo_root) / "flashinfer" / "experimental" / "b12x" / "_compat")
        existing_pp = os.environ.get("PYTHONPATH", "")
        worker_pp = os.pathsep.join(
            p for p in (repo_root, compat_root, existing_pp) if p
        )
        env_updates = {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": worker_pp,
            "B12X_COMPILE_CACHE_DIR": str(tmp_path / f"compile_{case_idx}"),
            "TRITON_CACHE_DIR": str(tmp_path / f"triton_{case_idx}"),
        }
        prev = {k: os.environ.get(k) for k in env_updates}
        prev_sys_path = list(sys.path)
        os.environ.update(env_updates)
        for path_entry in (compat_root, repo_root):
            if path_entry not in sys.path:
                sys.path.insert(0, path_entry)
        try:
            proc = context.Process(
                target=_offline_isoindex_plan_worker,
                args=(
                    single_token,
                    axes,
                    max_q_rows,
                    psw,
                    cc,
                    sm_count,
                    smem_bytes,
                    product_name,
                    child,
                ),
            )
            proc.start()
        finally:
            sys.path[:] = prev_sys_path
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        child.close()
        try:
            status, result = parent.recv()
        finally:
            proc.join(timeout=300)
        if status != "ok":
            raise AssertionError(f"offline IsoIndex compile planning failed: {result}")
        ref = next(iter(result.values()))
        planned_refs[(single_token, axes, max_q_rows, psw, cc)] = ref
        for programs in result.values():
            assert programs == ref
        names = {name for _, _, name in ref}
        expected_cute = {
            "attention.isoindex.pack",
            "attention.isoindex.prep",
            "attention.isoindex.pass1",
            "attention.isoindex.filter",
            "attention.isoindex.refine",
            "attention.isoindex.topk_expand",
        }
        assert expected_cute <= names
        filter_count = sum(1 for _, _, n in ref if n == "attention.isoindex.filter")
        assert filter_count == 2
        if expect_prefill:
            assert "attention.isoindex.pass1_quad" in names
        else:
            assert "attention.isoindex.pass1_quad" not in names
        if single_token and axes == 1:
            assert "attention.isoindex.commit_prep" in names
        else:
            assert "attention.isoindex.commit_prep" not in names
        if (not single_token) and axes == 1 and max_q_rows <= 128:
            assert "attention.isoindex.multi_commit_prep" in names
        else:
            assert "attention.isoindex.multi_commit_prep" not in names
        if max_q_rows <= 128:
            assert "attention.isoindex.topk_pack" in names
        else:
            assert "attention.isoindex.topk_pack" not in names

    # page_shard_world=2 must produce distinct compiled selector keys from page_shard_world=1.
    assert (
        planned_refs[(True, 1, 4, 2, (12, 0))]
        != planned_refs[(True, 1, 4, 1, (12, 0))]
    )


def test_page_shard_world_contract_scratch_and_packed_out_validation():
    from dataclasses import replace

    from b12x.attention.isoindex._contract import _validate_packed_out

    for psw in (1, 2, 4):
        caps = _make_caps(max_seq_len=2048, page_shard_world=psw)
        assert caps.max_groups == (2048 // 4) // psw
        query = _query_from_caps(caps, FrozenMapping())
        TUNING.validate_query(query, None)
        layout = _scratch_layout(caps)
        if psw == 1:
            assert layout.prep_shard_rank_offset is None
        else:
            assert layout.prep_shard_rank_offset is not None
            assert layout.prep_shard_rank_offset % 256 == 0
            assert layout.prep_shard_rank_offset + 8 <= layout.total_nbytes
            assert layout.prep_shard_rank_offset < layout.topk_group_ids_offset

    q1 = _query_from_caps(_make_caps(max_seq_len=2048, page_shard_world=1), FrozenMapping())
    q2 = _query_from_caps(_make_caps(max_seq_len=2048, page_shard_world=2), FrozenMapping())
    q4 = _query_from_caps(_make_caps(max_seq_len=2048, page_shard_world=4), FrozenMapping())
    assert TUNING.encode_query(q1) != TUNING.encode_query(q2)
    assert TUNING.encode_query(q2) != TUNING.encode_query(q4)

    for bad_psw in (0, 3, 8, -1):
        with pytest.raises(ValueError, match="page_shard_world"):
            _make_caps(page_shard_world=bad_psw)
        with pytest.raises(ValueError, match="page_shard_world"):
            TUNING.validate_query(replace(q1, page_shard_world=bad_psw), None)
    with pytest.raises(TypeError, match="page_shard_world"):
        _make_caps(page_shard_world=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="page_shard_world"):
        TUNING.validate_query(replace(q1, page_shard_world=True), None)  # type: ignore[arg-type]

    # Divisibility by main_page_size * page_shard_world is enforced in Caps and TUNING.
    with pytest.raises(ValueError, match="divisible"):
        _make_caps(max_seq_len=384, page_shard_world=2)
    with pytest.raises(ValueError, match="divisible"):
        _make_caps(max_seq_len=768, page_shard_world=4)
    with pytest.raises(ValueError, match="divisible"):
        TUNING.validate_query(replace(q2, max_seq_len=384), None)

    # _validate_packed_out checks on synthetic FakeTensors (no GPU required).
    with torch._subclasses.fake_tensor.FakeTensorMode():
        caps1 = _make_caps(max_batch=4, max_q_rows=4, max_seq_len=2048, page_shard_world=1)
        caps2 = _make_caps(max_batch=4, max_q_rows=4, max_seq_len=2048, page_shard_world=2)
        caps_pf = _make_caps(
            max_batch=2,
            max_q_rows=136,
            max_seq_len=2048,
            single_token_per_request=False,
            page_shard_world=1,
        )
        packed = torch.empty((4, BUDGET_GROUPS * 2), dtype=torch.int32, device="cuda:0")
        rank_t = torch.empty((1,), dtype=torch.int64, device="cuda:0")

        _validate_packed_out(
            caps=caps2, rows=4, packed_out=None, shard_rank=rank_t,
            shard_page_groups=0, shard_world_size=1,
        )
        _validate_packed_out(
            caps=caps2, rows=4, packed_out=packed, shard_rank=rank_t,
            shard_page_groups=PAGE_SIZE_GROUPS, shard_world_size=2,
        )
        with pytest.raises(ValueError, match="page_shard_world > 1 requires shard_rank"):
            _validate_packed_out(
                caps=caps2, rows=4, packed_out=None, shard_rank=None,
                shard_page_groups=0, shard_world_size=1,
            )
        with pytest.raises(ValueError, match="shard_rank requires packed_out"):
            _validate_packed_out(
                caps=caps1, rows=4, packed_out=None, shard_rank=rank_t,
                shard_page_groups=0, shard_world_size=1,
            )
        with pytest.raises(ValueError, match="max_q_rows"):
            _validate_packed_out(
                caps=caps_pf,
                rows=4,
                packed_out=packed,
                shard_rank=rank_t,
                shard_page_groups=PAGE_SIZE_GROUPS,
                shard_world_size=2,
            )
        with pytest.raises(TypeError, match="must be integers"):
            _validate_packed_out(
                caps=caps1, rows=4, packed_out=packed, shard_rank=rank_t,
                shard_page_groups=True, shard_world_size=2,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="int32"):
            _validate_packed_out(
                caps=caps1, rows=4, packed_out=packed, shard_rank=rank_t,
                shard_page_groups=1 << 20, shard_world_size=1 << 16,
            )
        with pytest.raises(ValueError, match="must match"):
            _validate_packed_out(
                caps=caps2, rows=4, packed_out=packed, shard_rank=rank_t,
                shard_page_groups=PAGE_SIZE_GROUPS, shard_world_size=4,
            )
        with pytest.raises(ValueError, match="requires shard_page_groups"):
            _validate_packed_out(
                caps=caps2, rows=4, packed_out=packed, shard_rank=rank_t,
                shard_page_groups=16, shard_world_size=2,
            )


def test_caps_int_rms_norm_eps_and_large_max_q_rows_scratch_cap():
    # Integer rms_norm_eps is coerced to float in Caps so plan() and TUNING agree.
    caps_int_eps = _make_caps(rms_norm_eps=1)
    assert type(caps_int_eps.rms_norm_eps) is float
    assert caps_int_eps.rms_norm_eps == 1.0
    declared = isoindex.plan(caps_int_eps)
    TUNING.validate_query(declared.query, None)

    # _scratch_layout sizes rows_fit and full_bytes against workspace_q_rows (<= 4096),
    # never allocating dead rows > 4096 or prematurely capping max_cands_per_row.
    large_rows_caps = _make_caps(
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=8192,
        max_seq_len=8192,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        single_token_per_request=False,
    )
    large_layout = _scratch_layout(large_rows_caps)
    assert large_layout.workspace_q_rows == 4096
    assert large_layout.max_batch_groups == 4096 * large_rows_caps.max_groups
    assert large_layout.max_cands_per_row == large_rows_caps.max_groups

    # At max_groups=40960 (> 32768), a budget fitting 4096 rows must stay uncapped even when max_q_rows=8192.
    uncapped_budget = 4096 * 40960 * 16
    budget_caps = _make_caps(
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=8192,
        max_seq_len=163840,
        num_main_cache_pages=1280,
        num_compressed_cache_pages=1280,
        score_workspace_bytes=uncapped_budget,
        single_token_per_request=False,
    )
    budget_layout = _scratch_layout(budget_caps)
    assert budget_layout.max_cands_per_row == 40960
    assert budget_layout.max_batch_groups == 4096 * 40960


def test_isoindex_pdl_env_toggle_and_program_cache_key(monkeypatch):
    from b12x._lib.utils import pdl as pdl_mod
    from b12x.attention.isoindex._contract import _isoindex_pdl_key

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_ISOINDEX_PDL", raising=False)

    decode_payload = {"max_q_rows": 64}
    prefill_payload = {"max_q_rows": 256}

    # SM120 / SM121 default ON for decode (<= 128), OFF for prefill (> 128).
    for sm in (120, 121):
        monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev, _sm=sm: _sm)
        assert _isoindex_pdl_key(decode_payload, {}, 0) == (True,)
        assert _isoindex_pdl_key(prefill_payload, {}, 0) == (False,)

    # Global kill-switch disables PDL; op-specific env var overrides global toggle.
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert _isoindex_pdl_key(decode_payload, {}, 0) == (False,)
    assert _isoindex_pdl_key(prefill_payload, {}, 0) == (False,)

    monkeypatch.setenv("B12X_ISOINDEX_PDL", "1")
    assert _isoindex_pdl_key(decode_payload, {}, 0) == (True,)
    assert _isoindex_pdl_key(prefill_payload, {}, 0) == (False,)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setenv("B12X_ISOINDEX_PDL", "0")
    assert _isoindex_pdl_key(decode_payload, {}, 0) == (False,)

    # Pre-SM120 always disables consumer PDL even if explicitly requested.
    monkeypatch.setenv("B12X_ISOINDEX_PDL", "1")
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 90)
    assert _isoindex_pdl_key(decode_payload, {}, 0) == (False,)
