"""CPU-only contract, gauge, facade, and tuning tests for b12x.attention.isoindex."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from b12x.attention import isoindex
from b12x.attention.isoindex._contract import (
    BUDGET_GROUPS,
    PAGE_SIZE_GROUPS,
    PAGE_TOKENS,
    SELECTION_WIDTH,
    _MaterializedPlan,
    _canonical_abi,
    _materialize,
    _query_from_caps,
    _scratch_layout,
)
from b12x.attention.isoindex._gauges import (
    GAUGE_FIELDS,
    GAUGE_FORMAT_VERSION,
    GAUGE_SHAPES,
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
    assert layout.total_nbytes % 256 == 0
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
        "out_group_ids_offset",
        "staging_q_offset",
        "staging_k_offset",
        "pack_k_offset",
        "pack_slots_offset",
        "safe_req_offset",
        "safe_pos_offset",
        "safe_seq_offset",
        "safe_raw_slots_offset",
        "topk_group_ids_offset",
        "dummy_selected_offset",
        "partial_output_offset",
        "partial_lse_offset",
    ):
        assert getattr(layout, field_name) % 256 == 0, field_name

    # Verify non-overlapping scratch regions inside total_nbytes.
    mat = _materialize(caps, _canonical_abi(caps), IsoIndexConfig())
    assert isinstance(mat, _MaterializedPlan)
    specs = mat.scratch_specs()
    assert len(specs) == 1
    assert specs[0].nbytes == layout.total_nbytes

    # Single-request prefill collapses pack_groups by 4x.
    prefill_caps = _make_caps(
        max_batch=1,
        max_q_rows=4096,
        max_seq_len=262144,
        single_token_per_request=False,
    )
    prefill_layout = _scratch_layout(prefill_caps)
    assert prefill_layout.max_pack_groups == 1024
    assert prefill_layout.max_batch_groups == (256 << 20) // 16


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


def test_real_qwen4_35b_a3b_calibrated_gauges_if_present():
    expected_qsa_layers = tuple(range(3, 40, 4))
    candidates = [
        Path("/home/repne/tony-attention/results/qwen4_35b_a3b_isoindex_gauges.pt"),
        Path("/home/repne/papers/isoindex/results/qwen4_35b_a3b_isoindex_gauges_multidomain.safetensors"),
    ]
    found = [p for p in candidates if p.is_file()]
    if not found:
        pytest.skip("no local calibrated Qwen4-35B-A3B gauge files present")
    for gauge_path in found:
        gauges = load_gauges(gauge_path, expected_layers=expected_qsa_layers, device="cpu")
        assert tuple(gauges.keys()) == expected_qsa_layers
        for layer in expected_qsa_layers:
            g = gauges[layer]
            for name, shape in GAUGE_SHAPES.items():
                t = getattr(g, name)
                assert t.shape == shape
                assert t.dtype == torch.float32
                assert t.is_contiguous()
    moments_path = Path(
        "/home/repne/papers/isoindex/results/qwen4_35b_a3b_isoindex_moments_multidomain.safetensors"
    )
    if moments_path.is_file():
        loaded_m = load_moments(moments_path, expected_layers=expected_qsa_layers, device="cpu")
        assert tuple(loaded_m.keys()) == expected_qsa_layers
        fitted = fit_centered_bures_gauge_from_moments(loaded_m[3], device="cpu")
        validate_gauge_numerics(fitted, max_dual_error=1e-4)


def test_zero_copy_facades_on_cpu():
    pytest.importorskip("cutlass")
    from b12x.attention.isoindex._contract import _make_pool_facade, _make_ws_facade

    num_pages = 4
    msb = torch.zeros((num_pages, PAGE_SIZE_GROUPS, 32), dtype=torch.uint8)
    lsb = torch.zeros((num_pages, PAGE_SIZE_GROUPS, 64), dtype=torch.uint8)
    scale = torch.ones((num_pages, PAGE_SIZE_GROUPS), dtype=torch.float16)
    pool = _make_pool_facade(msb, lsb, scale, 4)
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
        tables_dummy_f32=tables.dummy_f32,
        tables_dummy_i64=tables.dummy_i64,
    )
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
        df = torch.empty((128,), dtype=torch.float32)
        di = torch.empty((1,), dtype=torch.int64)
        out = torch.empty((2, 16, 256), dtype=torch.bfloat16)
        sel = torch.empty((2, SELECTION_WIDTH), dtype=torch.int32)

        assert (
            torch.ops.b12x.isoindex_run(
                0, q, iq, ik, req, pos, rpos, seql, qsl, acc, pref, scr,
                mk, mv, sc, sc, bt, msb, lsb, s2, bt, ring, rlog, rrope, ranc, rslot,
                nw, nw, rc, rs, g_mu, g_mu, g_mu, g_gq, g_gq, g_rad,
                lut, sub, df, di, out, sel, False, False, None, None, None, None, None, None,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_select_groups(
                0, iq, req, pos, rpos, seql, scr, msb, lsb, s2, bt, nw, rc, rs,
                g_mu, g_mu, g_mu, g_gq, g_gq, g_rad, lut, sub, df, di, None, None, None,
            )
            is None
        )
        assert (
            torch.ops.b12x.isoindex_attention(
                0, q, req, pos, mk, mv, sc, sc, bt, sel, scr, out, None, None,
            )
            is None
        )
