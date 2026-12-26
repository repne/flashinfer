"""Prepared IsoIndex bit-plane sparse GQA for Qwen4-35B-A3B."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="isoindex",
    group="attention",
    api_style="prepared",
    entry_points=(
        "Binding",
        "CacheRequirements",
        "Caps",
        "IsoIndexConfig",
        "IsoIndexGauge",
        "IsoIndexMoments",
        "IsoIndexQuery",
        "IsoIndexTables",
        "LocalSelection",
        "Plan",
        "allocate_tables",
        "bind",
        "blend_domain_moments",
        "blend_nope_moments",
        "build_identity_gauge",
        "cache_requirements",
        "clear_caches",
        "commit_and_select_groups",
        "compute_gauge_moments",
        "fit_centered_bures_gauge",
        "fit_centered_bures_gauge_from_moments",
        "gauge_file_sha256",
        "invocation_from_descriptors",
        "invocation_from_tensors",
        "is_supported",
        "load_gauges",
        "load_moments",
        "merge_gauge_moments",
        "plan",
        "run",
        "run_sharded_attention",
        "save_gauges",
        "save_moments",
        "select_groups",
        "validate_gauge_numerics",
    ),
    dtypes=("bf16", "fp8_e4m3", "nvfp4_4o6k", "nvfp4_4o6kv"),
    recipes=("isoindex_sparse_gqa",),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/repne/isoindex",
        commit="7aae361288fccd467d4a367b6889e9afc90dcc46ca47534803f7d3bcb799ae3e",
        paths=("isoindex_cutedsl.py",),
    ),
    test_path="tests/experimental/b12x/attention/test_isoindex_contract.py",
    since="1.4.0",
    notes=(
        "IsoIndex declarations require PreparationSession materialization before "
        "binding; paged bit-plane pools (msb/lsb/scale), raw rings, gauges, and "
        "persistent codec tables remain caller-owned explicit operands.",
    ),
)

if TYPE_CHECKING:
    from .api import (
        Binding,
        CacheRequirements,
        Caps,
        IsoIndexConfig,
        IsoIndexGauge,
        IsoIndexMoments,
        IsoIndexQuery,
        IsoIndexTables,
        LocalSelection,
        Plan,
        allocate_tables,
        bind,
        blend_domain_moments,
        blend_nope_moments,
        build_identity_gauge,
        cache_requirements,
        clear_caches,
        commit_and_select_groups,
        compute_gauge_moments,
        fit_centered_bures_gauge,
        fit_centered_bures_gauge_from_moments,
        gauge_file_sha256,
        invocation_from_descriptors,
        invocation_from_tensors,
        is_supported,
        load_gauges,
        load_moments,
        merge_gauge_moments,
        plan,
        run,
        run_sharded_attention,
        save_gauges,
        save_moments,
        select_groups,
        validate_gauge_numerics,
    )

install_lazy_api(globals(), META)
