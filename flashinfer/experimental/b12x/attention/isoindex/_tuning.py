"""Typed tuning contract for IsoIndex bit-plane sparse GQA."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)

from ..paged._controls import FP8_DIRECT_KV_WARPS, use_selected_forward_fp8
from ..qsa._sparse_gqa_cute_config import (
    BLOCK_N as _QWEN_CUTE_BLOCK_N,
    MIN_SELECTION_WIDTH as _QWEN_CUTE_MIN_SELECTION_WIDTH,
    NUM_SPLITS as _QWEN_CUTE_NUM_SPLITS,
    is_qwen_geometry,
)
from ..qsa._tuning import (
    _active_sm_count,
    _distinct_split_caps,
    _force_direct_4warps,
    _validate_attention_splits,
    _validate_score_workspace_bytes,
)


@dataclass(frozen=True, kw_only=True)
class IsoIndexQuery:
    q_dtype: str
    kv_dtype: str
    q_heads: int
    kv_heads: int
    head_dim: int
    index_heads: int
    index_kv_heads: int
    index_head_dim: int
    index_rotary_dim: int
    main_page_size: int
    max_batch: int
    max_q_rows: int
    max_seq_len: int
    max_speculative_tokens: int
    compress_ratio: int
    budget: int
    position_axes: int
    mrope_interleaved: bool
    max_raw_state_slots: int
    num_main_cache_pages: int
    num_compressed_cache_pages: int
    compressed_page_size: int
    mrope_sections: tuple[int, int, int] | None
    rms_norm_eps: float
    lsb_bits: int
    z_param: float
    single_token_per_request: bool
    abi: FrozenMapping
    attention_splits: int = 0
    score_workspace_bytes: int | None = None
    selected_forward_fp8: bool = False
    autotune_effort: AutotuneEffort = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(self, "abi", FrozenMapping(self.abi))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "q_dtype": self.q_dtype,
            "kv_dtype": self.kv_dtype,
            "q_heads": self.q_heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "index_heads": self.index_heads,
            "index_kv_heads": self.index_kv_heads,
            "index_head_dim": self.index_head_dim,
            "index_rotary_dim": self.index_rotary_dim,
            "main_page_size": self.main_page_size,
            "max_batch": self.max_batch,
            "max_q_rows": self.max_q_rows,
            "max_seq_len": self.max_seq_len,
            "max_speculative_tokens": self.max_speculative_tokens,
            "compress_ratio": self.compress_ratio,
            "budget": self.budget,
            "position_axes": self.position_axes,
            "mrope_interleaved": self.mrope_interleaved,
            "max_raw_state_slots": self.max_raw_state_slots,
            "num_main_cache_pages": self.num_main_cache_pages,
            "num_compressed_cache_pages": self.num_compressed_cache_pages,
            "compressed_page_size": self.compressed_page_size,
            "mrope_sections": self.mrope_sections,
            "rms_norm_eps": self.rms_norm_eps,
            "lsb_bits": self.lsb_bits,
            "z_param": self.z_param,
            "single_token_per_request": self.single_token_per_request,
            "attention_splits": self.attention_splits,
            "score_workspace_bytes": self.score_workspace_bytes,
            "selected_forward_fp8": self.selected_forward_fp8,
            "abi": self.abi,
            "autotune_effort": self.autotune_effort.value,
        }

    def program_payload(self) -> dict[str, object]:
        payload = self.to_dict()
        payload.pop("autotune_effort")
        return payload


@dataclass(frozen=True, kw_only=True)
class IsoIndexConfig:
    backend: str = "cutedsl"
    sparse_gqa_direct_kv_warps: int = 2
    sparse_gqa_split_cta_cap: int = 0

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> IsoIndexConfig:
        if set(payload) != {
            "backend",
            "sparse_gqa_direct_kv_warps",
            "sparse_gqa_split_cta_cap",
        }:
            raise ValueError(
                "IsoIndex configs require exactly backend, sparse_gqa_direct_kv_warps, "
                "and sparse_gqa_split_cta_cap"
            )
        backend = payload["backend"]
        if not isinstance(backend, str):
            raise TypeError("IsoIndex backend must be a string")
        direct_kv_warps = payload["sparse_gqa_direct_kv_warps"]
        if not isinstance(direct_kv_warps, int) or isinstance(direct_kv_warps, bool):
            raise TypeError("IsoIndex sparse_gqa_direct_kv_warps must be an integer")
        split_cta_cap = payload["sparse_gqa_split_cta_cap"]
        if not isinstance(split_cta_cap, int) or isinstance(split_cta_cap, bool):
            raise TypeError("IsoIndex sparse_gqa_split_cta_cap must be an integer")
        return cls(
            backend=backend,
            sparse_gqa_direct_kv_warps=direct_kv_warps,
            sparse_gqa_split_cta_cap=split_cta_cap,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "sparse_gqa_direct_kv_warps": self.sparse_gqa_direct_kv_warps,
            "sparse_gqa_split_cta_cap": self.sparse_gqa_split_cta_cap,
        }


def _default_config(
    query: IsoIndexQuery,
    device: DeviceIdentity | None,
) -> IsoIndexConfig:
    is_sm121 = getattr(device, "compute_capability", None) == (12, 1)
    if is_sm121:
        sm_count = _active_sm_count(device)
        split_cta_cap = (
            (2 * sm_count if sm_count is not None else 0)
            if query.max_q_rows <= 4
            else 256
        )
    else:
        split_cta_cap = 0
    direct_kv_warps = 4 if _force_direct_4warps(query, device) else 2
    if query.selected_forward_fp8:
        direct_kv_warps = FP8_DIRECT_KV_WARPS
    return IsoIndexConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=direct_kv_warps,
        sparse_gqa_split_cta_cap=split_cta_cap,
    )


def _validate_query(
    query: IsoIndexQuery,
    _device: DeviceIdentity | None,
) -> None:
    _validate_attention_splits(query.attention_splits)
    _validate_score_workspace_bytes(query.score_workspace_bytes)
    if query.q_dtype != "bfloat16":
        raise ValueError("IsoIndex requires BF16 queries")
    if query.kv_dtype not in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv"):
        raise ValueError(
            "IsoIndex requires BF16, FP8 E4M3, nvfp4_4o6k, or nvfp4_4o6kv KV storage"
        )
    if query.lsb_bits not in (2, 4):
        raise ValueError(f"IsoIndex lsb_bits must be 2 or 4, got {query.lsb_bits}")
    if (
        not isinstance(query.z_param, (int, float))
        or isinstance(query.z_param, bool)
        or not math.isfinite(float(query.z_param))
        or float(query.z_param) <= 0.0
    ):
        raise ValueError("IsoIndex z_param must be a finite positive float")
    if not isinstance(query.single_token_per_request, bool):
        raise TypeError("IsoIndex single_token_per_request must be a bool")
    if (
        query.head_dim != 256
        or query.index_head_dim != 128
        or query.index_rotary_dim != 64
        or query.index_heads != 4
        or query.index_kv_heads != 1
        or query.compress_ratio != 4
        or query.budget != 2048
        or query.main_page_size != 128
        or query.compressed_page_size != 32
    ):
        raise ValueError(
            "IsoIndex requires Qwen4 QSA geometry: head_dim=256, index_head_dim=128, "
            "index_rotary_dim=64, index_heads=4, index_kv_heads=1, compress_ratio=4, "
            "budget=2048, main_page_size=128, compressed_page_size=32"
        )
    selection_width = int(query.budget) + int(query.compress_ratio) - 1
    if not is_qwen_geometry(
        q_heads=int(query.q_heads),
        kv_heads=int(query.kv_heads),
        head_dim=int(query.head_dim),
        selection_width=selection_width,
        block_n=_QWEN_CUTE_BLOCK_N,
        splits=_QWEN_CUTE_NUM_SPLITS,
    ):
        raise ValueError(
            "IsoIndex requires the native CuTe sparse-GQA geometry: positive "
            "q_heads divisible by kv_heads, head_dim=256, and "
            f"selection_width>={_QWEN_CUTE_MIN_SELECTION_WIDTH}"
        )
    if not isinstance(query.selected_forward_fp8, bool):
        raise ValueError("IsoIndex selected_forward_fp8 must be a bool")
    if query.selected_forward_fp8 and not use_selected_forward_fp8(
        fp8_kv=query.kv_dtype == "float8_e4m3fn",
        head_dim=query.head_dim,
        q_heads=query.q_heads,
        kv_heads=query.kv_heads,
        enabled=True,
    ):
        raise ValueError(
            "IsoIndex selected_forward_fp8 requires FP8 E4M3 KV, head_dim=256, "
            "and at most 16 query heads per KV head"
        )
    if (
        min(
            query.max_batch,
            query.max_q_rows,
            query.max_seq_len,
            query.max_raw_state_slots,
            query.num_main_cache_pages,
            query.num_compressed_cache_pages,
        )
        <= 0
    ):
        raise ValueError("IsoIndex profile geometry must be positive")
    if query.max_seq_len < query.compress_ratio:
        raise ValueError(
            f"IsoIndex max_seq_len must be at least {query.compress_ratio}"
        )
    if query.max_seq_len > (1 << 31) - 1:
        raise ValueError("IsoIndex max_seq_len must fit in positive int32 positions")
    max_page_count = 1 << 31
    if query.num_main_cache_pages > max_page_count:
        raise ValueError(
            "IsoIndex num_main_cache_pages must fit in nonnegative int32 IDs"
        )
    if query.num_compressed_cache_pages > max_page_count:
        raise ValueError(
            "IsoIndex num_compressed_cache_pages must fit in nonnegative int32 IDs"
        )
    if query.max_raw_state_slots < query.max_batch:
        raise ValueError("IsoIndex max_raw_state_slots must cover max_batch")
    min_main_pages = math.ceil(query.max_seq_len / query.main_page_size)
    if query.num_main_cache_pages < min_main_pages:
        raise ValueError("IsoIndex main KV pool cannot cover max_seq_len")
    min_compressed_pages = math.ceil(
        (query.max_seq_len // query.compress_ratio) / query.compressed_page_size
    )
    if query.num_compressed_cache_pages < min_compressed_pages:
        raise ValueError("IsoIndex compressed KV pool cannot cover max_seq_len")
    if query.max_q_rows < query.max_batch:
        raise ValueError("IsoIndex max_q_rows must cover max_batch")
    if query.single_token_per_request and query.max_q_rows > query.max_batch:
        raise ValueError(
            "IsoIndex single_token_per_request requires max_q_rows <= max_batch"
        )
    if query.max_speculative_tokens < 0:
        raise ValueError("IsoIndex speculative-token capacity must be nonnegative")
    if query.max_speculative_tokens > query.main_page_size - query.compress_ratio:
        raise ValueError(
            "IsoIndex raw_ring_capacity must divide main_page_size and cover "
            "speculative history"
        )
    if query.position_axes not in (1, 3):
        raise ValueError("IsoIndex position_axes must be 1 or 3")
    if query.position_axes == 1:
        if query.mrope_interleaved:
            raise ValueError("scalar-position IsoIndex cannot use interleaved M-RoPE")
        if query.mrope_sections is not None:
            raise ValueError("scalar-position IsoIndex cannot declare M-RoPE sections")
    else:
        half = query.index_rotary_dim // 2
        if (
            query.mrope_sections is None
            or len(query.mrope_sections) != 3
            or any(
                type(section) is not int or section <= 0
                for section in query.mrope_sections
            )
            or sum(query.mrope_sections) != half
        ):
            raise ValueError(
                "3-axis IsoIndex requires three positive M-RoPE sections summing to "
                f"{half}"
            )
        if query.mrope_interleaved:
            expected_sections = ((half + 2) // 3, (half + 1) // 3, half // 3)
            if tuple(query.mrope_sections) != expected_sections:
                raise ValueError(
                    "interleaved IsoIndex mrope_sections must match the round-robin "
                    f"axis counts {expected_sections}"
                )

    operands = query.abi.get("operands")
    expected_ranks = {
        "request_ids": 1,
        "rope_positions": 2,
        "index_query": 3,
        "raw_index_key": 2,
        "main_k_cache": 4,
        "main_v_cache": 4,
        "main_block_table": 2,
        "isoindex_msb": 3,
        "isoindex_lsb": 3,
        "isoindex_scale": 2,
        "compressed_block_table": 2,
        "raw_k_ring": 3,
        "raw_logical_positions": 2,
        "raw_rope_positions": 3,
        "raw_interval_start_positions": 1,
        "raw_state_slot_ids": 1,
        "index_q_norm_weight": 1,
        "index_k_norm_weight": 1,
        "rope_cos": 2,
        "rope_sin": 2,
    }
    kv_is_nvfp4 = query.kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv")
    if kv_is_nvfp4:
        expected_ranks["main_k_scales"] = 4
        expected_ranks["main_v_scales"] = 4
    if not isinstance(operands, FrozenMapping) or set(operands) != set(expected_ranks):
        raise ValueError("IsoIndex query requires complete normalized ABI metadata")
    for name, rank in expected_ranks.items():
        descriptor = operands[name]
        if (
            not isinstance(descriptor, FrozenMapping)
            or set(descriptor) != {"dtype", "strides"}
            or not isinstance(descriptor["dtype"], str)
            or len(tuple(descriptor["strides"])) != rank
            or any(type(stride) is not int or stride <= 0 for stride in descriptor["strides"])
        ):
            raise ValueError(f"IsoIndex {name} ABI metadata is invalid")
    expected_dtypes = {
        "request_ids": ("int32", "int64"),
        "rope_positions": ("int64",),
        "index_query": ("bfloat16",),
        "raw_index_key": ("bfloat16",),
        "main_k_cache": ("uint8",) if kv_is_nvfp4 else (query.kv_dtype,),
        "main_v_cache": ("uint8",) if kv_is_nvfp4 else (query.kv_dtype,),
        "main_block_table": ("int32",),
        "isoindex_msb": ("uint8",),
        "isoindex_lsb": ("uint8",),
        "isoindex_scale": ("float16",),
        "compressed_block_table": ("int32",),
        "raw_k_ring": ("bfloat16",),
        "raw_logical_positions": ("int64",),
        "raw_rope_positions": ("int64",),
        "raw_interval_start_positions": ("int64",),
        "raw_state_slot_ids": ("int32", "int64"),
        "index_q_norm_weight": ("float32",),
        "index_k_norm_weight": ("float32",),
        "rope_cos": ("float32",),
        "rope_sin": ("float32",),
    }
    if kv_is_nvfp4:
        expected_dtypes["main_k_scales"] = ("uint8", "float8_e4m3fn")
        expected_dtypes["main_v_scales"] = ("uint8", "float8_e4m3fn")
    for name, dtypes in expected_dtypes.items():
        if operands[name]["dtype"] not in dtypes:
            raise ValueError(f"IsoIndex {name} ABI dtype is unsupported")
    if (
        not isinstance(query.rms_norm_eps, float)
        or not math.isfinite(query.rms_norm_eps)
        or not query.rms_norm_eps > 0
    ):
        raise ValueError("IsoIndex RMS normalization epsilon must be positive")


def _validate_config(
    _query: IsoIndexQuery,
    config: IsoIndexConfig,
    _device: DeviceIdentity | None,
) -> None:
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported IsoIndex backend {config.backend!r}")
    if (
        not isinstance(config.sparse_gqa_direct_kv_warps, int)
        or isinstance(config.sparse_gqa_direct_kv_warps, bool)
        or config.sparse_gqa_direct_kv_warps not in (1, 2, 4)
    ):
        raise ValueError("IsoIndex sparse_gqa_direct_kv_warps must be 1, 2, or 4")
    if (
        not isinstance(config.sparse_gqa_split_cta_cap, int)
        or isinstance(config.sparse_gqa_split_cta_cap, bool)
        or config.sparse_gqa_split_cta_cap < 0
    ):
        raise ValueError(
            "IsoIndex sparse_gqa_split_cta_cap must be a non-negative integer"
        )


_KEY_FIELDS = frozenset(IsoIndexQuery.__dataclass_fields__) - {
    "num_main_cache_pages",
    "num_compressed_cache_pages",
}


def _encode_query(query: IsoIndexQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


def _parameters(query: IsoIndexQuery, device: DeviceIdentity | None) -> ParameterSpace:
    default_cap = _default_config(query, device).sparse_gqa_split_cta_cap
    sm_count = _active_sm_count(device)
    if query.attention_splits == 0 and sm_count is not None:
        cap_values = _distinct_split_caps(query, default_cap, sm_count)
    else:
        cap_values = (default_cap,)
    values = {"sparse_gqa_split_cta_cap": cap_values}
    if query.selected_forward_fp8:
        values["sparse_gqa_direct_kv_warps"] = (FP8_DIRECT_KV_WARPS,)
    predicates = (
        (lambda choice: choice["sparse_gqa_direct_kv_warps"] == 4,)
        if _force_direct_4warps(query, device)
        else ()
    )
    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        autotune_effort=query.autotune_effort,
        predicates=predicates,
    )


TUNING = TuningContract(
    component_id="attention.isoindex",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset(IsoIndexConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=IsoIndexConfig.to_dict,
    decode_config=IsoIndexConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(
            name="sparse_gqa_direct_kv_warps",
            values=(1, 2, 4),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="sparse_gqa_split_cta_cap",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_parameters,
    candidate_contract_version=1,
)


__all__ = ["IsoIndexConfig", "IsoIndexQuery", "TUNING"]
