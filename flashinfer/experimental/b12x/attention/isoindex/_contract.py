"""Capacity, binding, zero-copy CuTeDSL facades, and runtime contract for IsoIndex."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import torch

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches,
    load_programs,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation.types import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    plan_from_handle,
    require_prepared,
)

from ..paged._controls import use_selected_forward_fp8
from ..qsa._contract import (
    _ALIGN_BYTES,
    _NVFP4_KV_FORMATS,
    _align_up,
    _canonical_device,
    _check_tensor,
    _contiguous_strides,
    _descriptor,
    _dtype_name,
    _qwen_row_splits,
    _require_mutation_alias_contract,
    _require_non_overlapping_layout,
    _require_operand_abi,
    _resolve_kv_spec,
    _scratch_view,
)
from ..qsa._sparse_gqa_cute_config import (
    BLOCK_N as _QWEN_CUTE_BLOCK_N,
    MIN_SELECTION_WIDTH as _QWEN_CUTE_MIN_SELECTION_WIDTH,
    NUM_SPLITS as _QWEN_CUTE_NUM_SPLITS,
    _is_nvfp4_aligned_cache,
    _is_page_token_head_layout,
    is_qwen_geometry,
    split_row_limit,
)
from ._gauges import (
    GAUGE_FIELDS,
    GAUGE_SHAPES,
    IsoIndexGauge,
    compute_nested_tables,
)
from ._tuning import (
    IsoIndexConfig,
    IsoIndexQuery,
    TUNING,
    _validate_attention_splits,
    _validate_score_workspace_bytes,
)

PAGE_TOKENS = 128
PAGE_SIZE_GROUPS = 32
COMPRESS_RATIO = 4
BUDGET_TOKENS = 2048
BUDGET_GROUPS = 512
SELECTION_WIDTH = BUDGET_TOKENS + COMPRESS_RATIO - 1  # 2051
INDEX_HEADS = 4
INDEX_HEAD_DIM = 128
INDEX_ROTARY_DIM = 64
HIST_BINS = 1024
_DECODE_DIRECT_ROW_CAP = 128
_DEFAULT_DECODE_WORKSPACE_ROWS = 64
_DEFAULT_DECODE_WORKSPACE_BYTES = 128 << 20
_DEFAULT_PREFILL_WORKSPACE_BYTES = 256 << 20
_PREFILL_WORKSPACE_MAX_ROWS = 4096
_MAX_CANDS_PER_ROW_CAP = 32768
_MAX_CAPPED_Z_PARAM = 3.0


def _lsb_bytes_per_group(lsb_bits: int) -> int:
    if lsb_bits == 4:
        return 64
    if lsb_bits == 2:
        return 32
    raise ValueError(f"IsoIndex lsb_bits must be 2 or 4, got {lsb_bits}")


@dataclass(frozen=True, kw_only=True)
class CacheRequirements:
    """Per-page shapes and byte layout for IsoIndex 128-token paged caches."""

    dtype: torch.dtype
    kv_dtype: torch.dtype
    lsb_bits: int
    main_k_page_shape: tuple[int, int, int]
    main_v_page_shape: tuple[int, int, int]
    isoindex_msb_page_shape: tuple[int, int]
    isoindex_lsb_page_shape: tuple[int, int]
    isoindex_scale_page_shape: tuple[int]
    raw_k_ring_shape: tuple[int, int]
    raw_logical_positions_shape: tuple[int]
    raw_rope_positions_shape: tuple[int, int]
    raw_interval_start_positions_shape: tuple[int]
    main_k_page_nbytes: int
    main_v_page_nbytes: int
    main_kv_page_nbytes: int
    isoindex_msb_page_nbytes: int
    isoindex_lsb_page_nbytes: int
    isoindex_scale_page_nbytes: int
    isoindex_page_nbytes: int
    raw_page_nbytes: int
    raw_ring_capacity: int
    selection_width: int
    alignment_bytes: int
    kv_format: str = "bfloat16"
    main_k_scale_page_shape: tuple[int, int, int] | None = None
    main_v_scale_page_shape: tuple[int, int, int] | None = None
    main_k_scale_page_nbytes: int = 0
    main_v_scale_page_nbytes: int = 0
    main_scale_dtype: torch.dtype | None = None


def cache_requirements(
    *,
    main_page_size: int = PAGE_TOKENS,
    kv_heads: int = 2,
    head_dim: int = 256,
    index_head_dim: int = INDEX_HEAD_DIM,
    compress_ratio: int = COMPRESS_RATIO,
    budget: int = BUDGET_TOKENS,
    lsb_bits: int = 4,
    position_axes: int = 1,
    max_speculative_tokens: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    kv_dtype: torch.dtype | None = None,
    kv_format: str | None = None,
) -> CacheRequirements:
    """Describe IsoIndex cache storage without requiring a device or pool capacity."""
    for name, val in (
        ("main_page_size", main_page_size),
        ("kv_heads", kv_heads),
        ("head_dim", head_dim),
        ("index_head_dim", index_head_dim),
        ("compress_ratio", compress_ratio),
        ("budget", budget),
        ("lsb_bits", lsb_bits),
        ("position_axes", position_axes),
        ("max_speculative_tokens", max_speculative_tokens),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an integer")
    if int(main_page_size) != PAGE_TOKENS:
        raise ValueError(
            f"IsoIndex requires main_page_size={PAGE_TOKENS}, got {main_page_size}"
        )
    if int(compress_ratio) != COMPRESS_RATIO:
        raise ValueError(
            f"IsoIndex requires compress_ratio={COMPRESS_RATIO}, got {compress_ratio}"
        )
    if int(budget) != BUDGET_TOKENS:
        raise ValueError(f"IsoIndex requires budget={BUDGET_TOKENS}, got {budget}")
    if int(head_dim) != 256 or int(index_head_dim) != INDEX_HEAD_DIM:
        raise ValueError("IsoIndex requires head_dim=256 and index_head_dim=128")
    if int(kv_heads) <= 0:
        raise ValueError("kv_heads must be positive")
    if int(lsb_bits) not in (2, 4):
        raise ValueError(f"IsoIndex lsb_bits must be 2 or 4, got {lsb_bits}")
    if int(position_axes) not in (1, 3):
        raise ValueError("position_axes must be 1 or 3")
    if int(max_speculative_tokens) < 0:
        raise ValueError("max_speculative_tokens must be nonnegative")
    if dtype != torch.bfloat16:
        raise TypeError("IsoIndex query dtype must be torch.bfloat16")
    resolved_kv_dtype, resolved_kv_format = _resolve_kv_spec(kv_dtype, kv_format)

    ratio = COMPRESS_RATIO
    minimum_ring = ratio * math.ceil((ratio + int(max_speculative_tokens)) / ratio)
    raw_ring_capacity = next(
        (
            capacity
            for capacity in range(minimum_ring, PAGE_TOKENS + 1, ratio)
            if PAGE_TOKENS % capacity == 0
        ),
        None,
    )
    if raw_ring_capacity is None:
        raise ValueError(
            "raw_ring_capacity must divide main_page_size and cover speculative history"
        )

    kv_element_nbytes = resolved_kv_dtype.itemsize
    if resolved_kv_format in _NVFP4_KV_FORMATS:
        main_page_shape = (PAGE_TOKENS, int(kv_heads), int(head_dim) // 2)
        main_page_nbytes = math.prod(main_page_shape) * kv_element_nbytes
        main_scale_page_shape: tuple[int, int, int] | None = (
            PAGE_TOKENS,
            int(kv_heads),
            int(head_dim) // 16,
        )
        main_scale_page_nbytes = math.prod(main_scale_page_shape)
        main_scale_dtype: torch.dtype | None = torch.uint8
        main_kv_page_nbytes = 2 * (main_page_nbytes + main_scale_page_nbytes)
    else:
        main_page_shape = (PAGE_TOKENS, int(kv_heads), int(head_dim))
        main_page_nbytes = math.prod(main_page_shape) * kv_element_nbytes
        main_scale_page_shape = None
        main_scale_page_nbytes = 0
        main_scale_dtype = None
        main_kv_page_nbytes = 2 * main_page_nbytes

    lsb_bytes = _lsb_bytes_per_group(int(lsb_bits))
    msb_shape = (PAGE_SIZE_GROUPS, 32)
    lsb_shape = (PAGE_SIZE_GROUPS, lsb_bytes)
    scale_shape = (PAGE_SIZE_GROUPS,)
    msb_nbytes = math.prod(msb_shape) * torch.uint8.itemsize
    lsb_nbytes = math.prod(lsb_shape) * torch.uint8.itemsize
    scale_nbytes = math.prod(scale_shape) * torch.float16.itemsize
    isoindex_page_nbytes = msb_nbytes + lsb_nbytes + scale_nbytes

    raw_k_ring_shape = (raw_ring_capacity, INDEX_HEAD_DIM)
    raw_logical_positions_shape = (raw_ring_capacity,)
    raw_rope_positions_shape = (raw_ring_capacity, int(position_axes))
    raw_page_nbytes = (
        math.prod(raw_k_ring_shape) * dtype.itemsize
        + math.prod(raw_logical_positions_shape) * torch.int64.itemsize
        + math.prod(raw_rope_positions_shape) * torch.int64.itemsize
        + torch.int64.itemsize
    )

    return CacheRequirements(
        dtype=dtype,
        kv_dtype=resolved_kv_dtype,
        kv_format=resolved_kv_format,
        lsb_bits=int(lsb_bits),
        main_k_page_shape=main_page_shape,
        main_v_page_shape=main_page_shape,
        main_k_scale_page_shape=main_scale_page_shape,
        main_v_scale_page_shape=main_scale_page_shape,
        main_k_scale_page_nbytes=main_scale_page_nbytes,
        main_v_scale_page_nbytes=main_scale_page_nbytes,
        main_scale_dtype=main_scale_dtype,
        isoindex_msb_page_shape=msb_shape,
        isoindex_lsb_page_shape=lsb_shape,
        isoindex_scale_page_shape=scale_shape,
        raw_k_ring_shape=raw_k_ring_shape,
        raw_logical_positions_shape=raw_logical_positions_shape,
        raw_rope_positions_shape=raw_rope_positions_shape,
        raw_interval_start_positions_shape=(1,),
        main_k_page_nbytes=main_page_nbytes,
        main_v_page_nbytes=main_page_nbytes,
        main_kv_page_nbytes=main_kv_page_nbytes,
        isoindex_msb_page_nbytes=msb_nbytes,
        isoindex_lsb_page_nbytes=lsb_nbytes,
        isoindex_scale_page_nbytes=scale_nbytes,
        isoindex_page_nbytes=isoindex_page_nbytes,
        raw_page_nbytes=raw_page_nbytes,
        raw_ring_capacity=raw_ring_capacity,
        selection_width=SELECTION_WIDTH,
        alignment_bytes=_ALIGN_BYTES,
    )


@dataclass(frozen=True)
class IsoIndexTables:
    """Persistent read-only lookup tables shared across layers (~512 B)."""

    lsb_bits: int
    lut: torch.Tensor
    sub_thresh: torch.Tensor

    def __post_init__(self) -> None:
        if self.lsb_bits not in (2, 4):
            raise ValueError(f"IsoIndexTables lsb_bits must be 2 or 4, got {self.lsb_bits}")
        if not isinstance(self.lut, torch.Tensor):
            raise TypeError("IsoIndexTables.lut must be a torch.Tensor")
        levels = 1 << self.lsb_bits
        dev = self.lut.device
        for name, tensor, shape, dtype in (
            ("lut", self.lut, (4 * levels,), torch.float32),
            ("sub_thresh", self.sub_thresh, (4, levels - 1), torch.float32),
        ):
            _check_tensor(
                tensor,
                name=f"IsoIndexTables.{name}",
                device=dev,
                shape=shape,
                dtype=dtype,
                contiguous=True,
            )


def allocate_tables(
    lsb_bits: int,
    device: torch.device | str,
) -> IsoIndexTables:
    """Allocate persistent nested quantization lookup tables."""
    dev = _canonical_device(device)
    lut, sub_thresh = compute_nested_tables(int(lsb_bits), dev)
    return IsoIndexTables(
        lsb_bits=int(lsb_bits),
        lut=lut,
        sub_thresh=sub_thresh,
    )


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static model geometry and serving capacities for one IsoIndex plan."""

    device: torch.device | str
    max_batch: int
    max_raw_state_slots: int
    max_q_rows: int
    max_seq_len: int
    num_main_cache_pages: int
    num_compressed_cache_pages: int
    main_page_size: int = PAGE_TOKENS
    compressed_page_size: int = PAGE_SIZE_GROUPS
    max_speculative_tokens: int = 0
    q_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    index_heads: int = INDEX_HEADS
    index_kv_heads: int = 1
    index_head_dim: int = INDEX_HEAD_DIM
    index_rotary_dim: int = INDEX_ROTARY_DIM
    compress_ratio: int = COMPRESS_RATIO
    budget: int = BUDGET_TOKENS
    lsb_bits: int = 4
    z_param: float = 1.0
    single_token_per_request: bool = False
    page_shard_world: int = 1
    position_axes: int = 1
    mrope_sections: tuple[int, int, int] | None = None
    mrope_interleaved: bool = False
    rms_norm_eps: float = 1e-6
    dtype: torch.dtype = torch.bfloat16
    kv_dtype: torch.dtype | None = None
    kv_format: str | None = None
    attention_splits: int = 0
    score_workspace_bytes: int | None = None
    selected_forward_fp8: bool | None = None

    def __post_init__(self) -> None:
        _validate_attention_splits(self.attention_splits)
        _validate_score_workspace_bytes(self.score_workspace_bytes)
        object.__setattr__(self, "device", _canonical_device(self.device))
        if self.device.type != "cuda":
            raise ValueError(f"IsoIndex requires a CUDA device, got {self.device}")
        for name in (
            "max_batch",
            "max_raw_state_slots",
            "max_q_rows",
            "max_seq_len",
            "num_main_cache_pages",
            "num_compressed_cache_pages",
            "main_page_size",
            "compressed_page_size",
            "max_speculative_tokens",
            "q_heads",
            "kv_heads",
            "head_dim",
            "index_heads",
            "index_kv_heads",
            "index_head_dim",
            "index_rotary_dim",
            "compress_ratio",
            "budget",
            "lsb_bits",
            "page_shard_world",
            "position_axes",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"{name} must be an integer")
        if int(self.main_page_size) != PAGE_TOKENS:
            raise ValueError(
                f"IsoIndex requires main_page_size={PAGE_TOKENS}, got {self.main_page_size}"
            )
        if int(self.compressed_page_size) != PAGE_SIZE_GROUPS:
            raise ValueError(
                f"IsoIndex requires compressed_page_size={PAGE_SIZE_GROUPS}, "
                f"got {self.compressed_page_size}"
            )
        if int(self.compress_ratio) != COMPRESS_RATIO or int(self.budget) != BUDGET_TOKENS:
            raise ValueError("IsoIndex requires compress_ratio=4 and budget=2048")
        if (
            int(self.head_dim) != 256
            or int(self.index_heads) != INDEX_HEADS
            or int(self.index_kv_heads) != 1
            or int(self.index_head_dim) != INDEX_HEAD_DIM
            or int(self.index_rotary_dim) != INDEX_ROTARY_DIM
        ):
            raise ValueError(
                "IsoIndex requires head_dim=256, index_heads=4, index_kv_heads=1, "
                "index_head_dim=128, index_rotary_dim=64"
            )
        if int(self.lsb_bits) not in (2, 4):
            raise ValueError(f"IsoIndex lsb_bits must be 2 or 4, got {self.lsb_bits}")
        if int(self.page_shard_world) not in (1, 2, 4):
            raise ValueError(
                f"IsoIndex page_shard_world must be 1, 2, or 4, got {self.page_shard_world}"
            )
        if (
            int(self.page_shard_world) > 1
            and int(self.max_seq_len) % (PAGE_TOKENS * int(self.page_shard_world)) != 0
        ):
            raise ValueError(
                "IsoIndex page_shard_world > 1 requires max_seq_len divisible by "
                "main_page_size * page_shard_world"
            )
        if (
            not isinstance(self.z_param, (int, float))
            or isinstance(self.z_param, bool)
            or not math.isfinite(float(self.z_param))
            or float(self.z_param) <= 0.0
        ):
            raise ValueError("IsoIndex z_param must be a finite positive float")
        object.__setattr__(self, "z_param", float(self.z_param))
        if not isinstance(self.single_token_per_request, bool):
            raise TypeError("single_token_per_request must be a bool")
        if not isinstance(self.mrope_interleaved, bool):
            raise TypeError("mrope_interleaved must be a bool")

        for name in (
            "max_batch",
            "max_raw_state_slots",
            "max_q_rows",
            "max_seq_len",
            "num_main_cache_pages",
            "num_compressed_cache_pages",
            "q_heads",
            "kv_heads",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(self.max_speculative_tokens) < 0:
            raise ValueError("max_speculative_tokens must be nonnegative")
        if int(self.max_speculative_tokens) > PAGE_TOKENS - COMPRESS_RATIO:
            raise ValueError(
                "raw_ring_capacity must divide main_page_size and cover "
                "speculative history"
            )
        if (
            isinstance(self.rms_norm_eps, bool)
            or not isinstance(self.rms_norm_eps, (int, float))
            or not math.isfinite(float(self.rms_norm_eps))
            or float(self.rms_norm_eps) <= 0
        ):
            raise ValueError("rms_norm_eps must be finite and positive")
        object.__setattr__(self, "rms_norm_eps", float(self.rms_norm_eps))
        if int(self.max_raw_state_slots) < int(self.max_batch):
            raise ValueError("max_raw_state_slots must be at least max_batch")
        if int(self.max_q_rows) < int(self.max_batch):
            raise ValueError("max_q_rows must be at least max_batch")
        if self.single_token_per_request and int(self.max_q_rows) > int(self.max_batch):
            raise ValueError(
                "single_token_per_request requires max_q_rows <= max_batch"
            )
        if int(self.max_seq_len) < COMPRESS_RATIO:
            raise ValueError("max_seq_len must be at least compress_ratio")
        if int(self.max_seq_len) > torch.iinfo(torch.int32).max:
            raise ValueError("max_seq_len must fit in positive int32 positions")
        max_page_count = torch.iinfo(torch.int32).max + 1
        if int(self.num_main_cache_pages) > max_page_count:
            raise ValueError("num_main_cache_pages must fit in nonnegative int32 IDs")
        if int(self.num_compressed_cache_pages) > max_page_count:
            raise ValueError(
                "num_compressed_cache_pages must fit in nonnegative int32 IDs"
            )
        if self.dtype != torch.bfloat16:
            raise TypeError("IsoIndex query dtype must be torch.bfloat16")
        resolved_kv_dtype, resolved_kv_format = _resolve_kv_spec(
            self.kv_dtype, self.kv_format
        )
        object.__setattr__(self, "kv_dtype", resolved_kv_dtype)
        object.__setattr__(self, "kv_format", resolved_kv_format)
        if self.selected_forward_fp8 is not None and not isinstance(
            self.selected_forward_fp8, bool
        ):
            raise ValueError("selected_forward_fp8 must be a bool or None")
        if self.selected_forward_fp8 is True and not use_selected_forward_fp8(
            fp8_kv=resolved_kv_format == "float8_e4m3fn",
            head_dim=int(self.head_dim),
            q_heads=int(self.q_heads),
            kv_heads=int(self.kv_heads),
            enabled=True,
        ):
            raise ValueError(
                "IsoIndex selected_forward_fp8 requires FP8 E4M3 KV, head_dim=256, "
                "and q_heads // kv_heads <= 16"
            )
        if int(self.q_heads) % int(self.kv_heads):
            raise ValueError("q_heads must be divisible by kv_heads")
        if not is_qwen_geometry(
            q_heads=int(self.q_heads),
            kv_heads=int(self.kv_heads),
            head_dim=int(self.head_dim),
            selection_width=SELECTION_WIDTH,
            block_n=_QWEN_CUTE_BLOCK_N,
            splits=_QWEN_CUTE_NUM_SPLITS,
        ):
            raise NotImplementedError(
                "IsoIndex requires the CuTe Qwen sparse-GQA geometry with "
                "q_heads divisible by kv_heads, head_dim=256, and "
                f"selection_width>={_QWEN_CUTE_MIN_SELECTION_WIDTH}"
            )
        if int(self.num_main_cache_pages) * PAGE_TOKENS < int(self.max_seq_len):
            raise ValueError("main cache capacity cannot cover max_seq_len")
        if int(self.num_compressed_cache_pages) * PAGE_SIZE_GROUPS < (
            int(self.max_seq_len) // COMPRESS_RATIO
        ):
            raise ValueError("compressed cache capacity cannot cover max_seq_len")
        if int(self.position_axes) not in (1, 3):
            raise ValueError("position_axes must be 1 or 3")
        if int(self.position_axes) == 1:
            if self.mrope_sections is not None:
                raise ValueError("mrope_sections must be None for scalar positions")
            if self.mrope_interleaved:
                raise ValueError("mrope_interleaved must be false for scalar positions")
        else:
            if self.mrope_sections is None or len(self.mrope_sections) != 3:
                raise ValueError("three-axis positions require three mrope_sections")
            if any(
                isinstance(section, bool) or not isinstance(section, int) or section <= 0
                for section in self.mrope_sections
            ):
                raise ValueError("mrope_sections must be positive integers")
            if sum(map(int, self.mrope_sections)) != INDEX_ROTARY_DIM // 2:
                raise ValueError("mrope_sections must sum to half of index_rotary_dim")
            if self.mrope_interleaved:
                half = INDEX_ROTARY_DIM // 2
                expected_sections = ((half + 2) // 3, (half + 1) // 3, half // 3)
                if tuple(map(int, self.mrope_sections)) != expected_sections:
                    raise ValueError(
                        "interleaved mrope_sections must match the round-robin "
                        f"axis counts {expected_sections}"
                    )

    @property
    def group_budget(self) -> int:
        return BUDGET_GROUPS

    @property
    def selection_width(self) -> int:
        return SELECTION_WIDTH

    @property
    def cache_requirements(self) -> CacheRequirements:
        return cache_requirements(
            main_page_size=PAGE_TOKENS,
            kv_heads=int(self.kv_heads),
            head_dim=int(self.head_dim),
            index_head_dim=INDEX_HEAD_DIM,
            compress_ratio=COMPRESS_RATIO,
            budget=BUDGET_TOKENS,
            lsb_bits=int(self.lsb_bits),
            position_axes=int(self.position_axes),
            max_speculative_tokens=int(self.max_speculative_tokens),
            dtype=self.dtype,
            kv_dtype=self.kv_dtype,
            kv_format=self.kv_format,
        )

    @property
    def raw_ring_capacity(self) -> int:
        return self.cache_requirements.raw_ring_capacity

    @property
    def max_groups(self) -> int:
        return (int(self.max_seq_len) // COMPRESS_RATIO) // int(self.page_shard_world)

    @property
    def main_table_width(self) -> int:
        return math.ceil(int(self.max_seq_len) / PAGE_TOKENS)

    @property
    def compressed_table_width(self) -> int:
        return math.ceil((int(self.max_seq_len) // COMPRESS_RATIO) / PAGE_SIZE_GROUPS)


@dataclass(frozen=True)
class _ScratchLayout:
    workspace_q_rows: int
    max_batch_groups: int
    max_cands_per_row: int
    max_cand_entries: int
    max_pack_groups: int
    max_split_row_product: int
    q_tilde_offset: int
    q_fp8_offset: int
    q_meta_offset: int
    hist_L_offset: int
    hist_U_offset: int
    lu_scratch_offset: int
    thresh_offset: int
    surv_ids_offset: int
    cand_ids_offset: int
    cand_scores_offset: int
    counters_offset: int
    staging_q_offset: int | None
    pack_k_offset: int
    pack_slots_offset: int
    safe_req_offset: int
    safe_pos_offset: int
    safe_seq_offset: int
    safe_raw_slots_offset: int
    prep_shard_rank_offset: int | None
    topk_group_ids_offset: int
    topk_group_scores_offset: int
    partial_output_offset: int
    partial_lse_offset: int
    total_nbytes: int
    # Stringify byte offsets so AOTAutograd parses them as concrete ints rather than
    # promoting them to SymInts across multi-plan torch.compile traces (mirrors qsa).
    topk_group_ids_offset_key: str = field(init=False, repr=False, compare=False)
    topk_group_scores_offset_key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "topk_group_ids_offset_key", str(int(self.topk_group_ids_offset))
        )
        object.__setattr__(
            self,
            "topk_group_scores_offset_key",
            str(int(self.topk_group_scores_offset)),
        )


def _use_collapse_by_4(caps: Caps) -> bool:
    return int(caps.max_batch) == 1 and int(caps.max_speculative_tokens) == 0


def _use_decode_selector(rows: int) -> bool:
    return int(rows) <= _DECODE_DIRECT_ROW_CAP


def _use_quad_selector(caps: Caps, rows: int) -> bool:
    """Use 4-query Pass1Quad + L1/L2-cached Refine for prefill and multi-token verify."""
    if not _use_decode_selector(rows):
        return True
    return (
        not bool(caps.single_token_per_request)
        and int(caps.max_q_rows) > int(caps.max_batch)
        and int(rows) >= 4
    )


def _is_hero_fused_decode(
    caps: Caps,
    rows: int,
    *,
    cache_only: bool,
) -> bool:
    return (
        not cache_only
        and bool(caps.single_token_per_request)
        and int(caps.position_axes) == 1
        and _use_decode_selector(rows)
    )


def _single_slice_row_cap(caps: Caps, layout: _ScratchLayout) -> int:
    return min(
        int(layout.workspace_q_rows),
        int(layout.max_batch_groups) // int(caps.max_groups),
        int(layout.max_cand_entries) // int(layout.max_cands_per_row),
    )


def _is_fused_multi_verify(
    caps: Caps,
    rows: int,
    layout: _ScratchLayout | None = None,
    *,
    cache_only: bool,
) -> bool:
    if (
        cache_only
        or bool(caps.single_token_per_request)
        or int(caps.position_axes) != 1
        or not _use_decode_selector(int(caps.max_q_rows))
        or not _use_decode_selector(rows)
    ):
        return False
    if layout is not None and int(rows) > _single_slice_row_cap(caps, layout):
        return False
    return True


def _need_staging_q(caps: Caps) -> bool:
    """Only 3-axis MRoPE query preparation requires a separate staging buffer."""
    return int(caps.position_axes) == 3


def _target_splits(caps: Caps, rows: int, *, split_cta_cap: int = 0) -> tuple[int, int]:
    return _QWEN_CUTE_BLOCK_N, caps.attention_splits or _qwen_row_splits(
        int(rows), int(caps.kv_heads), split_cta_cap=split_cta_cap
    )


def _scratch_layout(
    caps: Caps,
    *,
    split_cta_cap: int = 0,
) -> _ScratchLayout:
    max_q_rows = int(caps.max_q_rows)
    max_groups = int(caps.max_groups)
    default_budget = (
        _DEFAULT_DECODE_WORKSPACE_BYTES
        if max_q_rows <= _DEFAULT_DECODE_WORKSPACE_ROWS
        else _DEFAULT_PREFILL_WORKSPACE_BYTES
    )
    budget_bytes = (
        default_budget
        if caps.score_workspace_bytes is None
        else int(caps.score_workspace_bytes)
    )
    workspace_q_rows = min(max_q_rows, _PREFILL_WORKSPACE_MAX_ROWS)
    full_bytes = workspace_q_rows * max_groups * 16
    if full_bytes <= budget_bytes or float(caps.z_param) > _MAX_CAPPED_Z_PARAM:
        # Four 4-byte arrays (lu_scratch, surv_ids, cand_ids, cand_scores) = 16 B/entry.
        max_cands_per_row = max_groups
    else:
        # Cap per-row candidate arrays at 32,768 (64x the 512 budget; uncapped through 128K
        # context and >=12.5% survivor capacity at 1M) so lu_scratch (4 B/entry) fits ~3x
        # more query rows per slice within the same scratch budget.
        max_cands_per_row = min(max_groups, _MAX_CANDS_PER_ROW_CAP)
    bytes_per_row = max_groups * 4 + max_cands_per_row * 12
    rows_fit = min(workspace_q_rows, max(1, budget_bytes // bytes_per_row))
    max_batch_groups = rows_fit * max_groups
    max_cand_entries = rows_fit * max_cands_per_row
    max_pack_groups = (
        math.ceil(max_q_rows / COMPRESS_RATIO)
        if _use_collapse_by_4(caps)
        else max_q_rows
    )
    max_split_row_product = max(
        rows * _target_splits(caps, rows, split_cta_cap=split_cta_cap)[1]
        for rows in range(1, min(workspace_q_rows, split_row_limit(caps.kv_heads)) + 1)
    )
    need_staging_q = _need_staging_q(caps)

    offset = 0

    def alloc(nbytes: int) -> int:
        nonlocal offset
        start = _align_up(offset)
        offset = start + int(nbytes)
        return start

    q_tilde_offset = alloc(workspace_q_rows * INDEX_HEADS * INDEX_HEAD_DIM * 4)
    q_fp8_offset = alloc(workspace_q_rows * INDEX_HEADS * INDEX_HEAD_DIM * 1)
    q_meta_offset = alloc(workspace_q_rows * 28 * 4)
    hist_L_offset = alloc(workspace_q_rows * HIST_BINS * 4)
    hist_U_offset = alloc(workspace_q_rows * HIST_BINS * 4)
    lu_scratch_offset = alloc(max_batch_groups * 4)
    thresh_offset = alloc(workspace_q_rows * 2 * 4)
    surv_ids_offset = alloc(max_cand_entries * 4)
    cand_ids_offset = alloc(max_cand_entries * 4)
    cand_scores_offset = alloc(max_cand_entries * 4)
    counters_offset = alloc(workspace_q_rows * 3 * 4)

    staging_q_offset = (
        alloc(max_q_rows * INDEX_HEADS * INDEX_HEAD_DIM * 2) if need_staging_q else None
    )
    pack_k_offset = alloc(max_pack_groups * INDEX_HEAD_DIM * 2)
    pack_slots_offset = alloc(max_pack_groups * 4)

    safe_req_offset = alloc(max_q_rows * 8)
    safe_pos_offset = alloc(max_q_rows * 8)
    safe_seq_offset = alloc((int(caps.max_batch) + 1) * 4)
    safe_raw_slots_offset = alloc((int(caps.max_batch) + 1) * 8)
    prep_shard_rank_offset = alloc(8) if int(caps.page_shard_world) > 1 else None

    topk_group_ids_offset = alloc(max_q_rows * BUDGET_GROUPS * 4)
    topk_group_scores_offset = alloc(max_q_rows * BUDGET_GROUPS * 4)

    partial_output_offset = alloc(
        max_split_row_product * int(caps.q_heads) * int(caps.head_dim) * 4
    )
    partial_lse_offset = alloc(max_split_row_product * int(caps.q_heads) * 4)

    return _ScratchLayout(
        workspace_q_rows=workspace_q_rows,
        max_batch_groups=max_batch_groups,
        max_cands_per_row=max_cands_per_row,
        max_cand_entries=max_cand_entries,
        max_pack_groups=max_pack_groups,
        max_split_row_product=max_split_row_product,
        q_tilde_offset=q_tilde_offset,
        q_fp8_offset=q_fp8_offset,
        q_meta_offset=q_meta_offset,
        hist_L_offset=hist_L_offset,
        hist_U_offset=hist_U_offset,
        lu_scratch_offset=lu_scratch_offset,
        thresh_offset=thresh_offset,
        surv_ids_offset=surv_ids_offset,
        cand_ids_offset=cand_ids_offset,
        cand_scores_offset=cand_scores_offset,
        counters_offset=counters_offset,
        staging_q_offset=staging_q_offset,
        pack_k_offset=pack_k_offset,
        pack_slots_offset=pack_slots_offset,
        safe_req_offset=safe_req_offset,
        safe_pos_offset=safe_pos_offset,
        safe_seq_offset=safe_seq_offset,
        safe_raw_slots_offset=safe_raw_slots_offset,
        prep_shard_rank_offset=prep_shard_rank_offset,
        topk_group_ids_offset=topk_group_ids_offset,
        topk_group_scores_offset=topk_group_scores_offset,
        partial_output_offset=partial_output_offset,
        partial_lse_offset=partial_lse_offset,
        total_nbytes=_align_up(offset),
    )


@dataclass(frozen=True)
class IsoIndexPrograms:
    """Retained native executables for a prepared IsoIndex plan."""

    support: Mapping[str, object]
    qsa_support: Mapping[object, object]
    sparse: Mapping[str, object]
    cutedsl: Mapping[str, object]

    def __post_init__(self) -> None:
        objects = (
            *self.support.values(),
            *self.qsa_support.values(),
            *self.sparse.values(),
            *self.cutedsl.values(),
        )
        if any(item is None for item in objects):
            raise RuntimeError(
                "IsoIndex preparation did not retain every native executable"
            )
        attach_programs(self, *objects)


@dataclass(frozen=True)
class LocalSelection:
    """Sharded IsoIndex top-512 group IDs (and optional comparable FP32 scores)."""

    group_ids: torch.Tensor
    scores: torch.Tensor | None = None


@dataclass(frozen=True)
class _MaterializedPlan:
    caps: Caps
    abi: FrozenMapping
    config: IsoIndexConfig
    programs: IsoIndexPrograms | None
    _layout: _ScratchLayout
    _scratch_specs: tuple[ScratchBufferSpec, ...]

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def bind(self, **kwargs: object) -> Binding:
        raise TypeError("bind requires the session-produced prepared plan")

    def bind_for_preparation(self, **kwargs: object) -> Binding:
        return _bind_materialized(self, **kwargs)

    def run_for_preparation(self, binding: Binding, **dynamic: object) -> torch.Tensor:
        if binding.state is not self:
            raise ValueError("IsoIndex preparation binding belongs to another state")
        if not isinstance(self.programs, IsoIndexPrograms):
            raise RuntimeError(
                "IsoIndex preparation requires retained native programs"
            )
        return _run(binding, programs=self.programs, **dynamic)


@dataclass(frozen=True)
class Binding:
    """Caller-owned IsoIndex caches, gauges, tables, output, and scratch views."""

    state: _MaterializedPlan
    plan: Plan | None
    scratch: torch.Tensor
    main_k_cache: torch.Tensor
    main_v_cache: torch.Tensor
    k_descale: torch.Tensor | None
    v_descale: torch.Tensor | None
    main_block_table: torch.Tensor
    isoindex_msb: torch.Tensor
    isoindex_lsb: torch.Tensor
    isoindex_scale: torch.Tensor
    compressed_block_table: torch.Tensor
    raw_k_ring: torch.Tensor
    raw_logical_positions: torch.Tensor
    raw_rope_positions: torch.Tensor
    raw_interval_start_positions: torch.Tensor
    raw_state_slot_ids: torch.Tensor
    index_q_norm_weight: torch.Tensor
    index_k_norm_weight: torch.Tensor
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor
    gauge: IsoIndexGauge
    tables: IsoIndexTables
    output: torch.Tensor
    selected_positions: torch.Tensor
    topk_group_ids: torch.Tensor
    selection_stream: torch.cuda.Stream | None = None
    _selection_done: torch.cuda.Event | None = None
    main_k_scales: torch.Tensor | None = None
    main_v_scales: torch.Tensor | None = None


_ABI_OPERANDS = (
    "request_ids",
    "rope_positions",
    "index_query",
    "raw_index_key",
    "main_k_cache",
    "main_v_cache",
    "main_block_table",
    "isoindex_msb",
    "isoindex_lsb",
    "isoindex_scale",
    "compressed_block_table",
    "raw_k_ring",
    "raw_logical_positions",
    "raw_rope_positions",
    "raw_interval_start_positions",
    "raw_state_slot_ids",
    "index_q_norm_weight",
    "index_k_norm_weight",
    "rope_cos",
    "rope_sin",
)


def _abi_operand_names(caps: Caps) -> tuple[str, ...]:
    if caps.kv_format in _NVFP4_KV_FORMATS:
        return (*_ABI_OPERANDS, "main_k_scales", "main_v_scales")
    return _ABI_OPERANDS


def _canonical_abi(caps: Caps) -> FrozenMapping:
    req = caps.cache_requirements
    shapes = {
        "request_ids": (caps.max_q_rows,),
        "rope_positions": (caps.max_q_rows, caps.position_axes),
        "index_query": (caps.max_q_rows, INDEX_HEADS, INDEX_HEAD_DIM),
        "raw_index_key": (caps.max_q_rows, INDEX_HEAD_DIM),
        "main_k_cache": (caps.num_main_cache_pages, *req.main_k_page_shape),
        "main_v_cache": (caps.num_main_cache_pages, *req.main_v_page_shape),
        "main_block_table": (caps.max_batch, caps.main_table_width),
        "isoindex_msb": (
            caps.num_compressed_cache_pages,
            *req.isoindex_msb_page_shape,
        ),
        "isoindex_lsb": (
            caps.num_compressed_cache_pages,
            *req.isoindex_lsb_page_shape,
        ),
        "isoindex_scale": (
            caps.num_compressed_cache_pages,
            *req.isoindex_scale_page_shape,
        ),
        "compressed_block_table": (caps.max_batch, caps.compressed_table_width),
        "raw_k_ring": (
            caps.max_raw_state_slots,
            caps.raw_ring_capacity,
            INDEX_HEAD_DIM,
        ),
        "raw_logical_positions": (caps.max_raw_state_slots, caps.raw_ring_capacity),
        "raw_rope_positions": (
            caps.max_raw_state_slots,
            caps.raw_ring_capacity,
            caps.position_axes,
        ),
        "raw_interval_start_positions": (caps.max_raw_state_slots,),
        "raw_state_slot_ids": (caps.max_batch,),
        "index_q_norm_weight": (INDEX_HEAD_DIM,),
        "index_k_norm_weight": (INDEX_HEAD_DIM,),
        "rope_cos": (caps.max_seq_len, INDEX_ROTARY_DIM // 2),
        "rope_sin": (caps.max_seq_len, INDEX_ROTARY_DIM // 2),
    }
    dtypes = {
        "request_ids": torch.int64,
        "rope_positions": torch.int64,
        "index_query": caps.dtype,
        "raw_index_key": caps.dtype,
        "main_k_cache": caps.kv_dtype,
        "main_v_cache": caps.kv_dtype,
        "main_block_table": torch.int32,
        "isoindex_msb": torch.uint8,
        "isoindex_lsb": torch.uint8,
        "isoindex_scale": torch.float16,
        "compressed_block_table": torch.int32,
        "raw_k_ring": torch.bfloat16,
        "raw_logical_positions": torch.int64,
        "raw_rope_positions": torch.int64,
        "raw_interval_start_positions": torch.int64,
        "raw_state_slot_ids": torch.int64,
        "index_q_norm_weight": torch.float32,
        "index_k_norm_weight": torch.float32,
        "rope_cos": torch.float32,
        "rope_sin": torch.float32,
    }
    if caps.kv_format in _NVFP4_KV_FORMATS:
        assert req.main_k_scale_page_shape is not None
        assert req.main_v_scale_page_shape is not None
        shapes["main_k_scales"] = (
            caps.num_main_cache_pages,
            *req.main_k_scale_page_shape,
        )
        shapes["main_v_scales"] = (
            caps.num_main_cache_pages,
            *req.main_v_scale_page_shape,
        )
        dtypes["main_k_scales"] = torch.uint8
        dtypes["main_v_scales"] = torch.uint8
    return FrozenMapping(
        {
            name: FrozenMapping(
                {
                    "dtype": _dtype_name(dtypes[name]),
                    "strides": _contiguous_strides(shapes[name]),
                }
            )
            for name in _abi_operand_names(caps)
        }
    )


def invocation_from_descriptors(
    caps: Caps,
    *,
    operands: Mapping[str, Mapping[str, object]],
) -> FrozenMapping:
    """Normalize immutable IsoIndex native-ABI metadata without tensor allocation."""
    if not isinstance(caps, Caps):
        raise TypeError("caps must be isoindex.Caps")
    operand_names = _abi_operand_names(caps)
    if set(operands) != set(operand_names):
        raise ValueError("IsoIndex invocation requires every native ABI operand")
    canonical = _canonical_abi(caps)
    normalized = {}
    for name in operand_names:
        descriptor = FrozenMapping(operands[name])
        if set(descriptor) != {"dtype", "strides"}:
            raise ValueError(
                f"IsoIndex {name} ABI descriptor requires dtype and strides"
            )
        dtype, strides = descriptor["dtype"], tuple(descriptor["strides"])
        expected_strides = tuple(canonical[name]["strides"])
        if (
            not isinstance(dtype, str)
            or len(strides) != len(expected_strides)
            or any(type(value) is not int or value <= 0 for value in strides)
        ):
            raise ValueError(f"IsoIndex {name} ABI descriptor is invalid")
        normalized[name] = FrozenMapping({"dtype": dtype, "strides": strides})
    return FrozenMapping({"operands": FrozenMapping(normalized)})


def invocation_from_tensors(caps: Caps, **operands: torch.Tensor) -> FrozenMapping:
    """Capture the exact static native ABI from caller-owned IsoIndex tensors."""
    operand_names = _abi_operand_names(caps)
    if set(operands) != set(operand_names):
        raise ValueError("IsoIndex invocation requires every native ABI operand")
    if any(not isinstance(tensor, torch.Tensor) for tensor in operands.values()):
        raise TypeError("IsoIndex ABI operands must be tensors")
    return invocation_from_descriptors(
        caps, operands={name: _descriptor(operands[name]) for name in operand_names}
    )


def _abi_from_invocation(caps: Caps, invocation: FrozenMapping) -> FrozenMapping:
    if not invocation:
        return invocation_from_descriptors(caps, operands=_canonical_abi(caps))
    if set(invocation) != {"operands"} or not isinstance(
        invocation["operands"], FrozenMapping
    ):
        raise ValueError(
            "IsoIndex invocation must come from invocation_from_tensors"
        )
    return invocation_from_descriptors(caps, operands=invocation["operands"])


def _query_from_caps(caps: Caps, invocation: FrozenMapping) -> IsoIndexQuery:
    abi = _abi_from_invocation(caps, invocation)
    return IsoIndexQuery(
        selected_forward_fp8=use_selected_forward_fp8(
            fp8_kv=caps.kv_format == "float8_e4m3fn",
            head_dim=caps.head_dim,
            q_heads=caps.q_heads,
            kv_heads=caps.kv_heads,
            enabled=caps.selected_forward_fp8,
        ),
        q_dtype=_dtype_name(caps.dtype),
        kv_dtype=caps.kv_format,
        q_heads=caps.q_heads,
        kv_heads=caps.kv_heads,
        head_dim=caps.head_dim,
        index_heads=caps.index_heads,
        index_kv_heads=caps.index_kv_heads,
        index_head_dim=caps.index_head_dim,
        index_rotary_dim=caps.index_rotary_dim,
        main_page_size=caps.main_page_size,
        max_batch=caps.max_batch,
        max_q_rows=caps.max_q_rows,
        max_seq_len=caps.max_seq_len,
        max_speculative_tokens=caps.max_speculative_tokens,
        compress_ratio=caps.compress_ratio,
        budget=caps.budget,
        position_axes=caps.position_axes,
        mrope_interleaved=caps.mrope_interleaved,
        max_raw_state_slots=caps.max_raw_state_slots,
        num_main_cache_pages=caps.num_main_cache_pages,
        num_compressed_cache_pages=caps.num_compressed_cache_pages,
        compressed_page_size=caps.compressed_page_size,
        mrope_sections=caps.mrope_sections,
        rms_norm_eps=caps.rms_norm_eps,
        lsb_bits=caps.lsb_bits,
        z_param=caps.z_param,
        single_token_per_request=caps.single_token_per_request,
        page_shard_world=caps.page_shard_world,
        attention_splits=caps.attention_splits,
        score_workspace_bytes=caps.score_workspace_bytes,
        abi=abi,
    )


def _caps_from_query(query: IsoIndexQuery, *, ordinal: int) -> Caps:
    return Caps(
        device=torch.device("cuda", ordinal),
        max_batch=query.max_batch,
        max_raw_state_slots=query.max_raw_state_slots,
        max_q_rows=query.max_q_rows,
        max_seq_len=query.max_seq_len,
        num_main_cache_pages=query.num_main_cache_pages,
        num_compressed_cache_pages=query.num_compressed_cache_pages,
        main_page_size=query.main_page_size,
        compressed_page_size=query.compressed_page_size,
        max_speculative_tokens=query.max_speculative_tokens,
        q_heads=query.q_heads,
        kv_heads=query.kv_heads,
        head_dim=query.head_dim,
        index_heads=query.index_heads,
        index_kv_heads=query.index_kv_heads,
        index_head_dim=query.index_head_dim,
        index_rotary_dim=query.index_rotary_dim,
        compress_ratio=query.compress_ratio,
        budget=query.budget,
        lsb_bits=query.lsb_bits,
        z_param=query.z_param,
        single_token_per_request=query.single_token_per_request,
        page_shard_world=query.page_shard_world,
        position_axes=query.position_axes,
        mrope_sections=query.mrope_sections,
        mrope_interleaved=query.mrope_interleaved,
        rms_norm_eps=query.rms_norm_eps,
        dtype=getattr(torch, query.q_dtype),
        **(
            {"kv_format": query.kv_dtype}
            if query.kv_dtype in _NVFP4_KV_FORMATS
            else {"kv_dtype": getattr(torch, query.kv_dtype)}
        ),
        attention_splits=query.attention_splits,
        score_workspace_bytes=query.score_workspace_bytes,
        selected_forward_fp8=query.selected_forward_fp8,
    )


def _materialize(
    caps: Caps, abi: FrozenMapping, config: IsoIndexConfig
) -> _MaterializedPlan:
    layout = _scratch_layout(
        caps, split_cta_cap=config.sparse_gqa_split_cta_cap
    )
    return _MaterializedPlan(
        caps=caps,
        abi=abi,
        config=config,
        programs=None,
        _layout=layout,
        _scratch_specs=(
            scratch_buffer_spec(
                "isoindex.scratch",
                nbytes=layout.total_nbytes,
                device=caps.device,
                alignment=16,
            ),
        ),
    )


def _make_pool_facade(
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    lsb_bits: int,
):
    """Build a zero-copy ``_cutedsl.IsoIndexPoolView`` over paged bit-plane tensors."""
    from . import _cutedsl

    num_pages = int(isoindex_msb.shape[0])
    lsb_u32_cols = 16 if lsb_bits == 4 else 8
    return _cutedsl.IsoIndexPoolView(
        num_pages=num_pages,
        lsb_bits=int(lsb_bits),
        device=isoindex_msb.device,
        msb_u8=isoindex_msb,
        msb_u32=isoindex_msb.view(torch.uint32).view(num_pages, PAGE_SIZE_GROUPS, 8),
        lsb_u8=isoindex_lsb,
        lsb_u32=isoindex_lsb.view(torch.uint32).view(
            num_pages, PAGE_SIZE_GROUPS, lsb_u32_cols
        ),
        scale_s2=isoindex_scale,
    )


def _make_ws_facade(
    scratch: torch.Tensor,
    layout: _ScratchLayout,
    *,
    max_groups: int,
    lsb_bits: int,
    selected_positions: torch.Tensor | None,
    out_group_ids: torch.Tensor | None = None,
    out_group_scores: torch.Tensor | None = None,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
):
    """Build a zero-copy ``_cutedsl.IsoIndexWorkspaceView`` over b12x scratch memory."""
    from . import _cutedsl

    ws_rows = int(layout.workspace_q_rows)
    bg = int(layout.max_batch_groups)
    ce = int(layout.max_cand_entries)
    q_fp8 = _scratch_view(
        scratch,
        offset_bytes=layout.q_fp8_offset,
        shape=(ws_rows, INDEX_HEADS, INDEX_HEAD_DIM),
        dtype=torch.uint8,
    )
    return _cutedsl.IsoIndexWorkspaceView(
        max_batch=ws_rows,
        max_groups=int(max_groups),
        lsb_bits=int(lsb_bits),
        max_batch_groups=bg,
        device=scratch.device,
        q_tilde=_scratch_view(
            scratch,
            offset_bytes=layout.q_tilde_offset,
            shape=(ws_rows, INDEX_HEADS, INDEX_HEAD_DIM),
            dtype=torch.float32,
        ),
        q_fp8=q_fp8,
        q_fp8_u32=q_fp8.view(torch.uint32),
        q_meta=_scratch_view(
            scratch,
            offset_bytes=layout.q_meta_offset,
            shape=(ws_rows, 28),
            dtype=torch.float32,
        ),
        hist_L=_scratch_view(
            scratch,
            offset_bytes=layout.hist_L_offset,
            shape=(ws_rows, HIST_BINS),
            dtype=torch.int32,
        ),
        hist_U=_scratch_view(
            scratch,
            offset_bytes=layout.hist_U_offset,
            shape=(ws_rows, HIST_BINS),
            dtype=torch.int32,
        ),
        lu_scratch=_scratch_view(
            scratch,
            offset_bytes=layout.lu_scratch_offset,
            shape=(bg,),
            dtype=torch.uint32,
        ),
        thresh=_scratch_view(
            scratch,
            offset_bytes=layout.thresh_offset,
            shape=(ws_rows, 2),
            dtype=torch.float32,
        ),
        surv_ids=_scratch_view(
            scratch,
            offset_bytes=layout.surv_ids_offset,
            shape=(ce,),
            dtype=torch.int32,
        ),
        cand_ids=_scratch_view(
            scratch,
            offset_bytes=layout.cand_ids_offset,
            shape=(ce,),
            dtype=torch.int32,
        ),
        cand_scores=_scratch_view(
            scratch,
            offset_bytes=layout.cand_scores_offset,
            shape=(ce,),
            dtype=torch.float32,
        ),
        counters=_scratch_view(
            scratch,
            offset_bytes=layout.counters_offset,
            shape=(ws_rows, 3),
            dtype=torch.int32,
        ),
        out_group_ids=(
            out_group_ids
            if out_group_ids is not None
            else _scratch_view(
                scratch,
                offset_bytes=layout.topk_group_ids_offset,
                shape=(ws_rows, BUDGET_GROUPS),
                dtype=torch.int32,
            )
        ),
        selected_positions=selected_positions,
        lut=tables_lut,
        sub_thresh=tables_sub_thresh,
        max_cands_per_row=int(layout.max_cands_per_row),
        out_group_scores=out_group_scores,
    )


def _isoindex_pdl_key(
    query_payload: FrozenMapping | Mapping[str, object],
    config_payload: FrozenMapping | Mapping[str, object],
    ordinal: int,
) -> tuple[bool]:
    del config_payload
    max_q_rows = (
        int(query_payload["max_q_rows"])
        if isinstance(query_payload, Mapping) and "max_q_rows" in query_payload
        else 0
    )
    if max_q_rows > _DECODE_DIRECT_ROW_CAP:
        return (False,)
    return (
        sm120_consumer_pdl_enabled(
            int(ordinal), env_var="B12X_ISOINDEX_PDL", default=True
        ),
    )


@program_cache(scope="preparation", context_key=_isoindex_pdl_key)
def compile_isoindex(
    query_payload: FrozenMapping | Mapping[str, object],
    config_payload: FrozenMapping | Mapping[str, object],
    ordinal: int,
) -> IsoIndexPrograms:
    """Compile and retain Triton bridge + Stage-2 CuTe executables on meta tensors."""
    from ..qsa._kernels import (
        _support_context,
        launch_commit_raw_ring,
        launch_prepare_index_query,
    )
    from ..qsa._sparse_gqa import compile_sparse_paged_gqa
    from ._bridge import (
        launch_extract_completed_groups,
        launch_sanitize_metadata,
    )
    from ._cutedsl import compile_cutedsl_kernels

    query = IsoIndexQuery(**dict(query_payload))
    config = IsoIndexConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    caps = _caps_from_query(query, ordinal=int(ordinal))
    state = _materialize(caps, query.abi, config)
    layout = state._layout
    abi = query.abi["operands"]
    compile_device = torch.device("meta")

    with compile_only_launches():

        def empty(
            shape: tuple[int, ...],
            dtype: torch.dtype,
            name: str | None = None,
        ) -> torch.Tensor:
            if name is None:
                return torch.empty(shape, dtype=dtype, device=compile_device)
            descriptor = abi[name]
            if descriptor["dtype"] != _dtype_name(dtype):
                raise ValueError(
                    f"IsoIndex {name} declaration dtype does not match its native operand"
                )
            return torch.empty_strided(
                shape,
                tuple(descriptor["strides"]),
                dtype=dtype,
                device=compile_device,
            )

        req = caps.cache_requirements
        rows = int(caps.max_q_rows)
        main_k = empty(
            (caps.num_main_cache_pages, *req.main_k_page_shape),
            caps.kv_dtype,
            "main_k_cache",
        )
        main_v = empty(tuple(main_k.shape), caps.kv_dtype, "main_v_cache")
        if caps.kv_format in _NVFP4_KV_FORMATS:
            assert req.main_k_scale_page_shape is not None
            main_k_scales = empty(
                (caps.num_main_cache_pages, *req.main_k_scale_page_shape),
                getattr(torch, abi["main_k_scales"]["dtype"]),
                "main_k_scales",
            )
            main_v_scales = empty(
                tuple(main_k_scales.shape),
                getattr(torch, abi["main_v_scales"]["dtype"]),
                "main_v_scales",
            )
        else:
            main_k_scales = None
            main_v_scales = None

        q = empty((rows, caps.q_heads, caps.head_dim), torch.bfloat16)
        selected = empty((rows, SELECTION_WIDTH), torch.int32)
        index_q = empty(
            (rows, INDEX_HEADS, INDEX_HEAD_DIM), torch.bfloat16, "index_query"
        )
        raw_key = empty((rows, INDEX_HEAD_DIM), torch.bfloat16, "raw_index_key")
        request_ids = empty(
            (rows,), getattr(torch, abi["request_ids"]["dtype"]), "request_ids"
        )
        positions = empty((rows,), torch.int64)
        rope_positions = empty(
            (rows, caps.position_axes), torch.int64, "rope_positions"
        )
        sequence_lengths = empty((caps.max_batch,), torch.int32)
        query_start_loc = empty((caps.max_batch + 1,), torch.int32)
        is_prefilling = empty((caps.max_batch,), torch.bool)
        compressed_table = empty(
            (caps.max_batch, caps.compressed_table_width),
            torch.int32,
            "compressed_block_table",
        )
        raw_ring = empty(
            (caps.max_raw_state_slots, caps.raw_ring_capacity, INDEX_HEAD_DIM),
            torch.bfloat16,
            "raw_k_ring",
        )
        raw_logical = empty(
            (caps.max_raw_state_slots, caps.raw_ring_capacity),
            torch.int64,
            "raw_logical_positions",
        )
        raw_rope = empty(
            (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.position_axes),
            torch.int64,
            "raw_rope_positions",
        )
        raw_interval = empty(
            (caps.max_raw_state_slots,),
            torch.int64,
            "raw_interval_start_positions",
        )
        raw_slots = empty(
            (caps.max_batch,),
            getattr(torch, abi["raw_state_slot_ids"]["dtype"]),
            "raw_state_slot_ids",
        )
        q_norm = empty((INDEX_HEAD_DIM,), torch.float32, "index_q_norm_weight")
        k_norm = empty((INDEX_HEAD_DIM,), torch.float32, "index_k_norm_weight")
        rope_cos = empty((caps.max_seq_len, INDEX_ROTARY_DIM // 2), torch.float32, "rope_cos")
        rope_sin = empty(tuple(rope_cos.shape), torch.float32, "rope_sin")

        sparse = compile_sparse_paged_gqa(
            query=q,
            key_cache=main_k,
            value_cache=main_v,
            request_ids=request_ids,
            selected_positions=selected,
            direct_kv_warps=config.sparse_gqa_direct_kv_warps,
            selected_forward_fp8=query.selected_forward_fp8,
            return_lse=False,
            key_scales=main_k_scales,
            value_scales=main_v_scales,
        )

        support: dict[str, object] = {}
        safe_req = empty((rows,), torch.int64)
        safe_pos = empty((rows,), torch.int64)
        safe_seq = empty((caps.max_batch + 1,), torch.int32)
        safe_raw = empty((caps.max_batch + 1,), torch.int64)
        if int(caps.position_axes) == 1 and (
            bool(caps.single_token_per_request)
            or _use_decode_selector(int(caps.max_q_rows))
        ):
            launch_sanitize_metadata(
                request_ids=request_ids,
                query_positions=positions,
                sequence_lengths=sequence_lengths,
                raw_state_slot_ids=raw_slots,
                safe_request_ids=safe_req,
                safe_query_positions=safe_pos,
                safe_sequence_lengths=safe_seq,
                safe_raw_state_slot_ids=safe_raw,
                max_batch=caps.max_batch,
                support=support,
            )
        launch_sanitize_metadata(
            request_ids=request_ids,
            query_positions=positions,
            sequence_lengths=sequence_lengths,
            raw_state_slot_ids=None,
            safe_request_ids=safe_req,
            safe_query_positions=safe_pos,
            safe_sequence_lengths=safe_seq,
            safe_raw_state_slot_ids=safe_raw,
            max_batch=caps.max_batch,
            support=support,
        )
        staging_q = (
            empty((rows, INDEX_HEADS, INDEX_HEAD_DIM), torch.bfloat16)
            if _need_staging_q(caps)
            else None
        )
        pack_k = empty((layout.max_pack_groups, INDEX_HEAD_DIM), torch.bfloat16)
        pack_slots = empty((layout.max_pack_groups,), torch.int32)
        launch_extract_completed_groups(
            raw_index_key=raw_key,
            query_positions=positions,
            rope_positions=rope_positions,
            request_ids=request_ids,
            query_start_loc=query_start_loc,
            raw_state_slot_ids=raw_slots,
            raw_k_ring=raw_ring,
            raw_rope_positions=raw_rope,
            key_norm_weight=k_norm,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            compressed_block_table=compressed_table,
            out_k=pack_k,
            out_slot_mapping=pack_slots,
            max_batch=caps.max_batch,
            ring_capacity=caps.raw_ring_capacity,
            position_axes=caps.position_axes,
            mrope_sections=caps.mrope_sections,
            mrope_interleaved=caps.mrope_interleaved,
            rms_norm_eps=caps.rms_norm_eps,
            collapse_by_4=_use_collapse_by_4(caps),
            support=support,
        )

        qsa_support: dict[object, object] = {}
        with _support_context(qsa_support, compiling=True):
            launch_commit_raw_ring(
                raw_index_key=raw_key,
                query_positions=positions,
                rope_positions=rope_positions,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                sequence_lengths=sequence_lengths,
                is_prefilling=is_prefilling,
                raw_state_slot_ids=raw_slots,
                raw_k_ring=raw_ring,
                raw_logical_positions=raw_logical,
                raw_rope_positions=raw_rope,
                raw_interval_start_positions=raw_interval,
                caps=caps,
                _prepared=qsa_support,
            )
            if caps.position_axes == 3:
                assert staging_q is not None
                launch_prepare_index_query(
                    index_query=index_q,
                    request_ids=request_ids,
                    norm_weight=q_norm,
                    rope_positions=rope_positions,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    prepared_query=staging_q,
                    caps=caps,
                    _prepared=qsa_support,
                )

        include_prefill = _use_quad_selector(caps, int(caps.max_q_rows))
        include_multi_commit_prep = _is_fused_multi_verify(
            caps, int(caps.max_q_rows), cache_only=False
        )
        include_topk_pack = int(caps.max_q_rows) <= _DECODE_DIRECT_ROW_CAP
        use_pdl = (
            int(caps.max_q_rows) <= _DECODE_DIRECT_ROW_CAP
            and sm120_consumer_pdl_enabled(
                int(ordinal), env_var="B12X_ISOINDEX_PDL", default=True
            )
        )
        cutedsl = compile_cutedsl_kernels(
            int(ordinal),
            lsb_bits=caps.lsb_bits,
            position_axes=caps.position_axes,
            single_token_per_request=caps.single_token_per_request,
            include_prefill=include_prefill,
            include_multi_commit_prep=include_multi_commit_prep,
            include_topk_pack=include_topk_pack,
            use_pdl=use_pdl,
            page_shard_world=caps.page_shard_world,
        )

    return IsoIndexPrograms(
        support=support,
        qsa_support=qsa_support,
        sparse=sparse,
        cutedsl=cutedsl,
    )


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: IsoIndexConfig | None = None,
) -> Plan[IsoIndexConfig]:
    """Declare IsoIndex preparation without allocating or compiling."""
    if not isinstance(caps, Caps):
        raise TypeError("caps must be isoindex.Caps")
    invocation = FrozenMapping(invocation)
    query = _query_from_caps(caps, invocation)

    def materialize_plan(selection, device):
        programs = load_programs(
            compile_isoindex(
                query.program_payload(),
                TUNING.encode_config(selection.config),
                device.ordinal,
            )
        )
        return replace(_materialize(caps, query.abi, selection.config), programs=programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _device=caps.device,
        shared=False,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.isoindex._contract:compile_isoindex",
                query.program_payload(),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, _device: MemoryRequirements(
            scratch=_materialize(caps, query.abi, config).scratch_specs(),
        ),
        _materialize=materialize_plan,
    )


def _attach_nvfp4_scale_operands(
    operands: dict[str, torch.Tensor],
    caps: Caps,
    main_k_scales: torch.Tensor | None,
    main_v_scales: torch.Tensor | None,
) -> None:
    if caps.kv_format in _NVFP4_KV_FORMATS:
        if main_k_scales is None or main_v_scales is None:
            raise ValueError(
                "NVFP4 IsoIndex runtime ABI requires main_k_scales and main_v_scales"
            )
        operands["main_k_scales"] = main_k_scales
        operands["main_v_scales"] = main_v_scales
    elif main_k_scales is not None or main_v_scales is not None:
        raise ValueError(
            "main_k_scales/main_v_scales are only valid for NVFP4 IsoIndex plans"
        )


def _gauge_named_tensors(
    mu_k_nope: torch.Tensor,
    gq_rope: torch.Tensor,
    gk_rope: torch.Tensor,
    GQ_nope: torch.Tensor,
    GK_nope: torch.Tensor,
    rad128: torch.Tensor,
) -> tuple[tuple[str, torch.Tensor], ...]:
    return (
        ("gauge.mu_k_nope", mu_k_nope),
        ("gauge.gq_rope", gq_rope),
        ("gauge.gk_rope", gk_rope),
        ("gauge.GQ_nope", GQ_nope),
        ("gauge.GK_nope", GK_nope),
        ("gauge.rad128", rad128),
    )


def _require_attention_abi(
    expected: FrozenMapping,
    caps: Caps,
    *,
    request_ids: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_block_table: torch.Tensor,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
) -> None:
    operands: dict[str, torch.Tensor] = dict(
        request_ids=request_ids,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        main_block_table=main_block_table,
    )
    _attach_nvfp4_scale_operands(operands, caps, main_k_scales, main_v_scales)
    _require_operand_abi(expected["operands"], operands)


def _require_runtime_abi(
    expected: FrozenMapping,
    caps: Caps,
    *,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    **binding_operands: torch.Tensor,
) -> None:
    operands: dict[str, torch.Tensor] = dict(
        request_ids=request_ids,
        rope_positions=rope_positions,
        index_query=index_query,
        raw_index_key=raw_index_key,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        main_block_table=main_block_table,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        **binding_operands,
    )
    _attach_nvfp4_scale_operands(operands, caps, main_k_scales, main_v_scales)
    expected_operands = expected["operands"]
    if len(operands) != len(expected_operands):
        raise ValueError("IsoIndex runtime ABI is missing declared operands")
    _require_operand_abi(expected_operands, operands)


def _require_selection_abi(
    expected: FrozenMapping,
    *,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor,
    index_query: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> None:
    _require_operand_abi(
        expected["operands"],
        dict(
            request_ids=request_ids,
            rope_positions=rope_positions,
            index_query=index_query,
            isoindex_msb=isoindex_msb,
            isoindex_lsb=isoindex_lsb,
            isoindex_scale=isoindex_scale,
            compressed_block_table=compressed_block_table,
            index_q_norm_weight=index_q_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        ),
    )


def _require_commit_selection_abi(
    expected: FrozenMapping,
    *,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> None:
    _require_operand_abi(
        expected["operands"],
        dict(
            request_ids=request_ids,
            rope_positions=rope_positions,
            index_query=index_query,
            raw_index_key=raw_index_key,
            isoindex_msb=isoindex_msb,
            isoindex_lsb=isoindex_lsb,
            isoindex_scale=isoindex_scale,
            compressed_block_table=compressed_block_table,
            raw_k_ring=raw_k_ring,
            raw_logical_positions=raw_logical_positions,
            raw_rope_positions=raw_rope_positions,
            raw_interval_start_positions=raw_interval_start_positions,
            raw_state_slot_ids=raw_state_slot_ids,
            index_q_norm_weight=index_q_norm_weight,
            index_k_norm_weight=index_k_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        ),
    )


def _bind_materialized(
    state: _MaterializedPlan,
    *,
    plan: Plan | None = None,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge: IsoIndexGauge,
    tables: IsoIndexTables,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    selection_stream: torch.cuda.Stream | None = None,
    selection_done: torch.cuda.Event | None = None,
) -> Binding:
    caps = state.caps
    scratch_storage = scratch_tensor(scratch, state.scratch_specs(), owner="isoindex")
    req = caps.cache_requirements
    nvfp4_kv = caps.kv_format in _NVFP4_KV_FORMATS

    if main_k_cache.ndim != 4 or tuple(main_k_cache.shape[1:]) != req.main_k_page_shape:
        raise ValueError(
            "main_k_cache must have shape "
            f"[pages, {', '.join(map(str, req.main_k_page_shape))}]"
        )
    if not 0 < int(main_k_cache.shape[0]) <= int(caps.num_main_cache_pages):
        raise ValueError("main_k_cache page count exceeds planned capacity")
    _check_tensor(
        main_k_cache,
        name="main_k_cache",
        device=caps.device,
        dtype=caps.kv_dtype,
        unit_inner_stride=True,
    )
    _check_tensor(
        main_v_cache,
        name="main_v_cache",
        device=caps.device,
        shape=tuple(main_k_cache.shape),
        dtype=caps.kv_dtype,
        unit_inner_stride=True,
    )
    if not (
        _is_page_token_head_layout(main_k_cache)
        and _is_page_token_head_layout(main_v_cache)
    ):
        raise ValueError(
            "main_k_cache and main_v_cache must have non-overlapping rows"
        )
    if nvfp4_kv:
        if k_descale is not None or v_descale is not None:
            raise ValueError(
                f"{caps.kv_format} IsoIndex caches use main_k_scales/main_v_scales, "
                "not k_descale/v_descale"
            )
        if main_k_scales is None or main_v_scales is None:
            raise ValueError(
                f"{caps.kv_format} IsoIndex caches require main_k_scales and main_v_scales"
            )
        if not (
            _is_nvfp4_aligned_cache(main_k_cache)
            and _is_nvfp4_aligned_cache(main_v_cache)
        ):
            raise ValueError(
                "NVFP4 main_k_cache and main_v_cache must be 8-byte aligned"
            )
        assert req.main_k_scale_page_shape is not None
        expected_scale_shape = (
            int(main_k_cache.shape[0]),
            *req.main_k_scale_page_shape,
        )
        for scales, name in (
            (main_k_scales, "main_k_scales"),
            (main_v_scales, "main_v_scales"),
        ):
            _check_tensor(
                scales,
                name=name,
                device=caps.device,
                shape=expected_scale_shape,
                dtype=(torch.uint8, torch.float8_e4m3fn),
                unit_inner_stride=True,
            )
            if not _is_page_token_head_layout(scales):
                raise ValueError(f"{name} must have non-overlapping rows")
    else:
        if main_k_scales is not None or main_v_scales is not None:
            raise ValueError(
                "main_k_scales/main_v_scales are only valid for NVFP4 IsoIndex plans"
            )
        if caps.kv_dtype == torch.float8_e4m3fn and (
            k_descale is None or v_descale is None
        ):
            raise ValueError("FP8 IsoIndex main caches require k_descale and v_descale")
        for descale, name in ((k_descale, "k_descale"), (v_descale, "v_descale")):
            if descale is None:
                continue
            _check_tensor(
                descale,
                name=name,
                device=caps.device,
                dtype=torch.float32,
                contiguous=True,
            )
            if descale.numel() != 1:
                raise ValueError(f"{name} must contain exactly one per-layer scale")

    _check_tensor(
        main_block_table,
        name="main_block_table",
        device=caps.device,
        shape=(int(caps.max_batch), int(caps.main_table_width)),
        dtype=torch.int32,
        contiguous=True,
    )
    if isoindex_msb.ndim != 3 or tuple(isoindex_msb.shape[1:]) != req.isoindex_msb_page_shape:
        raise ValueError(
            f"isoindex_msb must have shape [pages, {PAGE_SIZE_GROUPS}, 32]"
        )
    num_comp_pages = int(isoindex_msb.shape[0])
    if not 0 < num_comp_pages <= int(caps.num_compressed_cache_pages):
        raise ValueError("isoindex_msb page count exceeds planned capacity")
    _check_tensor(
        isoindex_msb,
        name="isoindex_msb",
        device=caps.device,
        dtype=torch.uint8,
        contiguous=True,
    )
    _check_tensor(
        isoindex_lsb,
        name="isoindex_lsb",
        device=caps.device,
        shape=(num_comp_pages, *req.isoindex_lsb_page_shape),
        dtype=torch.uint8,
        contiguous=True,
    )
    if isoindex_msb.device.type != "meta":
        if isoindex_msb.data_ptr() % 4 != 0:
            raise ValueError("isoindex_msb data pointer must be 4-byte aligned")
        if isoindex_lsb.data_ptr() % 8 != 0:
            raise ValueError("isoindex_lsb data pointer must be 8-byte aligned")
    _check_tensor(
        isoindex_scale,
        name="isoindex_scale",
        device=caps.device,
        shape=(num_comp_pages, *req.isoindex_scale_page_shape),
        dtype=torch.float16,
        contiguous=True,
    )
    _check_tensor(
        compressed_block_table,
        name="compressed_block_table",
        device=caps.device,
        shape=(int(caps.max_batch), int(caps.compressed_table_width)),
        dtype=torch.int32,
        contiguous=True,
    )

    raw_shape = (int(caps.max_raw_state_slots), int(caps.raw_ring_capacity))
    _check_tensor(
        raw_k_ring,
        name="raw_k_ring",
        device=caps.device,
        shape=(*raw_shape, INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        contiguous=True,
    )
    _check_tensor(
        raw_logical_positions,
        name="raw_logical_positions",
        device=caps.device,
        shape=raw_shape,
        dtype=torch.int64,
        contiguous=True,
    )
    _check_tensor(
        raw_rope_positions,
        name="raw_rope_positions",
        device=caps.device,
        shape=(*raw_shape, int(caps.position_axes)),
        dtype=torch.int64,
        contiguous=True,
    )
    _check_tensor(
        raw_interval_start_positions,
        name="raw_interval_start_positions",
        device=caps.device,
        shape=(int(caps.max_raw_state_slots),),
        dtype=torch.int64,
        contiguous=True,
    )
    _check_tensor(
        raw_state_slot_ids,
        name="raw_state_slot_ids",
        device=caps.device,
        shape=(int(caps.max_batch),),
        dtype=(torch.int32, torch.int64),
    )
    if int(raw_state_slot_ids.stride(0)) <= 0:
        raise ValueError("raw_state_slot_ids must have a positive stride")
    for weight, name in (
        (index_q_norm_weight, "index_q_norm_weight"),
        (index_k_norm_weight, "index_k_norm_weight"),
    ):
        _check_tensor(
            weight,
            name=name,
            device=caps.device,
            shape=(INDEX_HEAD_DIM,),
            dtype=torch.float32,
            contiguous=True,
        )
    if (
        rope_cos.ndim != 2
        or int(rope_cos.shape[0]) <= 0
        or int(rope_cos.shape[1]) != INDEX_ROTARY_DIM // 2
    ):
        raise ValueError(
            f"rope_cos must have shape [positions, {INDEX_ROTARY_DIM // 2}]"
        )
    _check_tensor(
        rope_cos,
        name="rope_cos",
        device=caps.device,
        dtype=torch.float32,
        contiguous=True,
    )
    _check_tensor(
        rope_sin,
        name="rope_sin",
        device=caps.device,
        shape=tuple(rope_cos.shape),
        dtype=torch.float32,
        contiguous=True,
    )

    if not isinstance(gauge, IsoIndexGauge):
        raise TypeError("gauge must be an IsoIndexGauge")
    for field_name in GAUGE_FIELDS:
        _check_tensor(
            getattr(gauge, field_name),
            name=f"gauge.{field_name}",
            device=caps.device,
            shape=GAUGE_SHAPES[field_name],
            dtype=torch.float32,
            contiguous=True,
        )
    if not isinstance(tables, IsoIndexTables):
        raise TypeError("tables must be an IsoIndexTables")
    if int(tables.lsb_bits) != int(caps.lsb_bits):
        raise ValueError(
            f"IsoIndexTables.lsb_bits ({tables.lsb_bits}) != plan lsb_bits ({caps.lsb_bits})"
        )
    if tables.lut.device != caps.device:
        raise ValueError("IsoIndexTables must reside on the IsoIndex plan device")

    if output.ndim != 3 or not 0 < int(output.shape[0]) <= int(caps.max_q_rows):
        raise ValueError("output rows must be within the planned IsoIndex capacity")
    _check_tensor(
        output,
        name="output",
        device=caps.device,
        shape=(int(output.shape[0]), int(caps.q_heads), int(caps.head_dim)),
        dtype=caps.dtype,
        contiguous=True,
    )
    _check_tensor(
        selected_positions,
        name="selected_positions",
        device=caps.device,
        shape=(int(caps.max_q_rows), SELECTION_WIDTH),
        dtype=torch.int32,
        contiguous=True,
    )
    _require_mutation_alias_contract(
        mutable=(
            ("scratch", scratch_storage),
            ("isoindex_msb", isoindex_msb),
            ("isoindex_lsb", isoindex_lsb),
            ("isoindex_scale", isoindex_scale),
            ("raw_k_ring", raw_k_ring),
            ("raw_logical_positions", raw_logical_positions),
            ("raw_rope_positions", raw_rope_positions),
            ("raw_interval_start_positions", raw_interval_start_positions),
            ("output", output),
            ("selected_positions", selected_positions),
        ),
        read_only=tuple(
            (name, tensor)
            for name, tensor in (
                ("main_k_cache", main_k_cache),
                ("main_v_cache", main_v_cache),
                ("k_descale", k_descale),
                ("v_descale", v_descale),
                ("main_k_scales", main_k_scales),
                ("main_v_scales", main_v_scales),
                ("main_block_table", main_block_table),
                ("compressed_block_table", compressed_block_table),
                ("raw_state_slot_ids", raw_state_slot_ids),
                ("index_q_norm_weight", index_q_norm_weight),
                ("index_k_norm_weight", index_k_norm_weight),
                ("rope_cos", rope_cos),
                ("rope_sin", rope_sin),
                *_gauge_named_tensors(
                    gauge.mu_k_nope,
                    gauge.gq_rope,
                    gauge.gk_rope,
                    gauge.GQ_nope,
                    gauge.GK_nope,
                    gauge.rad128,
                ),
                ("tables.lut", tables.lut),
                ("tables.sub_thresh", tables.sub_thresh),
            )
            if tensor is not None
        ),
    )

    if selection_stream is not None:
        if not isinstance(selection_stream, torch.cuda.Stream):
            raise TypeError("selection_stream must be a CUDA stream")
        if selection_stream.device != caps.device:
            raise ValueError("selection_stream must match the IsoIndex plan device")
        if selection_done is None:
            with torch.cuda.device(caps.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "bind selection-stream resources before graph capture"
                    )
                selection_done = torch.cuda.Event()
                selection_done.record(selection_stream)
        elif not isinstance(selection_done, torch.cuda.Event):
            raise TypeError("selection_done must be a caller-established CUDA event")
        elif selection_done.device != caps.device:
            raise ValueError(
                "selection_done must be recorded on the IsoIndex plan device"
            )
    elif selection_done is not None:
        raise ValueError("selection_done requires selection_stream")

    topk_group_ids = _scratch_view(
        scratch_storage,
        offset_bytes=state._layout.topk_group_ids_offset,
        shape=(int(caps.max_q_rows), BUDGET_GROUPS),
        dtype=torch.int32,
    )
    return Binding(
        state=state,
        plan=plan,
        scratch=scratch_storage,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=main_block_table,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge=gauge,
        tables=tables,
        output=output,
        selected_positions=selected_positions,
        topk_group_ids=topk_group_ids,
        selection_stream=selection_stream,
        _selection_done=selection_done,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
    )


def bind(plan: Plan, **kwargs: object) -> Binding:
    """Bind caller-owned IsoIndex buffers to a ready prepared plan."""
    state = require_prepared(plan, "attention.isoindex")
    if not isinstance(state, _MaterializedPlan):
        raise TypeError("IsoIndex plan has an invalid materialized state")
    return _bind_materialized(state, plan=plan, **kwargs)


def _validate_sentinel_overrides(
    *,
    rows: int,
    max_batch: int,
    device: torch.device,
    require_raw_slots: bool,
    iso_request_ids: torch.Tensor | None,
    iso_query_positions: torch.Tensor | None,
    iso_sequence_lengths: torch.Tensor | None,
    iso_raw_state_slot_ids: torch.Tensor | None,
) -> None:
    core = (iso_request_ids, iso_query_positions, iso_sequence_lengths)
    if all(tensor is None for tensor in core):
        if iso_raw_state_slot_ids is not None:
            raise ValueError(
                "iso_raw_state_slot_ids requires iso_request_ids, iso_query_positions, "
                "and iso_sequence_lengths"
            )
        return
    if any(tensor is None for tensor in core) or (
        require_raw_slots and iso_raw_state_slot_ids is None
    ):
        expected = (
            "iso_request_ids, iso_query_positions, iso_sequence_lengths, and iso_raw_state_slot_ids"
            if require_raw_slots
            else "iso_request_ids, iso_query_positions, and iso_sequence_lengths"
        )
        raise ValueError(f"sentinel metadata overrides must provide all of {expected}")
    assert iso_request_ids is not None
    assert iso_query_positions is not None
    assert iso_sequence_lengths is not None
    specs: list[tuple[torch.Tensor, str, int, torch.dtype]] = [
        (iso_request_ids, "iso_request_ids", rows, torch.int64),
        (iso_query_positions, "iso_query_positions", rows, torch.int64),
        (iso_sequence_lengths, "iso_sequence_lengths", max_batch + 1, torch.int32),
    ]
    if iso_raw_state_slot_ids is not None:
        specs.append(
            (
                iso_raw_state_slot_ids,
                "iso_raw_state_slot_ids",
                max_batch + 1,
                torch.int64,
            )
        )
    for tensor, name, min_len, dtype in specs:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.ndim != 1 or int(tensor.shape[0]) < int(min_len):
            raise ValueError(
                f"{name} must be 1D with length at least {min_len}, got {tuple(tensor.shape)}"
            )
        _check_tensor(
            tensor,
            name=name,
            device=device,
            shape=(int(tensor.shape[0]),),
            dtype=dtype,
            contiguous=True,
        )


def _prepare_query_input(
    *,
    caps: Caps,
    layout: _ScratchLayout,
    programs: IsoIndexPrograms,
    index_query: torch.Tensor,
    request_ids: torch.Tensor,
    rope_positions: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    scratch: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Return ``[rows, 4, 128]`` BF16 query and whether CuTeDSL should apply norm+RoPE."""
    from ..qsa._kernels import launch_prepare_index_query

    rows = int(index_query.shape[0])
    if int(caps.position_axes) == 3:
        assert layout.staging_q_offset is not None
        q_in = _scratch_view(
            scratch,
            offset_bytes=layout.staging_q_offset,
            shape=(rows, INDEX_HEADS, INDEX_HEAD_DIM),
            dtype=torch.bfloat16,
        )
        launch_prepare_index_query(
            index_query=index_query,
            request_ids=request_ids,
            norm_weight=index_q_norm_weight,
            rope_positions=rope_positions,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            prepared_query=q_in,
            caps=caps,
            _prepared=programs.qsa_support,
        )
        return q_in, False
    return index_query, True


def _check_run_aliases(
    *,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    iso_request_ids: torch.Tensor | None,
    iso_query_positions: torch.Tensor | None,
    iso_sequence_lengths: torch.Tensor | None,
    iso_raw_state_slot_ids: torch.Tensor | None,
) -> None:
    # Bound read-only operands are validated against mutable buffers in bind();
    # runtime calls only need to check mutable pairs and dynamic read-only inputs.
    _require_mutation_alias_contract(
        mutable=(
            ("scratch", scratch),
            ("isoindex_msb", isoindex_msb),
            ("isoindex_lsb", isoindex_lsb),
            ("isoindex_scale", isoindex_scale),
            ("raw_k_ring", raw_k_ring),
            ("raw_logical_positions", raw_logical_positions),
            ("raw_rope_positions", raw_rope_positions),
            ("raw_interval_start_positions", raw_interval_start_positions),
            ("output", output),
            ("selected_positions", selected_positions),
        ),
        read_only=tuple(
            (name, tensor)
            for name, tensor in (
                ("query", query),
                ("index_query", index_query),
                ("raw_index_key", raw_index_key),
                ("request_ids", request_ids),
                ("query_positions", query_positions),
                ("rope_positions", rope_positions),
                ("sequence_lengths", sequence_lengths),
                ("query_start_loc", query_start_loc),
                ("num_accepted_tokens", num_accepted_tokens),
                ("is_prefilling", is_prefilling),
                ("iso_request_ids", iso_request_ids),
                ("iso_query_positions", iso_query_positions),
                ("iso_sequence_lengths", iso_sequence_lengths),
                ("iso_raw_state_slot_ids", iso_raw_state_slot_ids),
            )
            if tensor is not None
        ),
    )


def _check_select_groups_aliases(
    *,
    scratch: torch.Tensor,
    index_query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    iso_request_ids: torch.Tensor | None,
    iso_query_positions: torch.Tensor | None,
    iso_sequence_lengths: torch.Tensor | None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    out_group_ids: torch.Tensor | None = None,
    isoindex_msb: torch.Tensor | None = None,
    isoindex_lsb: torch.Tensor | None = None,
    isoindex_scale: torch.Tensor | None = None,
    compressed_block_table: torch.Tensor | None = None,
    index_q_norm_weight: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    gauge_mu_k_nope: torch.Tensor | None = None,
    gauge_gq_rope: torch.Tensor | None = None,
    gauge_gk_rope: torch.Tensor | None = None,
    gauge_GQ_nope: torch.Tensor | None = None,
    gauge_GK_nope: torch.Tensor | None = None,
    gauge_rad128: torch.Tensor | None = None,
    tables_lut: torch.Tensor | None = None,
    tables_sub_thresh: torch.Tensor | None = None,
) -> None:
    mutable = [("scratch", scratch)]
    if packed_out is not None:
        mutable.append(("packed_out", packed_out))
    if out_group_ids is not None:
        mutable.append(("out_group_ids", out_group_ids))
    read_only = [
        (name, tensor)
        for name, tensor in (
            ("index_query", index_query),
            ("request_ids", request_ids),
            ("query_positions", query_positions),
            ("rope_positions", rope_positions),
            ("sequence_lengths", sequence_lengths),
            ("iso_request_ids", iso_request_ids),
            ("iso_query_positions", iso_query_positions),
            ("iso_sequence_lengths", iso_sequence_lengths),
            ("shard_rank", shard_rank),
        )
        if tensor is not None
    ]
    if packed_out is not None or out_group_ids is not None:
        read_only.extend(
            (name, tensor)
            for name, tensor in (
                ("isoindex_msb", isoindex_msb),
                ("isoindex_lsb", isoindex_lsb),
                ("isoindex_scale", isoindex_scale),
                ("compressed_block_table", compressed_block_table),
                ("index_q_norm_weight", index_q_norm_weight),
                ("rope_cos", rope_cos),
                ("rope_sin", rope_sin),
                ("gauge.mu_k_nope", gauge_mu_k_nope),
                ("gauge.gq_rope", gauge_gq_rope),
                ("gauge.gk_rope", gauge_gk_rope),
                ("gauge.GQ_nope", gauge_GQ_nope),
                ("gauge.GK_nope", gauge_GK_nope),
                ("gauge.rad128", gauge_rad128),
                ("tables.lut", tables_lut),
                ("tables.sub_thresh", tables_sub_thresh),
            )
            if tensor is not None
        )
    _require_mutation_alias_contract(
        mutable=tuple(mutable),
        read_only=tuple(read_only),
    )


def _check_commit_select_groups_aliases(
    *,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    commit_compressed_block_table: torch.Tensor,
    commit_query_positions: torch.Tensor,
    commit_sequence_lengths: torch.Tensor,
    is_prefilling: torch.Tensor,
    iso_request_ids: torch.Tensor | None,
    iso_query_positions: torch.Tensor | None,
    iso_sequence_lengths: torch.Tensor | None,
    commit_iso_request_ids: torch.Tensor | None,
    commit_iso_query_positions: torch.Tensor | None,
    commit_iso_sequence_lengths: torch.Tensor | None,
    commit_iso_raw_state_slot_ids: torch.Tensor | None,
    query_start_loc: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    compressed_block_table: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    index_q_norm_weight: torch.Tensor | None = None,
    index_k_norm_weight: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    gauge_mu_k_nope: torch.Tensor | None = None,
    gauge_gq_rope: torch.Tensor | None = None,
    gauge_gk_rope: torch.Tensor | None = None,
    gauge_GQ_nope: torch.Tensor | None = None,
    gauge_GK_nope: torch.Tensor | None = None,
    gauge_rad128: torch.Tensor | None = None,
    tables_lut: torch.Tensor | None = None,
    tables_sub_thresh: torch.Tensor | None = None,
) -> None:
    mutable = [
        ("scratch", scratch),
        ("isoindex_msb", isoindex_msb),
        ("isoindex_lsb", isoindex_lsb),
        ("isoindex_scale", isoindex_scale),
        ("raw_k_ring", raw_k_ring),
        ("raw_logical_positions", raw_logical_positions),
        ("raw_rope_positions", raw_rope_positions),
        ("raw_interval_start_positions", raw_interval_start_positions),
    ]
    if packed_out is not None:
        mutable.append(("packed_out", packed_out))
    read_only = [
        (name, tensor)
        for name, tensor in (
            ("index_query", index_query),
            ("raw_index_key", raw_index_key),
            ("request_ids", request_ids),
            ("query_positions", query_positions),
            ("rope_positions", rope_positions),
            ("sequence_lengths", sequence_lengths),
            ("commit_compressed_block_table", commit_compressed_block_table),
            ("commit_query_positions", commit_query_positions),
            ("commit_sequence_lengths", commit_sequence_lengths),
            ("is_prefilling", is_prefilling),
            ("iso_request_ids", iso_request_ids),
            ("iso_query_positions", iso_query_positions),
            ("iso_sequence_lengths", iso_sequence_lengths),
            ("commit_iso_request_ids", commit_iso_request_ids),
            ("commit_iso_query_positions", commit_iso_query_positions),
            ("commit_iso_sequence_lengths", commit_iso_sequence_lengths),
            ("commit_iso_raw_state_slot_ids", commit_iso_raw_state_slot_ids),
            ("query_start_loc", query_start_loc),
            ("shard_rank", shard_rank),
        )
        if tensor is not None
    ]
    if packed_out is not None:
        read_only.extend(
            (name, tensor)
            for name, tensor in (
                ("compressed_block_table", compressed_block_table),
                ("raw_state_slot_ids", raw_state_slot_ids),
                ("index_q_norm_weight", index_q_norm_weight),
                ("index_k_norm_weight", index_k_norm_weight),
                ("rope_cos", rope_cos),
                ("rope_sin", rope_sin),
                ("gauge.mu_k_nope", gauge_mu_k_nope),
                ("gauge.gq_rope", gauge_gq_rope),
                ("gauge.gk_rope", gauge_gk_rope),
                ("gauge.GQ_nope", gauge_GQ_nope),
                ("gauge.GK_nope", gauge_GK_nope),
                ("gauge.rad128", gauge_rad128),
                ("tables.lut", tables_lut),
                ("tables.sub_thresh", tables_sub_thresh),
            )
            if tensor is not None
        )
    _require_mutation_alias_contract(
        mutable=tuple(mutable),
        read_only=tuple(read_only),
    )


def _check_attention_aliases(
    *,
    scratch: torch.Tensor,
    output: torch.Tensor,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
) -> None:
    _require_mutation_alias_contract(
        mutable=(("scratch", scratch), ("output", output)),
        read_only=(
            ("query", query),
            ("request_ids", request_ids),
            ("query_positions", query_positions),
        ),
    )


def _resolve_sentinel_metadata(
    *,
    rows: int,
    max_batch: int,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    raw_state_slot_ids: torch.Tensor | None,
    iso_request_ids: torch.Tensor | None,
    iso_query_positions: torch.Tensor | None,
    iso_sequence_lengths: torch.Tensor | None,
    iso_raw_state_slot_ids: torch.Tensor | None,
    scratch: torch.Tensor,
    layout: _ScratchLayout,
    support: Mapping[str, object] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        iso_request_ids is not None
        and iso_query_positions is not None
        and iso_sequence_lengths is not None
        and (raw_state_slot_ids is None or iso_raw_state_slot_ids is not None)
    ):
        safe_raw = (
            iso_raw_state_slot_ids
            if iso_raw_state_slot_ids is not None
            else _scratch_view(
                scratch,
                offset_bytes=layout.safe_raw_slots_offset,
                shape=(max_batch + 1,),
                dtype=torch.int64,
            )
        )
        return iso_request_ids[:rows], iso_query_positions[:rows], iso_sequence_lengths, safe_raw

    from ._bridge import launch_sanitize_metadata

    safe_req = _scratch_view(
        scratch,
        offset_bytes=layout.safe_req_offset,
        shape=(rows,),
        dtype=torch.int64,
    )
    safe_pos = _scratch_view(
        scratch,
        offset_bytes=layout.safe_pos_offset,
        shape=(rows,),
        dtype=torch.int64,
    )
    safe_seq = _scratch_view(
        scratch,
        offset_bytes=layout.safe_seq_offset,
        shape=(max_batch + 1,),
        dtype=torch.int32,
    )
    safe_raw = _scratch_view(
        scratch,
        offset_bytes=layout.safe_raw_slots_offset,
        shape=(max_batch + 1,),
        dtype=torch.int64,
    )
    launch_sanitize_metadata(
        request_ids=request_ids,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        raw_state_slot_ids=raw_state_slot_ids,
        safe_request_ids=safe_req,
        safe_query_positions=safe_pos,
        safe_sequence_lengths=safe_seq,
        safe_raw_state_slot_ids=safe_raw,
        max_batch=max_batch,
        support=support,
    )
    return safe_req, safe_pos, safe_seq, safe_raw


def _launch_stage2_attention(
    *,
    state: _MaterializedPlan,
    programs: IsoIndexPrograms,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    selected_positions: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
) -> None:
    from ..qsa._sparse_gqa import launch_sparse_paged_gqa

    caps = state.caps
    layout = state._layout
    rows, q_heads, head_dim = map(int, query.shape)
    partial_output_storage = _scratch_view(
        scratch,
        offset_bytes=layout.partial_output_offset,
        shape=(layout.max_split_row_product, q_heads, head_dim),
        dtype=torch.float32,
    )
    partial_lse_storage = _scratch_view(
        scratch,
        offset_bytes=layout.partial_lse_offset,
        shape=(layout.max_split_row_product, q_heads),
        dtype=torch.float32,
    )
    work_rows = int(layout.workspace_q_rows)
    if caps.attention_splits:
        work_rows = min(work_rows, split_row_limit(caps.kv_heads))
    with torch.cuda.device(caps.device):
        for start in range(0, rows, work_rows):
            count = min(work_rows, rows - start)
            row_slice = slice(start, start + count)
            block_n, splits = _target_splits(
                caps, count, split_cta_cap=int(state.config.sparse_gqa_split_cta_cap)
            )
            split_output = None
            split_lse = None
            if caps.attention_splits or splits > 1:
                split_output = partial_output_storage[: count * splits].view(
                    count, splits, q_heads, head_dim
                )
                split_lse = partial_lse_storage[: count * splits].view(
                    count, splits, q_heads
                )
            launch_sparse_paged_gqa(
                query=query[row_slice],
                key_cache=main_k_cache,
                value_cache=main_v_cache,
                k_descale=k_descale,
                v_descale=v_descale,
                block_table=main_block_table,
                request_ids=request_ids[row_slice],
                selected_positions=selected_positions[row_slice],
                query_positions=query_positions[row_slice],
                output=output[row_slice],
                output_lse=None,
                partial_output=split_output,
                partial_lse=split_lse,
                softmax_scale=1.0 / math.sqrt(head_dim),
                block_n=block_n,
                splits=splits,
                direct_kv_warps=int(state.config.sparse_gqa_direct_kv_warps),
                _prepared=programs.sparse,
                key_scales=main_k_scales,
                value_scales=main_v_scales,
            )


def _launch_stage1_selector(
    *,
    caps: Caps,
    programs: IsoIndexPrograms,
    pool,
    ws,
    gauge: IsoIndexGauge,
    q_in: torch.Tensor,
    compressed_block_table: torch.Tensor,
    safe_pos: torch.Tensor,
    safe_seq: torch.Tensor,
    safe_req: torch.Tensor,
    rope_positions: torch.Tensor,
    apply_norm_rope: bool,
    index_q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    selected_positions_out: torch.Tensor | None,
    topk_group_ids_out: torch.Tensor,
    topk_group_scores_out: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
) -> None:
    from . import _cutedsl

    rows = int(q_in.shape[0])
    common = dict(
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=q_in,
        comp_block_table=compressed_block_table,
        query_positions=safe_pos,
        sequence_lengths=safe_seq,
        request_ids=safe_req,
        rope_positions=rope_positions if apply_norm_rope else None,
        z_param=float(caps.z_param),
        apply_norm_rope=apply_norm_rope,
        q_norm_w=index_q_norm_weight if apply_norm_rope else None,
        rope_cos=rope_cos if apply_norm_rope else None,
        rope_sin=rope_sin if apply_norm_rope else None,
        rms_eps=float(caps.rms_norm_eps),
        out_group_ids_out=topk_group_ids_out,
        out_group_scores_out=topk_group_scores_out,
        return_scores=bool(return_scores),
        packed_out=packed_out,
        shard_rank=shard_rank,
        shard_page_groups=int(shard_page_groups),
        shard_world_size=int(shard_world_size),
        page_shard_world=int(caps.page_shard_world),
        programs=programs.cutedsl,
    )
    if _use_quad_selector(caps, rows):
        _cutedsl.select_positions_prefill_cutedsl(
            **common,
            selected_positions_out=selected_positions_out,
        )
    else:
        _cutedsl.select_positions_cutedsl(**common)


def _isoindex_run_impl(
    *,
    state: _MaterializedPlan,
    programs: IsoIndexPrograms,
    query: torch.Tensor | None,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    cache_only: bool = False,
    selection_only: bool = False,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> None:
    del num_accepted_tokens
    from . import _cutedsl
    from ..qsa._kernels import launch_commit_raw_ring
    from ._bridge import launch_extract_completed_groups

    caps = state.caps
    layout = state._layout
    rows = int(index_query.shape[0])
    gauge = IsoIndexGauge.from_validated(
        mu_k_nope=gauge_mu_k_nope,
        gq_rope=gauge_gq_rope,
        gk_rope=gauge_gk_rope,
        GQ_nope=gauge_GQ_nope,
        GK_nope=gauge_GK_nope,
        rad128=gauge_rad128,
    )
    pool = _make_pool_facade(isoindex_msb, isoindex_lsb, isoindex_scale, caps.lsb_bits)
    topk_group_ids = _scratch_view(
        scratch,
        offset_bytes=layout.topk_group_ids_offset,
        shape=(int(caps.max_q_rows), BUDGET_GROUPS),
        dtype=torch.int32,
    )
    ws = _make_ws_facade(
        scratch,
        layout,
        max_groups=caps.max_groups,
        lsb_bits=caps.lsb_bits,
        selected_positions=selected_positions,
        out_group_ids=topk_group_ids[:rows],
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
    )

    hero_fused_decode = _is_hero_fused_decode(
        caps, rows, cache_only=cache_only
    )
    fused_multi_verify = _is_fused_multi_verify(
        caps, rows, layout, cache_only=cache_only
    )
    prep_shard_rank: torch.Tensor | None = None
    if not cache_only and int(caps.page_shard_world) > 1:
        assert layout.prep_shard_rank_offset is not None
        prep_shard_rank = _scratch_view(
            scratch,
            offset_bytes=layout.prep_shard_rank_offset,
            shape=(1,),
            dtype=torch.int64,
        )
        prep_shard_rank.zero_()

    with torch.cuda.device(caps.device):
        if hero_fused_decode or fused_multi_verify:
            safe_req, safe_pos, safe_seq, safe_raw = _resolve_sentinel_metadata(
                rows=rows,
                max_batch=caps.max_batch,
                request_ids=request_ids,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                raw_state_slot_ids=raw_state_slot_ids,
                iso_request_ids=iso_request_ids,
                iso_query_positions=iso_query_positions,
                iso_sequence_lengths=iso_sequence_lengths,
                iso_raw_state_slot_ids=iso_raw_state_slot_ids,
                scratch=scratch,
                layout=layout,
                support=programs.support,
            )
            fused_kwargs = dict(
                pool=pool,
                ws=ws,
                gauge=gauge,
                index_query=index_query,
                comp_block_table=compressed_block_table,
                query_positions=safe_pos,
                sequence_lengths=safe_seq,
                request_ids=safe_req,
                rope_positions=rope_positions,
                raw_index_key=raw_index_key,
                raw_state_slot_ids=safe_raw,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                raw_interval_start_positions=raw_interval_start_positions,
                is_prefilling=is_prefilling,
                k_norm_w=index_k_norm_weight,
                query_start_loc=query_start_loc if fused_multi_verify else None,
                max_batch=int(caps.max_batch) if fused_multi_verify else None,
                z_param=float(caps.z_param),
                apply_norm_rope=True,
                q_norm_w=index_q_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                rms_eps=float(caps.rms_norm_eps),
                shard_rank=prep_shard_rank,
                page_shard_world=int(caps.page_shard_world),
                programs=programs.cutedsl,
            )
            if fused_multi_verify and _use_quad_selector(caps, rows):
                _cutedsl.select_positions_prefill_cutedsl(
                    **fused_kwargs,
                    selected_positions_out=selected_positions[:rows],
                )
            else:
                _cutedsl.select_positions_cutedsl(**fused_kwargs)
        else:
            # Multi-token (prefill/verify/mixed), cache_only, or 3-axis MRoPE path.
            pack_k = _scratch_view(
                scratch,
                offset_bytes=layout.pack_k_offset,
                shape=(layout.max_pack_groups, INDEX_HEAD_DIM),
                dtype=torch.bfloat16,
            )
            pack_slots = _scratch_view(
                scratch,
                offset_bytes=layout.pack_slots_offset,
                shape=(layout.max_pack_groups,),
                dtype=torch.int32,
            )
            n_slots = launch_extract_completed_groups(
                raw_index_key=raw_index_key,
                query_positions=query_positions,
                rope_positions=rope_positions,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                raw_state_slot_ids=raw_state_slot_ids,
                raw_k_ring=raw_k_ring,
                raw_rope_positions=raw_rope_positions,
                key_norm_weight=index_k_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                compressed_block_table=compressed_block_table,
                out_k=pack_k,
                out_slot_mapping=pack_slots,
                max_batch=caps.max_batch,
                ring_capacity=caps.raw_ring_capacity,
                position_axes=caps.position_axes,
                mrope_sections=caps.mrope_sections,
                mrope_interleaved=caps.mrope_interleaved,
                rms_norm_eps=caps.rms_norm_eps,
                collapse_by_4=_use_collapse_by_4(caps),
                support=programs.support,
            )
            _cutedsl.pack_groups_cutedsl(
                pool=pool,
                ws=ws,
                gauge=gauge,
                k_in=pack_k[:n_slots],
                slot_mapping=pack_slots[:n_slots],
                programs=programs.cutedsl,
            )
            launch_commit_raw_ring(
                raw_index_key=raw_index_key,
                query_positions=query_positions,
                rope_positions=rope_positions,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                sequence_lengths=sequence_lengths,
                is_prefilling=is_prefilling,
                raw_state_slot_ids=raw_state_slot_ids,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                raw_interval_start_positions=raw_interval_start_positions,
                caps=caps,
                _prepared=programs.qsa_support,
            )
            if cache_only:
                return

            safe_req, safe_pos, safe_seq, _ = _resolve_sentinel_metadata(
                rows=rows,
                max_batch=caps.max_batch,
                request_ids=request_ids,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                raw_state_slot_ids=None,
                iso_request_ids=iso_request_ids,
                iso_query_positions=iso_query_positions,
                iso_sequence_lengths=iso_sequence_lengths,
                iso_raw_state_slot_ids=None,
                scratch=scratch,
                layout=layout,
                support=programs.support,
            )
            q_in, apply_norm_rope = _prepare_query_input(
                caps=caps,
                layout=layout,
                programs=programs,
                index_query=index_query,
                request_ids=request_ids,
                rope_positions=rope_positions,
                index_q_norm_weight=index_q_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                scratch=scratch,
            )
            _launch_stage1_selector(
                caps=caps,
                programs=programs,
                pool=pool,
                ws=ws,
                gauge=gauge,
                q_in=q_in,
                compressed_block_table=compressed_block_table,
                safe_pos=safe_pos,
                safe_seq=safe_seq,
                safe_req=safe_req,
                rope_positions=rope_positions,
                apply_norm_rope=apply_norm_rope,
                index_q_norm_weight=index_q_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                selected_positions_out=selected_positions[:rows],
                topk_group_ids_out=topk_group_ids[:rows],
                shard_rank=prep_shard_rank,
            )

    if selection_only or query is None:
        return

    _launch_stage2_attention(
        state=state,
        programs=programs,
        query=query,
        request_ids=request_ids,
        query_positions=query_positions,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=main_block_table,
        selected_positions=selected_positions,
        scratch=scratch,
        output=output,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
    )


_ISOINDEX_MUTATED_ARGUMENTS = (
    "scratch",
    "isoindex_msb",
    "isoindex_lsb",
    "isoindex_scale",
    "raw_k_ring",
    "raw_logical_positions",
    "raw_rope_positions",
    "raw_interval_start_positions",
    "output",
    "selected_positions",
)


def _validated_isoindex_run(
    *,
    state: _MaterializedPlan,
    programs: IsoIndexPrograms,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    selection_only: bool,
    cache_only: bool = False,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> None:
    rows = int(index_query.shape[0])
    _validate_sentinel_overrides(
        rows=rows,
        max_batch=state.caps.max_batch,
        device=state.caps.device,
        require_raw_slots=(
            _is_hero_fused_decode(state.caps, rows, cache_only=cache_only)
            or _is_fused_multi_verify(
                state.caps, rows, state._layout, cache_only=cache_only
            )
        ),
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=iso_raw_state_slot_ids,
    )
    _require_runtime_abi(
        state.abi,
        state.caps,
        request_ids=request_ids,
        rope_positions=rope_positions,
        index_query=index_query,
        raw_index_key=raw_index_key,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        main_block_table=main_block_table,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
    )
    _check_run_aliases(
        scratch=scratch,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        output=output,
        selected_positions=selected_positions,
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        is_prefilling=is_prefilling,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=iso_raw_state_slot_ids,
    )
    _isoindex_run_impl(
        state=state,
        programs=programs,
        query=None if selection_only else query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        is_prefilling=is_prefilling,
        scratch=scratch,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=main_block_table,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge_mu_k_nope=gauge_mu_k_nope,
        gauge_gq_rope=gauge_gq_rope,
        gauge_gk_rope=gauge_gk_rope,
        gauge_GQ_nope=gauge_GQ_nope,
        gauge_GK_nope=gauge_GK_nope,
        gauge_rad128=gauge_rad128,
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
        output=output,
        selected_positions=selected_positions,
        cache_only=cache_only,
        selection_only=selection_only,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=iso_raw_state_slot_ids,
    )


@torch.library.custom_op(
    "b12x::isoindex_run",
    mutates_args=_ISOINDEX_MUTATED_ARGUMENTS,
)
def _isoindex_run_op(
    plan_handle: int,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    selection_only: bool,
    cache_only: bool = False,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "attention.isoindex", query.device
    )
    if not isinstance(state, _MaterializedPlan) or not isinstance(
        state.programs, IsoIndexPrograms
    ):
        raise RuntimeError("IsoIndex custom op requires a retained native plan")
    _validated_isoindex_run(
        state=state,
        programs=state.programs,
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        is_prefilling=is_prefilling,
        scratch=scratch,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=main_block_table,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge_mu_k_nope=gauge_mu_k_nope,
        gauge_gq_rope=gauge_gq_rope,
        gauge_gk_rope=gauge_gk_rope,
        gauge_GQ_nope=gauge_GQ_nope,
        gauge_GK_nope=gauge_GK_nope,
        gauge_rad128=gauge_rad128,
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
        output=output,
        selected_positions=selected_positions,
        selection_only=selection_only,
        cache_only=cache_only,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=iso_raw_state_slot_ids,
    )


@_isoindex_run_op.register_fake
def _isoindex_run_fake(
    plan_handle: int,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    output: torch.Tensor,
    selected_positions: torch.Tensor,
    selection_only: bool,
    cache_only: bool = False,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::isoindex_select_groups",
    mutates_args=("scratch", "packed_out", "out_group_ids"),
)
def _isoindex_select_groups_op(
    plan_handle: int,
    index_query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    out_group_ids: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "attention.isoindex", index_query.device
    )
    if not isinstance(state, _MaterializedPlan) or not isinstance(
        state.programs, IsoIndexPrograms
    ):
        raise RuntimeError("IsoIndex select_groups requires a retained native plan")
    caps = state.caps
    layout = state._layout
    rows = int(index_query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    _validate_sentinel_overrides(
        rows=rows,
        max_batch=caps.max_batch,
        device=caps.device,
        require_raw_slots=False,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=None,
    )
    _require_selection_abi(
        state.abi,
        request_ids=request_ids,
        rope_positions=rope_positions,
        index_query=index_query,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        index_q_norm_weight=index_q_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
    )
    _check_select_groups_aliases(
        scratch=scratch,
        index_query=index_query,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        packed_out=packed_out,
        shard_rank=shard_rank,
        out_group_ids=out_group_ids,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        index_q_norm_weight=index_q_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge_mu_k_nope=gauge_mu_k_nope,
        gauge_gq_rope=gauge_gq_rope,
        gauge_gk_rope=gauge_gk_rope,
        gauge_GQ_nope=gauge_GQ_nope,
        gauge_GK_nope=gauge_GK_nope,
        gauge_rad128=gauge_rad128,
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
    )

    gauge = IsoIndexGauge.from_validated(
        mu_k_nope=gauge_mu_k_nope,
        gq_rope=gauge_gq_rope,
        gk_rope=gauge_gk_rope,
        GQ_nope=gauge_GQ_nope,
        GK_nope=gauge_GK_nope,
        rad128=gauge_rad128,
    )
    pool = _make_pool_facade(isoindex_msb, isoindex_lsb, isoindex_scale, caps.lsb_bits)
    topk_group_ids = (
        out_group_ids
        if out_group_ids is not None
        else _scratch_view(
            scratch,
            offset_bytes=layout.topk_group_ids_offset,
            shape=(int(caps.max_q_rows), BUDGET_GROUPS),
            dtype=torch.int32,
        )
    )
    topk_group_scores = (
        _scratch_view(
            scratch,
            offset_bytes=layout.topk_group_scores_offset,
            shape=(int(caps.max_q_rows), BUDGET_GROUPS),
            dtype=torch.float32,
        )
        if return_scores
        else None
    )
    ws = _make_ws_facade(
        scratch,
        layout,
        max_groups=caps.max_groups,
        lsb_bits=caps.lsb_bits,
        selected_positions=None,
        out_group_ids=topk_group_ids[:rows],
        out_group_scores=topk_group_scores[:rows] if topk_group_scores is not None else None,
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
    )

    with torch.cuda.device(caps.device):
        safe_req, safe_pos, safe_seq, _ = _resolve_sentinel_metadata(
            rows=rows,
            max_batch=caps.max_batch,
            request_ids=request_ids,
            query_positions=query_positions,
            sequence_lengths=sequence_lengths,
            raw_state_slot_ids=None,
            iso_request_ids=iso_request_ids,
            iso_query_positions=iso_query_positions,
            iso_sequence_lengths=iso_sequence_lengths,
            iso_raw_state_slot_ids=None,
            scratch=scratch,
            layout=layout,
            support=state.programs.support,
        )
        q_in, apply_norm_rope = _prepare_query_input(
            caps=caps,
            layout=layout,
            programs=state.programs,
            index_query=index_query,
            request_ids=request_ids,
            rope_positions=rope_positions,
            index_q_norm_weight=index_q_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            scratch=scratch,
        )
        _launch_stage1_selector(
            caps=caps,
            programs=state.programs,
            pool=pool,
            ws=ws,
            gauge=gauge,
            q_in=q_in,
            compressed_block_table=compressed_block_table,
            safe_pos=safe_pos,
            safe_seq=safe_seq,
            safe_req=safe_req,
            rope_positions=rope_positions,
            apply_norm_rope=apply_norm_rope,
            index_q_norm_weight=index_q_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            selected_positions_out=None,
            topk_group_ids_out=topk_group_ids[:rows],
            topk_group_scores_out=(
                topk_group_scores[:rows] if topk_group_scores is not None else None
            ),
            return_scores=bool(return_scores),
            packed_out=packed_out,
            shard_rank=shard_rank,
            shard_page_groups=int(shard_page_groups),
            shard_world_size=int(shard_world_size),
        )


@_isoindex_select_groups_op.register_fake
def _isoindex_select_groups_fake(
    plan_handle: int,
    index_query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    out_group_ids: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::isoindex_commit_and_select_groups",
    mutates_args=(
        "scratch",
        "isoindex_msb",
        "isoindex_lsb",
        "isoindex_scale",
        "raw_k_ring",
        "raw_logical_positions",
        "raw_rope_positions",
        "raw_interval_start_positions",
        "packed_out",
    ),
)
def _isoindex_commit_and_select_groups_op(
    plan_handle: int,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    commit_compressed_block_table: torch.Tensor,
    commit_query_positions: torch.Tensor,
    commit_sequence_lengths: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_request_ids: torch.Tensor | None = None,
    commit_iso_query_positions: torch.Tensor | None = None,
    commit_iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_raw_state_slot_ids: torch.Tensor | None = None,
    return_scores: bool = False,
    query_start_loc: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
) -> None:
    from . import _cutedsl

    state = require_prepared(
        plan_from_handle(plan_handle), "attention.isoindex", index_query.device
    )
    if not isinstance(state, _MaterializedPlan) or not isinstance(
        state.programs, IsoIndexPrograms
    ):
        raise RuntimeError(
            "IsoIndex commit_and_select_groups requires a retained native plan"
        )
    caps = state.caps
    layout = state._layout
    rows = int(index_query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    is_hero_single = _is_hero_fused_decode(caps, rows, cache_only=False)
    is_multi_verify = _is_fused_multi_verify(caps, rows, layout, cache_only=False)
    if not is_hero_single and not (is_multi_verify and query_start_loc is not None):
        raise ValueError(
            "commit_and_select_groups requires position_axes=1 and decode-sized rows "
            "(single_token_per_request=True, or multi-token verify with query_start_loc)"
        )
    _validate_sentinel_overrides(
        rows=rows,
        max_batch=caps.max_batch,
        device=caps.device,
        require_raw_slots=False,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=None,
    )
    _validate_sentinel_overrides(
        rows=rows,
        max_batch=caps.max_batch,
        device=caps.device,
        require_raw_slots=True,
        iso_request_ids=commit_iso_request_ids,
        iso_query_positions=commit_iso_query_positions,
        iso_sequence_lengths=commit_iso_sequence_lengths,
        iso_raw_state_slot_ids=commit_iso_raw_state_slot_ids,
    )
    _require_commit_selection_abi(
        state.abi,
        request_ids=request_ids,
        rope_positions=rope_positions,
        index_query=index_query,
        raw_index_key=raw_index_key,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
    )
    _check_commit_select_groups_aliases(
        scratch=scratch,
        isoindex_msb=isoindex_msb,
        isoindex_lsb=isoindex_lsb,
        isoindex_scale=isoindex_scale,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        commit_compressed_block_table=commit_compressed_block_table,
        commit_query_positions=commit_query_positions,
        commit_sequence_lengths=commit_sequence_lengths,
        is_prefilling=is_prefilling,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        commit_iso_request_ids=commit_iso_request_ids,
        commit_iso_query_positions=commit_iso_query_positions,
        commit_iso_sequence_lengths=commit_iso_sequence_lengths,
        commit_iso_raw_state_slot_ids=commit_iso_raw_state_slot_ids,
        query_start_loc=query_start_loc,
        packed_out=packed_out,
        shard_rank=shard_rank,
        compressed_block_table=compressed_block_table,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        gauge_mu_k_nope=gauge_mu_k_nope,
        gauge_gq_rope=gauge_gq_rope,
        gauge_gk_rope=gauge_gk_rope,
        gauge_GQ_nope=gauge_GQ_nope,
        gauge_GK_nope=gauge_GK_nope,
        gauge_rad128=gauge_rad128,
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
    )

    gauge = IsoIndexGauge.from_validated(
        mu_k_nope=gauge_mu_k_nope,
        gq_rope=gauge_gq_rope,
        gk_rope=gauge_gk_rope,
        GQ_nope=gauge_GQ_nope,
        GK_nope=gauge_GK_nope,
        rad128=gauge_rad128,
    )
    pool = _make_pool_facade(isoindex_msb, isoindex_lsb, isoindex_scale, caps.lsb_bits)
    topk_group_ids = _scratch_view(
        scratch,
        offset_bytes=layout.topk_group_ids_offset,
        shape=(int(caps.max_q_rows), BUDGET_GROUPS),
        dtype=torch.int32,
    )
    topk_group_scores = (
        _scratch_view(
            scratch,
            offset_bytes=layout.topk_group_scores_offset,
            shape=(int(caps.max_q_rows), BUDGET_GROUPS),
            dtype=torch.float32,
        )
        if return_scores
        else None
    )
    ws = _make_ws_facade(
        scratch,
        layout,
        max_groups=caps.max_groups,
        lsb_bits=caps.lsb_bits,
        selected_positions=None,
        out_group_ids=topk_group_ids[:rows],
        out_group_scores=(
            topk_group_scores[:rows] if topk_group_scores is not None else None
        ),
        tables_lut=tables_lut,
        tables_sub_thresh=tables_sub_thresh,
    )

    with torch.cuda.device(caps.device):
        same_commit_meta = (
            commit_query_positions.data_ptr() == query_positions.data_ptr()
            and commit_sequence_lengths.data_ptr() == sequence_lengths.data_ptr()
        )
        if (
            iso_request_ids is None
            and commit_iso_request_ids is None
            and not same_commit_meta
        ):
            raise ValueError(
                "commit_and_select_groups requires sentinel overrides when "
                "commit and local selection metadata differ"
            )
        if same_commit_meta and iso_request_ids is None and commit_iso_request_ids is None:
            safe_req, safe_pos, safe_seq, commit_safe_raw = _resolve_sentinel_metadata(
                rows=rows,
                max_batch=caps.max_batch,
                request_ids=request_ids,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                raw_state_slot_ids=raw_state_slot_ids,
                iso_request_ids=None,
                iso_query_positions=None,
                iso_sequence_lengths=None,
                iso_raw_state_slot_ids=None,
                scratch=scratch,
                layout=layout,
                support=state.programs.support,
            )
            commit_safe_req, commit_safe_pos, commit_safe_seq = (
                safe_req,
                safe_pos,
                safe_seq,
            )
        else:
            safe_req, safe_pos, safe_seq, _ = _resolve_sentinel_metadata(
                rows=rows,
                max_batch=caps.max_batch,
                request_ids=request_ids,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                raw_state_slot_ids=None,
                iso_request_ids=iso_request_ids,
                iso_query_positions=iso_query_positions,
                iso_sequence_lengths=iso_sequence_lengths,
                iso_raw_state_slot_ids=None,
                scratch=scratch,
                layout=layout,
                support=state.programs.support,
            )
            commit_safe_req, commit_safe_pos, commit_safe_seq, commit_safe_raw = (
                _resolve_sentinel_metadata(
                    rows=rows,
                    max_batch=caps.max_batch,
                    request_ids=request_ids,
                    query_positions=commit_query_positions,
                    sequence_lengths=commit_sequence_lengths,
                    raw_state_slot_ids=raw_state_slot_ids,
                    iso_request_ids=commit_iso_request_ids,
                    iso_query_positions=commit_iso_query_positions,
                    iso_sequence_lengths=commit_iso_sequence_lengths,
                    iso_raw_state_slot_ids=commit_iso_raw_state_slot_ids,
                    scratch=scratch,
                    layout=layout,
                    support=state.programs.support,
                )
            )
        fused_sel_kwargs = dict(
            pool=pool,
            ws=ws,
            gauge=gauge,
            index_query=index_query,
            comp_block_table=compressed_block_table,
            query_positions=safe_pos,
            sequence_lengths=safe_seq,
            request_ids=safe_req,
            rope_positions=rope_positions,
            raw_index_key=raw_index_key,
            raw_state_slot_ids=commit_safe_raw,
            raw_k_ring=raw_k_ring,
            raw_logical_positions=raw_logical_positions,
            raw_rope_positions=raw_rope_positions,
            raw_interval_start_positions=raw_interval_start_positions,
            is_prefilling=is_prefilling,
            k_norm_w=index_k_norm_weight,
            commit_comp_block_table=commit_compressed_block_table,
            commit_request_ids=commit_safe_req,
            commit_query_positions=commit_safe_pos,
            commit_sequence_lengths=commit_safe_seq,
            query_start_loc=query_start_loc if is_multi_verify else None,
            max_batch=int(caps.max_batch) if is_multi_verify else None,
            z_param=float(caps.z_param),
            apply_norm_rope=True,
            q_norm_w=index_q_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            rms_eps=float(caps.rms_norm_eps),
            out_group_ids_out=topk_group_ids[:rows],
            out_group_scores_out=(
                topk_group_scores[:rows] if topk_group_scores is not None else None
            ),
            return_scores=bool(return_scores),
            packed_out=packed_out,
            shard_rank=shard_rank,
            shard_page_groups=int(shard_page_groups),
            shard_world_size=int(shard_world_size),
            page_shard_world=int(caps.page_shard_world),
            programs=state.programs.cutedsl,
        )
        if is_multi_verify and _use_quad_selector(caps, rows):
            _cutedsl.select_positions_prefill_cutedsl(
                **fused_sel_kwargs,
                selected_positions_out=None,
            )
        else:
            _cutedsl.select_positions_cutedsl(**fused_sel_kwargs)


@_isoindex_commit_and_select_groups_op.register_fake
def _isoindex_commit_and_select_groups_fake(
    plan_handle: int,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    commit_compressed_block_table: torch.Tensor,
    commit_query_positions: torch.Tensor,
    commit_sequence_lengths: torch.Tensor,
    is_prefilling: torch.Tensor,
    scratch: torch.Tensor,
    isoindex_msb: torch.Tensor,
    isoindex_lsb: torch.Tensor,
    isoindex_scale: torch.Tensor,
    compressed_block_table: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    raw_interval_start_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    gauge_mu_k_nope: torch.Tensor,
    gauge_gq_rope: torch.Tensor,
    gauge_gk_rope: torch.Tensor,
    gauge_GQ_nope: torch.Tensor,
    gauge_GK_nope: torch.Tensor,
    gauge_rad128: torch.Tensor,
    tables_lut: torch.Tensor,
    tables_sub_thresh: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_request_ids: torch.Tensor | None = None,
    commit_iso_query_positions: torch.Tensor | None = None,
    commit_iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_raw_state_slot_ids: torch.Tensor | None = None,
    return_scores: bool = False,
    query_start_loc: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
) -> None:
    return None


@torch.library.custom_op("b12x::isoindex_attention", mutates_args=("scratch", "output"))
def _isoindex_attention_op(
    plan_handle: int,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    selected_positions: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "attention.isoindex", query.device
    )
    if not isinstance(state, _MaterializedPlan) or not isinstance(
        state.programs, IsoIndexPrograms
    ):
        raise RuntimeError(
            "IsoIndex attention custom op requires a retained native plan"
        )
    _require_attention_abi(
        state.abi,
        state.caps,
        request_ids=request_ids,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        main_block_table=main_block_table,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
    )
    _check_attention_aliases(
        scratch=scratch,
        output=output,
        query=query,
        request_ids=request_ids,
        query_positions=query_positions,
    )
    _launch_stage2_attention(
        state=state,
        programs=state.programs,
        query=query,
        request_ids=request_ids,
        query_positions=query_positions,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=main_block_table,
        selected_positions=selected_positions,
        scratch=scratch,
        output=output,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
    )


@_isoindex_attention_op.register_fake
def _isoindex_attention_fake(
    plan_handle: int,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    main_block_table: torch.Tensor,
    selected_positions: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
) -> None:
    return None


def _run(
    binding: Binding,
    *,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    selection_only: bool = False,
    cache_only: bool = False,
    programs: IsoIndexPrograms | None = None,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(binding, Binding):
        raise TypeError("binding must be an isoindex.Binding")
    caps = binding.state.caps
    if programs is None and int(caps.page_shard_world) > 1 and not cache_only:
        raise ValueError(
            "IsoIndex run() requires page_shard_world=1; use select_groups() or "
            "commit_and_select_groups() for page-sharded selection plans"
        )
    if not isinstance(query, torch.Tensor):
        raise TypeError("query must be a tensor")
    if index_query.device.type != "cuda":
        raise RuntimeError("IsoIndex GPU execution requires a CUDA device")
    rows = int(index_query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    if rows > int(binding.output.shape[0]):
        raise ValueError("query rows exceed the bound IsoIndex output capacity")

    for tensor, name, shape, dtypes in (
        (query, "query", (rows, int(caps.q_heads), int(caps.head_dim)), (torch.bfloat16,)),
        (index_query, "index_query", (rows, INDEX_HEADS, INDEX_HEAD_DIM), (torch.bfloat16,)),
        (raw_index_key, "raw_index_key", (rows, INDEX_HEAD_DIM), (torch.bfloat16,)),
        (request_ids, "request_ids", (rows,), (torch.int32, torch.int64)),
        (query_positions, "query_positions", (rows,), (torch.int64,)),
        (rope_positions, "rope_positions", (rows, int(caps.position_axes)), (torch.int64,)),
        (sequence_lengths, "sequence_lengths", (int(caps.max_batch),), (torch.int32,)),
        (query_start_loc, "query_start_loc", (int(caps.max_batch) + 1,), (torch.int32,)),
        (num_accepted_tokens, "num_accepted_tokens", (int(caps.max_batch),), (torch.int32,)),
        (is_prefilling, "is_prefilling", (int(caps.max_batch),), (torch.bool,)),
    ):
        _check_tensor(
            tensor,
            name=name,
            device=caps.device,
            shape=shape,
            dtype=dtypes,
            contiguous=name not in ("rope_positions", "index_query", "raw_index_key"),
        )
    for tensor, name in (
        (index_query, "index_query"),
        (raw_index_key, "raw_index_key"),
    ):
        tail_elements = math.prod(tensor.shape[1:])
        if (
            int(tensor.stride(0)) < tail_elements
            or int(tensor.stride(-1)) != 1
            or (tensor.ndim == 3 and int(tensor.stride(1)) != int(tensor.shape[2]))
        ):
            raise ValueError(f"{name} requires non-overlapping dense rows")
    if int(rope_positions.stride(0)) <= 0 or int(rope_positions.stride(1)) <= 0:
        raise ValueError("rope_positions must have positive row and axis strides")
    _require_non_overlapping_layout("rope_positions", rope_positions)

    gauge = binding.gauge
    tables = binding.tables
    if programs is not None:
        _validated_isoindex_run(
            state=binding.state,
            programs=programs,
            query=query,
            index_query=index_query,
            raw_index_key=raw_index_key,
            request_ids=request_ids,
            query_positions=query_positions,
            rope_positions=rope_positions,
            sequence_lengths=sequence_lengths,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            is_prefilling=is_prefilling,
            scratch=binding.scratch,
            main_k_cache=binding.main_k_cache,
            main_v_cache=binding.main_v_cache,
            k_descale=binding.k_descale,
            v_descale=binding.v_descale,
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
            gauge_mu_k_nope=gauge.mu_k_nope,
            gauge_gq_rope=gauge.gq_rope,
            gauge_gk_rope=gauge.gk_rope,
            gauge_GQ_nope=gauge.GQ_nope,
            gauge_GK_nope=gauge.GK_nope,
            gauge_rad128=gauge.rad128,
            tables_lut=tables.lut,
            tables_sub_thresh=tables.sub_thresh,
            output=binding.output,
            selected_positions=binding.selected_positions,
            selection_only=selection_only,
            cache_only=cache_only,
            main_k_scales=binding.main_k_scales,
            main_v_scales=binding.main_v_scales,
            iso_request_ids=iso_request_ids,
            iso_query_positions=iso_query_positions,
            iso_sequence_lengths=iso_sequence_lengths,
            iso_raw_state_slot_ids=iso_raw_state_slot_ids,
        )
        return binding.output[:rows]

    assert isinstance(binding.plan, Plan)
    _isoindex_run_op(
        binding.plan.handle,
        query,
        index_query,
        raw_index_key,
        request_ids,
        query_positions,
        rope_positions,
        sequence_lengths,
        query_start_loc,
        num_accepted_tokens,
        is_prefilling,
        binding.scratch,
        binding.main_k_cache,
        binding.main_v_cache,
        binding.k_descale,
        binding.v_descale,
        binding.main_block_table,
        binding.isoindex_msb,
        binding.isoindex_lsb,
        binding.isoindex_scale,
        binding.compressed_block_table,
        binding.raw_k_ring,
        binding.raw_logical_positions,
        binding.raw_rope_positions,
        binding.raw_interval_start_positions,
        binding.raw_state_slot_ids,
        binding.index_q_norm_weight,
        binding.index_k_norm_weight,
        binding.rope_cos,
        binding.rope_sin,
        gauge.mu_k_nope,
        gauge.gq_rope,
        gauge.gk_rope,
        gauge.GQ_nope,
        gauge.GK_nope,
        gauge.rad128,
        tables.lut,
        tables.sub_thresh,
        binding.output,
        binding.selected_positions,
        selection_only,
        cache_only,
        binding.main_k_scales,
        binding.main_v_scales,
        iso_request_ids,
        iso_query_positions,
        iso_sequence_lengths,
        iso_raw_state_slot_ids,
    )
    return binding.output[:rows]


def _run_attention(
    binding: Binding,
    *,
    query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(binding, Binding) or not isinstance(binding.plan, Plan):
        raise TypeError("IsoIndex attention requires a prepared binding")
    caps = binding.state.caps
    rows = int(query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    if rows > int(binding.output.shape[0]):
        raise ValueError("query rows exceed the bound IsoIndex output capacity")
    for tensor, name, shape, dtype in (
        (query, "query", (rows, caps.q_heads, caps.head_dim), torch.bfloat16),
        (request_ids, "request_ids", (rows,), (torch.int32, torch.int64)),
        (query_positions, "query_positions", (rows,), torch.int64),
    ):
        _check_tensor(
            tensor,
            name=name,
            device=caps.device,
            shape=shape,
            dtype=dtype,
            contiguous=True,
        )
    _isoindex_attention_op(
        binding.plan.handle,
        query,
        request_ids,
        query_positions,
        binding.main_k_cache,
        binding.main_v_cache,
        binding.k_descale,
        binding.v_descale,
        binding.main_block_table,
        binding.selected_positions,
        binding.scratch,
        binding.output,
        binding.main_k_scales,
        binding.main_v_scales,
    )
    return binding.output[:rows]


def run(
    binding: Binding,
    *,
    query: torch.Tensor,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    is_prefilling: torch.Tensor,
    index_ready: torch.cuda.Event | None = None,
    cache_only: bool = False,
    selection_only: bool = False,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    iso_raw_state_slot_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run one IsoIndex selector + sparse GQA transaction with optional stream overlap."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be an isoindex.Binding")
    if not isinstance(binding.plan, Plan):
        raise TypeError("IsoIndex binding requires a prepared plan")
    if cache_only and selection_only:
        raise ValueError("cache-only IsoIndex performs no selection")
    if (cache_only or selection_only) and (
        binding.selection_stream is not None or index_ready is not None
    ):
        raise ValueError(
            "cache-only and selection-only IsoIndex require the calling stream"
        )
    inputs = dict(
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        is_prefilling=is_prefilling,
        iso_request_ids=iso_request_ids,
        iso_query_positions=iso_query_positions,
        iso_sequence_lengths=iso_sequence_lengths,
        iso_raw_state_slot_ids=iso_raw_state_slot_ids,
    )
    if cache_only:
        _run(binding, **inputs, cache_only=True)
        return None
    if selection_only:
        _run(binding, **inputs, selection_only=True)
        return None
    stream = binding.selection_stream
    if stream is None:
        if index_ready is not None:
            raise ValueError("index_ready requires a binding with selection_stream")
        return _run(binding, **inputs)
    if index_ready is None:
        raise ValueError("selection_stream requires an index_ready event")
    if not torch.compiler.is_compiling():
        if not isinstance(index_ready, torch.cuda.Event):
            raise TypeError("index_ready must be a recorded CUDA event")
        if index_ready.device != binding.state.caps.device:
            raise ValueError(
                "index_ready must be recorded on the IsoIndex plan device"
            )
    with torch.cuda.device(binding.state.caps.device):
        main_stream = torch.cuda.current_stream()
        stream.wait_event(index_ready)
        with torch.cuda.stream(stream):
            _run(binding, **inputs, selection_only=True)
            assert binding._selection_done is not None
            binding._selection_done.record(stream)
        main_stream.wait_event(binding._selection_done)
        return _run_attention(
            binding,
            query=query,
            request_ids=request_ids,
            query_positions=query_positions,
        )


def _validate_packed_out(
    *,
    caps: Caps,
    rows: int,
    packed_out: torch.Tensor | None,
    shard_rank: torch.Tensor | None,
    shard_page_groups: int,
    shard_world_size: int,
) -> None:
    if packed_out is None:
        if int(caps.page_shard_world) > 1:
            if shard_rank is None:
                raise ValueError("page_shard_world > 1 requires shard_rank tensor")
            _check_tensor(
                shard_rank,
                name="shard_rank",
                device=caps.device,
                shape=(1,),
                dtype=torch.int64,
                contiguous=True,
            )
            return
        if shard_rank is not None:
            raise ValueError("shard_rank requires packed_out")
        return
    if int(caps.max_q_rows) > _DECODE_DIRECT_ROW_CAP:
        raise ValueError(
            f"packed_out requires decode/verify plan with max_q_rows <= {_DECODE_DIRECT_ROW_CAP}"
        )
    _check_tensor(
        packed_out,
        name="packed_out",
        device=caps.device,
        shape=(rows, BUDGET_GROUPS * 2),
        dtype=torch.int32,
        contiguous=True,
    )
    if shard_rank is None:
        raise ValueError("packed_out requires shard_rank tensor")
    _check_tensor(
        shard_rank,
        name="shard_rank",
        device=caps.device,
        shape=(1,),
        dtype=torch.int64,
        contiguous=True,
    )
    if (
        isinstance(shard_page_groups, bool)
        or not isinstance(shard_page_groups, int)
        or isinstance(shard_world_size, bool)
        or not isinstance(shard_world_size, int)
    ):
        raise TypeError("shard_page_groups and shard_world_size must be integers")
    if shard_page_groups <= 0 or shard_world_size <= 0:
        raise ValueError("packed_out requires positive shard_page_groups and shard_world_size")
    if shard_page_groups * shard_world_size > torch.iinfo(torch.int32).max:
        raise ValueError("shard_page_groups * shard_world_size must fit in positive int32")
    if int(caps.page_shard_world) > 1:
        if int(shard_world_size) != int(caps.page_shard_world):
            raise ValueError(
                f"shard_world_size ({shard_world_size}) must match "
                f"caps.page_shard_world ({caps.page_shard_world})"
            )
        if int(shard_page_groups) != PAGE_SIZE_GROUPS:
            raise ValueError(
                f"page_shard_world > 1 requires shard_page_groups={PAGE_SIZE_GROUPS}, "
                f"got {shard_page_groups}"
            )


def select_groups(
    binding: Binding,
    *,
    index_query: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    return_scores: bool = False,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
    out_group_ids: torch.Tensor | None = None,
) -> LocalSelection | None:
    """Score populated IsoIndex bit-plane caches and return top-512 group IDs (and optional scores).

    When ``packed_out`` is provided, writes sorted packed ``(orderable_score_i32, global_group_id_i32)``
    rows directly into ``packed_out`` without populating scratch selection buffers and returns ``None``.
    """
    if not isinstance(binding, Binding) or not isinstance(binding.plan, Plan):
        raise TypeError("IsoIndex select_groups requires a prepared binding")
    if binding.selection_stream is not None:
        raise ValueError(
            "select_groups() requires the calling stream (no selection_stream)"
        )
    caps = binding.state.caps
    if index_query.device.type != "cuda":
        raise RuntimeError("IsoIndex select_groups requires a CUDA device")
    rows = int(index_query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    for tensor, name, shape, dtypes in (
        (index_query, "index_query", (rows, INDEX_HEADS, INDEX_HEAD_DIM), (torch.bfloat16,)),
        (request_ids, "request_ids", (rows,), (torch.int32, torch.int64)),
        (query_positions, "query_positions", (rows,), (torch.int64,)),
        (rope_positions, "rope_positions", (rows, int(caps.position_axes)), (torch.int64,)),
        (sequence_lengths, "sequence_lengths", (int(caps.max_batch),), (torch.int32,)),
    ):
        _check_tensor(
            tensor,
            name=name,
            device=caps.device,
            shape=shape,
            dtype=dtypes,
            contiguous=name not in ("rope_positions", "index_query"),
        )
    if (
        int(index_query.stride(0)) < INDEX_HEADS * INDEX_HEAD_DIM
        or int(index_query.stride(1)) != INDEX_HEAD_DIM
        or int(index_query.stride(2)) != 1
    ):
        raise ValueError("index_query requires non-overlapping dense rows")
    if int(rope_positions.stride(0)) <= 0 or int(rope_positions.stride(1)) <= 0:
        raise ValueError("rope_positions must have positive row and axis strides")
    _require_non_overlapping_layout("rope_positions", rope_positions)
    _validate_packed_out(
        caps=caps,
        rows=rows,
        packed_out=packed_out,
        shard_rank=shard_rank,
        shard_page_groups=shard_page_groups,
        shard_world_size=shard_world_size,
    )
    if out_group_ids is not None:
        if packed_out is not None:
            raise ValueError("out_group_ids and packed_out are mutually exclusive")
        _check_tensor(
            out_group_ids,
            name="out_group_ids",
            device=caps.device,
            shape=(rows, BUDGET_GROUPS),
            dtype=torch.int32,
            contiguous=True,
        )
    gauge = binding.gauge
    tables = binding.tables
    want_scores = bool(return_scores)
    _isoindex_select_groups_op(
        binding.plan.handle,
        index_query,
        request_ids,
        query_positions,
        rope_positions,
        sequence_lengths,
        binding.scratch,
        binding.isoindex_msb,
        binding.isoindex_lsb,
        binding.isoindex_scale,
        binding.compressed_block_table,
        binding.index_q_norm_weight,
        binding.rope_cos,
        binding.rope_sin,
        gauge.mu_k_nope,
        gauge.gq_rope,
        gauge.gk_rope,
        gauge.GQ_nope,
        gauge.GK_nope,
        gauge.rad128,
        tables.lut,
        tables.sub_thresh,
        iso_request_ids,
        iso_query_positions,
        iso_sequence_lengths,
        want_scores,
        packed_out,
        shard_rank,
        int(shard_page_groups),
        int(shard_world_size),
        out_group_ids,
    )
    if packed_out is not None:
        return None
    layout = binding.state._layout
    if out_group_ids is not None:
        group_ids = out_group_ids
    else:
        indices_offset = (
            int(layout.topk_group_ids_offset_key)
            if torch.compiler.is_compiling()
            else int(layout.topk_group_ids_offset)
        )
        group_ids = _scratch_view(
            binding.scratch,
            offset_bytes=indices_offset,
            shape=(rows, BUDGET_GROUPS),
            dtype=torch.int32,
        )
    if want_scores:
        scores_offset = (
            int(layout.topk_group_scores_offset_key)
            if torch.compiler.is_compiling()
            else int(layout.topk_group_scores_offset)
        )
        scores = _scratch_view(
            binding.scratch,
            offset_bytes=scores_offset,
            shape=(rows, BUDGET_GROUPS),
            dtype=torch.float32,
        )
    else:
        scores = None
    return LocalSelection(group_ids=group_ids, scores=scores)


def commit_and_select_groups(
    binding: Binding,
    *,
    index_query: torch.Tensor,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    commit_compressed_block_table: torch.Tensor,
    commit_query_positions: torch.Tensor,
    commit_sequence_lengths: torch.Tensor,
    is_prefilling: torch.Tensor,
    iso_request_ids: torch.Tensor | None = None,
    iso_query_positions: torch.Tensor | None = None,
    iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_request_ids: torch.Tensor | None = None,
    commit_iso_query_positions: torch.Tensor | None = None,
    commit_iso_sequence_lengths: torch.Tensor | None = None,
    commit_iso_raw_state_slot_ids: torch.Tensor | None = None,
    return_scores: bool = False,
    query_start_loc: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    shard_rank: torch.Tensor | None = None,
    shard_page_groups: int = 0,
    shard_world_size: int = 1,
) -> LocalSelection | None:
    """Horizontally fuse 1-axis raw-ring/bit-plane commit with sharded top-512 group selection.

    When ``packed_out`` is provided, writes sorted packed ``(orderable_score_i32, global_group_id_i32)``
    rows directly into ``packed_out`` without populating scratch selection buffers and returns ``None``.
    """
    if not isinstance(binding, Binding) or not isinstance(binding.plan, Plan):
        raise TypeError("IsoIndex commit_and_select_groups requires a prepared binding")
    if binding.selection_stream is not None:
        raise ValueError(
            "commit_and_select_groups() requires the calling stream (no selection_stream)"
        )
    caps = binding.state.caps
    if index_query.device.type != "cuda":
        raise RuntimeError("IsoIndex commit_and_select_groups requires a CUDA device")
    rows = int(index_query.shape[0])
    if not 0 < rows <= int(caps.max_q_rows):
        raise ValueError("query rows must be within the planned IsoIndex capacity")
    for tensor, name, shape, dtypes in (
        (index_query, "index_query", (rows, INDEX_HEADS, INDEX_HEAD_DIM), (torch.bfloat16,)),
        (raw_index_key, "raw_index_key", (rows, INDEX_HEAD_DIM), (torch.bfloat16,)),
        (request_ids, "request_ids", (rows,), (torch.int32, torch.int64)),
        (query_positions, "query_positions", (rows,), (torch.int64,)),
        (rope_positions, "rope_positions", (rows, int(caps.position_axes)), (torch.int64,)),
        (sequence_lengths, "sequence_lengths", (int(caps.max_batch),), (torch.int32,)),
        (commit_query_positions, "commit_query_positions", (rows,), (torch.int64,)),
        (commit_sequence_lengths, "commit_sequence_lengths", (int(caps.max_batch),), (torch.int32,)),
        (is_prefilling, "is_prefilling", (int(caps.max_batch),), (torch.bool,)),
    ):
        _check_tensor(
            tensor,
            name=name,
            device=caps.device,
            shape=shape,
            dtype=dtypes,
            contiguous=name not in ("rope_positions", "index_query", "raw_index_key"),
        )
    if query_start_loc is not None:
        _check_tensor(
            query_start_loc,
            name="query_start_loc",
            device=caps.device,
            shape=(int(caps.max_batch) + 1,),
            dtype=(torch.int32,),
            contiguous=True,
        )
    if (
        commit_compressed_block_table.ndim != 2
        or int(commit_compressed_block_table.shape[0]) != int(caps.max_batch)
        or int(commit_compressed_block_table.shape[1]) < int(caps.compressed_table_width)
    ):
        raise ValueError(
            "commit_compressed_block_table must have shape [max_batch, width >= compressed_table_width]"
        )
    _check_tensor(
        commit_compressed_block_table,
        name="commit_compressed_block_table",
        device=caps.device,
        shape=tuple(commit_compressed_block_table.shape),
        dtype=torch.int32,
        contiguous=True,
    )
    for tensor, name in (
        (index_query, "index_query"),
        (raw_index_key, "raw_index_key"),
    ):
        tail_elements = math.prod(tensor.shape[1:])
        if (
            int(tensor.stride(0)) < tail_elements
            or int(tensor.stride(-1)) != 1
            or (tensor.ndim == 3 and int(tensor.stride(1)) != int(tensor.shape[2]))
        ):
            raise ValueError(f"{name} requires non-overlapping dense rows")
    if int(rope_positions.stride(0)) <= 0 or int(rope_positions.stride(1)) <= 0:
        raise ValueError("rope_positions must have positive row and axis strides")
    _require_non_overlapping_layout("rope_positions", rope_positions)
    _validate_packed_out(
        caps=caps,
        rows=rows,
        packed_out=packed_out,
        shard_rank=shard_rank,
        shard_page_groups=shard_page_groups,
        shard_world_size=shard_world_size,
    )

    gauge = binding.gauge
    tables = binding.tables
    want_scores = bool(return_scores)
    _isoindex_commit_and_select_groups_op(
        binding.plan.handle,
        index_query,
        raw_index_key,
        request_ids,
        query_positions,
        rope_positions,
        sequence_lengths,
        commit_compressed_block_table,
        commit_query_positions,
        commit_sequence_lengths,
        is_prefilling,
        binding.scratch,
        binding.isoindex_msb,
        binding.isoindex_lsb,
        binding.isoindex_scale,
        binding.compressed_block_table,
        binding.raw_k_ring,
        binding.raw_logical_positions,
        binding.raw_rope_positions,
        binding.raw_interval_start_positions,
        binding.raw_state_slot_ids,
        binding.index_q_norm_weight,
        binding.index_k_norm_weight,
        binding.rope_cos,
        binding.rope_sin,
        gauge.mu_k_nope,
        gauge.gq_rope,
        gauge.gk_rope,
        gauge.GQ_nope,
        gauge.GK_nope,
        gauge.rad128,
        tables.lut,
        tables.sub_thresh,
        iso_request_ids,
        iso_query_positions,
        iso_sequence_lengths,
        commit_iso_request_ids,
        commit_iso_query_positions,
        commit_iso_sequence_lengths,
        commit_iso_raw_state_slot_ids,
        want_scores,
        query_start_loc,
        packed_out,
        shard_rank,
        int(shard_page_groups),
        int(shard_world_size),
    )
    if packed_out is not None:
        return None
    layout = binding.state._layout
    indices_offset = (
        int(layout.topk_group_ids_offset_key)
        if torch.compiler.is_compiling()
        else int(layout.topk_group_ids_offset)
    )
    group_ids = _scratch_view(
        binding.scratch,
        offset_bytes=indices_offset,
        shape=(rows, BUDGET_GROUPS),
        dtype=torch.int32,
    )
    if want_scores:
        scores_offset = (
            int(layout.topk_group_scores_offset_key)
            if torch.compiler.is_compiling()
            else int(layout.topk_group_scores_offset)
        )
        scores = _scratch_view(
            binding.scratch,
            offset_bytes=scores_offset,
            shape=(rows, BUDGET_GROUPS),
            dtype=torch.float32,
        )
    else:
        scores = None
    return LocalSelection(group_ids=group_ids, scores=scores)


def is_supported(device: torch.device | str | None = None) -> bool:
    """Return whether SM120/SM121 CuTeDSL and Triton dependencies are available."""
    from ..._lib.gating import default_is_supported

    return default_is_supported(device, requires=("triton",))


def clear_caches() -> None:
    """Clear compiled CuTeDSL and preparation program caches if already imported."""
    import sys

    compile_isoindex.cache_clear()
    mod = sys.modules.get(f"{__package__}._cutedsl")
    if mod is not None:
        mod.clear_caches()


__all__ = [
    "BUDGET_GROUPS",
    "BUDGET_TOKENS",
    "Binding",
    "COMPRESS_RATIO",
    "CacheRequirements",
    "Caps",
    "INDEX_HEADS",
    "INDEX_HEAD_DIM",
    "INDEX_ROTARY_DIM",
    "IsoIndexPrograms",
    "IsoIndexTables",
    "LocalSelection",
    "PAGE_SIZE_GROUPS",
    "PAGE_TOKENS",
    "SELECTION_WIDTH",
    "allocate_tables",
    "bind",
    "cache_requirements",
    "clear_caches",
    "commit_and_select_groups",
    "invocation_from_descriptors",
    "invocation_from_tensors",
    "is_supported",
    "plan",
    "run",
    "select_groups",
]
