"""Shared hardware layout derivation and k_local KV packing for Decode/Prefill."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


DEFAULT_USED_SLICES = 28
DEFAULT_SLICE_PER_HEAD = 4
DEFAULT_GROUPS = 7
DEFAULT_HIDDEN_ALIGN = 896
DEFAULT_FFN_ALIGN = 896
MIN_DECODE_FFN_ALIGN = 448
HEAD_DIM_UNIT_PER_SLICE = 32  # 4 slices * 32 = 128 head_dim unit
KV_MIN_ALIGN = 128
SLICE_DRAM_MIB = 24.0
SUPPORTED_KV_MODES = ("replicate", "k_local", "auto")
SUPPORTED_RING_SIZES = (4, 28)


def align_up(value: int, align: int) -> int:
    """Round *value* up to the smallest multiple of *align*."""
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    if value == 0:
        return 0
    return ((value + align - 1) // align) * align


def next_power_of_two(value: int) -> int:
    """Return the smallest power of two >= *value* (value >= 1)."""
    if value < 1:
        raise ValueError(f"value must be >= 1, got {value}")
    return 1 << (value - 1).bit_length()


def q_head_to_kv_head(q_head: int, num_q_heads: int, num_kv_heads: int) -> int:
    """Map a zero-based Q head index to its owning GQA/MHA/MQA KV head index."""
    if num_kv_heads <= 0 or num_q_heads < num_kv_heads or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"invalid Q/KV head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    if not (0 <= q_head < num_q_heads):
        raise ValueError(f"q_head={q_head} out of range [0, {num_q_heads})")
    q_per_kv = num_q_heads // num_kv_heads
    return q_head // q_per_kv


def pack_k_local(
    num_q_heads: int,
    num_kv_heads: int,
    groups: int = DEFAULT_GROUPS,
) -> tuple[
    tuple[tuple[int | None, ...], ...],
    tuple[tuple[int | None, ...], ...],
    tuple[int, ...],
    dict[int, tuple[int, int]],
]:
    """Compute optimal per-group whole-head KV schedule minimizing KV passes (k_local).

    Returns ``(pass_q_heads, slot_kv, pass_to_slot, canonical_kv_map)``:
    - ``pass_q_heads``: shape ``[P][groups]`` -> real Q head id or ``None`` (dummy).
    - ``slot_kv``: shape ``[k_local][groups]`` -> KV head id resident in each 4-slice group, or ``None``.
    - ``pass_to_slot``: length ``P`` -> which KV slot index each attention pass consumes.
    - ``canonical_kv_map``: ``kv_id -> (group_g, slot_s)`` canonical output slot for each KV head.
    """
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if num_kv_heads <= 0 or num_q_heads < num_kv_heads or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"invalid Q/KV head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )

    q_per_kv = num_q_heads // num_kv_heads
    passes = math.ceil(num_q_heads / groups)

    pass_q: list[list[int | None]] = [[None] * groups for _ in range(passes)]
    raw_kv: list[list[int | None]] = [[None] * groups for _ in range(passes)]
    kv_queues: list[list[int]] = [
        list(range(kv * q_per_kv, (kv + 1) * q_per_kv)) for kv in range(num_kv_heads)
    ]

    # Fast path (k_local == 1): dedicated columns per KV head hold all Q heads across all passes.
    cols_per_kv = math.ceil(q_per_kv / passes)
    if num_kv_heads * cols_per_kv <= groups:
        col = 0
        for kv in range(num_kv_heads):
            for _ in range(cols_per_kv):
                for p in range(passes):
                    raw_kv[p][col] = kv
                    if kv_queues[kv]:
                        pass_q[p][col] = kv_queues[kv].pop(0)
                col += 1
    else:
        # General path: assign full columns (q_per_kv // passes) per KV head first,
        # then pack residual Q heads into residual columns using uniform-column slabs.
        full = q_per_kv // passes
        col = 0
        for kv in range(num_kv_heads):
            for _ in range(full):
                for p in range(passes):
                    raw_kv[p][col] = kv
                    pass_q[p][col] = kv_queues[kv].pop(0)
                col += 1

        res_cols = list(range(num_kv_heads * full, groups))
        res_width = len(res_cols)
        queue: list[tuple[int, list[int]]] = [
            (kv, qs) for kv, qs in enumerate(kv_queues) if qs
        ]
        p_cur = 0
        while queue:
            if p_cur >= passes:
                raise AssertionError("pack_k_local exceeded planned attention passes")
            p_left = passes - p_cur
            batch = queue[:res_width]
            rest = queue[res_width:]
            h = max(len(qs) for _, qs in batch)
            rest_heads = sum(len(qs) for _, qs in rest)

            # Case A: vertical uniform slab across res_cols when remaining heads still fit below.
            if h <= p_left and rest_heads <= (p_left - h) * res_width:
                for idx, (kv, qs) in enumerate(batch):
                    c = res_cols[idx]
                    for row_offset in range(h):
                        raw_kv[p_cur + row_offset][c] = kv
                    for row_offset, q_id in enumerate(qs):
                        pass_q[p_cur + row_offset][c] = q_id
                p_cur += h
                queue = rest
            else:
                # Case B: horizontal dense fill of row p_cur across res_cols.
                for c in res_cols:
                    if not queue:
                        break
                    kv, qs = queue[0]
                    pass_q[p_cur][c] = qs.pop(0)
                    raw_kv[p_cur][c] = kv
                    if not qs:
                        queue.pop(0)
                p_cur += 1

    # Wildcard-merge rows of raw_kv into minimal compatible slot_kv rows.
    slot_kv_list: list[list[int | None]] = []
    pass_to_slot_list: list[int] = []
    for row in raw_kv:
        merged_slot: int | None = None
        for slot_idx, existing in enumerate(slot_kv_list):
            if all(
                e_val is None or r_val is None or e_val == r_val
                for e_val, r_val in zip(existing, row)
            ):
                for g_idx, (e_val, r_val) in enumerate(zip(existing, row)):
                    if e_val is None and r_val is not None:
                        existing[g_idx] = r_val
                merged_slot = slot_idx
                break
        if merged_slot is None:
            merged_slot = len(slot_kv_list)
            slot_kv_list.append(list(row))
        pass_to_slot_list.append(merged_slot)

    canonical_kv_map: dict[int, tuple[int, int]] = {}
    for s_idx, row in enumerate(slot_kv_list):
        for g_idx, kv_val in enumerate(row):
            if kv_val is not None and kv_val not in canonical_kv_map:
                canonical_kv_map[kv_val] = (g_idx, s_idx)

    pass_q_heads = tuple(tuple(row) for row in pass_q)
    slot_kv = tuple(tuple(row) for row in slot_kv_list)
    pass_to_slot = tuple(pass_to_slot_list)

    # Strict invariants check.
    placed_q = [q for row in pass_q_heads for q in row if q is not None]
    if sorted(placed_q) != list(range(num_q_heads)):
        raise AssertionError(
            f"pack_k_local failed Q coverage invariant: placed={sorted(placed_q)}"
        )
    for p_idx, row in enumerate(pass_q_heads):
        s_idx = pass_to_slot[p_idx]
        for g_idx, q_val in enumerate(row):
            if q_val is not None:
                expected_kv = q_head_to_kv_head(q_val, num_q_heads, num_kv_heads)
                if slot_kv[s_idx][g_idx] != expected_kv:
                    raise AssertionError(
                        f"pack_k_local invariant broken at pass={p_idx}, group={g_idx}: "
                        f"q={q_val} needs kv={expected_kv}, got {slot_kv[s_idx][g_idx]}"
                    )
    if set(canonical_kv_map.keys()) != set(range(num_kv_heads)):
        raise AssertionError(
            f"pack_k_local missed KV heads: {set(canonical_kv_map.keys())} vs {set(range(num_kv_heads))}"
        )
    if not (1 <= len(slot_kv) <= passes):
        raise AssertionError(f"invalid k_local={len(slot_kv)} for passes={passes}")

    return pass_q_heads, slot_kv, pass_to_slot, canonical_kv_map


@dataclass(frozen=True)
class LayoutPlan:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_dim: int
    num_hidden_layers: int
    rms_norm_eps: float
    has_qkv_bias: bool
    has_o_bias: bool
    rope_mode: str
    rope_theta: float
    decode_attention_length: int
    used_slices: int
    slice_per_head: int
    groups: int
    kv_slice_count: int
    head_dim_padded: int
    chunk: int
    attention_passes: int
    heads_per_pass: int
    num_attention_heads_padded: int
    pass_hidden: int
    hidden_size_padded: int
    intermediate_size_padded: int
    ffn_align: int
    kv_padding_a: int
    kv_padding_b: int
    kv_mode: str
    k_local: int
    optimal_k_local: int
    kv_branch_count: int
    kv_heads_per_branch: int
    pass_q_heads: tuple[tuple[int | None, ...], ...]
    slot_kv: tuple[tuple[int | None, ...], ...]
    pass_to_slot: tuple[int, ...]
    canonical_kv_map: dict[int, tuple[int, int]]
    q_perm: tuple[int | None, ...]
    weight_bytes_per_slice: int
    weight_mib_per_slice: float
    replicate_weight_mib_per_slice: float
    fits_single_layer_dram: bool

    def to_manifest_dict(self) -> dict[str, object]:
        """Serialize layout metadata using JSON-compatible primitives."""
        return {
            "hidden_size": self.hidden_size,
            "hidden_size_padded": self.hidden_size_padded,
            "intermediate_size": self.intermediate_size,
            "intermediate_size_padded": self.intermediate_size_padded,
            "ffn_align": self.ffn_align,
            "num_attention_heads": self.num_attention_heads,
            "num_attention_heads_padded": self.num_attention_heads_padded,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "head_dim_padded": self.head_dim_padded,
            "q_dim": self.q_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "rms_norm_eps": self.rms_norm_eps,
            "has_qkv_bias": self.has_qkv_bias,
            "has_o_bias": self.has_o_bias,
            "rope_mode": self.rope_mode,
            "rope_theta": self.rope_theta,
            "decode_attention_length": self.decode_attention_length,
            "used_slices": self.used_slices,
            "slice_per_head": self.slice_per_head,
            "groups": self.groups,
            "chunk": self.chunk,
            "kv_slice_count": self.kv_slice_count,
            "kv_padding_a": self.kv_padding_a,
            "kv_padding_b": self.kv_padding_b,
            "attention_passes": self.attention_passes,
            "heads_per_pass": self.heads_per_pass,
            "pass_hidden": self.pass_hidden,
            "kv_mode": self.kv_mode,
            "k_local": self.k_local,
            "optimal_k_local": self.optimal_k_local,
            "kv_branch_count": self.kv_branch_count,
            "kv_heads_per_branch": self.kv_heads_per_branch,
            "pass_q_heads": [list(row) for row in self.pass_q_heads],
            "slot_kv": [list(row) for row in self.slot_kv],
            "pass_to_slot": list(self.pass_to_slot),
            "canonical_kv_map": {
                str(kv_id): [g_idx, s_idx]
                for kv_id, (g_idx, s_idx) in sorted(self.canonical_kv_map.items())
            },
            "q_perm": list(self.q_perm),
            "weight_bytes_per_slice": self.weight_bytes_per_slice,
            "weight_mib_per_slice": round(self.weight_mib_per_slice, 4),
            "replicate_weight_mib_per_slice": round(self.replicate_weight_mib_per_slice, 4),
            "fits_single_layer_dram": self.fits_single_layer_dram,
        }


def is_multi_pass_config(config: Mapping[str, object]) -> bool:
    """Return True when config should use the generalized multi-pass Decode builder."""
    raw_passes = config.get("attention_passes")
    if raw_passes is not None and int(raw_passes) > 1:
        return True
    if str(config.get("kv_mode", "replicate")) == "k_local":
        return True
    if int(config.get("num_hidden_layers", 1)) > 1:
        return True
    if raw_passes is None and int(config.get("heads_per_group", 1)) <= 1:
        used_slices = int(config.get("used_slices", DEFAULT_USED_SLICES))
        slice_per_head = int(config.get("slice_per_head", DEFAULT_SLICE_PER_HEAD))
        groups = used_slices // slice_per_head
        if math.ceil(int(config["num_attention_heads"]) / groups) > 1:
            return True
    if config.get("head_dim_padded") is not None and int(config["head_dim_padded"]) != int(config["head_dim"]):
        return True
    if (
        config.get("intermediate_size_padded") is not None
        and int(config["intermediate_size_padded"]) != int(config["intermediate_size"])
    ):
        return True
    return False


def derive_layout_plan(
    config: Mapping[str, object],
    *,
    ffn_align: int | None = None,
    kv_mode: str | None = None,
    kv_pad_power_of_two: bool | None = None,
) -> LayoutPlan:
    """Derive padded hardware dimensions and Q/KV packing plan without mutating *config*."""
    hidden_size = int(config["hidden_size"])
    intermediate_size = int(config["intermediate_size"])
    num_attention_heads = int(config["num_attention_heads"])
    num_key_value_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])

    used_slices = int(config.get("used_slices", DEFAULT_USED_SLICES))
    slice_per_head = int(config.get("slice_per_head", DEFAULT_SLICE_PER_HEAD))
    kv_slice_count = int(config.get("kv_slice_count", DEFAULT_SLICE_PER_HEAD))
    num_hidden_layers = int(config.get("num_hidden_layers", 1))
    raw_eps = config.get("rms_norm_eps", 1.0e-6)
    if isinstance(raw_eps, bool) or not isinstance(raw_eps, (int, float)):
        raise ValueError(f"rms_norm_eps must be numeric, got {raw_eps!r}")
    rms_norm_eps = float(raw_eps)
    if not math.isfinite(rms_norm_eps) or rms_norm_eps < 0.0:
        raise ValueError(f"rms_norm_eps must be finite and >= 0, got {rms_norm_eps}")

    if used_slices <= 0 or slice_per_head <= 0 or used_slices % slice_per_head != 0:
        raise ValueError(
            f"used_slices={used_slices} must be positively divisible by slice_per_head={slice_per_head}"
        )
    if kv_slice_count not in SUPPORTED_RING_SIZES:
        raise ValueError(
            f"kv_slice_count={kv_slice_count} not in supported rings {SUPPORTED_RING_SIZES}"
        )
    if (
        num_key_value_heads <= 0
        or num_attention_heads < num_key_value_heads
        or num_attention_heads % num_key_value_heads != 0
    ):
        raise ValueError(
            f"invalid Q/KV head counts: num_attention_heads={num_attention_heads}, "
            f"num_key_value_heads={num_key_value_heads}"
        )
    if num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")

    groups = used_slices // slice_per_head
    head_unit = slice_per_head * HEAD_DIM_UNIT_PER_SLICE
    if config.get("head_dim_padded") is not None:
        head_dim_padded = int(config["head_dim_padded"])
    else:
        head_dim_padded = align_up(head_dim, head_unit)
    if head_dim_padded < head_dim or head_dim_padded % slice_per_head != 0:
        raise ValueError(
            f"invalid head_dim_padded={head_dim_padded} for head_dim={head_dim}, slice_per_head={slice_per_head}"
        )
    chunk = head_dim_padded // slice_per_head
    q_dim = num_attention_heads * head_dim

    heads_per_group = int(config.get("heads_per_group", 1))
    if config.get("attention_passes") is not None:
        attention_passes = int(config["attention_passes"])
        if attention_passes <= 0:
            raise ValueError(f"attention_passes must be positive, got {attention_passes}")
        default_hpp = groups if attention_passes > 1 else int(
            config.get("num_attention_heads_padded", num_attention_heads)
        )
        heads_per_pass = int(config.get("heads_per_pass", default_hpp))
        num_attention_heads_padded = int(
            config.get("num_attention_heads_padded", attention_passes * heads_per_pass)
        )
    elif heads_per_group > 1:
        attention_passes = 1
        num_attention_heads_padded = int(
            config.get("num_attention_heads_padded", groups * heads_per_group)
        )
        heads_per_pass = num_attention_heads_padded
    else:
        attention_passes = max(1, math.ceil(num_attention_heads / groups))
        heads_per_pass = groups
        num_attention_heads_padded = attention_passes * heads_per_pass

    pass_hidden = heads_per_pass * head_dim_padded
    hidden_align = used_slices * HEAD_DIM_UNIT_PER_SLICE
    if config.get("hidden_size_padded") is not None:
        hidden_size_padded = int(config["hidden_size_padded"])
    else:
        hidden_size_padded = align_up(hidden_size, hidden_align)

    resolved_ffn_align = int(
        ffn_align if ffn_align is not None else config.get("ffn_align", used_slices * 32)
    )
    if resolved_ffn_align <= 0 or resolved_ffn_align % (used_slices * 16) != 0:
        raise ValueError(
            f"ffn_align={resolved_ffn_align} must be a positive multiple of {used_slices * 16}"
        )
    if config.get("intermediate_size_padded") is not None:
        intermediate_size_padded = int(config["intermediate_size_padded"])
    else:
        intermediate_size_padded = align_up(intermediate_size, resolved_ffn_align)

    if (
        kv_pad_power_of_two is None
        and config.get("kv_padding_a") is not None
        and config.get("kv_padding_b") is not None
    ):
        kv_padding_a = int(config["kv_padding_a"])
        kv_padding_b = int(config["kv_padding_b"])
    elif kv_pad_power_of_two is None and config.get("kv_padding") is not None:
        kv_padding_a = int(config["kv_padding"])
        kv_padding_b = kv_padding_a * kv_slice_count
    else:
        use_pow2 = (
            bool(config.get("kv_pad_power_of_two", True))
            if kv_pad_power_of_two is None
            else bool(kv_pad_power_of_two)
        )
        if use_pow2:
            kv_padding_b = max(KV_MIN_ALIGN, next_power_of_two(hidden_size))
        else:
            kv_padding_b = align_up(hidden_size, KV_MIN_ALIGN)
        kv_padding_a = kv_padding_b // kv_slice_count

    requested_mode = str(kv_mode if kv_mode is not None else config.get("kv_mode", "replicate"))
    if requested_mode not in SUPPORTED_KV_MODES:
        raise ValueError(
            f"unsupported kv_mode={requested_mode!r}; expected one of {SUPPORTED_KV_MODES}"
        )

    if heads_per_group == 1:
        opt_pass_q, opt_slot_kv, opt_pass_to_slot, opt_canon = pack_k_local(
            num_attention_heads, num_key_value_heads, groups
        )
        optimal_k_local = len(opt_slot_kv)
    else:
        opt_pass_q = ()
        opt_slot_kv = ()
        opt_pass_to_slot = ()
        opt_canon = {}
        optimal_k_local = num_key_value_heads

    if requested_mode == "auto":
        resolved_mode = "replicate" if num_key_value_heads == 1 else "k_local"
    else:
        resolved_mode = requested_mode

    if resolved_mode == "k_local":
        if heads_per_group > 1:
            raise ValueError("kv_mode='k_local' is incompatible with heads_per_group > 1")
        if len(opt_pass_q) != attention_passes or heads_per_pass != groups:
            raise ValueError(
                f"kv_mode='k_local' requires attention_passes={len(opt_pass_q)} and "
                f"heads_per_pass={groups}, got {attention_passes} and {heads_per_pass}"
            )
        pass_q_heads = opt_pass_q
        slot_kv = opt_slot_kv
        pass_to_slot = opt_pass_to_slot
        canonical_kv_map = opt_canon
        k_local = len(slot_kv)
        kv_branch_count = k_local
        kv_heads_per_branch = 1
    else:
        seq_rows: list[tuple[int | None, ...]] = []
        for p in range(attention_passes):
            row: list[int | None] = []
            for g in range(heads_per_pass):
                q_id = p * heads_per_pass + g
                row.append(q_id if q_id < num_attention_heads else None)
            seq_rows.append(tuple(row))
        pass_q_heads = tuple(seq_rows)
        slot_kv = ()
        pass_to_slot = tuple(0 for _ in range(attention_passes))
        canonical_kv_map = {}
        k_local = num_key_value_heads
        kv_branch_count = 1
        kv_heads_per_branch = num_key_value_heads

    q_perm = tuple(q for row in pass_q_heads for q in row)

    shared_qo_ffn_bytes = 2 * (
        attention_passes * hidden_size_padded * chunk
        + attention_passes * pass_hidden * (hidden_size_padded // used_slices)
        + 3 * hidden_size_padded * (intermediate_size_padded // used_slices)
    )
    replicate_kv_bytes = 2 * (
        2 * kv_padding_b * (num_key_value_heads * head_dim_padded // kv_slice_count)
    )
    active_kv_bytes = 2 * (
        2 * kv_branch_count * kv_padding_b * (kv_heads_per_branch * head_dim_padded // kv_slice_count)
    )
    weight_bytes_per_slice = shared_qo_ffn_bytes + active_kv_bytes
    weight_mib_per_slice = weight_bytes_per_slice / float(1024 * 1024)
    replicate_weight_mib_per_slice = (shared_qo_ffn_bytes + replicate_kv_bytes) / float(1024 * 1024)
    fits_single_layer_dram = weight_mib_per_slice <= SLICE_DRAM_MIB

    has_qkv_bias = bool(config.get("has_qkv_bias", True))
    has_o_bias = bool(config.get("has_o_bias", False))
    rope_mode = str(config.get("rope_mode", "passthrough"))
    rope_theta = float(config.get("rope_theta", 10000.0))
    decode_attention_length = int(
        config.get("decode_attention_length", config.get("sequence_length", 32))
    )

    return LayoutPlan(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        q_dim=q_dim,
        num_hidden_layers=num_hidden_layers,
        rms_norm_eps=rms_norm_eps,
        has_qkv_bias=has_qkv_bias,
        has_o_bias=has_o_bias,
        rope_mode=rope_mode,
        rope_theta=rope_theta,
        decode_attention_length=decode_attention_length,
        used_slices=used_slices,
        slice_per_head=slice_per_head,
        groups=groups,
        kv_slice_count=kv_slice_count,
        head_dim_padded=head_dim_padded,
        chunk=chunk,
        attention_passes=attention_passes,
        heads_per_pass=heads_per_pass,
        num_attention_heads_padded=num_attention_heads_padded,
        pass_hidden=pass_hidden,
        hidden_size_padded=hidden_size_padded,
        intermediate_size_padded=intermediate_size_padded,
        ffn_align=resolved_ffn_align,
        kv_padding_a=kv_padding_a,
        kv_padding_b=kv_padding_b,
        kv_mode=resolved_mode,
        k_local=k_local,
        optimal_k_local=optimal_k_local,
        kv_branch_count=kv_branch_count,
        kv_heads_per_branch=kv_heads_per_branch,
        pass_q_heads=pass_q_heads,
        slot_kv=slot_kv,
        pass_to_slot=pass_to_slot,
        canonical_kv_map=canonical_kv_map,
        q_perm=q_perm,
        weight_bytes_per_slice=weight_bytes_per_slice,
        weight_mib_per_slice=weight_mib_per_slice,
        replicate_weight_mib_per_slice=replicate_weight_mib_per_slice,
        fits_single_layer_dram=fits_single_layer_dram,
    )
