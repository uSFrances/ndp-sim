"""Generic multi-pass, multi-layer Prefill program JSON generator.

Generates compiler-compatible Prefill program JSON graphs directly from the
verified 40-op baseline (``configs/prefill_layer0_bank2_fused_v2.json``),
supporting arbitrary attention passes, ``replicate`` / ``k_local`` KV layouts,
``head_dim`` split-half padding, balanced FFN K-tiling (``b_k <= 16383``),
``has_qkv_bias=False`` zero-bias widening, and multi-layer residual chaining.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.relayout.sv_v_layout import V_NATIVE_LAYOUT, V_NATIVE_REMAP  # noqa: E402
from frontend.layout_plan import (  # noqa: E402
    DEFAULT_FFN_ALIGN,
    LayoutPlan,
    derive_layout_plan,
    next_power_of_two,
    q_head_to_kv_head,
)
from frontend.paths import DEFAULT_PREFILL_BASELINE  # noqa: E402

DEFAULT_BASELINE_PATH = DEFAULT_PREFILL_BASELINE


PHYSICAL = [
    0, 2, 3, 1, 5, 4, 6, 7, 8, 10, 11, 9, 15, 14,
    12, 13, 16, 17, 19, 18, 20, 21, 23, 22, 26, 24, 25, 27,
]
KV_GROUPS = [PHYSICAL[h * 4:(h + 1) * 4] for h in range(7)]
RING28 = [
    0, 3, 2, 4, 7, 6, 5, 1, 13, 16, 19, 20, 23, 25,
    8, 11, 10, 9, 24, 27, 26, 22, 21, 18, 17, 12, 15, 14,
]
RING4 = [0, 3, 2, 1]

MAX_RING_GEMM_BK = 16383
DEFAULT_FFN_MAX_TILE = (MAX_RING_GEMM_BK // (28 * 64)) * (28 * 64)  # 16128

_ID_REMAP = list(range(26))
_ILV2_REMAP = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 0, 20, 21, 22, 23, 24, 25,
]
_BROADCAST_STAGES = frozenset({
    "attn_rmsnorm_summac",
    "kv_rmsnorm_summac",
    "ffn_rmsnorm_summac",
    "qkt_remote_sum",
})


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _seq_block_bits(seq: int) -> int:
    if seq <= 0 or seq % 32 != 0:
        raise ValueError(f"sequence_length must be a positive multiple of 32, got {seq}")
    return (seq // 8 - 1).bit_length()


def m8n_to_channel_major_remap(n: int, seq: int = 32) -> list[int]:
    """Remap M8_N producer layout into channel-major consumer order."""
    sbits = _seq_block_bits(seq)
    cbits = 0 if n <= 1 else (n - 1).bit_length()
    return (
        [0]
        + list(range(1 + sbits, 1 + sbits + cbits))
        + list(range(1, 1 + sbits))
        + list(range(1 + sbits + cbits, 26))
    )


def k_rope_merge_remap(n: int, seq: int = 32) -> list[int]:
    """Remap RoPE merge M8_N output into native N2_M consumer view."""
    sbits = _seq_block_bits(seq)
    cbits = 0 if n <= 1 else (n - 1).bit_length()
    return (
        [0]
        + list(range(cbits, cbits + sbits))
        + list(range(1, cbits))
        + list(range(cbits + sbits, 26))
    )


def n32_blocks_to_m8n_remap(n: int, seq: int = 32) -> list[int]:
    """Remap multi-block N32 projection output into M8_N for residual add."""
    if n <= 32:
        return list(_ID_REMAP)
    if n % 32 != 0:
        raise ValueError(f"residual projection extent per slice must divide by 32, got {n}")
    sbits = _seq_block_bits(seq)
    bbits = (n // 32 - 1).bit_length()
    return (
        [0, 1, 2, 3, 4]
        + list(range(5 + bbits, 5 + bbits + sbits))
        + list(range(5, 5 + bbits))
        + list(range(5 + bbits + sbits, 26))
    )


def ffn_gemm_out_remap(tile_per_slice: int) -> list[int]:
    """Return FFN gate/up ring GEMM output remapping (blocked64 or blocked32)."""
    if tile_per_slice % 64 == 0:
        return [0, 1, 2, 5, 6, 7, 3, 4] + list(range(8, 26))
    if tile_per_slice % 32 == 0:
        return [0, 1, 2, 5, 6, 3, 4] + list(range(7, 26))
    raise ValueError(f"FFN tile per slice must be a multiple of 32, got {tile_per_slice}")


def ffn_glu_out_remap(tile_per_slice: int) -> list[int]:
    """Return FFN SwiGLU elementwise multiply output remapping into FFN down."""
    if tile_per_slice % 64 == 0:
        return [0, 6, 7, 1, 2, 3, 4, 5] + list(range(8, 26))
    if tile_per_slice % 32 == 0:
        return [0, 5, 6, 1, 2, 3, 4] + list(range(7, 26))
    raise ValueError(f"FFN tile per slice must be a multiple of 32, got {tile_per_slice}")


def compute_ffn_tile_sizes(
    intermediate_size_padded: int,
    used_slices: int = 28,
    max_tile: int | None = None,
) -> list[int]:
    """Split padded FFN intermediate width so every tile satisfies ``b_k <= 16383``.

    Tiles are aligned to ``used_slices * 64`` (preserving ``blocked64`` layout)
    whenever ``intermediate_size_padded`` is divisible by ``used_slices * 64``
    and the tile limit accommodates it; otherwise multiples of ``used_slices * 32``
    are balanced across tiles.
    """
    unit32 = used_slices * 32
    unit64 = used_slices * 64
    if intermediate_size_padded <= 0 or intermediate_size_padded % unit32 != 0:
        raise ValueError(
            f"intermediate_size_padded={intermediate_size_padded} must be a positive multiple of {unit32}"
        )

    if max_tile is None:
        limit = (MAX_RING_GEMM_BK // unit64) * unit64
        if limit < unit32:
            limit = (MAX_RING_GEMM_BK // unit32) * unit32
    else:
        limit = int(max_tile)
    if limit < unit32 or limit > MAX_RING_GEMM_BK or limit % unit32 != 0:
        raise ValueError(
            f"ffn_max_tile={limit} must be in [{unit32}, {MAX_RING_GEMM_BK}] and divisible by {unit32}"
        )

    if intermediate_size_padded <= limit:
        return [intermediate_size_padded]

    # Prefer balanced multiples of unit64 (1792 when used_slices=28) to keep blocked64 clean.
    if intermediate_size_padded % unit64 == 0 and limit >= unit64:
        limit64 = (limit // unit64) * unit64
        total_u64 = intermediate_size_padded // unit64
        num_tiles = max(1, math.ceil(intermediate_size_padded / limit64))
        base = total_u64 // num_tiles
        rem = total_u64 % num_tiles
        tiles = [(base + (1 if i < rem else 0)) * unit64 for i in range(num_tiles)]
        if max(tiles) <= limit and sum(tiles) == intermediate_size_padded:
            return tiles

    # General unit32 split: pair up as unit64 where possible, placing optional single unit32 last.
    total_u32 = intermediate_size_padded // unit32
    num_tiles = max(1, math.ceil(intermediate_size_padded / limit))
    while True:
        pairs = total_u32 // 2
        has_odd = (total_u32 % 2) == 1
        pair_base = pairs // num_tiles
        pair_rem = pairs % num_tiles
        tiles = [(pair_base + (1 if i < pair_rem else 0)) * unit64 for i in range(num_tiles)]
        if has_odd:
            placed = False
            for idx in range(num_tiles - 1, -1, -1):
                if tiles[idx] + unit32 <= limit:
                    tiles[idx] += unit32
                    placed = True
                    break
            if not placed:
                num_tiles += 1
                continue
        if max(tiles) <= limit and min(tiles) >= unit32 and sum(tiles) == intermediate_size_padded:
            return tiles
        num_tiles += 1


def _strip_base_addr(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_base_addr(v) for k, v in obj.items() if k != "base_addr"}
    if isinstance(obj, list):
        return [_strip_base_addr(v) for v in obj]
    return obj


def _set_external_source(
    port: dict[str, Any],
    dtype: str | None = None,
    *,
    dtype_in_source: bool = False,
) -> None:
    if dtype is not None:
        port["dtype"] = dtype
    if dtype is not None and dtype_in_source:
        port["source"] = {"type": "external", "dtype": dtype}
    else:
        port["source"] = {"type": "external"}


def validate_program_graph(program: Mapping[str, Any]) -> None:
    """Validate wiring, bank_interleave parity, and hardware constraints."""
    ops = program["operators"]
    by_id: dict[str, Mapping[str, Any]] = {}
    provenance = program.get("generation_notes", {}).get("operator_provenance", [])
    prov_by_id = {entry["id"]: entry for entry in provenance}

    for idx, op in enumerate(ops):
        op_id = op["id"]
        if op_id in by_id:
            raise ValueError(f"Duplicate operator id {op_id}")
        by_id[op_id] = op
        stage = prov_by_id.get(op_id, {}).get("stage", "")

        out_bi = int(op["output"].get("bank_interleave", 1))
        if out_bi not in (1, 2):
            raise ValueError(f"{op_id} invalid output bank_interleave={out_bi}")

        for port_name, port in op["inputs"].items():
            in_bi = int(port.get("bank_interleave", 1))
            src = port["source"]
            if port_name == "B'" and port.get("dtype") != "fp16":
                raise ValueError(f"{op_id} input B' missing top-level dtype='fp16'")
            if isinstance(src, str):
                if src not in by_id:
                    raise ValueError(f"{op_id}.{port_name} references non-preceding op {src}")
                # Non-broadcast OPERATOR edges must agree on bank_interleave.
                is_broadcast = stage in _BROADCAST_STAGES and port_name == "B"
                if not is_broadcast:
                    src_bi = int(by_id[src]["output"].get("bank_interleave", 1))
                    if in_bi != src_bi:
                        raise ValueError(
                            f"bank_interleave mismatch on {src} (out bi={src_bi}) -> "
                            f"{op_id}.{port_name} (in bi={in_bi})"
                        )
            offsets = port.get("slice_byte_offsets")
            if offsets is not None:
                if len(offsets) != int(program.get("used_slices", 28)):
                    raise ValueError(f"{op_id}.{port_name} slice_byte_offsets length != used_slices")
                for off in offsets:
                    if not isinstance(off, int) or off < 0 or off % 16 != 0:
                        raise ValueError(f"{op_id}.{port_name} invalid slice_byte_offset={off}")


def build_prefill_program(
    config: Mapping[str, object],
    *,
    baseline_path: str | Path | None = None,
    seq_len: int | None = None,
    kv_mode: str | None = None,
    num_layers: int | None = None,
    ffn_align: int = DEFAULT_FFN_ALIGN,
    ffn_max_tile: int | None = None,
    pow2_hidden_slice: bool = False,
    legacy_v7_v_layout: bool = False,
) -> dict[str, Any]:
    """Build a generalized Prefill program JSON dictionary from *config*."""
    cfg = dict(config)
    if seq_len is not None:
        cfg["sequence_length"] = int(seq_len)
    if num_layers is not None:
        cfg["num_hidden_layers"] = int(num_layers)
    seq = int(cfg.get("sequence_length", 32))
    if seq <= 0 or seq % 32 != 0:
        raise ValueError(f"sequence_length must be a positive multiple of 32, got {seq}")

    used_slices = int(cfg.get("used_slices", 28))
    if pow2_hidden_slice and cfg.get("hidden_size_padded") is None:
        raw_hidden = int(cfg["hidden_size"])
        h_slice_pow2 = max(32, next_power_of_two(math.ceil(raw_hidden / used_slices)))
        cfg["hidden_size_padded"] = h_slice_pow2 * used_slices

    plan: LayoutPlan = derive_layout_plan(cfg, ffn_align=ffn_align, kv_mode=kv_mode)
    if plan.used_slices != 28 or plan.slice_per_head != 4 or plan.kv_slice_count != 4:
        raise ValueError(
            "Generic prefill generator currently requires used_slices=28, slice_per_head=4, kv_slice_count=4"
        )
    if plan.heads_per_pass != plan.groups:
        raise ValueError(
            f"Prefill requires heads_per_pass == groups ({plan.groups}), got {plan.heads_per_pass}"
        )

    base_path = Path(baseline_path) if baseline_path is not None else DEFAULT_BASELINE_PATH
    baseline = json.loads(base_path.read_text(encoding="utf-8"))
    base_ops = baseline["operators"]
    if len(base_ops) != 40 or base_ops[0]["type"] != "prefill_remote_summac_fp32MN_fp32MN":
        raise ValueError(f"Expected 40-op fused prefill baseline in {base_path}")

    h_real = plan.hidden_size
    h_pad = plan.hidden_size_padded
    h_slice = h_pad // plan.used_slices
    chunk = plan.chunk
    pass_h = plan.pass_hidden
    kv_a = plan.kv_padding_a
    kv_b = plan.kv_padding_b
    kv_n = plan.kv_heads_per_branch * chunk
    ffn_tiles = compute_ffn_tile_sizes(
        plan.intermediate_size_padded, plan.used_slices, max_tile=ffn_max_tile
    )

    non_pow2_warnings: list[dict[str, Any]] = []
    non_64_ffn_tiles: list[dict[str, Any]] = []

    def _warn_pow2(op_id: str, port: str, extent: int, kind: str) -> None:
        if not _is_pow2(extent):
            non_pow2_warnings.append(
                {"op_id": op_id, "port": port, "extent": extent, "remap_kind": kind}
            )

    ops: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    def clone_op(
        base_idx: int,
        *,
        stage: str,
        layer_idx: int,
        attention_pass: int | None = None,
        kv_slot: int | None = None,
        ffn_tile: int | None = None,
        ffn_tile_width: int | None = None,
        group_scope: str = "shared_28",
    ) -> dict[str, Any]:
        op = _strip_base_addr(copy.deepcopy(base_ops[base_idx]))
        op_id = f"op{len(ops)}"
        op["id"] = op_id
        if "B'" in op["inputs"]:
            op["inputs"]["B'"]["dtype"] = "fp16"
        ops.append(op)
        provenance.append(
            {
                "id": op_id,
                "baseline_id": base_ops[base_idx]["id"],
                "type": op["type"],
                "stage": stage,
                "layer_index": layer_idx,
                "attention_pass": attention_pass,
                "kv_slot": kv_slot,
                "ffn_tile": ffn_tile,
                "ffn_tile_width": ffn_tile_width,
                "group_scope": group_scope,
            }
        )
        return op

    def emit_rmsnorm(
        *,
        base_start: int,
        prefix: str,
        layer_idx: int,
        width_per_slice: int,
        group_scope: str,
        source_op_id: str | None,
        scale_in_bi: int,
        scale_in_remap: list[int],
    ) -> str:
        op_sum = clone_op(base_start, stage=f"{prefix}_summac", layer_idx=layer_idx, group_scope=group_scope)
        op_sum["inputs"]["A"]["shape"] = [1, seq, width_per_slice]
        if source_op_id is None:
            _set_external_source(op_sum["inputs"]["A"])
        else:
            op_sum["inputs"]["A"]["source"] = source_op_id
        op_sum["inputs"]["A"]["bank_interleave"] = 2
        op_sum["inputs"]["A"]["remapping"] = list(_ILV2_REMAP)
        op_sum["inputs"]["B"]["shape"] = [1, 1, 1]
        _set_external_source(op_sum["inputs"]["B"])
        op_sum["output"]["shape"] = [1, 1, seq]

        op_sfu = clone_op(base_start + 1, stage=f"{prefix}_rsqrt", layer_idx=layer_idx, group_scope=group_scope)
        op_sfu["inputs"]["A"]["shape"] = [h_real, 1, seq]
        op_sfu["inputs"]["A"]["source"] = op_sum["id"]
        op_sfu["output"]["shape"] = [1, 1, seq]

        op_mul = clone_op(base_start + 2, stage=f"{prefix}_scale", layer_idx=layer_idx, group_scope=group_scope)
        op_mul["inputs"]["A"]["shape"] = [1, seq, width_per_slice]
        if source_op_id is None:
            _set_external_source(op_mul["inputs"]["A"])
        else:
            op_mul["inputs"]["A"]["source"] = source_op_id
        op_mul["inputs"]["A"]["bank_interleave"] = scale_in_bi
        op_mul["inputs"]["A"]["remapping"] = list(scale_in_remap)
        op_mul["inputs"]["B"]["shape"] = [1, 1, seq]
        op_mul["inputs"]["B"]["source"] = op_sfu["id"]
        op_mul["output"]["shape"] = [1, seq, width_per_slice]

        op_w = clone_op(base_start + 3, stage=f"{prefix}_weight", layer_idx=layer_idx, group_scope=group_scope)
        op_w["inputs"]["A"]["shape"] = [1, 1, width_per_slice]
        _set_external_source(op_w["inputs"]["A"])
        op_w["inputs"]["B"]["shape"] = [1, seq, width_per_slice]
        op_w["inputs"]["B"]["source"] = op_mul["id"]
        op_w["inputs"]["B"]["remapping"] = m8n_to_channel_major_remap(width_per_slice, seq)
        _warn_pow2(op_w["id"], "in.B", width_per_slice, "m8n_to_channel_major")
        op_w["output"]["shape"] = [1, seq, width_per_slice]
        return op_w["id"]

    def emit_neox_rope(
        *,
        base_start: int,
        prefix: str,
        layer_idx: int,
        source_id: str,
        width_per_slice: int,
        attention_pass: int | None,
        kv_slot: int | None,
        group_scope: str,
        merge_remap: list[int],
    ) -> str:
        op_cos = clone_op(
            base_start,
            stage=f"{prefix}_cos",
            layer_idx=layer_idx,
            attention_pass=attention_pass,
            kv_slot=kv_slot,
            group_scope=group_scope,
        )
        op_cos["inputs"]["A"]["shape"] = [1, seq, width_per_slice]
        op_cos["inputs"]["A"]["source"] = source_id
        op_cos["inputs"]["B"]["shape"] = [1, seq, width_per_slice]
        _set_external_source(op_cos["inputs"]["B"])
        op_cos["output"]["shape"] = [1, seq, width_per_slice]

        op_sin = clone_op(
            base_start + 1,
            stage=f"{prefix}_sin",
            layer_idx=layer_idx,
            attention_pass=attention_pass,
            kv_slot=kv_slot,
            group_scope=group_scope,
        )
        op_sin["inputs"]["A"]["shape"] = [1, seq, width_per_slice]
        op_sin["inputs"]["A"]["source"] = source_id
        op_sin["inputs"]["B"]["shape"] = [1, seq, width_per_slice]
        _set_external_source(op_sin["inputs"]["B"])
        op_sin["output"]["shape"] = [1, seq, width_per_slice]
        op_sin["output"]["type"] = "rope_slice_xor2"

        op_merge = clone_op(
            base_start + 2,
            stage=f"{prefix}_merge",
            layer_idx=layer_idx,
            attention_pass=attention_pass,
            kv_slot=kv_slot,
            group_scope=group_scope,
        )
        op_merge["inputs"]["A"]["shape"] = [1, seq, width_per_slice]
        op_merge["inputs"]["A"]["source"] = op_cos["id"]
        op_merge["inputs"]["B"]["shape"] = [1, seq, width_per_slice]
        op_merge["inputs"]["B"]["source"] = op_sin["id"]
        op_merge["output"]["shape"] = [1, seq, width_per_slice]
        op_merge["output"]["remapping"] = list(merge_remap)
        return op_merge["id"]

    prev_layer_out_id: str | None = None

    for layer_idx in range(plan.num_hidden_layers):
        # 1. Shared 28-slice Attention RMSNorm
        attn_norm_id = emit_rmsnorm(
            base_start=0,
            prefix="attn_rmsnorm",
            layer_idx=layer_idx,
            width_per_slice=h_slice,
            group_scope="shared_28",
            source_op_id=prev_layer_out_id,
            scale_in_bi=2 if prev_layer_out_id is not None else 1,
            scale_in_remap=_ILV2_REMAP if prev_layer_out_id is not None else _ID_REMAP,
        )

        # 2. Q projections + bias + NeoX RoPE (P passes)
        q_rope_ids: list[str] = []
        for p in range(plan.attention_passes):
            op_q = clone_op(4, stage="q_proj", layer_idx=layer_idx, attention_pass=p)
            op_q["inputs"]["A"]["shape"] = [h_slice, seq, 1]
            op_q["inputs"]["A"]["source"] = attn_norm_id
            for b_port in ("B", "B'"):
                op_q["inputs"][b_port]["shape"] = [h_pad, 1, chunk]
                _set_external_source(
                    op_q["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_q["output"]["shape"] = [1, seq, chunk]

            op_qb = clone_op(5, stage="q_bias", layer_idx=layer_idx, attention_pass=p)
            op_qb["inputs"]["A"]["shape"] = [1, 1, chunk]
            _set_external_source(op_qb["inputs"]["A"])
            op_qb["inputs"]["B"]["shape"] = [1, seq, chunk]
            op_qb["inputs"]["B"]["source"] = op_q["id"]
            op_qb["output"]["shape"] = [1, seq, chunk]
            op_qb["output"]["remapping"] = m8n_to_channel_major_remap(chunk, seq)
            _warn_pow2(op_qb["id"], "out.D", chunk, "m8n_to_channel_major")

            q_rope_id = emit_neox_rope(
                base_start=6,
                prefix="q_rope",
                layer_idx=layer_idx,
                source_id=op_qb["id"],
                width_per_slice=chunk,
                attention_pass=p,
                kv_slot=None,
                group_scope="shared_28",
                merge_remap=k_rope_merge_remap(chunk, seq),
            )
            _warn_pow2(q_rope_id, "out.D", chunk, "k_rope_merge")
            q_rope_ids.append(q_rope_id)

        # 3. Shared 4-slice KV RMSNorm (always external input across layers for 28->4 boundary)
        kv_norm_id = emit_rmsnorm(
            base_start=9,
            prefix="kv_rmsnorm",
            layer_idx=layer_idx,
            width_per_slice=kv_a,
            group_scope="replicated_kv",
            source_op_id=None,
            scale_in_bi=1,
            scale_in_remap=_ID_REMAP,
        )

        # 4. KV projections + bias + K RoPE (kv_branch_count branches)
        kv_scope = "per_group_kv" if plan.kv_mode == "k_local" else "replicated_kv"
        k_rope_ids: list[str] = []
        v_bias_ids: list[str] = []
        for s_idx in range(plan.kv_branch_count):
            op_k = clone_op(
                13, stage="k_proj", layer_idx=layer_idx, kv_slot=s_idx, group_scope=kv_scope
            )
            op_k["inputs"]["A"]["shape"] = [kv_a, seq, 1]
            op_k["inputs"]["A"]["source"] = kv_norm_id
            for b_port in ("B", "B'"):
                op_k["inputs"][b_port]["shape"] = [kv_b, 1, kv_n]
                _set_external_source(
                    op_k["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_k["output"]["shape"] = [1, seq, kv_n]

            op_kb = clone_op(
                14, stage="k_bias", layer_idx=layer_idx, kv_slot=s_idx, group_scope=kv_scope
            )
            op_kb["inputs"]["A"]["shape"] = [1, 1, kv_n]
            _set_external_source(op_kb["inputs"]["A"])
            op_kb["inputs"]["B"]["shape"] = [1, seq, kv_n]
            op_kb["inputs"]["B"]["source"] = op_k["id"]
            op_kb["output"]["shape"] = [1, seq, kv_n]
            op_kb["output"]["remapping"] = m8n_to_channel_major_remap(kv_n, seq)
            _warn_pow2(op_kb["id"], "out.D", kv_n, "m8n_to_channel_major")

            op_v = clone_op(
                15, stage="v_proj", layer_idx=layer_idx, kv_slot=s_idx, group_scope=kv_scope
            )
            op_v["inputs"]["A"]["shape"] = [kv_a, seq, 1]
            op_v["inputs"]["A"]["source"] = kv_norm_id
            for b_port in ("B", "B'"):
                op_v["inputs"][b_port]["shape"] = [kv_b, 1, kv_n]
                _set_external_source(
                    op_v["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_v["output"]["shape"] = [1, seq, kv_n]

            op_vb = clone_op(
                16, stage="v_bias", layer_idx=layer_idx, kv_slot=s_idx, group_scope=kv_scope
            )
            op_vb["inputs"]["A"]["shape"] = [1, 1, kv_n]
            _set_external_source(op_vb["inputs"]["A"])
            op_vb["inputs"]["B"]["shape"] = [1, seq, kv_n]
            op_vb["inputs"]["B"]["source"] = op_v["id"]
            op_vb["output"]["shape"] = [1, seq, kv_n]
            op_vb["output"]["remapping"] = (
                list(_ID_REMAP) if legacy_v7_v_layout else list(V_NATIVE_REMAP)
            )
            v_bias_ids.append(op_vb["id"])

            k_rope_id = emit_neox_rope(
                base_start=17,
                prefix="k_rope",
                layer_idx=layer_idx,
                source_id=op_kb["id"],
                width_per_slice=kv_n,
                attention_pass=None,
                kv_slot=s_idx,
                group_scope=kv_scope,
                merge_remap=k_rope_merge_remap(kv_n, seq),
            )
            _warn_pow2(k_rope_id, "out.D", kv_n, "k_rope_merge")
            k_rope_ids.append(k_rope_id)

        # 5. Attention + Output projection partial (P passes)
        out_proj_ids: list[str] = []
        for p in range(plan.attention_passes):
            slot = plan.pass_to_slot[p]
            slice_offsets: list[int] | None = None
            if plan.kv_mode == "replicate" and plan.num_key_value_heads > 1:
                head_block_bytes = chunk * seq * 2
                slice_offsets = [0] * plan.used_slices
                for logical, sid in enumerate(PHYSICAL):
                    g = logical // plan.slice_per_head
                    q_id = plan.pass_q_heads[p][g]
                    kh = (
                        0
                        if q_id is None
                        else q_head_to_kv_head(
                            q_id, plan.num_attention_heads, plan.num_key_value_heads
                        )
                    )
                    slice_offsets[sid] = head_block_bytes * kh

            op_qkt = clone_op(
                20, stage="qkt", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_qkt["inputs"]["A"]["shape"] = [seq, 1, chunk]
            op_qkt["inputs"]["A"]["source"] = q_rope_ids[p]
            for b_port in ("B", "B'"):
                op_qkt["inputs"][b_port]["shape"] = [1, seq, chunk]
                op_qkt["inputs"][b_port]["source"] = k_rope_ids[slot]
                if slice_offsets is not None:
                    op_qkt["inputs"][b_port]["slice_byte_offsets"] = list(slice_offsets)
            op_qkt["output"]["shape"] = [1, seq, seq]

            op_qsum = clone_op(
                21, stage="qkt_remote_sum", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_qsum["inputs"]["A"]["shape"] = [1, seq * seq, plan.slice_per_head]
            op_qsum["inputs"]["A"]["source"] = op_qkt["id"]
            op_qsum["inputs"]["B"]["shape"] = [1, 1, 1]
            _set_external_source(op_qsum["inputs"]["B"])
            op_qsum["output"]["shape"] = [1, 1, seq * seq]

            op_mac = clone_op(
                22, stage="attn_scale_mask", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_mac["inputs"]["A"]["shape"] = [1, seq, seq]
            op_mac["inputs"]["A"]["source"] = op_qsum["id"]
            op_mac["inputs"]["C"]["shape"] = [1, seq, seq]
            _set_external_source(op_mac["inputs"]["C"])
            op_mac["output"]["shape"] = [1, seq, seq]

            op_max = clone_op(
                23, stage="attn_max", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_max["inputs"]["A"]["shape"] = [1, seq, seq]
            op_max["inputs"]["A"]["source"] = op_mac["id"]
            op_max["output"]["shape"] = [1, 1, seq]

            op_sub = clone_op(
                24, stage="attn_sub_exp", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_sub["inputs"]["A"]["shape"] = [1, seq, seq]
            op_sub["inputs"]["A"]["source"] = op_mac["id"]
            op_sub["inputs"]["B"]["shape"] = [1, 1, seq]
            op_sub["inputs"]["B"]["source"] = op_max["id"]
            op_sub["output"]["shape"] = [1, seq, seq]

            op_srec = clone_op(
                25, stage="attn_sum_rec", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_srec["inputs"]["A"]["shape"] = [1, seq, seq]
            op_srec["inputs"]["A"]["source"] = op_sub["id"]
            op_srec["output"]["shape"] = [1, 1, seq]

            op_prob = clone_op(
                26, stage="attn_prob", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_prob["inputs"]["A"]["shape"] = [1, seq, seq]
            op_prob["inputs"]["A"]["source"] = op_sub["id"]
            op_prob["inputs"]["B"]["shape"] = [1, 1, seq]
            op_prob["inputs"]["B"]["source"] = op_srec["id"]
            op_prob["output"]["shape"] = [1, seq, seq]

            op_sv = clone_op(
                27, stage="sv", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_sv["inputs"]["A"]["shape"] = [seq, 1, seq]
            op_sv["inputs"]["A"]["source"] = op_prob["id"]
            for b_port in ("B", "B'"):
                op_sv["inputs"][b_port]["shape"] = [1, chunk, seq]
                op_sv["inputs"][b_port]["source"] = v_bias_ids[slot]
                if slice_offsets is not None:
                    op_sv["inputs"][b_port]["slice_byte_offsets"] = list(slice_offsets)
            op_sv["output"]["shape"] = [1, seq, chunk]

            op_out = clone_op(
                28, stage="out_proj", layer_idx=layer_idx, attention_pass=p, kv_slot=slot
            )
            op_out["inputs"]["A"]["shape"] = [chunk, seq, 1]
            op_out["inputs"]["A"]["source"] = op_sv["id"]
            for b_port in ("B", "B'"):
                op_out["inputs"][b_port]["shape"] = [pass_h, 1, h_slice]
                _set_external_source(
                    op_out["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_out["output"]["shape"] = [1, seq, h_slice]
            out_proj_ids.append(op_out["id"])

        # 6. Attention residual add chain
        attn_res_id: str | None = None
        for p in range(plan.attention_passes):
            is_last_pass = p == (plan.attention_passes - 1)
            op_res = clone_op(29, stage="attn_residual_add", layer_idx=layer_idx, attention_pass=p)
            op_res["inputs"]["A"]["shape"] = [1, seq, h_slice]
            if p == 0:
                if prev_layer_out_id is None:
                    _set_external_source(op_res["inputs"]["A"])
                    op_res["inputs"]["A"]["bank_interleave"] = 1
                    op_res["inputs"]["A"]["remapping"] = list(_ID_REMAP)
                else:
                    op_res["inputs"]["A"]["source"] = prev_layer_out_id
                    op_res["inputs"]["A"]["bank_interleave"] = 2
                    op_res["inputs"]["A"]["remapping"] = list(_ILV2_REMAP)
            else:
                op_res["inputs"]["A"]["source"] = attn_res_id
                op_res["inputs"]["A"]["bank_interleave"] = 1
                op_res["inputs"]["A"]["remapping"] = list(_ID_REMAP)

            op_res["inputs"]["B"]["shape"] = [1, seq, h_slice]
            op_res["inputs"]["B"]["source"] = out_proj_ids[p]
            op_res["inputs"]["B"]["bank_interleave"] = 1
            op_res["inputs"]["B"]["remapping"] = n32_blocks_to_m8n_remap(h_slice, seq)
            if h_slice > 32:
                _warn_pow2(op_res["id"], "in.B", h_slice // 32, "n32_blocks_to_m8n")

            op_res["output"]["shape"] = [1, seq, h_slice]
            op_res["output"]["bank_interleave"] = 2 if is_last_pass else 1
            op_res["output"]["remapping"] = list(_ILV2_REMAP if is_last_pass else _ID_REMAP)
            attn_res_id = op_res["id"]

        assert attn_res_id is not None

        # 7. FFN RMSNorm
        ffn_norm_id = emit_rmsnorm(
            base_start=30,
            prefix="ffn_rmsnorm",
            layer_idx=layer_idx,
            width_per_slice=h_slice,
            group_scope="shared_28",
            source_op_id=attn_res_id,
            scale_in_bi=2,
            scale_in_remap=_ILV2_REMAP,
        )

        # 8. FFN SwiGLU (T K-tiles, each strictly <= 16383)
        ffn_down_ids: list[str] = []
        for t_idx, tile_w in enumerate(ffn_tiles):
            tile_slice = tile_w // plan.used_slices
            if tile_slice % 64 != 0:
                non_64_ffn_tiles.append(
                    {"layer_index": layer_idx, "ffn_tile": t_idx, "tile_width": tile_w, "tile_slice": tile_slice}
                )
            gate_out_remap = ffn_gemm_out_remap(tile_slice)
            glu_out_remap = ffn_glu_out_remap(tile_slice)

            op_gate = clone_op(
                34, stage="ffn_gate", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_gate["inputs"]["A"]["shape"] = [h_slice, seq, 1]
            op_gate["inputs"]["A"]["source"] = ffn_norm_id
            for b_port in ("B", "B'"):
                op_gate["inputs"][b_port]["shape"] = [h_pad, 1, tile_slice]
                _set_external_source(
                    op_gate["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_gate["output"]["shape"] = [1, seq, tile_slice]
            op_gate["output"]["remapping"] = list(gate_out_remap)

            op_up = clone_op(
                35, stage="ffn_up", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_up["inputs"]["A"]["shape"] = [h_slice, seq, 1]
            op_up["inputs"]["A"]["source"] = ffn_norm_id
            for b_port in ("B", "B'"):
                op_up["inputs"][b_port]["shape"] = [h_pad, 1, tile_slice]
                _set_external_source(
                    op_up["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_up["output"]["shape"] = [1, seq, tile_slice]
            op_up["output"]["remapping"] = list(gate_out_remap)

            op_silu = clone_op(
                36, stage="ffn_silu", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_silu["inputs"]["A"]["shape"] = [1, seq, tile_slice]
            op_silu["inputs"]["A"]["source"] = op_gate["id"]
            op_silu["output"]["shape"] = [1, seq, tile_slice]

            op_glu = clone_op(
                37, stage="ffn_glu", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_glu["inputs"]["A"]["shape"] = [1, seq, tile_slice]
            op_glu["inputs"]["A"]["source"] = op_silu["id"]
            op_glu["inputs"]["B"]["shape"] = [1, seq, tile_slice]
            op_glu["inputs"]["B"]["source"] = op_up["id"]
            op_glu["output"]["shape"] = [1, seq, tile_slice]
            op_glu["output"]["remapping"] = list(glu_out_remap)

            op_down = clone_op(
                38, stage="ffn_down", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_down["inputs"]["A"]["shape"] = [tile_slice, seq, 1]
            op_down["inputs"]["A"]["source"] = op_glu["id"]
            for b_port in ("B", "B'"):
                op_down["inputs"][b_port]["shape"] = [tile_w, 1, h_slice]
                _set_external_source(
                    op_down["inputs"][b_port], dtype="fp16", dtype_in_source=(b_port == "B'")
                )
            op_down["output"]["shape"] = [1, seq, h_slice]
            ffn_down_ids.append(op_down["id"])

        # 9. FFN residual add chain
        ffn_res_id: str | None = None
        is_last_layer = layer_idx == (plan.num_hidden_layers - 1)
        for t_idx, tile_w in enumerate(ffn_tiles):
            is_last_tile = t_idx == (len(ffn_tiles) - 1)
            need_ilv2 = is_last_tile and (not is_last_layer)
            op_fres = clone_op(
                39, stage="ffn_residual_add", layer_idx=layer_idx, ffn_tile=t_idx, ffn_tile_width=tile_w
            )
            op_fres["inputs"]["A"]["shape"] = [1, seq, h_slice]
            if t_idx == 0:
                op_fres["inputs"]["A"]["source"] = attn_res_id
                op_fres["inputs"]["A"]["bank_interleave"] = 2
                op_fres["inputs"]["A"]["remapping"] = list(_ILV2_REMAP)
            else:
                op_fres["inputs"]["A"]["source"] = ffn_res_id
                op_fres["inputs"]["A"]["bank_interleave"] = 1
                op_fres["inputs"]["A"]["remapping"] = list(_ID_REMAP)

            op_fres["inputs"]["B"]["shape"] = [1, seq, h_slice]
            op_fres["inputs"]["B"]["source"] = ffn_down_ids[t_idx]
            op_fres["inputs"]["B"]["bank_interleave"] = 1
            op_fres["inputs"]["B"]["remapping"] = n32_blocks_to_m8n_remap(h_slice, seq)
            if h_slice > 32:
                _warn_pow2(op_fres["id"], "in.B", h_slice // 32, "n32_blocks_to_m8n")

            op_fres["output"]["shape"] = [1, seq, h_slice]
            op_fres["output"]["bank_interleave"] = 2 if need_ilv2 else 1
            op_fres["output"]["remapping"] = list(_ILV2_REMAP if need_ilv2 else _ID_REMAP)
            ffn_res_id = op_fres["id"]

        prev_layer_out_id = ffn_res_id

    program = {
        "params": {
            "hidden_size": h_real,
            "hidden_size_padded": h_pad,
            "intermediate_size": plan.intermediate_size,
            "intermediate_size_padded": plan.intermediate_size_padded,
            "num_attention_heads": plan.num_attention_heads,
            "num_attention_heads_padded": plan.num_attention_heads_padded,
            "num_key_value_heads": plan.num_key_value_heads,
            "head_dim": plan.head_dim,
            "head_dim_padded": plan.head_dim_padded,
            "num_hidden_layers": plan.num_hidden_layers,
            "sequence_length": seq,
            "slice_per_head": plan.slice_per_head,
            "used_slices": plan.used_slices,
            "kv_padding_a": kv_a,
            "kv_padding_b": kv_b,
            "attention_passes": plan.attention_passes,
            "heads_per_pass": plan.heads_per_pass,
            "pass_hidden_size": pass_h,
            "rms_norm_eps": plan.rms_norm_eps,
            "target_op": "all",
        },
        "used_slices": plan.used_slices,
        "operators": ops,
        "generation_notes": {
            "baseline": str(base_path),
            "layout_plan": plan.to_manifest_dict(),
            "ffn_tiles": list(ffn_tiles),
            "has_qkv_bias": plan.has_qkv_bias,
            "zero_qkv_bias_placeholders": not plan.has_qkv_bias,
            "kv_mode": plan.kv_mode,
            "v_layout": "legacy_v7_N8_M" if legacy_v7_v_layout else V_NATIVE_LAYOUT,
            "qkt_zero_padding": "hardware_padding_enable",
            "inter_layer_kv_rmsnorm_external": plan.num_hidden_layers > 1,
            "non_power_of_two_remapping_ops": non_pow2_warnings,
            "non_64_aligned_ffn_tiles": non_64_ffn_tiles,
            "operator_provenance": provenance,
        },
    }
    validate_program_graph(program)
    return program


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Model/NDP config JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Destination program JSON path")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--kv-mode", choices=("replicate", "k_local", "auto"), default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--ffn-align", type=int, default=DEFAULT_FFN_ALIGN)
    parser.add_argument("--ffn-max-tile", type=int, default=None)
    parser.add_argument("--pow2-hidden-slice", action="store_true")
    parser.add_argument("--legacy-v7-v-layout", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    program = build_prefill_program(
        config,
        baseline_path=args.baseline,
        seq_len=args.seq_len,
        kv_mode=args.kv_mode,
        num_layers=args.num_layers,
        ffn_align=args.ffn_align,
        ffn_max_tile=args.ffn_max_tile,
        pow2_hidden_slice=args.pow2_hidden_slice,
        legacy_v7_v_layout=args.legacy_v7_v_layout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(program, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
