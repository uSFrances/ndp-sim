"""Generate the Decode program JSON from the Golden manifest.

Reads ``python_golden_decode/manifest.json`` and produces a
``layer0_decode.json`` whose structure mirrors the Prefill
``layer0_0610_remapped.json``: each Golden instance becomes an
operator entry with correct source references (branches/merges)
and prefill-compatible shape macros.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.decode_ops import decode_padded_dims, load_decode_config  # noqa: E402
from frontend.layout_plan import LayoutPlan, derive_layout_plan, is_multi_pass_config  # noqa: E402
from frontend.paths import EXECPLAN_DIR, MODEL_CONFIGS_DIR  # noqa: E402


BASE_DIR = REPO_ROOT

# ---------------------------------------------------------------------------
# Hardcoded dataflow: for each of the 43 decode layer operators,
# (op_index, port) → source operator id or "external".
# Built from the prefill ``layer0_0610_remapped.json`` dataflow.
# ---------------------------------------------------------------------------
_HID = "hidden_size_padded//used_slices"
_HID_FULL = "hidden_size_padded"
_HID_NORM = "hidden_size"
_INT = "intermediate_size//used_slices"
_INT_FULL = "intermediate_size"
_USL = "used_slices"
_SEQ = "sequence_length"
_HD_SLICE = "head_dim//slice_per_head"
_HD = "head_dim"
_NH = "num_attention_heads_padded"
_SPH = "slice_per_head"
_ATN_SLICE = "decode_attention_length//slice_per_head"
_ATN = "decode_attention_length"
_HG = "heads_per_group"
_TWO_ATTN = "heads_per_group*decode_attention_length"
_TWO_CHUNK = "2*(head_dim//slice_per_head)"
_PASS_HID = "heads_per_pass*head_dim"

# KV padding macros (matching prefill: 4-slice K/V with kv_padding)
_KV_PAD_A = "kv_padding_a"   # 512 full-size (256 small-size)
_KV_PAD_B = "kv_padding_b"   # 2048 full-size (1024 small-size)
_KV_N = "num_key_value_heads*head_dim//kv_slice_count"

# GEMV B/B' port helper — prefill convention: [K, 1, N_slice], bank_interleave=2
_GEMV_REMAP = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 20, 21, 22, 23, 24, 25]
def _gemv_b(shape: list[Any], source: str = "ext") -> dict[str, Any]:
    return {"shape": shape, "dtype": "fp16", "bank_interleave": 2, "remapping": list(_GEMV_REMAP), "source": source}

def _gemv_bp(shape: list[Any], source: str = "ext") -> dict[str, Any]:
    return {"shape": shape, "dtype": "fp16", "bank_interleave": 2, "remapping": list(_GEMV_REMAP), "source": source}

def _gemv_local_b(shape: list[Any], source: str = "ext") -> dict[str, Any]:
    return {"shape": shape, "dtype": "fp16", "bank_interleave": 2, "remapping": list(_GEMV_REMAP), "source": source}

# ---------------------------------------------------------------------------
# 43-op decode layer: shape definitions and source references
# ---------------------------------------------------------------------------
_DECODE_LAYOUT: list[dict[str, Any]] = [
    # op0  summac (RMS norm part 1) — external hidden input
    {
        "id": "op0", "type": "decode_summac_fp32N_fp32N",
        "inputs": {"A": {"shape": [1, 1, _HID], "source": "ext"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op1  remote_sum (RMS norm part 2) — only slice 0
    {
        "id": "op1", "type": "decode_remote_sum_fp32N_fp32N",
        "used_slices_mask": "0b1",
        "inputs": {"A": {"shape": [1, _USL, 1], "type": "slice0", "source": "op0"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op2  mac_SFU (RMS norm part 3)
    {
        "id": "op2", "type": "decode_mac_SFU_fp32N_fp32N",
        "inputs": {"A": {"shape": [_HID_NORM, 1, 1], "type": "slice0", "source": "op1"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op3  mul_scale (RMS norm apply — A=external hidden, B=op2 scale)
    {
        "id": "op3", "type": "decode_mul_fp32N_fp32_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "ext"},
            "B": {"shape": [1, 1, 1], "source": "op2"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
    # op4  mul_cast (RMS norm → fp16 — A=external scale, B=op3)
    {
        "id": "op4", "type": "decode_mul_fp32N_fp32N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "ext"},
            "B": {"shape": [1, 1, _HID], "source": "op3"},
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op5  gemv_ring (Q projection) — prefill: A=[K_slice,1,1], B=[K,1,N_slice]
    {
        "id": "op5", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_HID, 1, 1], "dtype": "fp16", "source": "op4"},
            "B": _gemv_b([_HID_FULL, 1, _HID]),
            "B'": _gemv_bp([_HID_FULL, 1, _HID]),
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op6  add residual (Q + residual) — A=fp16 from op5, B=fp32 external
    {
        "id": "op6", "type": "decode_add_fp16N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "dtype": "fp16", "source": "op5"},
            "B": {"shape": [1, 1, _HID], "source": "ext"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
    # op7  RoPE cos mul (A←op6, B←external cos)
    {
        "id": "op7", "type": "decode_mul_fp32N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "op6"},
            "B": {"shape": [1, 1, _HID], "source": "ext"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
    # op8  RoPE sin mul (A←op6, B←external sin_rot — prefill style,
    #       output routed via rope_slice_xor2 for half-swap at op9 ADD)
    {
        "id": "op8", "type": "decode_mul_fp32N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "op6"},
            "B": {"shape": [1, 1, _HID], "source": "ext"},
        },
        "output": {"shape": [1, 1, _HID], "type": "rope_slice_xor2"},
    },
    # op9  RoPE merge add (A←op7, B←op8)
    {
        "id": "op9", "type": "decode_add_fp32N_fp32N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "op7"},
            "B": {"shape": [1, 1, _HID], "source": "op8"},
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op10 summac (KV RMS norm part 1) — external kv input, kv_padding_a
    {
        "id": "op10", "type": "decode_summac_fp32N_fp32N",
        "inputs": {"A": {"shape": [1, 1, _KV_PAD_A], "source": "ext"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op11 remote_sum (KV RMS norm part 2) — only slice 0, KV uses slice_per_head
    {
        "id": "op11", "type": "decode_remote_sum_fp32N_fp32N",
        "used_slices_mask": "0b1",
        "inputs": {"A": {"shape": [1, _SPH, 1], "type": "slice0", "source": "op10"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op12 mac_SFU (KV RMS norm part 3)
    {
        "id": "op12", "type": "decode_mac_SFU_fp32N_fp32N",
        "inputs": {"A": {"shape": [_HID_NORM, 1, 1], "type": "slice0", "source": "op11"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op13 mul_scale (KV RMS norm apply — A=external kv, B=op12) kv_padding_a
    {
        "id": "op13", "type": "decode_mul_fp32N_fp32_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_PAD_A], "source": "ext"},
            "B": {"shape": [1, 1, 1], "source": "op12"},
        },
        "output": {"shape": [1, 1, _KV_PAD_A]},
    },
    # op14 mul_cast (KV → fp16 — A=external scale, B=op13) kv_padding_a
    {
        "id": "op14", "type": "decode_mul_fp32N_fp32N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_PAD_A], "source": "ext"},
            "B": {"shape": [1, 1, _KV_PAD_A], "source": "op13"},
        },
        "output": {"shape": [1, 1, _KV_PAD_A], "dtype": "fp16"},
    },
    # op15 gemv_ring (K projection) — kv_padding: A=[kv_padding_a,1,1], B=[kv_padding_b,1,kv_n]
    {
        "id": "op15", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_KV_PAD_A, 1, 1], "dtype": "fp16", "source": "op14"},
            "B": _gemv_b([_KV_PAD_B, 1, _KV_N]),
            "B'": _gemv_bp([_KV_PAD_B, 1, _KV_N]),
        },
        "output": {"shape": [1, 1, _KV_N], "dtype": "fp16"},
    },
    # op16 add residual (K + residual) — A=fp16 from op15, B=fp32 external
    {
        "id": "op16", "type": "decode_add_fp16N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_N], "dtype": "fp16", "source": "op15"},
            "B": {"shape": [1, 1, _KV_N], "source": "ext"},
        },
        "output": {"shape": [1, 1, _KV_N]},
    },
    # op17 RoPE cos mul (K) — KV_N
    {
        "id": "op17", "type": "decode_mul_fp32N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_N], "source": "op16"},
            "B": {"shape": [1, 1, _KV_N], "source": "ext"},
        },
        "output": {"shape": [1, 1, _KV_N]},
    },
    # op18 RoPE sin mul (K) — KV_N, prefill style, output routed via rope_slice_xor2
    {
        "id": "op18", "type": "decode_mul_fp32N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_N], "source": "op16"},
            "B": {"shape": [1, 1, _KV_N], "source": "ext"},
        },
        "output": {"shape": [1, 1, _KV_N], "type": "rope_slice_xor2"},
    },
    # op19 RoPE merge add (K) — KV_N
    {
        "id": "op19", "type": "decode_add_fp32N_fp32N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_N], "source": "op17"},
            "B": {"shape": [1, 1, _KV_N], "source": "op18"},
        },
        "output": {"shape": [1, 1, _KV_N], "dtype": "fp16"},
    },
    # op20 gemv_ring (V projection) — kv_padding same as K
    {
        "id": "op20", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_KV_PAD_A, 1, 1], "dtype": "fp16", "source": "op14"},
            "B": _gemv_b([_KV_PAD_B, 1, _KV_N]),
            "B'": _gemv_bp([_KV_PAD_B, 1, _KV_N]),
        },
        "output": {"shape": [1, 1, _KV_N], "dtype": "fp16"},
    },
    # op21 add residual (V) — A=external residual, B=fp16 from op20
    {
        "id": "op21", "type": "decode_add_fp32N_fp16N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _KV_N], "source": "ext"},
            "B": {"shape": [1, 1, _KV_N], "dtype": "fp16", "source": "op20"},
        },
        "output": {"shape": [1, 1, _KV_N], "dtype": "fp16"},
    },
    # op22 gemv_local (QK^T — A=Q from op9, B/B'=K **cache** from external)
    # Decode: Q is current token (vector), K cache has attention_length positions.
    # op19 only produces K for the *current* token → stored to cache externally.
    # op22 reads the full K cache (external), NOT op19.
    {
        "id": "op22", "type": "decode_gemv_local_qkt",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [1, 1, "num_key_value_heads*head_dim//slice_per_head"], "dtype": "fp16", "source": "op9"},
            "B": _gemv_local_b([1, _TWO_ATTN, _HD_SLICE]),
            "B'": _gemv_local_b([1, _TWO_ATTN, _HD_SLICE]),
        },
        "output": {"shape": [1, 1, _TWO_ATTN]},
    },
    # op23 remote_sum (QK^T aggregation) — four slices per group, two heads
    {
        "id": "op23", "type": "prefill_remote_sum_4slice_fp32MN_fp32MN",
        "used_slices_mask": _USL,
        "inputs": {"A": {"shape": [1, _TWO_ATTN, 4], "source": "op22"}},
        "output": {"shape": [1, 1, _TWO_ATTN]},
    },
    # op24 mac (scores * scale + mask) — two heads concatenated as one vector
    {
        "id": "op24", "type": "decode_mac_fp32N_fp32N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _TWO_ATTN], "type": "slice4",
                  "remapping": list(range(26)), "source": "op23"},
            "C": {"shape": [1, 1, _TWO_ATTN],
                  "remapping": list(range(26)), "source": "ext"},
        },
        "output": {"shape": [1, 1, _TWO_ATTN]},
    },
    # op25 max: two independent heads, shape [heads_per_group, attention_length]
    {
        "id": "op25", "type": "decode_max_fp32N_fp32N",
        "inputs": {"A": {"shape": [1, _HG, _ATN], "source": "op24"}},
        "output": {"shape": [1, _HG, 1]},
    },
    # op26 sub_SFU (scores - per-head max)
    {
        "id": "op26", "type": "decode_sub_SFU_fp32N_fp32_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _TWO_ATTN], "source": "op24"},
            "B": {"shape": [1, _HG, 1], "source": "op25"},
        },
        "output": {"shape": [1, 1, _TWO_ATTN]},
    },
    # op27 sum_rec: two independent heads
    {
        "id": "op27", "type": "decode_sum_rec_fp32N_fp32N",
        "inputs": {"A": {"shape": [1, _HG, _ATN], "source": "op26"}},
        "output": {"shape": [1, _HG, 1]},
    },
    # op28 mul_softmax (exp * reciprocal per head)
    {
        "id": "op28", "type": "decode_mul_fp32N_fp32_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _TWO_ATTN], "source": "op26"},
            "B": {"shape": [1, _HG, 1], "source": "op27"},
        },
        "output": {"shape": [1, 1, _TWO_ATTN], "dtype": "fp16"},
    },
    # op29 gemv_local (SV — two heads concatenated)
    {
        "id": "op29", "type": "decode_gemv_local",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [1, 1, _TWO_ATTN], "dtype": "fp16", "source": "op28"},
            "B": _gemv_local_b([1, _TWO_ATTN, _HD_SLICE]),
            "B'": _gemv_local_b([1, _TWO_ATTN, _HD_SLICE]),
        },
        "output": {"shape": [1, 1, _TWO_ATTN], "dtype": "fp16"},
    },
    # op30 gemv_ring (output projection) — 28-slice, A per-slice = hidden_size//used_slices
    {
        "id": "op30", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_HID, 1, 1], "dtype": "fp16", "source": "op29"},
            "B": _gemv_b([_HID_FULL, 1, _HID]),
            "B'": _gemv_bp([_HID_FULL, 1, _HID]),
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op31 add residual (output + residual — A=external residual, B=op30)
    {
        "id": "op31", "type": "decode_add_fp32N_fp16N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "ext"},
            "B": {"shape": [1, 1, _HID], "dtype": "fp16", "source": "op30"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
    # op32 summac (FFN RMS norm part 1 — A←op31)
    {
        "id": "op32", "type": "decode_summac_fp32N_fp32N",
        "inputs": {"A": {"shape": [1, 1, _HID], "source": "op31"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op33 remote_sum (FFN RMS norm part 2) — only slice 0
    {
        "id": "op33", "type": "decode_remote_sum_fp32N_fp32N",
        "used_slices_mask": "0b1",
        "inputs": {"A": {"shape": [1, _USL, 1], "type": "slice0", "source": "op32"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op34 mac_SFU (FFN RMS norm part 3)
    {
        "id": "op34", "type": "decode_mac_SFU_fp32N_fp32N",
        "inputs": {"A": {"shape": [_HID_NORM, 1, 1], "type": "slice0", "source": "op33"}},
        "output": {"shape": [1, 1, 1]},
    },
    # op35 mul_scale (FFN RMS apply — A←op31, B←op34)
    {
        "id": "op35", "type": "decode_mul_fp32N_fp32_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "op31"},
            "B": {"shape": [1, 1, 1], "source": "op34"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
    # op36 mul_cast (FFN → fp16 — A=external scale, B=op35)
    {
        "id": "op36", "type": "decode_mul_fp32N_fp32N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "ext"},
            "B": {"shape": [1, 1, _HID], "source": "op35"},
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op37 gemv_ring (FFN gate) — prefill: B=[hidden_size,1,intermediate//slices]
    {
        "id": "op37", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_HID, 1, 1], "dtype": "fp16", "source": "op36"},
            "B": _gemv_b([_HID_FULL, 1, _INT]),
            "B'": _gemv_bp([_HID_FULL, 1, _INT]),
        },
        "output": {"shape": [1, 1, _INT], "dtype": "fp16"},
    },
    # op38 gemv_ring (FFN up — same input as op37)
    {
        "id": "op38", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_HID, 1, 1], "dtype": "fp16", "source": "op36"},
            "B": _gemv_b([_HID_FULL, 1, _INT]),
            "B'": _gemv_bp([_HID_FULL, 1, _INT]),
        },
        "output": {"shape": [1, 1, _INT], "dtype": "fp16"},
    },
    # op39 silu (gate activation)
    {
        "id": "op39", "type": "decode_silu_fp16N_fp32N",
        "inputs": {"A": {"shape": [1, 1, _INT], "dtype": "fp16", "source": "op37"}},
        "output": {"shape": [1, 1, _INT]},
    },
    # op40 mul (silu(gate) * up — A←op39, B←op38)
    {
        "id": "op40", "type": "decode_mul_fp32N_fp16N_fp16N",
        "inputs": {
            "A": {"shape": [1, 1, _INT], "source": "op39"},
            "B": {"shape": [1, 1, _INT], "dtype": "fp16", "source": "op38"},
        },
        "output": {"shape": [1, 1, _INT], "dtype": "fp16"},
    },
    # op41 gemv_ring (FFN output) — prefill: B=[intermediate,1,hidden//slices]
    {
        "id": "op41", "type": "decode_gemv_ring",
        "used_slices_mask": _USL,
        "inputs": {
            "A": {"shape": [_INT, 1, 1], "dtype": "fp16", "source": "op40"},
            "B": _gemv_b([_INT_FULL, 1, _HID]),
            "B'": _gemv_bp([_INT_FULL, 1, _HID]),
        },
        "output": {"shape": [1, 1, _HID], "dtype": "fp16"},
    },
    # op42 add residual (FFN output + residual — A←op31, B←op41)
    {
        "id": "op42", "type": "decode_add_fp32N_fp16N_fp32N",
        "inputs": {
            "A": {"shape": [1, 1, _HID], "source": "op31"},
            "B": {"shape": [1, 1, _HID], "dtype": "fp16", "source": "op41"},
        },
        "output": {"shape": [1, 1, _HID]},
    },
]


def _compact_inline_arrays(json_text: str) -> str:
    """Collapse small integer-only arrays onto a single line."""
    def _collapse(m: re.Match) -> str:
        content = m.group(1).strip()
        if re.fullmatch(r"[0-9,\s]+", content):
            return "[" + re.sub(r"\s+", " ", content).strip() + "]"
        return m.group(0)
    return re.sub(r"\[([^\]]*)\]", _collapse, json_text)


def _resolve_source(src: str) -> Any:
    """Convert internal source string to JSON source value."""
    if src == "ext":
        return {"type": "external"}
    return src


def _apply_grouped_block_diagonal_shapes(
    operators: list[dict[str, Any]], config: dict[str, Any]
) -> None:
    """Full-size two-head local GEMV uses a block-diagonal K dimension.

    op22: B = [1, 2*attention_length, 2*chunk]   (K doubled)
    op29: B = [1, 2*chunk, 2*attention_length]   (K doubled)
    Small-size (heads_per_group == 1) keeps the original shapes.
    """

    if int(config.get("heads_per_group", 1)) <= 1:
        return
    for op in operators:
        if op["id"] == "op22":
            for port in ("B", "B'"):
                if port in op.get("inputs", {}):
                    op["inputs"][port]["shape"] = [1, _TWO_ATTN, _TWO_CHUNK]
        elif op["id"] == "op29":
            for port in ("B", "B'"):
                if port in op.get("inputs", {}):
                    op["inputs"][port]["shape"] = [1, _TWO_CHUNK, _TWO_ATTN]


def _build_multi_pass_layout(plan: LayoutPlan) -> list[dict[str, Any]]:
    """Build multi-pass N-layer Decode layout supporting both replicate and k_local KV."""

    def _inp(shape, source="ext", dtype=None, typ=None):
        value: dict[str, Any] = {"shape": shape}
        if dtype:
            value["dtype"] = dtype
        if typ:
            value["type"] = typ
        value["source"] = source
        return value

    def _out(shape, dtype=None, typ=None):
        value: dict[str, Any] = {"shape": shape}
        if dtype:
            value["dtype"] = dtype
        if typ:
            value["type"] = typ
        return value

    def _op(op_id, op_type, inputs, output):
        return {
            "id": op_id,
            "type": op_type,
            "used_slices_mask": _USL,
            "inputs": inputs,
            "output": output,
        }

    use_rope_xor = plan.rope_mode in ("table", "dynamic")
    hd_sym = "head_dim_padded" if plan.head_dim_padded != plan.head_dim else "head_dim"
    hd_slice = f"{hd_sym}//slice_per_head"
    pass_hid = f"heads_per_pass*{hd_sym}"
    int_sym = (
        "intermediate_size_padded"
        if plan.intermediate_size_padded != plan.intermediate_size
        else "intermediate_size"
    )
    int_slice = f"{int_sym}//used_slices"
    if plan.kv_mode == "k_local":
        kv_n = hd_slice
    else:
        kv_n = f"num_key_value_heads*{hd_sym}//kv_slice_count"

    remote_sum_a = [1, 8, "hidden_size_padded//used_slices//8"]
    kv_remote_sum_a = [1, 8, "kv_padding_a//8"]

    layout: list[dict[str, Any]] = []
    next_id = 0

    def _alloc_id() -> str:
        nonlocal next_id
        oid = f"op{next_id}"
        next_id += 1
        return oid

    prev_layer_out = "ext"
    for _layer_idx in range(plan.num_hidden_layers):
        # 1. Shared Attention RMSNorm
        op_attn_rsum_id = _alloc_id()
        op_attn_dsum_id = _alloc_id()
        op_attn_sfu_id = _alloc_id()
        op_attn_mul_id = _alloc_id()
        op_attn_cast_id = _alloc_id()
        layout.extend([
            _op(
                op_attn_rsum_id,
                "prefill_remote_summac_fp32MN_fp32MN",
                {"A": _inp(remote_sum_a, prev_layer_out), "B": _inp([1, 1, 1])},
                _out([1, 1, 8]),
            ),
            _op(
                op_attn_dsum_id,
                "decode_sum_fp32N_fp32N",
                {"A": _inp([1, 1, 8], op_attn_rsum_id)},
                _out([1, 1, 1]),
            ),
            _op(
                op_attn_sfu_id,
                "decode_mac_SFU_fp32N_fp32N",
                {"A": _inp([_HID_NORM, 1, 1], op_attn_dsum_id, typ="slice0")},
                _out([1, 1, 1]),
            ),
            _op(
                op_attn_mul_id,
                "decode_mul_fp32N_fp32_fp32N",
                {"A": _inp([1, 1, _HID], prev_layer_out), "B": _inp([1, 1, 1], op_attn_sfu_id)},
                _out([1, 1, _HID]),
            ),
            _op(
                op_attn_cast_id,
                "decode_mul_fp32N_fp32N_fp16N",
                {"A": _inp([1, 1, _HID]), "B": _inp([1, 1, _HID], op_attn_mul_id)},
                _out([1, 1, _HID], "fp16"),
            ),
        ])

        # 2. P per-head Q passes
        q_merge_ids: list[str] = []
        for _pass_idx in range(plan.attention_passes):
            q_gemv_id = _alloc_id()
            q_add_id = _alloc_id()
            q_cos_id = _alloc_id()
            q_sin_id = _alloc_id()
            q_merge_id = _alloc_id()
            layout.extend([
                _op(
                    q_gemv_id,
                    "decode_gemv_ring",
                    {
                        "A": _inp([_HID, 1, 1], op_attn_cast_id, "fp16"),
                        "B": _gemv_b([_HID_FULL, 1, hd_slice]),
                        "B'": _gemv_bp([_HID_FULL, 1, hd_slice]),
                    },
                    _out([1, 1, hd_slice], "fp16"),
                ),
                _op(
                    q_add_id,
                    "decode_add_fp16N_fp32N_fp32N",
                    {"A": _inp([1, 1, hd_slice], q_gemv_id, "fp16"), "B": _inp([1, 1, hd_slice])},
                    _out([1, 1, hd_slice]),
                ),
                _op(
                    q_cos_id,
                    "decode_mul_fp32N_fp32N_fp32N",
                    {"A": _inp([1, 1, hd_slice], q_add_id), "B": _inp([1, 1, hd_slice])},
                    _out([1, 1, hd_slice]),
                ),
                _op(
                    q_sin_id,
                    "decode_mul_fp32N_fp32N_fp32N",
                    {"A": _inp([1, 1, hd_slice], q_add_id), "B": _inp([1, 1, hd_slice])},
                    _out([1, 1, hd_slice], typ="rope_slice_xor2" if use_rope_xor else None),
                ),
                _op(
                    q_merge_id,
                    "decode_add_fp32N_fp32N_fp16N",
                    {"A": _inp([1, 1, hd_slice], q_cos_id), "B": _inp([1, 1, hd_slice], q_sin_id)},
                    _out([1, 1, hd_slice], "fp16"),
                ),
            ])
            q_merge_ids.append(q_merge_id)

        # 3. Shared KV RMSNorm (external 4-slice input at each layer boundary)
        kv_rsum_id = _alloc_id()
        kv_dsum_id = _alloc_id()
        kv_sfu_id = _alloc_id()
        kv_mul_id = _alloc_id()
        kv_cast_id = _alloc_id()
        layout.extend([
            _op(
                kv_rsum_id,
                "prefill_remote_summac_4slice_fp32MN_fp32MN",
                {"A": _inp(kv_remote_sum_a), "B": _inp([1, 1, 1])},
                _out([1, 1, 8]),
            ),
            _op(
                kv_dsum_id,
                "decode_sum_fp32N_fp32N",
                {"A": _inp([1, 1, 8], kv_rsum_id)},
                _out([1, 1, 1]),
            ),
            _op(
                kv_sfu_id,
                "decode_mac_SFU_fp32N_fp32N",
                {"A": _inp([_HID_NORM, 1, 1], kv_dsum_id, typ="slice0")},
                _out([1, 1, 1]),
            ),
            _op(
                kv_mul_id,
                "decode_mul_fp32N_fp32_fp32N",
                {"A": _inp([1, 1, _KV_PAD_A]), "B": _inp([1, 1, 1], kv_sfu_id)},
                _out([1, 1, _KV_PAD_A]),
            ),
            _op(
                kv_cast_id,
                "decode_mul_fp32N_fp32N_fp16N",
                {"A": _inp([1, 1, _KV_PAD_A]), "B": _inp([1, 1, _KV_PAD_A], kv_mul_id)},
                _out([1, 1, _KV_PAD_A], "fp16"),
            ),
        ])

        # 4. K/V projection branches (1 for replicate, k_local for k_local)
        for _kv_branch in range(plan.kv_branch_count):
            k_gemv_id = _alloc_id()
            k_add_id = _alloc_id()
            k_cos_id = _alloc_id()
            k_sin_id = _alloc_id()
            k_merge_id = _alloc_id()
            v_gemv_id = _alloc_id()
            layout.extend([
                _op(
                    k_gemv_id,
                    "decode_gemv_ring",
                    {
                        "A": _inp([_KV_PAD_A, 1, 1], kv_cast_id, "fp16"),
                        "B": _gemv_b([_KV_PAD_B, 1, kv_n]),
                        "B'": _gemv_bp([_KV_PAD_B, 1, kv_n]),
                    },
                    _out([1, 1, kv_n], "fp16"),
                ),
                _op(
                    k_add_id,
                    "decode_add_fp16N_fp32N_fp32N",
                    {"A": _inp([1, 1, kv_n], k_gemv_id, "fp16"), "B": _inp([1, 1, kv_n])},
                    _out([1, 1, kv_n]),
                ),
                _op(
                    k_cos_id,
                    "decode_mul_fp32N_fp32N_fp32N",
                    {"A": _inp([1, 1, kv_n], k_add_id), "B": _inp([1, 1, kv_n])},
                    _out([1, 1, kv_n]),
                ),
                _op(
                    k_sin_id,
                    "decode_mul_fp32N_fp32N_fp32N",
                    {"A": _inp([1, 1, kv_n], k_add_id), "B": _inp([1, 1, kv_n])},
                    _out([1, 1, kv_n], typ="rope_slice_xor2" if use_rope_xor else None),
                ),
                _op(
                    k_merge_id,
                    "decode_add_fp32N_fp32N_fp16N",
                    {"A": _inp([1, 1, kv_n], k_cos_id), "B": _inp([1, 1, kv_n], k_sin_id)},
                    _out([1, 1, kv_n], "fp16"),
                ),
                _op(
                    v_gemv_id,
                    "decode_gemv_ring",
                    {
                        "A": _inp([_KV_PAD_A, 1, 1], kv_cast_id, "fp16"),
                        "B": _gemv_b([_KV_PAD_B, 1, kv_n]),
                        "B'": _gemv_bp([_KV_PAD_B, 1, kv_n]),
                    },
                    _out([1, 1, kv_n], "fp16"),
                ),
            ])
            if plan.has_qkv_bias:
                v_add_id = _alloc_id()
                layout.append(
                    _op(
                        v_add_id,
                        "decode_add_fp32N_fp16N_fp16N",
                        {"A": _inp([1, 1, kv_n]), "B": _inp([1, 1, kv_n], v_gemv_id, "fp16")},
                        _out([1, 1, kv_n], "fp16"),
                    )
                )

        # 5. P attention passes
        out_gemv_ids: list[str] = []
        for q_src_id in q_merge_ids:
            qkt_id = _alloc_id()
            qkt_rsum_id = _alloc_id()
            mac_id = _alloc_id()
            max_id = _alloc_id()
            sub_id = _alloc_id()
            srec_id = _alloc_id()
            smul_id = _alloc_id()
            sv_id = _alloc_id()
            out_gemv_id = _alloc_id()
            layout.extend([
                _op(
                    qkt_id,
                    "decode_gemv_local_qkt",
                    {
                        "A": _inp([1, 1, hd_slice], q_src_id, "fp16"),
                        "B": _gemv_local_b([1, _ATN, hd_slice]),
                        "B'": _gemv_local_b([1, _ATN, hd_slice]),
                    },
                    _out([1, 1, _ATN]),
                ),
                _op(
                    qkt_rsum_id,
                    "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN",
                    {"A": _inp([1, _ATN, 4], qkt_id), "B": _inp([1, 1, 1])},
                    _out([1, 1, _ATN]),
                ),
                _op(
                    mac_id,
                    "decode_mac_fp32N_fp32N_fp32N",
                    {"A": _inp([1, 1, _ATN], qkt_rsum_id, typ="slice4"), "C": _inp([1, 1, _ATN])},
                    _out([1, 1, _ATN]),
                ),
                _op(
                    max_id,
                    "decode_max_fp32N_fp32N",
                    {"A": _inp([1, 1, _ATN], mac_id)},
                    _out([1, 1, 1]),
                ),
                _op(
                    sub_id,
                    "decode_sub_SFU_fp32N_fp32_fp32N",
                    {"A": _inp([1, 1, _ATN], mac_id), "B": _inp([1, 1, 1], max_id)},
                    _out([1, 1, _ATN]),
                ),
                _op(
                    srec_id,
                    "decode_sum_rec_fp32N_fp32N",
                    {"A": _inp([1, 1, _ATN], sub_id)},
                    _out([1, 1, 1]),
                ),
                _op(
                    smul_id,
                    "decode_mul_fp32N_fp32_fp16N",
                    {"A": _inp([1, 1, _ATN], sub_id), "B": _inp([1, 1, 1], srec_id)},
                    _out([1, 1, _ATN], "fp16"),
                ),
                _op(
                    sv_id,
                    "decode_gemv_local",
                    {
                        "A": _inp([1, 1, _ATN], smul_id, "fp16"),
                        "B": _gemv_local_b([1, hd_slice, _ATN]),
                        "B'": _gemv_local_b([1, hd_slice, _ATN]),
                    },
                    _out([1, 1, hd_slice], "fp16"),
                ),
                _op(
                    out_gemv_id,
                    "decode_gemv_ring",
                    {
                        "A": _inp([hd_slice, 1, 1], sv_id, "fp16"),
                        "B": _gemv_b([pass_hid, 1, _HID]),
                        "B'": _gemv_bp([pass_hid, 1, _HID]),
                    },
                    _out([1, 1, _HID], "fp16"),
                ),
            ])
            out_gemv_ids.append(out_gemv_id)

        # 6. Combine out_partials + residual
        attn_res_id = prev_layer_out
        for out_gemv_id in out_gemv_ids:
            add_res_id = _alloc_id()
            layout.append(
                _op(
                    add_res_id,
                    "decode_add_fp32N_fp16N_fp32N",
                    {"A": _inp([1, 1, _HID], attn_res_id), "B": _inp([1, 1, _HID], out_gemv_id, "fp16")},
                    _out([1, 1, _HID]),
                )
            )
            attn_res_id = add_res_id

        # 7. Shared FFN
        ffn_rsum_id = _alloc_id()
        ffn_dsum_id = _alloc_id()
        ffn_sfu_id = _alloc_id()
        ffn_mul_id = _alloc_id()
        ffn_cast_id = _alloc_id()
        ffn_gate_id = _alloc_id()
        ffn_up_id = _alloc_id()
        ffn_silu_id = _alloc_id()
        ffn_glu_id = _alloc_id()
        ffn_down_id = _alloc_id()
        ffn_res_id = _alloc_id()
        layout.extend([
            _op(
                ffn_rsum_id,
                "prefill_remote_summac_fp32MN_fp32MN",
                {"A": _inp(remote_sum_a, attn_res_id), "B": _inp([1, 1, 1])},
                _out([1, 1, 8]),
            ),
            _op(
                ffn_dsum_id,
                "decode_sum_fp32N_fp32N",
                {"A": _inp([1, 1, 8], ffn_rsum_id)},
                _out([1, 1, 1]),
            ),
            _op(
                ffn_sfu_id,
                "decode_mac_SFU_fp32N_fp32N",
                {"A": _inp([_HID_NORM, 1, 1], ffn_dsum_id, typ="slice0")},
                _out([1, 1, 1]),
            ),
            _op(
                ffn_mul_id,
                "decode_mul_fp32N_fp32_fp32N",
                {"A": _inp([1, 1, _HID], attn_res_id), "B": _inp([1, 1, 1], ffn_sfu_id)},
                _out([1, 1, _HID]),
            ),
            _op(
                ffn_cast_id,
                "decode_mul_fp32N_fp32N_fp16N",
                {"A": _inp([1, 1, _HID]), "B": _inp([1, 1, _HID], ffn_mul_id)},
                _out([1, 1, _HID], "fp16"),
            ),
            _op(
                ffn_gate_id,
                "decode_gemv_ring",
                {
                    "A": _inp([_HID, 1, 1], ffn_cast_id, "fp16"),
                    "B": _gemv_b([_HID_FULL, 1, int_slice]),
                    "B'": _gemv_bp([_HID_FULL, 1, int_slice]),
                },
                _out([1, 1, int_slice], "fp16"),
            ),
            _op(
                ffn_up_id,
                "decode_gemv_ring",
                {
                    "A": _inp([_HID, 1, 1], ffn_cast_id, "fp16"),
                    "B": _gemv_b([_HID_FULL, 1, int_slice]),
                    "B'": _gemv_bp([_HID_FULL, 1, int_slice]),
                },
                _out([1, 1, int_slice], "fp16"),
            ),
            _op(
                ffn_silu_id,
                "decode_silu_fp16N_fp32N",
                {"A": _inp([1, 1, int_slice], ffn_gate_id, "fp16")},
                _out([1, 1, int_slice]),
            ),
            _op(
                ffn_glu_id,
                "decode_mul_fp32N_fp16N_fp16N",
                {
                    "A": _inp([1, 1, int_slice], ffn_silu_id),
                    "B": _inp([1, 1, int_slice], ffn_up_id, "fp16"),
                },
                _out([1, 1, int_slice], "fp16"),
            ),
            _op(
                ffn_down_id,
                "decode_gemv_ring",
                {
                    "A": _inp([int_slice, 1, 1], ffn_glu_id, "fp16"),
                    "B": _gemv_b([int_sym, 1, _HID]),
                    "B'": _gemv_bp([int_sym, 1, _HID]),
                },
                _out([1, 1, _HID], "fp16"),
            ),
            _op(
                ffn_res_id,
                "decode_add_fp32N_fp16N_fp32N",
                {
                    "A": _inp([1, 1, _HID], attn_res_id),
                    "B": _inp([1, 1, _HID], ffn_down_id, "fp16"),
                },
                _out([1, 1, _HID]),
            ),
        ])
        prev_layer_out = ffn_res_id

    return layout


def _build_two_pass_layout(use_rope_xor: bool = False) -> list[dict[str, Any]]:
    """58-op layout: two 7-head per-head passes + shared RMS/KV/FFN."""

    def _inp(shape, source="ext", dtype=None, typ=None):
        value: dict[str, Any] = {"shape": shape}
        if dtype:
            value["dtype"] = dtype
        if typ:
            value["type"] = typ
        value["source"] = source
        return value

    def _out(shape, dtype=None, typ=None):
        value: dict[str, Any] = {"shape": shape}
        if dtype:
            value["dtype"] = dtype
        if typ:
            value["type"] = typ
        return value

    def _op(op_id, op_type, inputs, output):
        return {
            "id": op_id,
            "type": op_type,
            "used_slices_mask": _USL,
            "inputs": inputs,
            "output": output,
        }

    pass_hidden = _PASS_HID
    remote_sum_a = [1, 8, "hidden_size_padded//used_slices//8"]
    kv_remote_sum_a = [1, 8, "kv_padding_a//8"]

    layout: list[dict[str, Any]] = [
        _op("op0", "prefill_remote_summac_fp32MN_fp32MN",
            {"A": _inp(remote_sum_a), "B": _inp([1, 1, 1])},
            _out([1, 1, 8])),
        _op("op1", "decode_sum_fp32N_fp32N",
            {"A": _inp([1, 1, 8], "op0")}, _out([1, 1, 1])),
        _op("op2", "decode_mac_SFU_fp32N_fp32N",
            {"A": _inp([_HID_NORM, 1, 1], "op1", typ="slice0")}, _out([1, 1, 1])),
        _op("op3", "decode_mul_fp32N_fp32_fp32N",
            {"A": _inp([1, 1, _HID]), "B": _inp([1, 1, 1], "op2")},
            _out([1, 1, _HID])),
        _op("op4", "decode_mul_fp32N_fp32N_fp16N",
            {"A": _inp([1, 1, _HID]), "B": _inp([1, 1, _HID], "op3")},
            _out([1, 1, _HID], "fp16")),
    ]

    def _q_pass(start_id: int, tag: str):
        return [
            _op(f"op{start_id}", "decode_gemv_ring",
                {"A": _inp([_HID, 1, 1], "op4", "fp16"),
                 "B": _gemv_b([_HID_FULL, 1, _HD_SLICE]),
                 "B'": _gemv_bp([_HID_FULL, 1, _HD_SLICE])},
                _out([1, 1, _HD_SLICE], "fp16")),
            _op(f"op{start_id+1}", "decode_add_fp16N_fp32N_fp32N",
                {"A": _inp([1, 1, _HD_SLICE], f"op{start_id}", "fp16"),
                 "B": _inp([1, 1, _HD_SLICE])},
                _out([1, 1, _HD_SLICE])),
            _op(f"op{start_id+2}", "decode_mul_fp32N_fp32N_fp32N",
                {"A": _inp([1, 1, _HD_SLICE], f"op{start_id+1}"),
                 "B": _inp([1, 1, _HD_SLICE])},
                _out([1, 1, _HD_SLICE])),
            _op(f"op{start_id+3}", "decode_mul_fp32N_fp32N_fp32N",
                {"A": _inp([1, 1, _HD_SLICE], f"op{start_id+1}"),
                 "B": _inp([1, 1, _HD_SLICE])},
                _out([1, 1, _HD_SLICE], typ="rope_slice_xor2" if use_rope_xor else None)),
            _op(f"op{start_id+4}", "decode_add_fp32N_fp32N_fp16N",
                {"A": _inp([1, 1, _HD_SLICE], f"op{start_id+2}"),
                 "B": _inp([1, 1, _HD_SLICE], f"op{start_id+3}")},
                _out([1, 1, _HD_SLICE], "fp16")),
        ]

    layout.extend(_q_pass(5, "A"))
    layout.extend(_q_pass(10, "B"))

    layout.extend([
        _op("op15", "prefill_remote_summac_4slice_fp32MN_fp32MN",
            {"A": _inp(kv_remote_sum_a), "B": _inp([1, 1, 1])},
            _out([1, 1, 8])),
        _op("op16", "decode_sum_fp32N_fp32N",
            {"A": _inp([1, 1, 8], "op15")}, _out([1, 1, 1])),
        _op("op17", "decode_mac_SFU_fp32N_fp32N",
            {"A": _inp([_HID_NORM, 1, 1], "op16", typ="slice0")}, _out([1, 1, 1])),
        _op("op18", "decode_mul_fp32N_fp32_fp32N",
            {"A": _inp([1, 1, _KV_PAD_A]), "B": _inp([1, 1, 1], "op17")},
            _out([1, 1, _KV_PAD_A])),
        _op("op19", "decode_mul_fp32N_fp32N_fp16N",
            {"A": _inp([1, 1, _KV_PAD_A]), "B": _inp([1, 1, _KV_PAD_A], "op18")},
            _out([1, 1, _KV_PAD_A], "fp16")),
        _op("op20", "decode_gemv_ring",
            {"A": _inp([_KV_PAD_A, 1, 1], "op19", "fp16"),
             "B": _gemv_b([_KV_PAD_B, 1, _KV_N]),
             "B'": _gemv_bp([_KV_PAD_B, 1, _KV_N])},
            _out([1, 1, _KV_N], "fp16")),
        _op("op21", "decode_add_fp16N_fp32N_fp32N",
            {"A": _inp([1, 1, _KV_N], "op20", "fp16"),
             "B": _inp([1, 1, _KV_N])},
            _out([1, 1, _KV_N])),
        _op("op22", "decode_mul_fp32N_fp32N_fp32N",
            {"A": _inp([1, 1, _KV_N], "op21"),
             "B": _inp([1, 1, _KV_N])},
            _out([1, 1, _KV_N])),
        _op("op23", "decode_mul_fp32N_fp32N_fp32N",
            {"A": _inp([1, 1, _KV_N], "op21"),
             "B": _inp([1, 1, _KV_N])},
            _out([1, 1, _KV_N], typ="rope_slice_xor2" if use_rope_xor else None)),
        _op("op24", "decode_add_fp32N_fp32N_fp16N",
            {"A": _inp([1, 1, _KV_N], "op22"),
             "B": _inp([1, 1, _KV_N], "op23")},
            _out([1, 1, _KV_N], "fp16")),
        _op("op25", "decode_gemv_ring",
            {"A": _inp([_KV_PAD_A, 1, 1], "op19", "fp16"),
             "B": _gemv_b([_KV_PAD_B, 1, _KV_N]),
             "B'": _gemv_bp([_KV_PAD_B, 1, _KV_N])},
            _out([1, 1, _KV_N], "fp16")),
        _op("op26", "decode_add_fp32N_fp16N_fp16N",
            {"A": _inp([1, 1, _KV_N]),
             "B": _inp([1, 1, _KV_N], "op25", "fp16")},
            _out([1, 1, _KV_N], "fp16")),
    ])

    def _attention_pass(start_id: int, tag: str, q_source: str):
        return [
            _op(f"op{start_id}", "decode_gemv_local_qkt",
                {"A": _inp([1, 1, _HD_SLICE], q_source, "fp16"),
                 "B": _gemv_local_b([1, _ATN, _HD_SLICE]),
                 "B'": _gemv_local_b([1, _ATN, _HD_SLICE])},
                _out([1, 1, _ATN])),
            _op(f"op{start_id+1}", "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN",
                {"A": _inp([1, _ATN, 4], f"op{start_id}"),
                 "B": _inp([1, 1, 1])},
                _out([1, 1, _ATN])),
            _op(f"op{start_id+2}", "decode_mac_fp32N_fp32N_fp32N",
                {"A": _inp([1, 1, _ATN], f"op{start_id+1}", typ="slice4"),
                 "C": _inp([1, 1, _ATN])},
                _out([1, 1, _ATN])),
            _op(f"op{start_id+3}", "decode_max_fp32N_fp32N",
                {"A": _inp([1, 1, _ATN], f"op{start_id+2}")},
                _out([1, 1, 1])),
            _op(f"op{start_id+4}", "decode_sub_SFU_fp32N_fp32_fp32N",
                {"A": _inp([1, 1, _ATN], f"op{start_id+2}"),
                 "B": _inp([1, 1, 1], f"op{start_id+3}")},
                _out([1, 1, _ATN])),
            _op(f"op{start_id+5}", "decode_sum_rec_fp32N_fp32N",
                {"A": _inp([1, 1, _ATN], f"op{start_id+4}")},
                _out([1, 1, 1])),
            _op(f"op{start_id+6}", "decode_mul_fp32N_fp32_fp16N",
                {"A": _inp([1, 1, _ATN], f"op{start_id+4}"),
                 "B": _inp([1, 1, 1], f"op{start_id+5}")},
                _out([1, 1, _ATN], "fp16")),
            _op(f"op{start_id+7}", "decode_gemv_local",
                {"A": _inp([1, 1, _ATN], f"op{start_id+6}", "fp16"),
                 "B": _gemv_local_b([1, _HD_SLICE, _ATN]),
                 "B'": _gemv_local_b([1, _HD_SLICE, _ATN])},
                _out([1, 1, _HD_SLICE], "fp16")),
            _op(f"op{start_id+8}", "decode_gemv_ring",
                {"A": _inp([_HD_SLICE, 1, 1], f"op{start_id+7}", "fp16"),
                 "B": _gemv_b([_PASS_HID, 1, _HID]),
                 "B'": _gemv_bp([_PASS_HID, 1, _HID])},
                _out([1, 1, _HID], "fp16")),
        ]

    layout.extend(_attention_pass(27, "A", "op9"))
    layout.extend(_attention_pass(36, "B", "op14"))

    layout.extend([
        _op("op45", "decode_add_fp32N_fp16N_fp32N",
            {"A": _inp([1, 1, _HID]), "B": _inp([1, 1, _HID], "op35", "fp16")},
            _out([1, 1, _HID])),
        _op("op46", "decode_add_fp32N_fp16N_fp32N",
            {"A": _inp([1, 1, _HID], "op45"),
             "B": _inp([1, 1, _HID], "op44", "fp16")},
            _out([1, 1, _HID])),
        _op("op47", "prefill_remote_summac_fp32MN_fp32MN",
            {"A": _inp(remote_sum_a, "op46"), "B": _inp([1, 1, 1])},
            _out([1, 1, 8])),
        _op("op48", "decode_sum_fp32N_fp32N",
            {"A": _inp([1, 1, 8], "op47")}, _out([1, 1, 1])),
        _op("op49", "decode_mac_SFU_fp32N_fp32N",
            {"A": _inp([_HID_NORM, 1, 1], "op48", typ="slice0")}, _out([1, 1, 1])),
        _op("op50", "decode_mul_fp32N_fp32_fp32N",
            {"A": _inp([1, 1, _HID], "op46"),
             "B": _inp([1, 1, 1], "op49")},
            _out([1, 1, _HID])),
        _op("op51", "decode_mul_fp32N_fp32N_fp16N",
            {"A": _inp([1, 1, _HID]),
             "B": _inp([1, 1, _HID], "op50")},
            _out([1, 1, _HID], "fp16")),
        _op("op52", "decode_gemv_ring",
            {"A": _inp([_HID, 1, 1], "op51", "fp16"),
             "B": _gemv_b([_HID_FULL, 1, _INT]),
             "B'": _gemv_bp([_HID_FULL, 1, _INT])},
            _out([1, 1, _INT], "fp16")),
        _op("op53", "decode_gemv_ring",
            {"A": _inp([_HID, 1, 1], "op51", "fp16"),
             "B": _gemv_b([_HID_FULL, 1, _INT]),
             "B'": _gemv_bp([_HID_FULL, 1, _INT])},
            _out([1, 1, _INT], "fp16")),
        _op("op54", "decode_silu_fp16N_fp32N",
            {"A": _inp([1, 1, _INT], "op52", "fp16")},
            _out([1, 1, _INT])),
        _op("op55", "decode_mul_fp32N_fp16N_fp16N",
            {"A": _inp([1, 1, _INT], "op54"),
             "B": _inp([1, 1, _INT], "op53", "fp16")},
            _out([1, 1, _INT], "fp16")),
        _op("op56", "decode_gemv_ring",
            {"A": _inp([_INT, 1, 1], "op55", "fp16"),
             "B": _gemv_b([_INT_FULL, 1, _HID]),
             "B'": _gemv_bp([_INT_FULL, 1, _HID])},
            _out([1, 1, _HID], "fp16")),
        _op("op57", "decode_add_fp32N_fp16N_fp32N",
            {"A": _inp([1, 1, _HID], "op46"),
             "B": _inp([1, 1, _HID], "op56", "fp16")},
            _out([1, 1, _HID])),
    ])
    return layout


# ---------------------------------------------------------------------------
# Optimized JSON generation: fuse summac+remote_sum and add bank_interleave=2
# ---------------------------------------------------------------------------

# Remapping arrays for bank_interleave=2
_REMAP_ILV2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 20, 21, 22, 23, 24, 25]
_REMAP_ILV4 = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 1, 21, 22, 23, 24, 25]


def _get_remap(bank_interleave: int) -> list[int]:
    """Return remapping array based on bank_interleave, not dtype."""
    if bank_interleave == 4:
        return list(_REMAP_ILV4)
    return list(_REMAP_ILV2)

# Pairs of (summac_op_id, remote_sum_op_id) to fuse.
# remote_sum type determines fusion variant:
#   decode_remote_sum_fp32N_fp32N (used_slices=0b1, M=used_slices) → 28-slice → decode_remote_summac_fp32N_fp32N
#   decode_remote_sum_fp32N_fp32N (used_slices=0b1, M=slice_per_head) → 4-slice → decode_remote_summac_4slice_fp32N_fp32N
_FUSE_PAIRS = [
    ("op0", "op1"),    # RMS norm: 28-slice reduction
    ("op10", "op11"),  # KV RMS norm: 4-slice reduction (M=slice_per_head=4)
    ("op32", "op33"),  # FFN RMS norm: 28-slice reduction
]


def _estimate_size(shape: list[Any], dtype: str = "fp32", config: dict | None = None) -> int:
    """Estimate tensor size in bytes from shape and dtype.

    Symbolic shape strings (e.g. ``"hidden_size//used_slices"``) are resolved
    using *config* when provided.
    """
    bytes_per_elem = 2 if dtype == "fp16" else 4
    total = 1
    for dim in shape:
        if isinstance(dim, str):
            if config is None:
                return 0  # symbolic — can't estimate without config
            val = _resolve_symbolic(dim, config)
            if val is None:
                return 0
            total *= val
        else:
            total *= int(dim)
    return total * bytes_per_elem


def _resolve_symbolic(expr: str, config: dict) -> int | None:
    """Resolve a symbolic expression like 'hidden_size//used_slices' using config."""
    try:
        return eval(expr, {"__builtins__": {}}, dict(config))
    except Exception:
        return None


def _get_remap_old(dtype: str) -> list[int]:
    return _get_remap(2)


def _prepare_config_and_plan(
    config_path: Path,
    *,
    kv_mode: str | None = None,
    num_layers: int | None = None,
    ffn_align: int | None = None,
) -> tuple[dict[str, Any], LayoutPlan, dict[str, Any]]:
    config = dict(load_decode_config(config_path))
    if kv_mode is not None:
        config["kv_mode"] = kv_mode
    if num_layers is not None:
        config["num_hidden_layers"] = int(num_layers)
    if ffn_align is not None:
        config["ffn_align"] = int(ffn_align)
    plan = derive_layout_plan(
        config,
        ffn_align=ffn_align,
        kv_mode=kv_mode,
    )
    eval_config = dict(config)
    eval_config.update(
        {
            "hidden_size_padded": plan.hidden_size_padded,
            "head_dim_padded": plan.head_dim_padded,
            "intermediate_size_padded": plan.intermediate_size_padded,
            "heads_per_pass": plan.heads_per_pass,
            "kv_slice_count": plan.kv_slice_count,
            "kv_padding_a": plan.kv_padding_a,
            "kv_padding_b": plan.kv_padding_b,
        }
    )
    return config, plan, eval_config


def _build_payload_params(
    config: dict[str, Any],
    plan: LayoutPlan,
    *,
    kv_mode: str | None = None,
    num_layers: int | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        **config,
        "kv_slice_count": int(config.get("kv_slice_count", plan.kv_slice_count)),
        "kv_padding_a": int(config.get("kv_padding_a", plan.kv_padding_a)),
        "kv_padding_b": int(config.get("kv_padding_b", plan.kv_padding_b)),
    }
    if plan.head_dim_padded != plan.head_dim or "head_dim_padded" in config:
        params["head_dim_padded"] = plan.head_dim_padded
    if plan.intermediate_size_padded != plan.intermediate_size or "intermediate_size_padded" in config:
        params["intermediate_size_padded"] = plan.intermediate_size_padded
    if plan.kv_mode == "k_local":
        params["kv_mode"] = "k_local"
        params["k_local"] = plan.k_local
    elif kv_mode is not None or "kv_mode" in config:
        params["kv_mode"] = plan.kv_mode
    if num_layers is not None or "num_hidden_layers" in config:
        params["num_hidden_layers"] = plan.num_hidden_layers
    if "rms_norm_eps" in config:
        params["rms_norm_eps"] = plan.rms_norm_eps
    if "has_qkv_bias" in config:
        params["has_qkv_bias"] = plan.has_qkv_bias
    return params


def generate_optimized_program_json(
    config_path: Path,
    manifest_path: Path | None,
    output_path: Path,
    *,
    kv_mode: str | None = None,
    num_layers: int | None = None,
    ffn_align: int | None = None,
) -> Path:
    """Generate an optimized decode program JSON with fused operators and bank_interleave=2.

    Optimizations:
    1. Fuse decode_summac + decode_remote_sum into decode_remote_summac (28/4-slice).
    2. Add bank_interleave=2 to the largest tensor in each operator, with consistency
       propagation: if an output is bank_interleave=2, all downstream inputs reading
       it must also be bank_interleave=2.
    3. Add remapping arrays: fp32 → identity, fp16 → shifted.
    """
    config, plan, eval_config = _prepare_config_and_plan(
        config_path,
        kv_mode=kv_mode,
        num_layers=num_layers,
        ffn_align=ffn_align,
    )
    if manifest_path is not None and manifest_path.is_file():
        _ = json.loads(manifest_path.read_text(encoding="utf-8"))
    used_slices = plan.used_slices
    mask_all = "0b" + "1" * used_slices
    use_multi_pass = is_multi_pass_config(config)
    use_rope_xor = plan.rope_mode in ("table", "dynamic")
    layout_ops = (
        _build_multi_pass_layout(plan)
        if use_multi_pass
        else _DECODE_LAYOUT
    )

    # Step 1: Build the base operator list
    operators_raw: list[dict[str, Any]] = []
    for layout_op in layout_ops:
        us_mask_spec = layout_op.get("used_slices_mask", None)
        if us_mask_spec is None or us_mask_spec == _USL:
            us_mask = mask_all
        elif us_mask_spec == "1":
            us_mask = "0b1"
        else:
            us_mask = us_mask_spec

        op_entry = {
            "id": layout_op["id"],
            "type": layout_op["type"],
            "used_slices": us_mask,
            "inputs": {},
            "output": {},
        }

        for port, inp_spec in layout_op.get("inputs", {}).items():
            inp = {
                "shape": inp_spec["shape"],
                "bank_interleave": inp_spec.get("bank_interleave", 1),
            }
            dtype = inp_spec.get("dtype", "")
            if dtype == "fp16":
                inp["dtype"] = "fp16"
            elif dtype == "fp32" or dtype == "f32":
                pass
            elif dtype:
                inp["dtype"] = dtype
            if inp_spec.get("remapping") is not None:
                inp["remapping"] = inp_spec["remapping"]
            if inp_spec.get("type"):
                inp["type"] = inp_spec["type"]
            inp["source"] = _resolve_source(inp_spec["source"])
            op_entry["inputs"][port] = inp

        out_spec = layout_op.get("output", {})
        op_entry["output"]["shape"] = out_spec.get("shape", [])
        if out_spec.get("dtype") == "fp16":
            op_entry["output"]["bank_interleave"] = 1
            op_entry["output"]["dtype"] = "fp16"
        if out_spec.get("type") and (
            out_spec["type"] != "rope_slice_xor2" or use_rope_xor
        ):
            op_entry["output"]["type"] = out_spec["type"]

        operators_raw.append(op_entry)

    if not use_multi_pass:
        _apply_grouped_block_diagonal_shapes(operators_raw, config)

        # Step 1a: Replace summac+remote_sum with prefill_remote_summac + decode_sum (legacy 43-op only).
        _SUMMAC_OLD = "decode_summac_fp32N_fp32N"
        _RSUM_TYPE = "decode_remote_sum_fp32N_fp32N"
        _REMOTE_SUMMAC_28 = "prefill_remote_summac_fp32MN_fp32MN"
        _REMOTE_SUMMAC_4S = "prefill_remote_summac_4slice_fp32MN_fp32MN"
        _DECODE_SUM = "decode_sum_fp32N_fp32N"

        rsum_is_4slice: dict[str, bool] = {}
        for layout_op in _DECODE_LAYOUT:
            if layout_op["type"] == _RSUM_TYPE:
                rsum_a_shape = layout_op.get("inputs", {}).get("A", {}).get("shape", [])
                rsum_is_4slice[layout_op["id"]] = (
                    len(rsum_a_shape) >= 2 and rsum_a_shape[1] == _SPH
                )

        rsum_source: dict[str, str] = {}
        for layout_op in _DECODE_LAYOUT:
            if layout_op["type"] == _RSUM_TYPE:
                src = layout_op.get("inputs", {}).get("A", {}).get("source", "")
                rsum_source[layout_op["id"]] = src

        for op in operators_raw:
            if op["type"] == _SUMMAC_OLD:
                orig_n = None
                for port, inp in op.get("inputs", {}).items():
                    shp = list(inp.get("shape", []))
                    if len(shp) >= 3:
                        orig_n = shp[2]
                if orig_n in {"hidden_size_padded//used_slices", "hidden_size//used_slices"}:
                    n_per_pe = f"{orig_n}//8"
                elif orig_n == "kv_padding_a":
                    n_per_pe = "kv_padding_a//8"
                else:
                    n_per_pe = 1

                my_rsum_id = None
                for rsum_id, src_smac in rsum_source.items():
                    if src_smac == op["id"]:
                        my_rsum_id = rsum_id
                        break
                is_4slice = rsum_is_4slice.get(my_rsum_id, False) if my_rsum_id else False

                op["type"] = _REMOTE_SUMMAC_4S if is_4slice else _REMOTE_SUMMAC_28
                op["used_slices"] = mask_all
                for port, inp in op.get("inputs", {}).items():
                    inp["shape"] = [1, 8, n_per_pe]
                    inp["bank_interleave"] = 2
                    inp["remapping"] = list(_REMAP_ILV2)
                op["inputs"]["B"] = {
                    "bank_interleave": 2,
                    "shape": [1, 1, 1],
                    "remapping": None,
                    "source": {"type": "external"},
                }
                op["output"]["shape"] = [1, 1, 8]
                op["output"]["bank_interleave"] = 2
                op["output"]["remapping"] = list(_REMAP_ILV2)

            if op["type"] == _RSUM_TYPE:
                src_smac = rsum_source.get(op["id"], "")
                op["type"] = _DECODE_SUM
                op["used_slices"] = mask_all
                op["inputs"] = {
                    "A": {
                        "bank_interleave": 2,
                        "shape": [1, 1, 8],
                        "remapping": list(_REMAP_ILV2),
                        "source": src_smac,
                    },
                }
                op["output"] = {
                    "shape": [1, 1, 1],
                    "bank_interleave": 2,
                    "remapping": list(_REMAP_ILV2),
                }

    # Step 1c: Force decode_mul_fp32N_fp32_fp32N (non-scalar output, KV norm scale)
    #          output to bank_interleave=2, and propagate to downstream consumers.
    _MUL_SCALE_TYPE = "decode_mul_fp32N_fp32_fp32N"
    for op in operators_raw:
        if op["type"] == _MUL_SCALE_TYPE:
            out = op.get("output", {})
            out_shp = out.get("shape", [])
            out_size = _estimate_size(out_shp, out.get("dtype", "fp32"), eval_config)
            if out_size > 4:
                out["bank_interleave"] = 2
                op_id = op["id"]
                for other in operators_raw:
                    for port, inp in other.get("inputs", {}).items():
                        if inp.get("source") == op_id:
                            inp["bank_interleave"] = 2

    # Step 1b: Set GEMV A and D to bank_interleave=2 with fp16 remapping
    _GEMV_TYPES = {
        "decode_gemv_ring",
        "decode_gemv_ring_new",
        "decode_gemv_local",
        "decode_gemv_local_qkt",
    }
    op_lookup = {op["id"]: op for op in operators_raw}
    for op in operators_raw:
        if op["type"] in _GEMV_TYPES:
            if "A" in op.get("inputs", {}):
                a = op["inputs"]["A"]
                a["bank_interleave"] = 2
                if a.get("remapping") is None:
                    a["remapping"] = list(_REMAP_ILV2)
                src = a.get("source")
                if isinstance(src, str) and src in op_lookup:
                    src_out = op_lookup[src].get("output", {})
                    src_out["bank_interleave"] = 2
                    if src_out.get("remapping") is None:
                        src_out["remapping"] = list(_REMAP_ILV2)
            out = op.get("output", {})
            out["bank_interleave"] = 2
            if out.get("remapping") is None:
                out["remapping"] = list(_REMAP_ILV2)

    if not use_multi_pass:
        # Legacy QKT replacement (43-op single-pass only)
        _QKT_OP_TYPE = "decode_gemv_local_qkt"
        _RSUM_QKT_OLD_TYPE = "prefill_remote_sum_4slice_fp32MN_fp32MN"
        _RSUM_QKT_NEW_TYPE = "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN"
        qkt_idx = None
        rsum_qkt_idx = None
        for i, op in enumerate(operators_raw):
            if op["type"] == _QKT_OP_TYPE and qkt_idx is None:
                qkt_idx = i
            if op["type"] == _RSUM_QKT_OLD_TYPE and rsum_qkt_idx is None:
                rsum_qkt_idx = i
        if qkt_idx is not None and rsum_qkt_idx is not None:
            qkt_op = operators_raw[qkt_idx]
            rsum_op = operators_raw[rsum_qkt_idx]
            new_rsum: dict[str, Any] = {
                "id": rsum_op["id"],
                "type": _RSUM_QKT_NEW_TYPE,
                "used_slices": mask_all,
                "inputs": {
                    "A": {
                        "bank_interleave": 2,
                        "shape": [
                            1,
                            "heads_per_group*decode_attention_length",
                            4,
                        ],
                        "remapping": list(_REMAP_ILV2),
                        "source": qkt_op["id"],
                    },
                    "B": {
                        "bank_interleave": 2,
                        "shape": [1, 1, 1],
                        "remapping": None,
                        "source": {"type": "external"},
                    },
                },
                "output": {
                    "shape": rsum_op.get(
                        "output",
                        {},
                    ).get("shape", [1, 1, "heads_per_group*decode_attention_length"]),
                    "bank_interleave": 2,
                    "remapping": list(_REMAP_ILV2),
                },
            }
            operators_raw[rsum_qkt_idx] = new_rsum

    # Step 2: Bank interleave assignment with consistency propagation
    interleave_map: dict[str, dict[str, Any]] = {}
    for op in operators_raw:
        interleave_map[op["id"]] = {"input": {}, "output": 1}

    output_ilv: dict[str, int] = {}
    for op in operators_raw:
        output_ilv[op["id"]] = op.get("output", {}).get("bank_interleave", 1)

    for op in operators_raw:
        op_id = op["id"]
        for port, inp in op.get("inputs", {}).items():
            src = inp.get("source")
            if isinstance(src, str) and src in output_ilv and output_ilv[src] == 2:
                inp["bank_interleave"] = 2
                interleave_map[op_id]["input"][port] = 2

    for op in operators_raw:
        op_id = op["id"]
        inputs = op.get("inputs", {})
        output = op.get("output", {})

        tensors: list[tuple[str, str, int, str]] = []
        for port, inp in inputs.items():
            dtype = inp.get("dtype", "fp32")
            size = _estimate_size(inp.get("shape", []), dtype, eval_config)
            src = inp.get("source")
            if isinstance(src, str) and src in op_lookup:
                src_op_entry = op_lookup[src]
                src_out_size = _estimate_size(
                    src_op_entry.get("output", {}).get("shape", []),
                    src_op_entry.get("output", {}).get("dtype", "fp32"),
                    eval_config,
                )
                if src_out_size <= 4 and size > 4:
                    continue
            tensors.append(("input", port, size, dtype))
        out_dtype = output.get("dtype", "fp32")
        out_size = _estimate_size(output.get("shape", []), out_dtype, eval_config)
        tensors.append(("output", "", out_size, out_dtype))

        already_ilv2: set[str] = set()
        for port, inp in inputs.items():
            if inp.get("bank_interleave", 1) == 2:
                already_ilv2.add(f"input:{port}")

        if not already_ilv2 and tensors:
            non_scalar = [t for t in tensors if t[2] > 4]
            if non_scalar:
                largest = max(non_scalar, key=lambda t: t[2])
                kind, port, _, dtype = largest
                if kind == "input":
                    inputs[port]["bank_interleave"] = 2
                    interleave_map[op_id]["input"][port] = 2
                    src = inputs[port].get("source")
                    if isinstance(src, str) and src in output_ilv:
                        output_ilv[src] = 2
                else:
                    output["bank_interleave"] = 2
                    output_ilv[op_id] = 2

    # Step 3: Set remapping on ALL bank_interleave=2 non-scalar tensors.
    for op in operators_raw:
        for port, inp in op.get("inputs", {}).items():
            bi = inp.get("bank_interleave", 1)
            if bi >= 2:
                shp = inp.get("shape", [])
                size = _estimate_size(shp, inp.get("dtype", "fp32"), eval_config)
                if size <= 4:
                    continue
                inp["remapping"] = _get_remap(bi)
        out = op.get("output", {})
        bi = out.get("bank_interleave", 1)
        if bi >= 2:
            shp = out.get("shape", [])
            size = _estimate_size(shp, out.get("dtype", "fp32"), eval_config)
            if size <= 4:
                continue
            out["remapping"] = _get_remap(bi)

    # Step 4 & 5: Fixed-point bank_interleave consistency propagation across DAG edges.
    changed = True
    while changed:
        changed = False
        for op in operators_raw:
            op_id = op["id"]
            if output_ilv.get(op_id) == 2:
                out = op.get("output", {})
                if out.get("bank_interleave", 1) != 2:
                    out["bank_interleave"] = 2
                    changed = True
                out_size = _estimate_size(
                    out.get("shape", []), out.get("dtype", "fp32"), eval_config
                )
                if out_size > 4 and out.get("remapping") is None:
                    out["remapping"] = _get_remap(out.get("bank_interleave", 2))
                    changed = True
            for port, inp in op.get("inputs", {}).items():
                src = inp.get("source")
                if not isinstance(src, str) or output_ilv.get(src) != 2:
                    continue
                src_op = op_lookup.get(src)
                if src_op is None:
                    continue
                src_out = src_op.get("output", {})
                src_out_size = _estimate_size(
                    src_out.get("shape", []), src_out.get("dtype", "fp32"), eval_config
                )
                inp_size = _estimate_size(
                    inp.get("shape", []), inp.get("dtype", "fp32"), eval_config
                )
                if src_out_size <= 4 and inp_size > 4:
                    continue
                if inp.get("bank_interleave", 1) != 2:
                    inp["bank_interleave"] = 2
                    changed = True
                if inp_size > 4 and inp.get("remapping") is None:
                    inp["remapping"] = _get_remap(inp.get("bank_interleave", 2))
                    changed = True

    if not use_multi_pass:
        # Step 5b: Legacy 43-op KV bank_interleave=2 override.
        _KV_PRODUCER_IDS = {"op14", "op15", "op20"}
        _KV_CONSUMER_MAP = {"op15": "A", "op20": "A", "op16": "A", "op21": "B"}
        _KV_SRC_MAP = {"op16": "op15", "op21": "op20"}
        for op in operators_raw:
            oid = op["id"]
            if oid in _KV_PRODUCER_IDS:
                out = op.get("output", {})
                out["bank_interleave"] = 2
                out["remapping"] = _get_remap(2)
            if oid in _KV_CONSUMER_MAP:
                port = _KV_CONSUMER_MAP[oid]
                expected_src = _KV_SRC_MAP.get(oid)
                inp = op.get("inputs", {}).get(port)
                if inp is not None:
                    src = inp.get("source")
                    if expected_src is None or src == expected_src:
                        inp["bank_interleave"] = 2
                        inp["remapping"] = _get_remap(2)
            if oid in _KV_PRODUCER_IDS and oid in output_ilv:
                output_ilv[oid] = 2

    # Step 6: Renumber operators sequentially (op0, op1, op2, ...) and
    #         remap all source references to the new IDs.
    old_to_new: dict[str, str] = {}
    for idx, op in enumerate(operators_raw):
        old_to_new[op["id"]] = f"op{idx}"

    for op in operators_raw:
        op["id"] = old_to_new[op["id"]]
        for inp in op.get("inputs", {}).values():
            src = inp.get("source")
            if isinstance(src, str) and src in old_to_new:
                inp["source"] = old_to_new[src]

    payload: dict[str, Any] = {
        "params": _build_payload_params(config, plan, kv_mode=kv_mode, num_layers=num_layers),
        "used_slices": used_slices,
        "operators": operators_raw,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    output_path.write_text(
        _compact_inline_arrays(raw) + "\n",
        encoding="utf-8",
    )
    print(f"[decode-program-optimized] wrote {len(operators_raw)} operators to {output_path}")
    return output_path


def generate_program_json(
    config_path: Path,
    manifest_path: Path | None,
    output_path: Path,
    *,
    kv_mode: str | None = None,
    num_layers: int | None = None,
    ffn_align: int | None = None,
) -> Path:
    config, plan, _ = _prepare_config_and_plan(
        config_path,
        kv_mode=kv_mode,
        num_layers=num_layers,
        ffn_align=ffn_align,
    )
    if manifest_path is not None and manifest_path.is_file():
        _ = json.loads(manifest_path.read_text(encoding="utf-8"))
    used_slices = plan.used_slices
    mask_all = "0b" + "1" * used_slices
    use_multi_pass = is_multi_pass_config(config)
    layout_ops = (
        _build_multi_pass_layout(plan)
        if use_multi_pass
        else _DECODE_LAYOUT
    )

    operators: list[dict[str, Any]] = []
    for layout_op in layout_ops:
        us_mask_spec = layout_op.get("used_slices_mask", None)
        if us_mask_spec is None or us_mask_spec == _USL:
            us_mask = mask_all
        elif us_mask_spec == "1":
            us_mask = "0b1"
        else:
            us_mask = us_mask_spec

        op_entry: dict[str, Any] = {
            "id": layout_op["id"],
            "type": layout_op["type"],
            "used_slices": us_mask,
            "inputs": {},
            "output": {},
        }

        for port, inp_spec in layout_op.get("inputs", {}).items():
            inp: dict[str, Any] = {
                "shape": inp_spec["shape"],
                "bank_interleave": inp_spec.get("bank_interleave", 1),
            }
            dtype = inp_spec.get("dtype", "")
            if dtype == "fp16":
                inp["dtype"] = "fp16"
            elif dtype == "fp32" or dtype == "f32":
                pass
            elif dtype:
                inp["dtype"] = dtype
            if inp_spec.get("remapping") is not None:
                inp["remapping"] = inp_spec["remapping"]
            if inp_spec.get("type"):
                inp["type"] = inp_spec["type"]
            inp["source"] = _resolve_source(inp_spec["source"])
            op_entry["inputs"][port] = inp

        out_spec = layout_op.get("output", {})
        op_entry["output"]["shape"] = out_spec.get("shape", [])
        if out_spec.get("dtype") == "fp16":
            op_entry["output"]["bank_interleave"] = 1
            op_entry["output"]["dtype"] = "fp16"
        if out_spec.get("type"):
            op_entry["output"]["type"] = out_spec["type"]

        operators.append(op_entry)

    if not use_multi_pass:
        _apply_grouped_block_diagonal_shapes(operators, config)

    payload: dict[str, Any] = {
        "params": _build_payload_params(config, plan, kv_mode=kv_mode, num_layers=num_layers),
        "used_slices": used_slices,
        "operators": operators,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    output_path.write_text(
        _compact_inline_arrays(raw) + "\n",
        encoding="utf-8",
    )
    print(f"[decode-program] wrote {len(operators)} operators to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate decode layer program JSON from Golden manifest."
    )
    parser.add_argument("--config", type=Path, default=MODEL_CONFIGS_DIR / "config.json")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional golden manifest path (unused in layout-driven generation).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Defaults to compiler/execplan/examples/layer0_decode[_full].json "
            "depending on the config padding."
        ),
    )
    parser.add_argument(
        "--optimized",
        action="store_true",
        help="Generate an optimized JSON with fused operators and bank_interleave=2.",
    )
    parser.add_argument(
        "--optimized-output",
        type=Path,
        default=None,
        help=(
            "Output path for the optimized JSON. Defaults to "
            "compiler/execplan/examples/layer0_decode_optimized[_full].json."
        ),
    )
    parser.add_argument(
        "--kv-mode",
        choices=("replicate", "k_local", "auto"),
        default=None,
        help="KV projection/cache mode override ('replicate' | 'k_local' | 'auto').",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Override number of decoder layers to chain in the program JSON.",
    )
    parser.add_argument(
        "--ffn-align",
        type=int,
        default=None,
        help="FFN intermediate_size alignment (default 896, opt-in 448).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config, _, _ = _prepare_config_and_plan(
        args.config,
        kv_mode=args.kv_mode,
        num_layers=args.num_layers,
        ffn_align=args.ffn_align,
    )
    suffix = "_full" if is_multi_pass_config(config) else ""
    examples = EXECPLAN_DIR / "examples"
    output = args.output or examples / f"layer0_decode{suffix}.json"
    optimized_output = (
        args.optimized_output or examples / f"layer0_decode_optimized{suffix}.json"
    )
    generate_program_json(
        args.config,
        args.manifest,
        output,
        kv_mode=args.kv_mode,
        num_layers=args.num_layers,
        ffn_align=args.ffn_align,
    )
    if args.optimized:
        generate_optimized_program_json(
            args.config,
            args.manifest,
            optimized_output,
            kv_mode=args.kv_mode,
            num_layers=args.num_layers,
            ffn_align=args.ffn_align,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
