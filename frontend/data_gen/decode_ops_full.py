"""Full-size Decode golden using two 7-head passes.

Hardware has 28 slices and the original small-size kernel handles exactly
7 Q heads (7 * 4 slices = 28).  The full 1.5B model has 12 real Q heads, so
we pad to 14 and run the 7-head per-head computation twice:

    Pass A: Q heads 0..6
    Pass B: Q heads 7..13   (7..11 real, 12..13 padding/zero)

Shared work (Attention RMSNorm, KV RMSNorm/projection/cache, residual, FFN)
is computed once.  Only the per-head part is duplicated:

    Q projection -> Q residual/RoPE -> QK^T -> softmax -> SV -> out partial

The two output-projection partials are combined with the existing
``decode_add_fp32N_fp16N_fp32N`` operator, first adding residual + out_A and
then + out_B, so the residual is only added once.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.decode_ops import (  # noqa: E402
    DECODE_OP_REGISTRY,
    DecodeGoldenCase,
    _elementwise_add,
    _elementwise_mul,
    _silu_fp32,
    as_vector,
    decode_padded_dims,
    gemv_fp32_accumulate,
    mac_sfu_rec_sqrt,
    pad_matrix_real,
    pad_vector,
    remote_sum_fp32,
    square_sum_fp32,
    validate_decode_config,
)
from frontend.layout_plan import derive_layout_plan, q_head_to_kv_head  # noqa: E402


def _remote_summac_pe_partials(
    a_flat: np.ndarray,
    logical_slices: int,
    per_slice: int,
) -> np.ndarray:
    """Match hardware remote_summac PE grouping.

    The installed per-slice A is laid out as ``[PE=8 fastest, n_per_pe]``
    (F-order of ``[1, 8, n_per_pe]``).  PE ``p`` therefore consumes the
    slice positions ``p, p+8, p+16, ...``.  Each slice computes a local PE
    square-sum; the remote reduction then sums the same PE lane across all
    slices.
    """

    flat = np.asarray(a_flat, dtype=np.float32).reshape(-1)
    total = logical_slices * per_slice
    if flat.size < total:
        padded = np.zeros(total, dtype=np.float32)
        padded[: flat.size] = flat
        flat = padded
    elif flat.size > total:
        flat = flat[:total]

    n_per_pe = per_slice // 8
    if per_slice % 8:
        raise ValueError(f"per_slice={per_slice} must be divisible by 8")
    # C-order index = slice * per_slice + j * 8 + p
    arranged = flat.reshape(logical_slices, n_per_pe, 8)

    out = np.empty(8, dtype=np.float32)
    for pe in range(8):
        local_partials = np.asarray(
            [square_sum_fp32(arranged[sl, :, pe]) for sl in range(logical_slices)],
            dtype=np.float32,
        )
        out[pe] = remote_sum_fp32(local_partials)
    return out


def _real_vector(owner: object | None, attribute: str, length: int, dtype=np.float32):
    if owner is None or not hasattr(owner, attribute):
        return None
    value = np.asarray(getattr(owner, attribute), dtype=dtype).reshape(-1, order="F")
    if value.size < length:
        return None
    return value[:length]


def _real_matrix(owner: object | None, attribute: str, shape: tuple[int, int], dtype=np.float16):
    if owner is None or not hasattr(owner, attribute):
        return None
    value = np.asarray(getattr(owner, attribute), dtype=dtype)
    if value.ndim != 2 or value.shape[0] < shape[0] or value.shape[1] < shape[1]:
        return None
    return value[: shape[0], : shape[1]]


def _embed_head_dim(
    array: np.ndarray,
    axis: int,
    real_head_dim: int,
    head_dim_padded: int,
) -> np.ndarray:
    """Split-half pad *axis* from *real_head_dim* to *head_dim_padded*.

    NeoX RoPE pairs ``(i, i + half)`` across the half boundary, so the first
    ``real_head_dim // 2`` entries stay at ``0..real_half-1`` and the second
    half moves to ``pad_half..pad_half+real_half-1``.
    """
    arr = np.asarray(array)
    if real_head_dim == head_dim_padded:
        return arr
    if real_head_dim % 2 != 0 or head_dim_padded % 2 != 0 or head_dim_padded < real_head_dim:
        raise ValueError(
            f"invalid split-half head_dim padding: {real_head_dim} -> {head_dim_padded}"
        )
    if arr.shape[axis] != real_head_dim:
        raise ValueError(
            f"expected axis {axis} size {real_head_dim}, got {arr.shape}"
        )
    out_shape = list(arr.shape)
    out_shape[axis] = head_dim_padded
    out = np.zeros(out_shape, dtype=arr.dtype)
    real_half = real_head_dim // 2
    pad_half = head_dim_padded // 2

    src_lo = [slice(None)] * arr.ndim
    dst_lo = [slice(None)] * arr.ndim
    src_lo[axis] = slice(0, real_half)
    dst_lo[axis] = slice(0, real_half)
    out[tuple(dst_lo)] = arr[tuple(src_lo)]

    src_hi = [slice(None)] * arr.ndim
    dst_hi = [slice(None)] * arr.ndim
    src_hi[axis] = slice(real_half, real_head_dim)
    dst_hi[axis] = slice(pad_half, pad_half + real_half)
    out[tuple(dst_hi)] = arr[tuple(src_hi)]
    return out


def _q_weight_pass(
    real_weight: np.ndarray,
    pass_heads: Sequence[int | None],
    real_head_dim: int,
    head_dim_padded: int,
    hidden: int,
    hidden_p: int,
) -> np.ndarray:
    out = np.zeros((hidden_p, len(pass_heads) * head_dim_padded), dtype=np.float16)
    for local_head, head in enumerate(pass_heads):
        if head is None:
            continue
        src = slice(head * real_head_dim, (head + 1) * real_head_dim)
        dst = slice(local_head * head_dim_padded, (local_head + 1) * head_dim_padded)
        out[:hidden, dst] = _embed_head_dim(
            real_weight[:hidden, src],
            axis=1,
            real_head_dim=real_head_dim,
            head_dim_padded=head_dim_padded,
        )
    return out


def _q_bias_pass(
    real_bias: np.ndarray | None,
    pass_heads: Sequence[int | None],
    real_head_dim: int,
    head_dim_padded: int,
) -> np.ndarray:
    out = np.zeros(len(pass_heads) * head_dim_padded, dtype=np.float32)
    if real_bias is None:
        return out
    for local_head, head in enumerate(pass_heads):
        if head is None:
            continue
        src = slice(head * real_head_dim, (head + 1) * real_head_dim)
        dst = slice(local_head * head_dim_padded, (local_head + 1) * head_dim_padded)
        out[dst] = _embed_head_dim(
            real_bias[src],
            axis=0,
            real_head_dim=real_head_dim,
            head_dim_padded=head_dim_padded,
        )
    return out


def _out_weight_pass(
    real_weight: np.ndarray,
    pass_heads: Sequence[int | None],
    real_head_dim: int,
    head_dim_padded: int,
    hidden: int,
    hidden_p: int,
) -> np.ndarray:
    out = np.zeros((len(pass_heads) * head_dim_padded, hidden_p), dtype=np.float16)
    for local_head, head in enumerate(pass_heads):
        if head is None:
            continue
        src = slice(head * real_head_dim, (head + 1) * real_head_dim)
        dst = slice(local_head * head_dim_padded, (local_head + 1) * head_dim_padded)
        out[dst, :hidden] = _embed_head_dim(
            real_weight[src, :hidden],
            axis=0,
            real_head_dim=real_head_dim,
            head_dim_padded=head_dim_padded,
        )
    return out


def _rope_vectors(
    cos_table: np.ndarray,
    sin_table: np.ndarray,
    position: int,
    heads: int,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    if position < 0 or position >= cos_table.shape[1]:
        raise ValueError(f"RoPE position {position} out of range")
    cos_half = np.asarray(cos_table[:half, position], dtype=np.float32)
    sin_half = np.asarray(sin_table[:half, position], dtype=np.float32)
    cos_head = np.concatenate([cos_half, cos_half])
    sin_head = np.concatenate([sin_half, -sin_half])
    return np.tile(cos_head, heads), np.tile(sin_head, heads)


def _half_swap_heads(values: np.ndarray, heads: int, head_dim: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1, order="F").reshape(heads, head_dim)
    half = head_dim // 2
    out = np.empty_like(array)
    out[:, :half] = array[:, half:]
    out[:, half:] = array[:, :half]
    return out.reshape(-1)


def _select_layer_item(obj: object | None, layer_idx: int, num_layers: int) -> object | None:
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "q_weight") and not hasattr(obj, "k_cache"):
        if len(obj) != num_layers:
            raise ValueError(f"expected {num_layers} per-layer entries, got {len(obj)}")
        return obj[layer_idx]
    return obj


def build_decode_golden_cases_optimized_padded(
    config: Mapping[str, object],
    weights: object | Sequence[object] | None = None,
    kv_cache: object | Sequence[object] | None = None,
    *,
    kv_mode: str | None = None,
    hidden_input: np.ndarray | None = None,
    attn_mask_full: np.ndarray | Sequence[np.ndarray] | None = None,
) -> list[DecodeGoldenCase]:
    validate_decode_config(config)
    plan = derive_layout_plan(config, kv_mode=kv_mode)

    hidden = plan.hidden_size
    hidden_p = plan.hidden_size_padded
    heads = plan.num_attention_heads
    real_head_dim = plan.head_dim
    head_dim_p = plan.head_dim_padded
    q_dim = plan.q_dim
    slice_per_head = plan.slice_per_head
    attention_passes = plan.attention_passes
    heads_per_pass = plan.heads_per_pass
    pass_hidden = plan.pass_hidden
    used_slices = plan.used_slices
    groups = plan.groups
    local_k = plan.chunk
    intermediate = plan.intermediate_size
    intermediate_p = plan.intermediate_size_padded
    num_kv_heads = plan.num_key_value_heads
    attention_length = plan.decode_attention_length
    kv_slice_count = plan.kv_slice_count
    kv_padding_a = plan.kv_padding_a
    kv_padding_b = plan.kv_padding_b
    kv_weight_k = hidden_p if kv_padding_b >= hidden_p else kv_padding_b
    rope_mode = plan.rope_mode
    rope_position = int(
        config.get("rope_query_position", config.get("kv_cache_initial_length", 0))
    )
    seed = int(config.get("random_seed", 0))
    rng = np.random.default_rng(seed)

    cos_table = sin_table = None
    if rope_mode in ("table", "dynamic"):
        from frontend.data_gen.data_loader import load_rope_tables

        cos_table, sin_table = load_rope_tables({**dict(config), "head_dim_padded": head_dim_p})

    cases: list[DecodeGoldenCase] = []
    reg = DECODE_OP_REGISTRY

    def _add(
        inst_id: str,
        op_name: str,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        *,
        layer_index: int,
        pass_id: int | None = None,
        kv_slot: int | None = None,
        group_scope: str | None = None,
    ) -> np.ndarray:
        inputs_f = tuple(np.require(np.asarray(t), requirements="F") for t in inputs)
        output_f = np.require(np.asarray(output), requirements="F")
        cases.append(
            DecodeGoldenCase(
                instance_id=inst_id,
                spec=reg[op_name],
                inputs=inputs_f,
                output=output_f,
                layer_index=layer_index,
                pass_id=pass_id,
                kv_slot=kv_slot,
                group_scope=group_scope,
            )
        )
        return output

    def _hvec(v: np.ndarray, dtype=None) -> np.ndarray:
        return as_vector(v, dtype=dtype)

    def _random_vector(length: int, low: float, high: float, dtype=np.float32) -> np.ndarray:
        return rng.uniform(low, high, length).astype(dtype)

    def _padded_random_vector(real_length: int, low: float, high: float, dtype=np.float32) -> np.ndarray:
        return pad_vector(_random_vector(real_length, low, high, dtype), hidden_p, dtype)

    legacy_two_pass_names = (
        plan.num_hidden_layers == 1 and attention_passes == 2 and plan.kv_mode == "replicate"
    )
    prev_ffn_out: np.ndarray | None = None

    for layer_idx in range(plan.num_hidden_layers):
        pfx = "" if plan.num_hidden_layers == 1 else f"l{layer_idx}_"
        weight_owner = _select_layer_item(weights, layer_idx, plan.num_hidden_layers)
        cache_owner = _select_layer_item(kv_cache, layer_idx, plan.num_hidden_layers)
        layer_mask = None
        if attn_mask_full is not None:
            if isinstance(attn_mask_full, (list, tuple)) and not isinstance(attn_mask_full, np.ndarray):
                layer_mask = np.asarray(attn_mask_full[layer_idx], dtype=np.float32)
            else:
                layer_mask = np.asarray(attn_mask_full, dtype=np.float32)

        def _norm_scale(attribute: str) -> np.ndarray:
            value = _real_vector(weight_owner, attribute, hidden)
            if value is None:
                value = _random_vector(hidden, 0.5, 1.5)
            return pad_vector(value, hidden_p, np.float32)

        # ------------------------------------------------------------------
        # Weights (preserving exact RNG draw order for 1-layer baselines)
        # ------------------------------------------------------------------
        q_weight_real = _real_matrix(weight_owner, "q_weight", (hidden, q_dim))
        if q_weight_real is None:
            q_weight_real = rng.uniform(-0.25, 0.25, (hidden, q_dim)).astype(np.float16)
        q_bias_real = _real_vector(weight_owner, "q_bias", q_dim)
        if q_bias_real is None and plan.has_qkv_bias:
            q_bias_real = _random_vector(q_dim, -0.5, 0.5)

        k_weight_real = pad_matrix_real(
            _real_matrix(weight_owner, "k_weight", (hidden, num_kv_heads * real_head_dim)),
            (hidden, num_kv_heads * real_head_dim),
            (kv_weight_k, num_kv_heads * real_head_dim),
            rng=rng,
        )
        k_bias_real = _real_vector(weight_owner, "k_bias", num_kv_heads * real_head_dim)
        if k_bias_real is None and plan.has_qkv_bias:
            k_bias_real = _random_vector(num_kv_heads * real_head_dim, -0.5, 0.5)

        v_weight_real = pad_matrix_real(
            _real_matrix(weight_owner, "v_weight", (hidden, num_kv_heads * real_head_dim)),
            (hidden, num_kv_heads * real_head_dim),
            (kv_weight_k, num_kv_heads * real_head_dim),
            rng=rng,
        )
        v_bias_real = _real_vector(weight_owner, "v_bias", num_kv_heads * real_head_dim)
        if v_bias_real is None and plan.has_qkv_bias:
            v_bias_real = _random_vector(num_kv_heads * real_head_dim, -0.5, 0.5)

        out_weight_real = _real_matrix(weight_owner, "out_weight", (q_dim, hidden))
        if out_weight_real is None:
            out_weight_real = rng.uniform(-0.25, 0.25, (q_dim, hidden)).astype(np.float16)

        gate_weight = pad_matrix_real(
            _real_matrix(weight_owner, "ffn_gate_weight", (hidden, intermediate)),
            (hidden, intermediate),
            (hidden_p, intermediate_p),
            rng=rng,
        )
        up_weight = pad_matrix_real(
            _real_matrix(weight_owner, "ffn_up_weight", (hidden, intermediate)),
            (hidden, intermediate),
            (hidden_p, intermediate_p),
            rng=rng,
        )
        down_weight = pad_matrix_real(
            _real_matrix(weight_owner, "ffn_down_weight", (intermediate, hidden)),
            (intermediate, hidden),
            (intermediate_p, hidden_p),
            rng=rng,
        )

        # Embed K/V head_dim into head_dim_padded per KV head.
        k_weight_heads = _embed_head_dim(
            k_weight_real.reshape(kv_weight_k, real_head_dim, num_kv_heads, order="F"),
            axis=1,
            real_head_dim=real_head_dim,
            head_dim_padded=head_dim_p,
        )
        v_weight_heads = _embed_head_dim(
            v_weight_real.reshape(kv_weight_k, real_head_dim, num_kv_heads, order="F"),
            axis=1,
            real_head_dim=real_head_dim,
            head_dim_padded=head_dim_p,
        )
        if k_bias_real is not None:
            k_bias_heads = _embed_head_dim(
                k_bias_real.reshape(real_head_dim, num_kv_heads, order="F"),
                axis=0,
                real_head_dim=real_head_dim,
                head_dim_padded=head_dim_p,
            )
        else:
            k_bias_heads = np.zeros((head_dim_p, num_kv_heads), dtype=np.float32, order="F")
        if v_bias_real is not None:
            v_bias_heads = _embed_head_dim(
                v_bias_real.reshape(real_head_dim, num_kv_heads, order="F"),
                axis=0,
                real_head_dim=real_head_dim,
                head_dim_padded=head_dim_p,
            )
        else:
            v_bias_heads = np.zeros((head_dim_p, num_kv_heads), dtype=np.float32, order="F")

        # ------------------------------------------------------------------
        # Shared Attention RMSNorm
        # ------------------------------------------------------------------
        if layer_idx == 0:
            if hidden_input is not None:
                hidden_source = pad_vector(hidden_input, hidden_p, np.float32)
            else:
                hidden_source = _padded_random_vector(hidden, -1.0, 1.0)
            op0_in_a = np.expand_dims(hidden_source.reshape(8, hidden_p // 8), 2)
            op0_out = _remote_summac_pe_partials(
                hidden_source.reshape(8, hidden_p // 8).ravel(order="F"),
                used_slices,
                hidden_p // used_slices,
            )
        else:
            assert prev_ffn_out is not None
            hidden_source = prev_ffn_out
            op0_in_a = _hvec(hidden_source)
            op0_out = _remote_summac_pe_partials(
                hidden_source,
                used_slices,
                hidden_p // used_slices,
            )

        _add(
            f"{pfx}attn_remote_summac",
            "prefill_remote_summac_fp32MN_fp32MN",
            (op0_in_a, _hvec(np.ones(1, dtype=np.float32))),
            _hvec(op0_out),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op1_out = np.asarray([remote_sum_fp32(op0_out)], dtype=np.float32)
        _add(
            f"{pfx}attn_decode_sum",
            "decode_sum_fp32N_fp32N",
            (_hvec(op0_out),),
            _hvec(op1_out),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op2_out = mac_sfu_rec_sqrt(op1_out, hidden, eps=plan.rms_norm_eps)
        _add(
            f"{pfx}attn_mac_SFU",
            "decode_mac_SFU_fp32N_fp32N",
            (_hvec(op1_out),),
            _hvec(op2_out),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op3_out = (hidden_source * np.float32(op2_out.item())).astype(np.float32)
        _add(
            f"{pfx}attn_mul_scale",
            "decode_mul_fp32N_fp32_fp32N",
            (_hvec(hidden_source), _hvec(op2_out)),
            _hvec(op3_out),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        attn_scale = _norm_scale("attn_norm")
        op4_out = (op3_out * attn_scale).astype(np.float16)
        _add(
            f"{pfx}attn_mul_cast",
            "decode_mul_fp32N_fp32N_fp16N",
            (_hvec(attn_scale), _hvec(op3_out)),
            _hvec(op4_out),
            layer_index=layer_idx,
            group_scope="global_28",
        )

        # ------------------------------------------------------------------
        # Per-head Q passes
        # ------------------------------------------------------------------
        def _build_q_pass(pass_id: int, tag: str, q_input: np.ndarray) -> np.ndarray:
            p_heads = plan.pass_q_heads[pass_id]
            q_weight = _q_weight_pass(
                q_weight_real, p_heads, real_head_dim, head_dim_p, hidden, hidden_p
            )
            q_bias = _q_bias_pass(q_bias_real, p_heads, real_head_dim, head_dim_p)

            q_gemv = gemv_fp32_accumulate(q_weight, q_input.reshape(-1)).astype(np.float16)
            _add(
                f"{pfx}q_gemv_{tag}",
                "decode_gemv_ring",
                (np.expand_dims(q_weight, 2), _hvec(q_input)),
                _hvec(q_gemv),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_q",
            )
            q_add = _elementwise_add(q_gemv, q_bias).astype(np.float32)
            _add(
                f"{pfx}q_add_residual_{tag}",
                "decode_add_fp16N_fp32N_fp32N",
                (_hvec(q_gemv), _hvec(q_bias)),
                _hvec(q_add),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_q",
            )
            if rope_mode in ("table", "dynamic"):
                assert cos_table is not None and sin_table is not None
                q_cos_table, q_sin_table = _rope_vectors(
                    cos_table, sin_table, rope_position, heads_per_pass, head_dim_p
                )
                q_cos = (q_add * q_cos_table).astype(np.float32)
                q_sin = (q_add * q_sin_table).astype(np.float32)
                q_sin_routed = _half_swap_heads(q_sin, heads_per_pass, head_dim_p)
                q_merge = (q_cos + q_sin_routed).astype(np.float16)
                _add(
                    f"{pfx}q_rope_cos_{tag}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(q_add), _hvec(q_cos_table)),
                    _hvec(q_cos),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
                _add(
                    f"{pfx}q_rope_sin_{tag}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(q_add), _hvec(q_sin_table)),
                    _hvec(q_sin),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
                _add(
                    f"{pfx}q_rope_merge_{tag}",
                    "decode_add_fp32N_fp32N_fp16N",
                    (_hvec(q_cos), _hvec(q_sin_routed)),
                    _hvec(q_merge),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
            else:
                q_cos = np.asarray(q_add, dtype=np.float32).copy()
                _add(
                    f"{pfx}q_rope_cos_{tag}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(q_add), _hvec(np.ones(pass_hidden, dtype=np.float32))),
                    _hvec(q_cos),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
                q_sin = np.zeros(pass_hidden, dtype=np.float32)
                _add(
                    f"{pfx}q_rope_sin_{tag}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(q_add), _hvec(np.zeros(pass_hidden, dtype=np.float32))),
                    _hvec(q_sin),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
                q_merge = (q_cos + q_sin).astype(np.float16)
                _add(
                    f"{pfx}q_rope_merge_{tag}",
                    "decode_add_fp32N_fp32N_fp16N",
                    (_hvec(q_cos), _hvec(q_sin)),
                    _hvec(q_merge),
                    layer_index=layer_idx,
                    pass_id=pass_id,
                    group_scope="pass_q",
                )
            return q_merge

        q_passes: list[np.ndarray] = []
        for p_idx in range(attention_passes):
            tag = ("A", "B")[p_idx] if legacy_two_pass_names else f"p{p_idx}"
            q_passes.append(_build_q_pass(p_idx, tag, op4_out))

        # ------------------------------------------------------------------
        # Shared KV RMSNorm
        # ------------------------------------------------------------------
        if layer_idx == 0:
            if hidden_input is not None:
                kv_input_full = pad_vector(hidden_input, hidden_p, np.float32)
            else:
                kv_input_full = _padded_random_vector(hidden, -1.0, 1.0)
        else:
            assert prev_ffn_out is not None
            kv_input_full = prev_ffn_out

        kv_input_eff = kv_input_full[:kv_weight_k]
        op15_out = _remote_summac_pe_partials(
            kv_input_eff.reshape(8, kv_weight_k // 8).ravel(order="F"),
            kv_slice_count,
            kv_padding_a,
        )
        _add(
            f"{pfx}kv_remote_summac",
            "prefill_remote_summac_4slice_fp32MN_fp32MN",
            (
                np.expand_dims(kv_input_eff.reshape(8, kv_weight_k // 8), 2),
                _hvec(np.ones(1, dtype=np.float32)),
            ),
            _hvec(op15_out),
            layer_index=layer_idx,
            group_scope="kv_shared_4",
        )
        op16_out = np.asarray([remote_sum_fp32(op15_out)], dtype=np.float32)
        _add(
            f"{pfx}kv_decode_sum",
            "decode_sum_fp32N_fp32N",
            (_hvec(op15_out),),
            _hvec(op16_out),
            layer_index=layer_idx,
            group_scope="kv_shared_4",
        )
        op17_out = mac_sfu_rec_sqrt(op16_out, hidden, eps=plan.rms_norm_eps)
        _add(
            f"{pfx}kv_mac_SFU",
            "decode_mac_SFU_fp32N_fp32N",
            (_hvec(op16_out),),
            _hvec(op17_out),
            layer_index=layer_idx,
            group_scope="kv_shared_4",
        )
        op18_out = (kv_input_eff * np.float32(op17_out.item())).astype(np.float32)
        _add(
            f"{pfx}kv_mul_scale",
            "decode_mul_fp32N_fp32_fp32N",
            (_hvec(kv_input_eff), _hvec(op17_out)),
            _hvec(op18_out),
            layer_index=layer_idx,
            group_scope="kv_shared_4",
        )
        kv_scale = _norm_scale("attn_norm")[:kv_weight_k]
        op19_out = (op18_out * kv_scale).astype(np.float16)
        _add(
            f"{pfx}kv_mul_cast",
            "decode_mul_fp32N_fp32N_fp16N",
            (_hvec(kv_scale), _hvec(op18_out)),
            _hvec(op19_out),
            layer_index=layer_idx,
            group_scope="kv_shared_4",
        )

        # ------------------------------------------------------------------
        # K/V projection + RoPE branches ("replicate" or "k_local")
        # ------------------------------------------------------------------
        if plan.kv_mode == "replicate":
            kv_dim_p = num_kv_heads * head_dim_p
            k_weight_flat = k_weight_heads.reshape(kv_weight_k, kv_dim_p, order="F")
            v_weight_flat = v_weight_heads.reshape(kv_weight_k, kv_dim_p, order="F")
            res_k = k_bias_heads.reshape(kv_dim_p, order="F")
            res_v = v_bias_heads.reshape(kv_dim_p, order="F")

            k_gemv_out = gemv_fp32_accumulate(k_weight_flat, op19_out.reshape(-1)).astype(np.float16)
            _add(
                f"{pfx}k_gemv",
                "decode_gemv_ring",
                (np.expand_dims(k_weight_flat, 2), _hvec(op19_out)),
                _hvec(k_gemv_out),
                layer_index=layer_idx,
                group_scope="kv_shared_4",
            )
            k_add_out = _elementwise_add(k_gemv_out, res_k).astype(np.float32)
            _add(
                f"{pfx}k_add_residual",
                "decode_add_fp16N_fp32N_fp32N",
                (_hvec(k_gemv_out), _hvec(res_k)),
                _hvec(k_add_out),
                layer_index=layer_idx,
                group_scope="kv_shared_4",
            )
            if rope_mode in ("table", "dynamic"):
                assert cos_table is not None and sin_table is not None
                k_cos_table, k_sin_table = _rope_vectors(
                    cos_table, sin_table, rope_position, num_kv_heads, head_dim_p
                )
                k_cos = (k_add_out * k_cos_table).astype(np.float32)
                k_sin = (k_add_out * k_sin_table).astype(np.float32)
                k_sin_routed = _half_swap_heads(k_sin, num_kv_heads, head_dim_p)
                k_merge = (k_cos + k_sin_routed).astype(np.float16)
                _add(
                    f"{pfx}k_rope_cos",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(k_add_out), _hvec(k_cos_table)),
                    _hvec(k_cos),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
                _add(
                    f"{pfx}k_rope_sin",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(k_add_out), _hvec(k_sin_table)),
                    _hvec(k_sin),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
                _add(
                    f"{pfx}k_rope_merge",
                    "decode_add_fp32N_fp32N_fp16N",
                    (_hvec(k_cos), _hvec(k_sin_routed)),
                    _hvec(k_merge),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
            else:
                k_cos = np.asarray(k_add_out, dtype=np.float32).copy()
                _add(
                    f"{pfx}k_rope_cos",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(k_add_out), _hvec(np.ones(kv_dim_p, dtype=np.float32))),
                    _hvec(k_cos),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
                k_sin = np.zeros(kv_dim_p, dtype=np.float32)
                _add(
                    f"{pfx}k_rope_sin",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (_hvec(k_add_out), _hvec(np.zeros(kv_dim_p, dtype=np.float32))),
                    _hvec(k_sin),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
                k_merge = (k_cos + k_sin).astype(np.float16)
                _add(
                    f"{pfx}k_rope_merge",
                    "decode_add_fp32N_fp32N_fp16N",
                    (_hvec(k_cos), _hvec(k_sin)),
                    _hvec(k_merge),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )

            v_gemv_out = gemv_fp32_accumulate(v_weight_flat, op19_out.reshape(-1)).astype(np.float16)
            _add(
                f"{pfx}v_gemv",
                "decode_gemv_ring",
                (np.expand_dims(v_weight_flat, 2), _hvec(op19_out)),
                _hvec(v_gemv_out),
                layer_index=layer_idx,
                group_scope="kv_shared_4",
            )
            if plan.has_qkv_bias:
                v_add_out = _elementwise_add(res_v, v_gemv_out).astype(np.float16)
                _add(
                    f"{pfx}v_add_residual",
                    "decode_add_fp32N_fp16N_fp16N",
                    (_hvec(res_v), _hvec(v_gemv_out)),
                    _hvec(v_add_out),
                    layer_index=layer_idx,
                    group_scope="kv_shared_4",
                )
        else:
            # kv_mode == "k_local": emit k_local independent single-head-per-group branches
            for slot_idx in range(plan.k_local):
                slot_sfx = f"_s{slot_idx}"
                slot_row = plan.slot_kv[slot_idx]
                k_w_slot = np.zeros((kv_weight_k, head_dim_p, groups), dtype=np.float16, order="F")
                v_w_slot = np.zeros((kv_weight_k, head_dim_p, groups), dtype=np.float16, order="F")
                k_b_slot = np.zeros((head_dim_p, groups), dtype=np.float32, order="F")
                v_b_slot = np.zeros((head_dim_p, groups), dtype=np.float32, order="F")
                k_out_slot = np.zeros((head_dim_p, groups), dtype=np.float16, order="F")
                v_out_slot = np.zeros((head_dim_p, groups), dtype=np.float16, order="F")
                a_vec = op19_out.reshape(-1)
                for g_idx, kv_id in enumerate(slot_row):
                    if kv_id is None:
                        continue
                    k_w_slot[:, :, g_idx] = k_weight_heads[:, :, kv_id]
                    v_w_slot[:, :, g_idx] = v_weight_heads[:, :, kv_id]
                    k_b_slot[:, g_idx] = k_bias_heads[:, kv_id]
                    v_b_slot[:, g_idx] = v_bias_heads[:, kv_id]
                    k_out_slot[:, g_idx] = gemv_fp32_accumulate(k_w_slot[:, :, g_idx], a_vec).astype(
                        np.float16
                    )
                    v_out_slot[:, g_idx] = gemv_fp32_accumulate(v_w_slot[:, :, g_idx], a_vec).astype(
                        np.float16
                    )

                k_out_3d = np.expand_dims(k_out_slot, 2)
                k_b_3d = np.expand_dims(k_b_slot, 2)
                v_out_3d = np.expand_dims(v_out_slot, 2)
                v_b_3d = np.expand_dims(v_b_slot, 2)

                _add(
                    f"{pfx}k_gemv{slot_sfx}",
                    "decode_gemv_ring",
                    (k_w_slot, _hvec(op19_out)),
                    k_out_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                k_add_3d = (k_out_3d.astype(np.float32) + k_b_3d.astype(np.float32)).astype(
                    np.float32
                )
                _add(
                    f"{pfx}k_add_residual{slot_sfx}",
                    "decode_add_fp16N_fp32N_fp32N",
                    (k_out_3d, k_b_3d),
                    k_add_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                if rope_mode in ("table", "dynamic"):
                    assert cos_table is not None and sin_table is not None
                    k_cos_vec, k_sin_vec = _rope_vectors(
                        cos_table, sin_table, rope_position, groups, head_dim_p
                    )
                    k_cos_t = np.require(
                        k_cos_vec.reshape(groups, head_dim_p).T[:, :, None],
                        requirements="F",
                    )
                    k_sin_t = np.require(
                        k_sin_vec.reshape(groups, head_dim_p).T[:, :, None],
                        requirements="F",
                    )
                    k_cos_3d = (k_add_3d * k_cos_t).astype(np.float32)
                    k_sin_3d = (k_add_3d * k_sin_t).astype(np.float32)
                    k_sin_routed_3d = _half_swap_heads(k_sin_3d, groups, head_dim_p).reshape(
                        groups, head_dim_p
                    ).T[:, :, None]
                    k_merge_3d = (k_cos_3d + k_sin_routed_3d).astype(np.float16)
                else:
                    k_cos_t = np.ones((head_dim_p, groups, 1), dtype=np.float32, order="F")
                    k_sin_t = np.zeros((head_dim_p, groups, 1), dtype=np.float32, order="F")
                    k_cos_3d = k_add_3d.copy()
                    k_sin_3d = np.zeros_like(k_add_3d)
                    k_merge_3d = (k_cos_3d + k_sin_3d).astype(np.float16)

                _add(
                    f"{pfx}k_rope_cos{slot_sfx}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (k_add_3d, k_cos_t),
                    k_cos_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                _add(
                    f"{pfx}k_rope_sin{slot_sfx}",
                    "decode_mul_fp32N_fp32N_fp32N",
                    (k_add_3d, k_sin_t),
                    k_sin_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                _add(
                    f"{pfx}k_rope_merge{slot_sfx}",
                    "decode_add_fp32N_fp32N_fp16N",
                    (k_cos_3d, k_sin_routed_3d if rope_mode in ("table", "dynamic") else k_sin_3d),
                    k_merge_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                _add(
                    f"{pfx}v_gemv{slot_sfx}",
                    "decode_gemv_ring",
                    (v_w_slot, _hvec(op19_out)),
                    v_out_3d,
                    layer_index=layer_idx,
                    kv_slot=slot_idx,
                    group_scope="kv_slot",
                )
                if plan.has_qkv_bias:
                    v_add_3d = (v_b_3d.astype(np.float32) + v_out_3d.astype(np.float32)).astype(
                        np.float16
                    )
                    _add(
                        f"{pfx}v_add_residual{slot_sfx}",
                        "decode_add_fp32N_fp16N_fp16N",
                        (v_b_3d, v_out_3d),
                        v_add_3d,
                        layer_index=layer_idx,
                        kv_slot=slot_idx,
                        group_scope="kv_slot",
                    )

        # ------------------------------------------------------------------
        # KV cache / GQA or k_local mapping
        # ------------------------------------------------------------------
        valid_cache = (
            cache_owner is not None
            and hasattr(cache_owner, "k_cache")
            and np.asarray(cache_owner.k_cache).shape
            == (real_head_dim, attention_length, num_kv_heads)
        )
        if valid_cache:
            kc_real = np.asarray(cache_owner.k_cache, dtype=np.float16)
            vc_real = np.asarray(cache_owner.v_cache, dtype=np.float16)
        else:
            kc_real = _random_vector(
                real_head_dim * attention_length * num_kv_heads, -0.25, 0.25
            ).reshape(real_head_dim, attention_length, num_kv_heads, order="F").astype(np.float16)
            vc_real = _random_vector(
                real_head_dim * attention_length * num_kv_heads, -0.25, 0.25
            ).reshape(real_head_dim, attention_length, num_kv_heads, order="F").astype(np.float16)

        if rope_mode == "passthrough":
            from frontend.data_gen.decode_ops import _rope_inverse_rot

            kc_real = _rope_inverse_rot(kc_real)

        kc = _embed_head_dim(kc_real, axis=0, real_head_dim=real_head_dim, head_dim_padded=head_dim_p)
        vc = _embed_head_dim(vc_real, axis=0, real_head_dim=real_head_dim, head_dim_padded=head_dim_p)

        def _q_to_kv_replicate(head: int) -> int:
            if head >= heads:
                return head % num_kv_heads
            return q_head_to_kv_head(head, heads, num_kv_heads)

        # ------------------------------------------------------------------
        # Per-head attention passes
        # ------------------------------------------------------------------
        sm_scale = np.float32(1.0 / np.sqrt(float(real_head_dim)))
        if layer_mask is None:
            # Sample in replicate pass-column order and index by logical real_q so
            # k_local and replicate apply the same mask to each logical Q head.
            mask_draw_passes = (
                attention_passes
                if plan.kv_mode == "replicate"
                else (heads + heads_per_pass - 1) // heads_per_pass
            )
            sampled_passes = [
                rng.uniform(-0.5, 0.5, (attention_length, heads_per_pass)).astype(np.float32)
                for _ in range(mask_draw_passes)
            ]
            layer_mask = np.concatenate(sampled_passes, axis=1)[:, :heads]

        def _build_attention_pass(pass_id: int, tag: str, q_out: np.ndarray) -> np.ndarray:
            p_heads = plan.pass_q_heads[pass_id]
            q_per_head = q_out.reshape(heads_per_pass, head_dim_p).astype(np.float16)

            k_cache_pass = np.zeros(
                (head_dim_p, attention_length, heads_per_pass), dtype=np.float16, order="F"
            )
            v_cache_pass = np.zeros(
                (head_dim_p, attention_length, heads_per_pass), dtype=np.float16, order="F"
            )
            if plan.kv_mode == "k_local":
                slot_row = plan.slot_kv[plan.pass_to_slot[pass_id]]
                for local_head, kv_head in enumerate(slot_row):
                    if kv_head is None:
                        continue
                    k_cache_pass[:, :, local_head] = kc[:, :, kv_head]
                    v_cache_pass[:, :, local_head] = vc[:, :, kv_head]
            else:
                for local_head in range(heads_per_pass):
                    kv_head = _q_to_kv_replicate(pass_id * heads_per_pass + local_head)
                    k_cache_pass[:, :, local_head] = kc[:, :, kv_head]
                    v_cache_pass[:, :, local_head] = vc[:, :, kv_head]

            qkt_partial = np.empty(
                (attention_length, slice_per_head, heads_per_pass),
                dtype=np.float32,
                order="F",
            )
            for local_head in range(heads_per_pass):
                for local_slice in range(slice_per_head):
                    start = local_slice * local_k
                    end = start + local_k
                    qkt_partial[:, local_slice, local_head] = gemv_fp32_accumulate(
                        k_cache_pass[start:end, :, local_head].astype(np.float32),
                        q_per_head[local_head, start:end].astype(np.float32),
                    )

            _add(
                f"{pfx}attn_qkt_{tag}",
                "decode_gemv_local_qkt",
                (
                    k_cache_pass,
                    np.asarray(np.expand_dims(q_per_head.T, 2), dtype=np.float16),
                ),
                qkt_partial,
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            attn_scores_2d = qkt_partial.sum(axis=1)
            _add(
                f"{pfx}attn_qkt_remote_sum_{tag}",
                "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN",
                (qkt_partial, _hvec(np.ones(1, dtype=np.float32))),
                np.expand_dims(attn_scores_2d, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            attn_mask = np.zeros((attention_length, heads_per_pass), dtype=np.float32)
            for local_head, real_q in enumerate(p_heads):
                if real_q is not None:
                    attn_mask[:, local_head] = layer_mask[:, real_q]

            op_masked = attn_scores_2d * sm_scale + attn_mask
            _add(
                f"{pfx}attn_add_mask_{tag}",
                "decode_mac_fp32N_fp32N_fp32N",
                (np.expand_dims(attn_scores_2d, 2), np.expand_dims(attn_mask, 2)),
                np.expand_dims(op_masked, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            op_max = np.max(op_masked, axis=0, keepdims=True).astype(np.float32)
            _add(
                f"{pfx}attn_max_{tag}",
                "decode_max_fp32N_fp32N",
                (np.expand_dims(op_masked, 2),),
                np.expand_dims(op_max, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            op_exp = np.exp(op_masked - op_max).astype(np.float32)
            _add(
                f"{pfx}attn_sub_SFU_{tag}",
                "decode_sub_SFU_fp32N_fp32_fp32N",
                (np.expand_dims(op_masked, 2), np.expand_dims(op_max, 2)),
                np.expand_dims(op_exp, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            op_rec = (np.float32(1.0) / op_exp.sum(axis=0, keepdims=True)).astype(np.float32)
            _add(
                f"{pfx}attn_sum_rec_{tag}",
                "decode_sum_rec_fp32N_fp32N",
                (np.expand_dims(op_exp, 2),),
                np.expand_dims(op_rec, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            op_soft = (op_exp * op_rec).astype(np.float16)
            _add(
                f"{pfx}attn_mul_softmax_{tag}",
                "decode_mul_fp32N_fp32_fp16N",
                (np.expand_dims(op_exp, 2), np.expand_dims(op_rec, 2)),
                np.expand_dims(op_soft, 2),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            sv_partial = np.empty(
                (local_k, slice_per_head, heads_per_pass),
                dtype=np.float16,
                order="F",
            )
            for local_head in range(heads_per_pass):
                for local_slice in range(slice_per_head):
                    start = local_slice * local_k
                    end = start + local_k
                    sv_partial[:, local_slice, local_head] = gemv_fp32_accumulate(
                        np.asarray(v_cache_pass[start:end, :, local_head].T, dtype=np.float32),
                        op_soft[:, local_head].astype(np.float32),
                    ).astype(np.float16)

            _add(
                f"{pfx}attn_sv_{tag}",
                "decode_gemv_local",
                (
                    v_cache_pass,
                    np.asarray(np.expand_dims(op_soft, 2), dtype=np.float16),
                ),
                sv_partial,
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_attn",
            )

            out_weight = _out_weight_pass(
                out_weight_real, p_heads, real_head_dim, head_dim_p, hidden, hidden_p
            )
            attn_flat = sv_partial.reshape(-1, order="F")[:pass_hidden].astype(np.float16)
            out_partial = gemv_fp32_accumulate(out_weight, attn_flat).astype(np.float16)
            _add(
                f"{pfx}out_gemv_{tag}",
                "decode_gemv_ring",
                (np.expand_dims(out_weight, 2), _hvec(attn_flat)),
                _hvec(out_partial),
                layer_index=layer_idx,
                pass_id=pass_id,
                group_scope="pass_out",
            )
            return out_partial

        out_partials: list[np.ndarray] = []
        for p_idx in range(attention_passes):
            tag = ("A", "B")[p_idx] if legacy_two_pass_names else f"p{p_idx}"
            out_partials.append(_build_attention_pass(p_idx, tag, q_passes[p_idx]))

        # ------------------------------------------------------------------
        # Combine output-projection partials (residual only once)
        # ------------------------------------------------------------------
        combined = hidden_source.astype(np.float32)
        for p_idx, out_partial in enumerate(out_partials):
            tag = ("A", "B")[p_idx] if legacy_two_pass_names else f"p{p_idx}"
            combined = _elementwise_add(combined, out_partial).astype(np.float32)
            _add(
                f"{pfx}out_add_residual_{tag}",
                "decode_add_fp32N_fp16N_fp32N",
                (_hvec(hidden_source if p_idx == 0 else prev_combined), _hvec(out_partial)),
                _hvec(combined),
                layer_index=layer_idx,
                group_scope="global_28",
            )
            prev_combined = combined

        # ------------------------------------------------------------------
        # Shared FFN
        # ------------------------------------------------------------------
        ffn_src = combined.reshape(-1)
        op_ffn_sum_a = _remote_summac_pe_partials(
            ffn_src,
            used_slices,
            hidden_p // used_slices,
        )
        _add(
            f"{pfx}ffn_remote_summac",
            "prefill_remote_summac_fp32MN_fp32MN",
            (
                _hvec(ffn_src),
                _hvec(np.ones(1, dtype=np.float32)),
            ),
            _hvec(op_ffn_sum_a),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_ffn_sum = np.asarray([remote_sum_fp32(op_ffn_sum_a)], dtype=np.float32)
        _add(
            f"{pfx}ffn_decode_sum",
            "decode_sum_fp32N_fp32N",
            (_hvec(op_ffn_sum_a),),
            _hvec(op_ffn_sum),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_ffn_sfu = mac_sfu_rec_sqrt(op_ffn_sum, hidden, eps=plan.rms_norm_eps)
        _add(
            f"{pfx}ffn_mac_SFU",
            "decode_mac_SFU_fp32N_fp32N",
            (_hvec(op_ffn_sum),),
            _hvec(op_ffn_sfu),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_ffn_scale = (ffn_src * np.float32(op_ffn_sfu.item())).astype(np.float32)
        _add(
            f"{pfx}ffn_mul_scale",
            "decode_mul_fp32N_fp32_fp32N",
            (_hvec(ffn_src), _hvec(op_ffn_sfu)),
            _hvec(op_ffn_scale),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        ffn_scale = _norm_scale("ffn_norm")
        op_ffn_cast = (op_ffn_scale * ffn_scale).astype(np.float16)
        _add(
            f"{pfx}ffn_mul_cast",
            "decode_mul_fp32N_fp32N_fp16N",
            (_hvec(ffn_scale), _hvec(op_ffn_scale)),
            _hvec(op_ffn_cast),
            layer_index=layer_idx,
            group_scope="global_28",
        )

        op_gate = gemv_fp32_accumulate(gate_weight, op_ffn_cast.reshape(-1)).astype(np.float16)
        _add(
            f"{pfx}ffn_gate_gemv",
            "decode_gemv_ring",
            (np.expand_dims(gate_weight, 2), _hvec(op_ffn_cast)),
            _hvec(op_gate),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_up = gemv_fp32_accumulate(up_weight, op_ffn_cast.reshape(-1)).astype(np.float16)
        _add(
            f"{pfx}ffn_up_gemv",
            "decode_gemv_ring",
            (np.expand_dims(up_weight, 2), _hvec(op_ffn_cast)),
            _hvec(op_up),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_silu = _silu_fp32(op_gate).astype(np.float32)
        _add(
            f"{pfx}ffn_silu",
            "decode_silu_fp16N_fp32N",
            (_hvec(op_gate),),
            _hvec(op_silu),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_glu = _elementwise_mul(op_silu, op_up.astype(np.float32)).astype(np.float16)
        _add(
            f"{pfx}ffn_gate_up_mul",
            "decode_mul_fp32N_fp16N_fp16N",
            (_hvec(op_silu), _hvec(op_up)),
            _hvec(op_glu),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_down = gemv_fp32_accumulate(down_weight, op_glu.reshape(-1)).astype(np.float16)
        _add(
            f"{pfx}ffn_out_gemv",
            "decode_gemv_ring",
            (np.expand_dims(down_weight, 2), _hvec(op_glu)),
            _hvec(op_down),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        op_ffn_res = _elementwise_add(op_down, ffn_src).astype(np.float32)
        _add(
            f"{pfx}ffn_add_residual",
            "decode_add_fp32N_fp16N_fp32N",
            (_hvec(ffn_src), _hvec(op_down)),
            _hvec(op_ffn_res),
            layer_index=layer_idx,
            group_scope="global_28",
        )
        prev_ffn_out = op_ffn_res.reshape(-1)

    print(
        f"[decode-layer-full] {len(cases)} layer instances "
        f"({len({c.spec.name for c in cases})} operator types, "
        f"{plan.num_hidden_layers} layers, {attention_passes} passes x {heads_per_pass} heads, "
        f"kv_mode={plan.kv_mode}(k_local={plan.k_local}), hidden {hidden}->{hidden_p})"
    )
    return cases
