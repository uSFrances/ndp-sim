"""Reference models and metadata for the currently supported Decode operators."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.layout_plan import align_up, derive_layout_plan, is_multi_pass_config  # noqa: E402


@dataclass(frozen=True)
class DecodeOperatorSpec:
    op_id: str
    name: str
    input_ports: tuple[str, ...]
    slice_policy: str
    hardware_json: str


@dataclass(frozen=True)
class DecodeGoldenCase:
    """A single operator instance within the decode layer trace."""
    instance_id: str          # unique id within the layer, e.g. "attn_rms_norm_summac"
    spec: DecodeOperatorSpec  # operator type this instance uses
    inputs: tuple[np.ndarray, ...]
    output: np.ndarray
    layer_index: int | None = None
    pass_id: int | None = None
    kv_slot: int | None = None
    group_scope: str | None = None


SUPPORTED_DECODE_OPERATORS: tuple[DecodeOperatorSpec, ...] = (
    # -- RMS Norm chain (fp32) -----------------------------------------------
    DecodeOperatorSpec(
        "op0", "decode_summac_fp32N_fp32N",
        ("A",), "summac_hidden", "decode_summac_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op1", "decode_remote_sum_fp32N_fp32N",
        ("A",), "remote_sum", "decode_remote_sum_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op2", "decode_mac_SFU_fp32N_fp32N",
        ("A",), "scalar_replicate", "decode_mac_SFU_fp32N_fp32N.json",
    ),
    # -- RMS Norm scale + cast -----------------------------------------------
    DecodeOperatorSpec(
        "op3", "decode_mul_fp32N_fp32_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    DecodeOperatorSpec(
        "op4", "decode_mul_fp32N_fp32N_fp16N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    # -- GEMV Ring (Q projection) + residual add -----------------------------
    DecodeOperatorSpec(
        "op5", "decode_gemv_ring",
        ("B", "A"), "gemv_ring", "decode_gemv_ring.json",
    ),
    DecodeOperatorSpec(
        "op6", "decode_add_fp16N_fp32N_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_add_fp16N_fp32N_fp32N.json",
    ),
    # -- Element-wise vector ops (RoPE cos/sin/merge) -----------------------
    DecodeOperatorSpec(
        "op7", "decode_mul_fp32N_fp32N_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    DecodeOperatorSpec(
        "op8", "decode_mul_fp32N_fp32N_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    DecodeOperatorSpec(
        "op9", "decode_add_fp32N_fp32N_fp16N",
        ("A", "B"), "hidden_elementwise", "decode_add_fp16N_fp32N_fp32N.json",
    ),
    # -- Attention: max / sub / sum_rec / softmax-mul ------------------------
    DecodeOperatorSpec(
        "op10", "decode_max_fp32N_fp32N",
        ("A",), "head_reduction", "decode_max_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op11", "decode_sub_SFU_fp32N_fp32_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_max_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op12", "decode_sum_rec_fp32N_fp32N",
        ("A",), "head_reduction", "decode_sum_rec_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op13", "decode_mul_fp32N_fp32_fp16N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    # -- GEMV Local (SV) ----------------------------------------------------
    DecodeOperatorSpec(
        "op14", "decode_gemv_local",
        ("B", "A"), "gemv_local", "decode_gemv_local.json",
    ),
    # -- Output GEMV + residual ----------------------------------------------
    DecodeOperatorSpec(
        "op15", "decode_add_fp32N_fp16N_fp32N",
        ("A", "B"), "hidden_elementwise", "decode_add_fp16N_fp32N_fp32N.json",
    ),
    # -- FFN: SiLU / gate×up / standalone variants --------------------------
    DecodeOperatorSpec(
        "op16", "decode_silu_fp16N_fp32N",
        ("A",), "hidden_elementwise", "decode_sum_rec_fp32N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op17", "decode_mul_fp32N_fp16N_fp16N",
        ("A", "B"), "hidden_elementwise", "decode_mul_fp32N_fp32N_fp16N.json",
    ),
    # -- GEMV Local QK^T (fp32 output, for op22) ----------------------------
    DecodeOperatorSpec(
        "op_gemv_local_qkt", "decode_gemv_local_qkt",
        ("B", "A"), "gemv_local", "decode_gemv_local_qkt.json",
    ),
    # -- remote_sum 4slice fp32→fp32 (for op23, fp32 partials in) -----------
    DecodeOperatorSpec(
        "op_remote_sum_4slice_fp32", "prefill_remote_sum_4slice_fp32MN_fp32MN",
        ("A",), "remote_sum", "prefill_remote_sum_4slice_fp32MN_fp32MN.json",
    ),
    # -- Additional element-wise ops used in the 43-op layer -----------------
    DecodeOperatorSpec(
        "op_add_fp32_fp16", "decode_add_fp32N_fp16N_fp16N",
        ("A", "B"), "hidden_elementwise", "decode_add_fp16N_fp16N_fp32N.json",
    ),
    DecodeOperatorSpec(
        "op_mac_fp32_fp32", "decode_mac_fp32N_fp32N_fp32N",
        ("A", "C"), "hidden_elementwise", "decode_add_fp16N_fp32N_fp32N.json",
    ),
    # -- Optimized variants (prefill_remote_summac + decode_sum) ------------
    DecodeOperatorSpec(
        "op_remote_summac_28", "prefill_remote_summac_fp32MN_fp32MN",
        ("A", "B"), "remote_summac", "prefill_remote_summac_fp32MN_fp32MN.json",
    ),
    DecodeOperatorSpec(
        "op_remote_summac_4s", "prefill_remote_summac_4slice_fp32MN_fp32MN",
        ("A", "B"), "remote_summac", "prefill_remote_summac_4slice_fp32MN_fp32MN.json",
    ),
    DecodeOperatorSpec(
        "op_decode_sum", "decode_sum_fp32N_fp32N",
        ("A",), "remote_sum", "decode_remote_sum_fp32N_fp32N.json",
    ),
    # -- Optimized QKT merge (prefill_remote_sum_qkt_4slice) ------------------
    DecodeOperatorSpec(
        "op_remote_sum_qkt", "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN",
        ("A", "B"), "remote_sum", "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN.json",
    ),
)

DECODE_OP_REGISTRY: Mapping[str, DecodeOperatorSpec] = {
    spec.name: spec for spec in SUPPORTED_DECODE_OPERATORS
}


def resolve_target_names(target: str) -> list[str]:
    normalized = target.strip()
    if normalized == "all":
        return [spec.name for spec in SUPPORTED_DECODE_OPERATORS]
    if normalized in DECODE_OP_REGISTRY:
        return [normalized]
    prefixed = normalized if normalized.startswith("decode_") else f"decode_{normalized}"
    if prefixed in DECODE_OP_REGISTRY:
        return [prefixed]
    raise ValueError(
        f"unsupported Decode operator {target!r}; expected one of: "
        + ", ".join(DECODE_OP_REGISTRY)
    )


def load_decode_config(path: str | Path) -> dict[str, object]:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    plan = derive_layout_plan(raw)
    config: dict[str, object] = dict(raw)
    config.setdefault("num_attention_heads_padded", plan.num_attention_heads_padded)
    config.setdefault("hidden_size_padded", plan.hidden_size_padded)
    config.setdefault("heads_per_group", int(raw.get("heads_per_group", 1)))
    config.setdefault("attention_passes", plan.attention_passes)
    config.setdefault("heads_per_pass", plan.heads_per_pass)
    config.setdefault("kv_slice_count", plan.kv_slice_count)
    config.setdefault("kv_padding_a", plan.kv_padding_a)
    config.setdefault("kv_padding_b", plan.kv_padding_b)
    if "head_dim_padded" in raw or plan.head_dim_padded != plan.head_dim:
        config.setdefault("head_dim_padded", plan.head_dim_padded)
    if "intermediate_size_padded" in raw or plan.intermediate_size_padded != plan.intermediate_size:
        config.setdefault("intermediate_size_padded", plan.intermediate_size_padded)
    validate_decode_config(config)
    return config


def decode_padded_dims(config: Mapping[str, object]) -> dict[str, int]:
    """Return real and hardware-padded Decode dimensions.

    Real dimensions describe the model (`hidden_size=1536`, `heads=12`).
    Padded dimensions describe the 28-slice hardware layout
    (`hidden_size_padded=1792`, `num_attention_heads_padded=14`).  When
    optional ``*_padded`` keys are absent, omitted layout fields are derived
    directly without enforcing global ``heads % kv_heads == 0`` (so per-pass
    7-head slice views also work).
    """
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    heads = int(config["num_attention_heads"])
    head_dim_real = int(config["head_dim"])
    slice_per_head = int(config["slice_per_head"])
    used_slices = int(config.get("used_slices", 28))
    hw_groups = used_slices // slice_per_head if slice_per_head else 0
    head_dim_padded = int(
        config.get("head_dim_padded", align_up(head_dim_real, slice_per_head * 32))
    )
    heads_per_group = int(config.get("heads_per_group", 1))
    if "attention_passes" in config:
        attention_passes = int(config["attention_passes"])
    elif heads_per_group > 1:
        attention_passes = 1
    else:
        attention_passes = max(1, math.ceil(heads / hw_groups)) if hw_groups else 1

    if "heads_per_pass" in config:
        heads_per_pass = int(config["heads_per_pass"])
    elif attention_passes > 1:
        heads_per_pass = hw_groups
    else:
        heads_per_pass = int(
            config.get(
                "num_attention_heads_padded",
                hw_groups * heads_per_group if heads_per_group > 1 else heads,
            )
        )

    if "num_attention_heads_padded" in config:
        heads_padded = int(config["num_attention_heads_padded"])
    elif heads_per_group > 1:
        heads_padded = hw_groups * heads_per_group
    else:
        heads_padded = attention_passes * heads_per_pass

    hidden_padded = int(
        config.get("hidden_size_padded", align_up(hidden, used_slices * 32))
    )
    ffn_align = int(config.get("ffn_align", used_slices * 32))
    intermediate_padded = int(
        config.get("intermediate_size_padded", align_up(intermediate, ffn_align))
    )
    groups = heads_padded // heads_per_group if heads_per_group else 0
    chunk = head_dim_padded // slice_per_head
    per_slice = heads_per_group * chunk
    pass_hidden = heads_per_pass * head_dim_padded
    pass_used_slices = heads_per_pass * slice_per_head
    return {
        "hidden": hidden,
        "hidden_padded": hidden_padded,
        "heads": heads,
        "heads_padded": heads_padded,
        "head_padding": heads_padded - heads,
        "hidden_padding": hidden_padded - hidden,
        "head_dim": head_dim_padded,
        "head_dim_real": head_dim_real,
        "head_dim_padded": head_dim_padded,
        "intermediate": intermediate,
        "intermediate_padded": intermediate_padded,
        "q_dim": heads * head_dim_real,
        "slice_per_head": slice_per_head,
        "heads_per_group": heads_per_group,
        "groups": groups,
        "group_slices": slice_per_head,
        "chunk": chunk,
        "per_slice": per_slice,
        "attention_passes": attention_passes,
        "heads_per_pass": heads_per_pass,
        "pass_hidden": pass_hidden,
        "pass_used_slices": pass_used_slices,
        "pass_per_slice": chunk,
    }


def validate_decode_config(config: Mapping[str, object]) -> None:
    required = (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "sequence_length",
        "slice_per_head",
        "used_slices",
        "kv_cache_initial_length",
        "decode_steps",
        "decode_attention_length",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"decode config is missing required keys: {', '.join(missing)}")

    integer_values = {key: int(config[key]) for key in required}
    if any(value <= 0 for value in integer_values.values()):
        raise ValueError("all decode dimension values must be positive")

    hidden_size = integer_values["hidden_size"]
    used_slices = integer_values["used_slices"]
    heads = integer_values["num_attention_heads"]
    slice_per_head = integer_values["slice_per_head"]
    attention_length = integer_values["decode_attention_length"]
    head_dim = integer_values["head_dim"]
    sequence_length = integer_values["sequence_length"]
    kv_cache_initial_length = integer_values["kv_cache_initial_length"]

    dims = decode_padded_dims(config)
    hidden_padded = dims["hidden_padded"]
    heads_padded = dims["heads_padded"]
    head_dim_padded = dims["head_dim_padded"]
    intermediate_padded = dims["intermediate_padded"]
    intermediate_size = integer_values["intermediate_size"]
    kv_heads = integer_values["num_key_value_heads"]
    kv_slice_count = int(config.get("kv_slice_count", 4))
    kv_mode = str(config.get("kv_mode", "replicate"))
    if kv_mode not in ("replicate", "k_local", "auto"):
        raise ValueError(f"unsupported kv_mode={kv_mode!r}")

    if "num_hidden_layers" in config and int(config["num_hidden_layers"]) < 1:
        raise ValueError("num_hidden_layers must be >= 1")
    if head_dim_padded < head_dim:
        raise ValueError("head_dim_padded cannot be smaller than head_dim")
    if head_dim_padded % slice_per_head:
        raise ValueError(
            f"head_dim_padded={head_dim_padded} must be divisible by slice_per_head={slice_per_head}"
        )

    heads_per_group = dims["heads_per_group"]
    attention_passes = dims["attention_passes"]
    heads_per_pass = dims["heads_per_pass"]
    chunk = head_dim_padded // slice_per_head
    if attention_passes > 1:
        if heads_per_pass * attention_passes != heads_padded:
            raise ValueError(
                "heads_per_pass * attention_passes must equal "
                "num_attention_heads_padded "
                f"({heads_per_pass} * {attention_passes} != {heads_padded})"
            )
        if heads_per_pass * slice_per_head != used_slices:
            raise ValueError(
                "heads_per_pass * slice_per_head must equal used_slices "
                f"({heads_per_pass} * {slice_per_head} != {used_slices})"
            )
        pass_hidden = heads_per_pass * head_dim_padded
        if pass_hidden % used_slices or pass_hidden // used_slices != chunk:
            raise ValueError(
                "heads_per_pass * head_dim_padded must split into used_slices chunks "
                f"of head_dim_padded/slice_per_head={chunk}"
            )
    else:
        if heads_per_group <= 0 or heads_padded % heads_per_group:
            raise ValueError(
                "num_attention_heads_padded must be divisible by heads_per_group "
                f"({heads_padded} % {heads_per_group})"
            )
        groups = heads_padded // heads_per_group
        if groups * slice_per_head != used_slices:
            raise ValueError(
                "attention groups * slice_per_head must equal used_slices "
                f"({groups} * {slice_per_head} != {used_slices})"
            )

    if heads_padded < heads or hidden_padded < hidden_size or intermediate_padded < intermediate_size:
        raise ValueError("padded Decode dimensions cannot be smaller than real dimensions")
    if hidden_padded % used_slices:
        raise ValueError(
            f"hidden_size_padded={hidden_padded} must be divisible by {used_slices}"
        )
    if hidden_size % used_slices and hidden_padded == hidden_size:
        raise ValueError(f"hidden_size={hidden_size} must be divisible by {used_slices}")
    if intermediate_padded % used_slices:
        raise ValueError(
            f"intermediate_size_padded={intermediate_padded} must be divisible by {used_slices}"
        )
    if heads < kv_heads or heads % kv_heads:
        raise ValueError(
            f"num_attention_heads={heads} must be divisible by num_key_value_heads={kv_heads}"
        )
    if attention_length % slice_per_head:
        raise ValueError(
            f"decode_attention_length={attention_length} must be divisible by "
            f"slice_per_head={slice_per_head}"
        )
    if kv_slice_count not in (4, 28):
        raise ValueError(f"kv_slice_count={kv_slice_count} must be 4 or 28")
    if head_dim_padded % kv_slice_count:
        raise ValueError(
            f"head_dim_padded={head_dim_padded} must be divisible by kv_slice_count={kv_slice_count}"
        )
    kv_dim_padded = kv_heads * head_dim_padded
    if kv_mode == "replicate" and kv_dim_padded % kv_slice_count:
        raise ValueError(
            f"num_key_value_heads*head_dim_padded={kv_dim_padded} must be divisible by "
            f"kv_slice_count={kv_slice_count}"
        )
    if "kv_padding_b" in config and int(config["kv_padding_b"]) < hidden_size:
        raise ValueError(
            f"kv_padding_b={int(config['kv_padding_b'])} must be >= hidden_size={hidden_size}"
        )
    if "kv_padding_a" in config and "kv_padding_b" in config:
        if int(config["kv_padding_a"]) * kv_slice_count != int(config["kv_padding_b"]):
            raise ValueError(
                "kv_padding_a * kv_slice_count must equal kv_padding_b "
                f"({int(config['kv_padding_a'])} * {kv_slice_count} != {int(config['kv_padding_b'])})"
            )
    if kv_cache_initial_length != sequence_length:
        raise ValueError(
            "kv_cache_initial_length must equal sequence_length for this one-step fixture"
        )
    if attention_length != kv_cache_initial_length:
        raise ValueError(
            "decode_attention_length must equal kv_cache_initial_length; "
            "the current fixture does not append the new token"
        )
    if integer_values["decode_steps"] != 1:
        raise ValueError("the current implementation supports exactly one decode step")


def as_vector(values: np.ndarray, dtype: np.dtype | type | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim == 0:
        array = array.reshape(1)
    return array.reshape(array.shape[0], 1, 1, order="F")


def pad_vector(values: np.ndarray, padded_length: int, dtype=None) -> np.ndarray:
    """Place *values* at the start of a zero-filled vector of padded length."""

    source = np.asarray(values)
    if dtype is not None:
        source = source.astype(dtype)
    flat = source.reshape(-1, order="F")
    if flat.size == padded_length:
        return flat.copy()
    if flat.size > padded_length:
        raise ValueError(
            f"cannot pad vector of size {flat.size} down to {padded_length}"
        )
    padded = np.zeros(padded_length, dtype=flat.dtype)
    padded[: flat.size] = flat
    return padded


def pad_matrix_real(
    values: np.ndarray | None,
    real_shape: tuple[int, int],
    padded_shape: tuple[int, int],
    dtype=np.float16,
    rng: np.random.Generator | None = None,
    low: float = -0.25,
    high: float = 0.25,
) -> np.ndarray:
    """Build a padded matrix with real data in the top-left corner.

    ``values`` is cropped/accepted only when it covers ``real_shape``.  The
    remaining rows/columns (hardware padding, including the two padded Q
    heads) are filled with zeros so that the padded layer is exactly
    equivalent to the real 12-head model.
    """

    out = np.zeros(padded_shape, dtype=dtype)
    if values is None:
        if rng is None:
            raise ValueError("rng is required when values is None")
        real = rng.uniform(low, high, real_shape).astype(dtype)
    else:
        real = np.asarray(values, dtype=dtype)
        if real.ndim != 2:
            raise ValueError(f"expected a 2-D weight, got {real.shape}")
        if real.shape[0] < real_shape[0] or real.shape[1] < real_shape[1]:
            if rng is None:
                raise ValueError(f"weight shape {real.shape} does not cover {real_shape}")
            real = rng.uniform(low, high, real_shape).astype(dtype)
        else:
            real = real[: real_shape[0], : real_shape[1]]
    out[: real_shape[0], : real_shape[1]] = real
    return out


def _real_weight(
    owner: object | None,
    attribute: str,
    real_shape: tuple[int, int],
    dtype=np.float16,
) -> np.ndarray | None:
    """Fetch a weight from *owner* if it is large enough for *real_shape*."""

    if owner is None or not hasattr(owner, attribute):
        return None
    value = np.asarray(getattr(owner, attribute), dtype=dtype)
    if value.ndim != 2:
        return None
    if value.shape[0] < real_shape[0] or value.shape[1] < real_shape[1]:
        return None
    return value[: real_shape[0], : real_shape[1]]


def fp32_fma(acc: np.float32, a: np.generic, b: np.generic) -> np.float32:
    """Fused-style fp32 accumulation using double precision as a fallback.

    float32 operands multiply exactly in binary64.  ``math.fma`` is used when
    available; otherwise the binary64 multiply/add is rounded once to fp32.
    """

    fma = getattr(math, "fma", None)
    if fma is not None:
        return np.float32(fma(float(a), float(b), float(acc)))
    return np.float32(float(a) * float(b) + float(acc))


def square_sum_fp32(values: np.ndarray) -> np.float32:
    acc = np.float32(0.0)
    for value in np.asarray(values).reshape(-1, order="C"):
        operand = np.float32(value)
        acc = fp32_fma(acc, operand, operand)
    return acc


def summac_partials(values: np.ndarray, slice_count: int) -> np.ndarray:
    vector = np.asarray(values).reshape(-1, order="C")
    if vector.size % slice_count:
        raise ValueError(
            f"summac input length {vector.size} is not divisible by {slice_count}"
        )
    width = vector.size // slice_count
    return np.asarray(
        [square_sum_fp32(vector[index * width : (index + 1) * width]) for index in range(slice_count)],
        dtype=np.float32,
    )


def remote_sum_fp32(values: np.ndarray) -> np.float32:
    acc = np.float32(0.0)
    for value in np.asarray(values, dtype=np.float32).reshape(-1, order="C"):
        acc = np.float32(float(acc) + float(value))
    return acc


def mac_sfu_rec_sqrt(
    value: np.ndarray,
    reduction_length: int,
    eps: float = 1.0e-6,
) -> np.ndarray:
    source = np.asarray(value, dtype=np.float32)
    scale = np.float32(1.0 / reduction_length)
    eps_fp32 = np.float32(eps)
    biased_mean = np.asarray(
        [fp32_fma(eps_fp32, item, scale) for item in source.reshape(-1)],
        dtype=np.float32,
    )
    result = np.float32(1.0) / np.sqrt(biased_mean, dtype=np.float32)
    return result.reshape(source.shape, order="C").astype(np.float32)


def head_local_maxima(
    values: np.ndarray,
    heads: int,
    slices_per_head: int,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != heads:
        raise ValueError(f"expected attention matrix (length, {heads}), got {matrix.shape}")
    if matrix.shape[0] % slices_per_head:
        raise ValueError("attention length must be divisible by slices_per_head")
    width = matrix.shape[0] // slices_per_head
    partials = np.empty((slices_per_head, heads), dtype=np.float32, order="F")
    for head in range(heads):
        for local_slice in range(slices_per_head):
            start = local_slice * width
            partials[local_slice, head] = np.max(matrix[start : start + width, head])
    return partials


def head_local_sum_reciprocals(
    values: np.ndarray,
    heads: int,
    slices_per_head: int,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != heads:
        raise ValueError(f"expected attention matrix (length, {heads}), got {matrix.shape}")
    if matrix.shape[0] % slices_per_head:
        raise ValueError("attention length must be divisible by slices_per_head")
    width = matrix.shape[0] // slices_per_head
    partials = np.empty((slices_per_head, heads), dtype=np.float32, order="F")
    for head in range(heads):
        for local_slice in range(slices_per_head):
            start = local_slice * width
            local_sum = remote_sum_fp32(matrix[start : start + width, head])
            if local_sum == np.float32(0.0):
                raise ZeroDivisionError("decode_sum_rec received a zero local sum")
            partials[local_slice, head] = np.float32(1.0) / local_sum
    return partials


def gemv_fp32_accumulate(weight: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Compute ``weight.T @ vector`` with an explicit fp32 accumulation order.

    The scalar reference does ``acc = fp32(fma(a_k, b_k, acc))`` for every
    output.  This vectorised form keeps the same per-output sequential K
    order and the same rounding (double-precision product/sum, rounded to
    fp32 after every K step), but loops over K once for all outputs.  Full
    size (1792×8960) has ~16M MACs, for which a pure-Python double loop is
    impractical.
    """

    matrix = np.asarray(weight, dtype=np.float32)
    input_vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if matrix.ndim != 2:
        raise ValueError("gemv expects a 2D weight")
    if matrix.shape[0] != input_vector.size:
        raise ValueError(
            f"gemv K mismatch: weight={matrix.shape}, vector={input_vector.shape}"
        )
    acc = np.zeros(matrix.shape[1], dtype=np.float32)
    for k_index in range(matrix.shape[0]):
        acc = (
            matrix[k_index].astype(np.float64) * float(input_vector[k_index])
            + acc.astype(np.float64)
        ).astype(np.float32)
    return acc


# ---------------------------------------------------------------------------
#  Simple golden models for element-wise / activation operators
# ---------------------------------------------------------------------------

def _elementwise_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=np.float32) * np.asarray(b, dtype=np.float32)).astype(np.float32)


def _elementwise_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)).astype(np.float32)


def _vector_sub_scalar(vec: np.ndarray, scalar: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    s = np.float32(np.asarray(scalar).reshape(-1)[0])
    result = np.empty_like(v)
    for i in range(v.size):
        result[i] = np.float32(float(v[i]) - float(s))
    return result


def _half_swap_vector(v: np.ndarray) -> np.ndarray:
    """Swap first half and second half of a 1-D vector in-place-like copy."""
    vec = np.asarray(v, dtype=np.float32).reshape(-1)
    half = vec.size // 2
    result = np.empty_like(vec)
    result[0:half] = vec[half:]
    result[half:]  = vec[0:half]
    return result
    """RoPE merge exactly matching the Prefill golden ``add_final`` sub-op.

    Prefill golden constructs ``add_in1`` by half-swapping ``mul2_out``::

        add_in1[0      :half] = mul2_out[half:      ]   # -x1*sin → first half
        add_in1[half   :     ] = mul2_out[0     :half]   # +x0*sin → second half

    With sin-table = [+sin | -sin], the element-wise ADD yields the correct
    LLaMA-style RoPE::

        result[i]       = cos_out[i]   + sin_out[i+half]   = x[i]*cos – x[i+half]*sin
        result[i+half]  = cos_out[i+half] + sin_out[i]     = x[i+half]*cos + x[i]*sin
    """
    v = np.asarray(cos_out, dtype=np.float32).reshape(-1)
    s = np.asarray(sin_out, dtype=np.float32).reshape(-1)
    half = v.size // 2
    result = np.empty_like(v)
    # in1: first half ← second half of sin_out, second half ← first half of sin_out
    for i in range(half):
        result[i]       = np.float32(float(v[i])       + float(s[i + half]))
        result[i + half] = np.float32(float(v[i + half]) + float(s[i]))
    return result


def _rope_merge(cos_out: np.ndarray, sin_out: np.ndarray) -> np.ndarray:
    """RoPE cross-pair merge: y0 = cos_out[i] + sin_out[i+half];
    y1 = sin_out[i] + cos_out[i+half] (for each half-pair)."""
    v = np.asarray(cos_out, dtype=np.float32).reshape(-1)
    s = np.asarray(sin_out, dtype=np.float32).reshape(-1)
    half = v.size // 2
    result = np.empty_like(v)
    for i in range(half):
        result[i] = np.float32(float(v[i]) + float(s[i + half]))
        result[i + half] = np.float32(float(s[i]) + float(v[i + half]))
    return result


def _per_head_rope_merge(
    cos_out: np.ndarray, sin_out: np.ndarray, heads: int, head_dim: int
) -> np.ndarray:
    """Per-head RoPE half-swap merge.

    Within each head, swap the first ``head_dim/2`` elements with the last
    ``head_dim/2`` elements of *sin_out*, then add to *cos_out*.  This
    replaces the hardware ``rope_slice_xor2`` routing + simple ADD with an
    explicit per-head swap, producing identical results without the
    hardware routing flag.
    """
    v = np.asarray(cos_out, dtype=np.float32).reshape(-1)
    s = np.asarray(sin_out, dtype=np.float32).reshape(-1)
    half = head_dim // 2
    result = np.empty_like(v)
    for h in range(heads):
        start = h * head_dim
        for i in range(half):
            result[start + i] = np.float32(
                float(v[start + i]) + float(s[start + i + half])
            )
            result[start + i + half] = np.float32(
                float(s[start + i]) + float(v[start + i + half])
            )
    return result


def _rope_swap_route(data: np.ndarray, n_slices: int) -> np.ndarray:
    """Per-head Neox RoPE swap on logical slices: slice i �?slice i^2.

    Within each head (4 slices), XOR-2 pairs (0↔2, 1↔3), matching the
    prefill RoPE offset of ``head_dim/2`` = 2 slices.  When combined with
    ``physical_mapping`` or ``install_targets`` at the install step, this
    is equivalent to the hardware ``rope_slice_xor2`` (physical XOR-3).
    """
    v = np.asarray(data, dtype=np.float32).reshape(-1)
    if v.size % n_slices != 0:
        raise ValueError(f"vector size {v.size} not divisible by {n_slices} slices")
    sz = v.size // n_slices
    routed = np.empty_like(v)
    for log_src in range(n_slices):
        log_dst = log_src ^ 2
        if log_dst >= n_slices:
            raise ValueError(f"XOR-2 destination {log_dst} >= {n_slices} slices")
        routed[log_dst * sz : (log_dst + 1) * sz] = v[log_src * sz : (log_src + 1) * sz]
    return routed


def _rope_inverse_rot(y: np.ndarray) -> np.ndarray:
    """Invert the position-independent half-split rope rotation along axis 0.

    The golden/decode KV cache stores rope'd values with
    ``y0 = x0*c - x1*s``, ``y1 = x0*s + x1*c`` per half-split pair along
    axis 0.  This recovers the raw ``x0 = y0*c + y1*s``,
    ``x1 = -y0*s + y1*c``.  Because the rotation is position-independent,
    the same R is applied to q and to every k entry, so it cancels in the
    QK^T dot product (``rope(q) . k_rope == q . k_raw``).
    """
    y = np.asarray(y, dtype=np.float32)
    half = y.shape[0] // 2
    hd = y.shape[0]
    theta = 10000.0 ** (-2.0 * np.arange(0, half, dtype=np.float64) / hd)
    shape = (half,) + (1,) * (y.ndim - 1)
    c = np.cos(theta).astype(np.float32).reshape(shape)
    s = np.sin(theta).astype(np.float32).reshape(shape)
    y0 = y[0:half].copy()
    y1 = y[half:hd].copy()
    out = y.copy()
    out[0:half] = y0 * c + y1 * s
    out[half:hd] = -y0 * s + y1 * c
    return out


def _silu_fp32(x: np.ndarray) -> np.ndarray:
    """SiLU: x * sigmoid(x) = x / (1 + exp(-x))."""
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    result = np.empty_like(v)
    for i in range(v.size):
        val = float(v[i])
        # Clip to avoid overflow in exp
        result[i] = np.float32(val / (1.0 + math.exp(-val)))
    return result


def build_decode_golden_cases(
    config: Mapping[str, object],
    weights: object | None = None,   # LayerWeights | None
    kv_cache: object | None = None,  # KVCache | None
) -> list[DecodeGoldenCase]:
    """Simulate one complete decode layer, strictly mirroring the Prefill
    ``layer0_0610_remapped.json`` operator graph (43 op instances).

    When *weights* and *kv_cache* are provided they are used instead of
    random tensors so that the golden matches real model behaviour.
    """
    validate_decode_config(config)
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    heads = int(config["num_attention_heads"])
    head_dim = int(config["head_dim"])
    num_kv_heads = int(config["num_key_value_heads"])
    attention_length = int(config["decode_attention_length"])
    slice_per_head = int(config["slice_per_head"])
    used_slices = int(config["used_slices"])
    seed = int(config.get("random_seed", 0))
    rng = np.random.default_rng(seed)

    # -- resolve weights -------------------------------------------------
    _W: object = weights  # LayerWeights | None

    cases: list[DecodeGoldenCase] = []
    reg = DECODE_OP_REGISTRY

    def _add(inst_id: str, op_name: str, inputs: tuple[np.ndarray, ...], output: np.ndarray) -> np.ndarray:
        # Convert all tensors to Fortran order before storing — golden I/O
        # (save_golden_tensor / load_golden_tensor) is F-order throughout.
        # Multi-dim C-order arrays silently scramble when ravel('F') is used.
        inputs_f = tuple(np.require(np.asarray(t), requirements="F") for t in inputs)
        output_f = np.require(np.asarray(output), requirements="F")
        cases.append(DecodeGoldenCase(instance_id=inst_id, spec=reg[op_name], inputs=inputs_f, output=output_f))
        return output

    def _hvec(v: np.ndarray, dtype=None) -> np.ndarray:
        return as_vector(v, dtype=dtype)

    def _rope_tables() -> tuple[np.ndarray, np.ndarray]:
        """Build cos/sin tables for RoPE with hardware slice routing.

        cos-table:  same value for pos and pos+half within each head; repeated
                    identically for every head.
        sin-table:  **prefill style** — ``[+sin_raw | -sin_raw]`` (negation in
                    second half) so that when combined with ``rope_slice_xor2``
                    output routing on op8, element-wise ADD at op9 yields the
                    correct RoPE result.
        """
        half_head = head_dim // 2  # 64
        theta = 10000.0 ** (-2.0 * np.arange(0, half_head, dtype=np.float64) / head_dim)
        cos_theta = np.cos(theta).astype(np.float32)
        sin_theta = np.sin(theta).astype(np.float32)

        # per-head cos: broadcast cos(pos)==cos(pos+half_head)
        cos_1head = np.empty(head_dim, dtype=np.float32)
        cos_1head[0:half_head]       = cos_theta
        cos_1head[half_head:head_dim] = cos_theta

        # per-head sin: prefill style — first half: +sin, second half: -sin
        sin_1head = np.empty(head_dim, dtype=np.float32)
        sin_1head[0:half_head]       =  sin_theta   # positive in first half
        sin_1head[half_head:head_dim] = -sin_theta   # negated in second half

        # repeat for all heads → hidden_size
        cos = np.tile(cos_1head, heads)
        sin = np.tile(sin_1head, heads)
        return cos, sin

    def _rope_tables_1head() -> tuple[np.ndarray, np.ndarray]:
        """Single-head RoPE tables — prefill style for hardware slice routing."""
        half_head = head_dim // 2
        theta = 10000.0 ** (-2.0 * np.arange(0, half_head, dtype=np.float64) / head_dim)
        cos_theta = np.cos(theta).astype(np.float32)
        sin_theta = np.sin(theta).astype(np.float32)

        cos = np.empty(head_dim, dtype=np.float32)
        cos[0:half_head]       = cos_theta
        cos[half_head:head_dim] = cos_theta

        # prefill style: +sin in first half, -sin in second half
        sin = np.empty(head_dim, dtype=np.float32)
        sin[0:half_head]       =  sin_theta
        sin[half_head:head_dim] = -sin_theta
        return cos, sin

    # =========================================================================
    #  Shared input token
    # =========================================================================
    hidden_source = rng.uniform(-1.0, 1.0, hidden).astype(np.float32)

    # op0-op4   Attn RMS Norm
    op0_out = summac_partials(hidden_source, used_slices)
    _add("attn_summac",       "decode_summac_fp32N_fp32N", (_hvec(hidden_source),), _hvec(op0_out))
    op1_out = np.asarray([remote_sum_fp32(op0_out)], dtype=np.float32)
    _add("attn_remote_sum",   "decode_remote_sum_fp32N_fp32N", (_hvec(op0_out),), _hvec(op1_out))
    op2_out = mac_sfu_rec_sqrt(op1_out, hidden)
    _add("attn_mac_SFU",      "decode_mac_SFU_fp32N_fp32N", (_hvec(op1_out),), _hvec(op2_out))
    op3_out = (hidden_source * np.float32(op2_out.item())).astype(np.float32)
    _add("attn_mul_scale",    "decode_mul_fp32N_fp32_fp32N", (_hvec(hidden_source), _hvec(op2_out)), _hvec(op3_out))
    attn_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op4_out = (op3_out * attn_scale).astype(np.float16)
    _add("attn_mul_cast",     "decode_mul_fp32N_fp32N_fp16N", (_hvec(attn_scale), _hvec(op3_out)), _hvec(op4_out))

    # op5-op9   Q Projection + RoPE
    if _W is not None and hasattr(_W, "q_weight"):
        q_weight = np.asarray(_W.q_weight, dtype=np.float16)
        res_q = np.asarray(_W.q_bias, dtype=np.float32)
    else:
        q_weight = rng.uniform(-0.25, 0.25, (hidden, hidden)).astype(np.float16)
        res_q = rng.uniform(-0.5, 0.5, hidden).astype(np.float32)
    op5_out = gemv_fp32_accumulate(q_weight, op4_out.reshape(-1)).astype(np.float16)
    _add("q_gemv",        "decode_gemv_ring", (np.expand_dims(q_weight, 2), _hvec(op4_out)), _hvec(op5_out))
    op6_out = _elementwise_add(op5_out, res_q).astype(np.float32)
    _add("q_add_residual","decode_add_fp16N_fp32N_fp32N", (_hvec(op5_out), _hvec(res_q)), _hvec(op6_out))
    cos_q, sin_q = _rope_tables()
    op7_out = _elementwise_mul(op6_out, cos_q)
    _add("q_rope_cos",    "decode_mul_fp32N_fp32N_fp32N", (_hvec(op6_out), _hvec(cos_q)), _hvec(op7_out))
    # op8: sin mul — prefill style: A = x (direct), B = [+sin, -sin].
    # Hardware "rope_slice_xor2" routes op8 output across slices so that
    # op9 receives the half-swapped data for a simple element-wise ADD.
    op8_out = _elementwise_mul(op6_out, sin_q)
    _add("q_rope_sin",    "decode_mul_fp32N_fp32N_fp32N", (_hvec(op6_out), _hvec(sin_q)), _hvec(op8_out))
    # op9: RoPE merge — hardware routes op8 via rope_slice_xor2, then simple ADD.
    # Golden mirrors this: route op8 in logical space, store as op9's B input.
    op8_routed = _rope_swap_route(op8_out, used_slices)
    op9_out = (op7_out + op8_routed).astype(np.float16)
    _add("q_rope_merge",  "decode_add_fp32N_fp32N_fp16N", (_hvec(op7_out), _hvec(op8_routed)), _hvec(op9_out))

    # op10-op14 KV RMS Norm
    # KV uses 4-slice (slice_per_head) unlike attn/ffn which use 28-slice (used_slices).
    # kv_input is 896 dim; hardware pads to 1024 (4×256).  The golden computes
    # summac on the unpadded 896 elements split 4 ways (224 per logical slice)
    # so the partial count matches the hardware's 4 logical slices.
    kv_input = rng.uniform(-1.0, 1.0, hidden).astype(np.float32)
    op10_out = summac_partials(kv_input, slice_per_head)
    _add("kv_summac",       "decode_summac_fp32N_fp32N", (_hvec(kv_input),), _hvec(op10_out))
    op11_out = np.asarray([remote_sum_fp32(op10_out)], dtype=np.float32)
    _add("kv_remote_sum",   "decode_remote_sum_fp32N_fp32N", (_hvec(op10_out),), _hvec(op11_out))
    op12_out = mac_sfu_rec_sqrt(op11_out, hidden)
    _add("kv_mac_SFU",      "decode_mac_SFU_fp32N_fp32N", (_hvec(op11_out),), _hvec(op12_out))
    op13_out = (kv_input * np.float32(op12_out.item())).astype(np.float32)
    _add("kv_mul_scale",    "decode_mul_fp32N_fp32_fp32N", (_hvec(kv_input), _hvec(op12_out)), _hvec(op13_out))
    kv_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op14_out = (op13_out * kv_scale).astype(np.float16)
    _add("kv_mul_cast",     "decode_mul_fp32N_fp32N_fp16N", (_hvec(kv_scale), _hvec(op13_out)), _hvec(op14_out))

    # op15-op19 K Projection + RoPE (K output = kv_dim = num_kv_heads*head_dim)
    kv_dim = num_kv_heads * head_dim  # 128 for num_kv_heads=1
    if _W is not None and hasattr(_W, "k_weight"):
        k_weight = np.asarray(_W.k_weight, dtype=np.float16)
        res_k = np.asarray(_W.k_bias, dtype=np.float32)
    else:
        k_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
        res_k = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    op15_out = gemv_fp32_accumulate(k_weight, op14_out.reshape(-1)).astype(np.float16)
    _add("k_gemv",        "decode_gemv_ring", (np.expand_dims(k_weight, 2), _hvec(op14_out)), _hvec(op15_out))
    op16_out = _elementwise_add(op15_out, res_k).astype(np.float32)
    _add("k_add_residual","decode_add_fp16N_fp32N_fp32N", (_hvec(op15_out), _hvec(res_k)), _hvec(op16_out))
    # K RoPE: only kv_dim=128 elements (1 KV head).  Build per-head tables.
    cos_k, sin_k = _rope_tables_1head()
    op17_out = _elementwise_mul(op16_out, cos_k)
    _add("k_rope_cos",    "decode_mul_fp32N_fp32N_fp32N", (_hvec(op16_out), _hvec(cos_k)), _hvec(op17_out))
    # K RoPE sin: prefill style — A = x (direct), B = [+sin, -sin],
    # hardware "rope_slice_xor2" routes output across slices.
    op18_out = _elementwise_mul(op16_out, sin_k)
    _add("k_rope_sin",    "decode_mul_fp32N_fp32N_fp32N", (_hvec(op16_out), _hvec(sin_k)), _hvec(op18_out))
    # op19: RoPE merge — hardware routes op18 via rope_slice_xor2, then simple ADD.
    # Golden mirrors this: route op18 in logical space, store as op19's B input.
    op18_routed = _rope_swap_route(op18_out, slice_per_head)
    op19_out = (op17_out + op18_routed).astype(np.float16)
    _add("k_rope_merge",  "decode_add_fp32N_fp32N_fp16N", (_hvec(op17_out), _hvec(op18_routed)), _hvec(op19_out))

    # op20-op21 V Projection
    if _W is not None and hasattr(_W, "v_weight"):
        v_weight = np.asarray(_W.v_weight, dtype=np.float16)
        res_v = np.asarray(_W.v_bias, dtype=np.float32)
    else:
        v_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
        res_v = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    op20_out = gemv_fp32_accumulate(v_weight, op14_out.reshape(-1)).astype(np.float16)
    _add("v_gemv",        "decode_gemv_ring", (np.expand_dims(v_weight, 2), _hvec(op14_out)), _hvec(op20_out))
    op21_out = _elementwise_add(res_v, op20_out).astype(np.float16)
    _add("v_add_residual","decode_add_fp32N_fp16N_fp16N", (_hvec(res_v), _hvec(op20_out)), _hvec(op21_out))

    # op22-op29 Attention (GQA: num_kv_heads=1 shared by 7 Q heads)
    # ── Prefill-consistent pattern: golden produces (N, heads) matrices;
    #     passthrough splits by head (Mode B) → each head replicated to
    #     slice_per_head=4 slices.  Per-slice data = full attention vector
    #     for that head (32 elements after remote_sum). ──
    q_per_head = op9_out.reshape(heads, head_dim).astype(np.float16)

    if kv_cache is not None and hasattr(kv_cache, "k_cache"):
        kc = kv_cache.k_cache   # (head_dim, attention_length, num_kv_heads), ROPED
        vc = kv_cache.v_cache
    else:
        kc = rng.uniform(-0.25, 0.25, (head_dim, attention_length, num_kv_heads)).astype(np.float16)
        vc = rng.uniform(-0.25, 0.25, (head_dim, attention_length, num_kv_heads)).astype(np.float16)
    # Install the cache RAW: with position-independent rope tables the
    # rotation cancels in QK^T (score = q . k_raw), so invert it offline.
    kc = _rope_inverse_rot(kc)

    # Broadcast K/V from num_kv_heads to all Q heads for GQA
    k_cache = np.tile(kc, (1, 1, heads // num_kv_heads)).astype(np.float16)   # (128, 32, 7)
    v_cache = np.tile(vc, (1, 1, heads // num_kv_heads)).astype(np.float16)

    local_k = head_dim // slice_per_head  # 32
    qkt_partial = np.empty((attention_length, slice_per_head, heads), dtype=np.float32, order="F")
    for h in range(heads):
        for s in range(slice_per_head):
            start, end = s * local_k, (s + 1) * local_k
            scores_fp32 = gemv_fp32_accumulate(
                k_cache[start:end, :, h].astype(np.float32),
                q_per_head[h, start:end].astype(np.float32),
            )
            qkt_partial[:, s, h] = scores_fp32

    # op22 gemv_local output: raw (UNSCALED) per-slice partial QK^T (fp32).
    # No 1/sqrt(d_k) scaling — the softmax max-subtraction trick
    # (x - max ≤ 0) keeps exp() numerically stable without it.
    # Hardware GEMV computes raw dot products; golden must match.
    _add("attn_qkt",       "decode_gemv_local_qkt",
         (k_cache,
          np.asarray(np.expand_dims(q_per_head.T, 2), dtype=np.float16)),
         qkt_partial)                                                           # (32, 4, 7) UNSCALED fp32

    # op23 remote_sum: sums 4 fp32 partials → full raw scores (fp32).
    attn_scores_2d = qkt_partial.sum(axis=1)       # (32, 7) — raw full sum
    _add("attn_qkt_remote_sum", "prefill_remote_sum_4slice_fp32MN_fp32MN",
         (qkt_partial,),                                                     # (32, 4, 7) fp32 in
         np.expand_dims(attn_scores_2d, 2))                                  # (32, 7, 1) fp32 out

    # ── ops 24-28: per-head attention chain (Mode B) ──
    # Each head has a full 32-element attention vector; replicated to
    # slice_per_head=4 slices by the passthrough.
    attn_mask = rng.uniform(-0.5, 0.5, (attention_length, heads)).astype(np.float32)
    # op24 mac: scores * (1/sqrt(head_dim)) + mask — hardware applies scale here
    sm_scale = np.float32(1.0 / np.sqrt(float(head_dim)))  # 1/sqrt(128) ≈ 0.088
    op24_out = attn_scores_2d * sm_scale + attn_mask       # (32, 7)
    _add("attn_add_mask",  "decode_mac_fp32N_fp32N_fp32N",
         (np.expand_dims(attn_scores_2d, 2),
          np.expand_dims(attn_mask, 2)),
         np.expand_dims(op24_out, 2))

    # op25 max: per-head global max → (1, 7)
    op25_out = np.max(op24_out, axis=0, keepdims=True).astype(np.float32)  # (1, 7)
    _add("attn_max",       "decode_max_fp32N_fp32N",
         (np.expand_dims(op24_out, 2),),
         np.expand_dims(op25_out, 2))

    # op26 sub_SFU: (scores - max) → exp(scores - max)  per head → (32, 7)
    # SFU computes the exponential; op27/op28 both read exp values from op26.
    op26_sub = op24_out - op25_out  # broadcast (1,7) over (32,7)
    op26_out = np.exp(op26_sub).astype(np.float32)  # (32, 7)
    _add("attn_sub_SFU",   "decode_sub_SFU_fp32N_fp32_fp32N",
         (np.expand_dims(op24_out, 2),
          np.expand_dims(op25_out, 2)),
         np.expand_dims(op26_out, 2))

    # op27 sum_rec: sum(exp) → reciprocal → (1, 7)
    op27_out = (np.float32(1.0) / op26_out.sum(axis=0, keepdims=True)).astype(np.float32)  # (1, 7)
    _add("attn_sum_rec",   "decode_sum_rec_fp32N_fp32N",
         (np.expand_dims(op26_out, 2),),
         np.expand_dims(op27_out, 2))

    # op28 mul_softmax: exp (from op26) * reciprocal (from op27) → (32, 7) → fp16
    op28_out = (op26_out * op27_out).astype(np.float16)  # (32, 7)
    _add("attn_mul_softmax","decode_mul_fp32N_fp32_fp16N",
         (np.expand_dims(op26_out, 2),
          np.expand_dims(op27_out, 2)),
         np.expand_dims(op28_out, 2))

    sv_weight = v_cache.astype(np.float16)  # (128, 32, 7) after GQA broadcast
    # op29 A = softmax weights from op28, shape (attention_length, heads) = (32, 7).
    # NOT K-split — each head has one full 32-element softmax vector applied to
    # all 4 K-slices of V cache.  The GEMV computes  V_slice @ softmax (not V^T @ softmax).
    sv_a = op28_out.astype(np.float16)  # (32, 7)
    sv_partial = np.empty((attention_length, slice_per_head, heads), dtype=np.float16, order="F")
    for h in range(heads):
        for s in range(slice_per_head):
            start, end = s * local_k, (s + 1) * local_k
            # V_slice @ softmax:  gemv_fp32_accumulate(W, x)=W^T@x, so pass V_slice.T
            sv_partial[:, s, h] = gemv_fp32_accumulate(
                np.asarray(sv_weight[start:end, :, h].T, dtype=np.float32),
                sv_a[:, h].astype(np.float32),
            ).astype(np.float16)
    _add("attn_sv",        "decode_gemv_local",
         (sv_weight,
          np.asarray(np.expand_dims(sv_a, 2), dtype=np.float16)),
         sv_partial)

    # op30-op31 Output GEMV + residual
    attn_flat = sv_partial.reshape(-1, order="F")[:hidden].astype(np.float16)
    if _W is not None and hasattr(_W, "out_weight"):
        o_weight = np.asarray(_W.out_weight, dtype=np.float16)
    else:
        o_weight = rng.uniform(-0.25, 0.25, (hidden, hidden)).astype(np.float16)
    op30_out = gemv_fp32_accumulate(o_weight, attn_flat).astype(np.float16)
    _add("out_gemv",       "decode_gemv_ring", (np.expand_dims(o_weight, 2), _hvec(attn_flat)), _hvec(op30_out))
    op31_out = _elementwise_add(op30_out, res_q).astype(np.float32)
    _add("out_add_residual","decode_add_fp32N_fp16N_fp32N", (_hvec(res_q), _hvec(op30_out)), _hvec(op31_out))

    # op32-op36 FFN RMS Norm
    op32_out = summac_partials(op31_out.reshape(-1), used_slices)
    _add("ffn_summac",      "decode_summac_fp32N_fp32N", (_hvec(op31_out.reshape(-1)),), _hvec(op32_out))
    op33_out = np.asarray([remote_sum_fp32(op32_out)], dtype=np.float32)
    _add("ffn_remote_sum",  "decode_remote_sum_fp32N_fp32N", (_hvec(op32_out),), _hvec(op33_out))
    op34_out = mac_sfu_rec_sqrt(op33_out, hidden)
    _add("ffn_mac_SFU",     "decode_mac_SFU_fp32N_fp32N", (_hvec(op33_out),), _hvec(op34_out))
    ffn_src = op31_out.reshape(-1)
    op35_out = (ffn_src * np.float32(op34_out.item())).astype(np.float32)
    _add("ffn_mul_scale",   "decode_mul_fp32N_fp32_fp32N", (_hvec(ffn_src), _hvec(op34_out)), _hvec(op35_out))
    ffn_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op36_out = (op35_out * ffn_scale).astype(np.float16)
    _add("ffn_mul_cast",    "decode_mul_fp32N_fp32N_fp16N", (_hvec(ffn_scale), _hvec(op35_out)), _hvec(op36_out))

    # op37-op42 FFN
    if _W is not None and hasattr(_W, "ffn_gate_weight"):
        gate_w = np.asarray(_W.ffn_gate_weight, dtype=np.float16)
        up_w = np.asarray(_W.ffn_up_weight, dtype=np.float16)
        out2_w = np.asarray(_W.ffn_down_weight, dtype=np.float16)
    else:
        gate_w = rng.uniform(-0.25, 0.25, (hidden, intermediate)).astype(np.float16)
        up_w = rng.uniform(-0.25, 0.25, (hidden, intermediate)).astype(np.float16)
        out2_w = rng.uniform(-0.25, 0.25, (intermediate, hidden)).astype(np.float16)
    op37_out = gemv_fp32_accumulate(gate_w, op36_out.reshape(-1)).astype(np.float16)
    _add("ffn_gate_gemv",  "decode_gemv_ring", (np.expand_dims(gate_w, 2), _hvec(op36_out)), _hvec(op37_out))
    op38_out = gemv_fp32_accumulate(up_w, op36_out.reshape(-1)).astype(np.float16)
    _add("ffn_up_gemv",    "decode_gemv_ring", (np.expand_dims(up_w, 2), _hvec(op36_out)), _hvec(op38_out))
    op39_out = _silu_fp32(op37_out).astype(np.float32)
    _add("ffn_silu",       "decode_silu_fp16N_fp32N", (_hvec(op37_out),), _hvec(op39_out))
    op40_out = _elementwise_mul(op39_out, op38_out.astype(np.float32)).astype(np.float16)
    _add("ffn_gate_up_mul","decode_mul_fp32N_fp16N_fp16N", (_hvec(op39_out), _hvec(op38_out)), _hvec(op40_out))
    op41_out = gemv_fp32_accumulate(out2_w, op40_out.reshape(-1)).astype(np.float16)
    _add("ffn_out_gemv",   "decode_gemv_ring", (np.expand_dims(out2_w, 2), _hvec(op40_out)), _hvec(op41_out))
    op42_out = _elementwise_add(op41_out, ffn_src).astype(np.float32)
    _add("ffn_add_residual","decode_add_fp32N_fp16N_fp32N", (_hvec(ffn_src), _hvec(op41_out)), _hvec(op42_out))

    print(f"[decode-layer] {len(cases)} layer instances ({len({c.spec.name for c in cases})} operator types)")
    return cases


def build_decode_golden_cases_optimized(
    config: Mapping[str, object],
    weights: object | None = None,
    kv_cache: object | None = None,
) -> list[DecodeGoldenCase]:
    """Optimized golden cases for ``layer0_decode_optimized.json``.

    Differences from the original :func:`build_decode_golden_cases`:

    1. **summac + remote_sum → prefill_remote_summac + decode_sum**
       - ``prefill_remote_summac``: 8 PEs local square-sum on [1,8,N//8],
         plus cross-slice reduction (fused). Output [1,1,8].
       - ``decode_sum``: sums the 8 partials → [1,1,1].

    2. **gemv_local_qkt + remote_sum_4slice → 4× gemv_local_qkt + remote_sum_qkt**
       - B/B' M dimension (attention_length) is split into 4 equal parts.
         Each sub-op computes a partial QK^T on its 1/4 share.
       - ``prefill_remote_sum_qkt``: sums the 4 partials per slice, then
         sums across slices.

    3. **RoPE merge**: no ``rope_slice_xor2`` routing; uses per-head
       half-swap merge instead.

    All other operators are identical to the original.
    """
    validate_decode_config(config)
    if is_multi_pass_config(config):
        # Full-size / multi-pass / k_local hardware layout.
        from frontend.data_gen.decode_ops_full import build_decode_golden_cases_optimized_padded

        return build_decode_golden_cases_optimized_padded(
            config, weights=weights, kv_cache=kv_cache
        )

    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    heads = int(config["num_attention_heads"])
    head_dim = int(config["head_dim"])
    num_kv_heads = int(config["num_key_value_heads"])
    attention_length = int(config["decode_attention_length"])
    slice_per_head = int(config["slice_per_head"])
    used_slices = int(config["used_slices"])
    seed = int(config.get("random_seed", 0))
    rng = np.random.default_rng(seed)

    _W: object = weights

    cases: list[DecodeGoldenCase] = []
    reg = DECODE_OP_REGISTRY

    def _add(inst_id: str, op_name: str, inputs: tuple[np.ndarray, ...], output: np.ndarray) -> np.ndarray:
        inputs_f = tuple(np.require(np.asarray(t), requirements="F") for t in inputs)
        output_f = np.require(np.asarray(output), requirements="F")
        cases.append(DecodeGoldenCase(instance_id=inst_id, spec=reg[op_name], inputs=inputs_f, output=output_f))
        return output

    def _hvec(v: np.ndarray, dtype=None) -> np.ndarray:
        return as_vector(v, dtype=dtype)

    def _rope_tables() -> tuple[np.ndarray, np.ndarray]:
        half_head = head_dim // 2
        theta = 10000.0 ** (-2.0 * np.arange(0, half_head, dtype=np.float64) / head_dim)
        cos_theta = np.cos(theta).astype(np.float32)
        sin_theta = np.sin(theta).astype(np.float32)
        cos_1head = np.empty(head_dim, dtype=np.float32)
        cos_1head[0:half_head] = cos_theta
        cos_1head[half_head:head_dim] = cos_theta
        sin_1head = np.empty(head_dim, dtype=np.float32)
        sin_1head[0:half_head] = sin_theta
        sin_1head[half_head:head_dim] = -sin_theta
        cos = np.tile(cos_1head, heads)
        sin = np.tile(sin_1head, heads)
        return cos, sin

    def _rope_tables_1head() -> tuple[np.ndarray, np.ndarray]:
        half_head = head_dim // 2
        theta = 10000.0 ** (-2.0 * np.arange(0, half_head, dtype=np.float64) / head_dim)
        cos_theta = np.cos(theta).astype(np.float32)
        sin_theta = np.sin(theta).astype(np.float32)
        cos = np.empty(head_dim, dtype=np.float32)
        cos[0:half_head] = cos_theta
        cos[half_head:head_dim] = cos_theta
        sin = np.empty(head_dim, dtype=np.float32)
        sin[0:half_head] = sin_theta
        sin[half_head:head_dim] = -sin_theta
        return cos, sin

    hidden_source = rng.uniform(-1.0, 1.0, hidden).astype(np.float32)

    # op0: prefill_remote_summac (28-slice) — reshape [1,1,N] to [1,8,N//8]
    # op1: decode_sum — sum 8 partials → [1,1,1]
    #
    # Each of the 8 PEs computes square_sum of N//8 elements (112 each).
    # decode_sum then sums the 8 partials using remote_sum_fp32 order.
    # B is a placeholder (not used in computation).
    def _remote_summac_pe_partials(data_1d: np.ndarray) -> np.ndarray:
        """Compute 8 PE partials: each PE does square_sum of N//8 elements."""
        n = data_1d.size
        n_per_pe = n // 8
        reshaped = np.asarray(data_1d, dtype=np.float32).reshape(8, n_per_pe)
        return np.array(
            [square_sum_fp32(reshaped[i]) for i in range(8)],
            dtype=np.float32,
        )

    op0_out = _remote_summac_pe_partials(hidden_source)
    _add("attn_remote_summac", "prefill_remote_summac_fp32MN_fp32MN",
         (np.expand_dims(hidden_source.reshape(8, hidden // 8), 2), _hvec(np.ones(1, dtype=np.float32))),
         _hvec(op0_out))
    op1_out = np.asarray([remote_sum_fp32(op0_out)], dtype=np.float32)
    _add("attn_decode_sum", "decode_sum_fp32N_fp32N", (_hvec(op0_out),), _hvec(op1_out))

    # op2: mac_SFU
    op2_out = mac_sfu_rec_sqrt(op1_out, hidden)
    _add("attn_mac_SFU", "decode_mac_SFU_fp32N_fp32N", (_hvec(op1_out),), _hvec(op2_out))

    # op3: mul_scale
    op3_out = (hidden_source * np.float32(op2_out.item())).astype(np.float32)
    _add("attn_mul_scale", "decode_mul_fp32N_fp32_fp32N", (_hvec(hidden_source), _hvec(op2_out)), _hvec(op3_out))

    # op4: mul_cast
    attn_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op4_out = (op3_out * attn_scale).astype(np.float16)
    _add("attn_mul_cast", "decode_mul_fp32N_fp32N_fp16N", (_hvec(attn_scale), _hvec(op3_out)), _hvec(op4_out))

    # op5-op9: Q Projection + RoPE (with per-head half-swap merge)
    if _W is not None and hasattr(_W, "q_weight"):
        q_weight = np.asarray(_W.q_weight, dtype=np.float16)
        res_q = np.asarray(_W.q_bias, dtype=np.float32)
    else:
        q_weight = rng.uniform(-0.25, 0.25, (hidden, hidden)).astype(np.float16)
        res_q = rng.uniform(-0.5, 0.5, hidden).astype(np.float32)
    op5_out = gemv_fp32_accumulate(q_weight, op4_out.reshape(-1)).astype(np.float16)
    _add("q_gemv", "decode_gemv_ring", (np.expand_dims(q_weight, 2), _hvec(op4_out)), _hvec(op5_out))
    op6_out = _elementwise_add(op5_out, res_q).astype(np.float32)
    _add("q_add_residual", "decode_add_fp16N_fp32N_fp32N", (_hvec(op5_out), _hvec(res_q)), _hvec(op6_out))
    # Strictly-local pipeline rule: every op reads only same-slice data —
    # the next op's input equals the previous op's same-slice output, so NO
    # slice switch may be baked into any tensor.  rope tables in this design
    # are position-independent, hence Q and K receive the SAME rotation R
    # and it cancels in the QK^T dot product:
    #     score = rope(q) . k_rope = (R q) . (R k) = q . k_raw .
    # The Q rope ops therefore pass q through unchanged (op7 x1, op8 x0,
    # op9 add) and the K cache is installed with the RAW k (rotation
    # inverted offline below).
    op7_out = np.asarray(op6_out, dtype=np.float32).copy()
    _add("q_rope_cos", "decode_mul_fp32N_fp32N_fp32N",
         (_hvec(op6_out), _hvec(np.ones(hidden, dtype=np.float32))), _hvec(op7_out))
    op8_out = np.zeros(hidden, dtype=np.float32)
    _add("q_rope_sin", "decode_mul_fp32N_fp32N_fp32N",
         (_hvec(op6_out), _hvec(np.zeros(hidden, dtype=np.float32))), _hvec(op8_out))
    op9_out = (op7_out + op8_out).astype(np.float16)
    _add("q_rope_merge", "decode_add_fp32N_fp32N_fp16N", (_hvec(op7_out), _hvec(op8_out)), _hvec(op9_out))

    # op10: prefill_remote_summac_4slice — KV RMS norm (4-slice)
    kv_input = rng.uniform(-1.0, 1.0, hidden).astype(np.float32)
    op10_out = _remote_summac_pe_partials(kv_input)
    _add("kv_remote_summac", "prefill_remote_summac_4slice_fp32MN_fp32MN",
         (np.expand_dims(kv_input.reshape(8, hidden // 8), 2), _hvec(np.ones(1, dtype=np.float32))),
         _hvec(op10_out))
    op11_out = np.asarray([remote_sum_fp32(op10_out)], dtype=np.float32)
    _add("kv_decode_sum", "decode_sum_fp32N_fp32N", (_hvec(op10_out),), _hvec(op11_out))

    # op12: mac_SFU
    op12_out = mac_sfu_rec_sqrt(op11_out, hidden)
    _add("kv_mac_SFU", "decode_mac_SFU_fp32N_fp32N", (_hvec(op11_out),), _hvec(op12_out))

    # op13: mul_scale
    op13_out = (kv_input * np.float32(op12_out.item())).astype(np.float32)
    _add("kv_mul_scale", "decode_mul_fp32N_fp32_fp32N", (_hvec(kv_input), _hvec(op12_out)), _hvec(op13_out))

    # op14: mul_cast
    kv_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op14_out = (op13_out * kv_scale).astype(np.float16)
    _add("kv_mul_cast", "decode_mul_fp32N_fp32N_fp16N", (_hvec(kv_scale), _hvec(op13_out)), _hvec(op14_out))

    # op15-op19: K Projection + RoPE (with per-head half-swap merge)
    kv_dim = num_kv_heads * head_dim
    if _W is not None and hasattr(_W, "k_weight"):
        k_weight = np.asarray(_W.k_weight, dtype=np.float16)
        res_k = np.asarray(_W.k_bias, dtype=np.float32)
    else:
        k_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
        res_k = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    op15_out = gemv_fp32_accumulate(k_weight, op14_out.reshape(-1)).astype(np.float16)
    _add("k_gemv", "decode_gemv_ring", (np.expand_dims(k_weight, 2), _hvec(op14_out)), _hvec(op15_out))
    op16_out = _elementwise_add(op15_out, res_k).astype(np.float32)
    _add("k_add_residual", "decode_add_fp16N_fp32N_fp32N", (_hvec(op15_out), _hvec(res_k)), _hvec(op16_out))
    # Same strictly-local passthrough for the K rope ops (see Q side above):
    # the cache stores the raw k and the rotation cancels in QK^T.
    op17_out = np.asarray(op16_out, dtype=np.float32).copy()
    _add("k_rope_cos", "decode_mul_fp32N_fp32N_fp32N",
         (_hvec(op16_out), _hvec(np.ones(kv_dim, dtype=np.float32))), _hvec(op17_out))
    op18_out = np.zeros(kv_dim, dtype=np.float32)
    _add("k_rope_sin", "decode_mul_fp32N_fp32N_fp32N",
         (_hvec(op16_out), _hvec(np.zeros(kv_dim, dtype=np.float32))), _hvec(op18_out))
    op19_out = (op17_out + op18_out).astype(np.float16)
    _add("k_rope_merge", "decode_add_fp32N_fp32N_fp16N", (_hvec(op17_out), _hvec(op18_out)), _hvec(op19_out))

    # op20-op21: V Projection
    if _W is not None and hasattr(_W, "v_weight"):
        v_weight = np.asarray(_W.v_weight, dtype=np.float16)
        res_v = np.asarray(_W.v_bias, dtype=np.float32)
    else:
        v_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
        res_v = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    op20_out = gemv_fp32_accumulate(v_weight, op14_out.reshape(-1)).astype(np.float16)
    _add("v_gemv", "decode_gemv_ring", (np.expand_dims(v_weight, 2), _hvec(op14_out)), _hvec(op20_out))
    op21_out = _elementwise_add(res_v, op20_out).astype(np.float16)
    _add("v_add_residual", "decode_add_fp32N_fp16N_fp16N", (_hvec(res_v), _hvec(op20_out)), _hvec(op21_out))

    # op22-op26: Attention QK^T — 4-way split + remote_sum_qkt
    q_per_head = op9_out.reshape(heads, head_dim).astype(np.float16)

    if kv_cache is not None and hasattr(kv_cache, "k_cache"):
        kc = kv_cache.k_cache
        vc = kv_cache.v_cache
    else:
        kc = rng.uniform(-0.25, 0.25, (head_dim, attention_length, num_kv_heads)).astype(np.float16)
        vc = rng.uniform(-0.25, 0.25, (head_dim, attention_length, num_kv_heads)).astype(np.float16)

    k_cache = np.tile(kc, (1, 1, heads // num_kv_heads)).astype(np.float16)
    v_cache = np.tile(vc, (1, 1, heads // num_kv_heads)).astype(np.float16)

    local_k = head_dim // slice_per_head  # 32

    # op22: Attention QK^T — single decode_gemv_local_qkt (NO 4-way split).
    qkt_partial = np.empty((attention_length, slice_per_head, heads), dtype=np.float32, order="F")
    for h in range(heads):
        for s in range(slice_per_head):
            start, end = s * local_k, (s + 1) * local_k
            scores_fp32 = gemv_fp32_accumulate(
                k_cache[start:end, :, h].astype(np.float32),
                q_per_head[h, start:end].astype(np.float32),
            )
            qkt_partial[:, s, h] = scores_fp32
    _add("attn_qkt", "decode_gemv_local_qkt",
         (k_cache,
          np.asarray(np.expand_dims(q_per_head.T, 2), dtype=np.float16)),
         qkt_partial)

    # op23: prefill_remote_sum_qkt_4slice
    # Input A golden = ORIGINAL op23 input (qkt_partial, 32 per slice).
    # Passthrough pads each slice's 32-element partial with 96 zeros to 128.
    # Output D = same as original (32 per head per slice).
    attn_scores_2d = qkt_partial.sum(axis=1)  # [attn_len, heads]
    _add("attn_qkt_remote_sum", "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN",
         (qkt_partial,
          _hvec(np.ones(1, dtype=np.float32))),
         np.expand_dims(attn_scores_2d, 2))                                  # (32, 7, 1) fp32 out

    # ── ops 24-28: per-head attention chain (Mode B) ──
    # Each head has a full 32-element attention vector; replicated to
    # slice_per_head=4 slices by the passthrough.
    attn_mask = rng.uniform(-0.5, 0.5, (attention_length, heads)).astype(np.float32)
    # op24 mac: scores * (1/sqrt(head_dim)) + mask — hardware applies scale here
    sm_scale = np.float32(1.0 / np.sqrt(float(head_dim)))  # 1/sqrt(128) ≈ 0.088
    op24_out = attn_scores_2d * sm_scale + attn_mask       # (32, 7)
    _add("attn_add_mask",  "decode_mac_fp32N_fp32N_fp32N",
         (np.expand_dims(attn_scores_2d, 2),
          np.expand_dims(attn_mask, 2)),
         np.expand_dims(op24_out, 2))

    # op25 max: per-head global max → (1, 7)
    op25_out = np.max(op24_out, axis=0, keepdims=True).astype(np.float32)  # (1, 7)
    _add("attn_max",       "decode_max_fp32N_fp32N",
         (np.expand_dims(op24_out, 2),),
         np.expand_dims(op25_out, 2))

    # op26 sub_SFU: (scores - max) → exp(scores - max)  per head → (32, 7)
    # SFU computes the exponential; op27/op28 both read exp values from op26.
    op26_sub = op24_out - op25_out  # broadcast (1,7) over (32,7)
    op26_out = np.exp(op26_sub).astype(np.float32)  # (32, 7)
    _add("attn_sub_SFU",   "decode_sub_SFU_fp32N_fp32_fp32N",
         (np.expand_dims(op24_out, 2),
          np.expand_dims(op25_out, 2)),
         np.expand_dims(op26_out, 2))

    # op27 sum_rec: sum(exp) → reciprocal → (1, 7)
    op27_out = (np.float32(1.0) / op26_out.sum(axis=0, keepdims=True)).astype(np.float32)  # (1, 7)
    _add("attn_sum_rec",   "decode_sum_rec_fp32N_fp32N",
         (np.expand_dims(op26_out, 2),),
         np.expand_dims(op27_out, 2))

    # op28 mul_softmax: exp (from op26) * reciprocal (from op27) → (32, 7) → fp16
    op28_out = (op26_out * op27_out).astype(np.float16)  # (32, 7)
    _add("attn_mul_softmax","decode_mul_fp32N_fp32_fp16N",
         (np.expand_dims(op26_out, 2),
          np.expand_dims(op27_out, 2)),
         np.expand_dims(op28_out, 2))

    sv_weight = v_cache.astype(np.float16)  # (128, 32, 7) after GQA broadcast
    # op29 A = softmax weights from op28, shape (attention_length, heads) = (32, 7).
    # NOT K-split — each head has one full 32-element softmax vector applied to
    # all 4 K-slices of V cache.  The GEMV computes  V_slice @ softmax (not V^T @ softmax).
    sv_a = op28_out.astype(np.float16)  # (32, 7)
    sv_partial = np.empty((attention_length, slice_per_head, heads), dtype=np.float16, order="F")
    for h in range(heads):
        for s in range(slice_per_head):
            start, end = s * local_k, (s + 1) * local_k
            # V_slice @ softmax:  gemv_fp32_accumulate(W, x)=W^T@x, so pass V_slice.T
            sv_partial[:, s, h] = gemv_fp32_accumulate(
                np.asarray(sv_weight[start:end, :, h].T, dtype=np.float32),
                sv_a[:, h].astype(np.float32),
            ).astype(np.float16)
    _add("attn_sv",        "decode_gemv_local",
         (sv_weight,
          np.asarray(np.expand_dims(sv_a, 2), dtype=np.float16)),
         sv_partial)

    # op30-op31 Output GEMV + residual
    attn_flat = sv_partial.reshape(-1, order="F")[:hidden].astype(np.float16)
    if _W is not None and hasattr(_W, "out_weight"):
        o_weight = np.asarray(_W.out_weight, dtype=np.float16)
    else:
        o_weight = rng.uniform(-0.25, 0.25, (hidden, hidden)).astype(np.float16)
    op30_out = gemv_fp32_accumulate(o_weight, attn_flat).astype(np.float16)
    _add("out_gemv",       "decode_gemv_ring", (np.expand_dims(o_weight, 2), _hvec(attn_flat)), _hvec(op30_out))
    op31_out = _elementwise_add(op30_out, res_q).astype(np.float32)
    _add("out_add_residual","decode_add_fp32N_fp16N_fp32N", (_hvec(res_q), _hvec(op30_out)), _hvec(op31_out))

    # op32-op36 FFN RMS Norm
    ffn_src = op31_out.reshape(-1)
    op32_out = _remote_summac_pe_partials(ffn_src)
    _add("ffn_remote_summac", "prefill_remote_summac_fp32MN_fp32MN",
         (np.expand_dims(ffn_src.reshape(8, hidden // 8), 2), _hvec(np.ones(1, dtype=np.float32))),
         _hvec(op32_out))
    op33_out = np.asarray([remote_sum_fp32(op32_out)], dtype=np.float32)
    _add("ffn_decode_sum", "decode_sum_fp32N_fp32N", (_hvec(op32_out),), _hvec(op33_out))
    op34_out = mac_sfu_rec_sqrt(op33_out, hidden)
    _add("ffn_mac_SFU",     "decode_mac_SFU_fp32N_fp32N", (_hvec(op33_out),), _hvec(op34_out))
    op35_out = (ffn_src * np.float32(op34_out.item())).astype(np.float32)
    _add("ffn_mul_scale",   "decode_mul_fp32N_fp32_fp32N", (_hvec(ffn_src), _hvec(op34_out)), _hvec(op35_out))
    ffn_scale = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    op36_out = (op35_out * ffn_scale).astype(np.float16)
    _add("ffn_mul_cast",    "decode_mul_fp32N_fp32N_fp16N", (_hvec(ffn_scale), _hvec(op35_out)), _hvec(op36_out))

    # op37-op42 FFN
    if _W is not None and hasattr(_W, "ffn_gate_weight"):
        gate_w = np.asarray(_W.ffn_gate_weight, dtype=np.float16)
        up_w = np.asarray(_W.ffn_up_weight, dtype=np.float16)
        out2_w = np.asarray(_W.ffn_down_weight, dtype=np.float16)
    else:
        gate_w = rng.uniform(-0.25, 0.25, (hidden, intermediate)).astype(np.float16)
        up_w = rng.uniform(-0.25, 0.25, (hidden, intermediate)).astype(np.float16)
        out2_w = rng.uniform(-0.25, 0.25, (intermediate, hidden)).astype(np.float16)
    op37_out = gemv_fp32_accumulate(gate_w, op36_out.reshape(-1)).astype(np.float16)
    _add("ffn_gate_gemv",  "decode_gemv_ring", (np.expand_dims(gate_w, 2), _hvec(op36_out)), _hvec(op37_out))
    op38_out = gemv_fp32_accumulate(up_w, op36_out.reshape(-1)).astype(np.float16)
    _add("ffn_up_gemv",    "decode_gemv_ring", (np.expand_dims(up_w, 2), _hvec(op36_out)), _hvec(op38_out))
    op39_out = _silu_fp32(op37_out).astype(np.float32)
    _add("ffn_silu",       "decode_silu_fp16N_fp32N", (_hvec(op37_out),), _hvec(op39_out))
    op40_out = _elementwise_mul(op39_out, op38_out.astype(np.float32)).astype(np.float16)
    _add("ffn_gate_up_mul","decode_mul_fp32N_fp16N_fp16N", (_hvec(op39_out), _hvec(op38_out)), _hvec(op40_out))
    op41_out = gemv_fp32_accumulate(out2_w, op40_out.reshape(-1)).astype(np.float16)
    _add("ffn_out_gemv",   "decode_gemv_ring", (np.expand_dims(out2_w, 2), _hvec(op40_out)), _hvec(op41_out))
    op42_out = _elementwise_add(op41_out, ffn_src).astype(np.float32)
    _add("ffn_add_residual","decode_add_fp32N_fp16N_fp32N", (_hvec(ffn_src), _hvec(op41_out)), _hvec(op42_out))

    print(f"[decode-layer] {len(cases)} layer instances ({len({c.spec.name for c in cases})} operator types)")
    return cases
