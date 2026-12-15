"""Slice Decode vectors without changing the order inside each slice."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.decode_ops import decode_padded_dims  # noqa: E402
from frontend.paths import GOLDEN_ARTIFACTS_DIR, INSTALL_ARTIFACTS_DIR  # noqa: E402
from frontend.tensor_io import load_golden_tensor, save_install_tensor  # noqa: E402

try:
    from .relayout_gemm import (
        BASE_HW_PARAMS,
        KV_HW_PARAMS,
        install_target_slices,
        kv_install_targets_for_config,
    )
except ImportError:
    from frontend.data_gen.relayout.relayout_gemm import (  # type: ignore[no-redef]
        BASE_HW_PARAMS,
        KV_HW_PARAMS,
        install_target_slices,
        kv_install_targets_for_config,
    )


def _config_heads(config: dict[str, object]) -> int:
    return int(config.get("num_attention_heads_padded", config["num_attention_heads"]))


def _config_kv_slice_count(config: dict[str, object]) -> int:
    return int(config.get("kv_slice_count", 4))


def split_vector(values: np.ndarray, slice_count: int) -> list[np.ndarray]:
    vector = np.asarray(values).reshape(-1, order="F")
    if vector.size % slice_count:
        raise ValueError(
            f"vector length {vector.size} is not divisible by slice_count={slice_count}"
        )
    width = vector.size // slice_count
    return [vector[index * width : (index + 1) * width].copy() for index in range(slice_count)]


def split_head_vectors(
    values: np.ndarray,
    heads: int,
    slices_per_head: int,
) -> list[np.ndarray]:
    array = np.asarray(values)
    if array.shape[1] != heads:
        raise ValueError(f"expected head dimension {heads}, got shape {array.shape}")
    length = array.shape[0]
    if length % slices_per_head:
        raise ValueError(
            f"head vector length {length} is not divisible by {slices_per_head}"
        )
    width = length // slices_per_head
    chunks: list[np.ndarray] = []
    for head in range(heads):
        vector = array[:, head, ...].reshape(length, order="F")
        for local_slice in range(slices_per_head):
            start = local_slice * width
            chunks.append(vector[start : start + width].copy())
    return chunks


def split_head_reduction(values: np.ndarray, heads: int, slices_per_head: int) -> list[np.ndarray]:
    array = np.asarray(values)
    expected = (slices_per_head, heads)
    squeezed = array.reshape(array.shape[0], array.shape[1], order="F")
    if squeezed.shape != expected:
        raise ValueError(f"expected head reduction shape {expected}, got {squeezed.shape}")
    return [
        np.asarray([squeezed[local_slice, head]], dtype=squeezed.dtype)
        for head in range(heads)
        for local_slice in range(slices_per_head)
    ]


def split_one_value_per_slice(values: np.ndarray, slice_count: int) -> list[np.ndarray]:
    vector = np.asarray(values).reshape(-1, order="F")
    if vector.size != slice_count:
        raise ValueError(f"expected {slice_count} partial values, found {vector.size}")
    return [np.asarray([value], dtype=vector.dtype) for value in vector]


def split_head_full_vectors(
    values: np.ndarray,
    heads: int,
    slices_per_head: int,
) -> list[np.ndarray]:
    """Prefill Mode B: (N, heads) → each head's N-vector replicated to all
    slices_per_head slices.  No subdivision within a head."""
    array = np.asarray(values)
    if array.ndim == 3:
        # Squeeze trailing 1: (N, heads, 1) → (N, heads)
        array = array.reshape(array.shape[0], array.shape[1])
    if array.ndim != 2 or array.shape[1] != heads:
        raise ValueError(f"Mode B expected shape (N, {heads}), got {array.shape}")
    length = array.shape[0]
    chunks: list[np.ndarray] = []
    for head in range(heads):
        vector = array[:, head].reshape(length, order="F").copy()
        for _ in range(slices_per_head):
            chunks.append(vector.copy())
    return chunks


def split_per_slice_partials(
    values: np.ndarray,
    heads: int,
    slices_per_head: int,
) -> list[np.ndarray]:
    """GEMV-local→remote_sum: (N, slices_per_head, heads) → per-slice partials.

    Each (head, slice) pair gets its own N-vector (partial QK^T or partial
    attention-weighted V), NOT a replicated full-head vector.  Order:
    head=0 slices 0..SPH-1, then head=1 slices 0..SPH-1, etc.
    """
    array = np.asarray(values)  # (N, slices_per_head, heads) in F-order
    if array.ndim != 3 or array.shape[1] != slices_per_head or array.shape[2] != heads:
        raise ValueError(
            f"per-slice partials expected shape (N, {slices_per_head}, {heads}), got {array.shape}"
        )
    length = array.shape[0]
    chunks: list[np.ndarray] = []
    for head in range(heads):
        for sl in range(slices_per_head):
            # array[:, sl, head] in F-order: first dim varies fastest
            chunks.append(np.asarray(array[:, sl, head], dtype=array.dtype).copy())
    return chunks


# ---------------------------------------------------------------------------
# KV element-wise linear (round-robin) physical slice mapping.
# Prefill relayout_rmsnorm uses  global_idx = head * slices_per_head + i,
# NOT the interleaved GEMV install_targets.
# ---------------------------------------------------------------------------
def _kv_elemwise_phys_slices(logical_idx: int, heads: int, slices_per_head: int) -> list[int]:
    """Linear round-robin: logical slice i → physical [i, i+4, i+8, ...]"""
    return [head * slices_per_head + logical_idx for head in range(heads)]


def replicate_scalar(values: np.ndarray, slice_count: int) -> list[np.ndarray]:
    vector = np.asarray(values).reshape(-1, order="F")
    if vector.size != 1:
        raise ValueError(f"expected a scalar tensor, found {vector.size} values")
    return [vector.copy() for _ in range(slice_count)]


_GROUPED_ATTENTION_IDS = {
    "attn_qkt_remote_sum",
    "attn_add_mask",
    "attn_max",
    "attn_sub_SFU",
    "attn_sum_rec",
    "attn_mul_softmax",
}


def _grouped_attention_chunks(
    case_entry: dict[str, object],
    golden_dir: Path,
    config: dict[str, object],
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    """Two-heads-per-4-slice attention chain installation (logical order)."""

    dims = decode_padded_dims(config)
    used_slices = int(config["used_slices"])
    attention_length = int(config["decode_attention_length"])
    heads_per_group = dims["heads_per_group"]
    two_attn = heads_per_group * attention_length
    instance_id = str(case_entry.get("instance_id", ""))

    inputs, output = _load_case_tensors(case_entry, golden_dir)
    output = np.asarray(output)

    input_chunks: dict[str, list[np.ndarray | None]] = {
        port: [None] * used_slices for port in inputs
    }
    output_chunks: list[np.ndarray | None] = [None] * used_slices

    if instance_id == "attn_qkt_remote_sum":
        a = np.asarray(inputs["A"], dtype=np.float32)
        if a.shape != (two_attn, used_slices):
            raise ValueError(f"unexpected op23 A shape {a.shape}")
        b_value = None
        if "B" in inputs:
            b_value = np.asarray(inputs["B"], dtype=np.float32).reshape(-1)
        for sl in range(used_slices):
            # Keep the two heads' 64 partials contiguous, then pad the
            # remaining 3 blocks of 2*attention_length with zeros.
            real = a[:, sl]
            padded = np.concatenate(
                [
                    real,
                    np.zeros(3 * two_attn, dtype=np.float32),
                ]
            )
            input_chunks["A"][sl] = padded
            if b_value is not None:
                input_chunks["B"][sl] = b_value.copy()
            output_chunks[sl] = output[:, sl]
        return input_chunks, output_chunks  # type: ignore[return-value]

    # All other grouped attention ops are per-slice vectors/small per-head rows.
    for port, tensor in inputs.items():
        arr = np.asarray(tensor)
        if arr.ndim == 2 and arr.shape[1] == used_slices:
            for sl in range(used_slices):
                input_chunks[port][sl] = arr[:, sl]
        else:
            flat = arr.reshape(-1)
            for sl in range(used_slices):
                input_chunks[port][sl] = flat.copy()

    if output.ndim == 2 and output.shape[1] == used_slices:
        for sl in range(used_slices):
            output_chunks[sl] = output[:, sl]
    else:
        flat = output.reshape(-1)
        for sl in range(used_slices):
            output_chunks[sl] = flat.copy()

    return input_chunks, output_chunks  # type: ignore[return-value]


def _kv_norm_chunks(
    case_entry: dict[str, object],
    golden_dir: Path,
    config: dict[str, object],
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    """4-slice + kv_padding handling for ``kv_mul_scale`` / ``kv_mul_cast``."""

    logical_slices = _config_kv_slice_count(config)
    kv_targets = kv_install_targets_for_config(config)
    padded_total = int(config["kv_padding_a"]) * logical_slices
    slice_count = int(config["used_slices"])

    inputs_full, output_full = _load_case_tensors(case_entry, golden_dir)

    def _needs_padding(tensor: np.ndarray) -> bool:
        return np.asarray(tensor).size > 1

    def _pad(tensor: np.ndarray) -> np.ndarray:
        flat = np.asarray(tensor, dtype=tensor.dtype).reshape(-1, order="F")
        if flat.size >= padded_total:
            return flat[:padded_total]
        padded = np.zeros(padded_total, dtype=flat.dtype)
        padded[: flat.size] = flat
        return padded

    inputs_padded: dict[str, np.ndarray] = {}
    for port, tensor in inputs_full.items():
        inputs_padded[port] = _pad(tensor) if _needs_padding(tensor) else np.asarray(tensor)
    output_padded = (
        _pad(output_full) if _needs_padding(output_full) else np.asarray(output_full)
    )

    log_input: dict[str, list[np.ndarray]] = {}
    for port, tensor in inputs_padded.items():
        if _needs_padding(tensor):
            log_input[port] = split_vector(tensor, logical_slices)
        else:
            log_input[port] = [np.asarray(tensor).copy() for _ in range(logical_slices)]
    if _needs_padding(output_padded):
        log_output = split_vector(output_padded, logical_slices)
    else:
        log_output = [np.asarray(output_padded).copy() for _ in range(logical_slices)]

    input_chunks = {port: [None] * slice_count for port in inputs_padded}
    output_chunks = [None] * slice_count
    for logical_idx in range(logical_slices):
        for physical_idx in kv_targets[logical_idx]:
            for port in inputs_padded:
                input_chunks[port][physical_idx] = log_input[port][logical_idx]
            output_chunks[physical_idx] = log_output[logical_idx]
    return input_chunks, output_chunks


def _load_case_tensors(
    case_entry: dict[str, object], golden_dir: Path
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    inputs: dict[str, np.ndarray] = {}
    for input_entry in case_entry["inputs"]:  # type: ignore[index]
        entry = dict(input_entry)
        inputs[str(entry["port"])] = load_golden_tensor(golden_dir / str(entry["path"]))
    output_entry = dict(case_entry["output"])  # type: ignore[arg-type]
    output = load_golden_tensor(golden_dir / str(output_entry["path"]))
    return inputs, output


def _strip_layer_prefix(instance_id: str) -> str:
    return re.sub(r"^l\d+_", "", instance_id)


def slice_passthrough_case(
    case_entry: dict[str, object],
    golden_dir: Path,
    config: dict[str, object],
    slice_count_override: int | None = None,
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    policy = str(case_entry["slice_policy"])
    slice_count = slice_count_override or int(config["used_slices"])
    heads = _config_heads(config)
    slices_per_head = int(config["slice_per_head"])
    kv_slice_count = _config_kv_slice_count(config)
    instance_id = str(case_entry.get("instance_id", ""))
    base_id = _strip_layer_prefix(instance_id)
    group_scope = case_entry.get("group_scope")

    def _kv_targets() -> list[list[int]]:
        return kv_install_targets_for_config(config)

    if decode_padded_dims(config)["heads_per_group"] > 1 and base_id in _GROUPED_ATTENTION_IDS:
        return _grouped_attention_chunks(case_entry, golden_dir, config)
    if base_id in ("kv_mul_scale", "kv_mul_cast"):
        return _kv_norm_chunks(case_entry, golden_dir, config)

    inputs, output = _load_case_tensors(case_entry, golden_dir)

    if policy == "summac_hidden":
        is_kv_summac = (
            group_scope == "kv_shared_4"
            if group_scope is not None
            else base_id.startswith("kv_")
        )
        if is_kv_summac:
            from frontend.data_gen.decode_ops import summac_partials as _summac_partials
            logical_slices = kv_slice_count
            kv_pad_a = int(config["kv_padding_a"])
            padded_total = kv_pad_a * logical_slices

            a_flat = np.asarray(inputs["A"], dtype=np.float32).reshape(-1, order="F")
            if a_flat.size < padded_total:
                a_padded = np.zeros(padded_total, dtype=np.float32)
                a_padded[:a_flat.size] = a_flat
            else:
                a_padded = a_flat[:padded_total]

            partials = _summac_partials(a_padded, logical_slices)

            log_input = {"A": split_vector(a_padded, logical_slices)}
            log_output = [np.asarray([partials[i]], dtype=np.float32) for i in range(logical_slices)]

            input_chunks = {"A": [None] * slice_count}
            output_chunks = [None] * slice_count
            kv_targets = _kv_targets()
            for lidx in range(logical_slices):
                for pidx in kv_targets[lidx]:
                    input_chunks["A"][pidx] = log_input["A"][lidx]
                    output_chunks[pidx] = log_output[lidx]
        else:
            input_chunks = {"A": split_vector(inputs["A"], slice_count)}
            output_chunks = split_one_value_per_slice(output, slice_count)
    elif policy == "remote_summac":
        # Optimized prefill_remote_summac: 8 PEs produce 8 partials.
        is_kv = (
            group_scope == "kv_shared_4"
            if group_scope is not None
            else base_id.startswith("kv_")
        )
        if is_kv:
            logical_slices = kv_slice_count
            kv_pad_a = int(config["kv_padding_a"])
            padded_total = kv_pad_a * logical_slices

            a_flat = np.asarray(inputs["A"], dtype=np.float32).reshape(-1, order="F")
            if a_flat.size < padded_total:
                a_padded = np.zeros(padded_total, dtype=np.float32)
                a_padded[:a_flat.size] = a_flat
            else:
                a_padded = a_flat[:padded_total]

            log_input = {"A": split_vector(a_padded, logical_slices)}
            log_output = [output.copy() for _ in range(logical_slices)]

            input_chunks = {"A": [None] * slice_count}
            output_chunks = [None] * slice_count
            kv_targets = _kv_targets()
            for lidx in range(logical_slices):
                for pidx in kv_targets[lidx]:
                    input_chunks["A"][pidx] = log_input["A"][lidx]
                    output_chunks[pidx] = log_output[lidx]

            if "B" in inputs:
                b_flat = np.asarray(inputs["B"], dtype=np.float32).reshape(-1, order="F")
                input_chunks["B"] = [b_flat.copy() for _ in range(slice_count)]
        else:
            a_flat = np.asarray(inputs["A"], dtype=np.float32).reshape(-1, order="F")
            input_chunks = {"A": split_vector(a_flat, slice_count)}
            if "B" in inputs:
                b_flat = np.asarray(inputs["B"], dtype=np.float32).reshape(-1, order="F")
                input_chunks["B"] = [b_flat.copy() for _ in range(slice_count)]
            output_chunks = [output.copy() for _ in range(slice_count)]
    elif policy == "head_reduction":
        def _is_mode_b(tensor: np.ndarray) -> bool:
            arr = np.asarray(tensor)
            return (arr.ndim == 3 and arr.shape[1] == heads and arr.shape[2] == 1)
        if _is_mode_b(output):
            input_chunks = {"A": split_head_full_vectors(inputs["A"], heads, slices_per_head)}
            output_chunks = split_head_full_vectors(output, heads, slices_per_head)
        else:
            input_chunks = {
                "A": split_head_vectors(inputs["A"], heads, slices_per_head)
            }
            output_chunks = split_head_reduction(output, heads, slices_per_head)
    elif policy == "scalar_replicate":
        input_chunks = {
            port: replicate_scalar(tensor, slice_count) for port, tensor in inputs.items()
        }
        output_chunks = replicate_scalar(output, slice_count)
    elif policy == "hidden_elementwise":
        def _is_mode_b(tensor: np.ndarray) -> bool:
            arr = np.asarray(tensor)
            if arr.ndim == 3 and arr.shape[1] == heads and arr.shape[2] == 1:
                return True
            if arr.ndim == 2 and arr.shape[1] == heads:
                return True
            return False

        if group_scope == "kv_slot":
            groups = slice_count // kv_slice_count
            def _split_kv_slot(tensor: np.ndarray) -> list[np.ndarray]:
                flat = np.asarray(tensor).reshape(-1, order="F")
                if flat.size == 1:
                    return [tensor.copy() for _ in range(slice_count)]
                return split_head_vectors(tensor, groups, kv_slice_count)
            input_chunks = {port: _split_kv_slot(t) for port, t in inputs.items()}
            output_chunks = _split_kv_slot(output)
        elif any(_is_mode_b(t) for t in (list(inputs.values()) + [output])):
            def _mode_b(tensor: np.ndarray) -> list[np.ndarray]:
                flat = np.asarray(tensor).reshape(-1, order="F")
                if flat.size == 1:
                    return [tensor.copy() for _ in range(slice_count)]
                return split_head_full_vectors(tensor, heads, slices_per_head)
            input_chunks = {port: _mode_b(t) for port, t in inputs.items()}
            output_chunks = _mode_b(output)
        else:
            kv_dim = int(config["num_key_value_heads"]) * int(
                config.get("head_dim_padded", config["head_dim"])
            )
            is_kv_elemwise = (
                group_scope == "kv_shared_4"
                if group_scope is not None
                else any(
                    np.asarray(t).reshape(-1, order="F").size == kv_dim
                    for t in (list(inputs.values()) + [output])
                )
            )
            if is_kv_elemwise:
                logical_slices = kv_slice_count
                def _split_kv_4(tensor: np.ndarray) -> list[np.ndarray]:
                    flat = np.asarray(tensor).reshape(-1, order="F")
                    if flat.size == 1:
                        return [flat.copy() for _ in range(logical_slices)]
                    return split_vector(tensor, logical_slices)
                logical_input_chunks = {port: _split_kv_4(t) for port, t in inputs.items()}
                logical_output_chunks = _split_kv_4(output)

                input_chunks = {}
                for port in inputs:
                    input_chunks[port] = [None] * slice_count
                output_chunks = [None] * slice_count
                kv_targets = _kv_targets()
                for logical_idx in range(logical_slices):
                    for phys_idx in kv_targets[logical_idx]:
                        for port in inputs:
                            input_chunks[port][phys_idx] = logical_input_chunks[port][logical_idx]
                        output_chunks[phys_idx] = logical_output_chunks[logical_idx]
            else:
                def _split_or_replicate(tensor: np.ndarray, sc: int) -> list[np.ndarray]:
                    flat = np.asarray(tensor).reshape(-1, order="F")
                    if flat.size == 1:
                        return replicate_scalar(tensor, sc)
                    return split_vector(tensor, sc)
                input_chunks = {
                    port: _split_or_replicate(tensor, slice_count) for port, tensor in inputs.items()
                }
                output_chunks = _split_or_replicate(output, slice_count)
    elif policy == "remote_sum":
        def _is_mode_b(tensor: np.ndarray) -> bool:
            arr = np.asarray(tensor)
            return (arr.ndim == 3 and arr.shape[1] == heads and arr.shape[2] == 1)
        def _is_per_slice_partials(tensor: np.ndarray) -> bool:
            arr = np.asarray(tensor)
            return (arr.ndim == 3 and arr.shape[1] == slices_per_head and arr.shape[2] == heads)

        if "qkt_remote_sum" in base_id:
            partials = split_per_slice_partials(inputs["A"], heads, slices_per_head)
            chunk_size = int(partials[0].size)
            input_chunks = {"A": [None] * slice_count}
            for idx in range(slice_count):
                padded = np.zeros(4 * chunk_size, dtype=partials[idx].dtype)
                padded[:chunk_size] = partials[idx]
                input_chunks["A"][idx] = padded
            if "B" in inputs:
                b_flat = np.asarray(inputs["B"], dtype=np.float32).reshape(-1, order="F")
                input_chunks["B"] = [b_flat.copy() for _ in range(slice_count)]
            output_chunks = split_head_full_vectors(output, heads, slices_per_head)
        elif "decode_sum" in base_id:
            input_chunks = {
                port: [tensor.copy() for _ in range(slice_count)]
                for port, tensor in inputs.items()
            }
            output_chunks = [output.copy() for _ in range(slice_count)]
        elif _is_mode_b(output) and _is_per_slice_partials(inputs.get("A", np.empty(0))):
            input_chunks = {"A": split_per_slice_partials(inputs["A"], heads, slices_per_head)}
            output_chunks = split_head_full_vectors(output, heads, slices_per_head)
        elif _is_mode_b(output):
            input_chunks = {"A": split_head_full_vectors(inputs["A"], heads, slices_per_head)}
            output_chunks = split_head_full_vectors(output, heads, slices_per_head)
        elif (
            (group_scope == "kv_shared_4" or (group_scope is None and base_id.startswith("kv_")))
            and "remote_sum" in base_id
            and "decode_sum" not in base_id
            and "qkt" not in base_id
        ):
            logical_slices = kv_slice_count
            log_input = {"A": split_one_value_per_slice(inputs["A"], logical_slices)}
            log_output = [output.copy() for _ in range(logical_slices)]

            input_chunks = {"A": [None] * slice_count}
            output_chunks = [None] * slice_count
            kv_targets = _kv_targets()
            for lidx in range(logical_slices):
                for pidx in kv_targets[lidx]:
                    input_chunks["A"][pidx] = log_input["A"][lidx]
                    output_chunks[pidx] = log_output[lidx]
        else:
            input_chunks = {"A": split_one_value_per_slice(inputs["A"], slice_count)}
            output_chunks = replicate_scalar(output, slice_count)
    else:
        raise ValueError(f"slice policy {policy!r} is not a passthrough policy")

    for port, chunks in input_chunks.items():
        if len(chunks) != slice_count:
            raise AssertionError(f"port {port} produced {len(chunks)} slices")
    if len(output_chunks) != slice_count:
        raise AssertionError(f"output produced {len(output_chunks)} slices")
    return input_chunks, output_chunks


def is_kv_physical_layout(
    case_entry: dict[str, object],
    golden_dir: Path,
    config: dict[str, object],
    output_chunks: list[np.ndarray],
) -> bool:
    """Return True when ``slice_passthrough_case`` already placed chunks at physical slices."""
    group_scope = case_entry.get("group_scope")
    if group_scope == "kv_shared_4":
        return True
    if group_scope in ("kv_slot", "global_28", "pass_q", "pass_attn", "pass_out"):
        return False

    base_id = _strip_layer_prefix(str(case_entry.get("instance_id", "")))
    kv_dim = int(config["num_key_value_heads"]) * int(
        config.get("head_dim_padded", config["head_dim"])
    )
    is_kv = base_id.startswith("kv_") or any(
        ch is not None and np.asarray(ch).size == kv_dim
        for ch in output_chunks
    )
    if not is_kv:
        inputs_raw, output_raw = _load_case_tensors(case_entry, golden_dir)
        _tensors = list(inputs_raw.values()) + [output_raw]
        is_kv = any(np.asarray(t).size == kv_dim for t in _tensors)
    return is_kv


def map_passthrough_to_physical(
    case_entry: dict[str, object],
    golden_dir: Path,
    config: dict[str, object],
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    """Slice golden tensors and map logical slices to physical slice indices."""
    input_chunks, output_chunks = slice_passthrough_case(case_entry, golden_dir, config)
    slice_count = len(output_chunks)
    if not is_kv_physical_layout(case_entry, golden_dir, config, output_chunks):
        phys = BASE_HW_PARAMS["physical_mapping"]
        remapped_input = {port: [None] * slice_count for port in input_chunks}
        remapped_output = [None] * slice_count
        for logical_idx in range(slice_count):
            physical_idx = phys[logical_idx]
            for port in input_chunks:
                remapped_input[port][physical_idx] = input_chunks[port][logical_idx]
            remapped_output[physical_idx] = output_chunks[logical_idx]
        input_chunks = remapped_input  # type: ignore[assignment]
        output_chunks = remapped_output  # type: ignore[assignment]
    return input_chunks, output_chunks


def write_passthrough_case(
    case_entry: dict[str, object],
    golden_dir: Path,
    install_dir: Path,
    config: dict[str, object],
    op_label: str = "",
) -> None:
    input_chunks, output_chunks = map_passthrough_to_physical(case_entry, golden_dir, config)
    entry_id = op_label or str(case_entry.get("instance_id", case_entry.get("id", case_entry.get("name", ""))))
    op_dir = install_dir / entry_id
    slice_count = len(output_chunks)

    for slice_index in range(slice_count):
        slice_dir = op_dir / f"slice{slice_index:02d}"
        for port, chunks in input_chunks.items():
            save_install_tensor(
                slice_dir,
                f"matrix_{port}_linearized_128bit.bin",
                chunks[slice_index],
            )
        save_install_tensor(
            slice_dir,
            "matrix_D_linearized_128bit.bin",
            output_chunks[slice_index],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Slice one Decode vector operator.")
    parser.add_argument("operator")
    parser.add_argument("--manifest", type=Path, default=GOLDEN_ARTIFACTS_DIR / "python_golden_decode" / "manifest.json")
    parser.add_argument("--install-dir", type=Path, default=INSTALL_ARTIFACTS_DIR / "install_decode")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    instances = manifest.get("instances", manifest.get("operators", []))
    selected = next(
        (entry for entry in instances
         if entry.get("instance_id") == args.operator or entry.get("name") == args.operator),
        None,
    )
    if selected is None:
        raise ValueError(f"operator {args.operator!r} is not present in {args.manifest}")
    write_passthrough_case(
        selected,
        golden_dir=args.manifest.parent,
        install_dir=args.install_dir,
        config=manifest["config"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

