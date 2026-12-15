"""Prepare Decode GEMV data while reusing the existing GEMM weight layouts."""

from __future__ import annotations

import argparse
import json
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
except ImportError:  # Standalone: python frontend/data_gen/relayout/relayout_gemv.py
    from frontend.data_gen.relayout.relayout_gemm import (  # type: ignore[no-redef]
        BASE_HW_PARAMS,
        KV_HW_PARAMS,
        install_target_slices,
        kv_install_targets_for_config,
    )


# ---------------------------------------------------------------------------
# GEMV-specific B-weight relayout:  n8 k2 k4 kr (K//(r*8)) (N//8)
#
#  ・N-slice first  → [K, slice_n]
#  ・transaction unit = n8k2 = 8 N × 2 K = 16 fp16
#  ・k4 = 4  inner K grouping  (k2 × k4 = k8 per ring transmission)
#  ・kr = ring_size  ring_order reorder dimension (28 for BASE, 4 for KV)
#  ・ring_order reorder on kr dimension  (rolled per logical slice)
#  ・remapping granularity: n8k2k4 = 64 fp16 contiguous
# ---------------------------------------------------------------------------

def relayout_gemv_B_k2n8kr(
    weight_slice: np.ndarray,
    logical_slice: int,
    slice_n: int,
    ring_order: np.ndarray,
) -> np.ndarray:
    """GEMV B-weight relayout:  n8 k2 k4 kr (K//(r*8)) (N//8).

    Parameters
    ----------
    weight_slice : np.ndarray
        N-sliced weight with shape ``(K, slice_n)``.
        K must be divisible by 8*r, slice_n by 8.
    logical_slice : int
        Logical slice index (0 … num_logical_slices-1).  Determines the
        roll of *ring_order* so that each slice sees its "own" K-block
        first, matching the order A data arrives through the ring.
    slice_n : int
        N elements per logical slice.
    ring_order : np.ndarray
        1-D integer array, the ring traversal order (len = ring_size = kr).
    """
    if weight_slice.ndim != 2:
        raise ValueError("weight_slice must be 2-D (K, slice_n)")
    K, sn = weight_slice.shape
    if sn != slice_n:
        raise ValueError(f"weight_slice columns {sn} != slice_n {slice_n}")

    ring_size = len(ring_order)
    K4 = 4                     # k4: inner K grouping  (k2 × k4 = k8 per ring tx)
    if K % (ring_size * K4 * 2) != 0:
        raise ValueError(f"K={K} must be divisible by {ring_size * K4 * 2}")
    if slice_n % 8 != 0:
        raise ValueError(f"slice_n={slice_n} must be divisible by 8")

    K_outer = K // (ring_size * K4 * 2)
    N_outer = slice_n // 8

    # ---- step 1: reshape  [K, slice_n] → [kr, K_inner, k4, k2, N_outer, n8] ----
    #  K = kr × stride + K_inner × 8 + k4 × 2 + k2
    #    where stride = K / ring_size  (e.g. 32 for BASE, 256 for KV)
    #  kr is axis 0 → ring_order reorder.
    #  K_inner = K_outer  is the "round" index within each kr block.
    reshaped = weight_slice.reshape(ring_size, K_outer, K4, 2, N_outer, 8).copy()

    # ---- step 2: ring reorder on kr  (per-slice roll) ----
    ring_arr = np.asarray(ring_order, dtype=np.intp)
    start_pos = int(np.where(ring_arr == logical_slice)[0][0])
    rolled_ring = np.roll(ring_arr, -start_pos)
    reordered = reshaped[rolled_ring, :, :, :, :, :]
    # shape:  [kr, K_inner, k4, k2, N_outer, n8]

    # ---- step 3: transpose to desired memory order ----
    #  Current axes:  0:kr  1:K_inner  2:k4  3:k2  4:N_outer  5:n8
    #  Desired  axes:  N_outer, K_inner, kr, k4, k2, n8
    #  → memory (innermost first):  n8(8), k2(2), k4(4), kr(r), K_inner, N_outer
    #  n8k2k4 = 64 fp16 contiguous → ring_order reorders these 64-fp16 chunks.
    transposed = reordered.transpose(4, 1, 0, 2, 3, 5)
    # shape:  [N//8, K_inner, kr, k4, 2, 8]

    # ---- step 4: flatten ----
    return transposed.reshape(-1)


def _relayout_n8k(weight_slice: np.ndarray) -> np.ndarray:
    """GEMV B-weight relayout: n8k — N grouped by 8 for parallel computation.

    Hardware processes 8 N positions in parallel (128-bit vector).  Within
    each N group, all K elements stream through so the 8 parallel N lanes
    accumulate dot-product partials together.

    Parameters
    ----------
    weight_slice : np.ndarray
        Shape ``(K, N)``.  N must be a multiple of 8.
    """
    arr = np.asarray(weight_slice, dtype=np.float16)
    K, N = arr.shape
    if N % 8 != 0:
        raise ValueError(f"n8k requires N divisible by 8, got N={N}")
    result = np.empty(K * N, dtype=arr.dtype)
    idx = 0
    for n_group in range(0, N, 8):       # N//8 parallel groups
        for k in range(K):               # all K stream through
            for n_off in range(8):       # 8 N lanes in parallel
                result[idx] = arr[k, n_group + n_off]
                idx += 1
    return result


def _load_case_tensors(
    case_entry: dict[str, object], golden_dir: Path
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    inputs: dict[str, np.ndarray] = {}
    for raw_entry in case_entry["inputs"]:  # type: ignore[index]
        entry = dict(raw_entry)
        inputs[str(entry["port"])] = load_golden_tensor(golden_dir / str(entry["path"]))
    output_entry = dict(case_entry["output"])  # type: ignore[arg-type]
    return inputs, load_golden_tensor(golden_dir / str(output_entry["path"]))


def _split_weight_streams(linearized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split linearized weight into B/B' via 64-fp16 ping-pong chunks.

    Hardware reads B and B' alternately in chunks of 4×256-bit = 128 bytes
    = 64 fp16 values.  Even chunks → B, odd chunks → B'.
    If the payload is smaller than 128 fp16, no split is performed and the
    full weight is returned as both B and B' (single-bank mode).
    """
    values = np.asarray(linearized, dtype=np.float16).reshape(-1)
    CHUNK = 64  # fp16 values per ping-pong slice
    if values.size < (2 * CHUNK):
        return values, values
    if values.size % (2 * CHUNK) != 0:
        raise ValueError(
            f"weight payload must be multiple of {2 * CHUNK} fp16, got {values.size}"
        )
    b_parts: list[np.ndarray] = []
    bp_parts: list[np.ndarray] = []
    for start in range(0, values.size, 2 * CHUNK):
        b_parts.append(values[start : start + CHUNK])
        bp_parts.append(values[start + CHUNK : start + 2 * CHUNK])
    return np.concatenate(b_parts), np.concatenate(bp_parts)


def _write_gemv_slice(
    slice_dir: Path,
    activation: np.ndarray,
    weight_linearized: np.ndarray,
    output: np.ndarray,
) -> None:
    weight_b, weight_bp = _split_weight_streams(weight_linearized)
    save_install_tensor(slice_dir, "matrix_A_linearized_128bit.bin", activation)
    save_install_tensor(slice_dir, "matrix_B_linearized_128bit.bin", weight_b)
    save_install_tensor(slice_dir, "matrix_Bp_linearized_128bit.bin", weight_bp)
    save_install_tensor(slice_dir, "matrix_D_linearized_128bit.bin", output)


def write_gemv_ring_case(
    case_entry: dict[str, object],
    golden_dir: Path,
    install_dir: Path,
    config: dict[str, object],
    op_label: str = "",
) -> None:
    inputs, output_tensor = _load_case_tensors(case_entry, golden_dir)
    weight_raw = np.asarray(inputs["B"])
    activation = np.asarray(inputs["A"]).reshape(-1, order="F")
    entry_id = op_label or str(case_entry.get("instance_id", case_entry.get("id", case_entry.get("name", ""))))
    op_dir = install_dir / entry_id
    group_scope = case_entry.get("group_scope")

    if group_scope == "kv_slot":
        if weight_raw.ndim != 3:
            raise ValueError(
                f"k_local kv_slot decode_gemv_ring weight must be 3D (K, head_dim_p, groups), "
                f"got {weight_raw.shape}"
            )
        k_size, n_per_group, num_groups = weight_raw.shape
        hw_params = KV_HW_PARAMS
        logical_slices = hw_params["num_slices"]
        ring_order = np.array(hw_params["ring_order"], dtype=np.intp)
        ring_size = len(ring_order)

        kv_pad_k = int(config.get("kv_padding_b", 0))
        if kv_pad_k > 0:
            if kv_pad_k > k_size:
                padded = np.zeros((kv_pad_k, n_per_group, num_groups), dtype=weight_raw.dtype, order="F")
                padded[:k_size, :, :] = weight_raw
                weight_raw = padded
                k_size = kv_pad_k
            elif kv_pad_k < k_size:
                if np.any(weight_raw[kv_pad_k:]):
                    raise ValueError(
                        f"cannot slice non-zero weight rows above kv_padding_b={kv_pad_k}"
                    )
                weight_raw = weight_raw[:kv_pad_k, :, :]
                k_size = kv_pad_k

        kv_pad_a = int(config.get("kv_padding_a", 0))
        if kv_pad_a > 0:
            pad_total = kv_pad_a * ring_size
            if pad_total > activation.size:
                act_pad = np.zeros(pad_total, dtype=activation.dtype)
                act_pad[: activation.size] = activation
                activation = act_pad
            elif pad_total < activation.size:
                if np.any(activation[pad_total:]):
                    raise ValueError(
                        f"cannot slice non-zero activation tail above {pad_total}"
                    )
                activation = activation[:pad_total]

        if k_size % (ring_size * 8) != 0:
            raise ValueError(
                f"kv_slot GEMV K={k_size} must be divisible by {ring_size * 8}"
            )
        if n_per_group % logical_slices != 0:
            raise ValueError(
                f"kv_slot GEMV N={n_per_group} must divide {logical_slices} logical slices"
            )
        if activation.size != k_size:
            raise ValueError(
                f"kv_slot GEMV activation size {activation.size} != K={k_size}"
            )
        output_2d = np.asarray(output_tensor).reshape(n_per_group, num_groups, order="F")
        slice_k = k_size // ring_size
        slice_n = n_per_group // logical_slices
        phys_map = BASE_HW_PARAMS["physical_mapping"]
        for g_idx in range(num_groups):
            for logical_slice in range(logical_slices):
                n_start = logical_slice * slice_n
                weight_slice = weight_raw[:, n_start : n_start + slice_n, g_idx]
                weight_linearized = relayout_gemv_B_k2n8kr(
                    weight_slice,
                    logical_slice,
                    slice_n,
                    ring_order,
                )
                physical_slice = phys_map[g_idx * logical_slices + logical_slice]
                a_chunk = activation[logical_slice * slice_k : (logical_slice + 1) * slice_k]
                _write_gemv_slice(
                    op_dir / f"slice{physical_slice:02d}",
                    a_chunk,
                    weight_linearized,
                    output_2d[n_start : n_start + slice_n, g_idx],
                )
        return

    weight = np.asarray(weight_raw).squeeze()
    output = np.asarray(output_tensor).reshape(-1, order="F")
    if weight.ndim != 2:
        raise ValueError(f"decode_gemv_ring weight must be 2D, got {weight.shape}")

    k_size, n_size = weight.shape

    # --- Select HW params using explicit group_scope when present ----------
    kv_dim = int(config["num_key_value_heads"]) * int(
        config.get("head_dim_padded", config["head_dim"])
    )
    if group_scope == "kv_shared_4":
        is_kv_gemv = True
    elif group_scope in ("global_28", "pass_q", "pass_out"):
        is_kv_gemv = False
    else:
        is_kv_gemv = (n_size == kv_dim and n_size < k_size)
    hw_params = KV_HW_PARAMS if is_kv_gemv else BASE_HW_PARAMS
    logical_slices = hw_params["num_slices"]  # 4 for KV, 28 otherwise
    ring_order = np.array(hw_params["ring_order"], dtype=np.intp)
    ring_size = len(ring_order)  # 28 for BASE, 4 for KV

    # --- kv_padding for K/V ------------------------------------------------
    kv_pad_k = int(config.get("kv_padding_b", 0))
    if is_kv_gemv and kv_pad_k > 0:
        if kv_pad_k > k_size:
            weight_pad = np.zeros((kv_pad_k, n_size), dtype=weight.dtype)
            weight_pad[:k_size, :] = weight
            weight = weight_pad
            k_size = kv_pad_k
        elif kv_pad_k < k_size:
            if np.any(weight[kv_pad_k:]):
                raise ValueError(
                    f"cannot slice non-zero weight rows above kv_padding_b={kv_pad_k}"
                )
            weight = weight[:kv_pad_k, :]
            k_size = kv_pad_k

    # --- kv_padding for activation: pad/slice A to kv_padding_a * ring_size
    kv_pad_a = int(config.get("kv_padding_a", 0))
    if is_kv_gemv and kv_pad_a > 0:
        pad_total = kv_pad_a * ring_size
        if pad_total > activation.size:
            act_pad = np.zeros(pad_total, dtype=activation.dtype)
            act_pad[: activation.size] = activation
            activation = act_pad
        elif pad_total < activation.size:
            if np.any(activation[pad_total:]):
                raise ValueError(
                    f"cannot slice non-zero activation tail above {pad_total}"
                )
            activation = activation[:pad_total]

    if k_size % (ring_size * 8) != 0:
        raise ValueError(
            f"ring GEMV K={k_size} must be divisible by {ring_size * 8} (ring_size×8)"
        )
    if n_size % logical_slices != 0:
        raise ValueError(
            f"ring GEMV N={n_size} must divide {logical_slices} logical slices"
        )
    if activation.size != k_size:
        raise ValueError(
            f"ring GEMV activation size {activation.size} != K={k_size}"
        )
    if output.size != n_size:
        raise ValueError("ring GEMV output dimensions do not match the weight N")

    # K split by ring_size; N split by logical slices.
    slice_k = k_size // ring_size        # K per ring slice
    slice_n = n_size // logical_slices   # N per logical slice

    for logical_slice in range(logical_slices):
        n_start = logical_slice * slice_n
        weight_slice = weight[:, n_start : n_start + slice_n]  # [K, slice_n]

        weight_linearized = relayout_gemv_B_k2n8kr(
            weight_slice,
            logical_slice,
            slice_n,
            ring_order,
        )

        if is_kv_gemv:
            kv_targets = kv_install_targets_for_config(config)
            phys_slices = kv_targets[logical_slice]
        else:
            phys_slices = install_target_slices(hw_params, logical_slice)
        for physical_slice in phys_slices:
            a_chunk = activation[logical_slice * slice_k : (logical_slice + 1) * slice_k]
            _write_gemv_slice(
                op_dir / f"slice{physical_slice:02d}",
                a_chunk,
                weight_linearized,
                output[n_start : n_start + slice_n],
            )


def _write_gemv_local_grouped(
    case_entry: dict[str, object],
    golden_dir: Path,
    install_dir: Path,
    config: dict[str, object],
    op_label: str = "",
) -> None:
    """Install grouped (two-heads-per-4-slice) local GEMV data."""

    dims = decode_padded_dims(config)
    used_slices = int(config["used_slices"])
    hidden_p = dims["hidden_padded"]
    per_slice = hidden_p // used_slices

    inputs, output_tensor = _load_case_tensors(case_entry, golden_dir)
    activation = np.asarray(inputs["A"])
    weight = np.asarray(inputs["B"], dtype=np.float16)
    output = np.asarray(output_tensor)

    instance_id = str(case_entry.get("instance_id", ""))
    is_qkt = "qkt" in instance_id

    entry_id = op_label or str(case_entry.get("instance_id", ""))
    op_dir = install_dir / entry_id

    activation_flat = activation.reshape(-1, order="F")

    for logical_slice in range(used_slices):
        physical_slice = BASE_HW_PARAMS["physical_mapping"][logical_slice]
        if is_qkt:
            act_chunk = activation_flat[
                logical_slice * per_slice : (logical_slice + 1) * per_slice
            ]
        else:
            act_chunk = np.asarray(activation[:, logical_slice], dtype=np.float16)

        b_slice = np.asarray(weight[:, :, logical_slice], dtype=np.float16)
        # B is [N, K]; relayout_n8k expects [K, N].
        weight_linearized = _relayout_n8k(b_slice.T)
        out_slice = np.asarray(output[:, logical_slice])

        _write_gemv_slice(
            op_dir / f"slice{physical_slice:02d}",
            act_chunk,
            weight_linearized,
            out_slice,
        )


def write_gemv_local_case(
    case_entry: dict[str, object],
    golden_dir: Path,
    install_dir: Path,
    config: dict[str, object],
    op_label: str = "",
) -> None:
    dims = decode_padded_dims(config)
    if dims["heads_per_group"] > 1:
        return _write_gemv_local_grouped(
            case_entry, golden_dir, install_dir, config, op_label
        )

    inputs, output_tensor = _load_case_tensors(case_entry, golden_dir)
    weight = np.asarray(inputs["B"])
    activation = np.asarray(inputs["A"])
    output = np.asarray(output_tensor)
    heads = int(config.get("num_attention_heads_padded", config["num_attention_heads"]))
    slices_per_head = int(config["slice_per_head"])

    # Squeeze extra singleton dimension if present (QKT sub-ops produce
    # weight shape (head_dim, attn_len//4, 1, heads) instead of (head_dim, attn_len, heads)).
    if weight.ndim == 4 and weight.shape[2] == 1:
        weight = weight[:, :, 0, :]  # (head_dim, attn_len//4, heads)

    if weight.shape[2] != heads or activation.shape[1] != heads:
        raise ValueError(
            f"local GEMV head mismatch: weight={weight.shape}, activation={activation.shape}"
        )
    k_size = weight.shape[0]
    vector_length = weight.shape[1]
    output_slices = output.shape[1]  # slices_per_head for original, 1 for sub-ops

    # Sub-op case: golden B covers 4 slices x sub_k K elements (stacked along K).
    # Split into 4 chunks of sub_k each, one chunk per slice.
    # Chunk c for head h → slice h*4+c.
    if output_slices == 1 and k_size < int(config.get("head_dim_padded", config["head_dim"])):
        entry_id = op_label or str(case_entry.get("instance_id", case_entry.get("id", case_entry.get("name", ""))))
        op_dir = install_dir / entry_id
        sub_k = k_size // slices_per_head  # 32//4 = 8

        for head in range(heads):
            for c in range(slices_per_head):
                k_start = c * sub_k
                k_end = k_start + sub_k
                weight_chunk = weight[k_start:k_end, :, head]  # (sub_k, attn_len)
                weight_linearized = _relayout_n8k(weight_chunk)
                act_chunk = activation[k_start:k_end, head, 0]  # (sub_k,)
                output_slice = output[:, 0, head]  # (attn_len,)
                physical_slice = head * slices_per_head + c
                _write_gemv_slice(op_dir / f"slice{physical_slice:02d}",
                                  act_chunk, weight_linearized, output_slice)
        return

    if k_size % slices_per_head:
        raise ValueError(
            f"local GEMV K={k_size} must divide slices_per_head={slices_per_head}"
        )
    slice_k = k_size // slices_per_head
    valid_output_dims = (vector_length, slice_k)
    if (
        output.ndim < 3
        or output.shape[0] not in valid_output_dims
        or output.shape[1] not in (slices_per_head, 1)
        or output.shape[2] != heads
    ):
        raise ValueError(
            "local GEMV output must contain one partial vector per head slice; "
            f"got {output.shape}"
        )
    output_slices = output.shape[1]  # slices_per_head for original, 1 for sub-ops
    # Detect whether A is split along the K dimension (head_dim).
    # op22 (Q): A shape (128,7,1) → K-split, each slice gets A_chunk.
    # op29 (softmax): A shape (32,7,1) → NOT K-split, full A per slice.
    # The shared K dimension (attention_length=32) is the reduction dim.
    a_is_k_split = (activation.shape[0] == k_size)  # k_size = head_dim
    entry_id = op_label or str(case_entry.get("instance_id", case_entry.get("id", case_entry.get("name", ""))))
    op_dir = install_dir / entry_id

    for head in range(heads):
        # ---- Full A per head (when NOT K-split, e.g. op29 softmax) ----
        if not a_is_k_split:
            act_head = np.asarray(activation[:, head, 0], dtype=np.float16).reshape(-1)

        # ---- B (weight) split by head_dim across slices_per_head ----
        for local_slice in range(output_slices):
            start = local_slice * slice_k
            end = start + slice_k
            weight_slice = weight[start:end, :, head]          # (hd_slice, attn_len)

            # JSON B shape: op22=(K=attn_len, N=hd_slice), op29=(K=hd_slice, N=attn_len).
            # n8k groups the N (output) dimension by 8 for parallel computation.
            # op22 output dim = attn_len → n8k on attn_len
            # op29 output dim = hd_slice → transpose so hd_slice becomes N
            if a_is_k_split:
                # op22: weight_slice=(hd_slice, attn_len), N=attn_len=output dim
                weight_linearized = _relayout_n8k(weight_slice)
            else:
                # op29: weight_slice=(hd_slice, attn_len), transpose so N=hd_slice=output dim
                weight_linearized = _relayout_n8k(weight_slice.T)

            # ---- A (activation) — K-split for op22, full vector for op29 ----
            if a_is_k_split:
                act_slice = activation[start:end, head, 0]    # (slice_k,)
                act_linearized = np.asarray(act_slice, dtype=np.float16).reshape(-1)
            else:
                act_linearized = act_head  # full softmax (attention_length,)

            # ---- D (output) split by local_slice ----
            output_slice = output[:, local_slice, head]        # (attention_length,)

            # ---- Physical mapping ----
            # Both QK^T (op22) and SV (op29) use the per-head logical slice
            # layout ``head*slice_per_head + local_slice``.  For the small
            # model this is identical to the old KV install_targets table.
            logical_slice = head * slices_per_head + local_slice
            physical_slice = BASE_HW_PARAMS["physical_mapping"][logical_slice]
            _write_gemv_slice(op_dir / f"slice{physical_slice:02d}",
                              act_linearized, weight_linearized, output_slice)


def write_gemv_case(
    case_entry: dict[str, object],
    golden_dir: Path,
    install_dir: Path,
    config: dict[str, object],
    op_label: str = "",
) -> None:
    policy = str(case_entry["slice_policy"])
    if policy == "gemv_ring":
        write_gemv_ring_case(case_entry, golden_dir, install_dir, config, op_label)
    elif policy == "gemv_local":
        write_gemv_local_case(case_entry, golden_dir, install_dir, config, op_label)
    else:
        raise ValueError(f"unsupported GEMV slice policy: {policy}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relayout one Decode GEMV operator.")
    parser.add_argument("operator", choices=("decode_gemv_ring", "decode_gemv_local"))
    parser.add_argument("--manifest", type=Path, default=GOLDEN_ARTIFACTS_DIR / "python_golden_decode" / "manifest.json")
    parser.add_argument("--install-dir", type=Path, default=INSTALL_ARTIFACTS_DIR / "install_decode")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = next(
        (entry for entry in manifest["operators"] if entry["name"] == args.operator),
        None,
    )
    if selected is None:
        raise ValueError(f"operator {args.operator!r} is not present in {args.manifest}")
    write_gemv_case(selected, args.manifest.parent, args.install_dir, manifest["config"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
