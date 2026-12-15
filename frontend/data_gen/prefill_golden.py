"""Generic multi-pass, multi-layer Prefill golden arithmetic runtime & exporter.

Supports both bit-exact hardware-proxy arithmetic (``backend="v9"`` via
``golden_runtime_v9/sa_dual_mac.dll`` + ``SFU_Coeff.zip``) and a pure-NumPy
fallback (``backend="numpy"``), with arbitrary attention passes, ``replicate``
and ``k_local`` KV layouts, split-half ``head_dim`` padding, FFN K-tiling,
and multi-layer residual chaining.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_DIR = Path(__file__).resolve().parent / "golden_runtime_v9"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.data_loader import (  # noqa: E402
    LayerWeights,
    load_layer_weights,
    load_rope_tables,
    synthesize_layer_weights,
)
from frontend.layout_plan import LayoutPlan, derive_layout_plan, q_head_to_kv_head  # noqa: E402
from frontend.paths import SFU_COEFF_DIR  # noqa: E402
from frontend.program_gen.prefill import (  # noqa: E402
    KV_GROUPS,
    PHYSICAL,
    RING4,
    RING28,
    build_prefill_program,
)


# ---------------------------------------------------------------------------
#  Low-level arithmetic primitives
# ---------------------------------------------------------------------------

def half(x: np.ndarray) -> np.ndarray:
    """Convert to IEEE FP16 with flush-to-zero on subnormals."""
    out = np.asarray(x, dtype=np.float16).copy()
    tiny = np.abs(out) < np.finfo(np.float16).tiny
    out[tiny] = np.copysign(np.float16(0), out[tiny])
    return out


def mul_fp32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply in FP32 with positive zero normalization (FMA with C=+0)."""
    out = np.asarray(a, np.float32) * np.asarray(b, np.float32)
    out[out == 0] = np.float32(0)
    return out


def fma_fp32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact scalar IEEE-754 fused multiply-add in FP32."""
    ba, bb, bc = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(c, np.float32))
    out = np.array(
        [math.fma(float(x), float(y), float(z)) for x, y, z in zip(ba.flat, bb.flat, bc.flat)],
        dtype=np.float32,
    )
    return out.reshape(ba.shape)


def reduce3(values: np.ndarray) -> np.ndarray:
    """Three-chain FP32 accumulation along axis 0."""
    vals = np.asarray(values, dtype=np.float32)
    partial = np.zeros((3, *vals.shape[1:]), np.float32)
    for i, row in enumerate(vals):
        partial[i % 3] = np.float32(partial[i % 3] + row)
    r = len(vals) % 3
    return np.float32(np.float32(partial[r] + partial[(r + 1) % 3]) + partial[(r + 2) % 3])


def local_squares_fma(x: np.ndarray) -> np.ndarray:
    """Three-chain FMA square accumulation across axis 0 of ``(ch, seq)``."""
    arr = np.asarray(x, dtype=np.float32)
    partial = np.zeros((3, arr.shape[1]), np.float32)
    for i, row in enumerate(arr):
        partial[i % 3] = fma_fp32(row, row, partial[i % 3])
    r = len(arr) % 3
    return np.float32(np.float32(partial[r] + partial[(r + 1) % 3]) + partial[(r + 2) % 3])


class PrefillArithmetic:
    """Arithmetic engine supporting ``v9`` (DLL + SFU LUTs) or ``numpy``."""

    def __init__(
        self,
        backend: str = "v9",
        runtime_dir: str | Path | None = None,
        threads: int = 4,
    ) -> None:
        if backend not in ("v9", "numpy"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'v9' or 'numpy'")
        self.backend = backend
        self.threads = int(threads)
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")

        self.library = None
        self.sfu = None
        self.tables: dict[str, Any] = {}
        if backend == "v9":
            rt = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
            dll_path = rt / "sa_dual_mac.dll"
            sfu_path = rt / "sfu_bitexact_probe.py"
            for req in (dll_path, sfu_path):
                if not req.is_file():
                    raise FileNotFoundError(f"Missing v9 runtime dependency: {req}")

            coeff_zip = rt / "SFU_Coeff.zip"
            coeff_dir = SFU_COEFF_DIR
            if coeff_zip.is_file():
                coeff_source = coeff_zip
            elif coeff_dir.is_dir():
                for lut_name in ("REC_SQRT", "Ex", "REC", "SiLU"):
                    lut_file = coeff_dir / f"{lut_name}.txt"
                    if not lut_file.is_file():
                        raise FileNotFoundError(f"Missing SFU LUT file: {lut_file}")
                coeff_source = coeff_dir
            else:
                raise FileNotFoundError(
                    f"Missing SFU LUT source (checked {coeff_zip} and {coeff_dir})"
                )

            self.library = ctypes.CDLL(str(dll_path))
            self.library.sa_dot16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5
            self.library.sa_dot16.restype = None

            spec = importlib.util.spec_from_file_location("prefill_golden_sfu", sfu_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load SFU probe module from {sfu_path}")
            self.sfu = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.sfu)
            self.tables = {
                name: self.sfu.Lookup(coeff_source, name)
                for name in ("REC_SQRT", "Ex", "REC", "SiLU")
            }
            contract = self.sfu.silu_lut_contract(self.tables["SiLU"])
            if not contract["positive_gt8_identity"] or not contract["negative_below_minus8_zero"]:
                raise ValueError("Expected current SiLU LUT contract (x>=8 -> x, x<-8 -> 0)")

    def dot(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute batched ``(batch, m, k) @ (batch, k, n)`` in FP16 -> FP32."""
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1] or a.shape[2] % 2:
            raise ValueError(f"Invalid SA operands: {a.shape}, {b.shape}")
        aw = np.ascontiguousarray(half(a), dtype=np.float16)
        bw = np.ascontiguousarray(half(b), dtype=np.float16)
        if not np.isfinite(aw).all() or not np.isfinite(bw).all():
            raise ValueError("SA finite operand contract violated")
        if self.backend == "numpy":
            res = np.matmul(aw.astype(np.float32), bw.astype(np.float32)).astype(np.float32)
        else:
            out = np.empty((a.shape[0], a.shape[1], b.shape[2]), dtype=np.uint32)
            assert self.library is not None
            self.library.sa_dot16(
                aw.ctypes.data,
                bw.ctypes.data,
                out.ctypes.data,
                aw.shape[0],
                aw.shape[1],
                aw.shape[2],
                bw.shape[2],
                self.threads,
            )
            res = out.view(np.float32).copy()
        if not np.isfinite(res).all():
            raise ValueError("SA produced a nonfinite value")
        return res

    def ring(self, weight: np.ndarray, x: np.ndarray, *, kv: bool = False) -> np.ndarray:
        """Execute 4-slice or 28-slice ring matrix multiplication ``(weight.T @ x) -> (N, seq)`` fp16."""
        count, order = (4, RING4) if kv else (28, RING28)
        k, n = weight.shape
        if x.ndim != 2 or x.shape[0] != k:
            raise ValueError(f"Incompatible ring x shape {x.shape} for weight {weight.shape}")
        seq = x.shape[1]
        if k % count or n % count:
            raise ValueError(f"Incompatible ring dimensions: weight={weight.shape}, count={count}")
        sk, sn = k // count, n // count
        if sk % 2 or sn % 32:
            raise ValueError(f"Ring K-pair/N32 tile alignment violated: sk={sk}, sn={sn}")
        if seq <= 0 or seq % 32 != 0:
            raise ValueError(f"sequence_length must be a positive multiple of 32, got {seq}")

        left, right = [], []
        for logical in range(count):
            start = order.index(logical)
            traversal = order[start:] + order[:start]
            index = np.arange(k).reshape(count, sk // 2, 2)[traversal].transpose(1, 0, 2).reshape(-1)
            left.append(weight[index, logical * sn:(logical + 1) * sn].T)
            right.append(x[index])
        return half(self.dot(np.stack(left), np.stack(right)).reshape(n, seq))

    def local_squares(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.backend == "numpy":
            return np.sum(arr * arr, axis=0, dtype=np.float32)
        return local_squares_fma(arr)

    def reduce_sum_blocks(self, blocks: np.ndarray) -> np.ndarray:
        arr = np.asarray(blocks, dtype=np.float32)
        if self.backend == "numpy":
            return np.sum(arr, axis=0, dtype=np.float32)
        return reduce3(arr)

    def fma(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        if self.backend == "numpy":
            return (np.asarray(a, np.float32) * np.asarray(b, np.float32) + np.asarray(c, np.float32)).astype(np.float32)
        return fma_fp32(a, b, c)

    def rsqrt(self, mean: np.ndarray) -> np.ndarray:
        arr = np.asarray(mean, dtype=np.float32)
        if self.backend == "numpy":
            return (1.0 / np.sqrt(arr.astype(np.float64))).astype(np.float32)
        assert self.sfu is not None
        return np.array([self.sfu.reciprocal_sqrt(v, self.tables["REC_SQRT"]) for v in arr], np.float32)

    def exp(self, shifted: np.ndarray) -> np.ndarray:
        arr = np.asarray(shifted, dtype=np.float32)
        if self.backend == "numpy":
            return np.exp(arr).astype(np.float32)
        tbl = self.tables["Ex"]
        return np.array([tbl(z) for z in arr.flat], np.float32).reshape(arr.shape)

    def rec(self, sums: np.ndarray) -> np.ndarray:
        arr = np.asarray(sums, dtype=np.float32)
        if self.backend == "numpy":
            return (np.float32(1.0) / arr).astype(np.float32)
        assert self.sfu is not None
        tbl = self.tables["REC"]
        return np.array([self.sfu.reciprocal(z, tbl) for z in arr.flat], np.float32).reshape(arr.shape)

    def silu(self, gate: np.ndarray) -> np.ndarray:
        arr = np.asarray(gate, dtype=np.float32)
        if self.backend == "numpy":
            clipped = np.clip(arr, -40.0, 40.0)
            return (arr / (np.float32(1.0) + np.exp(-clipped))).astype(np.float32)
        tbl = self.tables["SiLU"]
        return np.array([tbl(z) for z in arr.flat], np.float32).reshape(arr.shape)


# ---------------------------------------------------------------------------
#  Layout, padding, and slice splitting helpers
# ---------------------------------------------------------------------------

def _pad2d(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=arr.dtype)
    r, c = min(shape[0], arr.shape[0]), min(shape[1], arr.shape[1])
    out[:r, :c] = arr[:r, :c]
    return out


def embed_head_dim_cols(mat_2d: np.ndarray, num_heads: int, head_dim: int, head_dim_padded: int) -> np.ndarray:
    """Embed ``(K, num_heads * head_dim)`` into split-half padded ``(K, num_heads * head_dim_padded)``."""
    arr = np.asarray(mat_2d)
    k = arr.shape[0]
    if head_dim_padded == head_dim:
        return arr.reshape(k, num_heads * head_dim)
    real_half = head_dim // 2
    pad_half = head_dim_padded // 2
    src = arr.reshape(k, num_heads, head_dim)
    dst = np.zeros((k, num_heads, head_dim_padded), dtype=arr.dtype)
    dst[:, :, :real_half] = src[:, :, :real_half]
    dst[:, :, pad_half:pad_half + real_half] = src[:, :, real_half:]
    return dst.reshape(k, num_heads * head_dim_padded)


def embed_head_dim_rows(mat_2d: np.ndarray, num_heads: int, head_dim: int, head_dim_padded: int) -> np.ndarray:
    """Embed ``(num_heads * head_dim, N)`` into split-half padded ``(num_heads * head_dim_padded, N)``."""
    return embed_head_dim_cols(np.asarray(mat_2d).T, num_heads, head_dim, head_dim_padded).T


def embed_head_dim_vec(vec_1d: np.ndarray, num_heads: int, head_dim: int, head_dim_padded: int) -> np.ndarray:
    """Embed ``(num_heads * head_dim,)`` bias into split-half padded ``(num_heads * head_dim_padded,)``."""
    return embed_head_dim_cols(np.asarray(vec_1d).reshape(1, -1), num_heads, head_dim, head_dim_padded).reshape(-1)


def kv_pack(x: np.ndarray, kv_heads: int, slice_per_head: int, chunk: int) -> np.ndarray:
    """Pack ``(kv_heads * head_dim_padded, seq)`` into quarter-major ``(..., seq)``."""
    seq = x.shape[1]
    return (
        x.reshape(kv_heads, slice_per_head, chunk, seq)
        .transpose(1, 0, 2, 3)
        .reshape(kv_heads * slice_per_head * chunk, seq)
    )


def kv_unpack(x: np.ndarray, kv_heads: int, slice_per_head: int, chunk: int) -> np.ndarray:
    """Unpack quarter-major ``(slice_per_head * kv_heads * chunk, seq)`` back to head-major."""
    seq = x.shape[1]
    return (
        x.reshape(slice_per_head, kv_heads, chunk, seq)
        .transpose(1, 0, 2, 3)
        .reshape(kv_heads * slice_per_head * chunk, seq)
    )


def kv_weight_pack(w: np.ndarray, kv_heads: int, slice_per_head: int, chunk: int) -> np.ndarray:
    """Reorder K/V weight columns into quarter-major layout."""
    k = w.shape[0]
    return (
        w.reshape(k, kv_heads, slice_per_head, chunk)
        .transpose(0, 2, 1, 3)
        .reshape(k, kv_heads * slice_per_head * chunk)
    )


def rotate_half(x: np.ndarray, head_dim_padded: int) -> np.ndarray:
    """NeoX half-swap along ``head_dim_padded`` for ``(heads * head_dim_padded, seq)``."""
    seq = x.shape[1]
    half_dim = head_dim_padded // 2
    h = x.reshape(-1, head_dim_padded, seq)
    return np.concatenate((h[:, half_dim:], h[:, :half_dim]), axis=1).reshape(x.shape)


def _feature_slices(x: np.ndarray, used_slices: int = 28) -> dict[int, np.ndarray]:
    if x.shape[0] % used_slices != 0:
        raise ValueError(f"Axis 0 ({x.shape[0]}) must divide by {used_slices}")
    blocks = np.split(x, used_slices, axis=0)
    return {sid: blocks[logical] for logical, sid in enumerate(PHYSICAL)}


def _kv_quarter_slices(x: np.ndarray, slice_per_head: int = 4) -> dict[int, np.ndarray]:
    if x.shape[0] % slice_per_head != 0:
        raise ValueError(f"KV axis 0 ({x.shape[0]}) must divide by {slice_per_head}")
    blocks = np.split(x, slice_per_head, axis=0)
    return {sid: blocks[logical % slice_per_head] for logical, sid in enumerate(PHYSICAL)}


def _kv_group_quarter_slices(x_by_group: np.ndarray, slice_per_head: int = 4) -> dict[int, np.ndarray]:
    """Slice ``(groups, head_dim_padded, cols)`` across 28 physical slices."""
    chunk = x_by_group.shape[1] // slice_per_head
    out: dict[int, np.ndarray] = {}
    for logical, sid in enumerate(PHYSICAL):
        g = logical // slice_per_head
        q = logical % slice_per_head
        out[sid] = x_by_group[g, q * chunk:(q + 1) * chunk]
    return out


def _head_slices(x: np.ndarray, slice_per_head: int = 4) -> dict[int, np.ndarray]:
    return {sid: x[..., logical // slice_per_head] for logical, sid in enumerate(PHYSICAL)}


def _fit_to_width(arr: np.ndarray, target_rows: int) -> np.ndarray:
    """Zero-pad or trim zero-tail rows along axis 0 to match *target_rows*."""
    cur_rows = arr.shape[0]
    if cur_rows == target_rows:
        return arr.copy()
    if cur_rows < target_rows:
        out = np.zeros((target_rows, *arr.shape[1:]), dtype=arr.dtype)
        out[:cur_rows] = arr
        return out
    if np.count_nonzero(arr[target_rows:]) != 0:
        raise ValueError(
            f"Cannot shrink axis 0 from {cur_rows} to {target_rows}: trailing rows are non-zero"
        )
    return arr[:target_rows].copy()


def _prepare_pass_qo_weights(
    plan: LayoutPlan,
    lw: LayerWeights,
    q_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-pass packed ``(q_w_pass, q_bias_pass, o_w_pass)`` from ``plan.pass_q_heads``."""
    h_real = plan.hidden_size
    h_pad = plan.hidden_size_padded
    hd = plan.head_dim
    hd_p = plan.head_dim_padded
    pass_h = plan.pass_hidden

    q_full = embed_head_dim_cols(lw.q_weight, plan.num_attention_heads, hd, hd_p)
    q_bias_raw = (
        lw.q_bias.astype(np.float32)
        if (plan.has_qkv_bias and lw.q_bias is not None)
        else np.zeros((plan.q_dim,), dtype=np.float32)
    )
    qb_full = embed_head_dim_vec(q_bias_raw, plan.num_attention_heads, hd, hd_p)
    o_full = embed_head_dim_rows(lw.out_weight, plan.num_attention_heads, hd, hd_p)

    q_pass = np.zeros((h_pad, pass_h), dtype=np.float16)
    qb_pass = np.zeros((pass_h, 1), dtype=np.float32)
    o_pass = np.zeros((pass_h, h_pad), dtype=np.float16)
    for g, head_id in enumerate(plan.pass_q_heads[q_idx]):
        if head_id is None:
            continue
        src = slice(head_id * hd_p, (head_id + 1) * hd_p)
        dst = slice(g * hd_p, (g + 1) * hd_p)
        q_pass[:h_real, dst] = q_full[:, src]
        qb_pass[dst, 0] = qb_full[src]
        o_pass[dst, :h_real] = o_full[src, :]
    return q_pass, qb_pass, o_pass


# ---------------------------------------------------------------------------
#  Exporter
# ---------------------------------------------------------------------------

class _DiskExporter:
    """Content-addressed F-order golden tensor & slice writer."""

    def __init__(self, output_dir: Path, program: Mapping[str, Any], *, write_slice_text: bool = True) -> None:
        self.root = output_dir
        self.program = program
        self.provenance = program["generation_notes"]["operator_provenance"]
        self.write_slice_text = write_slice_text
        self.ops: list[dict[str, Any]] = []
        self.files: dict[str, dict[str, Any]] = {}
        (self.root / "tensor_data").mkdir(parents=True, exist_ok=True)

    def _save_tensor(self, value: np.ndarray, relative: str | None = None) -> dict[str, Any]:
        arr = np.asarray(value)
        if arr.dtype not in (np.float16, np.float32):
            arr = arr.astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite golden tensor")
        raw = arr.astype(arr.dtype.newbyteorder("<")).tobytes(order="F")
        digest = hashlib.sha256(raw).hexdigest()
        rel = relative or f"tensor_data/{digest}.bin"
        path = self.root / rel
        if rel not in self.files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            self.files[rel] = {"bytes": len(raw), "sha256": digest}
        elif self.files[rel]["sha256"] != digest:
            raise ValueError(f"Content collision at {rel}")
        return {
            "path": rel,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "order": "F",
            "endianness": "little",
            "bytes": len(raw),
            "sha256": digest,
        }

    def emit(
        self,
        *,
        stage: str,
        layer_idx: int,
        inputs: Mapping[str, np.ndarray],
        result: np.ndarray,
        slices: Mapping[int, np.ndarray],
        axes: list[str],
        attention_pass: int | None = None,
        kv_slot: int | None = None,
        ffn_tile: int | None = None,
        **notes: Any,
    ) -> None:
        index = len(self.ops)
        source = self.program["operators"][index]
        prov = self.provenance[index]
        if prov["stage"] != stage or prov["layer_index"] != layer_idx:
            raise AssertionError(
                f"Operator {index} mismatch: expected ({stage}, L{layer_idx}), got ({prov['stage']}, L{prov['layer_index']})"
            )
        if prov.get("attention_pass") != attention_pass or prov.get("kv_slot") != kv_slot or prov.get("ffn_tile") != ffn_tile:
            raise AssertionError(
                f"Operator {index} ({stage}) index mismatch: expected pass={attention_pass}, slot={kv_slot}, tile={ffn_tile}, "
                f"got pass={prov.get('attention_pass')}, slot={prov.get('kv_slot')}, tile={prov.get('ffn_tile')}"
            )
        if set(inputs) != set(source["inputs"]):
            raise ValueError(f"Input ports mismatch at op{index} ({stage}): {set(inputs)} vs {set(source['inputs'])}")
        if set(slices) != set(range(28)):
            raise ValueError(f"Expected 28 slices at op{index}, got {len(slices)}")

        encoded_notes: dict[str, Any] = {}
        for k, v in notes.items():
            if isinstance(v, np.ndarray):
                encoded_notes[k] = self._save_tensor(v)
            else:
                encoded_notes[k] = v

        slice_outputs = []
        expected_elems = math.prod(source["output"]["shape"])
        for sid, block in sorted(slices.items()):
            arr = np.asarray(block, dtype=result.dtype)
            if arr.size != expected_elems:
                raise ValueError(
                    f"Per-slice element count mismatch at op{index}/slice{sid}: {arr.size} != {expected_elems}"
                )
            rel = f"slice_tensors/op{index}/slice{sid:02d}/matrix_D_pre_relayout.bin"
            item = self._save_tensor(arr, rel)
            item["slice"] = sid
            if self.write_slice_text:
                raw = (self.root / rel).read_bytes()
                padded = raw + bytes((-len(raw)) % 16)
                text_rel = rel.removesuffix(".bin") + "_128bit.txt"
                text = "".join(
                    format(int.from_bytes(padded[k:k + 16], "little"), "0128b") + "\n"
                    for k in range(0, len(padded), 16)
                )
                (self.root / text_rel).write_text(text, encoding="ascii", newline="\n")
                self.files[text_rel] = {
                    "bytes": len(text),
                    "sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
                }
                item["text128_path"] = text_rel
            slice_outputs.append(item)

        self.ops.append(
            {
                "id": source["id"],
                "type": source["type"],
                "stage": stage,
                "layer_index": layer_idx,
                "attention_pass": attention_pass,
                "kv_slot": kv_slot,
                "ffn_tile": ffn_tile,
                "ffn_tile_width": prov.get("ffn_tile_width"),
                "group_scope": prov.get("group_scope", "shared_28"),
                "inputs": {port: self._save_tensor(val) for port, val in inputs.items()},
                "input_graph_sources": {p: s["source"] for p, s in source["inputs"].items()},
                "output": self._save_tensor(result, f"logical/op{index}/D.bin"),
                "axes": list(axes),
                "graph_per_slice_output_shape": source["output"]["shape"],
                "notes": encoded_notes,
                "slice_outputs": slice_outputs,
            }
        )


class _MemoryExporter:
    """Minimal validator-only exporter for fast in-memory numerical equivalence checks."""

    def __init__(self, program: Mapping[str, Any]) -> None:
        self.program = program
        self.provenance = program["generation_notes"]["operator_provenance"]
        self.ops: list[dict[str, Any]] = []
        self.index = 0

    def emit(
        self,
        *,
        stage: str,
        layer_idx: int,
        inputs: Mapping[str, np.ndarray],
        result: np.ndarray,
        slices: Mapping[int, np.ndarray],
        axes: list[str],
        attention_pass: int | None = None,
        kv_slot: int | None = None,
        ffn_tile: int | None = None,
        **notes: Any,
    ) -> None:
        del axes, notes
        idx = self.index
        source = self.program["operators"][idx]
        prov = self.provenance[idx]
        if prov["stage"] != stage or prov["layer_index"] != layer_idx:
            raise AssertionError(
                f"Operator {idx} mismatch: expected ({stage}, L{layer_idx}), got ({prov['stage']}, L{prov['layer_index']})"
            )
        if prov.get("attention_pass") != attention_pass or prov.get("kv_slot") != kv_slot or prov.get("ffn_tile") != ffn_tile:
            raise AssertionError(f"Operator {idx} ({stage}) metadata mismatch")
        if set(inputs) != set(source["inputs"]):
            raise ValueError(f"Input ports mismatch at op{idx} ({stage})")
        if set(slices) != set(range(28)):
            raise ValueError(f"Expected 28 slices at op{idx}")
        expected_elems = math.prod(source["output"]["shape"])
        for sid, block in slices.items():
            if np.asarray(block).size != expected_elems:
                raise ValueError(
                    f"Per-slice element count mismatch at op{idx}/slice{sid}: {np.asarray(block).size} != {expected_elems}"
                )
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite result at op{idx} ({stage})")
        self.index += 1


# ---------------------------------------------------------------------------
#  Execution core
# ---------------------------------------------------------------------------

def _execute_layer(
    *,
    layer_idx: int,
    x_pad: np.ndarray,
    lw: LayerWeights,
    cos: np.ndarray,
    sin: np.ndarray,
    mask_value: np.ndarray,
    plan: LayoutPlan,
    ffn_tiles: Sequence[int],
    ar: PrefillArithmetic,
    out: _DiskExporter | _MemoryExporter,
) -> dict[str, Any]:
    seq = x_pad.shape[1]
    zero = np.zeros((1,), np.float32)
    broadcast = lambda a: {sid: a for sid in range(plan.used_slices)}

    h_real = plan.hidden_size
    h_pad = plan.hidden_size_padded
    hd = plan.head_dim
    hd_p = plan.head_dim_padded
    chunk = plan.chunk
    sph = plan.slice_per_head
    kv_a = plan.kv_padding_a
    kv_b = plan.kv_padding_b
    inv_hidden = np.float32(1.0 / h_real)
    eps = np.float32(plan.rms_norm_eps)
    sm_scale = np.float32(hd ** -0.5)

    def run_rmsnorm(
        prefix: str,
        activation: np.ndarray,
        gamma: np.ndarray,
        *,
        kv: bool = False,
    ) -> np.ndarray:
        count = plan.kv_slice_count if kv else plan.used_slices
        blocks = np.split(activation, count, axis=0)
        partial = np.stack([ar.local_squares(b) for b in blocks])
        if kv:
            reduced = [ar.reduce_sum_blocks(partial[[g.index(s) for s in sorted(g)]]) for g in KV_GROUPS]
            for other in reduced[1:]:
                if ar.backend == "v9":
                    np.testing.assert_array_equal(reduced[0].view(np.uint32), other.view(np.uint32))
                else:
                    np.testing.assert_allclose(other, reduced[0], rtol=1e-6, atol=1e-6)
            total = reduced[0]
        else:
            total = ar.reduce_sum_blocks(partial[[PHYSICAL.index(s) for s in range(plan.used_slices)]])
        out.emit(
            stage=f"{prefix}_summac",
            layer_idx=layer_idx,
            inputs={"A": activation, "B": zero},
            result=total,
            slices=broadcast(total),
            axes=["token"],
            local_partial_squares=partial,
        )
        mean = ar.fma(total, inv_hidden, eps)
        scale = ar.rsqrt(mean)
        out.emit(
            stage=f"{prefix}_rsqrt",
            layer_idx=layer_idx,
            inputs={"A": total},
            result=scale,
            slices=broadcast(scale),
            axes=["token"],
            divisor=h_real,
            epsilon=float(eps),
        )
        scaled = mul_fp32(activation, scale[None])
        splitting = (lambda t: _kv_quarter_slices(t, sph)) if kv else (lambda t: _feature_slices(t, plan.used_slices))
        out.emit(
            stage=f"{prefix}_scale",
            layer_idx=layer_idx,
            inputs={"A": activation, "B": scale},
            result=scaled,
            slices=splitting(scaled),
            axes=["channel", "token"],
        )
        normalized = half(mul_fp32(scaled, gamma))
        out.emit(
            stage=f"{prefix}_weight",
            layer_idx=layer_idx,
            inputs={"A": gamma, "B": scaled},
            result=normalized,
            slices=splitting(normalized),
            axes=["channel", "token"],
        )
        return normalized

    def run_rope(
        prefix: str,
        act: np.ndarray,
        heads: int,
        *,
        attention_pass: int | None = None,
        kv_slot: int | None = None,
        replicate_kv: bool = False,
        per_group_kv: bool = False,
    ) -> np.ndarray:
        c = np.tile(np.concatenate((cos, cos), axis=0), (heads, 1))
        s = np.tile(np.concatenate((sin, -sin), axis=0), (heads, 1))
        if replicate_kv:
            c = kv_pack(c, heads, sph, chunk)
            s = kv_pack(s, heads, sph, chunk)
        elif per_group_kv:
            c = np.broadcast_to(c[None, ...], (plan.groups, hd_p, seq)).copy()
            s = np.broadcast_to(s[None, ...], (plan.groups, hd_p, seq)).copy()

        cosine = mul_fp32(act, c)
        source_sine = mul_fp32(act, s)
        if replicate_kv:
            sine = kv_pack(rotate_half(kv_unpack(source_sine, heads, sph, chunk), hd_p), heads, sph, chunk)
        elif per_group_kv:
            sine = np.stack([rotate_half(source_sine[g], hd_p) for g in range(plan.groups)])
        else:
            sine = rotate_half(source_sine, hd_p)

        if per_group_kv:
            splitter = lambda arr: _kv_group_quarter_slices(arr, sph)
        elif replicate_kv:
            splitter = lambda arr: _kv_quarter_slices(arr, sph)
        else:
            splitter = lambda arr: _feature_slices(arr, plan.used_slices)

        out.emit(
            stage=f"{prefix}_cos",
            layer_idx=layer_idx,
            inputs={"A": act, "B": c},
            result=cosine,
            slices=splitter(cosine),
            axes=["group", "channel", "token"] if per_group_kv else ["channel", "token"],
            attention_pass=attention_pass,
            kv_slot=kv_slot,
        )
        out.emit(
            stage=f"{prefix}_sin",
            layer_idx=layer_idx,
            inputs={"A": act, "B": s},
            result=sine,
            slices=splitter(sine),
            axes=["group", "channel", "token"] if per_group_kv else ["channel", "token"],
            attention_pass=attention_pass,
            kv_slot=kv_slot,
            D_is_after_rope_scatter=True,
            source_sine_product=source_sine,
        )
        result = half(np.float32(cosine + sine))
        out.emit(
            stage=f"{prefix}_merge",
            layer_idx=layer_idx,
            inputs={"A": cosine, "B": sine},
            result=result,
            slices=splitter(result),
            axes=["group", "channel", "token"] if per_group_kv else ["channel", "token"],
            attention_pass=attention_pass,
            kv_slot=kv_slot,
        )
        return result

    # 1. Attention RMSNorm + Q projections
    attn_gamma_pad = _pad2d(lw.attn_norm.reshape(-1, 1), (h_pad, 1))
    normalized = run_rmsnorm("attn_rmsnorm", x_pad, attn_gamma_pad, kv=False)

    queries: list[np.ndarray] = []
    out_weights_per_pass: list[np.ndarray] = []
    for p in range(plan.attention_passes):
        q_w_pass, q_b_pass, o_w_pass = _prepare_pass_qo_weights(plan, lw, p)
        out_weights_per_pass.append(o_w_pass)
        q_proj = ar.ring(q_w_pass, normalized, kv=False)
        out.emit(
            stage="q_proj",
            layer_idx=layer_idx,
            inputs={"A": normalized, "B": q_w_pass, "B'": q_w_pass},
            result=q_proj,
            slices=_feature_slices(q_proj, plan.used_slices),
            axes=["pass_channel", "token"],
            attention_pass=p,
        )
        q_biased = np.float32(q_proj.astype(np.float32) + q_b_pass)
        out.emit(
            stage="q_bias",
            layer_idx=layer_idx,
            inputs={"A": q_b_pass, "B": q_proj},
            result=q_biased,
            slices=_feature_slices(q_biased, plan.used_slices),
            axes=["pass_channel", "token"],
            attention_pass=p,
        )
        queries.append(
            run_rope("q_rope", q_biased, plan.heads_per_pass, attention_pass=p)
        )

    # 2. KV RMSNorm + KV branches
    x_kv = _fit_to_width(x_pad, kv_b)
    kv_gamma = _fit_to_width(lw.attn_norm.reshape(-1, 1), kv_b)
    kv_norm = run_rmsnorm("kv_rmsnorm", x_kv, kv_gamma, kv=True)

    k_weight_full = embed_head_dim_cols(lw.k_weight, plan.num_key_value_heads, hd, hd_p)
    v_weight_full = embed_head_dim_cols(lw.v_weight, plan.num_key_value_heads, hd, hd_p)
    k_bias_raw = (
        lw.k_bias.astype(np.float32)
        if (plan.has_qkv_bias and lw.k_bias is not None)
        else np.zeros((plan.num_key_value_heads * hd,), dtype=np.float32)
    )
    v_bias_raw = (
        lw.v_bias.astype(np.float32)
        if (plan.has_qkv_bias and lw.v_bias is not None)
        else np.zeros((plan.num_key_value_heads * hd,), dtype=np.float32)
    )
    k_bias_full = embed_head_dim_vec(k_bias_raw, plan.num_key_value_heads, hd, hd_p).reshape(-1, 1)
    v_bias_full = embed_head_dim_vec(v_bias_raw, plan.num_key_value_heads, hd, hd_p).reshape(-1, 1)

    canonical_k = np.zeros((plan.num_key_value_heads * hd_p, seq), dtype=np.float16)
    canonical_v = np.zeros((plan.num_key_value_heads * hd_p, seq), dtype=np.float16)

    slot_k_outputs: list[Any] = []
    slot_v_outputs: list[Any] = []
    if plan.kv_mode == "replicate":
        kw = _fit_to_width(k_weight_full, kv_b)
        vw = _fit_to_width(v_weight_full, kv_b)
        kw_packed = kv_weight_pack(kw, plan.num_key_value_heads, sph, chunk)
        vw_packed = kv_weight_pack(vw, plan.num_key_value_heads, sph, chunk)
        kb_packed = kv_weight_pack(k_bias_full.T, plan.num_key_value_heads, sph, chunk).T
        vb_packed = kv_weight_pack(v_bias_full.T, plan.num_key_value_heads, sph, chunk).T

        k_proj = ar.ring(kw_packed, kv_norm, kv=True)
        out.emit(
            stage="k_proj",
            layer_idx=layer_idx,
            inputs={"A": kv_norm, "B": kw_packed, "B'": kw_packed},
            result=k_proj,
            slices=_kv_quarter_slices(k_proj, sph),
            axes=["quarter_major_kv_channel", "token"],
            kv_slot=0,
        )
        k_biased = np.float32(k_proj.astype(np.float32) + kb_packed)
        out.emit(
            stage="k_bias",
            layer_idx=layer_idx,
            inputs={"A": kb_packed, "B": k_proj},
            result=k_biased,
            slices=_kv_quarter_slices(k_biased, sph),
            axes=["quarter_major_kv_channel", "token"],
            kv_slot=0,
        )
        v_proj = ar.ring(vw_packed, kv_norm, kv=True)
        out.emit(
            stage="v_proj",
            layer_idx=layer_idx,
            inputs={"A": kv_norm, "B": vw_packed, "B'": vw_packed},
            result=v_proj,
            slices=_kv_quarter_slices(v_proj, sph),
            axes=["quarter_major_kv_channel", "token"],
            kv_slot=0,
        )
        v_biased = half(np.float32(v_proj.astype(np.float32) + vb_packed))
        out.emit(
            stage="v_bias",
            layer_idx=layer_idx,
            inputs={"A": vb_packed, "B": v_proj},
            result=v_biased,
            slices=_kv_quarter_slices(v_biased, sph),
            axes=["quarter_major_kv_channel", "token"],
            kv_slot=0,
        )
        k_roped = run_rope(
            "k_rope",
            k_biased,
            plan.num_key_value_heads,
            kv_slot=0,
            replicate_kv=True,
        )
        canonical_k = kv_unpack(k_roped, plan.num_key_value_heads, sph, chunk)
        canonical_v = kv_unpack(v_biased, plan.num_key_value_heads, sph, chunk)
        slot_k_outputs.append(canonical_k)
        slot_v_outputs.append(canonical_v)
    else:
        # k_local mode: per-group 4-slice local KV heads with cache across repeated kv_ids.
        kw_zero = np.zeros((kv_b, hd_p), dtype=np.float16)
        vw_zero = np.zeros((kv_b, hd_p), dtype=np.float16)
        kb_zero = np.zeros((hd_p, 1), dtype=np.float32)
        vb_zero = np.zeros((hd_p, 1), dtype=np.float32)
        kv_cache_comp: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        zero_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        for s_idx in range(plan.k_local):
            slot_row = plan.slot_kv[s_idx]
            kw_grp = np.zeros((plan.groups, kv_b, hd_p), dtype=np.float16)
            vw_grp = np.zeros((plan.groups, kv_b, hd_p), dtype=np.float16)
            kb_grp = np.zeros((plan.groups, hd_p, 1), dtype=np.float32)
            vb_grp = np.zeros((plan.groups, hd_p, 1), dtype=np.float32)

            k_proj_grp = np.zeros((plan.groups, hd_p, seq), dtype=np.float16)
            k_bias_grp = np.zeros((plan.groups, hd_p, seq), dtype=np.float32)
            v_proj_grp = np.zeros((plan.groups, hd_p, seq), dtype=np.float16)
            v_bias_grp = np.zeros((plan.groups, hd_p, seq), dtype=np.float16)

            for g, kv_id in enumerate(slot_row):
                if kv_id is None:
                    if zero_cache is None:
                        kp = ar.ring(kw_zero, kv_norm, kv=True)
                        kb_out = np.float32(kp.astype(np.float32) + kb_zero)
                        vp = ar.ring(vw_zero, kv_norm, kv=True)
                        vb_out = half(np.float32(vp.astype(np.float32) + vb_zero))
                        zero_cache = (kw_zero, kb_zero, vw_zero, vb_zero, kp, kb_out, vp, vb_out)  # type: ignore[assignment]
                    kw_g, kb_g, vw_g, vb_g, kp, kb_out, vp, vb_out = zero_cache  # type: ignore[misc]
                else:
                    if kv_id not in kv_cache_comp:
                        sl_ch = slice(kv_id * hd_p, (kv_id + 1) * hd_p)
                        kw_g = _fit_to_width(k_weight_full[:, sl_ch], kv_b)
                        vw_g = _fit_to_width(v_weight_full[:, sl_ch], kv_b)
                        kb_g = k_bias_full[sl_ch].copy()
                        vb_g = v_bias_full[sl_ch].copy()
                        kp = ar.ring(kw_g, kv_norm, kv=True)
                        kb_out = np.float32(kp.astype(np.float32) + kb_g)
                        vp = ar.ring(vw_g, kv_norm, kv=True)
                        vb_out = half(np.float32(vp.astype(np.float32) + vb_g))
                        kv_cache_comp[kv_id] = (kw_g, kb_g, vw_g, vb_g, kp, kb_out, vp, vb_out)  # type: ignore[assignment]
                    kw_g, kb_g, vw_g, vb_g, kp, kb_out, vp, vb_out = kv_cache_comp[kv_id]  # type: ignore[misc]
                kw_grp[g] = kw_g
                vw_grp[g] = vw_g
                kb_grp[g] = kb_g
                vb_grp[g] = vb_g
                k_proj_grp[g] = kp
                k_bias_grp[g] = kb_out
                v_proj_grp[g] = vp
                v_bias_grp[g] = vb_out

            out.emit(
                stage="k_proj",
                layer_idx=layer_idx,
                inputs={"A": kv_norm, "B": kw_grp, "B'": kw_grp},
                result=k_proj_grp,
                slices=_kv_group_quarter_slices(k_proj_grp, sph),
                axes=["group", "head_channel", "token"],
                kv_slot=s_idx,
            )
            out.emit(
                stage="k_bias",
                layer_idx=layer_idx,
                inputs={"A": kb_grp, "B": k_proj_grp},
                result=k_bias_grp,
                slices=_kv_group_quarter_slices(k_bias_grp, sph),
                axes=["group", "head_channel", "token"],
                kv_slot=s_idx,
            )
            out.emit(
                stage="v_proj",
                layer_idx=layer_idx,
                inputs={"A": kv_norm, "B": vw_grp, "B'": vw_grp},
                result=v_proj_grp,
                slices=_kv_group_quarter_slices(v_proj_grp, sph),
                axes=["group", "head_channel", "token"],
                kv_slot=s_idx,
            )
            out.emit(
                stage="v_bias",
                layer_idx=layer_idx,
                inputs={"A": vb_grp, "B": v_proj_grp},
                result=v_bias_grp,
                slices=_kv_group_quarter_slices(v_bias_grp, sph),
                axes=["group", "head_channel", "token"],
                kv_slot=s_idx,
            )
            k_rope_grp = run_rope(
                "k_rope",
                k_bias_grp,
                1,
                kv_slot=s_idx,
                per_group_kv=True,
            )
            slot_k_outputs.append(k_rope_grp)
            slot_v_outputs.append(v_bias_grp)
            for kv_id, (cg, cs) in plan.canonical_kv_map.items():
                if cs == s_idx:
                    canonical_k[kv_id * hd_p:(kv_id + 1) * hd_p] = k_rope_grp[cg]
                    canonical_v[kv_id * hd_p:(kv_id + 1) * hd_p] = v_bias_grp[cg]

    # 3. Attention + Output partial projection (P passes)
    contexts: list[np.ndarray] = []
    partials: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []

    for p in range(plan.attention_passes):
        slot = plan.pass_to_slot[p]
        q_act = queries[p]
        left, right, selected_v = [], [], []
        for g in range(plan.groups):
            q_id = plan.pass_q_heads[p][g]
            if plan.kv_mode == "replicate":
                kh = 0 if q_id is None else q_head_to_kv_head(q_id, plan.num_attention_heads, plan.num_key_value_heads)
                k_head = canonical_k[kh * hd_p:(kh + 1) * hd_p]
                v_head = canonical_v[kh * hd_p:(kh + 1) * hd_p]
            else:
                k_head = slot_k_outputs[slot][g]
                v_head = slot_v_outputs[slot][g]
            for quarter in range(sph):
                q_sl = slice(g * hd_p + quarter * chunk, g * hd_p + (quarter + 1) * chunk)
                kv_sl = slice(quarter * chunk, (quarter + 1) * chunk)
                left.append(k_head[kv_sl].T)
                right.append(q_act[q_sl])
                selected_v.append(v_head[kv_sl])

        selected_k = np.stack(left)
        dot_qkt = ar.dot(selected_k, np.stack(right))
        qkt = dot_qkt.reshape(plan.groups, sph, seq, seq).transpose(2, 3, 1, 0)
        qkt_slices = {
            sid: qkt[:, :, logical % sph, logical // sph]
            for logical, sid in enumerate(PHYSICAL)
        }
        k_input_for_graph = slot_k_outputs[slot] if plan.kv_mode == "k_local" else kv_pack(canonical_k, plan.num_key_value_heads, sph, chunk)
        v_input_for_graph = slot_v_outputs[slot] if plan.kv_mode == "k_local" else kv_pack(canonical_v, plan.num_key_value_heads, sph, chunk)

        out.emit(
            stage="qkt",
            layer_idx=layer_idx,
            inputs={"A": q_act, "B": k_input_for_graph, "B'": k_input_for_graph},
            result=qkt,
            slices=qkt_slices,
            axes=["key", "query", "quarter", "local_head"],
            attention_pass=p,
            kv_slot=slot,
            selected_K_transposed=selected_k,
        )

        score = np.stack(
            [
                ar.reduce_sum_blocks(qkt[:, :, [grp.index(s) for s in sorted(grp)], h].transpose(2, 0, 1))
                for h, grp in enumerate(KV_GROUPS)
            ],
            axis=-1,
        )
        out.emit(
            stage="qkt_remote_sum",
            layer_idx=layer_idx,
            inputs={"A": qkt, "B": zero},
            result=score,
            slices=_head_slices(score, sph),
            axes=["key", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
        )

        scaled = ar.fma(score, sm_scale, mask_value[..., None])
        out.emit(
            stage="attn_scale_mask",
            layer_idx=layer_idx,
            inputs={"A": score, "C": mask_value},
            result=scaled,
            slices=_head_slices(scaled, sph),
            axes=["key", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
            scale=float(sm_scale),
        )

        maximum = scaled.max(axis=0, keepdims=True)
        out.emit(
            stage="attn_max",
            layer_idx=layer_idx,
            inputs={"A": scaled},
            result=maximum,
            slices=_head_slices(maximum, sph),
            axes=["one", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
        )

        shifted = np.float32(scaled - maximum)
        exp_val = ar.exp(shifted)
        out.emit(
            stage="attn_sub_exp",
            layer_idx=layer_idx,
            inputs={"A": scaled, "B": maximum},
            result=exp_val,
            slices=_head_slices(exp_val, sph),
            axes=["key", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
        )

        sums = ar.reduce_sum_blocks(exp_val)
        reciprocal = ar.rec(sums).reshape(1, seq, plan.groups)
        out.emit(
            stage="attn_sum_rec",
            layer_idx=layer_idx,
            inputs={"A": exp_val},
            result=reciprocal,
            slices=_head_slices(reciprocal, sph),
            axes=["one", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
            denominator=sums,
        )

        prob = half(mul_fp32(exp_val, reciprocal))
        out.emit(
            stage="attn_prob",
            layer_idx=layer_idx,
            inputs={"A": exp_val, "B": reciprocal},
            result=prob,
            slices=_head_slices(prob, sph),
            axes=["key", "query", "local_head"],
            attention_pass=p,
            kv_slot=slot,
        )

        prob_batch = np.stack([prob[:, :, h] for h in range(plan.groups) for _ in range(sph)])
        sv = half(ar.dot(np.stack(selected_v), prob_batch)).reshape(plan.pass_hidden, seq)
        out.emit(
            stage="sv",
            layer_idx=layer_idx,
            inputs={"A": prob, "B": v_input_for_graph, "B'": v_input_for_graph},
            result=sv,
            slices=_feature_slices(sv, plan.used_slices),
            axes=["pass_channel", "token"],
            attention_pass=p,
            kv_slot=slot,
            selected_V=np.stack(selected_v),
        )

        o_w = out_weights_per_pass[p]
        proj = ar.ring(o_w, sv, kv=False)
        out.emit(
            stage="out_proj",
            layer_idx=layer_idx,
            inputs={"A": sv, "B": o_w, "B'": o_w},
            result=proj,
            slices=_feature_slices(proj, plan.used_slices),
            axes=["padded_hidden", "token"],
            attention_pass=p,
            kv_slot=slot,
        )
        contexts.append(sv)
        partials.append(proj)
        probabilities.append(prob)

    # 4. Attention residual add chain
    residual = x_pad
    for p in range(plan.attention_passes):
        next_res = np.float32(residual + partials[p].astype(np.float32))
        out.emit(
            stage="attn_residual_add",
            layer_idx=layer_idx,
            inputs={"A": residual, "B": partials[p]},
            result=next_res,
            slices=_feature_slices(next_res, plan.used_slices),
            axes=["padded_hidden", "token"],
            attention_pass=p,
        )
        residual = next_res

    # 5. FFN RMSNorm + SwiGLU K-tiles + FFN residual chain
    ffn_gamma_pad = _pad2d(lw.ffn_norm.reshape(-1, 1), (h_pad, 1))
    ffn_norm = run_rmsnorm("ffn_rmsnorm", residual, ffn_gamma_pad, kv=False)

    gate_full = _pad2d(lw.ffn_gate_weight, (h_pad, plan.intermediate_size_padded))
    up_full = _pad2d(lw.ffn_up_weight, (h_pad, plan.intermediate_size_padded))
    down_full = _pad2d(lw.ffn_down_weight, (plan.intermediate_size_padded, h_pad))

    ffn_downs: list[np.ndarray] = []
    offset = 0
    for t_idx, tile_w in enumerate(ffn_tiles):
        sl_t = slice(offset, offset + tile_w)
        offset += tile_w
        gw = gate_full[:, sl_t]
        uw = up_full[:, sl_t]
        dw = down_full[sl_t, :]

        gate = ar.ring(gw, ffn_norm, kv=False)
        out.emit(
            stage="ffn_gate",
            layer_idx=layer_idx,
            inputs={"A": ffn_norm, "B": gw, "B'": gw},
            result=gate,
            slices=_feature_slices(gate, plan.used_slices),
            axes=["intermediate_tile", "token"],
            ffn_tile=t_idx,
        )
        up = ar.ring(uw, ffn_norm, kv=False)
        out.emit(
            stage="ffn_up",
            layer_idx=layer_idx,
            inputs={"A": ffn_norm, "B": uw, "B'": uw},
            result=up,
            slices=_feature_slices(up, plan.used_slices),
            axes=["intermediate_tile", "token"],
            ffn_tile=t_idx,
        )
        activated = ar.silu(gate)
        out.emit(
            stage="ffn_silu",
            layer_idx=layer_idx,
            inputs={"A": gate},
            result=activated,
            slices=_feature_slices(activated, plan.used_slices),
            axes=["intermediate_tile", "token"],
            ffn_tile=t_idx,
        )
        product = half(mul_fp32(activated, up))
        out.emit(
            stage="ffn_glu",
            layer_idx=layer_idx,
            inputs={"A": activated, "B": up},
            result=product,
            slices=_feature_slices(product, plan.used_slices),
            axes=["intermediate_tile", "token"],
            ffn_tile=t_idx,
        )
        down = ar.ring(dw, product, kv=False)
        out.emit(
            stage="ffn_down",
            layer_idx=layer_idx,
            inputs={"A": product, "B": dw, "B'": dw},
            result=down,
            slices=_feature_slices(down, plan.used_slices),
            axes=["padded_hidden", "token"],
            ffn_tile=t_idx,
        )
        ffn_downs.append(down)

    final = residual
    for t_idx in range(len(ffn_tiles)):
        next_final = np.float32(final + ffn_downs[t_idx].astype(np.float32))
        out.emit(
            stage="ffn_residual_add",
            layer_idx=layer_idx,
            inputs={"A": final, "B": ffn_downs[t_idx]},
            result=next_final,
            slices=_feature_slices(next_final, plan.used_slices),
            axes=["padded_hidden", "token"],
            ffn_tile=t_idx,
        )
        final = next_final

    # Collect canonical per-head contexts in real Q-head order for easy verification.
    real_contexts = np.zeros((plan.num_attention_heads * hd_p, seq), dtype=np.float16)
    real_probs = np.zeros((seq, seq, plan.num_attention_heads), dtype=np.float16)
    for p, row in enumerate(plan.pass_q_heads):
        for g, q_id in enumerate(row):
            if q_id is None:
                continue
            real_contexts[q_id * hd_p:(q_id + 1) * hd_p] = contexts[p][g * hd_p:(g + 1) * hd_p]
            real_probs[:, :, q_id] = probabilities[p][:, :, g]

    return {
        "final": final,
        "residual": residual,
        "canonical_k": canonical_k,
        "canonical_v": canonical_v,
        "context": real_contexts,
        "probability": real_probs,
    }


def run_prefill_golden(
    config: Mapping[str, object],
    *,
    program: Mapping[str, Any] | None = None,
    layer_weights: Sequence[LayerWeights] | None = None,
    hidden_input: np.ndarray | None = None,
    cos: np.ndarray | None = None,
    sin: np.ndarray | None = None,
    valid_length: int | None = None,
    attn_mask: np.ndarray | None = None,
    backend: str = "v9",
    runtime_dir: str | Path | None = None,
    threads: int = 4,
    kv_mode: str | None = None,
    ffn_align: int = 896,
    ffn_max_tile: int | None = None,
    pow2_hidden_slice: bool = False,
    output_dir: str | Path | None = None,
    write_slice_text: bool = True,
    overwrite: bool = False,
    weights_dir: str | Path | None = None,
    synthetic_weights: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Run generic multi-layer Prefill golden execution and optionally export artifacts."""
    cfg = dict(config)
    if program is None:
        program = build_prefill_program(
            cfg,
            kv_mode=kv_mode,
            ffn_align=ffn_align,
            ffn_max_tile=ffn_max_tile,
            pow2_hidden_slice=pow2_hidden_slice,
        )
    params = program["params"]
    seq = int(params["sequence_length"])
    plan_cfg = dict(cfg)
    for key in (
        "hidden_size",
        "hidden_size_padded",
        "intermediate_size",
        "intermediate_size_padded",
        "num_attention_heads",
        "num_attention_heads_padded",
        "num_key_value_heads",
        "head_dim",
        "head_dim_padded",
        "num_hidden_layers",
        "kv_padding_a",
        "kv_padding_b",
        "attention_passes",
        "heads_per_pass",
        "rms_norm_eps",
    ):
        if key in params:
            plan_cfg[key] = params[key]
    resolved_kv_mode = kv_mode or program.get("generation_notes", {}).get("kv_mode")
    plan = derive_layout_plan(plan_cfg, ffn_align=ffn_align, kv_mode=resolved_kv_mode)
    ffn_tiles = list(program["generation_notes"]["ffn_tiles"])

    ar = PrefillArithmetic(backend=backend, runtime_dir=runtime_dir, threads=threads)

    if hidden_input is None:
        rng = np.random.default_rng(int(seed) + 101)
        x_real = rng.uniform(-1.0, 1.0, (plan.hidden_size, seq)).astype(np.float32)
    else:
        x_real = np.asarray(hidden_input, dtype=np.float32)
        if x_real.shape == (plan.hidden_size_padded, seq):
            x_real = x_real[:plan.hidden_size].copy()
        elif x_real.shape != (plan.hidden_size, seq):
            raise ValueError(
                f"hidden_input must have shape ({plan.hidden_size}, {seq}) or ({plan.hidden_size_padded}, {seq}), "
                f"got {x_real.shape}"
            )

    valid_len = seq if valid_length is None else int(valid_length)
    if not 1 <= valid_len <= seq:
        raise ValueError(f"valid_length must be in [1, {seq}], got {valid_len}")

    if attn_mask is None:
        mask = (np.arange(seq)[:, None] > np.arange(seq)[None, :]) | (np.arange(seq)[:, None] >= valid_len)
        mask_value = np.where(mask, np.float32(-1e9), np.float32(0.0))
        x_in = x_real.copy()
        x_in[:, valid_len:] = 0.0
    else:
        mask_value = np.asarray(attn_mask, dtype=np.float32)
        if mask_value.shape != (seq, seq):
            raise ValueError(f"attn_mask must have shape ({seq}, {seq}), got {mask_value.shape}")
        x_in = x_real.copy()

    if cos is None or sin is None:
        rope_cfg = dict(cfg)
        rope_cfg["head_dim"] = plan.head_dim
        rope_cfg["head_dim_padded"] = plan.head_dim_padded
        rope_cfg["decode_attention_length"] = max(seq, int(cfg.get("decode_attention_length", seq)))
        rope_cfg.setdefault("rope_mode", "dynamic")
        cos_tbl, sin_tbl = load_rope_tables(rope_cfg)
        cos_seq = np.asarray(cos_tbl[:, :seq], dtype=np.float32)
        sin_seq = np.asarray(sin_tbl[:, :seq], dtype=np.float32)
    else:
        cos_seq = np.asarray(cos, dtype=np.float32)
        sin_seq = np.asarray(sin, dtype=np.float32)
        if cos_seq.shape != (plan.head_dim_padded // 2, seq) or sin_seq.shape != (plan.head_dim_padded // 2, seq):
            raise ValueError(
                f"cos/sin must have shape ({plan.head_dim_padded // 2}, {seq}), got {cos_seq.shape}, {sin_seq.shape}"
            )

    resolved_weights: list[LayerWeights] = []
    for l_idx in range(plan.num_hidden_layers):
        if layer_weights is not None:
            resolved_weights.append(layer_weights[l_idx])
        elif synthetic_weights:
            resolved_weights.append(synthesize_layer_weights(plan_cfg, seed=int(seed) + l_idx))
        else:
            try:
                resolved_weights.append(load_layer_weights(l_idx, config=plan_cfg, weights_dir=weights_dir))
            except (FileNotFoundError, ValueError):
                resolved_weights.append(synthesize_layer_weights(plan_cfg, seed=int(seed) + l_idx))

    out_path: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir)
        if out_path.exists():
            if not overwrite:
                raise FileExistsError(f"Output directory already exists: {out_path}")
            shutil.rmtree(out_path)
        out_path.mkdir(parents=True, exist_ok=True)
        exporter: _DiskExporter | _MemoryExporter = _DiskExporter(
            out_path, program, write_slice_text=write_slice_text
        )
    else:
        exporter = _MemoryExporter(program)

    x_pad = _pad2d(x_in, (plan.hidden_size_padded, seq))
    layer_results: list[dict[str, Any]] = []
    for l_idx in range(plan.num_hidden_layers):
        res = _execute_layer(
            layer_idx=l_idx,
            x_pad=x_pad,
            lw=resolved_weights[l_idx],
            cos=cos_seq,
            sin=sin_seq,
            mask_value=mask_value,
            plan=plan,
            ffn_tiles=ffn_tiles,
            ar=ar,
            out=exporter,
        )
        layer_results.append(res)
        x_pad = res["final"]

    last = layer_results[-1]
    assert (
        isinstance(exporter, _MemoryExporter) and exporter.index == len(program["operators"])
    ) or (
        isinstance(exporter, _DiskExporter) and len(exporter.ops) == len(program["operators"])
    ), "Golden emission count did not match program operator count"

    manifest: dict[str, Any] | None = None
    if isinstance(exporter, _DiskExporter) and out_path is not None:
        prog_text = json.dumps(program, ensure_ascii=False, indent=2) + "\n"
        (out_path / "program.json").write_text(prog_text, encoding="utf-8")
        np.save(out_path / "input_hidden.npy", x_in, allow_pickle=False)
        np.save(out_path / "final_hidden_padded.npy", last["final"], allow_pickle=False)
        np.save(out_path / "final_hidden_real.npy", last["final"][:plan.hidden_size], allow_pickle=False)
        for l_idx, l_res in enumerate(layer_results):
            np.savez(
                out_path / f"kv_cache_layer{l_idx}.npz",
                k=l_res["canonical_k"].T.reshape(seq, plan.num_key_value_heads, plan.head_dim_padded),
                v=l_res["canonical_v"].T.reshape(seq, plan.num_key_value_heads, plan.head_dim_padded),
            )
        manifest = {
            "schema": "prefill.generic.logical-golden.v1",
            "status": "complete",
            "backend": backend,
            "RTL_executed": False,
            "valid_length": valid_len,
            "dimensions": dict(params),
            "layout_plan": plan.to_manifest_dict(),
            "ffn_tiles": ffn_tiles,
            "operator_count": len(exporter.ops),
            "operators": exporter.ops,
            "file_count": len(exporter.files),
            "bytes": sum(v["bytes"] for v in exporter.files.values()),
            "files": exporter.files,
        }
        (out_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "program": program,
        "layout_plan": plan,
        "ffn_tiles": ffn_tiles,
        "layers": layer_results,
        "final": last["final"],
        "final_real": last["final"][:plan.hidden_size],
        "residual": last["residual"],
        "canonical_k": last["canonical_k"],
        "canonical_v": last["canonical_v"],
        "context": last["context"],
        "probability": last["probability"],
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--program", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--rope", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--valid-length", type=int, default=None)
    parser.add_argument("--kv-mode", choices=("replicate", "k_local", "auto"), default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--ffn-align", type=int, default=896)
    parser.add_argument("--ffn-max-tile", type=int, default=None)
    parser.add_argument("--pow2-hidden-slice", action="store_true")
    parser.add_argument("--backend", choices=("v9", "numpy"), default="v9")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-slice-text", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seq_len is not None:
        config["sequence_length"] = args.seq_len
    if args.num_layers is not None:
        config["num_hidden_layers"] = args.num_layers
    if args.rope is not None:
        config["rope_table_dir"] = str(args.rope)
        config["rope_mode"] = "table"

    program = (
        json.loads(args.program.read_text(encoding="utf-8"))
        if args.program is not None
        else None
    )
    hidden_in = np.load(args.input, allow_pickle=False) if args.input is not None else None

    result = run_prefill_golden(
        config,
        program=program,
        hidden_input=hidden_in,
        valid_length=args.valid_length,
        backend=args.backend,
        threads=args.threads,
        kv_mode=args.kv_mode,
        ffn_align=args.ffn_align,
        ffn_max_tile=args.ffn_max_tile,
        pow2_hidden_slice=args.pow2_hidden_slice,
        output_dir=args.output,
        write_slice_text=not args.no_slice_text,
        overwrite=args.overwrite,
        weights_dir=args.weights,
        synthetic_weights=args.synthetic_weights,
        seed=args.seed,
    )
    summary = {
        "status": "complete",
        "backend": args.backend,
        "operator_count": len(result["program"]["operators"]),
        "kv_mode": result["layout_plan"].kv_mode,
        "ffn_tiles": result["ffn_tiles"],
        "output": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
