"""Pure-NumPy Prefill tensor packer and package installer.

Reads logical F-order golden tensors and ``manifest.json`` produced by
``generate_prefill_golden.py`` and emits linearized 128-bit slice payloads
(with bank-interleave splits and per-group ``k_local`` KV layouts) without
depending on external ``special_gemm`` packages or ``matrix_D_zero_tail``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.data_gen.relayout.relayout_gemm import (  # noqa: E402
    BASE_HW_PARAMS,
    KV_HW_PARAMS,
    apply_parametric_relayout,
    reorder_in0_slice_by_ring,
)
from frontend.data_gen.relayout.sv_v_layout import (  # noqa: E402
    V_NATIVE_LAYOUT,
    V_NATIVE_REMAP,
    native_v_d,
)
from frontend.program_gen.prefill import PHYSICAL  # noqa: E402


_RING_WEIGHT_STAGES = frozenset({
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
})
_BROADCAST_STAGES = frozenset({
    "attn_rmsnorm_summac",
    "kv_rmsnorm_summac",
    "ffn_rmsnorm_summac",
    "qkt_remote_sum",
})
_RING_D_DEFAULT_STAGES = frozenset({"q_proj", "k_proj", "out_proj", "ffn_down"})
_BLOCKED_OUTPUT_STAGES = frozenset({"ffn_gate", "ffn_up", "ffn_silu"})


def read_golden_tensor(root: Path, spec: Mapping[str, Any]) -> np.ndarray:
    """Load an F-order golden binary and verify its SHA-256 checksum."""
    raw = (root / spec["path"]).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != spec["sha256"]:
        raise ValueError(f"Checksum mismatch for {spec['path']}: {actual_sha} != {spec['sha256']}")
    return np.frombuffer(raw, dtype=np.dtype(spec["dtype"]).newbyteorder("<")).reshape(
        tuple(spec["shape"]), order="F"
    )


def pack_m8n(a: np.ndarray) -> np.ndarray:
    """Pack a 1D vector or 2D ``(N, M)`` matrix into M8_N linear order."""
    arr = np.asarray(a)
    if arr.ndim == 1:
        return arr.copy()
    if arr.ndim != 2:
        raise ValueError(f"pack_m8n expects 1D or 2D array, got shape {arr.shape}")
    n, m = arr.shape
    if m % 8 != 0:
        raise ValueError(f"pack_m8n requires M % 8 == 0, got {arr.shape}")
    return arr.reshape(n, m // 8, 8).transpose(1, 0, 2).reshape(-1)


def pack_ring_a(a: np.ndarray) -> np.ndarray:
    """Pack ``(K, L)`` activation into ring input ``L8_K2_L4_K`` order."""
    arr = np.asarray(a)
    k, seq = arr.shape
    return apply_parametric_relayout(
        arr,
        {"K": k, "L": seq},
        ("K", "L"),
        [("L", 8), ("K", 2), ("L", 4)],
    )


def pack_ring_d(a: np.ndarray, *, v_projection: bool = False) -> np.ndarray:
    """Pack ``(N, L)`` ring GEMM output using pure-NumPy parametric relayout."""
    arr = np.asarray(a)
    n, seq = arr.shape
    suffix = (
        [("N", 8), ("L", 4), ("L", 8), ("N", 4)]
        if v_projection
        else [("L", 8), ("N", 4), ("N", 8), ("L", 4)]
    )
    return apply_parametric_relayout(arr, {"N": n, "L": seq}, ("N", "L"), suffix)


def pack_v_d_native(a: np.ndarray) -> np.ndarray:
    """Pack V-bias ``(N, L)`` output into native local-SV contiguous 32-ch blocks."""
    arr = np.asarray(a)
    if arr.ndim != 2 or arr.shape[0] % 32 != 0:
        raise ValueError(f"native V output requires 2D (N%32==0, L), got {arr.shape}")
    if arr.shape[1] == 32:
        return native_v_d(arr)
    seq = arr.shape[1]
    if seq % 2 != 0:
        raise ValueError(f"native V output requires even sequence length, got {seq}")
    return np.concatenate(
        [
            arr[start:start + 32].reshape(4, 8, seq // 2, 2).transpose(2, 0, 3, 1).reshape(-1)
            for start in range(0, arr.shape[0], 32)
        ]
    )


def pack_v_d_legacy(a: np.ndarray) -> np.ndarray:
    """Pack V-bias ``(N, L)`` output in legacy v7 N8_M order."""
    arr = np.asarray(a)
    n, seq = arr.shape
    if n % 8 != 0:
        raise ValueError(f"legacy V output requires N % 8 == 0, got {arr.shape}")
    return arr.reshape(n // 8, 8, seq).transpose(0, 2, 1).reshape(-1)


def pack_blocked(a: np.ndarray, *, block_ch: int = 64) -> np.ndarray:
    """Pack FFN activations as independent ``block_ch``-channel M8_N blocks."""
    arr = np.asarray(a)
    if arr.shape[0] % block_ch != 0:
        raise ValueError(f"pack_blocked requires axis 0 divisible by {block_ch}, got {arr.shape}")
    return np.concatenate([pack_m8n(arr[i:i + block_ch]) for i in range(0, arr.shape[0], block_ch)])


def pack_weight_slice(w_2d: np.ndarray, logical: int, *, kv: bool = False) -> np.ndarray:
    """Pack one slice of a 2D ``(K, N)`` weight matrix for ring GEMM."""
    hw = KV_HW_PARAMS if kv else BASE_HW_PARAMS
    count = int(hw["num_slices"])
    order = list(hw["ring_order"])
    k, n = w_2d.shape
    if k % count != 0 or n % count != 0:
        raise ValueError(f"Weight {w_2d.shape} not divisible by slice count {count}")
    sk, sn = k // count, n // count
    local_idx = logical % count
    block = w_2d[:, local_idx * sn:(local_idx + 1) * sn]
    reordered = reorder_in0_slice_by_ring(block, local_idx, count, sk, order)
    return apply_parametric_relayout(
        reordered,
        {"K": k, "N": sn},
        ("K", "N"),
        [("N", 8), ("K", 2), ("N", 4)],
    )


def _pad128(data: np.ndarray) -> bytes:
    arr = np.asarray(data)
    raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    return raw + bytes((-len(raw)) % 16)


def emit_binary_and_text(
    bin_path: Path | None,
    txt_path: Path | None,
    data: np.ndarray,
    *,
    write_text: bool = True,
) -> int:
    """Write raw little-endian ``.bin`` and optional 128-bit word ``.txt``."""
    raw = _pad128(data)
    if bin_path is not None:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(raw)
    if write_text and txt_path is not None:
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        lines = "".join(
            f"{int.from_bytes(raw[i:i + 16], 'little'):0128b}\n"
            for i in range(0, len(raw), 16)
        )
        txt_path.write_text(lines, encoding="ascii", newline="\n")
    return len(raw)


def pack_external_operand(
    gold_meta: Mapping[str, Any],
    port: str,
    value: np.ndarray,
    sid: int,
) -> np.ndarray:
    """Relayout an external input tensor for physical slice *sid*."""
    logical = PHYSICAL.index(sid)
    group = logical // 4
    quarter = logical % 4
    stage = str(gold_meta["stage"])
    scope = str(gold_meta.get("group_scope", "shared_28"))

    if port in ("B", "B'") and stage in _RING_WEIGHT_STAGES:
        if scope == "per_group_kv":
            if value.ndim != 3:
                raise ValueError(f"Expected 3D per_group_kv weight at {gold_meta['id']}.{port}, got {value.shape}")
            return pack_weight_slice(value[group], quarter, kv=True)
        return pack_weight_slice(value, logical, kv=(stage in ("k_proj", "v_proj")))

    if port == "B" and stage in _BROADCAST_STAGES:
        return np.ones(16, np.float32)

    if stage == "attn_scale_mask" and port == "C":
        return pack_m8n(value)

    if scope == "per_group_kv":
        if value.ndim != 3:
            raise ValueError(f"Expected 3D per_group_kv tensor at {gold_meta['id']}.{port}, got {value.shape}")
        g_val = value[group]
        chunk = g_val.shape[0] // 4
        sub = g_val[quarter * chunk:(quarter + 1) * chunk]
        return sub.reshape(-1).copy() if g_val.shape[1] == 1 else pack_m8n(sub)

    count = 4 if scope == "replicated_kv" else 28
    which = quarter if count == 4 else logical
    if value.ndim == 1 or value.shape[1] == 1:
        vec = value.reshape(-1)
        chunk = vec.size // count
        return vec[which * chunk:(which + 1) * chunk].copy()

    chunk = value.shape[0] // count
    return pack_m8n(value[which * chunk:(which + 1) * chunk])


def pack_output_slice(
    gold_meta: Mapping[str, Any],
    op_spec: Mapping[str, Any],
    slice_arr: np.ndarray,
) -> np.ndarray:
    """Pack one slice output into hardware memory order driven by operator stage."""
    stage = str(gold_meta["stage"])
    if stage in _BLOCKED_OUTPUT_STAGES:
        block_ch = 64 if slice_arr.shape[0] % 64 == 0 else 32
        return pack_blocked(slice_arr, block_ch=block_ch)
    if slice_arr.dtype == np.float32:
        return pack_m8n(slice_arr)
    if stage in _RING_D_DEFAULT_STAGES:
        return pack_ring_d(slice_arr, v_projection=False)
    if stage == "v_proj":
        return pack_ring_d(slice_arr, v_projection=True)
    if stage == "v_bias":
        native_v = op_spec["output"].get("remapping") == V_NATIVE_REMAP
        return pack_v_d_native(slice_arr) if native_v else pack_v_d_legacy(slice_arr)
    return pack_ring_a(slice_arr)


def install_prefill_package(
    *,
    golden_dir: str | Path,
    output_dir: str | Path,
    program_path: str | Path | None = None,
    compiled_dir: str | Path | None = None,
    remote_root: str | None = None,
    write_text: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Pack golden inputs & slice outputs into a standalone or compiled Prefill package."""
    golden_root = Path(golden_dir)
    out_root = Path(output_dir)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_root}")
        shutil.rmtree(out_root)

    compiled_root = Path(compiled_dir) if compiled_dir is not None else None
    if compiled_root is not None:
        shutil.copytree(compiled_root, out_root)
    else:
        out_root.mkdir(parents=True, exist_ok=True)

    prog_file = Path(program_path) if program_path is not None else (golden_root / "program.json")
    program = json.loads(prog_file.read_text(encoding="utf-8"))
    manifest = json.loads((golden_root / "manifest.json").read_text(encoding="utf-8"))

    if len(program["operators"]) != len(manifest["operators"]):
        raise ValueError(
            f"Operator count mismatch: program={len(program['operators'])} vs golden={len(manifest['operators'])}"
        )

    sca: dict[str, Any] | None = None
    sca_d: dict[str, Any] | None = None
    if compiled_root is not None:
        sca_path = out_root / "sca_cfg.json"
        sca_d_path = out_root / "sca_cfg_D.json"
        if sca_path.is_file():
            sca = json.loads(sca_path.read_text(encoding="utf-8"))
        if sca_d_path.is_file():
            sca_d = json.loads(sca_d_path.read_text(encoding="utf-8"))

    input_entries = 0
    output_entries = 0
    initialized_bytes = 0
    v_layout = V_NATIVE_LAYOUT

    for index, op in enumerate(program["operators"]):
        gold = manifest["operators"][index]
        if gold.get("stage") == "v_bias":
            v_layout = (
                V_NATIVE_LAYOUT
                if op["output"].get("remapping") == V_NATIVE_REMAP
                else "legacy_v7_N8_M"
            )

        # Pack external inputs only (skip B' alias and internal OPERATOR sources).
        for port, desc in op["inputs"].items():
            src = desc.get("source")
            if port == "B'" or not isinstance(src, dict) or src.get("type") != "external":
                continue
            value = read_golden_tensor(golden_root, gold["inputs"][port])
            ilv = int(desc.get("bank_interleave", 1))
            for sid in range(28):
                packed = pack_external_operand(gold, port, value, sid)
                padded_bytes = np.frombuffer(_pad128(packed), dtype=np.uint8).reshape(-1, 16)
                folder = out_root / f"install/op{index}/slice{sid:02d}"
                emit_binary_and_text(
                    folder / f"matrix_{port}_linearized_128bit.bin",
                    folder / f"matrix_{port}_linearized_128bit.txt",
                    packed,
                    write_text=write_text,
                )
                for bank in range(ilv):
                    suffix = "" if ilv == 1 else f"_{bank}"
                    if ilv == 1:
                        bank_bytes = padded_bytes.reshape(-1)
                    else:
                        bank_bytes = padded_bytes[bank::ilv].copy().reshape(-1)
                        emit_binary_and_text(
                            folder / f"matrix_{port}_linearized_128bit{suffix}.bin",
                            folder / f"matrix_{port}_linearized_128bit{suffix}.txt",
                            bank_bytes,
                            write_text=write_text,
                        )
                    key = f"op{index}_matrix{port}_slice{sid}{suffix}"
                    if sca is not None and key not in sca:
                        raise KeyError(f"Expected input entry {key} in compiled sca_cfg.json")
                    initialized_bytes += int(bank_bytes.size)
                    input_entries += 1

        # Pack golden D references for each physical slice.
        ilv_out = int(op["output"].get("bank_interleave", 1))
        for item in gold["slice_outputs"]:
            sid = int(item["slice"])
            arr = read_golden_tensor(golden_root, item)
            packed = pack_output_slice(gold, op, arr)
            padded_bytes = np.frombuffer(_pad128(packed), dtype=np.uint8).reshape(-1, 16)
            folder = out_root / f"install/op{index}/slice{sid:02d}"
            emit_binary_and_text(
                folder / "matrix_D_linearized_128bit.bin",
                folder / "matrix_D_linearized_128bit.txt",
                packed,
                write_text=write_text,
            )
            for bank in range(ilv_out):
                suffix = "" if ilv_out == 1 else f"_{bank}"
                if ilv_out == 1:
                    bank_bytes = padded_bytes.reshape(-1)
                else:
                    bank_bytes = padded_bytes[bank::ilv_out].copy().reshape(-1)
                    emit_binary_and_text(
                        folder / f"matrix_D_linearized_128bit{suffix}.bin",
                        folder / f"matrix_D_linearized_128bit{suffix}.txt",
                        bank_bytes,
                        write_text=write_text,
                    )
                key = f"op{index}_matrixD_slice{sid}{suffix}"
                if sca_d is not None:
                    if key not in sca_d:
                        raise KeyError(f"Expected output entry {key} in compiled sca_cfg_D.json")
                    expected_len = int(sca_d[key]["length"]) * 16
                    if bank_bytes.size != expected_len:
                        raise ValueError(
                            f"Length mismatch at {key}: packed {bank_bytes.size}B != compiled {expected_len}B"
                        )
                    sca_d[key]["path"] = (
                        f"output/attempt01/op{index}/slice{sid:02d}/matrix_D_linearized_128bit{suffix}.txt"
                    )
                output_entries += 1

    if sca is not None:
        (out_root / "sca_cfg.local.json").write_text(
            json.dumps(sca, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if remote_root:
            prefix = remote_root.rstrip("/")
            for entry in sca.values():
                if isinstance(entry, dict) and "path" in entry and not str(entry["path"]).startswith("/"):
                    entry["path"] = f"{prefix}/{entry['path']}"
        (out_root / "sca_cfg.json").write_text(
            json.dumps(sca, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if sca_d is not None:
        (out_root / "sca_cfg_D.local.json").write_text(
            json.dumps(sca_d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if remote_root:
            prefix = remote_root.rstrip("/")
            for entry in sca_d.values():
                if isinstance(entry, dict) and "path" in entry and not str(entry["path"]).startswith("/"):
                    entry["path"] = f"{prefix}/{entry['path']}"
        (out_root / "sca_cfg_D.json").write_text(
            json.dumps(sca_d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    meta = {
        "schema": "prefill.generic.install-manifest.v1",
        "status": "complete",
        "RTL_executed": False,
        "mode": "compiled_binding" if compiled_root is not None else "standalone_install",
        "physical_V_layout": v_layout,
        "kv_mode": program.get("generation_notes", {}).get("kv_mode"),
        "operator_count": len(program["operators"]),
        "input_load_entries": input_entries,
        "output_read_entries": output_entries,
        "initialized_matrix_bytes": initialized_bytes,
        "qkt_zero_tail_initialization": False,
        "qkt_zero_padding": "hardware_padding_enable",
        "golden_manifest_sha256": hashlib.sha256(
            (golden_root / "manifest.json").read_bytes()
        ).hexdigest(),
    }
    (out_root / "install_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--program", type=Path, default=None)
    parser.add_argument("--compiled", type=Path, default=None)
    parser.add_argument("--remote-root", type=str, default=None)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    meta = install_prefill_package(
        golden_dir=args.golden,
        output_dir=args.output,
        program_path=args.program,
        compiled_dir=args.compiled,
        remote_root=args.remote_root,
        write_text=not args.no_text,
        overwrite=args.overwrite,
    )
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
