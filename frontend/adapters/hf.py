"""Pure-Python HuggingFace ``.safetensors`` weight exporter for NDP pipelines.

Parses single-file or sharded ``.safetensors`` checkpoints using only the
Python standard library + NumPy, validates FP16 dynamic range on weight matrices,
applies Gemma/Gemma-2 ``+1.0`` RMSNorm weight offset when applicable, and emits
llama.cpp F-order ``blk.<L>.<name>_shape<dims>_dtype_<f16|f32>.bin`` binaries
plus a companion ``config_ndp.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import sys
from typing import Any, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.layout_plan import DEFAULT_FFN_ALIGN, derive_layout_plan  # noqa: E402


_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F16": (np.dtype("<f2"), 2),
    "F32": (np.dtype("<f4"), 4),
    "BF16": (np.dtype("<u2"), 2),
}


def bf16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw ``uint16`` BF16 payload to IEEE float32."""
    u16 = np.asarray(raw_u16, dtype=np.dtype("<u2"))
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def to_fp16_checked(
    arr: np.ndarray,
    tensor_name: str,
    *,
    allow_clamp: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cast array to ``<f2`` while checking finite values and FP16 range."""
    f32 = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise OverflowError(f"Tensor {tensor_name} contains NaN or Inf values")

    max_abs = float(np.max(np.abs(f32))) if f32.size > 0 else 0.0
    overflow_mask = np.abs(f32) > 65504.0
    overflow_count = int(overflow_mask.sum())
    clamped = False
    if overflow_count > 0:
        if not allow_clamp:
            raise OverflowError(
                f"Tensor {tensor_name} has {overflow_count} values exceeding FP16 max 65504.0 "
                f"(max_abs={max_abs}); pass --allow-clamp to clamp"
            )
        f32 = np.clip(f32, -65504.0, 65504.0)
        clamped = True

    return f32.astype("<f2"), {
        "max_abs": max_abs,
        "overflow_count": overflow_count,
        "clamped": clamped,
    }


def _to_fp32_checked(arr: np.ndarray, tensor_name: str) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise OverflowError(f"Tensor {tensor_name} contains NaN or Inf values")
    return f32.astype("<f4")


class SafetensorsReader:
    """Streaming pure-Python reader for single or sharded ``.safetensors`` files."""

    def __init__(self, source: str | Path) -> None:
        src = Path(source)
        self._shards: list[Path] = []
        self._index: dict[str, tuple[Path, int, str, tuple[int, ...], tuple[int, int]]] = {}

        if src.is_file():
            self.model_dir = src.parent.resolve()
            self._shards = [src.resolve()]
        elif src.is_dir():
            self.model_dir = src.resolve()
            single = self.model_dir / "model.safetensors"
            sharded_idx = self.model_dir / "model.safetensors.index.json"
            if single.is_file():
                self._shards = [single.resolve()]
            elif sharded_idx.is_file():
                idx_obj = json.loads(sharded_idx.read_text(encoding="utf-8"))
                weight_map = idx_obj.get("weight_map")
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError(f"Invalid empty weight_map in {sharded_idx}")
                seen: dict[str, Path] = {}
                for shard_rel in weight_map.values():
                    if shard_rel not in seen:
                        shard_path = (self.model_dir / shard_rel).resolve()
                        if not shard_path.is_relative_to(self.model_dir) or not shard_path.is_file():
                            raise FileNotFoundError(
                                f"Invalid or missing shard {shard_rel!r} referenced by {sharded_idx}"
                            )
                        seen[shard_rel] = shard_path
                self._shards = list(seen.values())
            else:
                candidates = sorted(self.model_dir.glob("*.safetensors"))
                if len(candidates) == 1:
                    self._shards = [candidates[0].resolve()]
                else:
                    raise FileNotFoundError(
                        f"Neither model.safetensors nor model.safetensors.index.json found in {self.model_dir}"
                    )
        else:
            raise FileNotFoundError(f"Model source not found: {source}")

        for shard_path in self._shards:
            self._parse_shard_header(shard_path)

    def _parse_shard_header(self, shard_path: Path) -> None:
        file_size = shard_path.stat().st_size
        if file_size < 8:
            raise ValueError(f"Truncated safetensors file: {shard_path}")
        with shard_path.open("rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            if header_len <= 0 or 8 + header_len > file_size:
                raise ValueError(
                    f"Corrupt safetensors header_len={header_len} for {shard_path} (size={file_size})"
                )
            header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype_str = str(meta["dtype"])
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if start < 0 or end < start or data_base + end > file_size:
                raise ValueError(
                    f"Out-of-bounds offsets ({start}, {end}) for tensor {key!r} in {shard_path}"
                )
            self._index[key] = (shard_path, data_base, dtype_str, shape, (start, end))

    def has_tensor(self, name: str) -> bool:
        return name in self._index

    def read_tensor(self, name: str) -> np.ndarray:
        """Read tensor *name* as float16 or float32 NumPy array in original C-order."""
        if name not in self._index:
            raise KeyError(f"Tensor {name!r} not found in checkpoint")
        shard_path, data_base, dtype_str, shape, (start, end) = self._index[name]
        if dtype_str not in _SAFETENSORS_DTYPES:
            raise ValueError(
                f"Unsupported safetensors dtype {dtype_str!r} for {name!r}; "
                f"supported: {sorted(_SAFETENSORS_DTYPES)}"
            )
        np_dtype, elem_bytes = _SAFETENSORS_DTYPES[dtype_str]
        expected_bytes = math.prod(shape) * elem_bytes
        if (end - start) != expected_bytes:
            raise ValueError(
                f"Byte count mismatch for {name!r}: {end - start} != expected {expected_bytes} for shape {shape}"
            )
        with shard_path.open("rb") as f:
            f.seek(data_base + start)
            payload = f.read(expected_bytes)
        if len(payload) != expected_bytes:
            raise EOFError(f"Short read for tensor {name!r} from {shard_path}")
        arr = np.frombuffer(payload, dtype=np_dtype).reshape(shape)
        if dtype_str == "BF16":
            return bf16_to_fp32(arr)
        return arr.copy()


def parse_layer_spec(spec: str, num_layers_in_ckpt: int) -> list[int]:
    """Parse layer selection string (``'0'``, ``'0-1'``, ``'0,2'``, or ``'all'``)."""
    text = spec.strip().lower()
    if text == "all":
        return list(range(num_layers_in_ckpt))
    indices: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            a_str, b_str = token.split("-", 1)
            start, end = int(a_str), int(b_str)
            if start > end:
                raise ValueError(f"Invalid layer range {token!r}")
            for idx in range(start, end + 1):
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
        else:
            idx = int(token)
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    if not indices:
        raise ValueError(f"Empty layer selection from {spec!r}")
    for idx in indices:
        if not 0 <= idx < num_layers_in_ckpt:
            raise ValueError(f"Layer index {idx} out of range [0, {num_layers_in_ckpt})")
    return indices


def has_safetensors_weights(model_dir: str | Path) -> bool:
    """Return True if *model_dir* contains one or more ``.safetensors`` weight shards."""
    path = Path(model_dir)
    if path.is_file():
        return path.suffix == ".safetensors"
    if not path.is_dir():
        return False
    return (path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file() or bool(
        list(path.glob("*.safetensors"))
    )


def parse_hf_config_to_ndp(
    model_dir_or_cfg: str | Path | Mapping[str, Any],
    *,
    sequence_length: int = 32,
    decode_attention_length: int | None = None,
    kv_mode: str = "k_local",
    ffn_align: int = 896,
    num_hidden_layers: int | None = None,
    has_qkv_bias: bool | None = None,
    has_o_bias: bool | None = None,
    weights_dir: str | None = None,
    apply_gemma_norm_offset: bool = True,
) -> dict[str, Any]:
    """Parse a HuggingFace ``config.json`` (or directory containing it) into an NDP ``config.json`` dict."""
    if isinstance(model_dir_or_cfg, Mapping):
        hf_cfg = dict(model_dir_or_cfg)
        cfg_dir: Path | None = None
    else:
        path = Path(model_dir_or_cfg)
        cfg_file = path if path.is_file() else (path / "config.json")
        if not cfg_file.is_file():
            raise FileNotFoundError(f"HuggingFace config.json not found at {cfg_file}")
        hf_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg_dir = cfg_file.parent

    seq_val = int(sequence_length)
    dec_attn_len = seq_val if decode_attention_length is None else int(decode_attention_length)

    hidden_size = int(hf_cfg["hidden_size"])
    intermediate_size = int(hf_cfg["intermediate_size"])
    num_attention_heads = int(hf_cfg["num_attention_heads"])
    num_key_value_heads = int(hf_cfg.get("num_key_value_heads", num_attention_heads))
    head_dim = int(hf_cfg.get("head_dim", hidden_size // num_attention_heads))
    total_layers = int(hf_cfg.get("num_hidden_layers", 1))
    effective_layers = total_layers if num_hidden_layers is None else int(num_hidden_layers)
    if effective_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {effective_layers}")

    rms_norm_eps = float(hf_cfg.get("rms_norm_eps", 1.0e-6))
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    rope_scaling = hf_cfg.get("rope_scaling")
    model_type = str(hf_cfg.get("model_type", "")).lower()
    use_gemma_offset = apply_gemma_norm_offset and (model_type in ("gemma", "gemma2"))

    # Infer QKV / O bias flags from SafeTensors keys when available, otherwise from HF config defaults.
    if has_qkv_bias is None or has_o_bias is None:
        inferred_qkv: bool | None = None
        inferred_o: bool | None = None
        if cfg_dir is not None and has_safetensors_weights(cfg_dir):
            reader = SafetensorsReader(cfg_dir)
            inferred_qkv = any(
                reader.has_tensor(f"model.layers.0.self_attn.{proj}.bias")
                for proj in ("q_proj", "k_proj", "v_proj")
            )
            inferred_o = reader.has_tensor("model.layers.0.self_attn.o_proj.bias")
        if inferred_qkv is None:
            default_attn_bias = True if model_type.startswith("qwen") else False
            inferred_qkv = bool(hf_cfg.get("qkv_bias", hf_cfg.get("attention_bias", default_attn_bias)))
        if inferred_o is None:
            default_o_bias = False if model_type.startswith("qwen") else bool(hf_cfg.get("attention_bias", False))
            inferred_o = bool(hf_cfg.get("o_proj_bias", default_o_bias))
        if has_qkv_bias is None:
            has_qkv_bias = inferred_qkv
        if has_o_bias is None:
            has_o_bias = inferred_o

    raw_ndp_cfg = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "num_hidden_layers": effective_layers,
        "sequence_length": seq_val,
        "decode_attention_length": dec_attn_len,
        "kv_cache_initial_length": dec_attn_len,
        "decode_steps": 1,
        "kv_mode": kv_mode,
        "ffn_align": int(ffn_align),
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
    }
    plan = derive_layout_plan(raw_ndp_cfg, ffn_align=int(ffn_align), kv_mode=kv_mode)
    use_dynamic_rope = (
        rope_scaling is not None
        or abs(rope_theta - 10000.0) > 1.0e-6
        or plan.head_dim_padded != 128
    )

    config_ndp: dict[str, Any] = {
        "model_type": model_type or "unknown",
        "hidden_size": plan.hidden_size,
        "hidden_size_padded": plan.hidden_size_padded,
        "intermediate_size": plan.intermediate_size,
        "intermediate_size_padded": plan.intermediate_size_padded,
        "num_attention_heads": plan.num_attention_heads,
        "num_attention_heads_padded": plan.num_attention_heads_padded,
        "num_key_value_heads": plan.num_key_value_heads,
        "head_dim": plan.head_dim,
        "head_dim_padded": plan.head_dim_padded,
        "num_hidden_layers": plan.num_hidden_layers,
        "sequence_length": seq_val,
        "kv_cache_initial_length": dec_attn_len,
        "decode_steps": 1,
        "decode_attention_length": dec_attn_len,
        "slice_per_head": plan.slice_per_head,
        "used_slices": plan.used_slices,
        "kv_padding_a": plan.kv_padding_a,
        "kv_padding_b": plan.kv_padding_b,
        "attention_passes": plan.attention_passes,
        "heads_per_pass": plan.heads_per_pass,
        "kv_mode": plan.kv_mode,
        "ffn_align": int(ffn_align),
        "has_qkv_bias": bool(has_qkv_bias),
        "has_o_bias": bool(has_o_bias),
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "rope_mode": "dynamic" if use_dynamic_rope else "table",
        "gemma_norm_offset": use_gemma_offset,
    }
    if rope_scaling is not None:
        config_ndp["rope_scaling"] = rope_scaling
    if weights_dir is not None:
        config_ndp["weights_dir"] = weights_dir
    return config_ndp


def _save_f_order(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asfortranarray(arr).tobytes(order="F"))


def export_hf_checkpoint(
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    layers: str = "0",
    seq_len: int = 32,
    decode_attention_length: int = 32,
    kv_mode: str = "auto",
    ffn_align: int = DEFAULT_FFN_ALIGN,
    allow_clamp: bool = False,
    apply_gemma_norm_offset: bool = True,
    keep_layer_index: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export HuggingFace ``.safetensors`` layer weights and ``config_ndp.json``."""
    model_path = Path(model_dir)
    out_root = Path(output_dir)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_root}")
        shutil.rmtree(out_root)
    weights_dir = out_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"HuggingFace config.json not found in {model_path}")
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    hidden_size = int(hf_cfg["hidden_size"])
    intermediate_size = int(hf_cfg["intermediate_size"])
    num_attention_heads = int(hf_cfg["num_attention_heads"])
    num_key_value_heads = int(hf_cfg.get("num_key_value_heads", num_attention_heads))
    head_dim = int(hf_cfg.get("head_dim", hidden_size // num_attention_heads))
    total_layers = int(hf_cfg.get("num_hidden_layers", 1))
    rms_norm_eps = float(hf_cfg.get("rms_norm_eps", 1.0e-6))
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    rope_scaling = hf_cfg.get("rope_scaling")
    model_type = str(hf_cfg.get("model_type", "")).lower()
    use_gemma_offset = apply_gemma_norm_offset and (model_type in ("gemma", "gemma2"))

    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim

    reader = SafetensorsReader(model_path)
    selected_layers = parse_layer_spec(layers, total_layers)

    has_qkv_bias: bool | None = None
    fp16_stats: dict[str, dict[str, Any]] = {}
    exported_files: list[str] = []

    for out_pos, src_layer in enumerate(selected_layers):
        dst_layer = src_layer if keep_layer_index else out_pos
        pfx = f"model.layers.{src_layer}"

        bias_keys = [
            f"{pfx}.self_attn.q_proj.bias",
            f"{pfx}.self_attn.k_proj.bias",
            f"{pfx}.self_attn.v_proj.bias",
        ]
        bias_present = [reader.has_tensor(k) for k in bias_keys]
        if any(bias_present) and not all(bias_present):
            raise ValueError(f"Partial Q/K/V bias presence in layer {src_layer}: {dict(zip(bias_keys, bias_present))}")
        layer_has_bias = all(bias_present)
        if has_qkv_bias is None:
            has_qkv_bias = layer_has_bias
        elif has_qkv_bias != layer_has_bias:
            raise ValueError(f"Inconsistent Q/K/V bias presence across selected layers at layer {src_layer}")

        o_bias_key = f"{pfx}.self_attn.o_proj.bias"
        if reader.has_tensor(o_bias_key):
            o_bias_arr = _to_fp32_checked(reader.read_tensor(o_bias_key), o_bias_key)
            if np.count_nonzero(o_bias_arr) != 0:
                raise NotImplementedError(f"Non-zero {o_bias_key} is not supported by current NDP operators")

        linear_specs = [
            (f"{pfx}.self_attn.q_proj.weight", "attn_q.weight", (q_dim, hidden_size), (hidden_size, q_dim)),
            (f"{pfx}.self_attn.k_proj.weight", "attn_k.weight", (kv_dim, hidden_size), (hidden_size, kv_dim)),
            (f"{pfx}.self_attn.v_proj.weight", "attn_v.weight", (kv_dim, hidden_size), (hidden_size, kv_dim)),
            (f"{pfx}.self_attn.o_proj.weight", "attn_output.weight", (hidden_size, q_dim), (q_dim, hidden_size)),
            (f"{pfx}.mlp.gate_proj.weight", "ffn_gate.weight", (intermediate_size, hidden_size), (hidden_size, intermediate_size)),
            (f"{pfx}.mlp.up_proj.weight", "ffn_up.weight", (intermediate_size, hidden_size), (hidden_size, intermediate_size)),
            (f"{pfx}.mlp.down_proj.weight", "ffn_down.weight", (hidden_size, intermediate_size), (intermediate_size, hidden_size)),
        ]
        for hf_key, ndp_name, hf_shape, ndp_shape in linear_specs:
            raw = reader.read_tensor(hf_key)
            if raw.shape != hf_shape:
                raise ValueError(f"Shape mismatch for {hf_key}: {raw.shape} != expected {hf_shape}")
            transposed = raw.T
            assert transposed.shape == ndp_shape
            fp16_arr, stats = to_fp16_checked(transposed, hf_key, allow_clamp=allow_clamp)
            fp16_stats[hf_key] = stats
            fname = f"blk.{dst_layer}.{ndp_name}_shape{ndp_shape[0]}x{ndp_shape[1]}x1x1_dtype_f16.bin"
            _save_f_order(weights_dir / fname, fp16_arr)
            exported_files.append(fname)

        if layer_has_bias:
            bias_specs = [
                (f"{pfx}.self_attn.q_proj.bias", "attn_q.bias", q_dim),
                (f"{pfx}.self_attn.k_proj.bias", "attn_k.bias", kv_dim),
                (f"{pfx}.self_attn.v_proj.bias", "attn_v.bias", kv_dim),
            ]
            for hf_key, ndp_name, dim in bias_specs:
                b_arr = _to_fp32_checked(reader.read_tensor(hf_key), hf_key)
                if b_arr.shape != (dim,):
                    raise ValueError(f"Shape mismatch for {hf_key}: {b_arr.shape} != ({dim},)")
                fname = f"blk.{dst_layer}.{ndp_name}_shape{dim}x1x1x1_dtype_f32.bin"
                _save_f_order(weights_dir / fname, b_arr)
                exported_files.append(fname)

        norm_specs = [
            (f"{pfx}.input_layernorm.weight", "attn_norm.weight"),
            (f"{pfx}.post_attention_layernorm.weight", "ffn_norm.weight"),
        ]
        for hf_key, ndp_name in norm_specs:
            n_arr = _to_fp32_checked(reader.read_tensor(hf_key), hf_key)
            if n_arr.shape != (hidden_size,):
                raise ValueError(f"Shape mismatch for {hf_key}: {n_arr.shape} != ({hidden_size},)")
            if use_gemma_offset:
                n_arr = (n_arr + np.float32(1.0)).astype("<f4")
            fname = f"blk.{dst_layer}.{ndp_name}_shape{hidden_size}x1x1x1_dtype_f32.bin"
            _save_f_order(weights_dir / fname, n_arr)
            exported_files.append(fname)

    assert has_qkv_bias is not None
    raw_ndp_cfg: dict[str, Any] = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "num_hidden_layers": len(selected_layers),
        "sequence_length": int(seq_len),
        "decode_attention_length": int(decode_attention_length),
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "rope_mode": "dynamic",
        "has_qkv_bias": has_qkv_bias,
        "has_o_bias": False,
        "ffn_align": int(ffn_align),
        "weights_dir": str(weights_dir.resolve()),
    }
    if rope_scaling is not None:
        raw_ndp_cfg["rope_scaling"] = rope_scaling

    plan = derive_layout_plan(raw_ndp_cfg, ffn_align=ffn_align, kv_mode=kv_mode)
    config_ndp: dict[str, Any] = {
        "hidden_size": plan.hidden_size,
        "hidden_size_padded": plan.hidden_size_padded,
        "intermediate_size": plan.intermediate_size,
        "intermediate_size_padded": plan.intermediate_size_padded,
        "num_attention_heads": plan.num_attention_heads,
        "num_attention_heads_padded": plan.num_attention_heads_padded,
        "num_key_value_heads": plan.num_key_value_heads,
        "head_dim": plan.head_dim,
        "head_dim_padded": plan.head_dim_padded,
        "num_hidden_layers": plan.num_hidden_layers,
        "sequence_length": int(seq_len),
        "kv_cache_initial_length": int(seq_len),
        "decode_steps": 1,
        "decode_attention_length": plan.decode_attention_length,
        "slice_per_head": plan.slice_per_head,
        "used_slices": plan.used_slices,
        "kv_padding_a": plan.kv_padding_a,
        "kv_padding_b": plan.kv_padding_b,
        "attention_passes": plan.attention_passes,
        "heads_per_pass": plan.heads_per_pass,
        "kv_mode": plan.kv_mode,
        "ffn_align": plan.ffn_align,
        "has_qkv_bias": plan.has_qkv_bias,
        "has_o_bias": plan.has_o_bias,
        "rms_norm_eps": plan.rms_norm_eps,
        "rope_theta": plan.rope_theta,
        "rope_mode": plan.rope_mode,
        "weights_dir": str(weights_dir.resolve()),
    }
    if rope_scaling is not None:
        config_ndp["rope_scaling"] = rope_scaling

    (out_root / "config_ndp.json").write_text(
        json.dumps(config_ndp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    export_manifest = {
        "schema": "ndp.hf-export.v1",
        "model_dir": str(model_path.resolve()),
        "model_type": model_type or "unknown",
        "source_layer_indices": selected_layers,
        "keep_layer_index": keep_layer_index,
        "gemma_norm_offset_applied": use_gemma_offset,
        "has_qkv_bias": has_qkv_bias,
        "allow_clamp": allow_clamp,
        "weights_dir": str(weights_dir.resolve()),
        "exported_file_count": len(exported_files),
        "exported_files": exported_files,
        "fp16_range_stats": fp16_stats,
        "layout_plan": plan.to_manifest_dict(),
    }
    (out_root / "export_manifest.json").write_text(
        json.dumps(export_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "config_ndp": config_ndp,
        "export_manifest": export_manifest,
        "weights_dir": weights_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layers", type=str, default="0")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--decode-attention-length", type=int, default=32)
    parser.add_argument("--kv-mode", choices=("replicate", "k_local", "auto"), default="auto")
    parser.add_argument("--ffn-align", type=int, default=DEFAULT_FFN_ALIGN)
    parser.add_argument("--allow-clamp", action="store_true")
    parser.add_argument("--no-gemma-norm-offset", action="store_true")
    parser.add_argument("--keep-layer-index", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    res = export_hf_checkpoint(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        layers=args.layers,
        seq_len=args.seq_len,
        decode_attention_length=args.decode_attention_length,
        kv_mode=args.kv_mode,
        ffn_align=args.ffn_align,
        allow_clamp=args.allow_clamp,
        apply_gemma_norm_offset=not args.no_gemma_norm_offset,
        keep_layer_index=args.keep_layer_index,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "exported_files": res["export_manifest"]["exported_file_count"],
                "kv_mode": res["config_ndp"]["kv_mode"],
                "has_qkv_bias": res["config_ndp"]["has_qkv_bias"],
                "weights_dir": str(res["weights_dir"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
