"""Load real model weights and pre-generated KV cache for decode golden.

Weights are read from ``model_weights_32/`` (already trimmed to the small-model
dimensions).  The KV cache is generated once by running a mini-prefill pass
and persisted to ``kv_cache/`` so that subsequent decode runs reuse it.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Mapping, NamedTuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.paths import DATA_DIR, KV_CACHE_DIR as _DEFAULT_KV_CACHE_DIR, ROPE_DIR as _DEFAULT_ROPE_DIR, WEIGHTS_DIR as _DEFAULT_WEIGHTS_ROOT  # noqa: E402

BASE_DIR = REPO_ROOT
WEIGHTS_DIR = _DEFAULT_WEIGHTS_ROOT / "model_weights_32"
KV_CACHE_DIR = _DEFAULT_KV_CACHE_DIR


def _config_dims(config: Mapping[str, object] | None) -> tuple[int, int, int, int, int]:
    """Return ``(hidden, intermediate, kv_dim, head_dim, kv_heads)``."""

    if config is None:
        return 896, 1792, 128, 128, 1
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    head_dim = int(config["head_dim"])
    kv_heads = int(config["num_key_value_heads"])
    return hidden, intermediate, head_dim * kv_heads, head_dim, kv_heads


def _q_dim_for_config(config: Mapping[str, object] | None) -> int:
    """Return full unpadded Q projection output width ``num_attention_heads * head_dim``."""
    if config is None:
        return 896
    return int(config["num_attention_heads"]) * int(config["head_dim"])


def _weights_dir_for_config(
    config: Mapping[str, object] | None,
    weights_dir: str | Path | None = None,
) -> Path:
    explicit = weights_dir if weights_dir is not None else (config.get("weights_dir") if config is not None else None)
    if explicit is not None and str(explicit).strip():
        candidate = Path(str(explicit))
        if candidate.is_absolute():
            return candidate
        for root in (REPO_ROOT, _DEFAULT_WEIGHTS_ROOT, DATA_DIR):
            resolved = root / candidate
            if resolved.is_dir():
                return resolved
        return REPO_ROOT / candidate

    if config is None:
        return WEIGHTS_DIR
    hidden, _, _, _, kv_heads = _config_dims(config)
    if hidden == 896 and kv_heads == 1:
        return WEIGHTS_DIR
    # Full-size weights: prefer exported model_weights_full, then the
    # complete original checkpoint directory under data/weights/.
    generated = _DEFAULT_WEIGHTS_ROOT / "model_weights_full"
    if generated.is_dir():
        return generated
    original = _DEFAULT_WEIGHTS_ROOT / "DeepSeek-R1-Distill-Qwen-1.5B-f16"
    if original.is_dir():
        return original
    return generated


def kv_cache_path_for_config(
    config: Mapping[str, object] | None,
    layer_idx: int = 0,
) -> Path:
    if config is None:
        return KV_CACHE_DIR / f"layer{layer_idx}_kv_cache.npz"
    hidden = int(config["hidden_size"])
    head_dim = int(config["head_dim"])
    kv_heads = int(config["num_key_value_heads"])
    attention_length = int(config["decode_attention_length"])
    # Preserve the legacy small-size cache file so the original small-size
    # golden can be reproduced byte-for-byte where possible.
    if layer_idx == 0 and (hidden, head_dim, kv_heads, attention_length) == (896, 128, 1, 32):
        legacy = KV_CACHE_DIR / "layer0_kv_cache.npz"
        if legacy.is_file():
            return legacy
    rope_mode = str(config.get("rope_mode", "passthrough"))
    rope_suffix = "_rope" if rope_mode in ("table", "dynamic") else ""
    return (
        KV_CACHE_DIR
        / f"layer{layer_idx}_kv_cache_h{hidden}_hd{head_dim}_kv{kv_heads}_a{attention_length}{rope_suffix}.npz"
    )


def build_rope_tables(
    head_dim: int,
    max_positions: int,
    rope_theta: float = 10000.0,
    rope_scaling: Mapping[str, object] | None = None,
    head_dim_padded: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize NeoX RoPE ``cos`` / ``sin`` tables of shape ``(head_dim_padded//2, max_positions)``."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    if max_positions <= 0:
        raise ValueError(f"max_positions must be positive, got {max_positions}")
    if rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be positive, got {rope_theta}")

    padded_hd = int(head_dim if head_dim_padded is None else head_dim_padded)
    if padded_hd < head_dim or padded_hd % 2 != 0:
        raise ValueError(
            f"head_dim_padded={padded_hd} must be even and >= head_dim={head_dim}"
        )

    real_half = head_dim // 2
    pad_half = padded_hd // 2
    inv_freq = rope_theta ** (-2.0 * np.arange(0, real_half, dtype=np.float64) / float(head_dim))
    attention_factor = 1.0

    if rope_scaling is not None:
        rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default"))).lower()
        if rope_type in ("", "default", "none"):
            pass
        elif rope_type == "linear":
            factor = float(rope_scaling.get("factor", 1.0))
            if factor <= 0.0:
                raise ValueError(f"invalid linear rope_scaling factor: {factor}")
            inv_freq = inv_freq / factor
        elif rope_type == "llama3":
            factor = float(rope_scaling.get("factor", 8.0))
            low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
            high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
            old_context_len = float(rope_scaling.get("original_max_position_embeddings", 8192))
            if factor <= 0.0 or old_context_len <= 0.0 or high_freq_factor <= low_freq_factor:
                raise ValueError(f"invalid llama3 rope_scaling parameters: {rope_scaling}")
            low_freq_wavelen = old_context_len / low_freq_factor
            high_freq_wavelen = old_context_len / high_freq_factor
            wavelen = (2.0 * math.pi) / inv_freq
            inv_freq_llama = np.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
            smooth = (old_context_len / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            smoothed_inv = (1.0 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
            is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
            inv_freq = np.where(is_medium, smoothed_inv, inv_freq_llama)
        elif rope_type == "yarn":
            factor = float(rope_scaling.get("factor", 1.0))
            if factor <= 0.0:
                raise ValueError(f"invalid yarn rope_scaling factor: {factor}")
            old_context_len = float(rope_scaling.get("original_max_position_embeddings", 32768))
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))
            if old_context_len <= 0.0 or beta_fast <= beta_slow:
                raise ValueError(f"invalid yarn rope_scaling parameters: {rope_scaling}")
            low_dim = (
                head_dim
                * math.log(old_context_len / (beta_fast * 2.0 * math.pi))
                / (2.0 * math.log(rope_theta))
            )
            high_dim = (
                head_dim
                * math.log(old_context_len / (beta_slow * 2.0 * math.pi))
                / (2.0 * math.log(rope_theta))
            )
            low_rot = max(math.floor(low_dim), 0)
            high_rot = min(math.ceil(high_dim), real_half - 1)
            if low_rot == high_rot:
                high_rot += 0.001
            linear_ramp = np.clip(
                (np.arange(real_half, dtype=np.float64) - low_rot) / (high_rot - low_rot),
                0.0,
                1.0,
            )
            inv_freq = (inv_freq / factor) * linear_ramp + inv_freq * (1.0 - linear_ramp)
            attention_factor = float(
                rope_scaling.get("attention_factor", 0.1 * math.log(factor) + 1.0)
            )
        else:
            raise ValueError(f"unsupported rope_scaling type: {rope_type!r}")

    positions = np.arange(max_positions, dtype=np.float64)[None, :]
    angles = inv_freq[:, None] * positions
    cos_out = np.ones((pad_half, max_positions), dtype=np.float32, order="F")
    sin_out = np.zeros((pad_half, max_positions), dtype=np.float32, order="F")
    cos_out[:real_half, :] = (np.cos(angles) * attention_factor).astype(np.float32)
    sin_out[:real_half, :] = (np.sin(angles) * attention_factor).astype(np.float32)
    return cos_out, sin_out


def load_rope_tables(config: Mapping[str, object] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load or dynamically generate position-dependent NeoX RoPE tables.

    Returns ``cos`` / ``sin`` with shape ``(head_dim_padded//2, positions)`` in F-order.
    """
    real_head_dim = int(config["head_dim"]) if config is not None else 128
    head_dim_padded = (
        int(config.get("head_dim_padded", real_head_dim)) if config is not None else 128
    )
    if config is not None and config.get("head_dim_padded") is None:
        slice_per_head = int(config.get("slice_per_head", 4))
        unit = slice_per_head * 32
        head_dim_padded = ((real_head_dim + unit - 1) // unit) * unit

    real_half = real_head_dim // 2
    pad_half = head_dim_padded // 2
    rope_mode = str(config.get("rope_mode", "table")) if config is not None else "table"
    rope_theta = float(config.get("rope_theta", 10000.0)) if config is not None else 10000.0
    rope_scaling = config.get("rope_scaling") if config is not None else None
    attention_length = int(config.get("decode_attention_length", 32)) if config is not None else 32
    rope_pos = (
        int(config.get("rope_query_position", config.get("kv_cache_initial_length", 0)))
        if config is not None
        else 0
    )
    min_positions = max(512, attention_length, rope_pos + 1)

    if rope_mode == "dynamic":
        return build_rope_tables(
            real_head_dim,
            min_positions,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling if isinstance(rope_scaling, Mapping) else None,
            head_dim_padded=head_dim_padded,
        )

    explicit_dir = config.get("rope_table_dir") if config is not None else None
    table_dir = _DEFAULT_ROPE_DIR
    if explicit_dir:
        candidate = Path(str(explicit_dir))
        if candidate.is_absolute():
            table_dir = candidate
        else:
            for root in (REPO_ROOT, DATA_DIR):
                resolved = root / candidate
                if resolved.is_dir():
                    table_dir = resolved
                    break
            else:
                table_dir = REPO_ROOT / candidate

    cos_path = table_dir / "rope_neox_cos_float32_ne2_512.bin"
    sin_path = table_dir / "rope_neox_sin_float32_ne2_512.bin"
    if cos_path.is_file() and sin_path.is_file():
        cos_raw = np.fromfile(cos_path, dtype=np.float32)
        sin_raw = np.fromfile(sin_path, dtype=np.float32)
        if cos_raw.size == sin_raw.size and cos_raw.size % real_half == 0:
            positions = cos_raw.size // real_half
            if positions >= min_positions:
                cos_real = cos_raw.reshape((real_half, positions), order="F")
                sin_real = sin_raw.reshape((real_half, positions), order="F")
                if pad_half == real_half:
                    return cos_real, sin_real
                cos_out = np.ones((pad_half, positions), dtype=np.float32, order="F")
                sin_out = np.zeros((pad_half, positions), dtype=np.float32, order="F")
                cos_out[:real_half, :] = cos_real
                sin_out[:real_half, :] = sin_real
                return cos_out, sin_out
        if explicit_dir:
            raise ValueError(
                f"RoPE tables in {table_dir} do not match head_dim={real_head_dim} "
                f"or min_positions={min_positions}"
            )
    elif explicit_dir:
        raise FileNotFoundError(f"RoPE table not found in explicit rope_table_dir: {table_dir}")

    return build_rope_tables(
        real_head_dim,
        min_positions,
        rope_theta=rope_theta,
        rope_scaling=rope_scaling if isinstance(rope_scaling, Mapping) else None,
        head_dim_padded=head_dim_padded,
    )


# ---------------------------------------------------------------------------
#  Weight loading
# ---------------------------------------------------------------------------

class LayerWeights(NamedTuple):
    """All weight tensors needed by one decode layer."""
    q_weight: np.ndarray            # (hidden, q_dim)             fp16
    q_bias: np.ndarray | None       # (q_dim,) or None            fp32
    k_weight: np.ndarray            # (hidden, kv_dim)            fp16
    k_bias: np.ndarray | None       # (kv_dim,) or None           fp32
    v_weight: np.ndarray            # (hidden, kv_dim)            fp16
    v_bias: np.ndarray | None       # (kv_dim,) or None           fp32
    out_weight: np.ndarray          # (q_dim, hidden)             fp16
    attn_norm: np.ndarray           # (hidden,)                   fp32
    ffn_gate_weight: np.ndarray     # (hidden, intermediate)      fp16
    ffn_up_weight: np.ndarray       # (hidden, intermediate)      fp16
    ffn_down_weight: np.ndarray     # (intermediate, hidden)      fp16
    ffn_norm: np.ndarray            # (hidden,)                   fp32


def _load_bin(path: Path, dtype: np.dtype) -> np.ndarray:
    """Load a raw .bin file and squeeze trivial trailing dimensions."""
    data = np.fromfile(path, dtype=dtype)
    # Files saved as 4-D: e.g. shape 896x896x1x1 → squeeze to 2-D
    # Infer shape from filename: _shapeNxMx…_
    name = path.name
    if "_shape" in name:
        shape_str = name.split("_shape")[1].split("_dtype")[0]
        dims = tuple(int(d) for d in shape_str.split("x") if int(d) != 1)
        data = data.reshape(dims, order="F")
    return data


def synthesize_layer_weights(
    config: Mapping[str, object],
    seed: int | None = None,
) -> LayerWeights:
    """Deterministic synthetic real-size weights (used when checkpoint weights are absent)."""

    hidden, intermediate, kv_dim, _, _ = _config_dims(config)
    q_dim = _q_dim_for_config(config)
    has_qkv_bias = bool(config.get("has_qkv_bias", True))
    rng = np.random.default_rng(
        int(config.get("random_seed", 0)) if seed is None else int(seed)
    )

    def _matrix(rows: int, cols: int) -> np.ndarray:
        return rng.uniform(-0.25, 0.25, (rows, cols)).astype(np.float16)

    def _vector(length: int, low: float, high: float) -> np.ndarray:
        return rng.uniform(low, high, length).astype(np.float32)

    return LayerWeights(
        q_weight=_matrix(hidden, q_dim),
        q_bias=_vector(q_dim, -0.5, 0.5) if has_qkv_bias else None,
        k_weight=_matrix(hidden, kv_dim),
        k_bias=_vector(kv_dim, -0.5, 0.5) if has_qkv_bias else None,
        v_weight=_matrix(hidden, kv_dim),
        v_bias=_vector(kv_dim, -0.5, 0.5) if has_qkv_bias else None,
        out_weight=_matrix(q_dim, hidden),
        attn_norm=_vector(hidden, 0.5, 1.5),
        ffn_gate_weight=_matrix(hidden, intermediate),
        ffn_up_weight=_matrix(hidden, intermediate),
        ffn_down_weight=_matrix(intermediate, hidden),
        ffn_norm=_vector(hidden, 0.5, 1.5),
    )


def load_layer_weights(
    layer_idx: int = 0,
    config: Mapping[str, object] | None = None,
    weights_dir: str | Path | None = None,
) -> LayerWeights:
    """Load all weight tensors for *layer_idx*.

    When *config* is supplied the tensors are loaded from the directory that
    matches the configured model (or explicit *weights_dir* / ``config["weights_dir"]``)
    and their shapes are verified.  A missing directory or a shape mismatch
    raises ``FileNotFoundError``/``ValueError`` so callers can fall back to
    deterministic synthetic weights.
    """

    resolved_dir = _weights_dir_for_config(config, weights_dir=weights_dir)
    hidden, intermediate, kv_dim, _, _ = _config_dims(config)
    q_dim = _q_dim_for_config(config)
    has_qkv_bias = bool(config.get("has_qkv_bias", True)) if config is not None else True
    pfx = f"blk.{layer_idx}"

    def _load(name: str, dtype: np.dtype) -> np.ndarray:
        candidates = sorted(resolved_dir.glob(f"{pfx}.{name}*.bin"))
        if not candidates:
            raise FileNotFoundError(
                f"weight not found: {pfx}.{name}* in {resolved_dir}"
            )
        return _load_bin(candidates[0], dtype)

    def _expect(name: str, tensor: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        if tensor.shape != shape:
            raise ValueError(
                f"weight {name} has shape {tensor.shape}, expected {shape} "
                f"(config mismatch in {resolved_dir})"
            )
        return tensor

    q_weight = _expect("attn_q.weight", _load("attn_q.weight", np.float16), (hidden, q_dim))
    q_bias = (
        _expect("attn_q.bias", _load("attn_q.bias", np.float32), (q_dim,))
        if has_qkv_bias
        else None
    )
    k_weight = _expect("attn_k.weight", _load("attn_k.weight", np.float16), (hidden, kv_dim))
    k_bias = (
        _expect("attn_k.bias", _load("attn_k.bias", np.float32), (kv_dim,))
        if has_qkv_bias
        else None
    )
    v_weight = _expect("attn_v.weight", _load("attn_v.weight", np.float16), (hidden, kv_dim))
    v_bias = (
        _expect("attn_v.bias", _load("attn_v.bias", np.float32), (kv_dim,))
        if has_qkv_bias
        else None
    )
    out_weight = _expect(
        "attn_output.weight", _load("attn_output.weight", np.float16), (q_dim, hidden)
    )
    attn_norm = _expect("attn_norm.weight", _load("attn_norm.weight", np.float32), (hidden,))
    ffn_gate_weight = _expect(
        "ffn_gate.weight", _load("ffn_gate.weight", np.float16), (hidden, intermediate)
    )
    ffn_up_weight = _expect(
        "ffn_up.weight", _load("ffn_up.weight", np.float16), (hidden, intermediate)
    )
    ffn_down_weight = _expect(
        "ffn_down.weight", _load("ffn_down.weight", np.float16), (intermediate, hidden)
    )
    ffn_norm = _expect("ffn_norm.weight", _load("ffn_norm.weight", np.float32), (hidden,))

    return LayerWeights(
        q_weight=q_weight,
        q_bias=q_bias,
        k_weight=k_weight,
        k_bias=k_bias,
        v_weight=v_weight,
        v_bias=v_bias,
        out_weight=out_weight,
        attn_norm=attn_norm,
        ffn_gate_weight=ffn_gate_weight,
        ffn_up_weight=ffn_up_weight,
        ffn_down_weight=ffn_down_weight,
        ffn_norm=ffn_norm,
    )


# ---------------------------------------------------------------------------
#  KV cache helpers
# ---------------------------------------------------------------------------

class KVCache(NamedTuple):
    """Pre-computed K / V cache for decode attention (one layer).

    Shapes follow the golden-model convention used inside
    ``build_decode_golden_cases``:

    * k_cache – ``(head_dim, attention_length, num_kv_heads)``  fp16
    * v_cache – ``(head_dim, attention_length, num_kv_heads)``  fp16

    For GQA with ``num_key_value_heads == 1`` these have 1 head.
    """
    k_cache: np.ndarray
    v_cache: np.ndarray

    @property
    def head_dim(self) -> int:
        return self.k_cache.shape[0]

    @property
    def attention_length(self) -> int:
        return self.k_cache.shape[1]

    @property
    def num_kv_heads(self) -> int:
        return self.k_cache.shape[2]


def _default_kv_cache_path(config: dict[str, object] | None = None) -> Path:
    return kv_cache_path_for_config(config)


def load_kv_cache(
    path: Path | None = None,
    config: dict[str, object] | None = None,
) -> KVCache:
    """Load KV cache from disk (or raise FileNotFoundError)."""

    path = path or _default_kv_cache_path(config)
    if not path.exists():
        raise FileNotFoundError(
            f"KV cache not found at {path}.  "
            f"Run `generate_kv_cache.py` first."
        )
    data = np.load(path)
    kv = KVCache(k_cache=data["k_cache"], v_cache=data["v_cache"])
    if config is not None:
        expected = (
            int(config["head_dim"]),
            int(config["decode_attention_length"]),
            int(config["num_key_value_heads"]),
        )
        if kv.k_cache.shape != expected or kv.v_cache.shape != expected:
            raise ValueError(
                f"KV cache {path} has shape {kv.k_cache.shape}, expected {expected}"
            )
    return kv


def save_kv_cache(
    kv: KVCache,
    path: Path | None = None,
    config: dict[str, object] | None = None,
) -> None:
    """Persist a ``KVCache`` to disk."""
    path = path or _default_kv_cache_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, k_cache=kv.k_cache, v_cache=kv.v_cache)
    print(f"[kv-cache] saved to {path}")


def _synth_kv_weights(
    hidden: int,
    kv_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic synthetic weights for the KV cache mini-prefill."""

    attn_norm = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    k_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
    v_weight = rng.uniform(-0.25, 0.25, (hidden, kv_dim)).astype(np.float16)
    k_bias = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    v_bias = rng.uniform(-0.5, 0.5, kv_dim).astype(np.float32)
    return attn_norm, k_weight, v_weight, k_bias, v_bias


def generate_kv_cache(
    hidden: int = 896,
    head_dim: int = 128,
    num_heads: int = 7,
    num_kv_heads: int = 1,
    attention_length: int = 32,
    random_seed: int = 42,
    weights: object | None = None,
    config: Mapping[str, object] | None = None,
    *,
    layer_idx: int = 0,
    weights_dir: str | Path | None = None,
    save: bool = True,
) -> KVCache:
    """Generate the KV cache by running a mini-prefill pass.

    Uses real weights when supplied (or available on disk); otherwise uses
    deterministic synthetic weights.  The output shapes are
    ``(head_dim, attention_length, num_kv_heads)``.  K is stored after RoPE.
    """

    if config is not None:
        hidden = int(config["hidden_size"])
        head_dim = int(config["head_dim"])
        num_kv_heads = int(config["num_key_value_heads"])
        attention_length = int(config["decode_attention_length"])
        random_seed = int(config.get("random_seed", random_seed))

    rng = np.random.default_rng(random_seed + layer_idx)
    kv_dim = num_kv_heads * head_dim
    has_qkv_bias = bool(config.get("has_qkv_bias", True)) if config is not None else True

    if weights is None:
        try:
            weights = load_layer_weights(layer_idx, config, weights_dir=weights_dir)
        except (FileNotFoundError, ValueError):
            weights = None

    if weights is not None and hasattr(weights, "k_weight"):
        attn_norm = np.asarray(weights.attn_norm, dtype=np.float32)
        k_weight = np.asarray(weights.k_weight, dtype=np.float16)
        v_weight = np.asarray(weights.v_weight, dtype=np.float16)
        raw_kb = getattr(weights, "k_bias", None)
        raw_vb = getattr(weights, "v_bias", None)
        k_bias = np.asarray(raw_kb, dtype=np.float32) if raw_kb is not None else None
        v_bias = np.asarray(raw_vb, dtype=np.float32) if raw_vb is not None else None
    else:
        attn_norm, k_weight, v_weight, k_bias, v_bias = _synth_kv_weights(
            hidden, kv_dim, rng
        )
        if not has_qkv_bias:
            k_bias = None
            v_bias = None

    # --- Generate random input tokens (attention_length tokens) ---
    tokens = rng.uniform(-1.0, 1.0, (hidden, attention_length)).astype(np.float32)

    # --- Attention RMS Norm ---
    eps = float(config.get("rms_norm_eps", 1e-6)) if config is not None else 1e-6
    rms = np.sqrt(np.mean(tokens ** 2, axis=0, keepdims=True) + eps)
    normed = (tokens / rms) * attn_norm.reshape(-1, 1)

    # --- K / V projections (numpy matmul for full-size speed) ---
    k_proj = normed.T.astype(np.float32) @ k_weight.astype(np.float32)  # (attn, kv_dim)
    if k_bias is not None:
        k_proj += k_bias.reshape(1, -1)
    v_proj = normed.T.astype(np.float32) @ v_weight.astype(np.float32)
    if v_bias is not None:
        v_proj += v_bias.reshape(1, -1)

    # (kv_dim, attn) -> (head_dim, num_kv_heads, attn) -> (head_dim, attn, kv_heads)
    k_cache = (
        k_proj.T.reshape(head_dim, num_kv_heads, attention_length, order="F")
        .transpose(0, 2, 1)
        .astype(np.float16)
    )
    v_cache = (
        v_proj.T.reshape(head_dim, num_kv_heads, attention_length, order="F")
        .transpose(0, 2, 1)
        .astype(np.float16)
    )

    # --- Apply RoPE to K cache ---
    half_hd = head_dim // 2
    rope_mode = str(config.get("rope_mode", "passthrough")) if config is not None else "passthrough"
    table_mode = rope_mode in ("table", "dynamic")
    if table_mode:
        cos_table, sin_table = load_rope_tables(config)
        if attention_length > cos_table.shape[1]:
            raise ValueError(
                f"RoPE table only has {cos_table.shape[1]} positions, "
                f"need {attention_length}"
            )
    else:
        theta = 10000.0 ** (-2.0 * np.arange(0, half_hd, dtype=np.float64) / head_dim)
        cos_theta = np.cos(theta).astype(np.float32)
        sin_theta = np.sin(theta).astype(np.float32)

    k_rope = k_cache.astype(np.float32).copy()
    for h in range(num_kv_heads):
        for t in range(attention_length):
            for i in range(half_hd):
                x0 = float(k_cache[i, t, h])
                x1 = float(k_cache[i + half_hd, t, h])
                if table_mode:
                    c = float(cos_table[i, t])
                    s = float(sin_table[i, t])
                else:
                    c = float(cos_theta[i])
                    s = float(sin_theta[i])
                k_rope[i, t, h] = np.float32(x0 * c - x1 * s)
                k_rope[i + half_hd, t, h] = np.float32(x0 * s + x1 * c)

    kv = KVCache(k_cache=k_rope.astype(np.float16), v_cache=v_cache)
    if save:
        save_kv_cache(kv, path=kv_cache_path_for_config(config, layer_idx=layer_idx), config=config)
    return kv
