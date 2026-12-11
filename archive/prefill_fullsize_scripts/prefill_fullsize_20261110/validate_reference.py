"""Full-width real-weight study; NumPy arithmetic, not SA/SFU/RTL emulation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from build_study import FULL, HERE, KV_GROUPS, PHYSICAL, check_originals, kv_head, save

DEFAULT_WEIGHTS = Path(r"D:\resnets\ndp-sim-0928\ndp-sim-main\generate_python_golden\DeepSeek-R1-Distill-Qwen-1.5B-f16")
DEFAULT_ROPE = DEFAULT_WEIGHTS.parent / "rope_fp32"
SHAPES = {
    "attn_norm.weight": (1536, 1), "attn_q.weight": (1536, 1536),
    "attn_q.bias": (1536, 1), "attn_k.weight": (1536, 256),
    "attn_k.bias": (256, 1), "attn_v.weight": (1536, 256),
    "attn_v.bias": (256, 1), "attn_output.weight": (1536, 1536),
    "ffn_norm.weight": (1536, 1), "ffn_gate.weight": (1536, 8960),
    "ffn_up.weight": (1536, 8960), "ffn_down.weight": (8960, 1536),
}


def half(x):
    return x.astype(np.float16).astype(np.float32)


def project(w, x):
    return half(w.astype(np.float32).T @ x.astype(np.float32))


def combine_attention(residual, partial_a, partial_b):
    return np.float32(np.float32(residual + partial_a) + partial_b)


def pad(w, shape):
    out = np.zeros(shape, dtype=w.dtype)
    out[tuple(slice(0, n) for n in w.shape)] = w
    return out


def normalize(x, gamma, divisor):
    scale = np.float32(1) / np.sqrt(np.sum(x * x, axis=0, keepdims=True, dtype=np.float32) / np.float32(divisor) + np.float32(1e-6))
    return half((x * scale) * gamma)


def rope(x, cos, sin):
    channels, length = x.shape
    heads = x.reshape(channels // 128, 128, length)
    a, b = heads[:, :64], heads[:, 64:]
    return half(np.concatenate((a * cos - b * sin, a * sin + b * cos), axis=1).reshape(x.shape))


def causal_attention(q, k, v, global_heads, valid_length):
    context, probabilities = [], []
    mask = (np.arange(32)[None, :] > np.arange(32)[:, None]) | (np.arange(32)[None, :] >= valid_length)
    for local, h in enumerate(global_heads):
        kh = kv_head(h)
        query = q[local * 128:(local + 1) * 128]
        key, value = k[kh * 128:(kh + 1) * 128], v[kh * 128:(kh + 1) * 128]
        scores = (query.T @ key) * np.float32(128 ** -0.5)
        scores[mask] = -np.inf
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        probability = half(exp / exp.sum(axis=1, keepdims=True))
        probabilities.append(probability)
        context.append(half(value @ probability.T))
    return np.concatenate(context), np.stack(probabilities)


def silu(x):
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = x[positive] / (1 + np.exp(-x[positive]))
    exp = np.exp(x[~positive])
    out[~positive] = x[~positive] * exp / (1 + exp)
    return out


def ffn(w, x, padded):
    width = 1792 if padded else 1536
    gamma = pad(w["ffn_norm.weight"], (width, 1))
    norm = normalize(x, gamma, 1536)
    gate = project(pad(w["ffn_gate.weight"], (width, 8960)), norm)
    up = project(pad(w["ffn_up.weight"], (width, 8960)), norm)
    product = half(silu(gate) * up)
    return x + project(pad(w["ffn_down.weight"], (8960, width)), product)


def dense(w, x, cos, sin, valid):
    norm = normalize(x, w["attn_norm.weight"], 1536)
    q = rope(project(w["attn_q.weight"], norm) + w["attn_q.bias"], cos, sin)
    k = rope(project(w["attn_k.weight"], norm) + w["attn_k.bias"], cos, sin)
    v = half(project(w["attn_v.weight"], norm) + w["attn_v.bias"])
    context, probability = causal_attention(q, k, v, range(12), valid)
    residual = x + project(w["attn_output.weight"], context)
    return dict(q=q, k=k, v=v, context=context, probability=probability,
                residual=residual, final=ffn(w, residual, False))


def split(w, x, cos, sin, valid):
    x = pad(x, (1792, 32))
    norm = normalize(x, pad(w["attn_norm.weight"], (1792, 1)), 1536)
    # KV normalization has independent 2048 storage, same real divisor.
    kv_norm = normalize(pad(x, (2048, 32)), pad(w["attn_norm.weight"], (2048, 1)), 1536)
    k = rope(project(pad(w["attn_k.weight"], (2048, 256)), kv_norm) + w["attn_k.bias"], cos, sin)
    v = half(project(pad(w["attn_v.weight"], (2048, 256)), kv_norm) + w["attn_v.bias"])
    qw = pad(w["attn_q.weight"], (1792, 1792))
    qb = pad(w["attn_q.bias"], (1792, 1))
    ow = pad(w["attn_output.weight"], (1792, 1792))
    contexts, probabilities, queries, partials, raw_partials = [], [], [], [], []
    for p in range(2):
        sl = slice(p * 896, (p + 1) * 896)
        q = rope(project(qw[:, sl], norm) + qb[sl], cos, sin)
        c, prob = causal_attention(q, k, v, range(p * 7, (p + 1) * 7), valid)
        raw = ow[sl].astype(np.float32).T @ c
        queries.append(q)
        contexts.append(c)
        probabilities.append(prob)
        raw_partials.append(raw)
        partials.append(half(raw))
    residual = combine_attention(x, partials[0], partials[1])
    return dict(q=np.concatenate(queries), k=k, v=v, context=np.concatenate(contexts),
                probability=np.concatenate(probabilities), raw_partials=raw_partials,
                partials=partials, residual=residual, final=ffn(w, residual, True))


def metrics(reference, actual):
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    return dict(max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(reference.astype(np.float64)), 1e-30)))


def layout_checks(cos, sin):
    assert [kv_head(h) for h in range(14)] == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1]
    # Tagged inputs expose head/quarter swaps that all-zero padding could hide.
    values = np.arange(256 * 32, dtype=np.float32).reshape(256, 32) / 8192
    packed = values.reshape(2, 4, 32, 32).transpose(1, 0, 2, 3).reshape(4, 64, 32)
    reconstructed = packed.reshape(4, 2, 32, 32).transpose(1, 0, 2, 3).reshape(256, 32)
    np.testing.assert_array_equal(reconstructed, values)
    expected = rope(values, cos, sin)
    calculated = np.empty_like(packed)
    for quarter in range(4):
        lo = (quarter % 2) * 32
        c, s = np.tile(cos[lo:lo + 32], (2, 1)), np.tile(sin[lo:lo + 32], (2, 1))
        # The source quarter's signed sine product scatters to the half partner.
        signed = -1 if quarter < 2 else 1
        calculated[quarter] = half(packed[quarter] * c + signed * packed[quarter ^ 2] * s)
    restored = calculated.reshape(4, 2, 32, 32).transpose(1, 0, 2, 3).reshape(256, 32)
    np.testing.assert_array_equal(restored, expected)
    reads = 0
    for p in range(2):
        for local in range(7):
            head = kv_head(p * 7 + local)
            for quarter in range(4):
                assert KV_GROUPS[local][quarter] ^ 3 == KV_GROUPS[local][quarter ^ 2]
                block = packed[quarter]
                # M8_N: [token_tile, producer_channel, token_inside_tile].
                memory = block.reshape(64, 4, 8).transpose(1, 0, 2).reshape(-1)
                indices = (np.arange(4)[:, None, None] * (64 * 8)
                           + (head * 32 + np.arange(32)[None, :, None]) * 8
                           + np.arange(8)[None, None, :])
                got = memory[indices].transpose(1, 0, 2).reshape(32, 32)
                target = values[head * 128 + quarter * 32:head * 128 + (quarter + 1) * 32]
                np.testing.assert_array_equal(got, target)
                reads += got.size
    return dict(quarter_major_kv_roundtrip=True, real_rope_scatter_exact=True,
                physical_xor3_equals_logical_quarter_xor2_all_28_slices=True,
                kv_head_strided_read_elements_verified=reads,
                fp16_base_offset_bytes_per_kv_head=512,
                fp16_producer_token_tile_stride_bytes=1024,
                fp32_producer_token_tile_stride_bytes=2048,
                note="Logical M8_N memory contract only; hardware stream generator not validated.")


def load_weights(root):
    weights, records = {}, []
    for name, shape in SHAPES.items():
        dtype = np.float16 if name.endswith("weight") and len(shape) == 2 and shape[1] != 1 else np.float32
        tag = "f16" if dtype == np.float16 else "f32"
        prefix = f"blk.0.{name}_shape{shape[0]}x{shape[1]}"
        paths = sorted(root.glob(prefix + f"x1*_dtype_{tag}.bin"))
        if len(paths) != 1 or paths[0].stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
            raise ValueError(f"Missing/ambiguous full-size weight {prefix}")
        data = np.fromfile(paths[0], dtype=dtype).reshape(shape, order="F")
        assert np.isfinite(data).all()
        weights[name] = data
        records.append(dict(path=str(paths[0]), shape=shape, dtype=tag,
                            sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest()))
    return weights, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--rope", type=Path, default=DEFAULT_ROPE)
    args = parser.parse_args()
    w, records = load_weights(args.weights)
    cos_path = args.rope / "rope_neox_cos_float32_ne2_512.bin"
    sin_path = args.rope / "rope_neox_sin_float32_ne2_512.bin"
    cos = np.fromfile(cos_path, dtype=np.float32).reshape(64, 512, order="F")[:, :32]
    sin = np.fromfile(sin_path, dtype=np.float32).reshape(64, 512, order="F")[:, :32]
    assert np.any(sin[:, 1:] != 0), "Position-dependent RoPE required"
    layout = layout_checks(cos, sin)
    rng = np.random.default_rng(20261110)
    token_ids = rng.integers(0, 151936, size=32)
    embedding_paths = sorted(args.weights.glob("token_embd.weight_shape1536x151936x1*_dtype_f16.bin"))
    if len(embedding_paths) != 1:
        raise ValueError("Expected full-size token embeddings")
    emb = np.memmap(embedding_paths[0], dtype=np.float16, mode="r", shape=(1536, 151936), order="F")
    x = emb[:, token_ids].astype(np.float32)
    results = []
    for valid in (32, 23):
        print(f"Checking real-weight layer, length=32, valid_keys={valid}", flush=True)
        ref, out = dense(w, x, cos, sin, valid), split(w, x, cos, sin, valid)
        assert np.isfinite(out["final"]).all()
        assert np.count_nonzero(out["q"][1536:]) == 0
        assert np.count_nonzero(out["residual"][1536:]) == 0
        assert np.count_nonzero(out["final"][1536:]) == 0
        # Padded Q heads have finite probabilities and nonzero context; zero
        # output-weight rows, rather than an all-masked softmax, remove them.
        assert np.count_nonzero(out["context"][1536:]) > 0
        for p in range(2):
            assert np.count_nonzero(out["partials"][p][1536:]) == 0
        mask = (np.arange(32)[None, :] > np.arange(32)[:, None]) | (np.arange(32)[None, :] >= valid)
        assert np.count_nonzero(out["probability"][:, mask]) == 0
        assert metrics(ref["final"], out["final"][:1536])["relative_l2"] < 0.005
        # Prove the linear split separately, before FP16 partial rounding.
        context = out["context"].astype(np.float64)
        ow = pad(w["attn_output.weight"], (1792, 1792)).astype(np.float64)
        mono = ow.T @ context
        split64 = ow[:896].T @ context[:896] + ow[896:].T @ context[896:]
        np.testing.assert_allclose(mono, split64, atol=1e-11, rtol=1e-11)
        np.testing.assert_array_equal(ow[1536:], 0)
        # The residual must occur once even when both projection weights are 0.
        xp = pad(x, (1792, 32))
        np.testing.assert_array_equal(combine_attention(xp, np.zeros_like(xp), np.zeros_like(xp)), xp)
        stages = {name: metrics(ref[name], out[name][:ref[name].shape[0]])
                  for name in ("q", "k", "v", "context", "residual", "final")}
        rounded = out["partials"][0] + out["partials"][1]
        single_round = half(out["raw_partials"][0] + out["raw_partials"][1])
        results.append(dict(valid_tokens=valid, comparisons=stages,
                            fp16_partial_rounding_vs_single_round=metrics(single_round, rounded),
                            linear_split_fp64=metrics(mono, split64), padding_zero=True,
                            causal_and_invalid_key_mask=True, padded_context_is_nonzero=True))
    report = dict(status="passed_logical_and_numpy_reference_checks", RTL_executed=False,
                  hardware_SA_SFU_emulated=False, weights=records,
                  rope_sources=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (cos_path, sin_path)],
                  input_token_ids=token_ids.tolist(), layout=layout, cases=results,
                  baseline_integrity=check_originals())
    save(HERE / "validation.json", report)
    np.save(HERE / "reference_input.npy", x)
    print(json.dumps({k: report[k] for k in ("status", "RTL_executed", "baseline_integrity")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
