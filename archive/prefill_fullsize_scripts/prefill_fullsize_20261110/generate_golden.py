"""Generate all 55 logical operator goldens and 28 pre-relayout slice outputs.

No old golden, hardware D dump, or internal install activation is read.
The arithmetic contract uses the existing SA dual-MAC engine, three-chain
FP32 reductions and snapshotted SFU LUTs. It is not an RTL agreement claim.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np

from build_study import HERE, KV_GROUPS, PHYSICAL, check_originals, kv_head, save
from validate_reference import DEFAULT_ROPE, DEFAULT_WEIGHTS, dense, load_weights, metrics, pad

REPO = HERE.parent
RING28 = [0, 3, 2, 4, 7, 6, 5, 1, 13, 16, 19, 20, 23, 25,
          8, 11, 10, 9, 24, 27, 26, 22, 21, 18, 17, 12, 15, 14]
RING4 = [0, 3, 2, 1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_runtime():
    folder = HERE / "golden_runtime"
    folder.mkdir(exist_ok=True)
    records = []
    for source in (REPO / "generate_python_golden/.local/native/sa_dual_mac.dll",
                   REPO / "generate_python_golden/sa_dual_mac.cpp",
                   REPO / "generate_python_golden/sfu_bitexact_probe.py"):
        target = folder / source.name
        if target.exists() and sha(source) != sha(target):
            raise ValueError(f"Runtime changed; use a new study directory: {source}")
        if not target.exists():
            shutil.copyfile(source, target)
        records.append(dict(source=str(source), snapshot=target.name, sha256=sha(target)))
    archive = folder / "SFU_Coeff.zip"
    names = ("REC_SQRT", "Ex", "REC", "SiLU")
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in names:
                source = REPO / f"model_execplan/config/SFU_Coeff/{name}.txt"
                if len(source.read_text(encoding="ascii").splitlines()) != 50:
                    raise ValueError(f"Invalid LUT: {source}")
                z.write(source, f"SFU_Coeff/{name}.txt")
    with zipfile.ZipFile(archive) as z:
        for name in names:
            source = REPO / f"model_execplan/config/SFU_Coeff/{name}.txt"
            if z.read(f"SFU_Coeff/{name}.txt") != source.read_bytes():
                raise ValueError(f"LUT changed since snapshot: {name}")
            records.append(dict(source=str(source), archive_member=f"SFU_Coeff/{name}.txt", sha256=sha(source)))
    save(folder / "provenance.json", dict(files=records, coefficient_archive_sha256=sha(archive)))
    return folder, records


class Arithmetic:
    def __init__(self, runtime, threads):
        self.library = ctypes.CDLL(str(runtime / "sa_dual_mac.dll"))
        self.library.sa_dot16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5
        self.library.sa_dot16.restype = None
        self.threads = threads
        spec = importlib.util.spec_from_file_location("prefill_golden_sfu", runtime / "sfu_bitexact_probe.py")
        self.sfu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sfu)
        self.tables = {name: self.sfu.Lookup(runtime / "SFU_Coeff.zip", name)
                       for name in ("REC_SQRT", "Ex", "REC", "SiLU")}
        contract = self.sfu.silu_lut_contract(self.tables["SiLU"])
        if not contract["positive_gt8_identity"] or not contract["negative_below_minus8_zero"]:
            raise ValueError("Expected the current SiLU LUT contract (x>=8 -> x, x<-8 -> 0)")

    def dot(self, a, b):
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1] or a.shape[2] % 2:
            raise ValueError(f"Invalid SA operands: {a.shape}, {b.shape}")
        aw, bw = np.ascontiguousarray(a, dtype=np.float16), np.ascontiguousarray(b, dtype=np.float16)
        if not np.isfinite(aw).all() or not np.isfinite(bw).all():
            raise ValueError("SA finite operand contract violated")
        out = np.empty((a.shape[0], a.shape[1], b.shape[2]), dtype=np.uint32)
        self.library.sa_dot16(aw.ctypes.data, bw.ctypes.data, out.ctypes.data,
                              a.shape[0], a.shape[1], a.shape[2], b.shape[2], self.threads)
        result = out.view(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("SA produced a nonfinite value")
        return result

    def ring(self, weight, x, kv=False):
        count, order = (4, RING4) if kv else (28, RING28)
        k, n = weight.shape
        if k % count or n % count or x.shape != (k, 32):
            raise ValueError(f"Incompatible ring geometry: {weight.shape}, {x.shape}")
        sk, sn = k // count, n // count
        if sk % 2 or sn % 32:
            raise ValueError("Ring K-pair/N32 tile alignment violated")
        left, right = [], []
        for logical in range(count):
            start = order.index(logical)
            traversal = order[start:] + order[:start]
            index = np.arange(k).reshape(count, sk // 2, 2)[traversal].transpose(1, 0, 2).reshape(-1)
            # Every N32 tile within this slice retains the same ring start.
            left.append(weight[index, logical * sn:(logical + 1) * sn].T)
            right.append(x[index])
        return half(self.dot(np.stack(left), np.stack(right)).reshape(n, 32))


def half(x):
    out = np.asarray(x, dtype=np.float16).copy()
    tiny = np.abs(out) < np.finfo(np.float16).tiny
    out[tiny] = np.copysign(np.float16(0), out[tiny])
    return out


def mul(a, b):
    out = np.asarray(a, np.float32) * np.asarray(b, np.float32)
    out[out == 0] = np.float32(0)  # FMA MUL with C=+0
    return out


def fma(a, b, c):
    a, b, c = np.broadcast_arrays(a, b, c)
    return np.array([math.fma(float(x), float(y), float(z)) for x, y, z in zip(a.flat, b.flat, c.flat)], dtype=np.float32).reshape(a.shape)


def reduce3(values):
    partial = np.zeros((3, *values.shape[1:]), np.float32)
    for i, row in enumerate(values):
        partial[i % 3] = np.float32(partial[i % 3] + row)
    r = len(values) % 3
    return np.float32(np.float32(partial[r] + partial[(r + 1) % 3]) + partial[(r + 2) % 3])


def local_squares(x):
    partial = np.zeros((3, 32), np.float32)
    for i, row in enumerate(x):
        partial[i % 3] = fma(row, row, partial[i % 3])
    r = len(x) % 3
    return np.float32(np.float32(partial[r] + partial[(r + 1) % 3]) + partial[(r + 2) % 3])


def kv_pack(x):
    # Canonical [kv_head, quarter, dimension, token] -> quarter/head/dimension.
    return x.reshape(2, 4, 32, 32).transpose(1, 0, 2, 3).reshape(256, 32)


def kv_unpack(x):
    return x.reshape(4, 2, 32, 32).transpose(1, 0, 2, 3).reshape(256, 32)


def kv_weight_pack(w):
    return w.reshape(w.shape[0], 2, 4, 32).transpose(0, 2, 1, 3).reshape(w.shape)


def rotate_half(x):
    h = x.reshape(-1, 128, 32)
    return np.concatenate((h[:, 64:], h[:, :64]), axis=1).reshape(x.shape)


def feature_slices(x):
    if x.shape[0] % 28:
        raise ValueError("Feature dimension must divide 28")
    blocks = np.split(x, 28, axis=0)
    return {sid: blocks[logical] for logical, sid in enumerate(PHYSICAL)}


def kv_slices(x):
    return {sid: x[(logical % 4) * 64:(logical % 4 + 1) * 64]
            for logical, sid in enumerate(PHYSICAL)}


def head_slices(x):
    return {sid: x[..., logical // 4] for logical, sid in enumerate(PHYSICAL)}


class Exporter:
    def __init__(self, output, graph):
        self.root = output
        self.graph = graph
        self.ops, self.files = [], {}
        output.mkdir(parents=True, exist_ok=False)
        (output / "tensor_data").mkdir()

    def tensor(self, value, relative=None):
        value = np.asarray(value)
        if value.dtype not in (np.float16, np.float32):
            value = value.astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite exported golden tensor")
        raw = value.astype(value.dtype.newbyteorder("<")).tobytes(order="F")
        digest = hashlib.sha256(raw).hexdigest()
        relative = relative or f"tensor_data/{digest}.bin"
        path = self.root / relative
        if relative not in self.files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            self.files[relative] = dict(bytes=len(raw), sha256=digest)
        elif self.files[relative]["sha256"] != digest:
            raise ValueError(f"Output collision: {relative}")
        return dict(path=relative, shape=list(value.shape), dtype=str(value.dtype),
                    order="F", endianness="little", bytes=len(raw), sha256=digest)

    def emit(self, index, inputs, result, slices, axes, **notes):
        if index != len(self.ops):
            raise ValueError(f"Unexpected operator order: {index}")
        source = self.graph["operators"][index]
        record = dict(id=source["id"], type=source["type"],
                      inputs={port: self.tensor(value) for port, value in inputs.items()},
                      input_graph_sources={p: s["source"] for p, s in source["inputs"].items()},
                      output=self.tensor(result, f"logical/op{index}/D.bin"), axes=axes,
                      graph_per_slice_output_shape=source["output"]["shape"], notes=notes, slice_outputs=[])
        if set(inputs) != set(source["inputs"]):
            raise ValueError(f"Input ports do not match graph at op{index}")
        if set(slices) != set(range(28)):
            raise ValueError(f"Expected all 28 slices at op{index}")
        for sid, block in sorted(slices.items()):
            block = np.asarray(block, dtype=result.dtype)
            if block.size != math.prod(source["output"]["shape"]):
                raise ValueError(f"Wrong per-slice element count: op{index}/slice{sid}")
            relative = f"slice_tensors/op{index}/slice{sid:02d}/matrix_D_pre_relayout.bin"
            item = self.tensor(block, relative)
            item["slice"] = sid
            raw = (self.root / relative).read_bytes()
            padded = raw + bytes((-len(raw)) % 16)
            text_relative = relative.removesuffix(".bin") + "_128bit.txt"
            text = "".join(format(int.from_bytes(padded[k:k + 16], "little"), "0128b") + "\n"
                           for k in range(0, len(padded), 16))
            (self.root / text_relative).write_text(text, encoding="ascii", newline="\n")
            self.files[text_relative] = dict(bytes=len(text), sha256=hashlib.sha256(text.encode("ascii")).hexdigest())
            item["text128_path"] = text_relative
            record["slice_outputs"].append(item)
        self.ops.append(record)
        print(f"op{index:02d} {source['type']}: {np.asarray(result).shape} {np.asarray(result).dtype}", flush=True)


def build_layer(w, x, cos, sin, valid, ar, out):
    zero = np.zeros((1,), np.float32)
    broadcast = lambda a: {sid: a for sid in range(28)}
    x = pad(x.astype(np.float32), (1792, 32))

    def norm(first, activation, gamma, kv=False):
        count = 4 if kv else 28
        blocks = np.split(activation, count)
        partial = np.stack([local_squares(b) for b in blocks])
        if kv:
            reduced = [reduce3(partial[[g.index(s) for s in sorted(g)]]) for g in KV_GROUPS]
            for other in reduced[1:]:
                np.testing.assert_array_equal(reduced[0].view(np.uint32), other.view(np.uint32))
            total = reduced[0]
        else:
            total = reduce3(partial[[PHYSICAL.index(s) for s in range(28)]])
        out.emit(first, {"A": activation, "B": zero}, total, broadcast(total), ["token"],
                 fused_local_square_and_remote_sum=True,
                 local_partial_squares=out.tensor(partial), kv_replica_reductions_bitwise_equal=kv)
        mean = fma(total, np.float32(1 / 1536), np.float32(1e-6))
        scale = np.array([ar.sfu.reciprocal_sqrt(v, ar.tables["REC_SQRT"]) for v in mean], np.float32)
        out.emit(first + 1, {"A": total}, scale, broadcast(scale), ["token"], divisor=1536, epsilon=1e-6)
        scaled = mul(activation, scale[None])
        splitting = kv_hidden_slices if kv else feature_slices
        out.emit(first + 2, {"A": activation, "B": scale}, scaled, splitting(scaled), ["channel", "token"])
        normalized = half(mul(scaled, gamma))
        out.emit(first + 3, {"A": gamma, "B": scaled}, normalized, splitting(normalized), ["channel", "token"])
        return normalized

    def rope_ops(first, a, kv=False):
        heads = 2 if kv else 7
        c = np.tile(np.concatenate((cos, cos), axis=0), (heads, 1))
        s = np.tile(np.concatenate((sin, -sin), axis=0), (heads, 1))
        if kv:
            c, s = kv_pack(c), kv_pack(s)
        cosine, source_sine = mul(a, c), mul(a, s)
        # D is recorded after the original output-scatter route.
        sine = kv_pack(rotate_half(kv_unpack(source_sine))) if kv else rotate_half(source_sine)
        splitting = kv_slices if kv else feature_slices
        out.emit(first, {"A": a, "B": c}, cosine, splitting(cosine), ["channel", "token"])
        out.emit(first + 1, {"A": a, "B": s}, sine, splitting(sine), ["channel", "token"],
                 D_is_after_rope_scatter=True, source_sine_product=out.tensor(source_sine))
        result = half(np.float32(cosine + sine))
        out.emit(first + 2, {"A": cosine, "B": sine}, result, splitting(result), ["channel", "token"])
        return result

    normalized = norm(0, x, pad(w["attn_norm.weight"], (1792, 1)))
    qw, qb = pad(w["attn_q.weight"], (1792, 1792)), pad(w["attn_q.bias"], (1792, 1))
    queries = []
    for p, first in enumerate((4, 9)):
        sl = slice(p * 896, (p + 1) * 896)
        weight = qw[:, sl]
        projected = ar.ring(weight, normalized)
        out.emit(first, {"A": normalized, "B": weight, "B'": weight}, projected,
                 feature_slices(projected), ["pass_channel", "token"], attention_pass=p)
        q = np.float32(projected.astype(np.float32) + qb[sl])
        out.emit(first + 1, {"A": qb[sl], "B": projected}, q, feature_slices(q), ["pass_channel", "token"])
        queries.append(rope_ops(first + 2, q))
    kv_norm = norm(14, pad(x, (2048, 32)), pad(w["attn_norm.weight"], (2048, 1)), True)
    kw = kv_weight_pack(pad(w["attn_k.weight"], (2048, 256)))
    vw = kv_weight_pack(pad(w["attn_v.weight"], (2048, 256)))
    kb = kv_weight_pack(w["attn_k.bias"].T).T
    vb = kv_weight_pack(w["attn_v.bias"].T).T
    kproj = ar.ring(kw, kv_norm, True)
    out.emit(18, {"A": kv_norm, "B": kw, "B'": kw}, kproj, kv_slices(kproj), ["quarter_major_kv_channel", "token"])
    kbiased = np.float32(kproj.astype(np.float32) + kb)
    out.emit(19, {"A": kb, "B": kproj}, kbiased, kv_slices(kbiased), ["quarter_major_kv_channel", "token"])
    vproj = ar.ring(vw, kv_norm, True)
    out.emit(20, {"A": kv_norm, "B": vw, "B'": vw}, vproj, kv_slices(vproj), ["quarter_major_kv_channel", "token"])
    v = half(np.float32(vproj.astype(np.float32) + vb))
    out.emit(21, {"A": vb, "B": vproj}, v, kv_slices(v), ["quarter_major_kv_channel", "token"])
    k = rope_ops(22, kbiased, True)
    canonical_k, canonical_v = kv_unpack(k), kv_unpack(v)
    mask = (np.arange(32)[:, None] > np.arange(32)[None, :]) | (np.arange(32)[:, None] >= valid)
    mask_value = np.where(mask, np.float32(-1e9), np.float32(0))
    ow = pad(w["attn_output.weight"], (1792, 1792))
    contexts, partials, probabilities = [], [], []
    for p, first in enumerate((25, 34)):
        q = queries[p]
        left, right, selected_v = [], [], []
        for h in range(7):
            kh = kv_head(p * 7 + h)
            for quarter in range(4):
                sl = slice(kh * 128 + quarter * 32, kh * 128 + (quarter + 1) * 32)
                left.append(canonical_k[sl].T)
                right.append(q[h * 128 + quarter * 32:h * 128 + (quarter + 1) * 32])
                selected_v.append(canonical_v[sl])
        selected_k = np.stack(left)
        dot = ar.dot(selected_k, np.stack(right))
        qkt = dot.reshape(7, 4, 32, 32).transpose(2, 3, 1, 0)
        qkt_slices = {sid: qkt[:, :, logical % 4, logical // 4] for logical, sid in enumerate(PHYSICAL)}
        out.emit(first, {"A": q, "B": k, "B'": k}, qkt, qkt_slices,
                 ["key", "query", "quarter", "local_head"], attention_pass=p,
                 selected_K_transposed=out.tensor(selected_k), head_selection=[kv_head(p * 7 + h) for h in range(7)])
        score = np.stack([reduce3(qkt[:, :, [g.index(s) for s in sorted(g)], h].transpose(2, 0, 1))
                          for h, g in enumerate(KV_GROUPS)], axis=-1)
        out.emit(first + 1, {"A": qkt, "B": zero}, score, head_slices(score), ["key", "query", "local_head"],
                 runtime_only_zero_slots=[1, 2, 3], local_storage_shape=[1, 1024, 4])
        scaled = fma(score, np.float32(128 ** -0.5), mask_value[..., None])
        out.emit(first + 2, {"A": score, "C": mask_value}, scaled, head_slices(scaled), ["key", "query", "local_head"], scale=float(np.float32(128 ** -0.5)))
        maximum = scaled.max(axis=0, keepdims=True)
        out.emit(first + 3, {"A": scaled}, maximum, head_slices(maximum), ["one", "query", "local_head"])
        shifted = np.float32(scaled - maximum)
        exp = np.array([ar.tables["Ex"](z) for z in shifted.flat], np.float32).reshape(shifted.shape)
        out.emit(first + 4, {"A": scaled, "B": maximum}, exp, head_slices(exp), ["key", "query", "local_head"])
        sums = reduce3(exp)
        reciprocal = np.array([ar.sfu.reciprocal(z, ar.tables["REC"]) for z in sums.flat], np.float32).reshape(1, 32, 7)
        out.emit(first + 5, {"A": exp}, reciprocal, head_slices(reciprocal), ["one", "query", "local_head"], denominator=out.tensor(sums))
        probability = half(mul(exp, reciprocal))
        out.emit(first + 6, {"A": exp, "B": reciprocal}, probability, head_slices(probability), ["key", "query", "local_head"])
        prob_batch = np.stack([probability[:, :, h] for h in range(7) for _ in range(4)])
        sv = half(ar.dot(np.stack(selected_v), prob_batch)).reshape(896, 32)
        out.emit(first + 7, {"A": probability, "B": v, "B'": v}, sv, feature_slices(sv), ["pass_channel", "token"], selected_V=out.tensor(np.stack(selected_v)))
        weight = ow[p * 896:(p + 1) * 896]
        projection = ar.ring(weight, sv)
        out.emit(first + 8, {"A": sv, "B": weight, "B'": weight}, projection,
                 feature_slices(projection), ["padded_hidden", "token"], attention_pass=p)
        contexts.append(sv)
        partials.append(projection)
        probabilities.append(probability)
    residual_a = np.float32(x + partials[0].astype(np.float32))
    out.emit(43, {"A": x, "B": partials[0]}, residual_a, feature_slices(residual_a), ["padded_hidden", "token"])
    residual = np.float32(residual_a + partials[1].astype(np.float32))
    out.emit(44, {"A": residual_a, "B": partials[1]}, residual, feature_slices(residual), ["padded_hidden", "token"])
    ff = norm(45, residual, pad(w["ffn_norm.weight"], (1792, 1)))
    gate_w, up_w = pad(w["ffn_gate.weight"], (1792, 8960)), pad(w["ffn_up.weight"], (1792, 8960))
    gate, up = ar.ring(gate_w, ff), ar.ring(up_w, ff)
    out.emit(49, {"A": ff, "B": gate_w, "B'": gate_w}, gate, feature_slices(gate), ["intermediate", "token"])
    out.emit(50, {"A": ff, "B": up_w, "B'": up_w}, up, feature_slices(up), ["intermediate", "token"])
    activated = np.array([ar.tables["SiLU"](z) for z in gate.flat], np.float32).reshape(gate.shape)
    out.emit(51, {"A": gate}, activated, feature_slices(activated), ["intermediate", "token"])
    product = half(mul(activated, up))
    out.emit(52, {"A": activated, "B": up}, product, feature_slices(product), ["intermediate", "token"])
    down_w = pad(w["ffn_down.weight"], (8960, 1792))
    down = ar.ring(down_w, product)
    out.emit(53, {"A": product, "B": down_w, "B'": down_w}, down, feature_slices(down), ["padded_hidden", "token"])
    final = np.float32(residual + down.astype(np.float32))
    out.emit(54, {"A": residual, "B": down}, final, feature_slices(final), ["padded_hidden", "token"])
    assert len(out.ops) == 55
    for array in (*queries, residual, final, *partials):
        begin = 640 if array is queries[1] else (1536 if array.shape[0] == 1792 else array.shape[0])
        assert np.count_nonzero(array[begin:]) == 0
    for probability in probabilities:
        assert np.count_nonzero(probability[mask]) == 0
    return dict(final=final, k=canonical_k, v=canonical_v, context=np.concatenate(contexts),
                probability=np.concatenate(probabilities, axis=2), residual=residual,
                silu_above_8=int((gate.astype(np.float32) >= 8).sum()))


def kv_hidden_slices(x):
    return {sid: x[(logical % 4) * 512:(logical % 4 + 1) * 512]
            for logical, sid in enumerate(PHYSICAL)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "golden_fullsize/valid32")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--rope", type=Path, default=DEFAULT_ROPE)
    parser.add_argument("--input", type=Path, default=HERE / "reference_input.npy")
    parser.add_argument("--valid-length", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runtime", type=Path, help="Use a separate, frozen numerical runtime without replacing the original snapshot")
    args = parser.parse_args()
    if not 1 <= args.valid_length <= 32 or args.threads < 1:
        raise ValueError("valid-length must be 1..32 and threads >= 1")
    if args.output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {args.output}")
    started = time.perf_counter()
    if args.runtime is None:
        runtime, runtime_records = snapshot_runtime()
    else:
        runtime = args.runtime.resolve()
        required = ['sa_dual_mac.dll','sa_dual_mac.cpp','sfu_bitexact_probe.py','SFU_Coeff.zip']
        assert all((runtime/name).is_file() for name in required)
        runtime_records = [dict(source=str(runtime/name),snapshot=name,sha256=sha(runtime/name)) for name in required]
        with zipfile.ZipFile(runtime/'SFU_Coeff.zip') as archive:
            for name in ('REC_SQRT','Ex','REC','SiLU'):
                source=REPO/f'model_execplan/config/SFU_Coeff/{name}.txt'
                assert archive.read(f'SFU_Coeff/{name}.txt')==source.read_bytes()
                runtime_records.append(dict(source=str(source),archive_member=f'SFU_Coeff/{name}.txt',sha256=sha(source)))
    ar = Arithmetic(runtime, args.threads)
    graph = json.loads((HERE / "prefill_fullsize.resolved.draft.json").read_text(encoding="utf-8"))
    w, weights_records = load_weights(args.weights)
    x = np.load(args.input, allow_pickle=False)
    if x.shape != (1536, 32) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Input must be a finite FP32 [1536,32] .npy")
    x = x.copy()
    x[:, args.valid_length:] = 0
    rope_paths = [args.rope / f"rope_neox_{kind}_float32_ne2_512.bin" for kind in ("cos", "sin")]
    cos, sin = [np.fromfile(p, np.float32).reshape(64, 512, order="F")[:, :32] for p in rope_paths]
    exporter = Exporter(args.output, graph)
    save(args.output / "status.json", dict(status="generating", RTL_executed=False))
    result = build_layer(w, x, cos, sin, args.valid_length, ar, exporter)
    reference = dense(w, x, cos, sin, args.valid_length)
    comparison = {name: metrics(reference[name], result[name][:reference[name].shape[0]])
                  for name in ("k", "v", "context", "residual", "final")}
    np.save(args.output / "input_hidden.npy", x, allow_pickle=False)
    np.save(args.output / "final_hidden_padded.npy", result["final"], allow_pickle=False)
    np.save(args.output / "final_hidden_real.npy", result["final"][:1536], allow_pickle=False)
    np.savez(args.output / "kv_cache.npz", k=result["k"].T.reshape(32, 2, 128), v=result["v"].T.reshape(32, 2, 128))
    for name in ("input_hidden.npy", "final_hidden_padded.npy", "final_hidden_real.npy", "kv_cache.npz"):
        path = args.output / name
        exporter.files[name] = dict(bytes=path.stat().st_size, sha256=sha(path))
    manifest = dict(schema="prefill.fullsize.logical-golden.v1", status="complete",
                    graph_sha256=sha(HERE / "prefill_fullsize.resolved.draft.json"),
                    input_source=dict(path=str(args.input), sha256=sha(args.input), invalid_query_input_columns_zeroed=True),
                    dimensions=graph["params"], valid_length=args.valid_length,
                    arithmetic_contract="SA integer dual-MAC; FP16 FTZ; FP32 three-chain/FMA reductions; selected SFU LUTs; FP32 residual",
                    RTL_executed=False, physical_stream_address_validation=False,
                    slice_outputs_are_pre_relayout=True, install_ready=False,
                    coefficient_archive_sha256=sha(runtime / "SFU_Coeff.zip"),
                    numerical_runtime=runtime_records, source_code_sha256=sha(__file__),
                    weights=weights_records, rope_sources=[dict(path=str(p), sha256=sha(p)) for p in rope_paths],
                    reference_reads=0, old_golden_reads=0, operators=exporter.ops,
                    file_count=len(exporter.files), bytes=sum(v["bytes"] for v in exporter.files.values()),
                    files=exporter.files, comparisons_to_analytic_numpy=comparison,
                    silu_inputs_at_or_above_8=result["silu_above_8"],
                    baseline_integrity=check_originals(), elapsed_seconds=time.perf_counter() - started)
    save(args.output / "manifest.json", manifest)
    save(args.output / "status.json", dict(status="complete", operator_count=55, slice_output_count=1540, RTL_executed=False))
    print(json.dumps({k: manifest[k] for k in ("status", "file_count", "bytes", "elapsed_seconds", "comparisons_to_analytic_numpy")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
