"""Install real external operands and packed D references into a new package.

The loading manifest never includes computed activations or valid golden D.
Only the unused three QKT slots are initialized. Server paths stay inside
the requested new cfg_pkg child; simulation must run with that child as cwd.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np

from build_study import HERE, PHYSICAL, KV_GROUPS, save
from generate_golden import RING28, RING4
from sv_v_layout import native_v_d, V_NATIVE_LAYOUT, V_NATIVE_REMAP

sys.path.insert(0, r"D:\resnets\NDPFuncModel-main-1")
import special_gemm as layouts

BANK = 0x00800000


def read_tensor(root, spec):
    raw = (root / spec["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Corrupt logical tensor: {spec['path']}")
    return np.frombuffer(raw, dtype=spec["dtype"]).reshape(spec["shape"], order="F")


def m8n(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return a.copy()
    n, m = a.shape
    assert m % 8 == 0
    return a.reshape(n, m // 8, 8).transpose(1, 0, 2).reshape(-1)


def ring_a(a):
    return layouts._relayout(a, {"K": a.shape[0], "L": 32}, ("K", "L"), (("L", 8), ("K", 2), ("L", 4)))


def ring_d(a, v_projection=False):
    suffix = (("N", 8), ("L", 4), ("L", 8), ("N", 4)) if v_projection else (("L", 8), ("N", 4), ("N", 8), ("L", 4))
    return layouts._relayout(a, {"N": a.shape[0], "L": 32}, ("N", "L"), suffix)


def v_d(a):
    # V bias writeback: channel8 first, tokens next, channel-block last.
    return a.reshape(a.shape[0] // 8, 8, 32).transpose(0, 2, 1).reshape(-1)


def blocked64(a):
    # Native FFN writeback keeps five independent N64 M8_N blocks. SiLU
    # preserves this order; the existing product converts it into ringA.
    assert a.shape[0] % 64 == 0
    return np.concatenate([m8n(a[i:i + 64]) for i in range(0, len(a), 64)])


def pack_output(index, a, *, native_v=False):
    if index in (49, 50, 51):
        return blocked64(a)
    if a.dtype == np.float32:
        return m8n(a)
    if index in (4, 9, 18, 33, 42, 53):
        return ring_d(a)
    if index == 20:
        return ring_d(a, True)
    if index == 21:
        return native_v_d(a) if native_v else v_d(a)
    return ring_a(a)


def weight_slice(a, logical, kv):
    count, order = (4, RING4) if kv else (28, RING28)
    k, n = a.shape
    sk, sn = k // count, n // count
    logical %= count
    start = order.index(logical)
    traversal = order[start:] + order[:start]
    indices = np.arange(k).reshape(count, sk // 2, 2)[traversal].transpose(1, 0, 2).reshape(-1)
    block = a[indices, logical * sn:(logical + 1) * sn]
    return layouts._relayout(block, {"K": k, "N": sn}, ("K", "N"), (("N", 8), ("K", 2), ("N", 4)))


def operand(index, port, value, sid):
    logical = PHYSICAL.index(sid)
    if port in ("B", "B'") and index in (4, 9, 18, 20, 33, 42, 49, 50, 53):
        return weight_slice(value, logical, index in (18, 20))
    if port == "B" and index in (0, 14, 26, 35, 45):
        # The broadcast stream requests two 128-bit words from its primary
        # bank. Interleaving therefore needs 16 fp32 identities in total.
        return np.ones(16, np.float32)
    if value.ndim == 1 or value.shape[1] == 1:
        vector = value.reshape(-1)
        count = 4 if index in (17, 19, 21) else 28
        chunk = vector.size // count
        which = logical % count
        return vector[which * chunk:(which + 1) * chunk].copy()
    if value.shape == (32, 32):
        return m8n(value)
    count = 4 if index in (14, 16, 17, 22, 23) else 28
    chunk = value.shape[0] // count
    which = logical % count
    return m8n(value[which * chunk:(which + 1) * chunk])


def emit_binary_text(path, data):
    raw = np.asarray(data).astype(data.dtype.newbyteorder("<"), copy=False).tobytes()
    raw += bytes((-len(raw)) % 16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{int.from_bytes(raw[i:i + 16], 'little'):0128b}\n" for i in range(0, len(raw), 16)), encoding="ascii", newline="\n")
    return len(raw)


def parse_base(value):
    return int(value.replace("_", ""), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, default=HERE / "package_src/model_execplan/output/prefill_fullsize_v1")
    parser.add_argument("--golden", type=Path, default=HERE / "golden_fullsize/valid32")
    parser.add_argument("--name", default="prefill_fullsize_20261111")
    parser.add_argument("--output", type=Path, default=HERE / "packages/prefill_fullsize_20261111")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("Invalid server package basename")
    if args.output.exists():
        raise FileExistsError(f"Protect existing package: {args.output}")
    shutil.copytree(args.compiled, args.output)
    package = args.output
    graph_path = package / "prefill_fullsize_v1_withbaseaddr.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    v_mapping = graph['operators'][21]['output']['remapping']
    assert v_mapping in (list(range(26)), V_NATIVE_REMAP), v_mapping
    native_v = v_mapping == V_NATIVE_REMAP
    golden = json.loads((args.golden / "manifest.json").read_text(encoding="utf-8"))
    sca = json.loads((package / "sca_cfg.json").read_text(encoding="utf-8"))
    sca_d = json.loads((package / "sca_cfg_D.json").read_text(encoding="utf-8"))
    # Generated manifests have only external matrix inputs. Never expand them
    # from the debug input registry, which also holds computed activations.
    inputs, outputs, initialized_bytes = 0, 0, 0
    for index, op in enumerate(graph["operators"]):
        gold = golden["operators"][index]
        for port, desc in op["inputs"].items():
            if port == "B'" or not isinstance(desc["source"], dict) or desc["source"].get("type") != "external":
                continue
            value = read_tensor(args.golden, gold["inputs"][port])
            ilv = desc.get("bank_interleave", 1)
            for sid in range(28):
                data = operand(index, port, value, sid)
                # Runtime broadcast identities differ from the unused scalar
                # placeholder in the mathematical golden API.
                words = data.reshape(-1).view(np.uint8).reshape(-1, 16)
                folder = package / f"install/op{index}/slice{sid:02d}"
                emit_binary_text(folder / f"matrix_{port}_linearized_128bit.txt", data)
                for bank in range(ilv):
                    suffix = "" if ilv == 1 else f"_{bank}"
                    name = f"op{index}_matrix{port}_slice{sid}{suffix}"
                    assert name in sca
                    bank_bytes = words[bank::ilv].copy().reshape(-1)
                    emit_binary_text(folder / f"matrix_{port}_linearized_128bit{suffix}.txt", bank_bytes)
                    initialized_bytes += bank_bytes.size
                    inputs += 1
        for item in gold["slice_outputs"]:
            sid = item["slice"]
            a = read_tensor(args.golden, item)
            packed = pack_output(index, a, native_v=native_v)
            if index in (25, 34):
                packed = np.concatenate((packed, np.zeros(packed.size * 3, np.float32)))
            ilv = op["output"].get("bank_interleave", 1)
            folder = package / f"install/op{index}/slice{sid:02d}"
            emit_binary_text(folder / "matrix_D_linearized_128bit.txt", packed)
            (folder / "matrix_D_linearized_128bit.bin").write_bytes(packed.astype(packed.dtype.newbyteorder("<")).tobytes())
            words = packed.reshape(-1).view(np.uint8).reshape(-1, 16)
            for bank in range(ilv):
                suffix = "" if ilv == 1 else f"_{bank}"
                name = f"op{index}_matrixD_slice{sid}{suffix}"
                assert name in sca_d
                bank_bytes = words[bank::ilv].copy().reshape(-1)
                emit_binary_text(folder / f"matrix_D_linearized_128bit{suffix}.txt", bank_bytes)
                assert sca_d[name]["length"] * 16 == bank_bytes.size
                sca_d[name]["path"] = f"output/attempt01/op{index}/slice{sid:02d}/matrix_D_linearized_128bit{suffix}.txt"
                outputs += 1
            if index in (25, 34):
                # One slot is calculated by QKT; zero only the other three.
                for bank in range(ilv):
                    name = f"op{index}_matrixD_slice{sid}_{bank}"
                    base = parse_base(sca_d[name]["base_addr"]) + 4096 // ilv
                    path = folder / f"matrix_D_zero_tail_{bank}.txt"
                    zeros = np.zeros(3072 // ilv, np.float32)
                    emit_binary_text(path, zeros)
                    sca[f"op{index}_matrixD_zero_tail_slice{sid}_{bank}"] = dict(base_addr=f"0x{base:08X}", path=path.relative_to(package).as_posix())
    for entry in sca.values():
        if isinstance(entry, dict) and "path" in entry:
            if not (package / entry["path"]).is_file():
                raise FileNotFoundError(package / entry["path"])
    save(package / "sca_cfg.local.json", sca)
    save(package / "sca_cfg_D.local.json", sca_d)
    remote = f"/home/panqs/ndp/NDP_bak/install/cfg_pkg/{args.name}"
    for data in (sca, sca_d):
        for entry in data.values():
            if isinstance(entry, dict) and "path" in entry:
                entry["path"] = remote + "/" + entry["path"]
    save(package / "sca_cfg.json", sca)
    save(package / "sca_cfg_D.json", sca_d)
    meta = dict(status="candidate_for_address_validation", package_name=args.name, remote_root=remote,
                physical_V_layout=V_NATIVE_LAYOUT if native_v else 'legacy_v7_N8_M',
                operator_count=55, input_load_entries=inputs, output_read_entries=outputs,
                initialized_matrix_bytes=initialized_bytes,
                internal_activation_preloads=0, golden_D_runtime_preloads=0,
                qkt_zero_tail_initialization=True,
                kv_head1_byte_offset=2048,
                physical_outputs_validated=False, RTL_executed=False,
                working_directory_must_be=remote,
                server_outside_package_mutations_permitted=False,
                golden_manifest_sha256=hashlib.sha256((args.golden / "manifest.json").read_bytes()).hexdigest())
    save(package / "package_record.json", meta)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
