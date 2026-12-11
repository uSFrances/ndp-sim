"""Derive a full-size logical Prefill graph without modifying its source package.

This produces a design artifact, not RTL configuration/bitstreams. Layout
bindings are explicit so the unmodified compiler is never a supported entry.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHYSICAL = [0, 2, 3, 1, 5, 4, 6, 7, 8, 10, 11, 9, 15, 14,
            12, 13, 16, 17, 19, 18, 20, 21, 23, 22, 26, 24, 25, 27]
KV_GROUPS = [PHYSICAL[h * 4:(h + 1) * 4] for h in range(7)]
FULL = dict(hidden_size=1536, hidden_size_padded=1792, intermediate_size=8960,
            num_attention_heads=12, num_attention_heads_padded=14,
            num_key_value_heads=2, head_dim=128, sequence_length=32,
            slice_per_head=4, used_slices=28, kv_padding_a=512,
            kv_padding_b=2048, attention_passes=2, heads_per_pass=7,
            pass_hidden_size=896, num_hidden_layers=1)


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def kv_head(global_head):
    return global_head // 6 if global_head < 12 else global_head % 2


def without_addresses(value):
    if isinstance(value, dict):
        return {k: without_addresses(v) for k, v in value.items() if k != "base_addr"}
    if isinstance(value, list):
        return [without_addresses(v) for v in value]
    return value


def make_graph(source):
    old = source["operators"]
    if len(old) != 40 or old[0]["type"] != "prefill_remote_summac_fp32MN_fp32MN":
        raise ValueError("Expected the 40-op layer0_bank2_fused_v2 baseline")
    ops, provenance, bindings = [], [], []

    def append(index, sources, stage, pass_index=None):
        op = without_addresses(copy.deepcopy(old[index]))
        op["id"] = f"op{len(ops)}"
        for port in op["inputs"].values():
            src = port["source"]
            if isinstance(src, str):
                port["source"] = sources[src]
        # Shared activation storage has 1792 channels; RMS divisor stays 1536.
        for spec in [*op["inputs"].values(), op["output"]]:
            spec["shape"] = [s.replace("hidden_size", "hidden_size_padded")
                             if isinstance(s, str) else s for s in spec["shape"]]
        if index in (1, 10, 31):
            op["inputs"]["A"]["shape"][0] = "hidden_size"
        if index == 4:
            for name in ("B", "B'"):
                op["inputs"][name]["shape"][2] = "pass_hidden_size//used_slices"
            op["output"]["shape"][2] = "pass_hidden_size//used_slices"
        if 5 <= index <= 8:
            for spec in [*op["inputs"].values(), op["output"]]:
                spec["shape"] = [s.replace("hidden_size_padded", "pass_hidden_size")
                                 if isinstance(s, str) else s for s in spec["shape"]]
        if index == 28:
            op["inputs"]["A"]["shape"][0] = "pass_hidden_size//used_slices"
            for name in ("B", "B'"):
                op["inputs"][name]["shape"][0] = "pass_hidden_size"
        provenance.append(dict(id=op["id"], baseline_id=old[index]["id"],
                               stage=stage, attention_pass=pass_index))
        ops.append(op)
        return op["id"]

    shared = {}
    for i in range(4):
        shared[f"op{i}"] = append(i, shared, "attention_rmsnorm")
    q_maps = []
    for p in range(2):
        mapping = dict(shared)
        for i in range(4, 9):
            mapping[f"op{i}"] = append(i, mapping, "q_projection_rope", p)
        q_maps.append(mapping)
    for i in range(9, 20):
        shared[f"op{i}"] = append(i, shared, "shared_kv")
    outputs = []
    for p in range(2):
        mapping = {**shared, **q_maps[p]}
        for i in range(20, 29):
            mapping[f"op{i}"] = append(i, mapping, "attention_output_partial", p)
            if i in (20, 27):
                bindings.append(dict(operator=mapping[f"op{i}"], ports=["B", "B'"],
                                     producer=shared["op19" if i == 20 else "op16"],
                                     kind="kv_head_subview", attention_pass=p,
                                     producer_channels_per_slice=64, consumer_channels_per_slice=32,
                                     kv_head_by_local_head=[kv_head(7 * p + h) for h in range(7)],
                                     requires_per_slice_base_and_producer_stride=True))
        outputs.append(mapping["op28"])
    first = append(29, {"op28": outputs[0]}, "residual_plus_partial_A")
    second = append(29, {"op28": outputs[1]}, "plus_partial_B")
    ops[-1]["inputs"]["A"]["source"] = first
    shared["op29"] = second
    for i in range(30, 40):
        shared[f"op{i}"] = append(i, shared, "ffn")
    assert len(ops) == 55
    return dict(
        artifact_kind="logical_study_not_rtl_package",
        status="requires_physical_layout_binding_and_RTL_validation",
        params=FULL, used_slices=28, operators=ops,
        generation_notes=dict(
            baseline_operator_count=40, operator_count=55,
            operator_provenance=provenance, real_heads_per_pass=[[0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11]],
            padded_heads=[12, 13], residual_added_once=True,
            inherited_bank_policy=True, inherited_qkt_four_slot_reduction=True,
            kv_column_order="quarter(4), kv_head(2), dimension_within_quarter(32)",
            kv_rope="preserve original physical xor3 routing with quarter-major KV columns",
            required_bindings=bindings,
            compile_entry="Do not pass this draft to unmodified model_execplan/main.py."))


def routes():
    rows = []
    for p in range(2):
        for local in range(7):
            h = p * 7 + local
            for quarter in range(4):
                rows.append(dict(attention_pass=p, local_head=local, global_head=h,
                                 padded=h >= 12, kv_head=kv_head(h), quarter=quarter,
                                 physical_slice=KV_GROUPS[local][quarter],
                                 producer_channel_start=kv_head(h) * 32,
                                 logical_kv_channel_start=kv_head(h) * 128 + quarter * 32))
    return rows


def check_originals():
    manifest = json.loads((HERE / "baseline_manifest.json").read_text(encoding="utf-8"))
    src = Path(manifest["source"])
    for root in (src, HERE / "baseline"):
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if actual != set(manifest["files"]):
            raise ValueError(f"File set changed in {root}")
        for rel, record in manifest["files"].items():
            path = root / rel
            if path.stat().st_size != record["size"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Baseline changed: {path}")
    return dict(original_files_verified=len(manifest["files"]), copied_files_verified=len(manifest["files"]), unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-originals", action="store_true")
    args = parser.parse_args()
    if args.check_originals:
        print(json.dumps(check_originals(), ensure_ascii=False))
        return
    source = json.loads((HERE / "baseline_program.json").read_text(encoding="utf-8"))
    graph = make_graph(source)
    save(HERE / "prefill_fullsize.draft.json", graph)
    save(HERE / "config_full.json", FULL)
    save(HERE / "head_routes.json", routes())
    # Numeric dimensions are separate from the symbolic source graph.
    resolved = copy.deepcopy(graph)
    for op in resolved["operators"]:
        for spec in [*op["inputs"].values(), op["output"]]:
            spec["shape"] = [eval(s, {"__builtins__": {}}, FULL) if isinstance(s, str) else s for s in spec["shape"]]
    save(HERE / "prefill_fullsize.resolved.draft.json", resolved)
    print(json.dumps(dict(operators=len(graph["operators"]), status=graph["status"])))


if __name__ == "__main__":
    main()
