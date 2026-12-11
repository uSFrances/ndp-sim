"""Derive the physical runtime graph from the saved logical study."""
from __future__ import annotations
import argparse
import json
from build_study import HERE, PHYSICAL, kv_head, save
from sv_v_layout import V_NATIVE_REMAP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-v7-v-layout', action='store_true',
                        help='Reproduce the preserved, failed v7 V interface only.')
    args = parser.parse_args()
    graph=json.loads((HERE/"prefill_fullsize.resolved.draft.json").read_text(encoding="utf-8"))
    graph["artifact_kind"]="fullsize_prefill_runtime_program"
    graph["status"]="candidate_requires_physical_and_RTL_validation"
    graph["generation_notes"]["native_compiler_extended_for_slice_offsets"]=True
    for op in graph["operators"]:
        if "B'" in op["inputs"]:
            op["inputs"]["B'"]["dtype"]="fp16"
    for index in (25,32,34,41):
        op=graph["operators"][index]
        offset=7 if index in (34,41) else 0
        for port in ("B","B'"):
            op["inputs"][port]["slice_byte_offsets"]=[2048*kv_head(offset+PHYSICAL.index(sid)//4) for sid in range(28)]
        op["kv_view_policy"]=dict(head1_offset_bytes=2048,consumer_extent_bytes=2048,producer_extent_bytes=4096,
            storage="FP16 producer N32 blocks; native per-head consumer strides retained")
    graph["operators"][44]["inputs"]["A"]["bank_interleave"]=2
    graph["operators"][44]["inputs"]["A"]["remapping"]=graph["operators"][43]["output"]["remapping"]
    # FP32 M8_N producer -> GA channel-major norm multiplication. The
    # channel-bit span grows with full-size N (64 / 512), unlike the draft.
    for index in (3,17,48):
        n=graph["operators"][index]["inputs"]["B"]["shape"][2]
        assert n & (n-1)==0
        bits=(n-1).bit_length()
        graph["operators"][index]["inputs"]["B"]["remapping"]=(
            [0]+list(range(3,bits+3))+[1,2]+list(range(bits+3,26)))
    # K bias expands the native N32 projection blocks into global M8_N64.
    graph['operators'][19]['output']['remapping']=[0,3,4,5,6,7,8,1,2]+list(range(9,26))
    # Bias emits N8_M. SV consumes native N8_K2_N4, per contiguous N32 head.
    graph['operators'][21]['output']['remapping']=(list(range(26))
        if args.legacy_v7_v_layout else V_NATIVE_REMAP)
    # K RoPE merge converts M8_N64 into the native N2_M32 consumer view.
    graph['operators'][24]['output']['remapping']=[0,6,7,1,2,3,4,5]+list(range(8,26))
    # Residual additions read two native N32 projection blocks as M8_N64.
    for index in (43,44,54):
        graph['operators'][index]['inputs']['B']['remapping']=[0,1,2,3,4,6,7,5]+list(range(8,26))
    save(HERE/"package_src/model_execplan/prefill_fullsize_v1.json",graph)


if __name__=="__main__": main()
