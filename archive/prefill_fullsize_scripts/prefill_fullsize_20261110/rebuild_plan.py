"""Rebuild addressed execution plans from the package-owned frozen bitstreams."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from dataclasses import replace

from build_study import HERE, save

ROOT = HERE / "package_src/model_execplan"
sys.path.insert(0, str(ROOT / "src"))
from execution_plan_generator.json_loader import load_execution_plan_json
from execution_plan_generator.template_manager import OperatorTemplateManager
from execution_plan_generator.address_planner import AddressPlanner
from execution_plan_generator.instruction_generator import InstructionGenerator
from execution_plan_generator.control_registers import compute_control_register_updates, _load_operator_instance_mapping
from execution_plan_generator.config_stream_decoder import _load_template_from_bitstream_file, decode_initial_register_state
from execution_plan_generator.output_writer import write_instruction_outputs, write_instruction_op_outputs, write_install_manifest, write_input_with_baseaddr


def build():
    graph_file = ROOT / "prefill_fullsize_v1.json"
    output = ROOT / "output/prefill_fullsize_v1"
    plan = load_execution_plan_json(graph_file)
    tm = OperatorTemplateManager()
    templates = tm.adjust_for_operator(plan)
    for op in plan.operators:
        folder = output / "config" / op.op_id
        decoded = decode_initial_register_state(_load_template_from_bitstream_file(
            {"bitstream_file": "parsed_bitstream.txt"}, folder, tm._register_db), tm._register_db)
        templates[op.op_id] = replace(templates[op.op_id],
            config_length=len(next(folder.glob("*bitstream_64b.bin")).read_text().splitlines()),
            original_register_values=decoded.register_values,
            enabled_register_addresses=frozenset(decoded.enabled_register_addresses),
            config_bitstream_path=str(next(folder.glob("*bitstream_128b.bin"))),
            instance_mapping=_load_operator_instance_mapping(op.op_type, mapping_dir=folder))
    addresses = AddressPlanner().plan(plan,
        config_lengths_by_op={k: v.config_length for k, v in templates.items()},
        sfu_config_lengths_by_op={k: v.sfu_config_length or 0 for k, v in templates.items()},
        sfu_types_by_op={k: v.config_sfu_type for k, v in templates.items() if v.config_sfu_type})
    for op in plan.operators:
        template = templates[op.op_id]
        templates[op.op_id] = replace(template, address_plan=addresses,
            control_register_values=compute_control_register_updates(op, template,
                address_plan=addresses, instance_mapping=template.instance_mapping))
    encoder = InstructionGenerator()
    artifact = encoder.generate(plan, addresses, templates)
    assert artifact.metadata["unresolved_control_names"] == "", artifact.metadata
    write_instruction_outputs(artifact, output)
    write_instruction_op_outputs(artifact, output)
    write_install_manifest(plan, addresses, templates, artifact, output)
    write_input_with_baseaddr(graph_file, plan, addresses, output)
    save(output / "compile_metadata.json", artifact.metadata)

    # Replay actual ISA writes, rather than assuming the template base is the
    # runtime base. Server MSE remaps the offset, then adds this physical base.
    config_by_address = {addresses.operator_config_base_addresses[o.op_id] >> 10: o for o in plan.operators}
    states = {sid: {} for sid in range(28)}
    effective = []
    for command in artifact.commands:
        opcode = command & 7
        if opcode == 0 and not command & (1 << 31):
            op = config_by_address[(command >> 34) & ((1 << 22) - 1)]
            template = templates[op.op_id]
            mask = (command >> 3) & ((1 << 28) - 1)
            values = {k: v for k, v in template.original_register_values.items() if k in template.enabled_register_addresses}
            for sid in range(28):
                if mask & (1 << sid):
                    states[sid].update(values)
        elif opcode == 4:
            sid = (command >> 3) & 31
            states[sid][(command >> 18) & 0x3FFF] = command >> 32
        elif opcode == 5:
            op = plan.operators[len(effective)]
            template = templates[op.op_id]
            config_path = output / "jsons" / f"{op.op_id}_{op.op_type}.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            review = json.loads((output / "config" / op.op_id / "mapping_review.json").read_text(encoding="utf-8"))
            stream_instances = {r["node"].split(".")[1]: r["resource"].replace("READ_STREAM", "rd_stream").replace("WRITE_STREAM", "wr_stream")
                                for r in review["node_to_resource"] if r["node"].startswith("STREAM.")}
            row = dict(id=op.op_id, type=op.op_type, slices={})
            for sid in range(28):
                bases = {}
                for stream, node in config["stream_engine"].items():
                    field = f"{stream_instances[stream]}.stream_engine.stream.base_addr"
                    base = encoder._extract_field_value_from_original(field, states[sid])
                    assert base is not None, (op.op_id, sid, stream)
                    mapping_field = field.removesuffix("base_addr") + "address_remapping"
                    mapping = encoder._extract_field_value_from_original(mapping_field, states[sid])
                    assert mapping is not None, (op.op_id, sid, mapping_field)
                    bases[stream] = dict(target=node["target"], base_addr=f"0x{base:08X}",
                        address_remapping=[(mapping >> (5 * j)) & 31 for j in range(26)])
                row["slices"][str(sid)] = bases
            effective.append(row)
    assert len(effective) == 55
    save(output / "runtime_stream_bases.json", effective)
    save(output / "address_assignments.json", {k: dict(base_address=v.base_address, per_slice_addresses=v.per_slice_addresses,
         size_bytes=v.size_bytes, shape=v.shape) for k, v in addresses.assignments.items()})
    print(json.dumps(dict(commands=len(artifact.commands), metadata=artifact.metadata)))


if __name__ == "__main__":
    build()
