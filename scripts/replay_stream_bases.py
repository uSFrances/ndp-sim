"""Rebuild addressed execution plans from pre-generated bitstreams and replay effective stream bases."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXECPLAN_ROOT = REPO_ROOT / "compiler" / "execplan"
for _p in (EXECPLAN_ROOT / "src", REPO_ROOT / "oplib"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from execution_plan_generator.address_planner import AddressPlanner  # noqa: E402
from execution_plan_generator.config_stream_decoder import (  # noqa: E402
    _load_template_from_bitstream_file,
    decode_initial_register_state,
)
from execution_plan_generator.control_registers import (  # noqa: E402
    _load_operator_instance_mapping,
    compute_control_register_updates,
)
from execution_plan_generator.instruction_generator import InstructionGenerator  # noqa: E402
from execution_plan_generator.json_loader import load_execution_plan_json  # noqa: E402
from execution_plan_generator.output_writer import (  # noqa: E402
    write_input_with_baseaddr,
    write_install_manifest,
    write_instruction_op_outputs,
    write_instruction_outputs,
)
from execution_plan_generator.template_manager import OperatorTemplateManager  # noqa: E402


def _save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(graph_file: Path, output: Path, *, row_alignment: int = 1) -> dict:
    plan = load_execution_plan_json(graph_file)
    tm = OperatorTemplateManager()
    templates = tm.adjust_for_operator(plan)
    for op in plan.operators:
        folder = output / "config" / op.op_id
        decoded = decode_initial_register_state(
            _load_template_from_bitstream_file(
                {"bitstream_file": "parsed_bitstream.txt"},
                folder,
                tm._register_db,
            ),
            tm._register_db,
        )
        templates[op.op_id] = replace(
            templates[op.op_id],
            config_length=len(next(folder.glob("*bitstream_64b.bin")).read_text(encoding="utf-8").splitlines()),
            original_register_values=decoded.register_values,
            enabled_register_addresses=frozenset(decoded.enabled_register_addresses),
            config_bitstream_path=str(next(folder.glob("*bitstream_128b.bin"))),
            instance_mapping=_load_operator_instance_mapping(op.op_type, mapping_dir=folder),
        )
    addresses = AddressPlanner(row_alignment=row_alignment).plan(
        plan,
        config_lengths_by_op={k: v.config_length for k, v in templates.items()},
        sfu_config_lengths_by_op={k: v.sfu_config_length or 0 for k, v in templates.items()},
        sfu_types_by_op={k: v.config_sfu_type for k, v in templates.items() if v.config_sfu_type},
    )
    for op in plan.operators:
        template = templates[op.op_id]
        templates[op.op_id] = replace(
            template,
            address_plan=addresses,
            control_register_values=compute_control_register_updates(
                op,
                template,
                address_plan=addresses,
                instance_mapping=template.instance_mapping,
                rms_norm_eps=plan.rms_norm_eps,
            ),
        )
    encoder = InstructionGenerator()
    artifact = encoder.generate(plan, addresses, templates)
    assert artifact.metadata.get("unresolved_control_names", "") == "", artifact.metadata
    write_instruction_outputs(artifact, output)
    write_instruction_op_outputs(artifact, output)
    write_install_manifest(plan, addresses, templates, artifact, output)
    write_input_with_baseaddr(graph_file, plan, addresses, output)
    _save_json(output / "compile_metadata.json", artifact.metadata)

    # Replay actual ISA writes across all 28 slices so the recorded stream base_addr
    # and remapping reflect what executes on hardware rather than template defaults.
    config_by_address = {addresses.operator_config_base_addresses[o.op_id] >> 10: o for o in plan.operators}
    states: dict[int, dict[int, int]] = {sid: {} for sid in range(28)}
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
            config_path = output / "jsons" / f"{op.op_id}_{op.op_type}.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            review = json.loads((output / "config" / op.op_id / "mapping_review.json").read_text(encoding="utf-8"))
            stream_instances = {
                r["node"].split(".")[1]: r["resource"].replace("READ_STREAM", "rd_stream").replace("WRITE_STREAM", "wr_stream")
                for r in review["node_to_resource"]
                if r["node"].startswith("STREAM.")
            }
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
                    bases[stream] = dict(
                        target=node["target"],
                        base_addr=f"0x{base:08X}",
                        address_remapping=[(mapping >> (5 * j)) & 31 for j in range(26)],
                    )
                row["slices"][str(sid)] = bases
            effective.append(row)
    assert len(effective) == len(plan.operators), (len(effective), len(plan.operators))
    _save_json(output / "runtime_stream_bases.json", effective)
    _save_json(
        output / "address_assignments.json",
        {
            k: dict(
                base_address=v.base_address,
                per_slice_addresses=v.per_slice_addresses,
                size_bytes=v.size_bytes,
                shape=v.shape,
            )
            for k, v in addresses.assignments.items()
        },
    )
    summary = dict(commands=len(artifact.commands), operators=len(effective), metadata=artifact.metadata)
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_json", type=Path, help="Input program JSON path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Compiled output directory (defaults to artifacts/execplan/<graph_json.stem>)",
    )
    parser.add_argument(
        "--row-alignment",
        type=int,
        default=1,
        help="Optional DRAM cursor row alignment for AddressPlanner (default: 1)",
    )
    args = parser.parse_args()
    graph_file = args.graph_json.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (REPO_ROOT / "artifacts" / "execplan" / graph_file.stem)
    )
    build(graph_file, output_dir, row_alignment=args.row_alignment)


if __name__ == "__main__":
    main()
