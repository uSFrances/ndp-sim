"""Hardware contract auditor for generalized Prefill & Decode program JSONs.

Performs static graph/ISA verification, bit-level AG ``remapping`` simulation
(``phys_bit[p] = log_bit[remap[p]]``), compiler control-register constraint
checks, and ``AddressPlanner`` 6144-row DRAM capacity checks without executing RTL.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from frontend.paths import ensure_sys_path
from frontend.program_gen.prefill import (
    _BROADCAST_STAGES,
    _ID_REMAP,
    _ILV2_REMAP,
    MAX_RING_GEMM_BK,
    V_NATIVE_LAYOUT,
    V_NATIVE_REMAP,
    ffn_gemm_out_remap,
    ffn_glu_out_remap,
    k_rope_merge_remap,
    n32_blocks_to_m8n_remap,
)

ensure_sys_path()
from execution_plan_generator.address_planner import AddressPlanner  # noqa: E402
from execution_plan_generator.control_registers import SUPPORTED_N2N_RING_SIZES  # noqa: E402
from execution_plan_generator.errors import ExecutionPlanError  # noqa: E402
from execution_plan_generator.json_loader import load_execution_plan_json  # noqa: E402
from execution_plan_generator.models import ExecutionPlanInput  # noqa: E402


class ContractAuditError(ValueError):
    """Raised when ``audit_program(..., raise_on_error=True)`` detects violations."""


MAX_DECODE_RING_GEMV_BK = (1 << 20) // 8 - 1  # rd_stream1/2 dim_stride port2 = b_k * 8 (< 2^20)


def apply_ag_remapping(addr: int, remap: Sequence[int]) -> int:
    """Apply AG 26-bit address remapping (``phys_bit[p] = log_bit[remap[p]]``)."""
    if len(remap) != 26:
        raise ValueError(f"remapping must contain 26 entries, got {len(remap)}")
    out = addr & ~((1 << 26) - 1)
    for p, src_bit in enumerate(remap):
        out |= ((addr >> int(src_bit)) & 1) << p
    return out


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_remap_bijection(
    op_id: str,
    port_label: str,
    remap: Any,
    errors: list[str],
) -> list[int] | None:
    if remap is None:
        return None
    if not isinstance(remap, list) or len(remap) != 26:
        errors.append(f"{op_id}.{port_label}: remapping must be a 26-element list, got {type(remap).__name__}")
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 25 for v in remap):
        errors.append(f"{op_id}.{port_label}: remapping entries must be integers in [0, 25]")
        return None
    if len(set(remap)) != 26:
        errors.append(f"{op_id}.{port_label}: remapping must be a bijection of 0..25 (duplicate bit index)")
        return None
    return [int(v) for v in remap]


def _load_resolved_plan(program: Mapping[str, Any]) -> ExecutionPlanInput:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "program.json"
        tmp_path.write_text(json.dumps(program), encoding="utf-8")
        return load_execution_plan_json(tmp_path)


def _check_address_planner_fit(ep: ExecutionPlanInput) -> dict[str, Any]:
    """Run compiler ``AddressPlanner`` on *ep* to verify 6144-row DRAM capacity."""
    planner = AddressPlanner()
    plan = planner.plan(ep)

    tensor_ilv: dict[str, int] = {}
    for op in ep.operators:
        for nm, tensor in op.inputs.items():
            tn = plan.operator_io_to_tensor.get(f"{op.op_id}.input.{nm}")
            if tn:
                tensor_ilv[tn] = max(tensor_ilv.get(tn, 1), tensor.bank_interleave or 1)
        tn_out = plan.operator_io_to_tensor.get(f"{op.op_id}.output")
        if tn_out:
            tensor_ilv[tn_out] = max(tensor_ilv.get(tn_out, 1), op.output.bank_interleave or 1)

    max_bank_row: dict[int, int] = {b: 0 for b in range(planner.MAX_BANKS)}
    total_bytes = 0
    for tn, assign in plan.assignments.items():
        ilv = tensor_ilv.get(tn, 1)
        total_bytes += int(assign.size_bytes)
        addr = int(assign.base_address)
        b0 = (addr >> 23) & 0x3
        start_row = (addr >> 10) & 0x1FFF
        col = (addr >> 4) & 0x3F
        per_bank_bytes = (int(assign.size_bytes) + ilv - 1) // ilv
        end_linear_cols = col + (per_bank_bytes + planner.WORD_BYTES - 1) // planner.WORD_BYTES
        rows_spanned = (end_linear_cols + planner.MAX_COLS - 1) // planner.MAX_COLS
        end_row = start_row + max(rows_spanned - 1, 0)
        for b in range(b0, min(planner.MAX_BANKS, b0 + ilv)):
            if end_row > max_bank_row[b]:
                max_bank_row[b] = end_row

    peak_row = max(max_bank_row.values(), default=0)
    return {
        "fits": True,
        "max_rows_limit": planner.MAX_ROWS,
        "peak_row_used": peak_row,
        "dram_utilization_pct": round(100.0 * (peak_row + 1) / planner.MAX_ROWS, 2),
        "bank_peak_rows": {str(k): v for k, v in max_bank_row.items()},
        "assigned_tensors": len(plan.assignments),
        "total_assigned_bytes": total_bytes,
    }


def _check_shape_tuple(op_id: str, label: str, shape: Any, errors: list[str]) -> tuple[int, int, int] | None:
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        errors.append(f"{op_id}.{label}: invalid 3D shape {shape!r}")
        return None
    if not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape):
        errors.append(f"{op_id}.{label}: shape must have positive ints, got {shape!r}")
        return None
    return (int(shape[0]), int(shape[1]), int(shape[2]))


def _audit_n32_blocks_to_m8n(
    op_id: str,
    remap: list[int],
    channels: int,
    seq: int,
    errors: list[str],
    warnings: list[str],
) -> None:
    expected = n32_blocks_to_m8n_remap(channels, seq)
    if remap != expected:
        errors.append(
            f"{op_id}.in.B: remapping {remap[:10]}... != expected n32_blocks_to_m8n({channels}, {seq}) {expected[:10]}..."
        )
        return

    num_m8 = seq // 8
    num_n32 = channels // 32
    if not (_is_power_of_two(num_m8) and _is_power_of_two(num_n32)):
        warnings.append(
            f"{op_id}.in.B: non-pow2 block counts (num_m8={num_m8}, num_n32={num_n32}); bit-level bijection bypassed"
        )
        return

    # Each M8 x N32 fp16 block occupies 32 16B-words aligned at bit 5 in M8N word order.
    # Verify AG maps consumer logical (m8, n32) block index -> producer physical (n32, m8) block index.
    for m8 in range(min(num_m8, 16)):
        for n32 in range(min(num_n32, 16)):
            logical_blk = (m8 * num_n32 + n32) << 5
            phys_blk = apply_ag_remapping(logical_blk, remap) >> 5
            expected_phys = n32 * num_m8 + m8
            if phys_blk != expected_phys:
                errors.append(
                    f"{op_id}.in.B: bit-level AG simulation failed for (m8={m8}, n32={n32}): "
                    f"got phys block {phys_blk}, expected {expected_phys}"
                )
                return


def _audit_resolved_shapes_and_ops(
    program: Mapping[str, Any],
) -> tuple[ExecutionPlanInput | None, dict[str, Any]]:
    """Use the compiler JSON loader so symbolic shape expressions resolve identically to ExecPlan."""
    ep: ExecutionPlanInput | None = None
    try:
        ep = _load_resolved_plan(program)
        return ep, {spec.op_id: spec for spec in ep.operators}
    except Exception as exc:
        return None, {"_load_error": str(exc)}


def audit_prefill_program(
    program: Mapping[str, Any],
    *,
    check_address_plan: bool = True,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Audit a Prefill program JSON dict for ISA, bank interleave, AG remapping, and DRAM row contracts."""
    errors: list[str] = []
    warnings: list[str] = []
    ops = program.get("operators", [])
    if not isinstance(ops, list) or not ops:
        errors.append("Program contains no operators")
        ops = []

    used_slices = int(program.get("used_slices", 28))
    if used_slices != 28:
        errors.append(f"Prefill hardware requires used_slices=28, got {used_slices}")

    ep, resolved_map = _audit_resolved_shapes_and_ops(program)
    if "_load_error" in resolved_map:
        errors.append(f"Compiler json_loader failed: {resolved_map['_load_error']}")
        resolved_map = {}

    gen_notes = program.get("generation_notes", {})
    provenance = gen_notes.get("operator_provenance", [])
    prov_by_id = {entry["id"]: entry for entry in provenance if isinstance(entry, dict) and "id" in entry}
    v_layout = str(gen_notes.get("v_layout", V_NATIVE_LAYOUT))
    seq_len = int(program.get("params", {}).get("sequence_length", 0))

    by_id: dict[str, Mapping[str, Any]] = {}
    remapping_checked = 0
    ring_ops_checked = 0
    qkt_sum_checked = 0

    for op in ops:
        op_id = str(op.get("id", "<missing>"))
        op_type = str(op.get("type", "<missing>"))
        if op_id in by_id:
            errors.append(f"Duplicate operator id {op_id}")
        by_id[op_id] = op
        prov = prov_by_id.get(op_id, {})
        stage = str(prov.get("stage", ""))
        spec = resolved_map.get(op_id)

        out_spec = op.get("output", {})
        out_shape = _check_shape_tuple(
            op_id, "output", spec.output.shape if spec is not None else out_spec.get("shape"), errors
        )
        out_bi = int(out_spec.get("bank_interleave", 1))
        if out_bi not in (1, 2):
            errors.append(f"{op_id}.output: invalid bank_interleave={out_bi}")
        out_remap = _validate_remap_bijection(op_id, "output", out_spec.get("remapping"), errors)
        if out_remap is not None:
            remapping_checked += 1
            if out_bi == 2 and out_remap == _ID_REMAP:
                errors.append(f"{op_id}.output: bank_interleave=2 cannot use identity remapping")

        # Stage-driven output AG remapping checks
        if out_remap is not None and out_shape is not None:
            if stage == "v_bias":
                expected_v = V_NATIVE_REMAP if v_layout == V_NATIVE_LAYOUT else _ID_REMAP
                if out_remap != expected_v:
                    errors.append(f"{op_id}.output (v_bias): remapping mismatch for v_layout={v_layout}")
            elif stage == "k_rope_merge" and seq_len > 0:
                exp_km = k_rope_merge_remap(out_shape[2], seq_len)
                if out_remap != exp_km:
                    errors.append(
                        f"{op_id}.output (k_rope_merge): remapping mismatch vs k_rope_merge_remap({out_shape[2]}, {seq_len})"
                    )
            elif stage in ("ffn_gate", "ffn_up") and out_spec.get("remapping") is not None:
                tile_slice = int(prov.get("ffn_tile_width", out_shape[2] * used_slices)) // used_slices
                exp_fg = ffn_gemm_out_remap(tile_slice)
                if out_remap != exp_fg:
                    errors.append(
                        f"{op_id}.output ({stage}): remapping mismatch vs ffn_gemm_out_remap({tile_slice})"
                    )
            elif stage == "ffn_glu" and out_spec.get("remapping") is not None:
                exp_glu = ffn_glu_out_remap(out_shape[2])
                if out_remap != exp_glu:
                    errors.append(f"{op_id}.output (ffn_glu): remapping mismatch vs ffn_glu_out_remap({out_shape[2]})")

        # Inputs, wiring, bank_interleave, and AG remapping
        inputs = op.get("inputs", {})
        in_shapes: dict[str, tuple[int, int, int] | None] = {}
        for port_name, port in inputs.items():
            resolved_in = spec.inputs.get(port_name).shape if (spec is not None and port_name in spec.inputs) else port.get("shape")
            in_shape = _check_shape_tuple(op_id, f"in.{port_name}", resolved_in, errors)
            in_shapes[port_name] = in_shape
            in_bi = int(port.get("bank_interleave", 1))
            if in_bi not in (1, 2):
                errors.append(f"{op_id}.in.{port_name}: invalid bank_interleave={in_bi}")
            if port_name == "B'" and port.get("dtype") != "fp16":
                errors.append(f"{op_id}.in.B': must declare dtype='fp16'")

            src = port.get("source")
            if isinstance(src, str):
                if src not in by_id:
                    errors.append(f"{op_id}.in.{port_name}: references non-preceding op {src}")
                else:
                    is_broadcast = stage in _BROADCAST_STAGES and port_name == "B"
                    if not is_broadcast:
                        src_bi = int(by_id[src]["output"].get("bank_interleave", 1))
                        if in_bi != src_bi:
                            errors.append(
                                f"bank_interleave mismatch on edge {src} (out={src_bi}) -> {op_id}.{port_name} (in={in_bi})"
                            )
            offsets = port.get("slice_byte_offsets")
            if offsets is not None:
                if not isinstance(offsets, list) or len(offsets) != used_slices or not all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 0 and x % 16 == 0 for x in offsets
                ):
                    errors.append(f"{op_id}.in.{port_name}: invalid slice_byte_offsets")

            in_remap = _validate_remap_bijection(op_id, f"in.{port_name}", port.get("remapping"), errors)
            if in_remap is not None:
                remapping_checked += 1
                if in_bi == 2 and in_remap == _ID_REMAP and stage not in ("ffn_residual_add",):
                    errors.append(f"{op_id}.in.{port_name}: bank_interleave=2 cannot use identity remapping")
                elif in_bi == 2 and port.get("remapping") == _ILV2_REMAP:
                    if apply_ag_remapping(1, in_remap) != (1 << 19):
                        errors.append(f"{op_id}.in.{port_name}: _ILV2 bit-level check failed at bit 0 -> bit 19")

            if in_remap is not None and in_shape is not None:
                if stage == "ffn_residual_add" and port_name == "B":
                    _audit_n32_blocks_to_m8n(op_id, in_remap, in_shape[2], in_shape[1], errors, warnings)

        # Operator ISA & compiler register limits (derived from control_registers.py)
        a_sh = in_shapes.get("A")
        b_sh = in_shapes.get("B")
        if op_type in ("prefill_gemm_ring_4slice", "prefill_gemm_ring_4slice_fp16", "prefill_gemm_ring"):
            ring_ops_checked += 1
            if a_sh and b_sh:
                a_k, a_m, _ = a_sh
                b_k, _, b_n = b_sh
                if b_k > MAX_RING_GEMM_BK:
                    errors.append(f"{op_id}: b_k={b_k} exceeds MAX_RING_GEMM_BK={MAX_RING_GEMM_BK}")
                if a_m % 32 != 0 or b_n % 32 != 0 or a_k % 2 != 0 or b_k % 4 != 0:
                    errors.append(f"{op_id}: ring GEMM divisibility failed for A={a_sh}, B={b_sh}")
                if a_k <= 0 or b_k % a_k != 0 or (b_k // a_k) not in SUPPORTED_N2N_RING_SIZES:
                    errors.append(f"{op_id}: invalid ring ratio b_k={b_k}, a_k={a_k}")
        elif op_type == "prefill_gemm_local_qkt":
            if a_sh and b_sh:
                a_m, _, a_k = a_sh
                _, b_n, _ = b_sh
                if a_m % 32 != 0 or b_n % 32 != 0 or a_k % 4 != 0:
                    errors.append(f"{op_id}: prefill_gemm_local_qkt divisibility failed for A={a_sh}, B={b_sh}")
        elif op_type == "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN":
            qkt_sum_checked += 1
            if a_sh:
                _, a_m, a_n = a_sh
                if a_m % 8 != 0 or a_n != 4:
                    errors.append(
                        f"{op_id}: prefill_remote_sum_qkt_4slice requires a_m % 8 == 0 and a_n == 4, got A={a_sh}"
                    )

    addr_info: dict[str, Any] = {"checked": False}
    if check_address_plan and ep is not None and not errors:
        try:
            addr_info = {"checked": True, **_check_address_planner_fit(ep)}
        except (ExecutionPlanError, Exception) as exc:
            addr_info = {"checked": True, "fits": False, "error": str(exc)}
            errors.append(f"AddressPlanner check failed: {exc}")

    report = {
        "schema": "ndp.contract-audit.v1",
        "mode": "prefill",
        "RTL_executed": False,
        "ok": len(errors) == 0,
        "operator_count": len(ops),
        "checks": {
            "remapping_bijections_verified": remapping_checked,
            "ring_gemm_ops_verified": ring_ops_checked,
            "qkt_remote_sum_ops_verified": qkt_sum_checked,
        },
        "address_plan": addr_info,
        "errors": errors,
        "warnings": warnings,
    }
    if raise_on_error and errors:
        raise ContractAuditError(f"Prefill contract audit failed with {len(errors)} error(s): {errors[0]}")
    return report


def audit_decode_program(
    program: Mapping[str, Any],
    *,
    check_address_plan: bool = True,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Audit a Decode program JSON dict for ISA, bank_interleave parity, ring ratio, and DRAM row contracts."""
    errors: list[str] = []
    warnings: list[str] = []
    ops = program.get("operators", [])
    if not isinstance(ops, list) or not ops:
        errors.append("Program contains no operators")
        ops = []

    used_slices = int(program.get("used_slices", 28))
    if used_slices != 28:
        errors.append(f"Decode hardware requires used_slices=28, got {used_slices}")

    ep, resolved_map = _audit_resolved_shapes_and_ops(program)
    if "_load_error" in resolved_map:
        errors.append(f"Compiler json_loader failed: {resolved_map['_load_error']}")
        resolved_map = {}

    by_id: dict[str, Mapping[str, Any]] = {}
    remapping_checked = 0
    ring_gemv_checked = 0
    ilv2_edges = 0

    for op in ops:
        op_id = str(op.get("id", "<missing>"))
        op_type = str(op.get("type", "<missing>"))
        if op_id in by_id:
            errors.append(f"Duplicate operator id {op_id}")
        by_id[op_id] = op
        spec = resolved_map.get(op_id)

        out_spec = op.get("output", {})
        _check_shape_tuple(op_id, "output", spec.output.shape if spec is not None else out_spec.get("shape"), errors)
        out_bi = int(out_spec.get("bank_interleave", 1))
        if out_bi not in (1, 2, 4):
            errors.append(f"{op_id}.output: invalid bank_interleave={out_bi}")
        if _validate_remap_bijection(op_id, "output", out_spec.get("remapping"), errors) is not None:
            remapping_checked += 1

        inputs = op.get("inputs", {})
        in_shapes: dict[str, tuple[int, int, int] | None] = {}
        for port_name, port in inputs.items():
            resolved_in = spec.inputs.get(port_name).shape if (spec is not None and port_name in spec.inputs) else port.get("shape")
            in_shapes[port_name] = _check_shape_tuple(op_id, f"in.{port_name}", resolved_in, errors)
            in_bi = int(port.get("bank_interleave", 1))
            if in_bi not in (1, 2, 4):
                errors.append(f"{op_id}.in.{port_name}: invalid bank_interleave={in_bi}")
            if port_name == "B'" and port.get("dtype") != "fp16":
                errors.append(f"{op_id}.in.B': must declare dtype='fp16'")
            if _validate_remap_bijection(op_id, f"in.{port_name}", port.get("remapping"), errors) is not None:
                remapping_checked += 1

            src = port.get("source")
            if isinstance(src, str):
                if src not in by_id:
                    errors.append(f"{op_id}.in.{port_name}: references non-preceding op {src}")
                else:
                    src_bi = int(by_id[src]["output"].get("bank_interleave", 1))
                    if in_bi != src_bi:
                        errors.append(
                            f"bank_interleave mismatch on edge {src} (out={src_bi}) -> {op_id}.{port_name} (in={in_bi})"
                        )
                    elif in_bi >= 2:
                        ilv2_edges += 1

            offsets = port.get("slice_byte_offsets")
            if offsets is not None:
                if not isinstance(offsets, list) or len(offsets) != used_slices or not all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 0 and x % 16 == 0 for x in offsets
                ):
                    errors.append(f"{op_id}.in.{port_name}: invalid slice_byte_offsets")

        if op_type in ("decode_gemv_ring", "decode_gemv_ring_new"):
            ring_gemv_checked += 1
            a_sh = in_shapes.get("A")
            b_sh = in_shapes.get("B")
            if a_sh and b_sh:
                a_k, _, _ = a_sh
                b_k, _, b_n = b_sh
                if b_k > MAX_DECODE_RING_GEMV_BK:
                    errors.append(
                        f"{op_id}: b_k={b_k} exceeds MAX_DECODE_RING_GEMV_BK={MAX_DECODE_RING_GEMV_BK}"
                    )
                if b_n % 16 != 0 or b_k % 32 != 0 or a_k % 8 != 0:
                    errors.append(f"{op_id}: decode_gemv_ring divisibility failed for A={a_sh}, B={b_sh}")
                if a_k <= 0 or b_k % a_k != 0 or (b_k // a_k) not in SUPPORTED_N2N_RING_SIZES:
                    errors.append(f"{op_id}: invalid ring ratio b_k={b_k}, a_k={a_k}")

    addr_info: dict[str, Any] = {"checked": False}
    if check_address_plan and ep is not None and not errors:
        try:
            addr_info = {"checked": True, **_check_address_planner_fit(ep)}
        except (ExecutionPlanError, Exception) as exc:
            addr_info = {"checked": True, "fits": False, "error": str(exc)}
            errors.append(f"AddressPlanner check failed: {exc}")

    report = {
        "schema": "ndp.contract-audit.v1",
        "mode": "decode",
        "RTL_executed": False,
        "ok": len(errors) == 0,
        "operator_count": len(ops),
        "checks": {
            "remapping_bijections_verified": remapping_checked,
            "ring_gemv_ops_verified": ring_gemv_checked,
            "bank_interleave_edges_verified": ilv2_edges,
        },
        "address_plan": addr_info,
        "errors": errors,
        "warnings": warnings,
    }
    if raise_on_error and errors:
        raise ContractAuditError(f"Decode contract audit failed with {len(errors)} error(s): {errors[0]}")
    return report


def audit_program(
    program: Mapping[str, Any],
    *,
    mode: str | None = None,
    check_address_plan: bool = True,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Auto-detect Prefill or Decode program and run its hardware contract audit."""
    resolved = mode
    if resolved is None:
        ops = program.get("operators", [])
        first_type = str(ops[0].get("type", "")) if ops else ""
        resolved = "decode" if first_type.startswith("decode_") else "prefill"
    if resolved == "prefill":
        return audit_prefill_program(program, check_address_plan=check_address_plan, raise_on_error=raise_on_error)
    if resolved == "decode":
        return audit_decode_program(program, check_address_plan=check_address_plan, raise_on_error=raise_on_error)
    raise ValueError(f"Unsupported audit mode {resolved!r}; expected 'prefill' or 'decode'")
