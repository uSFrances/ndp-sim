"""One-click HF / NDP config -> Program JSON -> Golden -> ExecPlan -> Package CLI."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from frontend.adapters.hf import (
    export_hf_checkpoint,
    has_safetensors_weights,
    parse_hf_config_to_ndp,
    parse_layer_spec,
)
from frontend.data_gen.data_loader import (
    generate_kv_cache,
    load_kv_cache,
    load_layer_weights,
    load_rope_tables,
    synthesize_layer_weights,
)
from frontend.data_gen.decode_golden import generate_decode_golden_optimized
from frontend.data_gen.decode_installer import generate_decode_install
from frontend.data_gen.decode_ops_full import build_decode_golden_cases_optimized_padded
from frontend.data_gen.decode_package import assemble_decode_package
from frontend.data_gen.decode_validator import validate_decode_outputs
from frontend.data_gen.prefill_golden import run_prefill_golden
from frontend.data_gen.prefill_installer import install_prefill_package
from frontend.data_gen.split_banks import split_install_banks
from frontend.layout_plan import derive_layout_plan
from frontend.paths import DEFAULT_PREFILL_BASELINE, ensure_sys_path
from frontend.program_gen.contract_audit import audit_decode_program, audit_prefill_program
from frontend.program_gen.decode import generate_optimized_program_json
from frontend.program_gen.prefill import build_prefill_program

ensure_sys_path()
from execution_plan_generator.output_writer import (  # noqa: E402
    write_input_with_baseaddr,
    write_install_manifest,
    write_instruction_op_outputs,
    write_instruction_outputs,
)
from execution_plan_generator.pipeline import ExecutionPlanPipeline  # noqa: E402


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _resolve_layer_selection(layers_arg: str, total_layers: int) -> tuple[int, str, list[int]]:
    """Resolve CLI ``--layers`` (count ``'1'`` or HF layer spec ``'0'``, ``'0-1'``, ``'all'``)."""
    text = str(layers_arg).strip()
    if text.isdigit():
        count = int(text)
        if count == 0:
            return 1, "0", [0]
        if count > total_layers:
            raise ValueError(f"Requested {count} layer(s), exceeding model num_hidden_layers={total_layers}")
        spec = "0" if count == 1 else f"0-{count - 1}"
        return count, spec, list(range(count))
    indices = parse_layer_spec(text, total_layers)
    return len(indices), text, indices


def _dense_prefill_reference(
    cfg: Mapping[str, Any],
    weights_list: Sequence[Any],
    hidden_input: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
) -> np.ndarray:
    """Self-contained dense FP32 transformer layer reference using real unpadded dims."""
    h_state = np.asarray(hidden_input, dtype=np.float32).copy()
    seq = int(h_state.shape[1])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    eps = float(cfg.get("rms_norm_eps", 1.0e-6))
    has_qkv_bias = bool(cfg.get("has_qkv_bias", True))
    has_o_bias = bool(cfg.get("has_o_bias", False))
    half = hd // 2
    c_h = np.asarray(cos_t[:half, :seq], dtype=np.float32)[None, :, :]
    s_h = np.asarray(sin_t[:half, :seq], dtype=np.float32)[None, :, :]
    rep = q_heads // kv_heads
    mask = np.triu(np.full((seq, seq), -1.0e9, dtype=np.float32), k=1)[None, :, :]

    for w_l in weights_list:
        rms = np.sqrt(np.mean(h_state**2, axis=0, keepdims=True) + eps)
        x_norm = ((h_state / rms) * np.asarray(w_l.attn_norm, dtype=np.float32)[:, None]).astype(
            np.float16
        ).astype(np.float32)

        q = np.asarray(w_l.q_weight, dtype=np.float32).T @ x_norm
        k = np.asarray(w_l.k_weight, dtype=np.float32).T @ x_norm
        v = np.asarray(w_l.v_weight, dtype=np.float32).T @ x_norm
        if has_qkv_bias:
            if getattr(w_l, "q_bias", None) is not None:
                q = q + np.asarray(w_l.q_bias, dtype=np.float32)[:, None]
            if getattr(w_l, "k_bias", None) is not None:
                k = k + np.asarray(w_l.k_bias, dtype=np.float32)[:, None]
            if getattr(w_l, "v_bias", None) is not None:
                v = v + np.asarray(w_l.v_bias, dtype=np.float32)[:, None]

        qh = q.reshape(q_heads, hd, seq)
        kh = k.reshape(kv_heads, hd, seq)
        vh = v.reshape(kv_heads, hd, seq)

        q0, q1 = qh[:, :half, :], qh[:, half:, :]
        qh = np.concatenate([q0 * c_h - q1 * s_h, q0 * s_h + q1 * c_h], axis=1)
        k0, k1 = kh[:, :half, :], kh[:, half:, :]
        kh = np.concatenate([k0 * c_h - k1 * s_h, k0 * s_h + k1 * c_h], axis=1)

        kh_r = np.repeat(kh, rep, axis=0)
        vh_r = np.repeat(vh, rep, axis=0)

        scores = np.einsum("hds,hdt->hst", qh, kh_r) / np.sqrt(float(hd))
        scores = scores + mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = (probs / np.sum(probs, axis=-1, keepdims=True)).astype(np.float16).astype(np.float32)

        ctx = np.einsum("hst,hdt->hds", probs, vh_r).reshape(q_heads * hd, seq)
        o_out = np.asarray(w_l.out_weight, dtype=np.float32).T @ ctx
        if has_o_bias and getattr(w_l, "out_bias", None) is not None:
            o_out = o_out + np.asarray(w_l.out_bias, dtype=np.float32)[:, None]
        h_mid = h_state + o_out

        rms2 = np.sqrt(np.mean(h_mid**2, axis=0, keepdims=True) + eps)
        f_norm = ((h_mid / rms2) * np.asarray(w_l.ffn_norm, dtype=np.float32)[:, None]).astype(
            np.float16
        ).astype(np.float32)
        gate = np.asarray(w_l.ffn_gate_weight, dtype=np.float32).T @ f_norm
        up = np.asarray(w_l.ffn_up_weight, dtype=np.float32).T @ f_norm
        silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -40.0, 40.0)))
        down = np.asarray(w_l.ffn_down_weight, dtype=np.float32).T @ (silu * up)
        h_state = h_mid + down

    return h_state


def _compile_execplan(json_path: Path, compiled_dir: Path) -> dict[str, Any]:
    """Compile *json_path* with ``ExecutionPlanPipeline`` and write full ExecPlan outputs."""
    if compiled_dir.exists():
        shutil.rmtree(compiled_dir)
    compiled_dir.mkdir(parents=True, exist_ok=True)
    result = ExecutionPlanPipeline().build_from_json(json_path, output_dir=compiled_dir)
    hex_path, explanation_path = write_instruction_outputs(result.artifact, compiled_dir)
    write_instruction_op_outputs(result.artifact, compiled_dir)
    manifest_path = write_install_manifest(
        execution_input=result.execution_input,
        address_plan=result.address_plan,
        templates=result.templates,
        artifact=result.artifact,
        output_prefix=compiled_dir,
    )
    baseaddr_path = write_input_with_baseaddr(
        input_json_path=json_path,
        execution_input=result.execution_input,
        address_plan=result.address_plan,
        output_prefix=compiled_dir,
    )
    sca_cfg = json.loads((compiled_dir / "sca_cfg.json").read_text(encoding="utf-8"))
    return {
        "compiled_dir": str(compiled_dir),
        "operator_count": len(result.execution_input.operators),
        "command_count": len(result.artifact.commands),
        "assigned_tensors": len(result.address_plan.assignments),
        "sca_cfg_entries": len(sca_cfg),
        "hex_file": str(hex_path),
        "explanation_file": str(explanation_path),
        "install_manifest_file": str(manifest_path),
        "input_with_baseaddr_file": str(baseaddr_path),
    }


def _resolve_input_config(
    *,
    hf_dir: Path | None,
    config_path: Path | None,
    out_root: Path,
    kv_mode: str,
    layers: str,
    seq_len: int | None,
    decode_attention_length: int | None,
    ffn_align: int,
    synthetic_weights: bool,
    seed: int,
) -> tuple[dict[str, Any], Path, bool, str]:
    """Resolve either ``--hf-dir`` or ``--config`` into an NDP ``config_ndp.json`` and weight policy."""
    if (hf_dir is None) == (config_path is None):
        raise ValueError("Specify exactly one of hf_dir or config_path")

    if hf_dir is not None:
        src_path = Path(hf_dir)
        cfg_file = src_path if src_path.is_file() else (src_path / "config.json")
        raw_hf = json.loads(cfg_file.read_text(encoding="utf-8"))
        total_layers = int(raw_hf.get("num_hidden_layers", 1))
        num_layers, layer_spec, _ = _resolve_layer_selection(layers, total_layers)
        resolved_seq = 32 if seq_len is None else int(seq_len)
        resolved_dec_len = resolved_seq if decode_attention_length is None else int(decode_attention_length)

        has_real_st = has_safetensors_weights(src_path if src_path.is_dir() else src_path.parent)
        use_synthetic = bool(synthetic_weights or not has_real_st)

        if not use_synthetic:
            exported = export_hf_checkpoint(
                model_dir=src_path if src_path.is_dir() else src_path.parent,
                output_dir=out_root / "hf_export",
                layers=layer_spec,
                seq_len=resolved_seq,
                decode_attention_length=resolved_dec_len,
                kv_mode=kv_mode,
                ffn_align=ffn_align,
            )
            cfg = dict(exported["config_ndp"])
            source_kind = "hf_safetensors"
        else:
            cfg = parse_hf_config_to_ndp(
                src_path,
                sequence_length=resolved_seq,
                decode_attention_length=resolved_dec_len,
                kv_mode=kv_mode,
                ffn_align=ffn_align,
                num_hidden_layers=num_layers,
            )
            source_kind = "hf_config_synthetic"
    else:
        assert config_path is not None
        raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        cfg = dict(raw_cfg)
        total_layers = int(cfg.get("num_hidden_layers", 1))
        if layers != "1" or "num_hidden_layers" not in cfg:
            num_layers, _, _ = _resolve_layer_selection(layers, total_layers)
            cfg["num_hidden_layers"] = num_layers
        if seq_len is not None:
            cfg["sequence_length"] = int(seq_len)
        else:
            cfg.setdefault("sequence_length", 32)
        if decode_attention_length is not None:
            cfg["decode_attention_length"] = int(decode_attention_length)
            cfg["kv_cache_initial_length"] = int(decode_attention_length)
        else:
            cfg.setdefault("decode_attention_length", int(cfg["sequence_length"]))
            cfg.setdefault("kv_cache_initial_length", int(cfg["sequence_length"]))
        cfg.setdefault("decode_steps", 1)
        cfg["kv_mode"] = kv_mode
        cfg["ffn_align"] = int(cfg.get("ffn_align", ffn_align))

        # Re-derive layout fields so derived padding stays consistent after overrides.
        plan = derive_layout_plan(cfg, ffn_align=int(cfg["ffn_align"]), kv_mode=kv_mode)
        cfg.update(plan.to_manifest_dict())
        use_synthetic = bool(synthetic_weights)
        source_kind = "ndp_config_synthetic" if use_synthetic else "ndp_config_real_weights"

    cfg["random_seed"] = int(seed)
    cfg_out_path = out_root / "config_ndp.json"
    cfg_out_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg, cfg_out_path, use_synthetic, source_kind


def run_pipeline(
    *,
    output_dir: str | Path,
    hf_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    mode: str = "both",
    kv_mode: str = "k_local",
    layers: str = "1",
    seq_len: int | None = None,
    decode_attention_length: int | None = None,
    ffn_align: int = 896,
    backend: str = "v9",
    synthetic_weights: bool = False,
    compile_execplan: bool = False,
    pack: bool = False,
    audit: bool = True,
    check_parity: bool = True,
    threads: int = 4,
    seed: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute one-click NDP frontend -> audit -> golden -> compile -> pack pipeline."""
    t_start = time.perf_counter()
    if mode not in ("prefill", "decode", "both"):
        raise ValueError(f"Unsupported mode {mode!r}; expected prefill, decode, or both")
    if kv_mode not in ("k_local", "replicate", "auto"):
        raise ValueError(f"Unsupported kv_mode {kv_mode!r}; expected k_local, replicate, or auto")
    if pack:
        compile_execplan = True

    out_root = Path(output_dir)
    if out_root.exists():
        if not overwrite and (out_root / "pipeline_report.json").exists():
            raise FileExistsError(f"Output directory already exists (pass --overwrite): {out_root}")
        if overwrite:
            shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg, cfg_file, use_synthetic, source_kind = _resolve_input_config(
        hf_dir=Path(hf_dir) if hf_dir is not None else None,
        config_path=Path(config_path) if config_path is not None else None,
        out_root=out_root,
        kv_mode=kv_mode,
        layers=layers,
        seq_len=seq_len,
        decode_attention_length=decode_attention_length,
        ffn_align=ffn_align,
        synthetic_weights=synthetic_weights,
        seed=seed,
    )

    num_layers = int(cfg["num_hidden_layers"])
    seq = int(cfg["sequence_length"])
    plan = derive_layout_plan(cfg, ffn_align=int(cfg.get("ffn_align", ffn_align)), kv_mode=kv_mode)

    report: dict[str, Any] = {
        "schema": "ndp.pipeline-report.v1",
        "RTL_executed": False,
        "status": "complete",
        "source": source_kind,
        "mode": mode,
        "synthetic_weights": use_synthetic,
        "config_path": str(cfg_file),
        "model": {
            "model_type": cfg.get("model_type", "unknown"),
            "hidden_size": plan.hidden_size,
            "hidden_size_padded": plan.hidden_size_padded,
            "intermediate_size": plan.intermediate_size,
            "intermediate_size_padded": plan.intermediate_size_padded,
            "num_attention_heads": plan.num_attention_heads,
            "num_attention_heads_padded": plan.num_attention_heads_padded,
            "num_key_value_heads": plan.num_key_value_heads,
            "head_dim": plan.head_dim,
            "head_dim_padded": plan.head_dim_padded,
            "num_hidden_layers": num_layers,
            "sequence_length": seq,
            "attention_passes": plan.attention_passes,
            "heads_per_pass": plan.heads_per_pass,
            "kv_mode": plan.kv_mode,
            "kv_padding_a": plan.kv_padding_a,
            "kv_padding_b": plan.kv_padding_b,
            "has_qkv_bias": bool(cfg.get("has_qkv_bias", True)),
            "has_o_bias": bool(cfg.get("has_o_bias", False)),
            "rope_mode": cfg.get("rope_mode", "table"),
            "rope_theta": float(cfg.get("rope_theta", 10000.0)),
        },
    }

    # --- Prefill Pipeline ---
    if mode in ("prefill", "both"):
        p_dir = out_root / "prefill"
        p_dir.mkdir(parents=True, exist_ok=True)
        prefill_json = p_dir / "prefill_program.json"
        prefill_prog = build_prefill_program(
            cfg,
            baseline_path=DEFAULT_PREFILL_BASELINE,
            seq_len=seq,
            kv_mode=plan.kv_mode,
            num_layers=num_layers,
            ffn_align=int(cfg.get("ffn_align", ffn_align)),
        )
        prefill_json.write_text(json.dumps(prefill_prog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        p_audit = audit_prefill_program(prefill_prog, check_address_plan=True, raise_on_error=True) if audit else None

        # Materialize weights/inputs cleanly so parity reference compares identical numbers.
        weights_list = (
            [synthesize_layer_weights(cfg, seed=int(seed) + idx) for idx in range(num_layers)]
            if use_synthetic
            else [load_layer_weights(idx, config=cfg) for idx in range(num_layers)]
        )
        rng = np.random.default_rng(int(seed))
        hidden_in = rng.standard_normal((plan.hidden_size, seq)).astype(np.float16).astype(np.float32)
        cos_tbl, sin_tbl = load_rope_tables(cfg)
        cos_s, sin_s = cos_tbl[:, :seq], sin_tbl[:, :seq]

        p_golden_dir = p_dir / "golden"
        p_res = run_prefill_golden(
            cfg,
            program=prefill_prog,
            layer_weights=weights_list,
            hidden_input=hidden_in,
            cos=cos_s,
            sin=sin_s,
            backend=backend,
            threads=threads,
            kv_mode=plan.kv_mode,
            ffn_align=int(cfg.get("ffn_align", ffn_align)),
            output_dir=p_golden_dir,
            write_slice_text=bool(pack),
            overwrite=True,
            synthetic_weights=use_synthetic,
            seed=seed,
        )

        p_parity: dict[str, Any] = {"checked": False}
        if check_parity:
            ref = _dense_prefill_reference(cfg, weights_list, hidden_in, cos_s, sin_s)
            cos_dense = _cosine_similarity(p_res["final_real"], ref)
            max_abs_dense = float(np.max(np.abs(np.asarray(p_res["final_real"], dtype=np.float32) - ref)))
            p_parity = {
                "checked": True,
                "dense_ref_cos_sim": cos_dense,
                "dense_ref_max_abs_diff": max_abs_dense,
            }
            if cos_dense < 0.9999:
                raise AssertionError(f"Prefill vs dense reference cos_sim={cos_dense:.6f} < 0.9999")
            if plan.kv_mode == "k_local":
                rep_res = run_prefill_golden(
                    cfg,
                    layer_weights=weights_list,
                    hidden_input=hidden_in,
                    cos=cos_s,
                    sin=sin_s,
                    backend=backend,
                    threads=threads,
                    kv_mode="replicate",
                    ffn_align=int(cfg.get("ffn_align", ffn_align)),
                    output_dir=None,
                    write_slice_text=False,
                    synthetic_weights=use_synthetic,
                    seed=seed,
                )
                p_parity["k_local_vs_replicate_cos_sim"] = _cosine_similarity(
                    p_res["final_real"], rep_res["final_real"]
                )
                p_parity["k_local_vs_replicate_max_abs_diff"] = float(
                    np.max(
                        np.abs(
                            np.asarray(p_res["final_real"], dtype=np.float32)
                            - np.asarray(rep_res["final_real"], dtype=np.float32)
                        )
                    )
                )

        p_compile = _compile_execplan(prefill_json, p_dir / "compiled") if compile_execplan else {"compiled": False}
        p_pack: dict[str, Any] = {"packed": False}
        if pack:
            p_pack = {
                "packed": True,
                **install_prefill_package(
                    golden_dir=p_golden_dir,
                    output_dir=p_dir / "package",
                    program_path=prefill_json,
                    compiled_dir=p_dir / "compiled",
                    write_text=True,
                    overwrite=True,
                ),
            }

        report["prefill"] = {
            "program_path": str(prefill_json),
            "operator_count": len(prefill_prog["operators"]),
            "ffn_tiles": list(p_res["ffn_tiles"]),
            "golden_dir": str(p_golden_dir),
            "audit": p_audit,
            "parity": p_parity,
            "compile": p_compile,
            "pack": p_pack,
        }

    # --- Decode Pipeline ---
    if mode in ("decode", "both"):
        d_dir = out_root / "decode"
        d_dir.mkdir(parents=True, exist_ok=True)
        decode_json = d_dir / "decode_program.json"
        generate_optimized_program_json(
            cfg_file,
            None,
            output_path=decode_json,
            kv_mode=plan.kv_mode,
            num_layers=num_layers,
        )
        decode_prog = json.loads(decode_json.read_text(encoding="utf-8"))
        d_audit = audit_decode_program(decode_prog, check_address_plan=True, raise_on_error=True) if audit else None

        d_golden_dir = d_dir / "golden"
        d_manifest_path = generate_decode_golden_optimized(
            cfg_file,
            output_dir=d_golden_dir,
            keep_existing=False,
            use_real_weights=not use_synthetic,
            kv_mode=plan.kv_mode,
            num_layers=num_layers,
        )
        d_manifest = json.loads(d_manifest_path.read_text(encoding="utf-8"))

        d_parity: dict[str, Any] = {"checked": False}
        if check_parity and plan.kv_mode == "k_local":
            last_inst = d_manifest["instances"][-1]
            out_shape = tuple(int(x) for x in last_inst["output"]["shape"])
            klocal_out = np.fromfile(
                d_golden_dir / last_inst["output"]["path"], dtype=np.float32
            ).reshape(out_shape, order="F")

            d_weights_arg: object | list[object] | None = None
            d_kv_arg: object | list[object] | None = None
            if not use_synthetic:
                d_weights_list: list[Any] = []
                d_kv_list: list[Any] = []
                for layer_idx in range(num_layers):
                    try:
                        lw = load_layer_weights(layer_idx, config=cfg)
                    except (FileNotFoundError, ValueError):
                        lw = synthesize_layer_weights(cfg, seed=int(seed) + layer_idx)
                    d_weights_list.append(lw)
                    kc = None
                    if layer_idx == 0:
                        try:
                            kc = load_kv_cache(config=cfg)
                        except (FileNotFoundError, ValueError):
                            kc = None
                    if kc is None:
                        kc = generate_kv_cache(weights=lw, config=cfg, layer_idx=layer_idx, save=False)
                    d_kv_list.append(kc)
                d_weights_arg = d_weights_list[0] if num_layers == 1 else d_weights_list
                d_kv_arg = d_kv_list[0] if num_layers == 1 else d_kv_list

            rep_cases = build_decode_golden_cases_optimized_padded(
                cfg,
                weights=d_weights_arg,
                kv_cache=d_kv_arg,
                kv_mode="replicate",
            )
            rep_out = np.asarray(rep_cases[-1].output, dtype=np.float32).reshape(out_shape, order="F")
            cos_dec = _cosine_similarity(klocal_out, rep_out)
            d_parity = {
                "checked": True,
                "k_local_vs_replicate_cos_sim": cos_dec,
                "k_local_vs_replicate_max_abs_diff": float(np.max(np.abs(klocal_out - rep_out))),
            }
            if cos_dec < 0.9999:
                raise AssertionError(f"Decode k_local vs replicate cos_sim={cos_dec:.6f} < 0.9999")

        d_compile_dir = d_dir / "compiled"
        d_compile = _compile_execplan(decode_json, d_compile_dir) if compile_execplan else {"compiled": False}

        d_pack: dict[str, Any] = {"packed": False}
        if pack:
            d_install_dir = d_dir / "install"
            d_pkg_dir = d_dir / "package"
            generate_decode_install(
                config_path=cfg_file,
                manifest_path=d_manifest_path,
                install_dir=d_install_dir,
            )
            split_count = split_install_banks(decode_json, d_install_dir)
            if d_pkg_dir.exists():
                shutil.rmtree(d_pkg_dir)
            shutil.copytree(d_compile_dir, d_pkg_dir)
            pkg_manifest = assemble_decode_package(
                d_pkg_dir / "sca_cfg.json",
                d_install_dir,
                d_pkg_dir,
                manifest_path=d_pkg_dir / "decode_package_manifest.json",
            )
            val_stats = validate_decode_outputs(cfg_file, d_manifest_path, d_install_dir, d_pkg_dir)
            d_pack = {
                "packed": True,
                "split_bank_files": split_count,
                "package_manifest_path": str(pkg_manifest),
                "validation": val_stats,
            }

        report["decode"] = {
            "program_path": str(decode_json),
            "operator_count": len(decode_prog["operators"]),
            "golden_dir": str(d_golden_dir),
            "golden_manifest": str(d_manifest_path),
            "audit": d_audit,
            "parity": d_parity,
            "compile": d_compile,
            "pack": d_pack,
        }

    report["elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
    report_path = out_root / "pipeline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ndp-run",
        description="One-click HF / NDP config -> Program JSON -> Audit -> Golden -> ExecPlan -> Package CLI.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dir", type=Path, help="HuggingFace model directory or config.json path.")
    src.add_argument("--config", type=Path, help="Existing NDP config.json path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output campaign directory.")
    parser.add_argument("--mode", choices=("prefill", "decode", "both"), default="both")
    parser.add_argument("--kv-mode", choices=("k_local", "replicate", "auto"), default="k_local")
    parser.add_argument(
        "--layers",
        type=str,
        default="1",
        help="Layer count ('1', '2') or HF layer spec ('0', '0-1', 'all').",
    )
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override (default 32 for HF).")
    parser.add_argument(
        "--decode-attention-length",
        type=int,
        default=None,
        help="Decode attention length override (defaults to seq_len).",
    )
    parser.add_argument("--ffn-align", type=int, default=896, help="FFN intermediate alignment (default 896).")
    parser.add_argument("--backend", choices=("v9", "numpy"), default="v9")
    parser.add_argument("--synthetic-weights", action="store_true", help="Force deterministic synthetic weights.")
    parser.add_argument("--compile", dest="compile_execplan", action="store_true", help="Run ExecPlan compilation.")
    parser.add_argument("--pack", action="store_true", help="Assemble install package (implies --compile).")
    parser.add_argument(
        "--audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run bit-level AG remapping & 6144-row hardware contract audit.",
    )
    parser.add_argument(
        "--check-parity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify dense reference / k_local vs replicate numerical parity.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_pipeline(
        output_dir=args.output_dir,
        hf_dir=args.hf_dir,
        config_path=args.config,
        mode=args.mode,
        kv_mode=args.kv_mode,
        layers=args.layers,
        seq_len=args.seq_len,
        decode_attention_length=args.decode_attention_length,
        ffn_align=args.ffn_align,
        backend=args.backend,
        synthetic_weights=args.synthetic_weights,
        compile_execplan=args.compile_execplan,
        pack=args.pack,
        audit=args.audit,
        check_parity=args.check_parity,
        threads=args.threads,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        f"[ndp-run] complete mode={report['mode']} source={report['source']} "
        f"kv={report['model']['kv_mode']} elapsed={report['elapsed_seconds']}s "
        f"-> {args.output_dir / 'pipeline_report.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
