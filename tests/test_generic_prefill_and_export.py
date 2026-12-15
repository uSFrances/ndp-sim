"""Tests for generic Prefill program JSON, golden runtime, installer, HF export, and relayout shims."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.paths import (  # noqa: E402
    EXECPLAN_SRC,
    FRONTEND_DIR,
    ensure_sys_path,
)

ensure_sys_path()

SINGLE_OP_DIR = FRONTEND_DIR / "data_gen" / "relayout"
SHIM_DIR = FRONTEND_DIR / "adapters" / "cgraph" / "relayout"

from frontend.data_gen.data_loader import load_layer_weights  # noqa: E402
from execution_plan_generator.address_planner import AddressPlanner, AddressPlanningError  # noqa: E402
from execution_plan_generator.control_registers import compute_control_register_updates  # noqa: E402
from execution_plan_generator.json_loader import load_execution_plan_json  # noqa: E402
from execution_plan_generator.models import ExecutionPlanArtifact, OperatorTemplate  # noqa: E402
from execution_plan_generator.output_writer import write_install_manifest  # noqa: E402
from execution_plan_generator.template_manager import OperatorTemplateManager  # noqa: E402
from frontend.adapters.hf import export_hf_checkpoint  # noqa: E402
from frontend.data_gen.prefill_golden import half, mul_fp32, run_prefill_golden  # noqa: E402
from frontend.program_gen.prefill import (  # noqa: E402
    DEFAULT_BASELINE_PATH,
    PHYSICAL,
    build_prefill_program,
    compute_ffn_tile_sizes,
    n32_blocks_to_m8n_remap,
    validate_program_graph,
)
from frontend.data_gen.prefill_installer import install_prefill_package  # noqa: E402
from frontend.data_gen.relayout.sv_v_layout import V_NATIVE_REMAP, inverse_native_v  # noqa: E402


def _eval_dims(dims: list[object], params: dict[str, object]) -> list[int]:
    return [eval(d, {"__builtins__": {}}, params) if isinstance(d, str) else int(d) for d in dims]


def _fp32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr_f32, dtype="<f4").view(np.uint32)
    return (u32 >> np.uint32(16)).astype("<u2")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (st_dtype, arr) in tensors.items():
        if st_dtype == "BF16":
            raw = _fp32_to_bf16_u16(arr).tobytes(order="C")
        elif st_dtype == "F16":
            raw = np.asarray(arr, dtype="<f2").tobytes(order="C")
        elif st_dtype == "F32":
            raw = np.asarray(arr, dtype="<f4").tobytes(order="C")
        else:
            raise ValueError(f"Unsupported test dtype {st_dtype}")
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _dense_prefill_reference(
    cfg: dict[str, object],
    lw,
    x_real: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    valid_len: int,
) -> dict[str, np.ndarray]:
    """Independent unpadded float32 NeoX Prefill reference."""
    seq = int(cfg["sequence_length"])
    h = int(cfg["hidden_size"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    eps = float(cfg.get("rms_norm_eps", 1.0e-6))
    has_qkv_bias = bool(cfg.get("has_qkv_bias", True))
    q_per_kv = q_heads // kv_heads

    def rmsnorm(vec_2d: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        ms = np.mean(vec_2d.astype(np.float32) ** 2, axis=0, keepdims=True)
        inv = (1.0 / np.sqrt(ms + np.float32(eps))).astype(np.float32)
        return (vec_2d.astype(np.float32) * inv * gamma.reshape(-1, 1).astype(np.float32)).astype(np.float16).astype(np.float32)

    def rope(mat: np.ndarray, n_heads: int) -> np.ndarray:
        c = cos[: hd // 2, :seq]
        s = sin[: hd // 2, :seq]
        out = np.empty_like(mat, dtype=np.float32)
        for head in range(n_heads):
            sl = slice(head * hd, (head + 1) * hd)
            x0 = mat[sl][: hd // 2]
            x1 = mat[sl][hd // 2 :]
            out[sl][: hd // 2] = x0 * c - x1 * s
            out[sl][hd // 2 :] = x1 * c + x0 * s
        return out.astype(np.float16).astype(np.float32)

    x_norm = rmsnorm(x_real, lw.attn_norm)
    q = lw.q_weight.astype(np.float32).T @ x_norm
    k = lw.k_weight.astype(np.float32).T @ x_norm
    v = lw.v_weight.astype(np.float32).T @ x_norm
    if has_qkv_bias and lw.q_bias is not None:
        q = q + lw.q_bias.reshape(-1, 1)
        k = k + lw.k_bias.reshape(-1, 1)
        v = v + lw.v_bias.reshape(-1, 1)
    q = rope(q, q_heads)
    k = rope(k, kv_heads)
    v = v.astype(np.float16).astype(np.float32)

    mask = (np.arange(seq)[:, None] > np.arange(seq)[None, :]) | (np.arange(seq)[:, None] >= valid_len)
    mask_val = np.where(mask, np.float32(-1e9), np.float32(0.0))
    ctx_parts = []
    for qh in range(q_heads):
        kh = qh // q_per_kv
        q_h = q[qh * hd : (qh + 1) * hd]
        k_h = k[kh * hd : (kh + 1) * hd]
        v_h = v[kh * hd : (kh + 1) * hd]
        scores = (k_h.T @ q_h) * np.float32(hd ** -0.5) + mask_val
        shifted = scores - scores.max(axis=0, keepdims=True)
        ex = np.exp(shifted)
        probs = (ex / ex.sum(axis=0, keepdims=True)).astype(np.float16).astype(np.float32)
        ctx_parts.append((v_h @ probs).astype(np.float16).astype(np.float32))
    context = np.concatenate(ctx_parts, axis=0)
    attn_out = (lw.out_weight.astype(np.float32).T @ context).astype(np.float16).astype(np.float32)
    residual = x_real.astype(np.float32) + attn_out

    f_norm = rmsnorm(residual, lw.ffn_norm)
    gate = (lw.ffn_gate_weight.astype(np.float32).T @ f_norm).astype(np.float16).astype(np.float32)
    up = (lw.ffn_up_weight.astype(np.float32).T @ f_norm).astype(np.float16).astype(np.float32)
    silu = gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
    glu = (silu * up).astype(np.float16).astype(np.float32)
    down = (lw.ffn_down_weight.astype(np.float32).T @ glu).astype(np.float16).astype(np.float32)
    final = residual + down
    return {"final": final, "residual": residual, "k": k, "v": v}


def _rel_l2_error(actual: np.ndarray, ref: np.ndarray) -> float:
    diff = actual.reshape(-1).astype(np.float64) - ref.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(ref.reshape(-1).astype(np.float64)))
    if denom == 0.0:
        return float(np.linalg.norm(diff))
    return float(np.linalg.norm(diff) / denom)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


class TestPrefillProgramGeneration(unittest.TestCase):
    def test_baseline_40op_parity(self) -> None:
        base = json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
        cfg = {
            "hidden_size": 896,
            "intermediate_size": 1792,
            "num_attention_heads": 7,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "num_hidden_layers": 1,
            "sequence_length": 32,
            "kv_padding_a": 256,
            "kv_padding_b": 1024,
            "has_qkv_bias": True,
        }
        prog = build_prefill_program(cfg, kv_mode="replicate")
        self.assertEqual(len(prog["operators"]), len(base["operators"]))
        self.assertEqual(prog["generation_notes"]["non_power_of_two_remapping_ops"], [])

        base_params = dict(base["params"])
        for i, (gen_op, base_op) in enumerate(zip(prog["operators"], base["operators"])):
            self.assertEqual(gen_op["id"], base_op["id"], f"op{i} id")
            self.assertEqual(gen_op["type"], base_op["type"], f"op{i} type")
            self.assertEqual(gen_op["used_slices"], base_op["used_slices"], f"op{i} used_slices")
            self.assertEqual(set(gen_op["inputs"]), set(base_op["inputs"]), f"op{i} ports")

            for p_name, gen_port in gen_op["inputs"].items():
                base_port = base_op["inputs"][p_name]
                if p_name == "B'":
                    self.assertEqual(gen_port.get("dtype"), "fp16")
                    self.assertEqual(gen_port["source"], base_port["source"])
                else:
                    self.assertEqual(gen_port["source"], base_port["source"], f"op{i}.{p_name} source")
                self.assertEqual(gen_port.get("bank_interleave", 1), base_port.get("bank_interleave", 1))
                self.assertEqual(gen_port.get("remapping"), base_port.get("remapping"), f"op{i}.{p_name} remap")
                self.assertEqual(gen_port.get("write_reg_hint"), base_port.get("write_reg_hint"))
                self.assertEqual(gen_port["shape"], _eval_dims(base_port["shape"], base_params), f"op{i}.{p_name} shape")

            base_out = base_op["output"]
            gen_out = gen_op["output"]
            self.assertEqual(gen_out.get("bank_interleave", 1), base_out.get("bank_interleave", 1))
            self.assertEqual(gen_out.get("remapping"), base_out.get("remapping"), f"op{i}.out remap")
            self.assertEqual(gen_out.get("write_reg_hint"), base_out.get("write_reg_hint"))
            self.assertEqual(gen_out.get("type"), base_out.get("type"))
            self.assertEqual(gen_out["shape"], _eval_dims(base_out["shape"], base_params), f"op{i}.out shape")

    def test_ffn_tiling_sizes(self) -> None:
        self.assertEqual(compute_ffn_tile_sizes(8960), [8960])
        self.assertEqual(compute_ffn_tile_sizes(19712), [10752, 8960])
        self.assertEqual(compute_ffn_tile_sizes(3584, max_tile=1792), [1792, 1792])
        # Odd multiple of 896 exceeding 16128 -> keeps pairs of 1792 + one trailing 896 <= max_tile
        tiles_odd = compute_ffn_tile_sizes(17024)
        self.assertEqual(sum(tiles_odd), 17024)
        self.assertTrue(all(t <= 16383 and t % 896 == 0 for t in tiles_odd))

    def test_program_matrix_and_execplan_compiler(self) -> None:
        tm = OperatorTemplateManager()
        matrix = [
            ("baseline_7q1kv", {"hidden_size": 896, "intermediate_size": 1792, "num_attention_heads": 7, "num_key_value_heads": 1, "head_dim": 128, "has_qkv_bias": True}, "replicate", False),
            ("qwen2.5_0.5b", {"hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14, "num_key_value_heads": 2, "head_dim": 64, "has_qkv_bias": True}, "k_local", False),
            ("qwen2.5_1.5b_rep", {"hidden_size": 1536, "intermediate_size": 8960, "num_attention_heads": 12, "num_key_value_heads": 2, "head_dim": 128, "has_qkv_bias": True}, "replicate", False),
            ("qwen2.5_1.5b_klocal", {"hidden_size": 1536, "intermediate_size": 8960, "num_attention_heads": 12, "num_key_value_heads": 2, "head_dim": 128, "has_qkv_bias": True}, "k_local", False),
            ("qwen2.5_1.5b_2layer", {"hidden_size": 1536, "intermediate_size": 8960, "num_attention_heads": 12, "num_key_value_heads": 2, "head_dim": 128, "num_hidden_layers": 2, "has_qkv_bias": True}, "k_local", False),
            ("deepseek_coder_1.3b", {"hidden_size": 2048, "intermediate_size": 5504, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128, "has_qkv_bias": False}, "k_local", True),
            ("qwen2.5_3b", {"hidden_size": 2048, "intermediate_size": 11008, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "has_qkv_bias": True}, "k_local", True),
            ("qwen2.5_7b", {"hidden_size": 3584, "intermediate_size": 18944, "num_attention_heads": 28, "num_key_value_heads": 4, "head_dim": 128, "has_qkv_bias": True}, "k_local", False),
            ("llama3.1_8b", {"hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "has_qkv_bias": False, "rms_norm_eps": 1.0e-5}, "k_local", True),
            ("gemma2_2b", {"hidden_size": 2304, "intermediate_size": 9216, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "has_qkv_bias": False}, "k_local", True),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, cfg, mode, expect_non_pow2 in matrix:
                prog = build_prefill_program(cfg, kv_mode=mode)
                validate_program_graph(prog)
                notes = prog["generation_notes"]
                if expect_non_pow2:
                    self.assertTrue(len(notes["non_power_of_two_remapping_ops"]) > 0, name)
                else:
                    self.assertEqual(notes["non_power_of_two_remapping_ops"], [], name)

                if name == "qwen2.5_0.5b":
                    self.assertEqual(prog["params"]["head_dim"], 64)
                    self.assertEqual(prog["params"]["head_dim_padded"], 128)
                elif name == "qwen2.5_1.5b_rep":
                    qkt_ops = [op for op, p in zip(prog["operators"], notes["operator_provenance"]) if p["stage"] == "qkt"]
                    sv_ops = [op for op, p in zip(prog["operators"], notes["operator_provenance"]) if p["stage"] == "sv"]
                    for op in qkt_ops + sv_ops:
                        for port in ("B", "B'"):
                            offs = op["inputs"][port]["slice_byte_offsets"]
                            self.assertEqual(len(offs), 28)
                            self.assertTrue(all(x >= 0 and x % 16 == 0 for x in offs))
                            self.assertTrue(any(x > 0 for x in offs))
                elif name == "qwen2.5_1.5b_klocal":
                    for op in prog["operators"]:
                        for port in op["inputs"].values():
                            self.assertNotIn("slice_byte_offsets", port)
                elif name == "qwen2.5_1.5b_2layer":
                    prov = notes["operator_provenance"]
                    l0_final = [p["id"] for p in prov if p["layer_index"] == 0][-1]
                    l1_map = {p["stage"]: op for op, p in zip(prog["operators"], prov) if p["layer_index"] == 1}
                    l1_res0 = [
                        op for op, p in zip(prog["operators"], prov)
                        if p["layer_index"] == 1 and p["stage"] == "attn_residual_add" and p["attention_pass"] == 0
                    ][0]
                    self.assertEqual(l1_map["attn_rmsnorm_summac"]["inputs"]["A"]["source"], l0_final)
                    self.assertEqual(l1_map["attn_rmsnorm_scale"]["inputs"]["A"]["source"], l0_final)
                    self.assertEqual(l1_map["attn_rmsnorm_scale"]["inputs"]["A"]["bank_interleave"], 2)
                    self.assertEqual(l1_res0["inputs"]["A"]["source"], l0_final)
                    self.assertEqual(l1_res0["inputs"]["A"]["bank_interleave"], 2)
                    self.assertEqual(l1_map["kv_rmsnorm_summac"]["inputs"]["A"]["source"], {"type": "external"})
                    self.assertEqual(l1_map["kv_rmsnorm_scale"]["inputs"]["A"]["source"], {"type": "external"})
                elif name == "qwen2.5_7b":
                    self.assertEqual(notes["ffn_tiles"], [10752, 8960])
                elif name == "llama3.1_8b":
                    self.assertTrue(notes["zero_qkv_bias_placeholders"])
                    self.assertEqual(prog["params"]["rms_norm_eps"], 1.0e-5)

                pjson = tmp_dir / f"{name}.json"
                pjson.write_text(json.dumps(prog), encoding="utf-8")
                plan_obj = load_execution_plan_json(pjson)
                templates = tm.adjust_for_operator(plan_obj)

                # Verify hardware zero-padding on QKT remote sum and real hidden_size on mac_SFU
                for op in plan_obj.operators:
                    if op.op_type == "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN":
                        self.assertEqual(op.inputs["A"].shape[2], 4)
                    if op.op_type == "prefill_mac_SFU_fp32MN_fp32MN":
                        self.assertEqual(op.inputs["A"].shape[0], cfg["hidden_size"])

                layout = AddressPlanner().plan(plan_obj)
                for op in plan_obj.operators:
                    compute_control_register_updates(
                        op,
                        templates.get(op.op_id) or OperatorTemplate(op_type=op.op_type),
                        layout,
                        apply_instance_mapping=False,
                        rms_norm_eps=plan_obj.rms_norm_eps,
                    )

            # LLaMA-2-7B: k_local=5 fits while replicate overflows MAX_ROWS=6144
            llama2_cfg = {
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "head_dim": 128,
                "has_qkv_bias": False,
            }
            p_kl = build_prefill_program(llama2_cfg, kv_mode="k_local")
            kl_path = tmp_dir / "llama2_kl.json"
            kl_path.write_text(json.dumps(p_kl), encoding="utf-8")
            kl_plan = load_execution_plan_json(kl_path)
            AddressPlanner().plan(kl_plan)

            p_rep = build_prefill_program(llama2_cfg, kv_mode="replicate")
            rep_path = tmp_dir / "llama2_rep.json"
            rep_path.write_text(json.dumps(p_rep), encoding="utf-8")
            rep_plan = load_execution_plan_json(rep_path)
            with self.assertRaises(AddressPlanningError):
                AddressPlanner().plan(rep_plan)

    def test_n32_blocks_to_m8n_remap_bit_level_and_1_5b_residual_ops(self) -> None:
        def apply_ag_remap(logical_addr: int, remap: list[int]) -> int:
            phys = 0
            for p, log_bit_idx in enumerate(remap):
                phys |= ((logical_addr >> log_bit_idx) & 1) << p
            return phys

        for n in (32, 64, 128):
            n_blocks = n // 32
            bbits = (n_blocks - 1).bit_length() if n_blocks > 1 else 0
            for seq in (32, 64):
                m_blocks = seq // 8
                sbits = (m_blocks - 1).bit_length()
                remap = n32_blocks_to_m8n_remap(n, seq=seq)
                self.assertEqual(sorted(remap), list(range(26)))
                for m_blk in range(m_blocks):
                    for n_blk in range(n_blocks):
                        for in_tile in range(32):
                            log_addr = (m_blk << (5 + bbits)) | (n_blk << 5) | in_tile
                            expected_phys = (n_blk << (5 + sbits)) | (m_blk << 5) | in_tile
                            self.assertEqual(
                                apply_ag_remap(log_addr, remap),
                                expected_phys,
                                msg=f"mismatch for n={n}, seq={seq}, m_blk={m_blk}, n_blk={n_blk}",
                            )

        cfg_15b = {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        prog = build_prefill_program(cfg_15b, kv_mode="k_local")
        expected_15b = [0, 1, 2, 3, 4, 6, 7, 5] + list(range(8, 26))
        for op_idx in (43, 44, 54):
            op = prog["operators"][op_idx]
            self.assertEqual(op["type"], "prefill_add_fp32MN_fp16MN_fp32MN")
            self.assertEqual(op["inputs"]["B"]["remapping"], expected_15b)


class TestPrefillGoldenAndInstaller(unittest.TestCase):
    def _assert_replicate_klocal_bitwise_and_dense(
        self,
        cfg: dict[str, object],
        *,
        backend: str,
        seed: int = 0,
        ffn_max_tile: int | None = None,
    ) -> None:
        res_rep = run_prefill_golden(
            cfg,
            backend=backend,
            kv_mode="replicate",
            ffn_max_tile=ffn_max_tile,
            synthetic_weights=True,
            seed=seed,
        )
        res_kl = run_prefill_golden(
            cfg,
            backend=backend,
            kv_mode="k_local",
            ffn_max_tile=ffn_max_tile,
            synthetic_weights=True,
            seed=seed,
        )
        if backend == "v9":
            for key in ("canonical_k", "canonical_v"):
                np.testing.assert_array_equal(
                    res_rep[key].view(np.uint32) if res_rep[key].dtype == np.float32 else res_rep[key].view(np.uint16),
                    res_kl[key].view(np.uint32) if res_kl[key].dtype == np.float32 else res_kl[key].view(np.uint16),
                    err_msg=f"{key} replicate vs k_local bitwise mismatch",
                )
        else:
            for key in ("canonical_k", "canonical_v"):
                self.assertGreater(_cosine_similarity(res_rep[key], res_kl[key]), 0.99999)
                self.assertLess(_rel_l2_error(res_kl[key], res_rep[key]), 1e-3)

        if backend == "v9" and res_rep["layout_plan"].pass_q_heads == res_kl["layout_plan"].pass_q_heads:
            for key in ("final", "residual"):
                np.testing.assert_array_equal(
                    res_rep[key].view(np.uint32) if res_rep[key].dtype == np.float32 else res_rep[key].view(np.uint16),
                    res_kl[key].view(np.uint32) if res_kl[key].dtype == np.float32 else res_kl[key].view(np.uint16),
                    err_msg=f"{key} replicate vs k_local bitwise mismatch under identical pass_q_heads",
                )
        else:
            rep_kl_cos = _cosine_similarity(res_rep["final_real"], res_kl["final_real"])
            rep_kl_rel = _rel_l2_error(res_rep["final_real"], res_kl["final_real"])
            self.assertGreater(rep_kl_cos, 0.99999, f"rep vs kl cos={rep_kl_cos}")
            self.assertLess(rep_kl_rel, 5e-3, f"rep vs kl rel_l2={rep_kl_rel}")

        from frontend.data_gen.data_loader import load_rope_tables, synthesize_layer_weights

        lw = synthesize_layer_weights(cfg, seed=seed)
        seq = int(cfg["sequence_length"])
        rng = np.random.default_rng(seed + 101)
        x_real = rng.uniform(-1.0, 1.0, (int(cfg["hidden_size"]), seq)).astype(np.float32)
        rope_cfg = dict(cfg)
        rope_cfg["head_dim_padded"] = res_kl["layout_plan"].head_dim_padded
        rope_cfg["rope_mode"] = "dynamic"
        rope_cfg["decode_attention_length"] = seq
        cos, sin = load_rope_tables(rope_cfg)
        ref = _dense_prefill_reference(cfg, lw, x_real, cos, sin, seq)

        for label, res in (("replicate", res_rep), ("k_local", res_kl)):
            cos_sim = _cosine_similarity(res["final_real"], ref["final"])
            rel_l2 = _rel_l2_error(res["final_real"], ref["final"])
            self.assertGreater(cos_sim, 0.9995, f"{label} cos_sim={cos_sim}, rel_l2={rel_l2}")
            self.assertLess(rel_l2, 2e-2, f"{label} rel_l2={rel_l2}")

    def test_v9_and_numpy_gqa_and_tiling_equivalence(self) -> None:
        # 7Q/7KV MHA under v9: pass_q_heads matches between replicate & k_local -> bitwise equal end-to-end
        cfg_7q7kv = {
            "hidden_size": 896,
            "intermediate_size": 1792,
            "num_attention_heads": 7,
            "num_key_value_heads": 7,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        self._assert_replicate_klocal_bitwise_and_dense(cfg_7q7kv, backend="v9", seed=0)

        # 12Q/2KV GQA under exact v9 DLL + SFU LUTs and pure numpy
        cfg_gqa = {
            "hidden_size": 896,
            "intermediate_size": 1792,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        self._assert_replicate_klocal_bitwise_and_dense(cfg_gqa, backend="v9", seed=1)
        self._assert_replicate_klocal_bitwise_and_dense(cfg_gqa, backend="numpy", seed=1)

        # Non-uniform GQA 28Q/4KV (k_local=1, 4 passes)
        cfg_nonuniform = {
            "hidden_size": 896,
            "intermediate_size": 896,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        self._assert_replicate_klocal_bitwise_and_dense(cfg_nonuniform, backend="numpy", seed=2)

        # MHA 16Q/16KV without Q/K/V bias
        cfg_mha_nobias = {
            "hidden_size": 896,
            "intermediate_size": 896,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": False,
        }
        self._assert_replicate_klocal_bitwise_and_dense(cfg_mha_nobias, backend="v9", seed=3)
        self._assert_replicate_klocal_bitwise_and_dense(cfg_mha_nobias, backend="numpy", seed=3)

        # head_dim=64 -> 128 split-half RoPE + 1/sqrt(64) scaling
        cfg_hd64 = {
            "hidden_size": 896,
            "intermediate_size": 1792,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        self._assert_replicate_klocal_bitwise_and_dense(cfg_hd64, backend="numpy", seed=4)

        # FFN K-tiling equivalence (tiled [1792, 1792] vs untiled [3584]) under v9
        cfg_tile = {
            "hidden_size": 896,
            "intermediate_size": 3584,
            "num_attention_heads": 7,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        r_untiled = run_prefill_golden(cfg_tile, backend="v9", synthetic_weights=True, seed=5)
        r_tiled = run_prefill_golden(
            cfg_tile, backend="v9", ffn_max_tile=1792, synthetic_weights=True, seed=5
        )
        self.assertEqual(r_tiled["ffn_tiles"], [1792, 1792])
        self.assertGreater(_cosine_similarity(r_untiled["final_real"], r_tiled["final_real"]), 0.9999)
        self.assertLess(_rel_l2_error(r_tiled["final_real"], r_untiled["final_real"]), 5e-3)

        # kv_padding_b < hidden_size_padded + 2-layer chaining
        cfg_2l = {
            "hidden_size": 1536,
            "hidden_size_padded": 1792,
            "intermediate_size": 1792,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 2,
            "sequence_length": 32,
            "kv_padding_a": 384,
            "kv_padding_b": 1536,
            "has_qkv_bias": True,
        }
        from frontend.data_gen.data_loader import load_rope_tables, synthesize_layer_weights

        lw0 = synthesize_layer_weights(cfg_2l, seed=10)
        lw1 = synthesize_layer_weights(cfg_2l, seed=11)
        seq = 32
        rng = np.random.default_rng(77)
        x_in = rng.uniform(-0.8, 0.8, (1536, seq)).astype(np.float32)
        cos, sin = load_rope_tables({**cfg_2l, "rope_mode": "dynamic", "decode_attention_length": seq})
        res_2l = run_prefill_golden(
            cfg_2l,
            layer_weights=[lw0, lw1],
            hidden_input=x_in,
            cos=cos[:, :seq],
            sin=sin[:, :seq],
            backend="numpy",
            kv_mode="k_local",
        )
        cfg_1l = {**cfg_2l, "num_hidden_layers": 1}
        step0 = run_prefill_golden(
            cfg_1l, layer_weights=[lw0], hidden_input=x_in, cos=cos[:, :seq], sin=sin[:, :seq], backend="numpy", kv_mode="k_local"
        )
        step1 = run_prefill_golden(
            cfg_1l, layer_weights=[lw1], hidden_input=step0["final"], cos=cos[:, :seq], sin=sin[:, :seq], backend="numpy", kv_mode="k_local"
        )
        np.testing.assert_array_equal(res_2l["final"].view(np.uint32), step1["final"].view(np.uint32))

    def test_end_to_end_golden_and_installer_and_compiled_binding(self) -> None:
        cfg_klocal = {
            "hidden_size": 896,
            "intermediate_size": 1792,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "sequence_length": 32,
            "has_qkv_bias": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            golden_dir = tmp_dir / "golden_klocal"
            install_dir = tmp_dir / "pkg_klocal"
            res = run_prefill_golden(
                cfg_klocal,
                backend="v9",
                kv_mode="k_local",
                output_dir=golden_dir,
                write_slice_text=False,
                synthetic_weights=True,
                seed=12,
            )
            self.assertEqual(res["layout_plan"].k_local, 2)
            meta = install_prefill_package(
                golden_dir=golden_dir,
                output_dir=install_dir,
                write_text=True,
            )
            self.assertNotIn("special_gemm", sys.modules)
            self.assertFalse(meta["qkt_zero_tail_initialization"])
            self.assertEqual(meta["physical_V_layout"], "SA_N8_K2_N4_per_head32")
            self.assertEqual(list(install_dir.rglob("matrix_D_zero_tail*")), [])

            manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
            program = json.loads((golden_dir / "program.json").read_text(encoding="utf-8"))
            prov = program["generation_notes"]["operator_provenance"]

            # 1. Heterogeneous KV slot weights differ across groups assigned different kv_ids
            k_proj_ops = [op for op in prov if op["stage"] == "k_proj"]
            k0_idx = int(k_proj_ops[0]["id"][2:])
            s0 = (install_dir / f"install/op{k0_idx}/slice{PHYSICAL[0]:02d}/matrix_B_linearized_128bit_0.bin").read_bytes()
            s4 = (install_dir / f"install/op{k0_idx}/slice{PHYSICAL[4]:02d}/matrix_B_linearized_128bit_0.bin").read_bytes()
            self.assertNotEqual(s0, s4)

            # 2. Dual-bank split _0/_1 bytes sum to unsplit file & broadcast B == 64B ones
            summac_idx = int([op for op in prov if op["stage"] == "attn_rmsnorm_summac"][0]["id"][2:])
            b_bytes = (install_dir / f"install/op{summac_idx}/slice00/matrix_B_linearized_128bit.bin").read_bytes()
            self.assertEqual(len(b_bytes), 64)
            self.assertTrue(np.all(np.frombuffer(b_bytes, dtype=np.float32) == 1.0))
            d_full = (install_dir / f"install/op{summac_idx}/slice00/matrix_D_linearized_128bit.bin").read_bytes()
            d0 = (install_dir / f"install/op{summac_idx}/slice00/matrix_D_linearized_128bit_0.bin").read_bytes()
            d1 = (install_dir / f"install/op{summac_idx}/slice00/matrix_D_linearized_128bit_1.bin").read_bytes()
            self.assertEqual(len(d0), len(d1))
            self.assertEqual(len(d0) + len(d1), len(d_full))

            # 3. V_NATIVE_REMAP round-trip via inverse_native_v
            vb_idx = int([op for op in prov if op["stage"] == "v_bias"][0]["id"][2:])
            self.assertEqual(program["operators"][vb_idx]["output"]["remapping"], V_NATIVE_REMAP)
            v_packed = np.fromfile(
                install_dir / f"install/op{vb_idx}/slice00/matrix_D_linearized_128bit.bin",
                dtype=np.float16,
            )
            v_golden_raw = np.fromfile(
                golden_dir / manifest["operators"][vb_idx]["slice_outputs"][0]["path"],
                dtype=np.float16,
            ).reshape(32, 32, order="F")
            np.testing.assert_array_equal(inverse_native_v(v_packed, 32), v_golden_raw)

            # 4. Compiled binding test on the 40-op baseline via real model_execplan pipeline
            cfg_base = {
                "hidden_size": 896,
                "intermediate_size": 1792,
                "num_attention_heads": 7,
                "num_key_value_heads": 1,
                "head_dim": 128,
                "sequence_length": 32,
                "kv_padding_a": 256,
                "kv_padding_b": 1024,
                "has_qkv_bias": True,
            }
            base_golden = tmp_dir / "golden_base"
            run_prefill_golden(
                cfg_base,
                backend="v9",
                kv_mode="replicate",
                output_dir=base_golden,
                write_slice_text=False,
                synthetic_weights=True,
                seed=21,
            )
            compiled_dir = tmp_dir / "compiled_base"
            base_plan = load_execution_plan_json(base_golden / "program.json")
            base_addr = AddressPlanner().plan(base_plan)
            write_install_manifest(
                base_plan,
                base_addr,
                {},
                ExecutionPlanArtifact(),
                compiled_dir,
            )
            bound_dir = tmp_dir / "bound_base"
            bound_meta = install_prefill_package(
                golden_dir=base_golden,
                output_dir=bound_dir,
                compiled_dir=compiled_dir,
                write_text=False,
            )
            self.assertEqual(bound_meta["mode"], "compiled_binding")
            self.assertEqual(bound_meta["operator_count"], 40)


class TestExportHFWeightsAndShims(unittest.TestCase):
    def _synth_hf_layer(self, rng: np.random.Generator, hidden: int, inter: int, heads: int, kv_heads: int, hd: int, *, with_bias: bool) -> dict[str, np.ndarray]:
        q_dim = heads * hd
        kv_dim = kv_heads * hd
        out = {
            "model.layers.0.self_attn.q_proj.weight": rng.uniform(-0.25, 0.25, (q_dim, hidden)),
            "model.layers.0.self_attn.k_proj.weight": rng.uniform(-0.25, 0.25, (kv_dim, hidden)),
            "model.layers.0.self_attn.v_proj.weight": rng.uniform(-0.25, 0.25, (kv_dim, hidden)),
            "model.layers.0.self_attn.o_proj.weight": rng.uniform(-0.25, 0.25, (hidden, q_dim)),
            "model.layers.0.mlp.gate_proj.weight": rng.uniform(-0.25, 0.25, (inter, hidden)),
            "model.layers.0.mlp.up_proj.weight": rng.uniform(-0.25, 0.25, (inter, hidden)),
            "model.layers.0.mlp.down_proj.weight": rng.uniform(-0.25, 0.25, (hidden, inter)),
            "model.layers.0.input_layernorm.weight": rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32),
            "model.layers.0.post_attention_layernorm.weight": rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32),
        }
        if with_bias:
            out["model.layers.0.self_attn.q_proj.bias"] = rng.uniform(-0.2, 0.2, (q_dim,)).astype(np.float32)
            out["model.layers.0.self_attn.k_proj.bias"] = rng.uniform(-0.2, 0.2, (kv_dim,)).astype(np.float32)
            out["model.layers.0.self_attn.v_proj.bias"] = rng.uniform(-0.2, 0.2, (kv_dim,)).astype(np.float32)
        return out

    def test_single_file_fp16_with_bias_roundtrip(self) -> None:
        rng = np.random.default_rng(101)
        hidden, inter, heads, kv_heads, hd = 896, 1792, 14, 2, 64
        tensors = self._synth_hf_layer(rng, hidden, inter, heads, kv_heads, hd, with_bias=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_dir = tmp_dir / "hf_fp16"
            out_dir = tmp_dir / "ndp_fp16"
            ckpt_dir.mkdir()
            (ckpt_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "hidden_size": hidden,
                        "intermediate_size": inter,
                        "num_attention_heads": heads,
                        "num_key_value_heads": kv_heads,
                        "head_dim": hd,
                        "num_hidden_layers": 1,
                        "rms_norm_eps": 1e-6,
                        "rope_theta": 1000000.0,
                    }
                ),
                encoding="utf-8",
            )
            payload = {
                k: ("F32" if ("norm" in k or "bias" in k) else "F16", v.astype(np.float32 if ("norm" in k or "bias" in k) else np.float16))
                for k, v in tensors.items()
            }
            _write_safetensors(ckpt_dir / "model.safetensors", payload)

            export_hf_checkpoint(model_dir=ckpt_dir, output_dir=out_dir, layers="0", kv_mode="auto")
            ndp_cfg = json.loads((out_dir / "config_ndp.json").read_text(encoding="utf-8"))
            self.assertTrue(ndp_cfg["has_qkv_bias"])
            self.assertEqual(ndp_cfg["kv_mode"], "k_local")
            self.assertEqual(ndp_cfg["rope_mode"], "dynamic")
            self.assertEqual(ndp_cfg["head_dim_padded"], 128)

            lw = load_layer_weights(0, config=ndp_cfg)
            np.testing.assert_array_equal(lw.q_weight, payload["model.layers.0.self_attn.q_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.k_weight, payload["model.layers.0.self_attn.k_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.v_weight, payload["model.layers.0.self_attn.v_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.out_weight, payload["model.layers.0.self_attn.o_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.ffn_gate_weight, payload["model.layers.0.mlp.gate_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.ffn_up_weight, payload["model.layers.0.mlp.up_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.ffn_down_weight, payload["model.layers.0.mlp.down_proj.weight"][1].T)
            np.testing.assert_array_equal(lw.attn_norm, payload["model.layers.0.input_layernorm.weight"][1])
            assert lw.q_bias is not None and lw.k_bias is not None and lw.v_bias is not None
            np.testing.assert_array_equal(lw.q_bias, payload["model.layers.0.self_attn.q_proj.bias"][1])

    def test_sharded_bf16_overflow_and_gemma_offset(self) -> None:
        rng = np.random.default_rng(202)
        hidden, inter, heads, kv_heads, hd = 896, 896, 7, 7, 128
        tensors = self._synth_hf_layer(rng, hidden, inter, heads, kv_heads, hd, with_bias=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_dir = tmp_dir / "hf_bf16_sharded"
            out_dir = tmp_dir / "ndp_bf16"
            ckpt_dir.mkdir()
            (ckpt_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "gemma2",
                        "hidden_size": hidden,
                        "intermediate_size": inter,
                        "num_attention_heads": heads,
                        "num_key_value_heads": kv_heads,
                        "head_dim": hd,
                        "num_hidden_layers": 1,
                        "rms_norm_eps": 1e-6,
                        "rope_theta": 10000.0,
                    }
                ),
                encoding="utf-8",
            )
            keys = sorted(tensors)
            shard1_keys = keys[: len(keys) // 2]
            shard2_keys = keys[len(keys) // 2 :]
            _write_safetensors(
                ckpt_dir / "model-00001-of-00002.safetensors",
                {k: ("BF16", tensors[k]) for k in shard1_keys},
            )
            _write_safetensors(
                ckpt_dir / "model-00002-of-00002.safetensors",
                {k: ("BF16", tensors[k]) for k in shard2_keys},
            )
            weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1_keys}
            weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2_keys})
            (ckpt_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
            )

            export_hf_checkpoint(model_dir=ckpt_dir, output_dir=out_dir, layers="0")
            ndp_cfg = json.loads((out_dir / "config_ndp.json").read_text(encoding="utf-8"))
            self.assertFalse(ndp_cfg["has_qkv_bias"])
            lw = load_layer_weights(0, config=ndp_cfg)
            self.assertIsNone(lw.q_bias)
            expected_norm = (_fp32_to_bf16_u16(tensors["model.layers.0.input_layernorm.weight"]).astype(np.uint32) << 16).view(np.float32) + np.float32(1.0)
            np.testing.assert_array_equal(lw.attn_norm, expected_norm)

            # Without Gemma norm offset
            out_no_offset = tmp_dir / "ndp_no_offset"
            export_hf_checkpoint(
                model_dir=ckpt_dir,
                output_dir=out_no_offset,
                layers="0",
                apply_gemma_norm_offset=False,
            )
            cfg_no_off = json.loads((out_no_offset / "config_ndp.json").read_text(encoding="utf-8"))
            lw_no_off = load_layer_weights(0, config=cfg_no_off)
            expected_raw_norm = (_fp32_to_bf16_u16(tensors["model.layers.0.input_layernorm.weight"]).astype(np.uint32) << 16).view(np.float32)
            np.testing.assert_array_equal(lw_no_off.attn_norm, expected_raw_norm)

            # Overflow check in BF16 -> FP16
            tensors["model.layers.0.mlp.up_proj.weight"][0, 0] = np.float32(70000.0)
            _write_safetensors(
                ckpt_dir / "model-00001-of-00002.safetensors",
                {k: ("BF16", tensors[k]) for k in shard1_keys},
            )
            _write_safetensors(
                ckpt_dir / "model-00002-of-00002.safetensors",
                {k: ("BF16", tensors[k]) for k in shard2_keys},
            )
            with self.assertRaises(OverflowError):
                export_hf_checkpoint(model_dir=ckpt_dir, output_dir=tmp_dir / "fail_ovf", layers="0")

            res_clamped = export_hf_checkpoint(
                model_dir=ckpt_dir,
                output_dir=tmp_dir / "pass_clamp",
                layers="0",
                allow_clamp=True,
            )
            lw_clamped = load_layer_weights(0, config=res_clamped["config_ndp"])
            self.assertEqual(float(lw_clamped.ffn_up_weight[0, 0]), 65504.0)

    def test_relayout_shims_and_typo_fix(self) -> None:
        shims = [
            SHIM_DIR / "relayout_gemm_local.py",
            SHIM_DIR / "relayout_regular.py",
            SHIM_DIR / "relayout_remote_sum.py",
            SHIM_DIR / "relayout_rmsnorm.py",
            SHIM_DIR / "relayout_rope.py",
            SHIM_DIR / "relayout_softmax.py",
            SINGLE_OP_DIR / "relayout_gemm_ring.py",
        ]
        for shim_path in shims:
            spec = importlib.util.spec_from_file_location(f"test_shim_{shim_path.stem}", shim_path)
            self.assertIsNotNone(spec)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertTrue(hasattr(mod, "MODEL_PARAMS"), shim_path.name)

        proc = subprocess.run(
            [sys.executable, str(SHIM_DIR / "relayout_rope.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--config", proc.stdout)

        smallsize_text = (FRONTEND_DIR / "adapters" / "cgraph" / "generate_golden_smallsize.py").read_text(encoding="utf-8")
        self.assertIn("blk.0_ffn_gate_par-0_op-mul", smallsize_text)
        self.assertNotIn("blk.0_ffn_gate_par-0_op_mul", smallsize_text)


if __name__ == "__main__":
    unittest.main()
