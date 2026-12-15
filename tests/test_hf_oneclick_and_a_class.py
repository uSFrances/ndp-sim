"""Tests for one-click HF pipeline, boundary A-class models, and hardware contract auditing."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from frontend.adapters.hf import has_safetensors_weights, parse_hf_config_to_ndp
from frontend.cli import run_pipeline
from frontend.paths import HF_PRESETS_DIR, KV_CACHE_DIR, REPO_ROOT as ROOT
from frontend.program_gen.contract_audit import (
    ContractAuditError,
    apply_ag_remapping,
    audit_decode_program,
    audit_prefill_program,
)
from frontend.program_gen.decode import generate_optimized_program_json
from frontend.program_gen.prefill import build_prefill_program, n32_blocks_to_m8n_remap


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Serialize *tensors* into a standard HuggingFace ``.safetensors`` binary file."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        contig = np.ascontiguousarray(arr)
        if contig.dtype == np.float16:
            dt = "F16"
        elif contig.dtype == np.float32:
            dt = "F32"
        else:
            raise ValueError(f"Unsupported test dtype {contig.dtype}")
        raw = contig.astype(contig.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(contig.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


class HFConfigAdapterAndPresetTests(unittest.TestCase):
    def test_four_boundary_presets_parse_accurately(self) -> None:
        q05 = parse_hf_config_to_ndp(HF_PRESETS_DIR / "qwen2_5_0_5b", num_hidden_layers=1)
        self.assertEqual(q05["hidden_size"], 896)
        self.assertEqual(q05["hidden_size_padded"], 896)
        self.assertEqual(q05["intermediate_size_padded"], 5376)
        self.assertEqual(q05["head_dim"], 64)
        self.assertEqual(q05["head_dim_padded"], 128)
        self.assertEqual(q05["attention_passes"], 2)
        self.assertTrue(q05["has_qkv_bias"])
        self.assertFalse(q05["has_o_bias"])
        self.assertEqual(q05["rope_mode"], "dynamic")
        self.assertEqual(q05["kv_cache_initial_length"], q05["sequence_length"])
        self.assertEqual(q05["decode_steps"], 1)

        q7 = parse_hf_config_to_ndp(HF_PRESETS_DIR / "qwen2_5_7b", num_hidden_layers=1)
        self.assertEqual(q7["hidden_size_padded"], 3584)
        self.assertEqual(q7["intermediate_size_padded"], 19712)
        self.assertEqual(q7["attention_passes"], 4)
        self.assertEqual(q7["heads_per_pass"], 7)

        l8 = parse_hf_config_to_ndp(HF_PRESETS_DIR / "llama3_1_8b", num_hidden_layers=1)
        self.assertEqual(l8["hidden_size_padded"], 4480)
        self.assertEqual(l8["attention_passes"], 5)
        self.assertFalse(l8["has_qkv_bias"])
        self.assertFalse(l8["has_o_bias"])
        self.assertEqual(l8["rope_theta"], 500000.0)
        self.assertIn("rope_scaling", l8)
        self.assertEqual(l8["rope_mode"], "dynamic")

        l2 = parse_hf_config_to_ndp(HF_PRESETS_DIR / "llama2_7b", num_hidden_layers=1)
        self.assertEqual(l2["hidden_size_padded"], 4480)
        self.assertEqual(l2["num_key_value_heads"], 32)
        self.assertFalse(l2["has_qkv_bias"])
        self.assertEqual(l2["rope_mode"], "table")


class BoundaryAClassAuditTests(unittest.TestCase):
    def test_all_four_boundary_models_pass_k_local_prefill_and_decode_audit(self) -> None:
        for preset in ("qwen2_5_0_5b", "qwen2_5_7b", "llama3_1_8b", "llama2_7b"):
            with self.subTest(preset=preset):
                cfg = parse_hf_config_to_ndp(HF_PRESETS_DIR / preset, num_hidden_layers=1, kv_mode="k_local")
                pre = build_prefill_program(cfg, kv_mode="k_local")
                pre_rep = audit_prefill_program(pre, check_address_plan=True, raise_on_error=True)
                self.assertTrue(pre_rep["ok"])
                self.assertTrue(pre_rep["address_plan"]["fits"])
                self.assertLess(pre_rep["address_plan"]["peak_row_used"], 6144)

                with tempfile.TemporaryDirectory(dir=ROOT) as td:
                    tp = Path(td)
                    cfg_p = tp / "cfg.json"
                    dec_p = tp / "dec.json"
                    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
                    generate_optimized_program_json(cfg_p, None, output_path=dec_p, kv_mode="k_local", num_layers=1)
                    dec = json.loads(dec_p.read_text(encoding="utf-8"))
                    dec_rep = audit_decode_program(dec, check_address_plan=True, raise_on_error=True)
                    self.assertTrue(dec_rep["ok"])
                    self.assertTrue(dec_rep["address_plan"]["fits"])
                    self.assertLess(dec_rep["address_plan"]["peak_row_used"], 6144)

    def test_qwen25_7b_ffn_k_tiling_respects_hardware_limits(self) -> None:
        cfg = parse_hf_config_to_ndp(HF_PRESETS_DIR / "qwen2_5_7b", num_hidden_layers=1, kv_mode="k_local")
        pre = build_prefill_program(cfg, kv_mode="k_local")
        self.assertEqual(pre["generation_notes"]["ffn_tiles"], [10752, 8960])
        rep = audit_prefill_program(pre, raise_on_error=True)
        self.assertTrue(rep["ok"])

    def test_llama2_7b_k_local_fits_while_replicate_overflows_dram(self) -> None:
        cfg_rep = parse_hf_config_to_ndp(HF_PRESETS_DIR / "llama2_7b", num_hidden_layers=1, kv_mode="replicate")
        pre_rep_prog = build_prefill_program(cfg_rep, kv_mode="replicate")
        with self.assertRaises(ContractAuditError):
            audit_prefill_program(pre_rep_prog, check_address_plan=True, raise_on_error=True)

        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            tp = Path(td)
            cfg_p = tp / "cfg.json"
            dec_p = tp / "dec.json"
            cfg_p.write_text(json.dumps(cfg_rep), encoding="utf-8")
            generate_optimized_program_json(cfg_p, None, output_path=dec_p, kv_mode="replicate", num_layers=1)
            dec_rep_prog = json.loads(dec_p.read_text(encoding="utf-8"))
            with self.assertRaises(ContractAuditError):
                audit_decode_program(dec_rep_prog, check_address_plan=True, raise_on_error=True)


class ContractAuditNegativeTests(unittest.TestCase):
    def test_inverted_n32_blocks_to_m8n_remap_is_rejected(self) -> None:
        # Use asymmetric seq=64, h_slice=64 so forward != inverse permutation.
        fwd = n32_blocks_to_m8n_remap(64, 64)
        inv = [0] * 26
        for p, s in enumerate(fwd):
            inv[s] = p
        self.assertNotEqual(fwd, inv)
        self.assertEqual(apply_ag_remapping(64, fwd) >> 5, 1)
        self.assertNotEqual(apply_ag_remapping(64, inv) >> 5, 1)

        cfg = parse_hf_config_to_ndp(HF_PRESETS_DIR / "qwen2_5_0_5b", num_hidden_layers=1, sequence_length=64)
        # Force h_slice=64 (hidden_size_padded=1792) for asymmetric bit-swap test
        cfg["hidden_size_padded"] = 1792
        prog = build_prefill_program(cfg, seq_len=64, kv_mode="k_local")
        prov = {e["id"]: e for e in prog["generation_notes"]["operator_provenance"]}
        fres = next(op for op in prog["operators"] if prov.get(op["id"], {}).get("stage") == "ffn_residual_add")
        fres["inputs"]["B"]["remapping"] = inv
        with self.assertRaises(ContractAuditError):
            audit_prefill_program(prog, check_address_plan=False, raise_on_error=True)

    def test_bk_overflow_qkt_an_and_bank_interleave_mismatch_are_rejected(self) -> None:
        cfg = parse_hf_config_to_ndp(HF_PRESETS_DIR / "qwen2_5_0_5b", num_hidden_layers=1, kv_mode="k_local")

        # 1. b_k > 16383
        p1 = build_prefill_program(cfg, kv_mode="k_local")
        ring = next(op for op in p1["operators"] if op["type"] == "prefill_gemm_ring_4slice")
        ring["inputs"]["B"]["shape"][0] = 16400
        with self.assertRaisesRegex(ContractAuditError, "16383"):
            audit_prefill_program(p1, check_address_plan=False, raise_on_error=True)

        # 2. QKT remote_sum a_n != 4
        p2 = build_prefill_program(cfg, kv_mode="k_local")
        qkt_sum = next(op for op in p2["operators"] if op["type"] == "prefill_remote_sum_qkt_4slice_fp32MN_fp32MN")
        qkt_sum["inputs"]["A"]["shape"][2] = 8
        with self.assertRaisesRegex(ContractAuditError, "a_n == 4"):
            audit_prefill_program(p2, check_address_plan=False, raise_on_error=True)

        # 3. Producer/consumer bank_interleave mismatch
        p3 = build_prefill_program(cfg, kv_mode="k_local")
        prov = {e["id"]: e for e in p3["generation_notes"]["operator_provenance"]}
        silu = next(op for op in p3["operators"] if prov.get(op["id"], {}).get("stage") == "ffn_silu")
        silu["inputs"]["A"]["bank_interleave"] = 2
        with self.assertRaisesRegex(ContractAuditError, "bank_interleave mismatch"):
            audit_prefill_program(p3, check_address_plan=False, raise_on_error=True)


class OneClickHFEndToEndTests(unittest.TestCase):
    def test_safetensors_hf_dir_oneclick_compile_and_pack(self) -> None:
        rng = np.random.default_rng(123)
        h_size = 896
        inter = 896
        n_q = 7
        n_kv = 1
        hd = 64
        q_dim = n_q * hd
        kv_dim = n_kv * hd

        hf_cfg = {
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "hidden_size": h_size,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "attention_bias": True,
        }

        def w_f16(rows: int, cols: int, scale: float = 0.02) -> np.ndarray:
            return (rng.standard_normal((rows, cols)) * scale).astype(np.float16)

        def b_f32(size: int, scale: float = 0.01) -> np.ndarray:
            return (rng.standard_normal((size,)) * scale).astype(np.float32)

        tensors = {
            "model.layers.0.input_layernorm.weight": rng.uniform(0.8, 1.2, size=(h_size,)).astype(np.float32),
            "model.layers.0.post_attention_layernorm.weight": rng.uniform(0.8, 1.2, size=(h_size,)).astype(np.float32),
            "model.layers.0.self_attn.q_proj.weight": w_f16(q_dim, h_size),
            "model.layers.0.self_attn.k_proj.weight": w_f16(kv_dim, h_size),
            "model.layers.0.self_attn.v_proj.weight": w_f16(kv_dim, h_size),
            "model.layers.0.self_attn.o_proj.weight": w_f16(h_size, q_dim),
            "model.layers.0.self_attn.q_proj.bias": b_f32(q_dim),
            "model.layers.0.self_attn.k_proj.bias": b_f32(kv_dim),
            "model.layers.0.self_attn.v_proj.bias": b_f32(kv_dim),
            "model.layers.0.mlp.gate_proj.weight": w_f16(inter, h_size),
            "model.layers.0.mlp.up_proj.weight": w_f16(inter, h_size),
            "model.layers.0.mlp.down_proj.weight": w_f16(h_size, inter),
        }

        before_kv_files = set(KV_CACHE_DIR.glob("*")) if KV_CACHE_DIR.is_dir() else set()
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as td:
                root = Path(td)
                hf_dir = root / "mini_hf"
                hf_dir.mkdir()
                (hf_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
                _write_safetensors(hf_dir / "model.safetensors", tensors)
                self.assertTrue(has_safetensors_weights(hf_dir))

                out_dir = root / "campaign"
                report = run_pipeline(
                    hf_dir=hf_dir,
                    output_dir=out_dir,
                    mode="both",
                    kv_mode="k_local",
                    layers="0",
                    seq_len=32,
                    compile_execplan=True,
                    pack=True,
                    audit=True,
                    check_parity=True,
                    threads=2,
                    seed=0,
                    overwrite=True,
                )

                self.assertFalse(report["RTL_executed"])
                self.assertEqual(report["source"], "hf_safetensors")
                self.assertFalse(report["synthetic_weights"])
                self.assertGreaterEqual(report["prefill"]["parity"]["dense_ref_cos_sim"], 0.9999)
                self.assertGreaterEqual(report["prefill"]["parity"]["k_local_vs_replicate_cos_sim"], 0.9999)
                self.assertGreaterEqual(report["decode"]["parity"]["k_local_vs_replicate_cos_sim"], 0.9999)
                self.assertTrue(report["prefill"]["audit"]["ok"])
                self.assertTrue(report["decode"]["audit"]["ok"])
                self.assertTrue((out_dir / "prefill" / "compiled" / "sca_cfg.json").is_file())
                self.assertTrue((out_dir / "prefill" / "package" / "install_manifest.json").is_file())
                self.assertTrue((out_dir / "decode" / "compiled" / "sca_cfg.json").is_file())
                self.assertTrue((out_dir / "decode" / "package" / "decode_package_manifest.json").is_file())
                self.assertGreater(report["decode"]["pack"]["validation"]["package_files"], 0)
        finally:
            if KV_CACHE_DIR.is_dir():
                for p in KV_CACHE_DIR.glob("*"):
                    if p not in before_kv_files and p.is_file():
                        p.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
