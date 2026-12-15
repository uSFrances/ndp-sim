from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.paths import (  # noqa: E402
    EXECPLAN_DIR,
    FRONTEND_DIR,
    MODEL_CONFIGS_DIR,
    ROPE_DIR,
    ensure_sys_path,
)

ensure_sys_path()

from frontend.data_gen.data_loader import LayerWeights, KVCache, build_rope_tables  # noqa: E402
from frontend.data_gen.decode_ops import build_decode_golden_cases_optimized, load_decode_config  # noqa: E402
from frontend.data_gen.decode_ops_full import build_decode_golden_cases_optimized_padded  # noqa: E402
from execution_plan_generator.address_planner import (  # noqa: E402
    AddressPlanner,
    AddressPlanningError,
)
from execution_plan_generator.json_loader import load_execution_plan_json  # noqa: E402
from execution_plan_generator.models import InputSourceType  # noqa: E402
from frontend.program_gen.decode import generate_optimized_program_json  # noqa: E402
from frontend.layout_plan import derive_layout_plan, is_multi_pass_config  # noqa: E402
from frontend.data_gen.decode_installer import generate_decode_install  # noqa: E402
from frontend.data_gen.decode_validator import (  # noqa: E402
    _validate_gemv,
    _validate_golden_manifest,
    _validate_passthrough,
)


def _load_opt_golden_module():
    path = FRONTEND_DIR / "data_gen" / "decode_golden.py"
    spec = importlib.util.spec_from_file_location("decode_golden_opt_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_config(**overrides) -> dict[str, object]:
    cfg: dict[str, object] = {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sequence_length": 32,
        "slice_per_head": 4,
        "used_slices": 28,
        "kv_slice_count": 4,
        "kv_cache_initial_length": 32,
        "decode_steps": 1,
        "decode_attention_length": 32,
        "random_seed": 0,
        "rope_mode": "dynamic",
        "rope_query_position": 17,
        "rope_theta": 10000.0,
    }
    cfg.update(overrides)
    return cfg


MODEL_MATRIX = [
    ("Qwen2.5-0.5B", 896, 4864, 14, 2, 64, 2, 2, 5376, 128),
    ("Qwen2.5-1.5B", 1536, 8960, 12, 2, 128, 2, 1, 8960, 128),
    ("DeepSeek-Coder-1.3B", 2048, 5504, 16, 16, 128, 3, 3, 6272, 128),
    ("LLaMA-3.2-1B", 2048, 8192, 32, 8, 64, 5, 2, 8960, 128),
    ("Qwen2.5-3B", 2048, 11008, 16, 2, 128, 3, 1, 11648, 128),
    ("LLaMA-3.2-3B", 3072, 8192, 24, 8, 128, 4, 2, 8960, 128),
    ("Qwen2.5-7B", 3584, 18944, 28, 4, 128, 4, 2, 19712, 128),
    ("LLaMA-2-7B", 4096, 11008, 32, 32, 128, 5, 5, 11648, 128),
    ("LLaMA-3.1-8B", 4096, 14336, 32, 8, 128, 5, 2, 14336, 128),
    ("Mistral-7B", 4096, 14336, 32, 8, 128, 5, 2, 14336, 128),
    ("InternLM2-7B", 4096, 14336, 32, 8, 128, 5, 2, 14336, 128),
    ("Gemma-2-2B", 2304, 9216, 8, 4, 256, 2, 1, 9856, 256),
]


def _make_synthetic_inputs(
    cfg: dict[str, object],
    *,
    seed: int = 123,
) -> tuple[LayerWeights, KVCache, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    attn_len = int(cfg["decode_attention_length"])
    has_qkv_bias = bool(cfg.get("has_qkv_bias", True))

    weights = LayerWeights(
        q_weight=rng.uniform(-0.15, 0.15, (hidden, q_dim)).astype(np.float16),
        q_bias=rng.uniform(-0.2, 0.2, q_dim).astype(np.float32) if has_qkv_bias else None,
        k_weight=rng.uniform(-0.15, 0.15, (hidden, kv_dim)).astype(np.float16),
        k_bias=rng.uniform(-0.2, 0.2, kv_dim).astype(np.float32) if has_qkv_bias else None,
        v_weight=rng.uniform(-0.15, 0.15, (hidden, kv_dim)).astype(np.float16),
        v_bias=rng.uniform(-0.2, 0.2, kv_dim).astype(np.float32) if has_qkv_bias else None,
        out_weight=rng.uniform(-0.15, 0.15, (q_dim, hidden)).astype(np.float16),
        attn_norm=rng.uniform(0.7, 1.3, hidden).astype(np.float32),
        ffn_gate_weight=rng.uniform(-0.15, 0.15, (hidden, inter)).astype(np.float16),
        ffn_up_weight=rng.uniform(-0.15, 0.15, (hidden, inter)).astype(np.float16),
        ffn_down_weight=rng.uniform(-0.15, 0.15, (inter, hidden)).astype(np.float16),
        ffn_norm=rng.uniform(0.7, 1.3, hidden).astype(np.float32),
    )
    kv_cache = KVCache(
        k_cache=rng.uniform(-0.2, 0.2, (head_dim, attn_len, kv_heads)).astype(np.float16),
        v_cache=rng.uniform(-0.2, 0.2, (head_dim, attn_len, kv_heads)).astype(np.float16),
    )
    hidden_in = rng.uniform(-0.8, 0.8, hidden).astype(np.float32)
    mask_full = rng.uniform(-0.4, 0.4, (attn_len, heads)).astype(np.float32)
    return weights, kv_cache, hidden_in, mask_full


def _dense_decode_reference(
    cfg: dict[str, object],
    weights: LayerWeights,
    kv_cache: KVCache,
    hidden_in: np.ndarray,
    mask_full: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent unpadded dense reference with exact real head_dim RoPE & sm_scale.

    Returns ``(attn_residual_out, ffn_final_out)``.
    """
    hidden = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    q_per_kv = heads // kv_heads
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    attn_len = int(cfg["decode_attention_length"])
    pos = int(cfg.get("rope_query_position", attn_len))
    theta = float(cfg.get("rope_theta", 10000.0))

    x = hidden_in.astype(np.float32)
    inv_rms = np.float32(1.0 / math.sqrt(float(np.mean(x ** 2, dtype=np.float64)) + eps))
    x_norm = ((x * inv_rms) * weights.attn_norm).astype(np.float16)

    q = (x_norm.astype(np.float32) @ weights.q_weight.astype(np.float32)).astype(np.float16)
    q_f32 = q.astype(np.float32)
    if weights.q_bias is not None:
        q_f32 = q_f32 + weights.q_bias

    cos_t, sin_t = build_rope_tables(head_dim, pos + 1, rope_theta=theta)
    half = head_dim // 2
    cos_h = np.concatenate([cos_t[:, pos], cos_t[:, pos]])
    sin_h = np.concatenate([sin_t[:, pos], -sin_t[:, pos]])

    q_heads = q_f32.reshape(heads, head_dim)
    attn_out_heads = np.empty((heads, head_dim), dtype=np.float16)
    sm_scale = np.float32(1.0 / math.sqrt(float(head_dim)))
    for h in range(heads):
        q_h = q_heads[h]
        q_sin = q_h * sin_h
        q_rot = (q_h * cos_h + np.concatenate([q_sin[half:], q_sin[:half]])).astype(
            np.float16
        ).astype(np.float32)
        kv_id = h // q_per_kv
        k_h = kv_cache.k_cache[:, :, kv_id].astype(np.float32)  # (head_dim, attn_len)
        v_h = kv_cache.v_cache[:, :, kv_id].astype(np.float32)
        scores = (q_rot @ k_h) * sm_scale + mask_full[:, h]
        scores_shift = scores - np.max(scores)
        probs = np.exp(scores_shift)
        probs = (probs / np.sum(probs)).astype(np.float16).astype(np.float32)
        attn_out_heads[h] = (v_h @ probs).astype(np.float16)

    out_proj = (
        attn_out_heads.reshape(-1).astype(np.float32)
        @ weights.out_weight.astype(np.float32)
    ).astype(np.float16)
    res1 = (x + out_proj.astype(np.float32)).astype(np.float32)

    inv_rms2 = np.float32(1.0 / math.sqrt(float(np.mean(res1 ** 2, dtype=np.float64)) + eps))
    x2 = ((res1 * inv_rms2) * weights.ffn_norm).astype(np.float16).astype(np.float32)
    gate = (x2 @ weights.ffn_gate_weight.astype(np.float32)).astype(np.float16).astype(np.float32)
    up = (x2 @ weights.ffn_up_weight.astype(np.float32)).astype(np.float16).astype(np.float32)
    silu_g = gate / (1.0 + np.exp(-gate))
    glu = (silu_g * up).astype(np.float16).astype(np.float32)
    down = (glu @ weights.ffn_down_weight.astype(np.float32)).astype(np.float16).astype(np.float32)
    return res1, (res1 + down).astype(np.float32)


class LayoutPlanTests(unittest.TestCase):
    def test_a_class_and_gemma_model_matrix(self) -> None:
        for (
            name,
            hidden,
            inter,
            heads,
            kv_heads,
            hd,
            exp_passes,
            exp_k_local,
            exp_inter_p,
            exp_hd_p,
        ) in MODEL_MATRIX:
            with self.subTest(model=name):
                cfg = _base_config(
                    hidden_size=hidden,
                    intermediate_size=inter,
                    num_attention_heads=heads,
                    num_key_value_heads=kv_heads,
                    head_dim=hd,
                )
                self.assertTrue(
                    is_multi_pass_config(cfg),
                    f"{name} should dispatch to multi-pass builder",
                )
                plan = derive_layout_plan(cfg, kv_mode="k_local")
                self.assertEqual(plan.attention_passes, exp_passes)
                self.assertEqual(plan.k_local, exp_k_local)
                self.assertEqual(plan.intermediate_size_padded, exp_inter_p)
                self.assertEqual(plan.intermediate_size_padded % 896, 0)
                self.assertEqual(plan.head_dim_padded, exp_hd_p)
                self.assertLessEqual(
                    plan.weight_mib_per_slice,
                    24.0,
                    f"{name} exceeds 24 MiB/slice DRAM budget",
                )
                # Check every real Q head placed once with matching KV head
                placed = [q for row in plan.pass_q_heads for q in row if q is not None]
                self.assertEqual(sorted(placed), list(range(heads)))
                q_per_kv = heads // kv_heads
                for p_idx, row in enumerate(plan.pass_q_heads):
                    s_idx = plan.pass_to_slot[p_idx]
                    for g_idx, q_id in enumerate(row):
                        if q_id is not None:
                            self.assertEqual(
                                plan.slot_kv[s_idx][g_idx], q_id // q_per_kv
                            )

    def test_opt_in_ffn_align_448_and_kv_pad_128(self) -> None:
        cfg = _base_config(hidden_size=3584, intermediate_size=14336, num_attention_heads=28, num_key_value_heads=4)
        plan_448 = derive_layout_plan(cfg, ffn_align=448, kv_pad_power_of_two=False)
        self.assertEqual(plan_448.ffn_align, 448)
        self.assertEqual(plan_448.intermediate_size_padded, 14336)
        self.assertEqual(plan_448.kv_padding_b, 3584)
        self.assertEqual(plan_448.kv_padding_a, 896)

        cfg2 = _base_config(hidden_size=1536, intermediate_size=4864, num_attention_heads=12, num_key_value_heads=2)
        plan2 = derive_layout_plan(cfg2, ffn_align=448, kv_pad_power_of_two=False)
        self.assertEqual(plan2.intermediate_size_padded, 4928)  # 11 * 448
        self.assertEqual(plan2.kv_padding_b, 1536)


class DynamicRopeTests(unittest.TestCase):
    def test_dynamic_rope_matches_static_table(self) -> None:
        cos_bin = ROPE_DIR / "rope_neox_cos_float32_ne2_512.bin"
        sin_bin = ROPE_DIR / "rope_neox_sin_float32_ne2_512.bin"
        if not cos_bin.is_file() or not sin_bin.is_file():
            self.skipTest("static rope_fp32 bins absent")
        cos_ref = np.fromfile(cos_bin, dtype=np.float32).reshape((64, 512), order="F")
        sin_ref = np.fromfile(sin_bin, dtype=np.float32).reshape((64, 512), order="F")
        cos_dyn, sin_dyn = build_rope_tables(128, 512, rope_theta=10000.0)
        self.assertLess(float(np.max(np.abs(cos_dyn - cos_ref))), 2e-4)
        self.assertLess(float(np.max(np.abs(sin_dyn - sin_ref))), 2e-4)

    def test_head_dim_64_padding_and_rope_scalings(self) -> None:
        cos_p, sin_p = build_rope_tables(64, 64, rope_theta=1000000.0, head_dim_padded=128)
        self.assertEqual(cos_p.shape, (64, 64))
        np.testing.assert_array_equal(cos_p[32:], np.ones((32, 64), dtype=np.float32))
        np.testing.assert_array_equal(sin_p[32:], np.zeros((32, 64), dtype=np.float32))

        for scaling in (
            {"rope_type": "linear", "factor": 2.0},
            {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768},
        ):
            c, s = build_rope_tables(128, 128, rope_theta=500000.0, rope_scaling=scaling)
            self.assertTrue(np.all(np.isfinite(c)) and np.all(np.isfinite(s)))

        with self.assertRaises(ValueError):
            build_rope_tables(128, 64, rope_scaling={"rope_type": "unknown", "factor": 2.0})


class ProgramJsonAndAddressPlannerTests(unittest.TestCase):
    def test_qwen1_5b_baseline_58_op_exact_parity(self) -> None:
        cfg = MODEL_CONFIGS_DIR / "config_full_rope.json"
        ref_path = EXECPLAN_DIR / "examples" / "layer0_decode_optimized_full_rope.json"
        if not cfg.is_file() or not ref_path.is_file():
            self.skipTest("1.5B baseline config or example absent")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            out_path = Path(tmp) / "layer0_decode_optimized_full_rope.json"
            generate_optimized_program_json(cfg, None, out_path)
            self.assertEqual(
                out_path.read_text(encoding="utf-8"),
                ref_path.read_text(encoding="utf-8"),
            )

    def _plan_and_check(
        self,
        cfg_dict: dict[str, object],
        *,
        kv_mode: str | None = None,
        num_layers: int | None = None,
    ):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "cfg.json"
            prog_path = tmp_dir / "prog.json"
            cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
            generate_optimized_program_json(
                cfg_path,
                None,
                prog_path,
                kv_mode=kv_mode,
                num_layers=num_layers,
            )
            exec_in = load_execution_plan_json(prog_path)
            plan = AddressPlanner().plan(exec_in)

            op_map = {op.op_id: op for op in exec_in.operators}
            for op in exec_in.operators:
                for inp in op.inputs.values():
                    if inp.source.source_type == InputSourceType.OPERATOR:
                        src_op = op_map[inp.source.operator_id]  # type: ignore[index]
                        src_elems = int(np.prod(src_op.output.shape))
                        dst_elems = int(np.prod(inp.shape))
                        if src_elems <= 1 and dst_elems > 1:
                            continue
                        self.assertEqual(
                            inp.bank_interleave,
                            src_op.output.bank_interleave,
                            f"bank_interleave mismatch {src_op.op_id} -> {op.op_id}",
                        )
            return exec_in, plan

    def test_compiler_loader_and_address_planner_across_models(self) -> None:
        targets = [
            ("Qwen2.5-0.5B", _base_config(hidden_size=896, intermediate_size=4864, num_attention_heads=14, num_key_value_heads=2, head_dim=64), "k_local", None),
            ("Qwen2.5-1.5B-rep", _base_config(), "replicate", None),
            ("Qwen2.5-1.5B-k_local", _base_config(), "k_local", None),
            ("DeepSeek-Coder-1.3B", _base_config(hidden_size=2048, intermediate_size=5504, num_attention_heads=16, num_key_value_heads=16, head_dim=128), "k_local", None),
            ("Qwen2.5-3B", _base_config(hidden_size=2048, intermediate_size=11008, num_attention_heads=16, num_key_value_heads=2, head_dim=128), "k_local", None),
            ("Qwen2.5-7B", _base_config(hidden_size=3584, intermediate_size=18944, num_attention_heads=28, num_key_value_heads=4, head_dim=128), "k_local", None),
            ("LLaMA-3.1-8B", _base_config(hidden_size=4096, intermediate_size=14336, num_attention_heads=32, num_key_value_heads=8, head_dim=128, has_qkv_bias=False, rms_norm_eps=1e-5), "k_local", None),
            ("LLaMA-2-7B-k_local", _base_config(hidden_size=4096, intermediate_size=11008, num_attention_heads=32, num_key_value_heads=32, head_dim=128), "k_local", None),
            ("Gemma-2-2B", _base_config(hidden_size=2304, intermediate_size=9216, num_attention_heads=8, num_key_value_heads=4, head_dim=256), "k_local", None),
        ]
        for label, cfg, mode, layers in targets:
            with self.subTest(target=label):
                exec_in, addr_plan = self._plan_and_check(cfg, kv_mode=mode, num_layers=layers)
                self.assertGreater(len(exec_in.operators), 40)
                self.assertGreater(len(addr_plan.assignments), 0)
                if label == "LLaMA-3.1-8B":
                    self.assertAlmostEqual(exec_in.rms_norm_eps or 0.0, 1e-5)
                    # Q/K fp16->fp32 widen decode_add_fp16N_fp32N_fp32N retained, v_add_residual omitted
                    self.assertFalse(
                        any(op.op_type == "decode_add_fp32N_fp16N_fp16N" for op in exec_in.operators)
                    )
                    self.assertTrue(
                        any(op.op_type == "decode_add_fp16N_fp32N_fp32N" for op in exec_in.operators)
                    )

        # LLaMA-2-7B under replicate must overflow DRAM (> 6144 rows)
        with self.assertRaises(AddressPlanningError):
            self._plan_and_check(
                _base_config(
                    hidden_size=4096,
                    intermediate_size=11008,
                    num_attention_heads=32,
                    num_key_value_heads=32,
                    head_dim=128,
                ),
                kv_mode="replicate",
            )

        # 2-layer Qwen2.5-1.5B wiring & DRAM fit
        exec_2l, _ = self._plan_and_check(_base_config(), kv_mode="k_local", num_layers=2)
        ops = exec_2l.operators
        layer_len = len(ops) // 2
        self.assertEqual(len(ops), 2 * layer_len)
        l0_last = ops[layer_len - 1]
        l1_attn_sum = ops[layer_len]
        self.assertEqual(l1_attn_sum.inputs["A"].source.source_type, InputSourceType.OPERATOR)
        self.assertEqual(l1_attn_sum.inputs["A"].source.operator_id, l0_last.op_id)
        l1_kv_sum = next(
            op for op in ops[layer_len:] if op.op_type == "prefill_remote_summac_4slice_fp32MN_fp32MN"
        )
        self.assertEqual(l1_kv_sum.inputs["A"].source.source_type, InputSourceType.EXTERNAL)


class NumericalEquivalenceTests(unittest.TestCase):
    def test_k_local_matches_replicate_and_zeroes_dummy_heads(self) -> None:
        configs = [
            ("GQA-12Q-2KV", _base_config(hidden_size=1536, intermediate_size=896, num_attention_heads=12, num_key_value_heads=2, head_dim=128)),
            ("NonUniform-28Q-4KV", _base_config(hidden_size=896, intermediate_size=896, num_attention_heads=28, num_key_value_heads=4, head_dim=128)),
            ("MHA-16Q-16KV-nobias", _base_config(hidden_size=896, intermediate_size=896, num_attention_heads=16, num_key_value_heads=16, head_dim=128, has_qkv_bias=False)),
        ]
        for label, cfg in configs:
            with self.subTest(case=label):
                w, kv, hidden_in, mask_full = _make_synthetic_inputs(cfg, seed=7)
                rep_cases = build_decode_golden_cases_optimized_padded(
                    cfg, weights=w, kv_cache=kv, kv_mode="replicate",
                    hidden_input=hidden_in, attn_mask_full=mask_full,
                )
                kloc_cases = build_decode_golden_cases_optimized_padded(
                    cfg, weights=w, kv_cache=kv, kv_mode="k_local",
                    hidden_input=hidden_in, attn_mask_full=mask_full,
                )
                rep_final = rep_cases[-1].output.reshape(-1)
                kloc_final = kloc_cases[-1].output.reshape(-1)
                hidden_real = int(cfg["hidden_size"])
                np.testing.assert_allclose(kloc_final[:hidden_real], rep_final[:hidden_real], atol=3e-2, rtol=3e-2)
                np.testing.assert_array_equal(kloc_final[hidden_real:], np.zeros_like(kloc_final[hidden_real:]))

                # Canonical k_rope_merge_s* matches replicate k_rope_merge per kv_id
                plan = derive_layout_plan(cfg, kv_mode="k_local")
                rep_k_merge = next(c for c in rep_cases if c.instance_id == "k_rope_merge").output.reshape(
                    int(cfg["head_dim"]), int(cfg["num_key_value_heads"]), order="F"
                )
                kloc_k_by_slot = {
                    c.kv_slot: c.output.reshape(int(cfg["head_dim"]), plan.groups, order="F")
                    for c in kloc_cases
                    if c.instance_id.startswith("k_rope_merge_s")
                }
                for kv_id, (g_idx, s_idx) in plan.canonical_kv_map.items():
                    np.testing.assert_allclose(
                        kloc_k_by_slot[s_idx][:, g_idx],
                        rep_k_merge[:, kv_id],
                        atol=1e-3,
                        rtol=1e-3,
                    )

    def test_head_dim_64_matches_dense_reference_and_attn_len_64(self) -> None:
        cfg = _base_config(
            hidden_size=896,
            intermediate_size=896,
            num_attention_heads=14,
            num_key_value_heads=2,
            head_dim=64,
            decode_attention_length=64,
            kv_cache_initial_length=64,
            sequence_length=64,
            rope_query_position=19,
            rms_norm_eps=1e-5,
        )
        w, kv, hidden_in, mask_full = _make_synthetic_inputs(cfg, seed=19)
        cases = build_decode_golden_cases_optimized(
            {**cfg, "kv_mode": "k_local"}, weights=w, kv_cache=kv
        )
        # Re-run explicit k_local with fixed hidden_in / mask_full
        kloc_cases = build_decode_golden_cases_optimized_padded(
            cfg, weights=w, kv_cache=kv, kv_mode="k_local",
            hidden_input=hidden_in, attn_mask_full=mask_full,
        )
        self.assertGreater(len(cases), 50)
        dense_res1, dense_out = _dense_decode_reference(cfg, w, kv, hidden_in, mask_full)
        kloc_res1 = next(
            c for c in kloc_cases if c.instance_id == "out_add_residual_p1"
        ).output.reshape(-1)[:896]
        np.testing.assert_allclose(kloc_res1, dense_res1, atol=2e-3, rtol=2e-3)
        kloc_out = kloc_cases[-1].output.reshape(-1)[:896]
        np.testing.assert_allclose(kloc_out, dense_out, atol=2e-2, rtol=1e-2)
        sv_case = next(c for c in kloc_cases if c.instance_id == "attn_sv_p0")
        self.assertEqual(sv_case.output.shape, (32, 4, 7))

    def test_default_random_mask_matches_across_k_local_and_replicate(self) -> None:
        cfg = _base_config(
            hidden_size=1536,
            intermediate_size=896,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=128,
            random_seed=7,
        )
        w, kv, _, _ = _make_synthetic_inputs(cfg, seed=7)
        rep_cases = build_decode_golden_cases_optimized_padded(
            cfg, weights=w, kv_cache=kv, kv_mode="replicate"
        )
        kloc_cases = build_decode_golden_cases_optimized_padded(
            cfg, weights=w, kv_cache=kv, kv_mode="k_local"
        )

        rep_plan = derive_layout_plan(cfg, kv_mode="replicate")
        kloc_plan = derive_layout_plan(cfg, kv_mode="k_local")
        rep_masks = [
            next(
                c for c in rep_cases if c.instance_id == f"attn_add_mask_{tag}"
            ).inputs[1].reshape(32, rep_plan.heads_per_pass)
            for tag in ("A", "B")
        ]
        kloc_masks = [
            next(
                c for c in kloc_cases if c.instance_id == f"attn_add_mask_p{p}"
            ).inputs[1].reshape(32, kloc_plan.heads_per_pass)
            for p in range(kloc_plan.attention_passes)
        ]

        rep_by_q: dict[int, np.ndarray] = {}
        for p_idx, row in enumerate(rep_plan.pass_q_heads):
            for g_idx, q_id in enumerate(row):
                if q_id is not None:
                    rep_by_q[q_id] = rep_masks[p_idx][:, g_idx]
        for p_idx, row in enumerate(kloc_plan.pass_q_heads):
            for g_idx, q_id in enumerate(row):
                if q_id is not None:
                    np.testing.assert_array_equal(kloc_masks[p_idx][:, g_idx], rep_by_q[q_id])

        rep_out = rep_cases[-1].output.reshape(-1)[:1536].astype(np.float64)
        kloc_out = kloc_cases[-1].output.reshape(-1)[:1536].astype(np.float64)
        cos_sim = float(
            np.dot(rep_out, kloc_out) / (np.linalg.norm(rep_out) * np.linalg.norm(kloc_out))
        )
        self.assertGreaterEqual(cos_sim, 0.9999)
        np.testing.assert_allclose(kloc_out, rep_out, atol=3e-2, rtol=3e-2)


class EndToEndGoldenInstallValidateTests(unittest.TestCase):
    def test_mha_nobias_and_kv_pad_lt_hidden_padded(self) -> None:
        mod = _load_opt_golden_module()
        configs = [
            (
                "MHA-no-bias",
                _base_config(
                    hidden_size=896,
                    intermediate_size=896,
                    num_attention_heads=16,
                    num_key_value_heads=16,
                    head_dim=128,
                    has_qkv_bias=False,
                    kv_mode="k_local",
                    rms_norm_eps=1e-5,
                ),
            ),
            (
                "kv_pad_lt_hidden_p",
                _base_config(
                    hidden_size=1024,
                    hidden_size_padded=1792,
                    intermediate_size=896,
                    num_attention_heads=12,
                    num_key_value_heads=2,
                    head_dim=128,
                    kv_padding=256,
                    kv_padding_a=256,
                    kv_padding_b=1024,
                    kv_mode="k_local",
                ),
            ),
        ]
        for label, cfg in configs:
            with self.subTest(scenario=label), tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                tmp_dir = Path(tmp)
                cfg_path = tmp_dir / "cfg.json"
                golden_dir = tmp_dir / "golden"
                install_dir = tmp_dir / "install"
                cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

                manifest_path = mod.generate_decode_golden_optimized(
                    cfg_path,
                    output_dir=golden_dir,
                    use_real_weights=False,
                    kv_mode="k_local",
                )
                generate_decode_install(
                    cfg_path,
                    manifest_path=manifest_path,
                    install_dir=install_dir,
                )

                loaded_cfg = load_decode_config(cfg_path)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertIn("layout_plan", manifest)
                _validate_golden_manifest(manifest, golden_dir)

                checked = 0
                for entry in manifest["instances"]:
                    entry_id = f"op{int(entry['layer_idx'])}"
                    slices = sorted(
                        p for p in (install_dir / entry_id).glob("slice??") if p.is_dir()
                    )
                    self.assertEqual(len(slices), 28)
                    if str(entry["slice_policy"]).startswith("gemv_"):
                        checked += _validate_gemv(entry, install_dir, loaded_cfg)
                    else:
                        checked += _validate_passthrough(
                            entry, golden_dir, install_dir, loaded_cfg
                        )
                self.assertGreater(checked, 100)


if __name__ == "__main__":
    unittest.main()
