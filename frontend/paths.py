"""Centralized repository path registry for the Plan B ndp-sim layout."""

from __future__ import annotations

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
COMPILER_DIR = REPO_ROOT / "compiler"
EXECPLAN_DIR = COMPILER_DIR / "execplan"
EXECPLAN_SRC = EXECPLAN_DIR / "src"
REMAPPING_DIR = COMPILER_DIR / "remapping"
REMAPPING_SRC = REMAPPING_DIR / "src"
OPLIB_DIR = REPO_ROOT / "oplib"
OPLIB_JSONS_DIR = OPLIB_DIR / "jsons"
OPLIB_BITSTREAM_DIR = OPLIB_DIR / "bitstream"
OPLIB_CONFIG_DIR = OPLIB_DIR / "config"
CONFIGS_DIR = REPO_ROOT / "configs"
MODEL_CONFIGS_DIR = CONFIGS_DIR / "models"
HF_PRESETS_DIR = CONFIGS_DIR / "hf_presets"
DATA_DIR = REPO_ROOT / "data"
WEIGHTS_DIR = DATA_DIR / "weights"
KV_CACHE_DIR = DATA_DIR / "kv_cache"
ROPE_DIR = DATA_DIR / "rope_fp32"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
GOLDEN_ARTIFACTS_DIR = ARTIFACTS_DIR / "golden"
INSTALL_ARTIFACTS_DIR = ARTIFACTS_DIR / "install"
EXECPLAN_ARTIFACTS_DIR = ARTIFACTS_DIR / "execplan"
EXAMPLES_DIR = REPO_ROOT / "examples"
TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_PREFILL_BASELINE = CONFIGS_DIR / "prefill_layer0_bank2_fused_v2.json"
SFU_COEFF_DIR = EXECPLAN_DIR / "config" / "SFU_Coeff"


def ensure_sys_path() -> None:
    """Ensure repo root, compiler src dirs, and oplib are importable without pip install."""
    for path in (REPO_ROOT, EXECPLAN_SRC, REMAPPING_SRC, OPLIB_DIR):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


ensure_sys_path()
