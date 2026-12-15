"""Thin forwarding shim delegating to ``single_op_data/relayout_remote_sum.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import runpy


_TARGET = Path(__file__).resolve().parents[3] / "data_gen" / "relayout" / "relayout_remote_sum.py"
_SPEC = importlib.util.spec_from_file_location("ndp_single_op_relayout_remote_sum", _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
globals().update({k: v for k, v in vars(_MOD).items() if not k.startswith("__")})


if __name__ == "__main__":
    runpy.run_path(str(_TARGET), run_name="__main__")
