"""Compare actual RTL bank dumps to installed physical golden, preserving X/Z."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import numpy as np


def read_words(path, dtype):
    tokens = path.read_bytes().split()
    if any(len(t) != 128 or re.fullmatch(b"[01xXzZ]+", t) is None for t in tokens):
        raise ValueError(f"Malformed 128-bit binary dump: {path}")
    known = np.array([b"x" not in t.lower() and b"z" not in t.lower() for t in tokens])
    # Zero storage for unknown words is NEVER included in numerical metrics.
    raw = b"".join(int(t, 2).to_bytes(16, "little") if k else bytes(16) for t,k in zip(tokens,known))
    return np.frombuffer(raw, dtype), np.repeat(known, 16 // np.dtype(dtype).itemsize)


def compare(package, dump_root, relative_limit, zero_limit):
    graph = json.loads((package / "prefill_fullsize_v1_withbaseaddr.json").read_text())
    cfg = json.loads((package / "sca_cfg_D.local.json").read_text())
    rows = []
    for index, op in enumerate(graph["operators"]):
        dtype = np.dtype("<f2" if op["output"].get("dtype") == "fp16" else "<f4")
        actual, expected, masks, missing, malformed = [], [], [], [], []
        for key, entry in cfg.items():
            if not key.startswith(f"op{index}_matrixD_"):
                continue
            relative = Path(entry["path"]).relative_to("output/attempt01")
            path = dump_root / relative
            if not path.is_file():
                missing.append(relative.as_posix()); continue
            try:
                ref, refknown = read_words(package / "install" / relative, dtype)
                a, known = read_words(path, dtype)
                assert refknown.all()
                if len(a) != len(ref):
                    raise ValueError(f"length {len(a)} != {len(ref)}")
            except (ValueError, AssertionError) as exc:
                malformed.append(dict(file=relative.as_posix(), error=str(exc))); continue
            actual.append(a.astype(np.float64)); expected.append(ref.astype(np.float64)); masks.append(known)
        row = dict(operator=index, missing_files=missing, malformed_files=malformed)
        if actual:
            a,b,k = np.concatenate(actual),np.concatenate(expected),np.concatenate(masks)
            unknown = int((~k).sum())
            nonfinite = int((k & ~np.isfinite(a)).sum())
            valid = k & np.isfinite(a) & np.isfinite(b)
            norm = float(np.linalg.norm(b[valid]))
            maxabs = float(np.max(np.abs(a[valid]-b[valid]))) if valid.any() else None
            error = float(np.linalg.norm(a[valid]-b[valid])/max(norm,1e-30)) if valid.any() else None
            passed = not (missing or malformed or unknown or nonfinite) and error is not None
            passed &= (error <= relative_limit) if norm > 0 else (maxabs is not None and maxabs <= zero_limit)
            row.update(status="passed" if passed else "failed", elements=len(a), unknown_elements=unknown,
                       nonfinite_elements=nonfinite, relative_l2_known_only=error, max_abs_known_only=maxabs,
                       exact_equal_known=int((a[valid]==b[valid]).sum()))
        else:
            row.update(status="failed", error="No valid output files")
        rows.append(row)
    return dict(status="passed" if all(r["status"]=="passed" for r in rows) else "failed",
                source="actual RTL readback files", relative_l2_limit=relative_limit,
                zero_reference_max_abs_limit=zero_limit, threshold_is_configurable_diagnostic=True,
                unknown_values_must_be_zero_count=True, operators=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--dump-root", type=Path)
    p.add_argument("--relative-limit", type=float, default=0.01)
    p.add_argument("--zero-limit", type=float, default=1e-6)
    p.add_argument("--report", type=Path)
    a=p.parse_args(); root=a.dump_root or a.package/"output/attempt01"
    report=compare(a.package,root,a.relative_limit,a.zero_limit)
    output=a.report or a.package/"readback_validation.json"
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=report["status"], first_failure=next((r for r in report["operators"] if r["status"]!="passed"),None))))
    if report["status"]!="passed": raise SystemExit(1)


if __name__=="__main__": main()
