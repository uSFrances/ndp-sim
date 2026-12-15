"""Isolated, bitwise checks of the layer-0 hardware SFU operators.

This reads the recorded hardware input/output matrices and the packed SFU
coefficient archive. It does not use or modify pipeline DRAM snapshots.
"""

from __future__ import annotations

import argparse
import bisect
import math
import struct
import zipfile
from pathlib import Path

import numpy as np


SFU_OPS = (2, 12, 26, 27, 34, 39)
RECOVERY_RULE = "NDPFuncModel-main.compute_rec_sfu: frexp + full LUT value * power-of-two + fp32 store"


def load_coefficients(archive: Path, name: str) -> tuple[list[float], list[float], list[float]]:
    if archive.is_dir():
        lines = (archive / f"{name}.txt").read_text(encoding="ascii").splitlines()
    else:
        with zipfile.ZipFile(archive) as zf:
            lines = zf.read(f"SFU_Coeff/{name}.txt").decode("ascii").splitlines()
    words: list[float] = []
    for line in lines:
        if len(line) != 128:
            raise ValueError(f"{name}: expected a 128-bit coefficient line")
        lane = [struct.unpack(">f", int(line[i : i + 32], 2).to_bytes(4, "big"))[0]
                for i in (0, 32, 64, 96)]
        # The 128-bit file stores the two 64-bit halves in the opposite order
        # from the word stream consumed by GA_SFU_LUT.
        words.extend((lane[2], lane[3], lane[0], lane[1]))
    if len(words) != 200:
        raise ValueError(f"{name}: expected 200 coefficient words, got {len(words)}")
    return words[:65], words[65:131], words[131:197]


class Lookup:
    def __init__(self, archive: Path, name: str):
        self.breakpoint, self.intercept, self.slope = load_coefficients(archive, name)
        self.interior = sorted(self.breakpoint[:63])

    def __call__(self, value: float | np.float32) -> np.float32:
        x = np.float32(value)
        if x < self.breakpoint[63]:
            index = 0
        elif x >= self.breakpoint[64]:
            index = 65
        else:
            index = 1 + bisect.bisect_right(self.interior, float(x))
        return np.float32(math.fma(float(x), self.slope[index], self.intercept[index]))


def silu_lut_contract(table: Lookup) -> dict:
    """Describe the actual archive, including an explicitly selected old table."""
    identity = (table.breakpoint[64] == 8.0 and table.slope[65] == 1.0
                and table.intercept[65] == 0.0)
    return {"lower_bound": table.breakpoint[63], "upper_bound": table.breakpoint[64],
            "lower_intercept": table.intercept[0], "lower_slope": table.slope[0],
            "upper_intercept": table.intercept[65], "upper_slope": table.slope[65],
            "positive_gt8_identity": identity,
            "positive_rule": "x > 8 -> x; x = 8 remains 8" if identity else "coefficient-defined upper segment",
            "at_8": float(table(np.float32(8))),
            "negative_below_minus8_zero": (table.breakpoint[63] == -8.0 and
                                           table.intercept[0] == 0.0 and table.slope[0] == 0.0)}


def matrix(root: Path, op: int, slice_id: int, name: str, dtype: str = ">f4") -> np.ndarray:
    path = root / f"op{op}" / f"slice{slice_id:02d}" / f"matrix_{name}_linearized_128bit.txt"
    data = b"".join(int(line, 2).to_bytes(16, "big")
                    for line in path.read_text(encoding="ascii").splitlines() if line)
    return np.frombuffer(data, dtype=dtype).copy()


def f32_bits(value: np.float32) -> int:
    return int(np.float32(value).view(np.uint32))


def bits_f32(bits: int) -> np.float32:
    return np.uint32(bits).view(np.float32)


def reciprocal_sqrt(value: np.float32, lookup: Lookup) -> np.float32:
    bits = f32_bits(value)
    normalized_exponent = 0x7F if bits & 0x00800000 else 0x80
    normalized = bits_f32((normalized_exponent << 23) | (bits & 0x007FFFFF))
    y_bits = f32_bits(lookup(normalized))
    exponent = (0xBD if bits & 0x00800000 else 0xBE) - ((bits >> 24) & 0x7F)
    return bits_f32((exponent << 23) | (y_bits & 0x007FFFFF))


def reciprocal(value: np.float32, lookup: Lookup) -> np.float32:
    """Use the original simulator's scale recovery, then store as FP32.

Retain the complete LUT result, including its exponent. Replacing that
exponent with a fixed one can double a value when a LUT approximation crosses
0.5 (or halve it on crossing 1.0). The coefficient table is unchanged.
"""
    a = float(np.float32(value))
    if a == 0.0:
        return np.float32(0.0)
    sign = -1.0 if a < 0.0 else 1.0
    mantissa, exponent = math.frexp(abs(a))
    mantissa *= 2.0
    exponent -= 1
    rec_mantissa = lookup(mantissa)
    power_of_two = 2.0 ** (-exponent)
    return np.float32((float(rec_mantissa) * power_of_two) / sign)


def sum_candidates(a: np.ndarray) -> dict[str, np.ndarray]:
    lanes = a.astype(np.float32).reshape(4, 32, 8).transpose(0, 2, 1).reshape(32, 32)
    sequence = np.zeros(32, dtype=np.float32)
    reverse = np.zeros(32, dtype=np.float32)
    pipeline3 = np.zeros((3, 32), dtype=np.float32)
    for k in range(32):
        sequence = np.float32(sequence + lanes[:, k])
        reverse = np.float32(reverse + lanes[:, 31 - k])
        pipeline3[k % 3] = np.float32(pipeline3[k % 3] + lanes[:, k])
    return {
        "numpy": np.sum(lanes, axis=1, dtype=np.float32),
        "f32_forward": sequence,
        "f32_reverse": reverse,
        "f64": np.sum(lanes.astype(np.float64), axis=1).astype(np.float32),
        # The three-cycle ALU feedback keeps three interleaved accumulators.
        # The transout sequence combines accumulator 0 with 2 before adding 1.
        "hardware_pipeline3": np.float32(np.float32(pipeline3[0] + pipeline3[2]) + pipeline3[1]),
    }


def predict(root: Path, op: int, slice_id: int, tables: dict[str, Lookup],
            sum_mode: str = "numpy") -> np.ndarray:
    if op in (2, 12, 34):
        a = matrix(root, op, slice_id, "A").astype(np.float32)
        scale = np.float32(1.0 / 896.0)
        epsilon = np.float32(1e-6)
        return np.array(
            [reciprocal_sqrt(np.float32(math.fma(float(x), float(scale), float(epsilon))),
                             tables["REC_SQRT"]) for x in a], dtype=np.float32
        )
    if op == 26:
        a = matrix(root, op, slice_id, "A").astype(np.float32)
        b = matrix(root, op, slice_id, "B").astype(np.float32)
        i = np.arange(len(a))
        x = np.float32(a - b[(i // 256) * 8 + i % 8])
        return np.array([tables["Ex"](v) for v in x], dtype=np.float32)
    if op == 27:
        a = matrix(root, op, slice_id, "A").astype(np.float32)
        summed = sum_candidates(a)[sum_mode]
        return np.array([reciprocal(v, tables["REC"]) for v in summed], dtype=np.float32)
    if op == 39:
        a = matrix(root, op, slice_id, "A", ">f2").astype(np.float32)
        i = np.arange(len(a))
        return np.array([tables["SiLU"](v) for v in a[(i // 8) * 8 + (i % 8 + 4) % 8]],
                        dtype=np.float32)
    raise ValueError(op)


def compare(root: Path, op: int, tables: dict[str, Lookup], sum_mode: str) -> tuple[int, int, list[tuple[int, int]]]:
    exact = total = 0
    bad_slices: list[tuple[int, int]] = []
    for slice_id in range(28):
        expected = matrix(root, op, slice_id, "D").astype(np.float32)
        actual = predict(root, op, slice_id, tables, sum_mode)
        if len(expected) != len(actual):
            raise ValueError(f"op{op} slice{slice_id}: length {len(actual)} != {len(expected)}")
        same = actual.view(np.uint32) == expected.view(np.uint32)
        exact += int(same.sum())
        total += len(same)
        if not same.all():
            bad_slices.append((slice_id, int((~same).sum())))
    return exact, total, bad_slices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-root", type=Path, default=Path(r"D:\compare\layer0_run0923"))
    parser.add_argument(
        "--coeff-zip",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "compiler" / "execplan" / "config" / "SFU_Coeff",
    )
    parser.add_argument("--ops", type=int, nargs="*", default=list(SFU_OPS))
    parser.add_argument("--diagnose-op27", action="store_true",
                        help="also compare non-hardware reduction orders for op27")
    args = parser.parse_args()
    tables = {name: Lookup(args.coeff_zip, name) for name in ("REC_SQRT", "Ex", "REC", "SiLU")}
    failed = False
    for op in args.ops:
        modes = ("hardware_pipeline3",) if op == 27 else ("numpy",)
        if op == 27 and args.diagnose_op27:
            modes += ("numpy", "f32_forward", "f32_reverse", "f64")
        for mode in modes:
            exact, total, bad = compare(args.hardware_root, op, tables, mode)
            print(f"op{op:02d} {mode}: {exact}/{total} bit-exact; mismatching slices={bad[:8]}")
            if mode == ("hardware_pipeline3" if op == 27 else "numpy") and exact != total:
                failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
