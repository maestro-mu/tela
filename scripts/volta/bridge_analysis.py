#!/usr/bin/env python3
"""CPU analysis of the preserved Phase 2A BF16 fixture; never a GPU GEMM gate."""

import argparse
import json
import math
from pathlib import Path
import struct


def bf16(value):
    bits = struct.unpack("I", struct.pack("f", value))[0]
    if bits & 0x7fffffff > 0x7f800000:
        return math.nan
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("f", struct.pack("I", bits))[0]


def half(value):
    try:
        return struct.unpack("e", struct.pack("e", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def compare(values, exponent):
    restored = [math.ldexp(half(math.ldexp(value, -exponent)), exponent) for value in values]
    finite_errors = [abs(a - b) for a, b in zip(restored, values) if math.isfinite(a)]
    overflow = sum(not math.isfinite(value) for value in restored)
    return dict(exponent=exponent, overflow=overflow,
                nonzero_lost=sum(a == 0 and b != 0 for a, b in zip(restored, values)),
                max_abs=max(finite_errors, default=0) if not overflow else None,
                relative_l2=(math.sqrt(sum((a - b)**2 for a, b in zip(restored, values)) /
                                       sum(value**2 for value in values)) if not overflow else None),
                exact=restored == values)


def analyze():
    values = [bf16(value) for value in [0., 1e-40, -1e-40, 1e-8, -1e-8, 65504., -65504.,
                                      65520., -65520., 200000., -200000.]]
    exponent = math.frexp(max(abs(value) for value in values))[1] - 15
    broad = [struct.unpack("f", struct.pack("I", bits << 16))[0]
             for bits in [1, 0x8001, 0x7f7f, 0xff7f]]
    broad_exponent = math.frexp(max(abs(value) for value in broad))[1] - 15
    return dict(kind="CPU numeric analysis; no V100 execution or timing", source="Phase 2A memory.py::range_probe",
                fixture_bf16=values, raw_half=compare(values, 0), power_of_two=compare(values, exponent),
                broad_power_of_two=compare(broad, broad_exponent),
                choice="explicit FP32 GEMM; no unchecked FP16 cast or single-scale promise",
                gpu_identity_gate="See phase-2b-leaf.json; this CPU analysis does not establish GPU correctness",
                fp32_limit="FP32 arithmetic can overflow/underflow or lose cancellation terms; range preservation of storage is not exact GEMM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze()
    if result["raw_half"]["overflow"] != 6 or result["power_of_two"]["nonzero_lost"] != 4:
        raise RuntimeError("preserved failure-class fixture changed")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
