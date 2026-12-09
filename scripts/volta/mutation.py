#!/usr/bin/env python3
"""Compile a mutated copy, leaving production sources and build objects intact."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-volta"))
    parser.add_argument("--kind", choices=("widen", "round", "sum"), required=True)
    args = parser.parse_args()
    build = args.build.resolve()
    changes = {
        "widen": ("y[i] = __bfloat162float(x[i]);", "y[i] = __bfloat162float(x[i]) * 0.5f;"),
        "round": ("y[i] = __float2bfloat16_rn(x[i]);", "y[i] = __float2bfloat16_rz(x[i]);"),
        "sum": ("sum[i] = first ? value : sum[i] + value;", "sum[i] = value;"),
    }
    entries = json.loads((build / "compile_commands.json").read_text())
    entry = next(row for row in entries if row["file"].endswith("kernels/linear/compat.cu"))
    source = Path(entry["file"])
    original, replacement = changes[args.kind]
    text = source.read_text()
    if text.count(original) != 1:
        raise RuntimeError("mutation anchor must match once")
    folder = build / "mutation" / args.kind
    folder.mkdir(parents=True, exist_ok=True)
    mutant = folder / "compat.cu"
    mutant.write_text(text.replace(original, replacement))
    obj = folder / "compat.o"
    command = shlex.split(entry["command"])
    command[command.index(str(source))] = str(mutant)
    command[command.index("-o") + 1] = str(obj)
    subprocess.run(command, cwd=entry["directory"], check=True)
    exe = folder / "test_leaf"
    subprocess.run(["g++-14", str(build / "CMakeFiles/test_volta_leaf.dir/tests/volta/leaf.cpp.o"), str(obj),
                    str(build / "libh3_volta.a"), str(build / "libh3_core.a"),
                    "-L/usr/local/cuda-12.9/lib64", "-Wl,-rpath,/usr/local/cuda-12.9/lib64",
                    "-lcudart", "-lcublasLt", "-ldl", "-pthread", "-lrt", "-o", str(exe)], check=True)
    subprocess.run([str(build / "test_volta_leaf")], stdout=subprocess.DEVNULL, check=True)
    result = subprocess.run([str(exe)], capture_output=True, text=True)
    expected = {"widen": "exact finite/signed-zero round trip", "round": "RNE ties", "sum": "INT64 code-dot must be exact"}
    detected = result.returncode == 1 and ("volta_leaf FAILED: " + expected[args.kind]) in result.stderr
    print(json.dumps(dict(kind=args.kind, detected=detected, returncode=result.returncode,
                          error=result.stderr.strip())))
    if not detected:
        raise RuntimeError("mutated production leaf escaped regression test")


if __name__ == "__main__":
    main()
