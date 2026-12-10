#!/usr/bin/env python3
"""Build an isolated Q/K direct-half probe; never modify production sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-volta-scaling"))
    args = parser.parse_args()
    build = args.build.resolve()
    entries = json.loads((build / "compile_commands.json").read_text())
    entry = next(e for e in entries if e["file"].endswith("kernels/attn/compat/prepare.cu"))
    source = Path(entry["file"])
    original = source.read_text()
    anchor = "const int shift = exponent(peak);"
    if original.count(anchor) != 2:
        raise ValueError("Q/K and V exponent anchors changed")
    folder = build / "direct-probe"
    folder.mkdir(exist_ok=True)
    changed = original.replace(anchor,
        "const int shift = peak >= 0x1p-10f && peak <= 2048.f ? 0 : exponent(peak);", 1)
    probe, obj = folder / "prepare.cu", folder / "prepare.o"
    probe.write_text(changed)
    command = shlex.split(entry["command"])
    command[command.index(str(source))] = str(probe)
    command[command.index("-o") + 1] = str(obj)
    subprocess.run(command, cwd=entry["directory"], check=True)
    library = build / "libcomponent-direct.so"
    subprocess.run(["g++-14", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
        "-Inative/src", "-I/usr/local/cuda/include", "scripts/volta/benchmarks/component_adapter.cpp", str(obj),
        "-Wl,--start-group", str(build / "libh3_volta.a"), str(build / "libh3_core.a"), "-Wl,--end-group",
        "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcudart", "-lcublasLt", "-ldl", "-pthread",
        "-o", str(library)], check=True)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(dict(production_source_sha256=sha(source),
        probe_source_sha256=sha(probe), library_sha256=sha(library),
        scope="unadopted normal-policy real-QKV probe only; scale=FP32(1/sqrt128); not a general new range contract",
        threshold=2048, maximum_unscaled_qk_absolute_sum=128 * 2048**2,
        production_sources_modified=False), indent=2) + "\n")


if __name__ == "__main__":
    main()
