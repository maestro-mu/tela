#!/usr/bin/env python3
"""Mutate actual production callers and require the native integration test to fail."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

CASES = {
    "shared_status_reset": ("models/h3/dense.cpp", "  impl_ = std::move(state);\n}\n\nBlock::~Block()", "  impl_ = std::move(state); reset();\n}\n\nBlock::~Block()"),
    "scale_trace_status": ("models/h3/dense.cpp", "linear::compat::disjoint(destination, {s.workspace->impl_->arena.at(0), s.workspace->allocated_bytes()});", "(void)destination;"),
    "backend": ("models/h3/dense.cpp", "selected != backend", "false"),
    "row_mod": ("kernels/norm/f32.cu", "begin + int(i / cols)", "0"),
    "gate_offset": ("models/h3/dense.cpp", "input.modulation + 2 * s.hidden", "input.modulation + 5 * s.hidden"),
    "norm_twice": ("kernels/attn/compat/prepare.cu", "value *= weight;", "value *= weight; const float again = kernels::block_reduce_sum<128>(value * value, reduction); value *= rsqrtf(again / dim + norm.epsilon) * weight;"),
    "rope_omitted": ("models/h3/dense.cpp", "{{eps, weights.q_norm}, rope}", "{{eps, weights.q_norm}, {}}"),
    "rope_twice": ("kernels/attn/compat/prepare.cu", "value = x * a + y * b;", "const float paired = load(t[d < pairs ? 2 : 0]) * a + load(t[d < pairs ? 3 : 1]) * b; const float once = x * a + y * b; value = d < pairs ? x * once + y * paired : x * paired + y * once;"),
    "qkv_stride": ("models/h3/dense.cpp", "3LL * width", "1LL * width"),
    "scale_restore": ("kernels/linear/compat/a16.cu", "xe[r] + w.exponent[c]", "xe[r]"),
    "arena_short": ("models/h3/dense.cpp", "256 + scratch_bytes(shape, policy)", "scratch_bytes(shape, policy)"),
    "ring_reuse": ("core/ring.cpp", "if (piece >= window_.slots) freed_[static_cast<std::size_t>(piece - window_.slots)].wait_on(copy_);", "(void)piece;"),
    "graph_stale": ("models/h3/dense.cpp", "source != s.input.source || version != s.input.version || generation != s.input.generation", "false"),
    "fatal_overwrite": ("kernels/norm/f32.cu", "*destination |= *source", "*destination = *source"),
    "cache_generation": ("models/h3/dense.cpp", "generation != s.input.generation", "false"),
    "trace_bounds": ("models/h3/dense.cpp", "!output.data || output.bytes < need", "!output.data"),
    "trace_alias": ("models/h3/dense.cpp", "linear::compat::disjoint(destination, {s.input.hidden, std::size_t(s.shape.rows) * s.shape.hidden * sizeof(float)});", "(void)destination;"),
    "metadata": ("models/h3/dense.cpp", "w.rank || w.group_size || w.hadamard || w.w_scale || w.lora_up || w.lora_down ||", "false ||"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-volta-integration"))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    parser.add_argument("--relink-only", action="store_true")
    parser.add_argument("--only", nargs="+", choices=list(CASES))
    args = parser.parse_args()
    build = args.build.resolve()
    entries = json.loads((build / "compile_commands.json").read_text())
    for name in args.only or CASES:
        path, old, new = CASES[name]
        entry = next(e for e in entries if e["file"].endswith(path))
        source = Path(entry["file"])
        folder = build / "mutation_integration" / name
        folder.mkdir(parents=True, exist_ok=True)
        executable = folder / "test_integration"
        if not args.run_only:
            obj = folder / "mutant.o"
            if not args.relink_only:
                body = source.read_text()
                if old not in body:
                    raise ValueError(f"missing mutation anchor: {name}")
                mutant = folder / source.name
                mutant.write_text(body.replace(old, new))
                command = shlex.split(entry["command"])
                command[command.index(str(source))] = str(mutant)
                command[command.index("-o") + 1] = str(obj)
                subprocess.run(command, cwd=entry["directory"], check=True, capture_output=True)
            subprocess.run(["g++-14", str(build / "CMakeFiles/test_volta_integration.dir/tests/volta/integration.cpp.o"), str(obj),
                "-Wl,--start-group", str(build / "libh3_volta_dit.a"), str(build / "libh3_volta_nn.a"), str(build / "libh3_volta.a"), str(build / "libh3_core.a"),
                "-Wl,--end-group", "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcudart", "-lcublasLt", "-ldl", "-pthread", "-o", str(executable)],
                check=True, capture_output=True)
        if not args.compile_only:
            result = subprocess.run([str(executable)], text=True, capture_output=True)
            killed = result.returncode == 1 and "volta_integration FAILED:" in result.stderr
            print(json.dumps(dict(mutation=name, killed=killed, exit_code=result.returncode, error=result.stderr.strip())), flush=True)
            if not killed:
                raise RuntimeError(f"integration mutation escaped: {name}")


if __name__ == "__main__":
    main()
