#!/usr/bin/env python3
"""Mutation proof against the actual A16 C++ API test, built in isolated objects."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


CASES={
    "tiny":("exp -= 11;","exp = max(exp - 11, 0);"),
    "rotation":("y[at + j] = __float2half_rn(v[j]);","y[at + j] = __float2half_rn(-v[j]);"),
    "bias":("xe[r] + w.exponent[c]), w.bias[c]);","xe[r] + w.exponent[c]), 0.f);"),
    "scale":("!isfinite(s) || s <= 0.f","false"),
    "range":("bad |= range_loss;","bad |= 0u;"),
    "version":("binding != w.binding","false"),
    "reset":("cudaMemsetAsync(status, 0,","cudaMemsetAsync(status, 1,"),
    "epsilon":("(eps / peak) / peak","0.f"),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-rework"))
    parser.add_argument("--compile-only",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    args=parser.parse_args()
    build=args.build.resolve()
    commands=json.loads((build/"compile_commands.json").read_text())
    entry=next(e for e in commands if e["file"].endswith("kernels/linear/compat/a16.cu"))
    source=Path(entry["file"])
    for name,(old,new) in CASES.items():
        folder=build/"mutation_a16"/name
        folder.mkdir(parents=True,exist_ok=True)
        binary=folder/"test_a16"
        if not args.run_only:
            body=source.read_text()
            if old not in body:raise ValueError(f"missing anchor {name}")
            mutant=folder/"a16.cu"
            mutant.write_text(body.replace(old,new))
            obj=folder/"mutant.o"
            cmd=shlex.split(entry["command"])
            cmd[cmd.index(str(source))]=str(mutant)
            cmd[cmd.index("-o")+1]=str(obj)
            subprocess.run(cmd,cwd=entry["directory"],check=True,capture_output=True)
            subprocess.run(["g++-14",str(build/"CMakeFiles/test_volta_a16.dir/tests/volta/a16.cpp.o"),str(obj),
                str(build/"libh3_volta.a"),str(build/"libh3_core.a"),"-L/usr/local/cuda/lib64","-Wl,-rpath,/usr/local/cuda/lib64",
                "-lcudart","-lcublasLt","-ldl","-pthread","-o",str(binary)],check=True,capture_output=True)
        if not args.compile_only:
            run=subprocess.run([str(binary)],text=True,capture_output=True)
            killed=run.returncode==1 and "volta_a16 FAILED:" in run.stderr
            print(json.dumps(dict(mutation=name,killed=killed,exit_code=run.returncode,error=run.stderr.strip())),flush=True)
            if not killed:raise RuntimeError(f"mutation escaped: {name}")


if __name__=="__main__":main()
