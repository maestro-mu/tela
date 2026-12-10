#!/usr/bin/env python3
"""Build isolated mutations and require the real Dense API test to reject them."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-dense"))
    parser.add_argument("--compile-only",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    args=parser.parse_args()
    build=args.build.resolve()
    entries=json.loads((build/"compile_commands.json").read_text())
    prod=next(e for e in entries if e["file"].endswith("kernels/attn/compat.cu"))
    test=next(e for e in entries if e["file"].endswith("tests/volta/dense.cpp"))
    cases={
        "scale":(prod,"out, s.queries, s.keys, s.heads, a.scale}","out, s.queries, s.keys, s.heads, a.scale * .5f}","FP64 oracle"),
        "lse":(prod,"full_attention(params, lse, shared);",
            "full_attention(params, lse, shared); if (threadIdx.x < 64 && int(blockIdx.x) * 64 + int(threadIdx.x) < params.queries) "
            "lse[std::int64_t(blockIdx.y) * params.queries + int(blockIdx.x) * 64 + threadIdx.x] += 1.f;","FP64 oracle"),
        "graph":(test,"CUDA_CHECK(cudaGraphLaunch(graph.exec, stream));","(void)graph;","bit-exact leaf graph replay"),
    }
    for kind,(entry,old,new,expected) in cases.items():
        folder=build/"mutation_dense"/kind
        folder.mkdir(parents=True,exist_ok=True)
        executable=folder/"test_dense"
        if not args.run_only:
            source=Path(entry["file"])
            body=source.read_text()
            if body.count(old)!=1:raise ValueError("mutation anchor mismatch")
            mutant=folder/source.name
            mutant.write_text(body.replace(old,new))
            obj=folder/"mutant.o"
            command=shlex.split(entry["command"])
            command[command.index(str(source))]=str(mutant)
            command[command.index("-o")+1]=str(obj)
            subprocess.run(command,cwd=entry["directory"],check=True)
            objects=[obj] if kind=="graph" else [build/"CMakeFiles/test_volta_dense.dir/tests/volta/dense.cpp.o",obj]
            subprocess.run(["g++-14",*map(str,objects),str(build/"libh3_volta.a"),str(build/"libh3_core.a"),
                "-L/usr/local/cuda/lib64","-Wl,-rpath,/usr/local/cuda/lib64","-lcudart","-lcublasLt","-ldl","-pthread","-lrt","-o",str(executable)],check=True)
        if not args.compile_only:
            result=subprocess.run([str(executable)],text=True,capture_output=True)
            detected=result.returncode==1 and expected in result.stderr
            print(json.dumps(dict(kind=kind,detected=detected,returncode=result.returncode,error=result.stderr.strip())),flush=True)
            if not detected:raise RuntimeError("Dense mutation escaped regression")


if __name__=="__main__":main()
