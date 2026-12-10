#!/usr/bin/env python3
"""Require the real component API test to kill semantic/numeric mutations."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def cases():
    leaf="kernels/attn/compat/leaf.cu"
    prepare="kernels/attn/compat/prepare.cu"
    return {
        "causal":(leaf,"std::int64_t(key - segment.key_begin) <= std::int64_t(query - segment.query_begin) + segment.causal_offset",
            "std::int64_t(key - segment.key_begin) >= std::int64_t(query - segment.query_begin) + segment.causal_offset"),
        "prefix":(leaf,"const int end = source ? segment.key_end : prefix + prefix_rows;",
            "const int end = source ? segment.key_end : prefix;"),
        "segments":(leaf,"const int end = source ? segment.key_end : prefix + prefix_rows;",
            "const int end = source ? e.shape.keys : prefix + prefix_rows;"),
        "weight":(leaf,"value += e.memory.bias[std::size_t(batch) * e.keys + key];","value += 0.f;"),
        "qk_scale":(leaf,"e.memory.qe[q_item] + e.memory.ke[k_item] + scale_e","scale_e"),
        "pv_scale":(leaf,"ldexpf(output[i] / sum, e.memory.ve[batch * e.shape.kv_heads + kv_head])","output[i] / sum"),
        "lse":(leaf,"shared.mi[tid] + logf(shared.s_prime[tid])","shared.mi[tid]"),
        "empty":(leaf,"shared.s_prime[tid] == 0.f ? -CUDART_INF_F :","shared.s_prime[tid] == 0.f ? 0.f :"),
        "tail":(leaf,"if (row < queries && col < 128)","if (row + 1 < queries && col < 128)"),
        "half_p":(leaf,"double(probability_error[tid]) / shared.s_prime[tid] * e.memory.v_peak[batch * e.shape.kv_heads + kv_head] > .01",
            "false"),
        "output_amplification":(prepare,"logit_error * e.memory.v_peak[batch * e.shape.kv_heads + kv] > .05","false"),
        "epsilon":(prepare,"(norm.epsilon / peak) / peak","0.f"),
        "aliases":("kernels/attn/compat/component.cpp","aliases(*b);","(void)b;"),
        "graph":("tests/volta/component.cpp","CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));","(void)graph;"),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-component"))
    parser.add_argument("--compile-only",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    args=parser.parse_args()
    if args.compile_only and args.run_only:parser.error("choose compile or run")
    build=args.build.resolve()
    entries=json.loads((build/"compile_commands.json").read_text())
    for name,(suffix,old,new) in cases().items():
        folder=build/"mutation_component"/name
        folder.mkdir(parents=True,exist_ok=True)
        binary=folder/"test_component"
        if not args.run_only:
            entry=next(e for e in entries if e["file"].endswith(suffix))
            source=Path(entry["file"])
            body=source.read_text()
            if body.count(old)!=(6 if name=="graph" else 1):raise ValueError(f"{name}: anchor count {body.count(old)}")
            mutant=folder/source.name
            mutant.write_text(body.replace(old,new))
            obj=folder/"mutant.o"
            cmd=shlex.split(entry["command"])
            cmd[cmd.index(str(source))]=str(mutant)
            cmd[cmd.index("-o")+1]=str(obj)
            cmd += ["-I"+str(Path("native/tests").resolve())]
            subprocess.run(cmd,cwd=entry["directory"],check=True)
            objects=[obj] if name=="graph" else [build/"CMakeFiles/test_volta_component.dir/tests/volta/component.cpp.o",obj]
            subprocess.run(["g++-14",*map(str,objects),str(build/"libh3_volta.a"),str(build/"libh3_core.a"),
                "-L/usr/local/cuda/lib64","-Wl,-rpath,/usr/local/cuda/lib64","-lcudart","-lcublasLt","-ldl","-pthread","-lrt","-o",str(binary)],check=True)
        if not args.compile_only:
            result=subprocess.run([str(binary)],text=True,capture_output=True)
            detected=result.returncode==1 and "volta_component FAILED:" in result.stderr
            print(json.dumps(dict(kind=name,detected=detected,returncode=result.returncode,error=result.stderr.strip())),flush=True)
            if not detected:raise RuntimeError(f"{name}: mutation escaped regression")


if __name__=="__main__":main()
