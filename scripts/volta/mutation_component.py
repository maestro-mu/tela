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
        "aliases":("kernels/attn/compat/component.cpp","aliases(*b);","(void)&aliases;"),
        "graph":("tests/volta/component.cpp","CUDA_CHECK(cudaGraphLaunch(graph.exec, f.stream));","(void)graph;"),
    }


def policy_cases():
    prepare="kernels/attn/compat/prepare.cu"
    return {
        "warning_fatal":(prepare,"a.policy, a.warnings};","a.policy, a.admission};"),
        "warning_reset":(prepare,"if (a.warnings) CUDA_CHECK(cudaMemsetAsync(a.warnings, 0, sizeof(unsigned), stream));",
            "(void)a.warnings;"),
        "hard_conversion":(prepare,"if (!isfinite(__half2float(half)) || !isfinite(restored)) atomicOr(e.admission, unsigned(arithmetic_overflow));",
            "(void)restored;"),
        "warning_output_check":(prepare,"if (*e.admission) return;",
            "if (*e.admission || (e.warnings && *e.warnings)) return;"),
        "visible_logit_overflow":("kernels/attn/compat/leaf.cu",
            "if (!isfinite(value)) atomicOr(e.admission, unsigned(arithmetic_overflow));\n          score[i] = value;",
            "score[i] = value;"),
    }


def scaling_cases():
    leaf="kernels/attn/compat/leaf.cu"
    prepare="kernels/attn/compat/prepare.cu"
    return {
        "fast_v_restore":(prepare,"value = ldexpf(value, shift);", "value = value;"),
        "fast_ignores_qk":(leaf,"if (*admission || !*any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;",
            "if (*admission || !*any_scaled) return;"),
        "fast_wrong_batch":(leaf,"if (*admission || !*any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;",
            "if (*admission || !*any_scaled || query_scaled[blockIdx.y % params.heads] || key_scaled[blockIdx.y % params.heads]) return;"),
        "fast_ignores_k":(leaf,"if (*admission || !*any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;",
            "if (*admission || !*any_scaled || query_scaled[blockIdx.y]) return;"),
        "semantic_double_output":(leaf,"if (!fast_head) e.memory.out[", "e.memory.out["),
        "semantic_double_lse":(leaf,"if (!fast_head) e.lse[", "e.lse["),
        "head_flag_reset":(prepare,
            "CUDA_CHECK(cudaMemsetAsync(m.scaled, 0, (std::size_t(s.batches) * (s.heads + s.kv_heads) + 2) * sizeof(unsigned), stream));",
            "(void)m.scaled;"),
        "v_selects_semantic":(prepare,"e.memory.ve[blockIdx.x] = shift;",
            "e.memory.ve[blockIdx.x] = shift; if (shift) atomicOr(e.memory.scaled + blockIdx.x, 1u);"),
        "legacy_p_diagnostic":(leaf,"const bool diagnose = diagnostics && (scale_summary(e)[0] || scale_summary(e)[1]);",
            "const bool diagnose = false;"),
        "legacy_trigger_reset":(prepare,
            "(std::size_t(s.batches) * (s.heads + s.kv_heads) + 2) * sizeof(unsigned)",
            "std::size_t(s.batches) * (s.heads + s.kv_heads) * sizeof(unsigned)"),
        "qk_summary":(prepare,"atomicOr(scale_summary(e), 1u);", "(void)e;"),
        "v_summary":(prepare,"if (shift) atomicOr(scale_summary(e) + 1, 1u);", "(void)e;"),
        "all_full_admission":(leaf,"if (*admission || *scaled) return;", "if (*admission) return;"),
        "mixed_summary":(leaf,"if (*admission || !*any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;",
            "if (*admission || *any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;"),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-component"))
    parser.add_argument("--compile-only",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    parser.add_argument("--policies",action="store_true",help="also mutate policy separation and hard conversion checks")
    parser.add_argument("--scaling",action="store_true",help="also mutate per-head selection and legacy diagnostics")
    parser.add_argument("--only",nargs="+",choices=list(cases())+list(policy_cases())+list(scaling_cases()))
    args=parser.parse_args()
    if args.compile_only and args.run_only:parser.error("choose compile or run")
    build=args.build.resolve()
    entries=json.loads((build/"compile_commands.json").read_text())
    selected=cases() | (policy_cases() if args.policies else {})
    selected |= scaling_cases() if args.scaling else {}
    if args.only:
        selected={name:(cases() | policy_cases() | scaling_cases())[name] for name in args.only}
    for name,(suffix,old,new) in selected.items():
        folder=build/"mutation_component"/name
        folder.mkdir(parents=True,exist_ok=True)
        binary=folder/"test_component"
        if not args.run_only:
            entry=next(e for e in entries if e["file"].endswith(suffix))
            source=Path(entry["file"])
            body=source.read_text()
            count=body.count(old)
            if (count<6 if name=="graph" else count!=1):raise ValueError(f"{name}: anchor count {count}")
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
