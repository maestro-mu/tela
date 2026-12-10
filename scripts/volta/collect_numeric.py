#!/usr/bin/env python3
"""Publish bounded numerical evidence; full tensors and raw logs remain in build/."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import re

from report_io import write_rows


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def compact_head(head):
    head=copy.deepcopy(head)
    for name in ("raw","prepared"):
        error=head[name]
        relative=error.pop("row_relative_l2")
        absolute=error.pop("row_max_abs")
        lse=error.pop("lse_row_abs")
        order=sorted(range(len(relative)),key=lambda i:relative[i],reverse=True)
        error["row_distribution"]=dict(count=len(relative),median_relative_l2=statistics.median(relative),
            max_relative_l2=max(relative),p99_relative_l2=sorted(relative)[min(len(relative)-1,int(.99*len(relative)))],
            max_abs=max(absolute))
        error["worst_rows"]=[dict(row=head["rows"][i],relative_l2=relative[i],max_abs=absolute[i],lse_abs=lse[i]) for i in order[:8]]
        error["failing_source_rows"]=[head["rows"][i] for i in error["failing_rows"]]
    return head


def attention_report(raw):
    report=copy.deepcopy(raw)
    for capture in report["legacy"]+report["full"]:
        normal=capture["policies"]["normal"]
        if "heads" in normal:
            normal["heads"]=[compact_head(head) for head in normal["heads"]]
    report["raw_rows_scope"]="all sampled-row errors retained in raw build JSON; published per-head distribution and worst8 rows"
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("build-volta-numeric/results"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks"))
    parser.add_argument("--cpu-log",type=Path,required=True)
    parser.add_argument("--modern-build-log",type=Path,required=True)
    parser.add_argument("--python-log",type=Path)
    parser.add_argument("--benchmark-python-log",type=Path)
    args=parser.parse_args()
    names={"before":"before.json","attention":"attention-real-final.json","performance":"performance.json","safety":"safety.json"}
    data={name:json.loads((args.results/path).read_text()) for name,path in names.items()}
    real=data["attention"]
    if len(real["legacy"])!=9 or {(c["step"],c["block"]) for c in real["full"]}!={(s,b) for s in (0,3,7) for b in (0,24,49)} or len(real["full"])!=9:
        raise ValueError("incomplete real activation coverage")
    if data["performance"].get("passed") is not True or data["safety"].get("status")!="passed":
        raise ValueError("incomplete performance or safety gates")
    cpu=args.cpu_log.read_text()
    if "100% tests passed, 0 tests failed out of 54" not in cpu or "Skipped" in cpu:
        raise ValueError("modern CPU54 gate failed or skipped")
    if "FAILED:" in args.modern_build_log.read_text():
        raise ValueError("modern build failed")
    args.output.mkdir(parents=True,exist_ok=True)
    sources={}
    for folder in ("native/src/kernels/attn/compat","native/src/kernels/linear/compat","native/tests/volta","scripts/volta"):
        for path in Path(folder).rglob("*"):
            if path.is_file() and path.suffix in (".h",".cuh",".cu",".cpp",".py",".sh",".json"):
                sources[str(path)]=digest(path)
    for path in map(Path,("native/src/kernels/attn/compat.h","native/src/kernels/common/numeric.h","native/CMakeLists.txt","native/cmake/VoltaDense.cmake")):
        sources[str(path)]=digest(path)
    reports={"before":data["before"],"attention":attention_report(real),"performance":data["performance"],"safety":data["safety"]}
    published={}
    for name,report in reports.items():
        report["raw_sha256"]=digest(args.results/names[name])
        path=args.output/("phase-2c.2-"+name+".json")
        write_rows(path,report,{"before":("results",),"attention":("legacy","full"),"performance":("results",)}.get(name,()))
        published[str(path)]=digest(path)
    for name in ("a16","gemm-performance","comparison","model","modern-spills"):
        path=args.output/("phase-2c.2-"+name+".json")
        if path.exists(): published[str(path)]=digest(path)
    manifest=dict(implementation_commit="330a03894e1d8678a5ddaed394dedcfeff26d6ab",phase2d_recommended=False,n3_status="open: raw strict and comparison6/9; prepared output9/9, prepared LSE6/9",branch="feature/volta-sm70",start_sha="969f7201cd96ce9eb8f3763363c9bdb4cd5b5036",
        initial_local_sha="cd63f9544ef191797d475d7917f9ac4e326210d8",upstream_main="6e629214acb5a4af14f38e0318350225467aea68",
        collection_git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        status="passed" if real.get("passed") else "numerical failure preserved",
        source_sha256=sources,published_sha256=published,
        raw_sha256={str(p):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in args.results.iterdir() if p.is_file() and p.suffix in (".json",".log")},
        modern_cpu=dict(passed=54,failed=0,skipped=0,log_sha256=digest(args.cpu_log)),
        modern_build_log_sha256=digest(args.modern_build_log),
        runtime_scope="dirty execution tree pinned by source/binary hashes; no full model integration or canonical-quality claim",
        privacy="only dedicated public fixture captures; no tensors/models/external sources/binaries/raw logs published")
    manifest["commands"]=[
        dict(command="flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/capture_numeric.sh",exit_code=0),
        dict(command="python scripts/volta/benchmarks/rework_activation.py --samples build-volta-rework/activation --output build-volta-numeric/results/before.json",exit_code=0),
        dict(command="python scripts/volta/benchmarks/numeric_attention.py --output build-volta-numeric/results/attention-real-final.json",exit_code=1,reason="preserved late-block numerical failures"),
        dict(command="python scripts/volta/benchmarks/numeric_comparison.py --output build-volta-numeric/results/attention-comparison.json",exit_code=1,reason="preserved BF16 comparison/prepared LSE failures"),
        dict(command="python scripts/volta/benchmarks/phase2c2_a16.py --samples build-volta-numeric/activation --model $EROS_MODEL --output build-volta-numeric/results/a16-real.json",exit_code=0),
        dict(command="python scripts/volta/benchmarks/numeric_gemm_performance.py --model $REF2VA_MODEL --output build-volta-numeric/results/gemm-performance.json",exit_code=0),
        dict(command="python scripts/volta/benchmarks/numeric_performance.py --output build-volta-numeric/results/performance.json",exit_code=0),
        dict(command="python3 scripts/volta/numeric_safety.py --output build-volta-numeric/results/safety.json",exit_code=0),
        dict(command="cmake --build build -j4 && COMFYUI_MODELS=off ctest --test-dir build --output-on-failure -L cpu",exit_code=0),
        dict(command="python3 scripts/check_spills.py build --strict-hot",exit_code=1,reason="four unchanged sm86 hot spills; new compat spills0"),
        dict(command="python3 scripts/volta/phase2c2_model.py",exit_code=0)]
    manifest["execution_environment"]=dict(gpu_lock="/tmp/tela-volta-phase2a.lock",python="/home/mune/venvs/comfy-v100/bin/python",
        LD_PRELOAD="/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12",
        EROS_MODEL="/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors",
        REF2VA_MODEL="/home/mune/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    manifest["doc_sha256"]={str(path):digest(path) for path in Path("docs/volta").glob("*.md")}
    manifest["python"]={}
    for name,path,expected in (("stdlib",args.python_log,57),("benchmark",args.benchmark_python_log,18)):
        if path:
            body=path.read_text()
            if not re.search(r"Ran "+str(expected)+r" tests",body) or "OK" not in body or re.search(r"FAILED|Traceback|skipped=",body):
                raise ValueError("incomplete Python suite: "+name)
            manifest["python"][name]=dict(passed=expected,failed=0,skipped=0,log_sha256=digest(path))
    manifest["implementation_source_verification"]={}
    for path,expected in data["safety"]["source_sha256"].items():
        if path.startswith("native/") or path in ("scripts/volta/mutation_a16.py","scripts/volta/mutation_component.py"):
            committed=subprocess.check_output(["git","show",manifest["implementation_commit"]+":"+path])
            actual=hashlib.sha256(committed).hexdigest()
            if actual!=expected: raise ValueError("implementation commit mismatch: "+path)
            manifest["implementation_source_verification"][path]=actual
    inventory=args.results/"inventory.json"
    if inventory.exists():
        manifest["native_inventory"]=json.loads(inventory.read_text())
        manifest["native_inventory_sha256"]=digest(inventory)
    path=args.output/"phase-2c.2-manifest.json"
    path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":main()
