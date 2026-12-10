#!/usr/bin/env python3
"""Run and collect the isolated Phase 2C.2 hardware safety gates under the caller's GPU lock."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from collect_phase2c1 import mutations
from collect_phase2c import digest
from mutation_component import cases, policy_cases, scaling_cases
from mutation_a16 import CASES as A16_CASES, policy_cases as a16_policy_cases


def ctest_result(text):
    summary=re.findall(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)",text)
    if summary!=[("100","0","5")] or re.search(r"Skipped|NOT RUN|\*\*\*Failed|Sanitizer:|runtime error:",text):
        raise ValueError("incomplete or failed five-test CTest suite")
    return dict(passed=5,failed=0,skipped=0)


def sanitizer_result(memcheck,a16_memcheck,race):
    counts=re.findall(r"ERROR SUMMARY:\s*([0-9,]+) errors?",memcheck+a16_memcheck+race)
    hazards=re.findall(r"RACECHECK SUMMARY:\s*(\d+) hazards displayed \((\d+) errors, (\d+) warnings\)",race)
    if ("volta_component ok" not in memcheck or "volta_a16 ok" not in a16_memcheck or len(counts)<2 or any(int(n.replace(",","")) for n in counts) or
            not hazards or any(int(n) for row in hazards for n in row) or
            re.findall(r"racecheck summary: (\d+) passed, (\d+) skipped, (\d+) failed",race)!=[("6","0","0")]):
        raise ValueError("CUDA sanitizer failure, skip, warning or missing execution")
    return dict(memcheck_component="passed",memcheck_a16="passed",synccheck_runs=3,racecheck_runs=3,errors=0,hazards=0,warnings=0)


def a16_mutations(text):
    rows=[json.loads(line) for line in text.splitlines() if line.startswith("{")]
    expected=A16_CASES|a16_policy_cases()
    if (len(rows)!=len(expected) or {row["mutation"] for row in rows}!=set(expected) or
            any(row.get("killed") is not True or row.get("exit_code")!=1 for row in rows) or "Traceback" in text):
        raise ValueError("A16 mutation escaped, was not run or failed late")
    return rows


def commands(build,asan,results,scaling=False):
    plain={}
    return [
        ("ctest",["ctest","--test-dir",str(build),"--output-on-failure"],plain),
        ("mutation",[sys.executable,"scripts/volta/mutation_component.py","--build",str(build),"--policies","--run-only"] + (["--scaling"] if scaling else []),plain),
        ("mutation-a16",[sys.executable,"scripts/volta/mutation_a16.py","--build",str(build),"--policies","--run-only"],plain),
        ("asan",["ctest","--test-dir",str(asan),"--output-on-failure"],
            {"LD_PRELOAD":None,"ASAN_OPTIONS":"protect_shadow_gap=0:detect_leaks=1:halt_on_error=1","UBSAN_OPTIONS":"halt_on_error=1"}),
        ("memcheck",["compute-sanitizer","--tool","memcheck","--error-exitcode","99",str(build/"test_volta_component")],plain),
        ("memcheck-a16",["compute-sanitizer","--tool","memcheck","--error-exitcode","99",str(build/"test_volta_a16")],plain),
        ("racecheck",["bash","scripts/racecheck.sh",str(build)],plain),
        ("memory",[sys.executable,"scripts/profile_mem.py","--repeat","2","--ram-cap","2G","--warm-max-write-mb","1",
            "--max-vram-leak-mb","0","--forbid-nonzero","--forbid-oom","--forbid-orphans","--json",str(results/"numeric-memory.json"),
            "--",str(build/"test_volta_component")],plain),
        ("memory-a16",[sys.executable,"scripts/profile_mem.py","--repeat","2","--ram-cap","2G","--warm-max-write-mb","1",
            "--max-vram-leak-mb","0","--forbid-nonzero","--forbid-oom","--forbid-orphans","--json",str(results/"numeric-memory-a16.json"),
            "--",str(build/"test_volta_a16")],plain),
        ("spills",[sys.executable,"scripts/check_spills.py",str(build),"--strict-hot","--json",str(results/"numeric-spills.json")],plain),
        ("sass",["cuobjdump","--dump-sass",str(build/"libh3_volta.a")],plain),
    ]


def inventory(build,asan,scaling=False):
    files=list(map(Path,["native/CMakeLists.txt","native/cmake/VoltaDense.cmake","native/src/kernels/attn/compat.h",
        "native/src/kernels/common/numeric.h"]))
    files+=sorted(Path("native/src/kernels/attn/compat").glob("*"))
    files+=sorted(Path("native/src/kernels/linear/compat").glob("*"))
    files+=sorted(Path("native/tests/volta").glob("*"))
    files+=list(map(Path,["scripts/volta/numeric_safety.py","scripts/volta/mutation_component.py","scripts/volta/mutation_a16.py","scripts/racecheck.sh",
        "scripts/profile_mem.py","scripts/check_spills.py","scripts/volta/collect_phase2c1.py","scripts/volta/collect_phase2c.py",
        "scripts/volta/collect_phase2b5.py","scripts/volta/phase2c_model.py","scripts/volta/test_numeric_safety.py"]))
    sources={str(p):digest(p) for p in files if p.is_file()}
    binaries=[folder/("test_volta_"+name) for folder in [build,asan] for name in ["contract","leaf","a16","dense","component"]]
    binaries += [build/"libh3_volta.a",asan/"libh3_volta.a"]
    mutants=sorted((build/"mutation_component").glob("*/test_component"))
    if len(mutants)!=len(cases()|policy_cases()|(scaling_cases() if scaling else {})):raise ValueError("mutation binaries incomplete")
    a16_mutants=sorted((build/"mutation_a16").glob("*/test_a16"))
    if len(a16_mutants)!=len(A16_CASES|a16_policy_cases()):raise ValueError("A16 mutation binaries incomplete")
    binaries += mutants+a16_mutants
    return sources,{str(p):digest(p) for p in binaries}


def collect(results,scaling=False):
    read=lambda name:(results/("numeric-"+name+".log")).read_text()
    release,asan=ctest_result(read("ctest")),ctest_result(read("asan"))
    rows=mutations(read("mutation"),cases()|policy_cases()|(scaling_cases() if scaling else {}))
    a16_rows=a16_mutations(read("mutation-a16"))
    sanitizer=sanitizer_result(read("memcheck"),read("memcheck-a16"),read("racecheck"))
    memory,a16_memory=[json.loads((results/name).read_text()) for name in ["numeric-memory.json","numeric-memory-a16.json"]]
    for report in [memory,a16_memory]:
        if (report.get("passed") is not True or report.get("failures") or len(report.get("runs",[]))!=2 or
                any(run.get("exit_code")!=0 or run.get("vram_leak_mb")!=0 or run.get("failures") for run in report["runs"])):
            raise ValueError("memory profile missing, failed or leaked VRAM")
    spills=json.loads((results/"numeric-spills.json").read_text())
    if spills["hot_spill_count"] or spills["arches"]!=["sm_70"]:raise ValueError("sm70 spill gate failed")
    sass=read("sass")
    operations={name:len(re.findall(r"\b"+name+r"(?:\.|\b)",sass)) for name in ["HMMA","LDSM","LDGSTS","LDL","STL"]}
    if not operations["HMMA"] or operations["LDSM"] or operations["LDGSTS"]:raise ValueError("invalid Volta SASS")
    return dict(release=release,asan_ubsan_lsan=asan,mutations=rows,a16_mutations=a16_rows,cuda_sanitizers=sanitizer,
        memory=memory,a16_memory=a16_memory,spills=spills,sass=operations)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-numeric"))
    parser.add_argument("--asan-build",type=Path,default=Path("build-volta-numeric-asan"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--collect-only",action="store_true")
    parser.add_argument("--scaling",action="store_true")
    args=parser.parse_args()
    results=args.build/"results"; results.mkdir(parents=True,exist_ok=True)
    source,binary=inventory(args.build,args.asan_build,args.scaling)
    cache=(args.asan_build/"CMakeCache.txt").read_text()
    if "CMAKE_CXX_FLAGS:STRING=-fsanitize=address,undefined -fno-omit-frame-pointer" not in cache:
        raise ValueError("ASan/UBSan host instrumentation not configured")
    evidence=[args.build/"CMakeCache.txt",args.asan_build/"CMakeCache.txt",args.build/"results/safety-build-final.log",
        args.asan_build/"build-final.log",args.build/"results/mutation-compile-final.log",args.build/"results/mutation-a16-compile-final.log"]
    report=dict(utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),status="running",
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),source_sha256=source,binary_sha256=binary,
        build_evidence_sha256={str(path):digest(path) for path in evidence},
        scope="isolated production components, not full model graph or canonical render",commands=[],
        residual={"model_graph_cfg1_cfg2":"not run: sm70 model not integrated","sm86_sm89_canonical":"not run: hardware unavailable",
            "windows":"not run","tsan":"not applicable to changed scope: no new host shared mutable state"})
    try:
        for name,command,overrides in commands(args.build,args.asan_build,results,args.scaling):
            log=results/("numeric-"+name+".log")
            environment=os.environ.copy()
            for key,value in overrides.items():
                if value is None:environment.pop(key,None)
                else:environment[key]=value
            if not args.collect_only:
                with log.open("w") as output:subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=environment,check=True)
            report["commands"].append(dict(name=name,command=command,environment=overrides,log=str(log),sha256=digest(log)))
            print(name,"completed",flush=True)
        if inventory(args.build,args.asan_build,args.scaling)!=(source,binary):raise ValueError("source or binaries changed during safety gates")
        report["gates"]=collect(results,args.scaling)
        report["status"]="passed"
    except Exception as error:
        report["status"]="failed"; report["failure"]=str(error)
        raise
    finally:
        report["utc_end"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
