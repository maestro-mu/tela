#!/usr/bin/env python3
"""Collect successful component evidence; reject incomplete or late failures."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from collect_phase2c import digest
from mutation_component import cases
from phase2c1_model import duration, number


def repository_path(path, repository):
    path=Path(path)
    return (path if path.is_absolute() else repository/path).resolve().relative_to(repository.resolve()).as_posix()


def sanitizers(memcheck, race):
    counts=re.findall(r"ERROR SUMMARY:\s*([0-9,]+) errors?",memcheck+race)
    hazards=re.findall(r"RACECHECK SUMMARY:\s*(\d+) hazards displayed \((\d+) errors, (\d+) warnings\)",race)
    if (not counts or any(int(n.replace(",","")) for n in counts) or not hazards or any(int(n) for row in hazards for n in row) or
        "volta_component ok" not in memcheck or "racecheck summary: 4 passed, 0 skipped, 0 failed" not in race):
        raise ValueError("sanitizer failure, skip or incomplete execution")


def mutations(text, expected):
    rows=[json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if len(rows)!=len(expected) or {r["kind"] for r in rows}!=set(expected) or any(r.get("detected") is not True or r.get("returncode")!=1 for r in rows):
        raise ValueError("mutation escaped or was not executed")
    if "Traceback" in text:raise ValueError("late mutation failure")
    return rows


def paired_evidence(data):
    if (data.get("status")!="passed" or data.get("bit_exact") is not True or
        data.get("same_input_scratch_output_lse_bindings") is not True or data.get("length")!=75626 or
        data.get("heads")!=56 or data.get("dim")!=128 or data.get("full_k") is not True or
        type(data.get("rounds")) is not int or data["rounds"]<4 or set(data["results"])!={"phase2c","phase2c1"}):
        raise ValueError("paired high-L scope or correctness failed")
    for result in data["results"].values():
        if result.get("passed") is not True or result.get("finite_all") is not True or result.get("lse_passed") is not True:
            raise ValueError("paired numeric gate failed")
        if number(result["error"]["max_abs"])>=.002 or number(result["error"]["relative_l2"])>=.003 or number(result["lse_max_abs"])>=.0001:
            raise ValueError("paired oracle exceeded frozen bar")
        if len(result["timing"])!=data["rounds"]:raise ValueError("paired rounds missing")
        for run in result["timing"]:
            stats=run["event_ms"]
            values=[number(stats[key],True) for key in ["min","median","max"]]
            if values!=sorted(values) or type(stats["count"]) is not int or stats["count"]<3 or run["warmup"]<1:
                raise ValueError("invalid paired timing")
    if number(data["new_over_old"],True)>1.05:raise ValueError("unresolved repeated high-L regression")


def collect(root):
    performance=json.loads((root/"performance.json").read_text())
    if performance.get("status")!="passed":raise ValueError("performance/oracle did not complete")
    expected={128,512,1024,4096,16384,30801,34457,31222,34878,75626}
    for section in ["prepared","raw"]:
        if len(performance[section])!=10 or {r["length"] for r in performance[section]}!=expected:
            raise ValueError("incomplete performance shape coverage")
    for row in performance["raw"]:duration(row)
    for row in performance["prepared"]:
        if row.get("bit_exact") is not True or any(r.get("passed") is not True or r.get("finite_all") is not True for r in row["results"].values()):
            raise ValueError("legacy leaf correctness regression")
    if {r["family"] for r in performance["shapes"]}!={"qwen-lm-shape","qwen-vision-shape","video-vae-shape","image-vae-shape"} or any(r.get("passed") is not True for r in performance["shapes"]):
        raise ValueError("caller shape oracle did not pass")
    for path,expected_hash in performance["source_sha256"].items():
        if digest(Path(path))!=expected_hash:raise ValueError("measured source changed: "+path)
    paired=json.loads((root/"paired-leaf.json").read_text())
    paired_evidence(paired)
    for path,expected_hash in paired["source_sha256"].items():
        if digest(Path(path))!=expected_hash:raise ValueError("paired source changed: "+path)
    if paired["binary_sha256"]["phase2c"]!=performance["binary_sha256"]["build-volta-phase2c/libdense.so"] or paired["binary_sha256"]["phase2c1"]!=performance["binary_sha256"]["build-volta-component/libdense.so"]:
        raise ValueError("paired binaries differ from primary measurement")
    ctest=(root/"ctest.log").read_text()
    if "100% tests passed, 0 tests failed out of 4" not in ctest or "***" in ctest:raise ValueError("native CTest gate incomplete")
    last=(root/"LastTest.log").read_text()
    if "volta_component ok" not in last or "cancellation_risk" not in last:raise ValueError("component numerical cases missing")
    numeric=re.findall(r"^component ([^\n]+)",last,re.M)
    breakdown=[json.loads(line.removeprefix("component_errors ")) for line in last.splitlines() if line.startswith("component_errors ")]
    if len(breakdown)!=sum("raw_max=" in line for line in numeric):raise ValueError("head/query error breakdown missing")
    for row in breakdown:
        for key in ["raw_head_max_abs","prepared_head_max_abs","raw_query_max_abs","prepared_query_max_abs"]:
            if len(row[key])!=(row["heads"] if "head" in key else row["queries"]):raise ValueError("incomplete error vector")
            for value in row[key]:number(value)
    sanitizers((root/"memcheck.log").read_text(),(root/"racecheck.log").read_text())
    mutation=mutations((root/"mutation.log").read_text(),cases())
    legacy_mutation=mutations((root/"mutation-dense.log").read_text(),["scale","lse","graph"])
    spills=json.loads((root/"spills.json").read_text())
    if spills["arches"]!=["sm_70"] or spills["hot_spill_count"] or spills["cold_spill_count"]:raise ValueError("spill gate failed")
    memory=json.loads((root/"memory.json").read_text())
    if not memory["passed"] or len(memory["runs"])!=2 or any(r["exit_code"] or r["vram_leak_mb"] or r["orphan_count"] for r in memory["runs"]):
        raise ValueError("memory gate failed")
    asan=(root/"asan-leak.log").read_text()
    if "100% tests passed, 0 tests failed out of 4" not in asan or any(s in asan for s in ["ERROR:","runtime error:","***"]):
        raise ValueError("ASan/UBSan/LSan gate failed")
    cpu=(root/"cpu-tests.log").read_text()
    passed=re.findall(r"Test\s+#\d+:\s+(\S+)\s+\.+\s+(Passed|\*\*\*Failed|\*\*\*Skipped)",cpu)
    if len(passed)!=54 or len({name for name,_ in passed})!=54 or any(status!="Passed" for _,status in passed):
        raise ValueError("modern CPU suite failed or skipped")
    for filename,count in [("python-tests.log",44),("policy-tests.log",6)]:
        text=(root/filename).read_text()
        if f"Ran {count} tests" not in text or "OK" not in text or any(s in text for s in ["FAILED","Traceback"]):
            raise ValueError("Python regression failed")
    inventory=json.loads((root/"inventory.json").read_text())
    for path,expected_hash in inventory["component_sha256"].items():
        if digest(Path(path))!=expected_hash:raise ValueError("verified component/test source changed: "+path)
    if digest(root.parent/"test_volta_component")!=inventory["binary_sha256"]:
        raise ValueError("verified native binary changed")
    if not inventory["sass_hmma_lines"] or inventory["sass_ldmatrix_lines"] or inventory["sass_cp_async_lines"] or any(s in inventory["native_ldd"].lower() for s in ["libtorch","libc10"]):
        raise ValueError("ISA/dependency gate failed")
    return dict(status="passed for documented isolated component contract; full model inference remains disabled",
        branch_start_sha="45298033e33eafd45016c06c0510048b33edced2",upstream_sha="6e629214acb5a4af14f38e0318350225467aea68",
        executed_git_head=performance["git_head"],performance_source_sha256=performance["source_sha256"],
        native_ctest=dict(passed=4,failed=0,skipped=0,legacy_dense_oracles=12,component_case_lines=numeric,head_query_error_breakdown=breakdown),
        modern_cpu=dict(passed=54,failed=0,skipped=0),python=dict(regression=44,policy=6),
        asan_ubsan_lsan="4 suites passed; host .cpp/test instrumentation; leak detection enabled",
        mutation=mutation,legacy_mutation=legacy_mutation,spills=spills,memory=memory,native_inventory=inventory,
        paired_high=dict(passed=True,new_over_old=paired["new_over_old"],rounds=paired["rounds"],bit_exact=paired["bit_exact"]),
        commands=[
            "cmake -S native -B build-volta-component -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DH3_VOLTA_FMHA_ROOT=$HOME/tela-phase2c-1cat -DH3_VOLTA_CUTLASS_ROOT=$HOME/tela-phase2c-cutlass -DH3_TESTS=ON",
            "cmake --build build-volta-component -j 4",
            "bash scripts/volta/benchmarks/build_component.sh",
            "LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 flock /tmp/tela-volta-phase2a.lock $HOME/venvs/comfy-v100/bin/python scripts/volta/benchmarks/phase2c1.py --output build-volta-component/results/performance.json --shapes",
            "LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 flock /tmp/tela-volta-phase2a.lock $HOME/venvs/comfy-v100/bin/python scripts/volta/benchmarks/paired_leaf.py --output build-volta-component/results/paired-leaf.json",
            "ctest --test-dir build-volta-component --output-on-failure",
            "python3 scripts/volta/mutation_dense.py --build build-volta-component",
            "python3 scripts/volta/mutation_component.py --build build-volta-component",
            "compute-sanitizer --tool memcheck --error-exitcode 86 ./build-volta-component/test_volta_component",
            "bash scripts/racecheck.sh build-volta-component",
            "python3 scripts/check_spills.py build-volta-component --strict-hot --json build-volta-component/results/spills.json",
            "python3 scripts/profile_mem.py --repeat 2 --json build-volta-component/results/memory.json --forbid-nonzero --forbid-oom --forbid-orphans --warm-max-write-mb 1 --max-vram-leak-mb 0 --max-rss-mb 2048 -- ./build-volta-component/test_volta_component",
            "ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-volta-component-asan --output-on-failure",
            "ctest --test-dir build-volta-modern-c1 --output-on-failure -L cpu",
            "python3 -m unittest discover -s scripts/volta -p test_*.py",
            "PYTHONPATH=scripts/volta/benchmarks $HOME/venvs/comfy-v100/bin/python -m unittest test_candidates test_phase2c_scan"],
        pending=dict(full_model_graph="Not run; sm70 model capability remains false",sm86_sm89_renders="Not run; GPUs unavailable",
            windows="Not run",real_activation_admission="Not run; Phase3A",audio_d256="Explicitly unsupported",
            hbm_counters="Not run; no ncu/nsys installed or added"),
        raw_sha256={p.name:digest(p) for p in root.iterdir() if p.is_file() and p.name!="manifest.json" and p.suffix in {".json",".log"}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2c.1-build.json"))
    parser.add_argument("--implementation-commit")
    args=parser.parse_args()
    result=collect(args.results)
    if args.implementation_commit:
        sha=args.implementation_commit
        if not re.fullmatch(r"[0-9a-f]{40}",sha):parser.error("full implementation commit SHA required")
        paired=json.loads((args.results/"paired-leaf.json").read_text())
        sources={**result["performance_source_sha256"],**result["native_inventory"]["component_sha256"],**paired["source_sha256"]}
        repository=Path(subprocess.check_output(["git","rev-parse","--show-toplevel"],text=True).strip())
        for path,expected in sources.items():
            data=subprocess.check_output(["git","show",sha+":"+repository_path(path,repository)])
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError("committed source mismatch: "+path)
        result.update(implementation_commit=sha,committed_source_count=len(sources))
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":main()
