#!/usr/bin/env python3
"""Fail-closed collection of the measured full-D128 leaf and its hardware gates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from phase2c_model import duration
from collect_phase2b5 import prior_summary


def digest(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()


def measurements(data):
    if data.get("status")!="passed":raise ValueError("incomplete comparison")
    lengths={128,512,1024,4096,16384,30801,34457,31222,34878,75626}
    if len(data["results"])!=len(lengths) or {r["q"] for r in data["results"]}!=lengths:
        raise ValueError("incomplete/duplicate shape coverage")
    expected={(backend,layout) for backend in ["wmma_fp32","fa2_cast_fp32","cutlass_cast_fp32","cat_fp32_lse_prepare","production_full128"]
              for layout in ["BHLD","BLHD","QKV-strided"]}
    for case in data["results"]:
        if (case["q"]!=case["k"] or case["heads"]!=56 or case["kv_heads"]!=56 or case["dim"]!=128 or
            case["causal"] or not case["full_k"]):raise ValueError("comparison scope mismatch")
        rows=[row for row in case["results"] if "passed" in row]
        if len(rows)!=len(expected) or {(r["backend"],r["input_layout"]) for r in rows}!=expected:
            raise ValueError("missing/duplicate candidate/layout")
        for row in rows:
            errors=[row["error"]["max_abs"],row["error"]["relative_l2"],row["lse_max_abs"]]
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in errors):
                raise ValueError("invalid numeric error")
            if (row.get("passed") is not True or row.get("finite_all") is not True or row.get("lse_passed") is not True or
                row["error"]["max_abs"]>=.002 or row["error"]["relative_l2"]>=.003 or row["lse_max_abs"]>=.0001):
                raise ValueError("failed numeric gate")
            if len(row["timing"])!=2:raise ValueError("missing repeated rounds")
            for timing in row["timing"]:
                stats=timing["event_ms"]
                values=[stats[key] for key in ["min","median","max"]]
                if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in values):
                    raise ValueError("invalid candidate timing")
                if not stats["min"]<=stats["median"]<=stats["max"] or type(stats["count"]) is not int or stats["count"]<3 or type(timing["warmup"]) is not int or timing["warmup"]<1:
                    raise ValueError("incomplete timing")
            if row["backend"]=="production_full128":
                duration(row)
                if case["q"]<=1024:
                    graph=row["graphs"]["cold_l2_graph"]
                    if graph["unique_binding_bytes"]<=64*1024**2:raise ValueError("cold graph pool too small")
    expected_oracle={(17,31,4,2,128,False),(129,129,2,2,64,True),(17,31,2,2,72,False),
        (128,128,2,1,128,True),(17,31,2,2,128,False),(63,65,2,2,128,False),(65,129,2,2,128,False)}
    keys=[tuple(c[k] for k in ["q","k","heads","kv_heads","dim","causal"]) for c in data["oracle"]]
    if set(keys)!=expected_oracle or len(keys)!=len(expected_oracle):raise ValueError("oracle case coverage incomplete")
    if any(not c["results"] or not any("passed" in r for r in c["results"]) or
           any(r.get("passed") is not True for r in c["results"] if "passed" in r) for c in data["oracle"]):
        raise ValueError("small oracle gate failed")


def gates(root):
    tests=(root/"native-tests.log").read_text()
    last=(root/"native-LastTest.log").read_text()
    names=re.findall(r'Test: ([^\n]+).*?Test time =[^\n]+\n.*?Test (Passed|Failed)\.',last,re.S)
    if ({name.strip() for name,status in names}!={"volta_contract","volta_leaf","volta_dense"} or len(names)!=3 or
        any(status!="Passed" for _,status in names) or "100% tests passed, 0 tests failed out of 3" not in tests):
        raise ValueError("native CTest missing/failed/skipped")
    if len(re.findall(r'^dense q=',last,re.M))!=12 or "graph_diff=0" not in last:
        raise ValueError("Dense numeric/graph cases incomplete")
    mutations=[json.loads(line) for line in (root/"mutation.log").read_text().splitlines() if line.startswith("{")]
    if {m["kind"] for m in mutations}!={"scale","lse","graph"} or len(mutations)!=3 or any(m["detected"] is not True for m in mutations):
        raise ValueError("mutation escaped")
    memcheck=(root/"native-memcheck.log").read_text()
    counts=re.findall(r'ERROR SUMMARY:\s*([0-9,]+) errors?',memcheck)
    if not counts or any(int(v.replace(",","")) for v in counts) or "volta_dense ok" not in memcheck:
        raise ValueError("memcheck failed")
    race=(root/"native-racecheck-suite.log").read_text()
    errors=re.findall(r'ERROR SUMMARY:\s*([0-9,]+) errors?',race)
    hazards=re.findall(r'RACECHECK SUMMARY:\s*(\d+) hazards displayed \((\d+) errors, (\d+) warnings\)',race)
    if ("racecheck summary: 2 passed, 0 skipped, 0 failed" not in race or
        not errors or any(int(v.replace(",","")) for v in errors) or not hazards or any(int(v) for row in hazards for v in row)):
        raise ValueError("race/synccheck gate failed")
    spills=json.loads((root/"spills-production.json").read_text())
    if spills["arches"]!=["sm_70"] or spills["hot_spill_count"] or spills["cold_spill_count"]:
        raise ValueError("production spills")
    memory=json.loads((root/"profile-mem.json").read_text())
    if not memory["passed"] or len(memory["runs"])!=2 or any(r["exit_code"] or r["vram_leak_mb"] or r["orphan_count"] for r in memory["runs"]):
        raise ValueError("memory gate failed")
    cpu=(root/"cpu-tests.log").read_text()
    cpu_tests=re.findall(r'Test\s+#\d+:\s+(\S+)\s+\.+\s+(Passed|\*\*\*Failed|\*\*\*Skipped)',cpu)
    if len(cpu_tests)!=54 or len({name for name,status in cpu_tests})!=54 or any(status!="Passed" for _,status in cpu_tests):
        raise ValueError("CPU suite incomplete/failed/skipped")
    for name,count in [("python-tests.log",38),("numeric-policy-tests.log",6)]:
        text=(root/name).read_text()
        if f"Ran {count} tests" not in text or "OK" not in text or "FAILED" in text or "Traceback" in text:
            raise ValueError("Python policy/regression suite failed")
    return dict(native_ctest=dict(passed=3,failed=0,skipped=0,dense_cases=12),mutation=mutations,
                cpu=dict(passed=54,failed=0,skipped=0),python=dict(regression=38,numeric_policy_and_scan=6),
                memcheck="0 errors",racecheck="0 hazards",synccheck="0 errors",spills=spills,memory_profile=memory)


def collect(root):
    data=json.loads((root/"native32.json").read_text())
    measurements(data)
    for name,expected in data["executed_sources"]["root_source_sha256"].items():
        if digest(Path(name))!=expected:raise ValueError("source changed after measurement: "+name)
    proof=gates(root)
    proof["prior_regression"]=prior_summary(root/"prior-LastTest.log")
    fa2=json.loads((root/"spills-fa2.json").read_text())
    inventory=json.loads((root/"native-inventory.json").read_text())
    if (inventory["external_header_count"]!=len(inventory["header_closure"]) or not inventory["sass_hmma_lines"] or
        inventory["sass_ldmatrix_lines"] or inventory["sass_cp_async_lines"] or
        any(name in inventory["native_ldd"].lower() for name in ["libtorch","libc10"])):
        raise ValueError("native dependency/ISA gate failed")
    hashes={p.name:digest(p) for p in root.iterdir() if p.suffix in {".json",".log",".d",".csv"} and p.is_file()}
    return data,dict(status="passed_for_narrow_full128_leaf; complete C1 semantic/prepare gate unfinished",
        branch_start_sha="d2034738e273ea60c0da05b0fd5cd0618714286e",upstream_sha="6e629214acb5a4af14f38e0318350225467aea68",
        external=dict(peisuke="b12f7a818695b6d94b66a327387533822e76670d",tlsneo="b61a7fbb425650accaa0a1021a055ed4b0e5dd17",
            cat="d02a050666497ba88c9c048f656f46ae544fc170",cat_cutlass="da5e086dab31d63815acafdac9a9c5893b1c69e2",
            torch="449b1768410104d3ed79d3bcfe4ba1d65c7f22c0",torch_cutlass="f88806b1e31dfa579842638740216dd41fc6c588"),
        implementation_commit="c57346d1fd1988019ad0b119b015ebb4c9d28151",gates=proof,peisuke_spills=fa2,
        native_inventory=inventory,raw_sha256=hashes,
        uncompleted=["FP32/BF16 norm/RoPE/range prepare","scale restore/admission","causal/GQA/D64/72/other Dv",
            "prefix/segments/weighted/valid/all-masked keys","full model/graph/real activations","sm86+89 canonical A/B","Windows"],
        hardware_counters="not run: ncu/nsys not installed; HBM traffic model is an estimate, not counter utilization")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks"))
    args=parser.parse_args()
    data,manifest=collect(args.results)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,value in [("phase-2c-native32.json",data),("phase-2c-build.json",manifest)]:
        (args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
