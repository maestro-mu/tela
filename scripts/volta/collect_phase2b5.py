#!/usr/bin/env python3
"""Collect public-sized Phase2B.5 measurements and hashes without publishing raw logs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import performance_model as pm
from phase2b5_model import checked_index


def digest(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()


def prior_summary(path):
    text=path.read_text()
    records=re.findall(r'Test: ([^\n]+).*?Test time =[^\n]+\n.*?Test (Passed|Failed)\.',text,re.S)
    selected={"kernels_dense_gemm","kernels_attn_volta","kernels_volta_prepare","nn_attention_f32",
        "nn_linear_a16","nn_a16_epilogue","nn_a16_chunk","nn_a16_lowbit","nn_a16_svd","nn_a16_checkpoint","nn_volta_ref2va"}
    names=[name.strip() for name,status in records]
    if set(names)!=selected or len(names)!=len(selected) or any(status!="Passed" for _,status in records):
        raise ValueError("incomplete or failing prior suite")
    if "real projections=200 sample_cells=12800" not in text:
        raise ValueError("missing 200-matrix prior oracle")
    summary_path=path.parent/"prior-tests.log"
    summary=summary_path.read_text()
    statuses=re.findall(r'Test\s+#\d+:\s+(\S+)\s+\.+\s+(Passed|\*\*\*Failed|\*\*\*Skipped)',summary)
    if {name for name,_ in statuses}!=selected or len(statuses)!=len(selected) or any(state!="Passed" for _,state in statuses):
        raise ValueError("prior CTest summary is partial, failing or skipped")
    return dict(selected=len(records),passed=sum(status=="Passed" for _,status in records),
        failed=sum(state=="***Failed" for _,state in statuses),skipped=sum(state=="***Skipped" for _,state in statuses),
        tests=[dict(name=name,status=state) for name,state in statuses],summary_sha256=digest(summary_path),
        log_sha256=digest(path),selected_output=[line for line in text.splitlines() if any(key in line for key in
            ["real projections=","real pipeline block=","real reference block=","bench block="])])


def validate_measurements(loaded,model):
    matrices=dict(zip(["qkv","out","fc1","fc2"],pm.matrices(model)))
    all_rows=[1,128,1024,2048,4096,30801,34457,31222,34878,75626]
    dtypes=["torch.float32","torch.bfloat16"]
    expected={(name,m,n,k,dtype) for name,(n,k) in matrices.items() for m in all_rows for dtype in dtypes}
    expected|={("w16a16",m,model["hidden"],model["hidden"],"torch.float32") for m in [1024,4096,30801,34457]}
    fields=["name","m","n","k","input_dtype"]
    if set(checked_index(loaded["gemm"]["results"],fields))!=expected:
        raise ValueError("incomplete GEMM shape coverage")
    expected_storage={key for key in expected if key[0]!="w16a16" and key[1] in {4096,30801,34457,31222,34878,75626}}
    if set(checked_index(loaded["storage"]["results"],fields))!=expected_storage:
        raise ValueError("incomplete storage shape coverage")
    for row in loaded["gemm"]["adversarial"]:
        if row["passed"]:continue
        error=row.get("error",{})
        if not (row.get("kind")=="subnormal" and row.get("k") in {256,512,5376} and row.get("requires_guard")
                and error.get("finite") is True and error.get("nan")==0 and error.get("inf")==0
                and error.get("reference_nonfinite")==0 and error.get("relative_l2")==1
                and 0<error.get("max_abs",0)<1e-34 and error.get("near_zero_count")==297):
            raise ValueError("unexpected adversarial failure")
    expected_norm={(count,k) for m in [1024,4096,30801,34457] for count,k in [(m,model["hidden"]),(m*model["heads"],model["head_dim"])]}
    if set(checked_index(loaded["norm"]["results"],["m","k"]))!=expected_norm:
        raise ValueError("incomplete norm shape coverage")
    if set(checked_index(loaded["norm"]["prepare"],["m","heads","dim"]))!={(m,model["heads"],model["head_dim"]) for m in [1024,4096,30801,34457]}:
        raise ValueError("incomplete QKV prepare coverage")
    for row in loaded["norm"]["oracle"]:
        if not row["candidate_passed"]:raise ValueError("candidate norm numeric failure")
        if row.get("passed") is False and (row["kind"],row["center"])!=("subnormal",False):
            raise ValueError("unexpected prior norm failure")
    expected_attention={(m,m,model["heads"],model["heads"],model["head_dim"],False,-1) for m in [4096,16384,30801,34457,75626]}
    cases=loaded["attention"]["results"]
    fields=["q","k","heads","kv_heads","dim","causal","valid_keys"]
    keys=[tuple(case[field] for field in fields) for case in cases]
    if set(keys)!=expected_attention or len(keys)!=len(expected_attention):
        raise ValueError("incomplete or duplicate Attention shapes")
    layouts={"BHLD","BLHD","QKV-strided"}
    expected_points={(backend,layout) for backend in ["tlsneo_wmma","pytorch_cutlass_sm70","pytorch_cutlass_fp32_output"] for layout in layouts}
    for case in cases:
        rows=[r for r in case["results"] if "passed" in r]
        if set(checked_index(rows,["backend","input_layout"]))!=expected_points:
            raise ValueError("incomplete or duplicate Attention layouts")
    for case in loaded["attention"]["oracle"]:
        if any(row.get("passed") is not True for row in case["results"]):raise ValueError("Attention oracle failed")
    expected_cast={(m,model["heads"],model["head_dim"]) for m in [4096,30801,34457,31222,34878,75626]}
    if set(checked_index(loaded["output_conversion"]["results"],["m","heads","dim"]))!=expected_cast:
        raise ValueError("incomplete output conversion coverage")
    if set(checked_index(loaded["output_conversion"]["norm_bridge"],["m","k"]))!={(m,model["hidden"]) for m,_,_ in expected_cast}:
        raise ValueError("incomplete corrected norm bridge coverage")


def collect_gates(results):
    validation=json.loads(next(line for line in (results/"validation.log").read_text().splitlines() if line.startswith("{")))
    if validation["status"]!="passed" or validation["delta_free"]!=0:raise ValueError("GPU validation/memory gate failed")
    sanitizers={}
    for name in ["memcheck","racecheck","synccheck"]:
        path=results/(name+".log");text=path.read_text()
        expected="RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" if name=="racecheck" else "ERROR SUMMARY: 0 errors"
        if expected not in text or '"status": "passed"' not in text:raise ValueError("sanitizer gate failed")
        sanitizers[name]=dict(status="passed",summary=expected,log_sha256=digest(path))
    spills={name:json.loads((results/("spills-"+name+".json")).read_text()) for name in ["candidate","prior"]}
    if any(row["hot_spill_count"] or row["cold_spill_count"] or row["arches"]!=["sm_70"] for row in spills.values()):
        raise ValueError("sm70 spill gate failed")
    memory=json.loads((results/"profile-mem.json").read_text())
    if not memory["passed"] or len(memory["runs"])!=2 or any(r["exit_code"] or r["vram_leak_mb"] or r["orphan_count"] for r in memory["runs"]):
        raise ValueError("repeated memory profile failed")
    cpu=(results/"cpu-tests.log").read_text()
    if "100% tests passed, 0 tests failed out of 54" not in cpu or "***Skipped" in cpu:
        raise ValueError("CPU regression suite is incomplete or failed")
    return dict(status="passed_for_experimental_scope",cuda_library="GEMM/validation: cuBLASLt12.9.2 via process-local LD_PRELOAD",
        validation=validation,sanitizers=sanitizers,spills=spills,memory_profile=memory,
        cpu=dict(passed=54,failed=0,skipped=0,log_sha256=digest(results/"cpu-tests.log")),
        full_model_graph="not run",modern_gpu_canonical="not run; production native unchanged",windows="not run")


def collect(results):
    loaded={name:json.loads((results/(name+".json")).read_text()) for name in ["gemm","attention","norm","storage","output_conversion"]}
    model=pm.validate(json.loads(Path("scripts/volta/phase-2b-input.json").read_text()))["model"]
    validate_measurements(loaded,model)
    gemm,norm=loaded["gemm"],loaded["norm"]
    telemetry=[]
    for path in sorted(results.glob("telemetry*.csv")):
        with path.open() as handle:telemetry.extend(csv.DictReader(handle))
    ranges={}
    for field in telemetry[0]:
        values=[]
        for row in telemetry:
            try:values.append(float(row[field].strip().split()[0]))
            except (ValueError,AttributeError):pass
        if values:ranges[field.strip()]={"min":min(values),"max":max(values)}
    source_root=Path("scripts/volta/benchmarks")
    source_hashes={str(p):digest(p) for p in sorted(source_root.iterdir()) if p.suffix in {".py",".cu",".cpp",".sh"}}
    for name in ["measure_output_conversion.py","measure_inventory.py","validate_candidates.py","collect_phase2b5.py","phase2b5_model.py","test_phase2b5.py"]:
        path=Path("scripts/volta")/name
        source_hashes[str(path)]=digest(path)
    logs={p.name:digest(p) for p in sorted(results.glob("*.log"))}
    legacy=json.loads(Path("docs/volta/benchmarks/phase-2b-leaf.json").read_text())
    manifest=dict(schema_version=1,status="passed_with_numeric_exclusions",source_sha=gemm["environment"]["tela_sha"],
        numeric_exclusions="W8A16 subnormal rows lose values: no unconditional fast-path acceptance. Original RMSNorm subnormal loss retained; independent denominator correction passes.",
        source_sha256=source_hashes,raw_log_sha256=logs,telemetry_ranges=ranges,telemetry_samples=len(telemetry),
        gemm=gemm,attention=loaded["attention"],norm=norm,storage=loaded["storage"],output_conversion=loaded["output_conversion"],
        legacy_bf16=[r for r in legacy["cases"] if r.get("test")=="bf16" and r.get("m") in {30801,34457}])
    manifest["prior_tests"]=prior_summary(results/"prior-LastTest.log")
    inventory=json.loads((results/"inventory.json").read_text())
    if inventory["prior_sha"]!=gemm["prior_sha"] or inventory["prior_tracked_source_unchanged"] is not True:
        raise ValueError("prior source inventory mismatch")
    actual=inventory.get("cu129_recheck",inventory)["loaded_probe_facts"]["cublaslt_version"]
    if actual!=120902:raise ValueError("comparison requires the recorded cuBLASLt12.9.2 runtime")
    manifest["inventory"]=inventory
    for path,value in inventory["additional_source_sha256"].items():
        if source_hashes.get(path)!=value:raise ValueError("executed auxiliary source differs from local source")
    manifest["output_conversion"]["source_sha256"]=inventory["additional_source_sha256"]["scripts/volta/measure_output_conversion.py"]
    manifest["gates"]=collect_gates(results)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2b.5-comparison.json"))
    args=parser.parse_args()
    manifest=collect(args.results)
    # Rows remain complete JSON objects, one per line; no raw tensors or per-iteration traces.
    args.output.write_text(json.dumps(manifest,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":main()
