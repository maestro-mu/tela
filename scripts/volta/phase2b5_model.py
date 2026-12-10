#!/usr/bin/env python3
"""Candidate budgets from matched Phase2B.5 leaves; preserves every older model input."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import performance_model as pm


def seconds(timing):
    raw=timing["event_ms"]["median"]
    if isinstance(raw,bool) or not isinstance(raw,(int,float)) or not math.isfinite(raw) or raw<=0:
        raise ValueError("invalid measured duration")
    return raw/1000


def checked_index(rows,fields):
    result={}
    for row in rows:
        if row.get("passed") is not True:
            raise ValueError("unqualified measurement")
        key=tuple(row[field] for field in fields)
        if key in result:
            raise ValueError("duplicate measurement")
        result[key]=row
    return result


def memory_plan(old,model,hardware,scenario,rows,state_bytes,qkv_lifetime,attention_output_bytes=4,
                attention_backend="tlsneo_wmma",layout="BLHD"):
    h,a,f=model["hidden"],model["heads"]*model["head_dim"],model["ffn"]
    old_mem=old["memory"]
    chunk=min(rows,4096)
    # Legacy activation owns BF16 h/attn/y and half QKV; retain its canvas/RoPE remainder.
    remainder=old_mem["activation_gib"]*pm.GIB-rows*(4*h+8*a)
    state=state_bytes*rows*(2*h+a)
    prepared=6*rows*a
    qkv=12*rows*a if qkv_lifetime=="full_fp32" else 4*rows*a
    snapshots=2*(2*f*h+h*f)
    scratch=snapshots+2*chunk*max(k for _,k in pm.matrices(model))+4*chunk*2*f+4*chunk*f+32*1024**2
    qkv_projection=2*3*a*h+2*chunk*h+4*chunk*3*a+32*1024**2
    attention_temp=0 if state_bytes==attention_output_bytes==4 else attention_output_bytes*rows*a
    if attention_backend=="pytorch_cutlass_fp32_output" and attention_output_bytes==4:
        attention_temp=(6 if state_bytes==2 else (2 if layout=="BHLD" else 4))*rows*a
    phases=dict(qkv_projection=qkv+qkv_projection+(4*rows*a if qkv_lifetime=="v_only" else 0),
        qkv_prepare=qkv+prepared,attention=prepared+attention_temp+4*rows*model["heads"],mlp=scratch)
    phase_working=max(phases.values())
    retired_sum=8*scenario["chunk_rows"]*2*f
    reserve=old_mem["reserve_gib"]*pm.GIB-retired_sum
    other=old_mem["other_weights_gib"]*pm.GIB
    main=old_mem["main_weights_gib"]*pm.GIB
    ring=2*max(n*k+4*n for n,k in pm.matrices(model))
    fixed=remainder+state+phase_working+reserve+other+ring
    room=(hardware["vram_gib"]*pm.GIB-fixed)/main
    blocks=min(math.floor(scenario["resident_fraction"]*model["blocks"]),math.floor(room*model["blocks"]))
    if blocks<0:
        raise ValueError("no feasible bounded memory plan")
    resident=blocks/model["blocks"]
    dit=(fixed+resident*main)/pm.GIB
    peak=max(dit,scenario["text_peak_gib"],scenario["vae_peak_gib"])
    if peak>hardware["vram_gib"]+1e-9:
        raise ValueError("candidate exceeds VRAM capacity")
    return dict(kind="estimate; no integrated allocator/profile proof",peak_gib=peak,dit_peak_gib=dit,
        resident_fraction=resident,resident_blocks=blocks,requested_resident_fraction=scenario["resident_fraction"],
        state_gib=state/pm.GIB,qkv_fp32_gib=qkv/pm.GIB,prepared_half_gib=prepared/pm.GIB,
        mlp_scratch_gib=scratch/pm.GIB,phase_working_gib=phase_working/pm.GIB,
        attention_output_temp_gib=attention_temp/pm.GIB,
        phase_working_gib_by_phase={key:value/pm.GIB for key,value in phases.items()},
        other_activation_gib=remainder/pm.GIB,reserve_gib=reserve/pm.GIB,
        qkv_lifetime=qkv_lifetime,retired_int64_sum_reserve_gib=retired_sum/pm.GIB)


def validate_config(config):
    pm.keys(config,"schema_version source_sha base_input comparison assumptions uncertainty variants candidates".split())
    if type(config.get("schema_version")) is not int or config["schema_version"]!=1:
        raise ValueError("unsupported candidate input schema")
    if not isinstance(config.get("source_sha"),str) or len(config["source_sha"])!=40 or any(c not in "0123456789abcdef" for c in config["source_sha"]):
        raise ValueError("requires full source SHA")
    def finite(value,minimum,positive=False):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<minimum or (positive and value==0):
            raise ValueError("invalid candidate estimate")
    if set(config["variants"])!={"initial","optimized"}:raise ValueError("requires initial/optimized variants")
    for row in config["variants"].values():
        pm.keys(row,["gemm_gain","attention_gain"])
        for name in ["gemm_gain","attention_gain"]:finite(row[name],0,True)
    if set(config["uncertainty"])!={"optimistic","standard","pessimistic"}:
        raise ValueError("requires all three uncertainty scenarios")
    for row in config["uncertainty"].values():
        pm.keys(row,["main_fp32_fraction","integration_reserve_s"])
        finite(row["main_fp32_fraction"],0)
        finite(row["integration_reserve_s"],0)
        if row["main_fp32_fraction"]>1:raise ValueError("fallback fraction outside bounds")
    if not config["candidates"]:raise ValueError("requires candidates")
    for row in config["candidates"].values():
        pm.keys(row,"input_dtype state_bytes fixed_projection attention_backend layout qkv_lifetime".split())
        if (row["state_bytes"],row["input_dtype"]) not in {(2,"torch.bfloat16"),(4,"torch.float32")} or type(row["state_bytes"]) is not int:
            raise ValueError("inconsistent candidate state dtype")
        if row["qkv_lifetime"] not in {"full_fp32","v_only"} or row["fixed_projection"] not in {"fp32","range_w16"}:
            raise ValueError("unsupported candidate policy")
        if row["attention_backend"] not in {"tlsneo_wmma","pytorch_cutlass_fp32_output"} or row["layout"] not in {"BHLD","BLHD","QKV-strided"}:
            raise ValueError("unsupported Attention policy")


def calculate(config,comparison,base):
    validate_config(config)
    if comparison["status"]!="passed_with_numeric_exclusions":
        raise ValueError("requires checked experimental comparison")
    data=pm.validate(base)
    model,hardware=data["model"],data["hardware"]
    gemm=checked_index(comparison["gemm"]["results"],["m","n","k","input_dtype"])
    storage=checked_index(comparison["storage"]["results"],["m","n","k","input_dtype"])
    norms=checked_index(comparison["norm"]["results"],["m","k"])
    prepare=checked_index(comparison["norm"]["prepare"],["m"])
    output_conversion=checked_index(comparison["output_conversion"]["results"],["m","heads","dim"])
    norm_bridges=checked_index(comparison["output_conversion"]["norm_bridge"],["m","k"])
    attn={}
    for case in comparison["attention"]["results"]:
        if (case["q"]!=case["k"] or case["heads"]!=model["heads"] or case["kv_heads"]!=model["heads"]
            or case["dim"]!=model["head_dim"] or case["causal"] or case["valid_keys"]!=-1):
            raise ValueError("Attention measurement scope mismatch")
        for row in case["results"]:
            if row["backend"] in {"tlsneo_wmma","pytorch_cutlass_fp32_output"}:
                if row["passed"] is not True:
                    raise ValueError("Attention numeric gate failed")
                key=(case["q"],case["k"],case["heads"],case["kv_heads"],case["dim"],row["backend"],row["input_layout"])
                if key in attn:raise ValueError("duplicate Attention measurement")
                attn[key]=row
    old_results=pm.calculate(base)["results"]
    output=[]
    for old in old_results:
        workload=data["workloads"][old["workload"]]
        scenario=data["scenarios"][old["scenario"]]
        uncertainty=config["uncertainty"][old["scenario"]]
        rows=old["shapes"][0]["q"]
        if len(workload["forwards"])!=1 or any(s["q"]!=rows or s["k"]!=rows for s in old["shapes"]):
            raise ValueError("this overlay requires one full-row schedule; extend explicitly for reuse/CFG")
        count=old["forward_count"]*model["blocks"]
        variant=config["variants"][old["backend"]]
        fallback=uncertainty["main_fp32_fraction"]
        if not 0<=fallback<=1:
            raise ValueError("fallback fraction outside bounds")
        for candidate_name,candidate in config["candidates"].items():
            dtype=candidate["input_dtype"]
            points=[gemm[rows,n,k,dtype] for n,k in pm.matrices(model)]
            if candidate["state_bytes"]==2:
                cold=sum(seconds(storage[rows,n,k,dtype]["timings"]["cold"]) for n,k in pm.matrices(model))
            else:
                cold=sum(seconds(p["timings"]["cold"]) for p in points)
            dot=sum(seconds(p["timings"]["gemm"]) for p in points)
            if cold<dot:raise ValueError("cold projection is smaller than prepared GEMM; review timing boundary")
            conversion=cold-dot
            # BF16 fixed-projection share remains 3%, independent of main A16 speed.
            bf16_points=[r for r in comparison["legacy_bf16"] if r["m"]==rows]
            if len(bf16_points)==4:
                fp32=sum(r["median_s"] for r in bf16_points)
                fp32_source="matched Phase2B BF16->pedantic-FP32 leaf; proxy for range fallback"
            else:
                ops=sum(pm.gemm_flops(rows,n,k) for n,k in pm.matrices(model))
                fp32=ops/(hardware["fp32_tflops"]*scenario["fp32_eff"]*1e12)
                fp32_source="estimate from FP32 rate; BF16 full projection shape not measured"
            projection=model["projection_fraction"]*fp32
            if candidate["fixed_projection"]=="range_w16":
                w16=[r for r in comparison["gemm"]["results"] if r["name"]=="w16a16" and r["m"]==rows]
                proxies=w16 or [r for r in comparison["gemm"]["results"] if r["name"]=="w16a16"]
                rate=min(pm.gemm_flops(r["m"],r["n"],r["k"])/(seconds(r["timings"]["cold"])*1e12) for r in proxies)
                projection=model["projection_fraction"]*sum(pm.gemm_flops(rows,n,k) for n,k in pm.matrices(model))/(rate*1e12)
                projection=(1-fallback)*projection+fallback*model["projection_fraction"]*fp32
            new_gemm=count*((1-fallback)*dot/variant["gemm_gain"]+fallback*fp32+projection)
            new_convert=count*(1-fallback)*conversion
            stages=copy.deepcopy(old["stages"])
            stages["gemm_s"],stages["conversion_s"]=new_gemm,new_convert
            attention=attn.get((rows,rows,model["heads"],model["heads"],model["head_dim"],candidate["attention_backend"],candidate["layout"]))
            stages["attention_s"]=(count*seconds(attention["timing"])/variant["attention_gain"]
                if attention else old["stages"]["attention_s"])
            cast_name=("fp32_to_bf16" if attention else "fp16_to_bf16") if candidate["state_bytes"]==2 else (None if attention else "fp16_to_fp32")
            cast=output_conversion[rows,model["heads"],model["head_dim"]]
            stages["attention_output_conversion_s"]=count*seconds(cast["timings"][cast_name]) if cast_name else 0.
            matched_norm=(rows,model["hidden"]) in norms and (rows,) in prepare
            norm_rows=rows if matched_norm else min((key[0] for key in prepare),key=lambda m:abs(m-rows))
            norm=norm_bridges[rows,model["hidden"]]
            norm_label="fp32_state" if candidate["state_bytes"]==4 else "bf16_storage_roundtrip"
            norm_time=2*seconds(norm["timings"][norm_label])+seconds(prepare[norm_rows,]["timing"])*rows/norm_rows
            bw=hardware["hbm_gbs"]*scenario["hbm_eff"]*scenario["cast_eff"]*pm.GB
            remaining_traffic=rows*(6*model["hidden"]+3*model["ffn"])*candidate["state_bytes"]
            if candidate["state_bytes"]==2:
                remaining_traffic+=18*rows*model["heads"]*model["head_dim"]
            stages["normalization_s"]=count*norm_time
            stages["other_s"]=count*remaining_traffic/bw
            stages["integration_reserve_s"]=uncertainty["integration_reserve_s"]*rows/30801*count/400
            mem=memory_plan(old,model,hardware,scenario,rows,candidate["state_bytes"],candidate["qkv_lifetime"],
                4 if attention else 2,candidate["attention_backend"],candidate["layout"])
            transfer=(1-mem["resident_fraction"])*old["memory"]["main_weights_gib"]*pm.GIB*old["forward_count"]/(scenario["pcie_gbs"]*pm.GB)
            compute=sum(stages[k] for k in ["gemm_s","attention_s","attention_output_conversion_s","conversion_s","normalization_s","other_s","integration_reserve_s"])
            stages["uncovered_transfer_s"]=pm.uncovered_transfer(compute,transfer,scenario["overlap"])
            resident_delta=(mem["resident_fraction"]-scenario["resident_fraction"])*old["memory"]["main_weights_gib"]*pm.GIB
            stages["load_configure_s"]+=resident_delta/(scenario["pcie_gbs"]*pm.GB)
            total=sum(stages.values())
            output.append(dict(workload=old["workload"],scenario=old["scenario"],variant=old["backend"],candidate=candidate_name,
                total_s=total,stages=stages,memory=mem,phase2b_total_s=old["total_s"],delta_s=total-old["total_s"],
                conditional_cost_ratio=workload["comfy_total_s"]/total if old["workload"].startswith("practical-") else None,
                baseline_s=workload["comfy_total_s"],measured_model_speedup=None,quality="unverified",
                main_fp32_fraction_assumed=fallback,fp32_proxy_source=fp32_source,
                normalization_kind="corrected hidden-norm bridge measured at exact M; QKV prepare "+("measured at exact M" if matched_norm else "estimated by nearest measured M/row scaling"),
                attention_kind="matched measured leaf" if attention else "preserved Phase2B attention; no new-shape extrapolation",
                fixed_projection_kind="estimate: assumed work fraction; range-W16 rate extrapolated across N/K" if candidate["fixed_projection"]=="range_w16" else "assumed fraction of FP32 proxy",
                target_600_gap_s=total-600,target_2x_gap_s=total-workload["comfy_total_s"]/2 if workload["comfy_total_s"] else None))
    return dict(kind="estimated end-to-end budget calibrated by leaves; quality and fallback frequencies unmeasured",
        source_sha=config["source_sha"],results=output,old_results_preserved=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("scripts/volta/phase-2b.5-input.json"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2b.5-model.json"))
    args=parser.parse_args()
    config=json.loads(args.input.read_text())
    paths={key:Path(config[key]) for key in ["base_input","comparison"]}
    report=calculate(config,json.loads(paths["comparison"].read_text()),json.loads(paths["base_input"].read_text()))
    report["input_sha256"]={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
    report["configuration"]=config
    rows=report.pop("results")
    header=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False).rstrip()[:-1].rstrip()
    encoded=",\n".join("    "+json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False) for row in rows)
    args.output.write_text(header+",\n  \"results\": [\n"+encoded+"\n  ]\n}\n")


if __name__=="__main__":main()
