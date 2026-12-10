#!/usr/bin/env python3
"""Recalibrate Dense budgets from C0 measurements, without a production claim."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics

import performance_model as pm
import phase2b5_model as previous


def duration(row):
    if row.get("backend") not in {"wmma_fp32","cat_fp32_lse","cat_fp32_lse_prepare","production_full128"}:
        raise ValueError("not a native FP32 accumulator output backend")
    if (row.get("passed") is not True or row.get("lse_passed") is not True or row.get("output_dtype")!="torch.float32"
        or row.get("native_fp32_output") is not True or row.get("finite_all") is not True):
        raise ValueError("requires numerically qualified native FP32/LSE result")
    if row.get("output_layout")!="BLHD":raise ValueError("requires physical BLHD output")
    timings=row.get("timing",[])
    if not timings:raise ValueError("missing timing")
    values=[]
    for run in timings:
        stats=run["event_ms"]
        for key in ["min","median","max"]:
            value=stats[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError("invalid duration")
        if not stats["min"]<=stats["median"]<=stats["max"] or stats["count"]<3 or run["warmup"]<1:
            raise ValueError("invalid timing sample")
        values.append(stats["median"]/1000)
    if len(values)<2:raise ValueError("requires alternating repeated rounds")
    return statistics.median(values)


def index(report,backend,layout):
    if report.get("status")!="passed":raise ValueError("comparison did not complete")
    found={}
    for case in report["results"]:
        if (case["q"]!=case["k"] or case["heads"]!=56 or case["kv_heads"]!=56 or
            case["dim"]!=128 or case["causal"] or not case["full_k"]):
            raise ValueError("Attention scope mismatch")
        for row in case["results"]:
            if row["backend"]==backend and row["input_layout"]==layout:
                key=case["q"]
                if key in found:raise ValueError("duplicate measurement")
                found[key]=duration(row)
    return found


def memory(old,base_row,base,extra_bytes,non_dit_peak,capacity,external):
    result=copy.deepcopy(old)
    phases=result["phase_working_gib_by_phase"]
    phases["attention"]+=extra_bytes/pm.GIB
    working=max(phases.values())
    extra=working-result["phase_working_gib"]
    result["phase_working_gib"]=working
    main=base_row["memory"]["main_weights_gib"]
    old_blocks=result["resident_blocks"]
    dit=result["dit_peak_gib"]+extra+external
    capacity=min(capacity,base["hardware"]["vram_gib"]["value"])
    blocks=min(old_blocks,math.floor(old_blocks+(capacity-dit)/main*50))
    if blocks<0:raise ValueError("does not fit")
    result["resident_blocks"]=blocks
    result["resident_fraction"]=blocks/50
    result["dit_peak_gib"]=dit+(blocks-old_blocks)/50*main
    result["peak_gib"]=max(result["dit_peak_gib"],non_dit_peak+external)
    if result["peak_gib"]>capacity:raise ValueError("candidate phase exceeds capacity")
    result["extra_attention_layout_gib"]=extra_bytes/pm.GIB
    result["external_residency_gib"]=external
    result["capacity_gib"]=capacity
    result["fallback_fit"]="unproven: full FP32 fallback scratch/residency not integrated"
    result["kind"]="estimate; C0 buffers only; no integrated allocator proof"
    return result


def calculate(config,report,old_config,comparison,base):
    if type(config.get("schema_version")) is not int or config["schema_version"]!=1:raise ValueError("invalid schema")
    if type(config["attention_future_gain"]) is not int or config["attention_future_gain"]!=1:
        raise ValueError("do not double count achieved Attention improvement")
    for field in ["usable_vram_gib","external_residency_gib","fp32_attention_reference_rows","fp32_attention_reference_s"]:
        value=config[field]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (field!="external_residency_gib" and value==0):
            raise ValueError("invalid capacity/FP32 proxy")
    for value in config["attention_fp32_fraction"].values():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError("invalid Attention fallback frequency")
    cfg=copy.deepcopy(old_config)
    cfg["variants"]["optimized"]["attention_gain"]=1
    cfg["candidates"]={"w8a16_fp32_state":cfg["candidates"]["w8a16_fp32_state"]}
    old=previous.calculate(cfg,comparison,base)
    base_rows={(r["workload"],r["scenario"],r["backend"]):r for r in pm.calculate(base)["results"]}
    sources={name:index(report,candidate["backend"],candidate["layout"]) for name,candidate in config["candidates"].items()}
    model=pm.validate(base)
    results=[]
    for before in old["results"]:
        workload=model["workloads"][before["workload"]]
        rows=base_rows[before["workload"],before["scenario"],before["variant"]]["shapes"][0]["q"]
        count=sum(f["count"] for f in workload["forwards"])*model["model"]["blocks"]
        for name,candidate in config["candidates"].items():
            if rows not in sources[name]:raise ValueError("missing matched workload shape")
            result=copy.deepcopy(before)
            result["candidate"]=name
            fallback=config["attention_fp32_fraction"][before["scenario"]]
            fp32_time=config["fp32_attention_reference_s"]*(rows/config["fp32_attention_reference_rows"])**2
            result["stages"]["attention_s"]=count*((1-fallback)*sources[name][rows]+fallback*fp32_time)
            result["stages"]["attention_output_conversion_s"]=0
            extra=6*rows*56*128 if candidate["extra_half_copy"] else 0
            base_row=base_rows[before["workload"],before["scenario"],before["variant"]]
            scenario=model["scenarios"][before["scenario"]]
            result["memory"]=memory(before["memory"],base_row,base,extra,max(scenario["text_peak_gib"],scenario["vae_peak_gib"]),
                config["usable_vram_gib"],config["external_residency_gib"])
            transfer=(1-result["memory"]["resident_fraction"])*base_row["memory"]["main_weights_gib"]*pm.GIB*base_row["forward_count"]/(scenario["pcie_gbs"]*pm.GB)
            compute=sum(value for key,value in result["stages"].items() if key in {
                "gemm_s","attention_s","attention_output_conversion_s","conversion_s","normalization_s","other_s","integration_reserve_s"})
            result["stages"]["uncovered_transfer_s"]=pm.uncovered_transfer(compute,transfer,scenario["overlap"])
            resident_delta=result["memory"]["resident_fraction"]-before["memory"]["resident_fraction"]
            result["stages"]["load_configure_s"]+=resident_delta*base_row["memory"]["main_weights_gib"]*pm.GIB/(scenario["pcie_gbs"]*pm.GB)
            total=sum(result["stages"].values())
            result.update(total_s=total,delta_s=total-before["total_s"],attention_kind="matched C0 native FP32 output + LSE; median of round medians",
                comparison_baseline_s=before["total_s"],comparison_baseline_kind="recomputed Phase2B.5 with Attention gain1; not its published optimized total",
                target_600_gap_s=total-600,target_500_gap_s=total-500,
                target_2x_gap_s=total-workload["comfy_total_s"]/2 if workload["comfy_total_s"] else None,
                target_3x_gap_s=total-workload["comfy_total_s"]/3 if workload["comfy_total_s"] else None,
                conditional_cost_ratio=workload["comfy_total_s"]/total if before["workload"].startswith("practical-") else None,
                production_leaf_measured=candidate["backend"]=="production_full128",measured_model_speedup=None,
                attention_precision="half QK/PV operands; FP32 max/sum/output state and output; half P rounding",
                remaining_prepare="Phase2B.5 norm/prepare proxy retained; no production RoPE/range admission implementation",
                phase2b5_attention_gain_retired=1.3)
            result.update(attention_fp32_fraction_assumed=fallback,attention_fp32_proxy_s=fp32_time,
                fp32_attention_kind=config["fp32_attention_provenance"],attention_native_leaf_s=sources[name][rows])
            results.append(result)
    return dict(kind="measured isolated full D128 leaf cost budget; not E2E timing or complete semantic adapter",results=results,
        attention_future_gain=1,old_results_preserved=True,quality="unverified; Ref2VA/synthetic versus Eros baseline")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("scripts/volta/phase-2c-input.json"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2c-model.json"))
    args=parser.parse_args()
    cfg=json.loads(args.input.read_text())
    paths={key:Path(cfg[key]) for key in ["measurements","previous_input","comparison","base_input"]}
    data={key:json.loads(path.read_text()) for key,path in paths.items()}
    report=calculate(cfg,data["measurements"],data["previous_input"],data["comparison"],data["base_input"])
    report["configuration"]=cfg
    report["input_sha256"]={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
