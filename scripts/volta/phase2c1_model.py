#!/usr/bin/env python3
"""Replace prepare proxies with measured admitted raw component costs/lifetimes."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import performance_model as pm
import phase2b5_model as bridge


FIELDS=("transform_ms","range_prepare_ms","attention_ms","finish_ms","total_ms","wall_ms")


def number(value, positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (positive and value==0):
        raise ValueError("invalid finite nonnegative quantity")
    return value


def median_vector(rows):
    if not rows:raise ValueError("missing timing samples")
    rows=sorted(rows,key=lambda row:row["total_ms"])
    middle=len(rows)//2
    selected=rows[middle:middle+1] if len(rows)%2 else rows[middle-1:middle+1]
    return {key:sum(row[key] for row in selected)/len(selected) for key in FIELDS}


def duration(row):
    if (row.get("passed") is not True or row.get("finite_all") is not True or type(row.get("admission")) is not int or row["admission"]!=0 or
        row.get("heads")!=56 or row.get("kv_heads")!=56 or row.get("dim")!=128 or row.get("causal") is not False or
        row.get("full_k") is not True or row.get("family")!="h3" or row.get("rope_pairs")!=48):
        raise ValueError("requires qualified full H3 FP32 raw component")
    for field in ["heads","kv_heads","dim"]:
        if type(row[field]) is not int:raise ValueError("invalid integer shape")
    for head in row["head_errors"]:
        if number(head["max_abs"])>=.004 or number(head["relative_l2"])>=.004:raise ValueError("head oracle failed")
    if len(row["head_errors"])!=56 or number(row["lse_abs"])>=.005:raise ValueError("incomplete head/LSE oracle")
    if row["length"]<=0 or type(row["length"]) is not int:raise ValueError("invalid length")
    expected=list(range(row["length"])) if row["length"]<=1024 else sorted({0,row["length"]//4,row["length"]//2,3*row["length"]//4,row["length"]-1})
    if row["sampled_rows"]!=expected:raise ValueError("incomplete stratified/full query oracle")
    for key in ["workspace_bytes","raw_qkv_bytes","external_output_bytes","minimum_live_bytes"]:
        if type(row[key]) is not int or row[key]<=0:raise ValueError("invalid live-set bytes")
    if row["minimum_live_bytes"]!=row["workspace_bytes"]+row["raw_qkv_bytes"]+row["external_output_bytes"]:
        raise ValueError("inconsistent live set")
    elements=row["length"]*56*128
    if row["raw_qkv_bytes"]!=12*elements or row["external_output_bytes"]!=4*elements+4*row["length"]*56 or row["workspace_bytes"]<22*elements:
        raise ValueError("incomplete FP32 raw/staged/half/output lifetime")
    rounds=[]
    if len(row["timing"])<2:raise ValueError("requires repeated rounds")
    for run in row["timing"]:
        if run["warmup"]<1 or run["count"]<3 or run["count"]!=len(run["samples"]):raise ValueError("incomplete timing round")
        for sample in run["samples"]:
            for key in FIELDS:number(sample[key],True)
            if not math.isclose(sample["total_ms"],sum(sample[key] for key in FIELDS[:4]),rel_tol=2e-5,abs_tol=.001):
                raise ValueError("overlapping or incomplete component stages")
        rounds.append(median_vector(run["samples"]))
    return {key:value/1000 for key,value in median_vector(rounds).items()}


def memory(before, measurement, main_gib, blocks, capacity, non_dit_peak):
    result=copy.deepcopy(before)
    rows=measurement["length"]
    state_output=4*rows*56*128
    active=(measurement["minimum_live_bytes"]-state_output)/pm.GIB
    phases=result["phase_working_gib_by_phase"]
    phases["qkv_prepare"]=phases["attention"]=active
    working=max(phases.values())
    delta=working-result["phase_working_gib"]
    projected=result["dit_peak_gib"]+delta
    resident=min(result["resident_blocks"],math.floor(result["resident_blocks"]+(capacity-projected)/main_gib*blocks))
    if resident<0:raise ValueError("raw component lifetime cannot fit at zero resident blocks")
    dit=projected+(resident-result["resident_blocks"])/blocks*main_gib
    peak=max(dit,non_dit_peak)
    if peak>capacity:raise ValueError("raw component exceeds capacity")
    result.update(kind="measured isolated component live set + estimated unchanged model residency; no integrated allocator proof",
        phase_working_gib=working,resident_blocks=resident,resident_fraction=resident/blocks,dit_peak_gib=dit,peak_gib=peak,
        attention_component_scratch_gib=measurement["workspace_bytes"]/pm.GIB,
        attention_output_temp_gib=state_output/pm.GIB,raw_component_minimum_live_gib=measurement["minimum_live_bytes"]/pm.GIB,
        transformed_qkv_fp32_gib=12*rows*56*128/pm.GIB,capacity_gib=capacity,
        fallback_fit="no fallback is implemented; unsafe values fail asynchronously")
    result.pop("extra_attention_layout_gib",None)
    return result


def calculate(config, report, previous, comparison, base):
    if type(config.get("schema_version")) is not int or config["schema_version"]!=1:raise ValueError("invalid schema")
    if type(config.get("attention_future_gain")) is not int or config["attention_future_gain"]!=1:
        raise ValueError("achieved Attention gains cannot be counted again")
    capacity=number(config["usable_vram_gib"],True)
    if report.get("status")!="passed":raise ValueError("measurement gate did not pass")
    measured={}
    for row in report["raw"]:
        if row["length"] in measured:raise ValueError("duplicate raw length")
        measured[row["length"]]=(row,duration(row))
    before=[row for row in previous["results"] if row["candidate"]=="production_full128"]
    if len(before)!=30:raise ValueError("incomplete prior standard FP32/W8A16/full-QKV model")
    data=pm.validate(base)
    model=data["model"]
    base_rows={(r["workload"],r["scenario"],r["backend"]):r for r in pm.calculate(base)["results"]}
    norms=bridge.checked_index(comparison["output_conversion"]["norm_bridge"],["m","k"])
    results=[]
    for old in before:
        key=old["workload"],old["scenario"],old["variant"]
        base_row=base_rows[key]
        rows=base_row["shapes"][0]["q"]
        if rows not in measured:raise ValueError("missing exact workload shape")
        measured_row,timing=measured[rows]
        result=copy.deepcopy(old)
        count=base_row["forward_count"]*model["blocks"]
        stages=result["stages"]
        stages["attention_s"]=count*timing["attention_ms"]
        stages["attention_prepare_s"]=count*(timing["transform_ms"]+timing["range_prepare_ms"])
        stages["attention_output_conversion_s"]=count*timing["finish_ms"]
        stages["normalization_s"]=2*count*bridge.seconds(norms[rows,model["hidden"]]["timings"]["fp32_state"])
        scenario=data["scenarios"][old["scenario"]]
        non_dit=max(scenario["text_peak_gib"],scenario["vae_peak_gib"])+old["memory"]["external_residency_gib"]
        mem=memory(old["memory"],measured_row,base_row["memory"]["main_weights_gib"],model["blocks"],capacity,non_dit)
        transfer=(1-mem["resident_fraction"])*base_row["memory"]["main_weights_gib"]*pm.GIB*base_row["forward_count"]/(scenario["pcie_gbs"]*pm.GB)
        compute=sum(value for key,value in stages.items() if key in {
            "gemm_s","attention_s","attention_prepare_s","attention_output_conversion_s","conversion_s","normalization_s","other_s","integration_reserve_s"})
        stages["uncovered_transfer_s"]=pm.uncovered_transfer(compute,transfer,scenario["overlap"])
        resident_delta=mem["resident_fraction"]-old["memory"]["resident_fraction"]
        stages["load_configure_s"]+=resident_delta*base_row["memory"]["main_weights_gib"]*pm.GIB/(scenario["pcie_gbs"]*pm.GB)
        total=sum(stages.values())
        workload=data["workloads"][old["workload"]]
        result.update(candidate="production_raw_component",memory=mem,total_s=total,phase2c_total_s=old["total_s"],
            comparison_baseline_s=old["total_s"],comparison_baseline_kind="published Phase2C budget; prepare lifetime and Attention rejection assumptions updated",
            delta_s=total-old["total_s"],target_600_gap_s=total-600,target_500_gap_s=total-500,
            target_2x_gap_s=total-workload["comfy_total_s"]/2 if workload["comfy_total_s"] else None,
            target_3x_gap_s=total-workload["comfy_total_s"]/3 if workload["comfy_total_s"] else None,
            conditional_cost_ratio=workload["comfy_total_s"]/total if old["workload"].startswith("practical-") else None,
            attention_kind="matched raw Norm/RoPE/range/pack/FP32 output and LSE; median of complete invocation timing vectors",
            normalization_kind="two measured hidden-state norms; retired old QKV prepare proxy exactly once",
            remaining_prepare=None,attention_fp32_fraction_assumed=None,attention_fp32_proxy_s=None,
            attention_native_leaf_s=timing["attention_ms"],attention_component_s=timing["total_ms"],
            admission="conditional on accepted synthetic activation; failure rate unmeasured; no success/fallback fabricated",
            fp32_attention_kind="retired unsupported Attention fallback timing from primary budget; GEMM assumptions unchanged",
            measured_model_speedup=None,quality="unverified; Ref2VA/synthetic versus Eros baseline")
        results.append(result)
    return dict(kind="conditional isolated admitted-component cost budget, not model inference or successful-generation latency",
        results=results,attention_future_gain=1,old_results_preserved=True,configuration=config)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("scripts/volta/phase-2c.1-input.json"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2c.1-model.json"))
    args=parser.parse_args()
    config=json.loads(args.input.read_text())
    paths={key:Path(config[key]) for key in ["measurements","previous_model","comparison","base_input"]}
    loaded={key:json.loads(path.read_text()) for key,path in paths.items()}
    result=calculate(config,loaded["measurements"],loaded["previous_model"],loaded["comparison"],loaded["base_input"])
    result["input_sha256"]={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":main()
