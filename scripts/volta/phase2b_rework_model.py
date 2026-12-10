#!/usr/bin/env python3
"""Capacity-constrained Pareto overlay; old inputs/results remain immutable."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import performance_model as pm
from phase2c1_model import median_vector
from report_io import write_rows


def positive(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
        raise ValueError("requires positive finite number")
    return value


def dominates(a,b):
    return a["peak_gib"]<=b["peak_gib"] and a["total_s"]<=b["total_s"] and (
        a["peak_gib"]<b["peak_gib"] or a["total_s"]<b["total_s"])


def fit(fixed,working,main,ring,capacity,margin,blocks):
    for resident in range(blocks,-1,-1):
        peak=fixed+working+resident*main/blocks+(ring if resident<blocks else 0)
        if peak+margin<=capacity+1e-12:return resident,peak
    need=fixed+working+min(main,ring)+margin
    raise ValueError(f"no legal plan before generation: need at least {need:.6f} GiB, available {capacity:.6f} GiB")


def calculate(config,gemm,attention,previous,base,comparison):
    if config["schema_version"]!=1 or config["gemm_future_gain"]!=1 or config["attention_future_gain"]!=1:
        raise ValueError("invalid schema or double-counted achieved gain")
    capacity=positive(config["capacity_gib"])
    external=positive(config["external_residency_gib"])
    if not config["chunks"] or any(type(c) is not int or c<=0 for c in config["chunks"]) or len(set(config["chunks"]))!=len(config["chunks"]):
        raise ValueError("invalid chunk candidates")
    data=pm.validate(base)
    model,hardware=data["model"],data["hardware"]
    blocks=model["blocks"]
    matrices=pm.matrices(model)
    before={(r["workload"],r["scenario"]):r for r in previous["results"] if r["variant"]=="initial"}
    original={(r["workload"],r["scenario"]):r for r in pm.calculate(base)["results"] if r["backend"]=="initial"}
    if len(before)!=15:raise ValueError("incomplete previous budget")
    projections={}
    for row in gemm["results"]:
        if row["input_dtype"]!="torch.float32":continue
        key=row["m"],row["n"],row["k"],row["chunk"]
        if key in projections:raise ValueError("duplicate GEMM measurement")
        projections[key]=row
    attn={row["length"]:row for row in attention["results"]}
    output=[]
    requirements={}
    for key,old in before.items():
        workload,scenario_name=key
        prior=original[key]
        rows=prior["shapes"][0]["q"]
        scenario=data["scenarios"][scenario_name]
        count=prior["forward_count"]*blocks
        main=prior["memory"]["main_weights_gib"]
        ring=2*max(n*k+4*n for n,k in matrices)/pm.GIB
        om=old["memory"]
        fixed=(om["dit_peak_gib"]-om["resident_fraction"]*main-om["phase_working_gib"]-ring-
               om["external_residency_gib"]-hardware["safety_gib"]+external)
        non_dit=max(scenario["text_peak_gib"],scenario["vae_peak_gib"])+external
        old_allocation_peak=max(om["dit_peak_gib"]-hardware["safety_gib"],
            max(scenario["text_peak_gib"],scenario["vae_peak_gib"])+om["external_residency_gib"])
        ar=attn[rows]
        if ar["passed"] is not True:raise ValueError("unqualified Attention A/B")
        for chunk in config["chunks"]:
            # Exact daily512 lengths are measured at the representative production chunk only.
            points=[projections.get((rows,n,k,chunk)) for n,k in matrices]
            if any(p is None for p in points):continue
            if any(p["qualified"] is not True or type(p["status"]) is not int or p["status"]!=0 or p["finite_all"] is not True or
                   p["output_dtype"]!="FP32" or not math.isfinite(p["error"]["relative_l2"]) or p["error"]["relative_l2"]>=.002 for p in points):
                raise ValueError("unqualified production GEMM cannot enter budget")
            cold=sum(positive(p["timings"]["production_cold"]["median_ms"])/1000 for p in points)
            bf16=[r for r in comparison["legacy_bf16"] if r["m"]==rows]
            fp32=sum(r["median_s"] for r in bf16) if len(bf16)==4 else sum(pm.gemm_flops(rows,n,k) for n,k in matrices)/(hardware["fp32_tflops"]*scenario["fp32_eff"]*1e12)
            fallback=config["fallback_sensitivity"][scenario_name]
            if isinstance(fallback,bool) or not math.isfinite(fallback) or not 0<=fallback<=1:raise ValueError("invalid fallback sensitivity")
            fixed_projection=model["projection_fraction"]*fp32
            for reuse in [False,True]:
                label="after" if reuse else "before"
                samples=[record[label] for record in ar["rounds"]]
                measurement=samples[0]
                active=(measurement["minimum_live_bytes"]-4*rows*model["heads"]*model["head_dim"])/pm.GIB
                a=model["heads"]*model["head_dim"]
                f=model["ffn"]
                qkv_projection=12*rows*a+points[0]["snapshot_bytes"]+points[0]["scratch_bytes"]
                # One expanded matrix at a time: FC1 output and SwiGLU have explicit stage lifetimes.
                fc1,fc2=points[2],points[3]
                mlp=max(8*rows*f+fc1["snapshot_bytes"]+fc1["scratch_bytes"],
                        12*rows*f,4*rows*f+fc2["snapshot_bytes"]+fc2["scratch_bytes"])
                out_projection=(points[1]["snapshot_bytes"]+points[1]["scratch_bytes"])/pm.GIB
                phases=dict(qkv_projection=qkv_projection/pm.GIB,qkv_prepare=active,attention=active,
                            out_projection=out_projection,mlp=mlp/pm.GIB)
                working=max(phases.values())
                vector=median_vector([value for row in samples for turn in row["timing"] for value in turn["samples"]])
                components={name:positive(vector[name])/1000 for name in
                    ["transform_ms","range_prepare_ms","attention_ms","finish_ms","total_ms"]}
                if not math.isclose(components["total_ms"],sum(components[k] for k in
                    ["transform_ms","range_prepare_ms","attention_ms","finish_ms"]),rel_tol=2e-5,abs_tol=1e-6):
                    raise ValueError("incomplete invocation timing vector")
                for margin in config["margins_gib"]:
                    positive(margin)
                    need_key=workload,scenario_name,margin
                    minimum=max(non_dit,fixed+working+min(main,ring))+margin
                    requirements[need_key]=min(requirements.get(need_key,minimum),minimum)
                    try:maximum,_=fit(fixed,working,main,ring,capacity,margin,blocks)
                    except ValueError:continue
                    residents={maximum,max(0,maximum-2),min(maximum,om["resident_blocks"]),0}
                    for resident in sorted(residents,reverse=True):
                        dit=fixed+working+resident*main/blocks+(ring if resident<blocks else 0)
                        peak=max(dit,non_dit)
                        if peak+margin>capacity:continue
                        stages=copy.deepcopy(old["stages"])
                        stages["gemm_s"]=count*((1-fallback)*cold+fallback*fp32+fixed_projection)
                        stages["conversion_s"]=0.
                        stages["attention_s"]=count*components["attention_ms"]
                        stages["attention_prepare_s"]=count*(components["transform_ms"]+components["range_prepare_ms"])
                        stages["attention_output_conversion_s"]=count*components["finish_ms"]
                        transfer=(1-resident/blocks)*main*pm.GIB*prior["forward_count"]/(scenario["pcie_gbs"]*pm.GB)
                        compute=sum(v for name,v in stages.items() if name in {
                            "gemm_s","attention_s","attention_prepare_s","attention_output_conversion_s","conversion_s","normalization_s","other_s","integration_reserve_s"})
                        stages["uncovered_transfer_s"]=pm.uncovered_transfer(compute,transfer,scenario["overlap"])
                        stages["load_configure_s"]+=(resident/blocks-om["resident_fraction"])*main*pm.GIB/(scenario["pcie_gbs"]*pm.GB)
                        total=sum(stages.values())
                        baseline=data["workloads"][workload]["comfy_total_s"]
                        output.append(dict(workload=workload,scenario=scenario_name,chunk=chunk,reuse_staged_q=reuse,
                            margin_gib=margin,resident_blocks=resident,peak_gib=peak,dit_peak_gib=dit,
                            remaining_gib=capacity-peak,total_s=total,total_excluding_load_s=total-stages["load_configure_s"],stages=stages,phase_working_gib=phases,
                            main_projection_cold_ms=1000*cold,gemm_future_gain=1,attention_future_gain=1,
                            extra_s_over_previous=total-old["total_s"],peak_reduction_gib=old_allocation_peak-peak,previous_peak_excluding_safety_gib=old_allocation_peak,
                            fallback_fraction_assumed=fallback,fallback_implemented=False,
                            target_600_gap_s=total-600,target_500_gap_s=total-500,
                            conditional_comfy_ratio=baseline/total if workload.startswith("practical-") else None,
                            integrated_allocator_measured=False,quality="admitted condition only; external activation rejects; no successful generation claim"))
    recommended=[]
    excluding_load=[]
    infeasible=[]
    for key in before:
        rows=[r for r in output if (r["workload"],r["scenario"])==key]
        for r in rows:
            peers=[p for p in rows if p["margin_gib"]==r["margin_gib"]]
            r["pareto"]=not any(dominates(p,r) for p in peers)
        for margin in config["margins_gib"]:
            legal=[r for r in rows if r["margin_gib"]==margin]
            if legal:
                recommended.append(copy.deepcopy(min(legal,key=lambda r:(r["total_s"],r["peak_gib"]))))
                excluding_load.append(copy.deepcopy(min(legal,key=lambda r:(r["total_excluding_load_s"],r["peak_gib"]))))
            else:infeasible.append(dict(workload=key[0],scenario=key[1],margin_gib=margin,
                required_gib=requirements.get((*key,margin)),available_gib=capacity,
                reason="no candidate fits all stages at this margin; no implicit TE/VAE eviction or quality/shape change"))
    return dict(kind="conditional component-calibrated projection; no full model allocator or quality proof",
        old_results_preserved=True,results=output,recommended_by_margin=recommended,recommended_excluding_load=excluding_load,infeasible=infeasible,configuration=config)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("scripts/volta/phase-2b-rework-input.json"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks/phase-2b-rework-model.json"))
    args=parser.parse_args()
    config=json.loads(args.input.read_text())
    names=["gemm","attention","previous","base","comparison"]
    paths={name:Path(config[name]) for name in names}
    data={name:json.loads(path.read_text()) for name,path in paths.items()}
    out=calculate(config,**data)
    out["input_sha256"]={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}
    write_rows(args.output,out,("results","recommended_by_margin","recommended_excluding_load","infeasible"))


if __name__=="__main__":main()
