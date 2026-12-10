#!/usr/bin/env python3
"""Real Component outputs versus independent FP64 raw and native-prepared operands."""
import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

from candidates import bind, pointer, stream, P, I, Z
from common import environment, save
from compare_gemm import metrics
from compare_phase2c import finite_all

POLICIES = dict(normal=0, strict=1, diagnostic=2)
STAGES = ("total_ms", "transform_ms", "range_prepare_ms", "attention_ms", "finish_ms")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def library(path):
    return bind(path, [("component_create_numeric_f32", [I]*3+[P]*7+[I,P], P),
        ("component_prepared_head", [I]*5+[P,Z]+[P]*8, I),
        ("component_error", [], C.c_char_p), ("component_bytes", [P], Z),
        ("component_destroy", [P], None), ("component_run", [P,P,Z]+[P]*5, I)])


def checked(lib, code):
    if code:
        raise RuntimeError(lib.component_error().decode())


def timed(execute, events, repeats):
    execute()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        events[0].record()
        execute()
        events[-1].synchronize()
        samples.append(dict(zip(STAGES, [events[0].elapsed_time(events[-1])] +
            [a.elapsed_time(b) for a,b in zip(events, events[1:])])) )
    return dict(samples=samples, stages_ms={k:statistics.median(s[k] for s in samples) for k in STAGES})


def criterion(actual, reference, lse, log_ref, peak, prepared=False):
    error = metrics(actual, reference)
    delta = (actual.double()-reference).abs()
    row_relative = (actual.double()-reference).norm(dim=-1)/reference.norm(dim=-1).clamp_min(1e-300)
    row_absolute = delta.amax(-1)
    row_pass = (row_relative <= .004) | (row_absolute <= 1e-6)
    near_zero = reference.abs() < .001
    lse_error = (lse.double()-log_ref).abs()
    lse_bar = (.0001 + 2**-20*log_ref.abs()) if prepared else (.005+.002*log_ref.abs())
    passed = error["finite"] and bool(row_pass.all()) and (
        error["relative_l2"] <= .004 or error["max_abs"] <= 1e-6) and (
        error["max_abs"] <= (.002 if prepared else .004)*max(1.,peak)) and bool((lse_error <= lse_bar).all())
    return dict(**error, passed=passed, row_relative_l2=row_relative.tolist(), row_max_abs=row_absolute.tolist(),
        failing_rows=(~row_pass).nonzero().flatten().tolist(), lse_max_abs=float(lse_error.max()),
        lse_row_abs=lse_error.tolist(), lse_passed=bool((lse_error <= lse_bar).all()),
        near_zero_1e_minus3_count=int(near_zero.sum()),
        near_zero_1e_minus3_max_abs=float(delta[near_zero].max()) if bool(near_zero.any()) else None)


def rows_for_head(q, k, v, head, segments, legacy):
    if legacy:
        return list(range(q.shape[0])), {"legacy":list(range(q.shape[0]))}
    rows = q.shape[0]
    groups = {}
    for a,b,kind in segments:
        if b>a:
            groups.setdefault(kind,[]).extend((a,(a+b-1)//2,b-1))
    groups["uniform"] = torch.linspace(0,rows-1,17).long().tolist()
    groups["q_peak"] = q[:,head].abs().amax(-1).topk(4).indices.tolist()
    groups["q_dynamic_range"] = []
    for start in range(0,rows,4096):
        part = q[start:start+4096,head].abs()
        minimum = torch.where(part>0,part,torch.inf).amin(-1)
        ratio = minimum/part.amax(-1).clamp_min(1e-30)
        groups["q_dynamic_range"].extend((ratio.topk(min(1,len(ratio)),largest=False).indices+start).tolist())
    groups["kv_peak_rows"] = sorted(set(k[:,head].abs().amax(-1).topk(2).indices.tolist()+
        v[:,head].abs().amax(-1).topk(2).indices.tolist()))
    if head==0:
        groups["original17"] = list(range(17))
    return sorted({i for values in groups.values() for i in values}), groups


def reference(q, k, v, rows):
    score = q[rows].double() @ k.double().T * float(torch.tensor(1/math.sqrt(128),dtype=torch.float32))
    return score.softmax(-1) @ v.double(), score.logsumexp(-1)


def compare_heads(lib, q, k, v, out, lse, scratch, policy, segments, legacy):
    queries,heads,_ = q.shape
    keys = k.shape[0]
    pq,pk,pv = [torch.empty(n,128,device="cuda",dtype=torch.float16) for n in (queries,keys,keys)]
    qe,ke,ve = [torch.empty(n,device="cuda",dtype=torch.int32) for n in (queries,keys,1)]
    scaled = torch.zeros(2,device="cuda",dtype=torch.int32)
    results = []
    for head in range(heads):
        rows,groups = rows_for_head(q,k,v,head,segments,legacy)
        raw,raw_log = reference(q[:,head],k[:,head],v[:,head],rows)
        checked(lib,lib.component_prepared_head(queries,keys,heads,policy,head,pointer(scratch),scratch.numel(),
            *map(pointer,(pq,pk,pv,qe,ke,ve,scaled)),stream()))
        prepared_q = torch.ldexp(pq.double(),qe[:,None])
        prepared_k = torch.ldexp(pk.double(),ke[:,None])
        prepared_v = torch.ldexp(pv.double(),ve[0])
        prepared,prepared_log = reference(prepared_q,prepared_k,prepared_v,rows)
        peak = float(v[:,head].abs().max())
        native = out[rows,head]
        raw_metric = criterion(native,raw,lse[head,rows],raw_log,peak)
        prepared_metric = criterion(native,prepared,lse[head,rows],prepared_log,peak,True)
        results.append(dict(head=head,rows=rows,groups=groups,raw=raw_metric,prepared=prepared_metric,
            fast_head=not bool(scaled.any()),
            input_conversion=metrics(prepared,raw),v_peak=peak,
            q_exponent=[int(qe.min()),int(qe.max())],k_exponent=[int(ke.min()),int(ke.max())],v_exponent=int(ve[0]),
            q_conversion=metrics(prepared_q,q[:,head]),k_conversion=metrics(prepared_k,k[:,head]),
            v_conversion=metrics(prepared_v,v[:,head])))
    return dict(heads=results,passed=all(h["raw"]["passed"] and h["prepared"]["passed"] for h in results),
        fast_heads=[h["head"] for h in results if h["fast_head"]],
        semantic_heads=[h["head"] for h in results if not h["fast_head"]],
        native_leaf=("full Q64/K128" if all(h["fast_head"] for h in results) else
                     "semantic Q64/K64" if not any(h["fast_head"] for h in results) else "mixed Q64/K128 + Q64/K64"),
        raw_max_relative_l2=max(h["raw"]["relative_l2"] for h in results),
        raw_max_row_relative_l2=max(max(h["raw"]["row_relative_l2"]) for h in results),
        raw_max_abs=max(h["raw"]["max_abs"] for h in results),
        prepared_max_relative_l2=max(h["prepared"]["relative_l2"] for h in results))


def run_sample(lib, q, k, v, segments, legacy, repeats):
    queries,heads,_=q.shape
    keys=k.shape[0]
    packed=torch.empty(keys,3*heads*128,device="cuda")
    packed[:queries,:heads*128].copy_(q.reshape(queries,-1))
    packed[:,heads*128:2*heads*128].copy_(k.reshape(keys,-1))
    packed[:,2*heads*128:].copy_(v.reshape(keys,-1))
    out=torch.empty(queries,heads,128,device="cuda")
    lse=torch.empty(heads,queries,device="cuda")
    status=torch.empty(1,device="cuda",dtype=torch.int32)
    warnings=torch.empty_like(status)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for event in events:
        event.record()
    results={}
    previous=None
    for name,policy in POLICIES.items():
        handle=lib.component_create_numeric_f32(queries,keys,heads,
            *map(pointer,(packed,packed[:,heads*128:],packed[:,2*heads*128:],out,lse,status,warnings)),policy,stream())
        if not handle:
            raise RuntimeError(lib.component_error().decode())
        try:
            size=lib.component_bytes(handle)
            scratch=torch.empty(size,device="cuda",dtype=torch.uint8)
            def execute():
                checked(lib,lib.component_run(handle,pointer(scratch),size,stream(),
                    *[C.c_void_p(event.cuda_event) for event in events[1:]]))
            execute()
            code,warning=int(status.item()),int(warnings.item())
            result=dict(admission=code,warnings=warning,workspace_bytes=size,
                output_poisoned=bool(out.isnan().all()),lse_poisoned=bool(lse.isnan().all()),
                finite_all=finite_all(out) and finite_all(lse))
            if code==0 and result["finite_all"]:
                if name=="normal":
                    result.update(compare_heads(lib,q,k,v,out,lse,scratch,policy,segments,legacy))
                    previous=(out.clone(),lse.clone())
                else:
                    result["bit_exact_normal"] = previous is not None and bool(torch.equal(out.view(torch.int32),previous[0].view(torch.int32)) and torch.equal(lse.view(torch.int32),previous[1].view(torch.int32)))
                    result["passed"]=result["bit_exact_normal"]
            else:
                result["passed"]=name=="strict" and code in (64,80) and result["output_poisoned"] and result["lse_poisoned"]
            result["timing"]=[]
            for _ in range(2):
                result["timing"].append(timed(execute,events,repeats))
                if int(status.item())!=code or int(warnings.item())!=warning:
                    raise RuntimeError("repeated invocation changed admission/warnings")
                if code and not bool(out.isnan().all() and lse.isnan().all()):
                    raise RuntimeError("repeated failed invocation did not poison output/LSE")
                if code==0 and not (finite_all(out) and finite_all(lse)):
                    raise RuntimeError("repeated admitted invocation became nonfinite")
            result["stages_ms"]={stage:statistics.median(t["stages_ms"][stage] for t in result["timing"]) for stage in STAGES}
            results[name]=result
        finally:
            torch.cuda.synchronize()
            lib.component_destroy(handle)
    results["normal"]["passed"] &= results["normal"]["finite_all"] and results["normal"]["warnings"]==0
    results["diagnostic"]["warning_matches_strict"]=results["diagnostic"]["warnings"]==results["strict"]["admission"]
    results["diagnostic"]["passed"] &= results["diagnostic"]["warning_matches_strict"]
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-numeric"))
    parser.add_argument("--legacy",type=Path,default=Path("build-volta-rework/activation"))
    parser.add_argument("--full",type=Path,default=Path("build-volta-numeric/activation"))
    parser.add_argument("--scope",choices=("legacy","full","both"),default="both")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    lib=library(args.build/"libcomponent.so")
    before=json.loads(Path("docs/volta/benchmarks/phase-2b-rework-activation.json").read_text())
    expected={r["sample"]:r for r in before["results"]}
    report=dict(environment=environment(),binary_sha256=digest(args.build/"libcomponent.so"),
        criterion="unchanged Volta component raw/prepared FP64 row/head/absolute/LSE bars; fixed before execution",
        scope="public Eros/ComfyUI FP32 post Norm/RoPE; no repeated transforms; not tela trajectory or generation-quality proof",
        legacy=[],full=[])
    if args.scope in ("legacy","both"):
        for path in sorted(args.legacy.glob("step*-block*.pt")):
            sha=digest(path)
            if sha!=expected[path.name]["sha256"]:
                raise RuntimeError("legacy capture hash mismatch")
            sample=torch.load(path,weights_only=True,map_location="cuda")
            result=run_sample(lib,*(sample[key] for key in ("q","k","v")),[],True,args.repeats)
            result["strict"]["exact_legacy_admission"]=result["strict"]["admission"]==expected[path.name]["admission"]
            result["strict"]["passed"] &= result["strict"]["exact_legacy_admission"]
            report["legacy"].append(dict(sample=path.name,sha256=sha,policies=result))
            save(args.output,report)
            print("legacy",path.name,{n:r["admission"] for n,r in result.items()},flush=True)
            torch.cuda.empty_cache()
        if len(report["legacy"])!=9:
            raise RuntimeError("requires all nine legacy captures")
    if args.scope in ("full","both"):
        statistics_path=args.full/"statistics.jsonl"
        report["capture_manifest_sha256"]=digest(statistics_path)
        captures=[json.loads(line) for line in statistics_path.read_text().splitlines()]
        actual=[(r["step"],r["block"]) for r in captures if r["boundary"]=="post_norm_rope"]
        if len(actual)!=9 or set(actual)!={(s,b) for s in (0,3,7) for b in (0,24,49)}:
            raise RuntimeError("requires exact step0/3/7 by block0/24/49 full capture set")
        for capture in captures:
            if capture["boundary"]!="post_norm_rope":
                continue
            tensors=[]
            for key in ("q","k","v"):
                record=capture["tensors"][key]
                path=args.full/record["file"]
                if digest(path)!=record["sha256"]:
                    raise RuntimeError("full capture hash mismatch")
                tensors.append(torch.load(path,weights_only=True,map_location="cuda"))
            result=run_sample(lib,*tensors,capture["segments"],False,args.repeats)
            report["full"].append(dict(step=capture["step"],block=capture["block"],source=capture,policies=result))
            save(args.output,report)
            print("full",capture["step"],capture["block"],{n:r["admission"] for n,r in result.items()},
                result["normal"].get("raw_max_relative_l2"),result["normal"].get("raw_max_row_relative_l2"),flush=True)
            del tensors
            torch.cuda.empty_cache()
        if len(report["full"])!=9:
            raise RuntimeError("requires all nine full captures")
    report["passed"]=all(r["policies"][p]["passed"] for r in report["legacy"]+report["full"] for p in POLICIES)
    save(args.output,report)
    if not report["passed"]:
        raise RuntimeError("native output or unchanged oracle failed; inspect saved per-head/per-row errors")


if __name__=="__main__":
    with torch.inference_mode():
        main()
