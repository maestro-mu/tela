#!/usr/bin/env python3
"""Publish bounded manifests; raw logs/tensors stay in the isolated build directory."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from report_io import write_rows


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def timing(rows):
    if isinstance(rows,dict):rows=[rows]
    return dict(median_ms=statistics.median(row["event_ms"]["median"] for row in rows),
        min_ms=min(row["event_ms"]["min"] for row in rows),max_ms=max(row["event_ms"]["max"] for row in rows),
        repeats=sum(row["event_ms"]["count"] for row in rows),
        round_medians_ms=[row["event_ms"]["median"] for row in rows],
        wall_median_ms=statistics.median(row["wall_ms"]["median"] for row in rows),
        peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in rows),
        peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in rows))


def gemm_report(raw):
    out=copy.deepcopy(raw)
    for row in out.get("results",[])+out.get("w16",[]):
        row["timings"]={name:timing(value) for name,value in row["timings"].items()}
        row["weight_prepare"]=timing(row["weight_prepare"])
        if "ft" in row:row["ft"]["pack_timing"]=timing(row["ft"]["pack_timing"])
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("build-volta-rework/results"))
    parser.add_argument("--output",type=Path,default=Path("docs/volta/benchmarks"))
    parser.add_argument("--implementation-commit",help="reviewed implementation; measured files remain identified by hashes")
    args=parser.parse_args()
    manifest=dict(git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        measurement_scope="dirty implementation identified by source hashes; no inference integration",
        raw_files={},source_sha256={},reports={})
    if args.implementation_commit:manifest["implementation_commit"]=args.implementation_commit
    for name in ["gemm","attention","scaling","activation","oracles","memory","transfer","startup","bitexact"]:
        path=args.results/(name+".json")
        raw=json.loads(path.read_text())
        report=gemm_report(raw) if name in {"gemm","scaling"} else raw
        if name=="scaling":
            report["metadata_correction"]="W16 fixture uses synthetic BF16 weights; raw numeric measurements are unchanged"
            for row in report["w16"]:row["source_scope"]="synthetic BF16 weight"
        if name=="activation":
            for row in report["results"]:row["timing"]=timing(row["timing"])
        report["raw_sha256"]=digest(path)
        destination=args.output/("phase-2b-rework-"+name+".json")
        arrays={"gemm":("results",),"attention":("results",),"scaling":("probes","w16"),
            "activation":("statistics","results"),"oracles":("matrices","natural"),
            "memory":("runs",),"startup":("results",),"bitexact":("results",)}
        write_rows(destination,report,arrays.get(name,()))
        manifest["reports"][name]=digest(destination)
    for path in sorted(args.results.iterdir()):
        if path.is_file():manifest["raw_files"][path.name]=dict(bytes=path.stat().st_size,sha256=digest(path))
    paths=[Path("native/CMakeLists.txt"),Path("native/src/core/check.h"),Path("native/src/kernels/linear/compat.cu"),
        Path("native/src/kernels/linear/compat.h"),Path("native/src/kernels/attn/compat.h"),
        Path("scripts/racecheck.sh"),Path("native/tests/volta/a16.cpp"),Path("native/tests/volta/component.cpp")]
    for folder in ["native/src/kernels/linear/compat","native/src/kernels/attn/compat","scripts/volta/benchmarks"]:
        paths.extend(p for p in Path(folder).glob("*") if p.is_file())
    paths.extend(Path("scripts/volta").glob("*rework*.*"))
    paths.extend([Path("scripts/volta/report_io.py"),Path("scripts/volta/mutation_a16.py"),
        Path("scripts/volta/benchmarks/comfy_metrics/__init__.py")])
    for path in paths:manifest["source_sha256"][str(path)]=digest(path)
    manifest["binaries"]={str(path):digest(path) for path in Path("build-volta-rework").glob("*") if path.is_file() and
        (path.name.startswith("test_volta_") or path.suffix in {".so",".a"})}
    (args.output/"phase-2b-rework-manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":main()
