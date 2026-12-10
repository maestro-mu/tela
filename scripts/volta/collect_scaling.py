#!/usr/bin/env python3
"""Publish bounded Phase2C.3 evidence without tensors, binaries or raw logs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

from collect_numeric import compact_head
from report_io import write_rows


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def nine(report):
    rows = report["results"]
    if len(rows) != 9 or {(r["step"], r["block"]) for r in rows} != {(s, b) for s in (0, 3, 7) for b in (0, 24, 49)}:
        raise ValueError("incomplete or duplicate real nine-capture result set")


def compact(report):
    report = copy.deepcopy(report)
    for capture in report["results"]:
        for row in capture["variants"].values():
            if "oracle" in row:
                row["oracle"]["heads"] = [compact_head(h) for h in row["oracle"]["heads"]]
    report["row_scope"] = "full selected-row details remain in raw build JSON; published per-head distribution and worst8 rows"
    return report


def complete_heads(rows):
    if len(rows) != 56 or {row["head"] for row in rows} != set(range(56)):
        raise ValueError("requires 56 unique head results")


def complete_qk(report):
    if (report.get("exact_partial_tile_cases") != 40 or len(report["results"]) != 3 or
            {(r["step"], r["block"]) for r in report["results"]} != {(s, 49) for s in (0, 3, 7)}):
        raise ValueError("requires complete QK probe exact cases and three Block49 captures")
    for row in report["results"]:
        complete_heads(row["heads"])


def complete_paired(report):
    if len(report["results"]) != 2 or {r["length"] for r in report["results"]} != {30801, 75626}:
        raise ValueError("incomplete shared-address fast regression pair")
    for case in report["results"]:
        if (not case["same_input_output_lse_scratch"] or set(case["results"]) != {"old", "new"} or
                any(row["bit_exact"] is not True or len(row["timing"]) < 4 for row in case["results"].values())):
            raise ValueError("unqualified shared-address fast regression result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("build-volta-scaling/results"))
    parser.add_argument("--trajectory", type=Path, default=Path("build-volta-scaling/trajectory/statistics.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks"))
    args = parser.parse_args()
    files = dict(a1="a1.json", attention="final.json", precision="precision.json", peers="peers.json",
        **{"raw-tier": "raw-tier.json", "paired-component": "paired-component.json", "tier-bits": "tier-bits.json"},
        qk="qk.json", performance="performance.json", safety="safety.json", legacy="legacy.json")
    data = {name: json.loads((args.results / file).read_text()) for name, file in files.items()}
    for name in ("a1", "attention", "precision", "peers", "raw-tier"):
        nine(data[name])
    for name in ("precision", "peers", "raw-tier"):
        for row in data[name]["results"]:
            complete_heads(row["heads"])
    complete_qk(data["qk"])
    paired = data["paired-component"]
    complete_paired(paired)
    if data["safety"]["status"] != "passed" or data["performance"].get("passed") is not True or data["legacy"].get("passed") is not True:
        raise ValueError("safety/synthetic/legacy gate is incomplete or failed")
    binary = data["attention"]["binary_sha256"]["heads"]
    if binary != paired["binary_sha256"]["new"] or binary != data["performance"]["binary_sha256"]:
        raise ValueError("fast regression and synthetic timing must measure the final native binary")
    for path, expected in data["safety"]["source_sha256"].items():
        if path.startswith("native/") and digest(path) != expected:
            raise ValueError(f"safety evidence does not match current native source: {path}")
    for row in data["attention"]["results"]:
        native = row["variants"]["heads"]
        complete_heads(native["oracle"]["heads"])
        if native.get("bit_exact_reference") is not True or native.get("finite_all") is not True or native["admission"] != 0:
            raise ValueError("final native output/LSE equivalence or full finite gate failed")
        policies = native["policies"]
        if (policies["diagnostic"]["bit_exact_normal"] is not True or policies["diagnostic"]["admission"] != 0 or
                policies["diagnostic"]["warnings"] != 80 or policies["strict"]["admission"] != 80 or
                policies["strict"]["warnings"] != 0 or
                not policies["strict"]["output_poisoned"] or not policies["strict"]["lse_poisoned"]):
            raise ValueError("legacy strict/diagnostic full-capture contract changed")
    previous = args.results / "dispatch-v2"
    old_attention = json.loads((previous / "final.json").read_text())
    nine(old_attention)
    data["dispatch-v2"] = dict(
        scope="rejected five-argument full leaf at 5f93b26; superseded after shared-address fast regression",
        paired=json.loads((previous / "paired-component.json").read_text()),
        attention_raw_sha256=digest(previous / "final.json"),
        binary_sha256=old_attention["binary_sha256"],
        equivalence_to_43bb0f0=[dict(step=r["step"], block=r["block"],
            output_lse_bit_exact=r["variants"]["heads"]["bit_exact_reference"]) for r in old_attention["results"]])
    if any(row["output_lse_bit_exact"] is not True for row in data["dispatch-v2"]["equivalence_to_43bb0f0"]):
        raise ValueError("historical numerical probe binary equivalence is missing")
    v1 = data["attention"]["binary_sha256"]["headsv1"]
    v2 = old_attention["binary_sha256"]["heads"]
    tier = data["tier-bits"]
    nine(tier)
    if (data["precision"]["binary_sha256"] != v1 or old_attention["binary_sha256"]["headsv1"] != v1 or
            data["raw-tier"]["binary_sha256"] != v2 or data["qk"]["native_binary_sha256"] != v2 or
            tier["binary_sha256"] != dict(old=v1, new=binary) or tier["contract"] != data["precision"]["contract"] or
            any(row["bit_exact"] is not True for row in tier["results"])):
        raise ValueError("numerical evidence binary/input equivalence chain is incomplete")
    trajectory = [json.loads(line) for line in args.trajectory.read_text().splitlines()]
    from phase2c3_model import trajectory_counts
    trajectory_counts(dict(results=trajectory))
    data["trajectory"] = dict(scope="public Eros/Comfy 8x50 full-row candidate scale statistics; no raw tensors saved",
        raw_sha256=digest(args.trajectory), results=trajectory)
    published = {}
    for name, report in data.items():
        if name in ("a1", "attention"):
            report = compact(report)
        if name not in ("trajectory", "dispatch-v2"):
            report["raw_sha256"] = digest(args.results / files[name])
        path = args.output / f"phase-2c.3-{name}.json"
        write_rows(path, report, ("results",) if "results" in report else ())
        published[str(path)] = digest(path)
    sources = []
    for root in ("native/src/kernels/attn/compat", "native/tests/volta", "scripts/volta"):
        sources.extend(p for p in Path(root).rglob("*") if p.is_file() and p.suffix in (".h", ".cuh", ".cu", ".cpp", ".py", ".sh", ".patch", ".json"))
    for name in ("model", "modern-spills"):
        path = args.output / f"phase-2c.3-{name}.json"
        if path.exists():
            published[str(path)] = digest(path)
    provenance = json.loads((args.results / "provenance.json").read_text())
    manifest = dict(branch="feature/volta-sm70", initial_local_sha="64d8c687835f17bec2d58fc71f29e19865f9a9eb",
        synchronized_start_sha="16d2c03", head_dispatch_v1_commit="43bb0f0",
        rejected_dispatch_v2_commit="5f93b26", production_dispatch_commit="ee35682",
        collection_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        upstream_start="6e629214acb5a4af14f38e0318350225467aea68",
        upstream_decision="4de9be3007b843b547341c800af728b5ae0afe4a",
        provenance=provenance, phase2d_started=False,
        reproduce_commands=[
            "bash scripts/volta/benchmarks/build_component.sh build-volta-scaling",
            "cp build-volta-scaling/libcomponent.so build-volta-scaling/libcomponent-heads.so",
            "python3 scripts/volta/benchmarks/build_scaling_variants.py",
            "bash scripts/volta/benchmarks/build_scaling_qk.sh",
            "flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/capture_scaling.sh",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_attention.py --variant old=build-volta-scaling/libcomponent-baseline.so --variant a1=build-volta-scaling/libcomponent-a1.so --oracle a1 --distribution --output build-volta-scaling/results/a1.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_attention.py --variant headsv1=build-volta-scaling/libcomponent-heads-v1.so --variant heads=build-volta-scaling/libcomponent-heads.so --variant direct=build-volta-scaling/libcomponent-direct.so --bit-reference headsv1 --bit-exact heads --oracle heads direct --policies heads --output build-volta-scaling/results/final.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_precision.py --output build-volta-scaling/results/precision.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_precision.py --peers-only --output build-volta-scaling/results/peers.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_precision.py --bits-only --output build-volta-scaling/results/tier-bits.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_rawtier.py --output build-volta-scaling/results/raw-tier.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/scaling_qk.py --output build-volta-scaling/results/qk.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/numeric_performance.py --build build-volta-scaling --output build-volta-scaling/results/performance.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/numeric_attention.py --build build-volta-scaling --scope legacy --output build-volta-scaling/results/legacy.json",
            "flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/paired_component.py --output build-volta-scaling/results/paired-component.json",
            "python3 scripts/volta/collect_scaling.py",
            "python3 scripts/volta/phase2c3_model.py"],
        source_sha256={str(p): digest(p) for p in sorted(set(sources))}, published_sha256=published,
        raw_evidence={str(p): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(args.results.rglob("*"))
                      if p.is_file() and p.suffix in (".json", ".log")},
        local_checks={str(p): dict(bytes=p.stat().st_size, sha256=digest(p))
            for p in sorted(Path("build-volta-scaling").glob("*.log"))},
        a1_reconstruction=dict(base="16d2c03", patch="scripts/volta/benchmarks/phase2c3_a1.patch",
            prepared_source_sha256="732670a13567309f02a0f2c80489111de1e1b3b79c756d753b4d34d057f434a5",
            scope="isolated A1 experiment; its missing legacy P diagnostics are corrected in production"),
        residual=dict(official_sage="Not run: sm70 ISA/backend constraints", official_fixtures="Not run",
            full_model_graph="Not run: Phase2D is out of scope", dual_gpu_canonical="Not run: sm86/sm89 hardware unavailable",
            windows="Not run", quality="Phase3 mandatory", own_bar_deferral="proposed, requires requester approval"))
    write_rows(args.output / "phase-2c.3-manifest.json", manifest, ())


if __name__ == "__main__":
    main()
