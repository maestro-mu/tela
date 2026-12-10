#!/usr/bin/env python3
"""Paired numeric-policy GEMM timings at the five measured production lengths."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from collect_phase2c2_a16 import timing
from common import environment, measure, save
from compare_gemm import STEMS, inputs, metrics, rotation, sample_rows
from gemm import MATRICES
from phase2c2_a16 import digest, finite_scan, oracle
from rework_gemm import Production

ROWS = (30801, 34457, 31222, 34878, 75626)
ORIGINAL_ROWS = (1, 128, 1024, 4096, *ROWS)
MODEL_SHA256 = "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"
POLICIES = dict(normal=0, strict=1, diagnostic=2)


def tensor_digest(x):
    result = hashlib.sha256()
    for start in range(0, len(x), 1024):
        result.update(x[start:start + 1024].cpu().numpy().tobytes())
    return result.hexdigest()


def benchmark(x, w, scale, bias, library, r):
    rows = sample_rows(len(x))
    columns = torch.linspace(0, len(w) - 1, 16, device="cuda").long()
    reference, _, identity, absolute = oracle(x, w, scale, bias, rows, columns, r)
    bound = absolute * .002 + reference.abs() * 1e-6 + 1e-40
    modes = {name: dict(rounds=[], phases=[], passed=True) for name in POLICIES}
    normal = None
    memory = None
    for turn in range(2):
        names = list(POLICIES)
        if turn:
            names.reverse()
        for name in names:
            p = Production(x, w, scale, bias, 4096, library_path=library, numeric_policy=POLICIES[name])
            try:
                p.run()
                output = p.y[rows][:, columns].clone()
                error = metrics(output, reference)
                row_errors = [metrics(output[index], reference[index]) for index in range(len(rows))]
                status, warning = int(p.status.item()), int(p.warnings.item())
                finite = finite_scan(p.y)["finite"]
                original_bound = bool(((output.double() - reference).abs() <= bound).all())
                if normal is None:
                    normal = output.clone()
                exact = torch.equal(output.view(torch.int32), normal.view(torch.int32))
                passed = (status == warning == 0 and finite and error["finite"] and exact and original_bound and
                          error["relative_l2"] < .002 and all(e["finite"] and e["relative_l2"] < .004 for e in row_errors))
                mode = modes[name]
                mode.update(status=status, warnings=warning, finite_all=finite, error=error,
                            max_row_relative_l2=max(e["relative_l2"] for e in row_errors),
                            original_per_cell_bound_pass=original_bound, sampled_bit_exact_to_normal=bool(exact))
                mode["passed"] &= passed
                mode["phases"].append(p.phases())
                functions = [("production_warm", p.run), ("production_cold", lambda: p.run(cold=True))]
                if turn:
                    functions.reverse()
                measured = {label: measure(function, 1, 3) for label, function in functions}
                measured["weight_prepare"] = measure(p.prepare, 1, 3)
                mode["rounds"].append(measured)
                memory = dict(snapshot_bytes=p.snapshot.numel(), scratch_bytes=p.scratch.numel(),
                              workspace_bytes=p.workspace, output_bytes=p.y.numel() * p.y.element_size(),
                              warnings_bytes=p.warnings.numel() * p.warnings.element_size())
            finally:
                torch.cuda.synchronize()
                p.close()
                del p
    for mode in modes.values():
        rounds = mode.pop("rounds")
        mode["timings"] = {name: timing([turn[name] for turn in rounds]) for name in
                           ("production_warm", "production_cold", "weight_prepare")}
    ordinary = modes["normal"]
    return dict(m=len(x), n=len(w), k=x.shape[1], chunk=4096, input_dtype="torch.float32", output_dtype="FP32",
                sampled_rows=rows, sampled_columns=columns.tolist(), full_k=True,
                status=ordinary["status"], finite_all=ordinary["finite_all"], error=ordinary["error"],
                qualified=all(mode["passed"] for mode in modes.values()), timings=ordinary["timings"],
                policies=modes, original_rotated_fp64_max_abs=identity, **memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", default="build-volta-numeric/liba16.so")
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline", type=Path, default=Path("docs/volta/benchmarks/phase-2b-rework-gemm.json"))
    args = parser.parse_args()
    model_hash = digest(args.model)
    if model_hash != MODEL_SHA256:
        raise ValueError("fixed public original Ref2VA checkpoint required")
    previous = json.loads(args.baseline.read_text())
    old = {(row["m"], row["n"], row["k"], row["chunk"]): row for row in previous["results"]
           if row["input_dtype"] == "torch.float32"}
    torch.manual_seed(702026)
    r = rotation()
    out = dict(environment=environment(), model_sha256=model_hash, library_sha256=digest(args.library),
               script_sha256=digest(__file__), previous_sha256=digest(args.baseline), results=[],
               scope="same public Ref2VA block0 weights and BF16-grid FP32 synthetic activations; no trajectory/quality claim",
               input_rule="torch.manual_seed(702026); MATRICES order; inputs(m,k).bfloat16().float() for ORIGINAL_ROWS including discarded1,128,1024,4096",
               original_rows=list(ORIGINAL_ROWS), measured_rows=list(ROWS),
               timing="2 alternating policy/warm-cold rounds; each 1 warmup+3 repeats; cold includes snapshot preparation once",
               range_admission="integrated in pack/finish; event phases do not separate per-instruction cost",
               unmeasured="new numeric-policy timings for other chunks; previous original results preserved")
    with safe_open(str(args.model), framework="pt", device="cpu") as model:
        for name, (_, k) in MATRICES.items():
            stem = "blocks.0." + STEMS[name]
            w = model.get_tensor(stem + ".weight").cuda()
            scale = model.get_tensor(stem + ".weight_scale").flatten().cuda()
            bias = model.get_tensor(stem + ".bias").bfloat16().cuda() if stem + ".bias" in model.keys() else None
            for m in ORIGINAL_ROWS:
                x = inputs(m, k).bfloat16().float()
                if m in ROWS:
                    input_hash = tensor_digest(x)
                    result = benchmark(x, w, scale, bias, args.library, r)
                    prior = old[m, len(w), k, 4096]
                    result.update(name=name, input_sha256=input_hash,
                                  old_strict_timings={key: prior["timings"][key] for key in ("production_warm", "production_cold")})
                    out["results"].append(result)
                    save(args.output, out)
                    print(name, m, result["qualified"], result["timings"]["production_cold"]["median_ms"], flush=True)
                    if not result["qualified"]:
                        raise RuntimeError("unqualified GEMM policy performance point retained")
                del x
            del w, scale, bias
            torch.cuda.empty_cache()
    out["passed"] = len(out["results"]) == 20 and all(row["qualified"] for row in out["results"])
    out["qualified_policy_points"] = sum(mode["passed"] for row in out["results"] for mode in row["policies"].values())
    save(args.output, out)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
