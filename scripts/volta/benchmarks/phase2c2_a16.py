#!/usr/bin/env python3
"""Native W8A16 admission and full-K oracles on dedicated public real inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from common import environment, measure, save
from compare_gemm import metrics, references, rotate, rotation
from rework_gemm import Production

MODEL_SHA256 = "267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2"
RELATIVE_L2, ROW_RELATIVE_L2 = .002, .004


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def finite_scan(y):
    good = torch.empty(len(y), dtype=torch.bool)
    nan, inf = 0, 0
    for start in range(0, len(y), 1024):
        z = y[start:start + 1024]
        good[start:start + len(z)] = z.isfinite().all(-1).cpu()
        nan += int(z.isnan().sum())
        inf += int(z.isinf().sum())
    return dict(finite=bool(good.all()), nan=nan, inf=inf,
                failed_rows=int((~good).sum()), failed_row_examples=(~good).nonzero().flatten()[:32].tolist())


def oracle(x, w, scale, bias, rows, columns, r):
    reference, old, identity = references(x, w, scale, bias, rows, columns, r)
    xx, ww = x[rows].double(), w[columns].double()
    if scale is not None:
        xx = rotate(xx, r)
    absolute = xx.abs() @ ww.abs().T
    if scale is not None:
        absolute *= scale[columns].double()
    return reference, old, identity, absolute


def conversion_diagnostic(x, r, rotate_input):
    exponent = torch.frexp(x.abs().amax(-1, keepdim=True))[1] - 11
    # Independent FP64 rotation; this is not a dump of the native pack kernel.
    scaled = torch.ldexp(x.double(), -exponent)
    transformed = rotate(scaled, r) if rotate_input else scaled
    back = transformed.half().double()
    absolute = (back - transformed).abs()
    nonzero = transformed != 0
    relative = torch.where(nonzero, absolute / transformed.abs().clamp_min(1e-300), 0)
    return dict(scope="independent FP64 transform and half conversion on oracle rows; native output tested separately",
                exponent_min=int(exponent.min()), exponent_max=int(exponent.max()),
                max_scaled_abs=float(transformed.abs().max()),
                half_nonfinite=int((~back.isfinite()).sum()), half_zero_loss=int((nonzero & (back == 0)).sum()),
                relative_guard_cells=int((relative > .001).sum()), max_conversion_relative=float(relative.max()),
                conversion_error=metrics(back, transformed))


def equal_bits(left, right, finite_only=False):
    for start in range(0, len(left), 1024):
        a, b = left[start:start + 1024], right[start:start + 1024]
        same = a.view(torch.int32) == b.view(torch.int32)
        if finite_only:
            same |= ~a.isfinite()
        if not bool(same.all()):
            return False
    return True


def compare_policies(normal, x, w, scale, bias, library, baseline_library):
    strict = Production(x, w, scale, bias, 4096, library_path=library, numeric_policy=1)
    try:
        strict.run()
        strict_info = dict(status=int(strict.status.item()), warnings=int(strict.warnings.item()),
                           full_output=finite_scan(strict.y),
                           unaffected_bit_exact_to_normal=equal_bits(strict.y, normal.y, True))
        baseline = Production(x, w, scale, bias, 4096, library_path=baseline_library)
        try:
            baseline.run()
            strict_info.update(old_status=int(baseline.status.item()),
                               old_new_bit_exact=equal_bits(strict.y, baseline.y))
        finally:
            torch.cuda.synchronize()
            baseline.close()
            del baseline
    finally:
        torch.cuda.synchronize()
        strict.close()
        del strict
    diagnostic = Production(x, w, scale, bias, 4096, library_path=library, numeric_policy=2)
    try:
        diagnostic.run()
        diagnostic_info = dict(status=int(diagnostic.status.item()), warnings=int(diagnostic.warnings.item()),
                               bit_exact_to_normal=equal_bits(diagnostic.y, normal.y))
    finally:
        torch.cuda.synchronize()
        diagnostic.close()
    valid = (strict_info["old_new_bit_exact"] and strict_info["unaffected_bit_exact_to_normal"] and
             strict_info["status"] == strict_info["old_status"] and strict_info["status"] & ~2 == 0 and
             strict_info["warnings"] == 0 and diagnostic_info["status"] == 0 and
             diagnostic_info["warnings"] == strict_info["status"] and diagnostic_info["bit_exact_to_normal"])
    return strict_info, diagnostic_info, valid


def evaluate(x, w, scale, bias, payload, library, r, timing=True, legacy=False, baseline_library=None):
    p = Production(x, w, scale, bias, 4096, library_path=library, numeric_policy=None if legacy else 0)
    try:
        p.run()
        status = int(p.status.item())
        scan = finite_scan(p.y)
        rows = sorted(set(payload["rows"]) | set(scan["failed_row_examples"]))
        selected_columns = set(torch.linspace(0, len(w) - 1, min(32, len(w))).long().tolist())
        for boundary in (len(w) // 3, len(w) // 2, 2 * len(w) // 3):
            selected_columns.update((max(0, boundary - 1), min(len(w) - 1, boundary)))
        if scale is not None:
            selected_columns.update(scale.topk(min(4, len(w))).indices.tolist())
            selected_columns.update(scale.topk(min(4, len(w)), largest=False).indices.tolist())
        columns = torch.tensor(sorted(selected_columns), device="cuda", dtype=torch.int64)
        reference, old, identity, absolute = oracle(x, w, scale, bias, rows, columns, r)
        output = p.y[rows][:, columns].clone()
        error = metrics(output, reference)
        row_errors = [metrics(output[i], reference[i]) for i in range(len(rows))]
        column_errors = [metrics(output[:, i], reference[:, i]) for i in range(len(columns))]
        bound = absolute * .002 + reference.abs() * 1e-6 + 1e-40
        per_cell_bound = bool(((output.double() - reference).abs() <= bound).all())
        passed = (status == 0 and scan["finite"] and error["finite"] and
                  error["relative_l2"] < RELATIVE_L2 and per_cell_bound and
                  all(e["finite"] and e["relative_l2"] < ROW_RELATIVE_L2 for e in row_errors))
        out = dict(m=len(x), n=len(w), k=x.shape[1], chunk_rows=4096,
                   input_dtype=str(x.dtype), output_dtype="FP32", status=status,
                   normal_status=status, strict_status=status,
                   policy="legacy strict API" if legacy else "normal/strict/diagnostic; unchanged prepared weight and GEMM",
                   full_output=scan, full_k=True, sampled_rows=rows, sampled_columns=columns.tolist(),
                   error=error, max_row_relative_l2=max(e["relative_l2"] for e in row_errors),
                   rows=[dict(source_row=row, error=err) for row, err in zip(rows, row_errors)],
                   columns=[dict(source_column=column, error=err) for column, err in zip(columns.tolist(), column_errors)],
                   per_cell_original_bound_pass=per_cell_bound, original_rotated_fp64_max_abs=identity,
                   original_w8a8_diagnostic=metrics(old, reference) if old is not None else None,
                   original_w8a8_scope="FP64 INT8 activation quantization diagnostic, not Comfy native output" if old is not None else None,
                   conversion=conversion_diagnostic(x[rows], r, scale is not None),
                   scratch_bytes=p.scratch.numel(), snapshot_bytes=p.snapshot.numel(),
                   workspace_bytes=p.workspace, passed=passed)
        if not legacy:
            strict_info, diagnostic_info, policies_valid = compare_policies(p, x, w, scale, bias, library, baseline_library)
            out.update(normal_warnings=int(p.warnings.item()), strict=strict_info, diagnostic=diagnostic_info,
                       strict_status=strict_info["status"], policies_passed=policies_valid)
            out["passed"] &= policies_valid and int(p.warnings.item()) == 0
        if timing:
            out["phases_single_invocation"] = p.phases()
            out["warm_timing"], out["cold_timing"], out["weight_prepare_timing"] = [], [], []
            for turn in range(2):
                functions = [("warm_timing", p.run), ("cold_timing", lambda: p.run(cold=True))]
                if turn:
                    functions.reverse()
                for label, function in functions:
                    out[label].append(measure(function, 1, 3))
                out["weight_prepare_timing"].append(measure(p.prepare, 1, 3))
        return out
    finally:
        torch.cuda.synchronize()
        p.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", default="build-volta-numeric/liba16.so")
    parser.add_argument("--baseline-library", default="build-volta-numeric/liba16-strict-baseline.so")
    parser.add_argument("--baseline-partial", type=Path, default=Path("build-volta-numeric/results/a16-real.baseline-partial.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    model_hash = digest(args.model)
    if model_hash != MODEL_SHA256:
        raise ValueError("fixed public Eros checkpoint required")
    records = [json.loads(line) for line in (args.samples / "statistics.jsonl").read_text().splitlines()]
    records = [record for record in records if record["boundary"] == "gemm_input"]
    expected = {(step, block, name) for step in (0, 3, 7) for block in (0, 24, 49) for name in ("qkv", "out", "fc1", "fc2")}
    actual = {(record["step"], record["block"], record["name"]) for record in records}
    if len(records) != 36 or actual != expected:
        raise ValueError("requires all 36 selected real projection captures")
    out = dict(environment=environment(), model_sha256=model_hash,
               library_sha256=digest(args.library), capture_statistics_sha256=digest(args.samples / "statistics.jsonl"),
               capture_hook_sha256=digest(Path(__file__).with_name("capture_numeric.py")),
               native_sources_sha256={path: digest(path) for path in (
                   "native/src/kernels/linear/compat/a16.h", "native/src/kernels/linear/compat/a16.cu",
                   "scripts/volta/benchmarks/a16_adapter.cpp")},
               scope="public Eros/Comfy inputs; no tela W8A16 trajectory or generation-quality claim",
               frozen_bars=dict(relative_l2=RELATIVE_L2, every_row_relative_l2=ROW_RELATIVE_L2,
                                per_cell="abs_error <= sum_abs_terms*.002 + abs(fp64)*1e-6 + 1e-40",
                                origin="unchanged Phase 2B/2B-rework bars and native/tests/volta/a16.cpp"),
               a16_policy_changed=not args.legacy, results=[], w16_fixed_input_proxy=[])
    if not args.legacy:
        out["baseline_library_sha256"] = digest(args.baseline_library)
        if args.baseline_partial.exists():
            prior = json.loads(args.baseline_partial.read_text())
            out["baseline_rejection"] = dict(raw_sha256=digest(args.baseline_partial),
                completed_w8_cases=len(prior["results"]), failed_case=prior["results"][-1],
                diagnostic=prior["first_rejection_diagnostic"])
    r = rotation()
    with safe_open(str(args.model), framework="pt", device="cpu") as model:
        for record in records:
            path = args.samples / record["file"]
            if digest(path) != record["sha256"]:
                raise ValueError(f"capture hash mismatch: {path.name}")
            payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            source = payload["x"] if args.sample_only else payload["full_x"]
            if args.sample_only:
                payload = dict(payload, rows=list(range(len(source))))
            elif record["step"] == 7 and record["block"] == 49 and record["name"] == "fc1":
                payload = dict(payload, rows=sorted(set(payload["rows"]) | {34}))
                if "baseline_rejection" in out:
                    row = source[34]
                    peak = row.abs().max()
                    exponent = int(torch.frexp(peak)[1]) - 11
                    out["baseline_rejection"]["failed_row_input"] = dict(source_row=34,
                        peak=float(peak), min_nonzero_abs=float(row[row != 0].abs().min()),
                        finite=bool(row.isfinite().all()), exponent=exponent, activation_scale=2. ** -exponent)
            stem = record["weight_key"]
            quant = json.loads(model.get_tensor(stem + ".comfy_quant").numpy().tobytes())
            if quant != dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256):
                raise ValueError("unexpected public Eros quantization metadata")
            w = model.get_tensor(stem + ".weight").cuda()
            scale = model.get_tensor(stem + ".weight_scale").flatten().cuda()
            bias = model.get_tensor(stem + ".bias").cuda() if stem + ".bias" in model.keys() else None
            for bf16 in (False, True):
                x = source.to(device="cuda", dtype=torch.bfloat16 if bf16 else torch.float32)
                result = evaluate(x, w, scale, bias, payload, args.library, r, not args.no_timing,
                                  args.legacy, args.baseline_library)
                result.update(step=record["step"], block=record["block"], projection=record["name"],
                              source_file=path.name, source_sha256=record["sha256"], source_boundary=record["input_boundary"],
                              source_scope="full captured real input" if not args.sample_only else "stratified captured real rows",
                              bf16_source="explicit BF16 rounding of captured FP32 input" if bf16 else "captured FP32 input")
                out["results"].append(result)
                save(args.output, out)
                print(record["step"], record["block"], record["name"], str(x.dtype), result["status"], result["passed"], flush=True)
                if args.stop_on_failure and not result["passed"]:
                    out["baseline_partial"] = args.legacy
                    out["policy_failure"] = not args.legacy
                    out["failed_capture"] = result["source_file"]
                    if scale is not None and result["full_output"]["failed_row_examples"]:
                        from a16_rejection import diagnose
                        out["first_rejection_diagnostic"] = diagnose(x, w, scale, bias,
                            result["full_output"]["failed_row_examples"], args.library, r)
                    suffix = ".baseline-partial.json" if args.legacy else ".policy-failure.json"
                    baseline_path = str(Path(args.output).with_suffix(suffix))
                    save(args.output, out)
                    save(baseline_path, out)
                    raise RuntimeError(f"first native A16 failure preserved in {baseline_path}")
                del x
            del w, scale, bias
            if record["block"] == 49 and record["name"] == "qkv":
                for kind in ("video", "audio"):
                    key = "final_layer." + kind + "_out"
                    w = model.get_tensor(key + ".weight").cuda()
                    bias = model.get_tensor(key + ".bias").cuda() if key + ".bias" in model.keys() else None
                    if w.dtype != torch.bfloat16:
                        raise ValueError("expected original stored BF16 fixed output projection")
                    for bf16 in (False, True):
                        x = source.to(device="cuda", dtype=torch.bfloat16 if bf16 else torch.float32)
                        result = evaluate(x, w, None, bias, payload, args.library, r, not args.no_timing,
                                          args.legacy, args.baseline_library)
                        result.update(step=record["step"], weight_key=key, original_stored_bf16=True,
                                      source_file=path.name, source_sha256=record["sha256"],
                                      source_boundary="block49 QKV input used as dimension-compatible input proxy",
                                      actual_final_layer_activation=False)
                        out["w16_fixed_input_proxy"].append(result)
                        save(args.output, out)
                        del x
                    del w, bias
            del payload, source
            torch.cuda.empty_cache()
    out.update(w8_case_count=len(out["results"]), w8_passed=sum(r["passed"] for r in out["results"]),
               w16_case_count=len(out["w16_fixed_input_proxy"]),
               w16_passed=sum(r["passed"] for r in out["w16_fixed_input_proxy"]),
               unacquired="exact final-layer input; fc2 post-SwiGLU is eager mathematical transform with exact FC1 source preserved")
    out["passed"] = out["w8_case_count"] == 72 and out["w8_passed"] == 72 and out["w16_case_count"] == 12 and out["w16_passed"] == 12
    if not args.legacy:
        out.update(w8_strict_accepted=sum(record["strict"]["status"] == 0 for record in out["results"]),
                   w8_diagnostic_bit_exact=sum(record["diagnostic"]["bit_exact_to_normal"] for record in out["results"]),
                   w8_old_new_strict_bit_exact=sum(record["strict"]["old_new_bit_exact"] for record in out["results"]))
    save(args.output, out)
    if not out["passed"]:
        raise RuntimeError("native A16 real-input numerical acceptance failed; retained full results")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
