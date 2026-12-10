"""Benchmark-only diagnosis of actual strict A16 rejected rows."""

import torch

from candidates import Libraries, Projection, pointer, stream
from compare_gemm import metrics, references, rotate
from rework_gemm import Production


def diagnose(x, w, scale, bias, failed_rows, library, r):
    rows = sorted(set(failed_rows[:16]) | {0, len(x) // 2, len(x) - 1})
    sample = x[rows].contiguous()
    production = Production(sample, w, scale, bias, len(sample), library_path=library)
    prototype = None
    try:
        production.run()
        native_status = int(production.status.item())
        # carve_scratch/carve_weight each start with their half operand at offset 0.
        native_half = production.scratch[:2 * sample.numel()].view(torch.float16).reshape_as(sample)
        native_weight = production.snapshot[:2 * w.numel()].view(torch.float16).reshape_as(w)
        exponent = torch.frexp(sample.float().abs().amax(-1))[1] - 11
        normalized = torch.ldexp(sample.float(), -exponent[:, None])
        libs = Libraries()
        prototype = Projection(libs, normalized, w, scale, bias, chunk=len(sample))
        prototype.prepare_chunk(0)
        same_half = torch.equal(native_half.view(torch.int16), prototype.half.view(torch.int16))
        same_weight = torch.equal(native_weight, prototype.whalf)
        prototype.exponent.copy_(exponent)
        prototype.plans[len(sample)].run(native_half, native_weight, prototype.product, prototype.workspace)
        libs.check(libs.candidate.candidate_finish(pointer(prototype.product), pointer(prototype.y),
            pointer(prototype.exponent), 0, pointer(scale), pointer(bias), len(sample), len(w), 0, stream()))
        columns = torch.linspace(0, len(w) - 1, min(64, len(w)), device="cuda").long()
        reference, old, identity = references(sample, w, scale, bias, list(range(len(sample))), columns, r)
        output = prototype.y[:, columns]
        error = metrics(output, reference)
        transformed = rotate(torch.ldexp(sample.double(), -exponent[:, None]), r)
        restored = native_half.double()
        absolute = (rotate(sample.double(), r).abs() @ w[columns].double().abs().T) * scale[columns].double()
        cell_bound = bool(((output.double() - reference).abs() <= absolute * .002 + reference.abs() * 1e-6 + 1e-40).all())
        native_good = production.y.isfinite().all(-1)
        good_difference = metrics(prototype.y[native_good], production.y[native_good]) if native_good.any() else None
        return dict(scope="diagnostic only: actual production pack/snapshot through existing native benchmark GEMM+finish without poison; not successful production API admission or fallback",
                    source_rows=rows, status=native_status,
                    actual_native_failed_rows=[rows[index] for index in (~native_good).nonzero().flatten().tolist()],
                    native_half_nonfinite=int((~native_half.isfinite()).sum()),
                    native_half_zero_vs_fp64=int(((transformed != 0) & (restored == 0)).sum()),
                    native_half_error_vs_fp64_transform=metrics(restored, transformed),
                    native_half_bit_exact_to_normalized_prototype=bool(same_half),
                    native_weight_bit_exact=bool(same_weight), exponent_min=int(exponent.min()), exponent_max=int(exponent.max()),
                    all_unguarded_output_finite=bool(prototype.y.isfinite().all()),
                    full_k=True, sampled_columns=columns.tolist(), error=error,
                    per_cell_original_bound_pass=cell_bound,
                    rows=[dict(source_row=row, error=metrics(output[index], reference[index])) for index, row in enumerate(rows)],
                    nonfailed_native_vs_diagnostic=good_difference,
                    original_rotated_fp64_max_abs=identity,
                    fp64_w8a8_diagnostic=metrics(old, reference))
    finally:
        torch.cuda.synchronize()
        production.close()
        if prototype is not None:
            prototype.close()
