#!/usr/bin/env python3
"""Expose the actual Sm70 CUTLASS QK accumulator for selected rows only."""
import argparse
import math
from pathlib import Path

import torch

from candidates import bind, I, P
from common import environment, save
from numeric_attention import checked, digest, library, pointer, rows_for_head, stream
from numeric_comparison import native_output
from scaling_attention import captures


def exact_cases(probe):
    count = 0
    for queries in (1, 17, 63, 64):
        for keys in (1, 63, 64, 65, 129):
            q = ((torch.arange(queries*128, device="cuda").reshape(queries, 128)*7) % 47-23).half()/32
            k = ((torch.arange(keys*128, device="cuda").reshape(keys, 128)*11) % 47-23).half()/32
            wanted = q.double() @ k.double().T
            for fast in (0, 1):
                out = torch.full((queries, keys), torch.nan, device="cuda")
                code = probe.scaling_qk(*map(pointer, (q, k, out)), queries, keys, fast, stream())
                if code or not torch.equal(out.double(), wanted):
                    raise RuntimeError("bounded QK probe differs on exact partial-tile oracle")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    native_path = Path("build-volta-scaling/libcomponent-heads.so")
    native = library(native_path)
    path = Path("build-volta-scaling/libscaling-qk.so")
    probe = bind(path, [("scaling_qk", [P]*3+[I]*3+[P], I)])
    scale = float(torch.tensor(1/math.sqrt(128), dtype=torch.float32))
    mantissa, exponent = math.frexp(scale)
    report = dict(environment=environment(), binary_sha256=digest(path), native_binary_sha256=digest(native_path),
        scope="same native Sm70 Q64/K64 or Q64/K128 MMA on actual packed half operands, selected queries x all keys; not an NxN allocation", results=[])
    report["exact_partial_tile_cases"] = exact_cases(probe)
    if args.smoke:
        save(args.output, report)
        return
    for source, tensors in captures(Path("build-volta-numeric/activation"), {49}):
        q, k, v = tensors
        entry = dict(step=source["step"], block=49, source=source, heads=[])
        with native_output(native, *tensors) as state:
            for head in range(56):
                rows, _ = rows_for_head(q, k, v, head, source["segments"], False)
                pq, pk, pv = [torch.empty(q.shape[0], 128, device="cuda", dtype=torch.float16) for _ in range(3)]
                qe, ke = [torch.empty(q.shape[0], device="cuda", dtype=torch.int32) for _ in range(2)]
                ve, flags = torch.empty(1, device="cuda", dtype=torch.int32), torch.empty(2, device="cuda", dtype=torch.int32)
                checked(native, native.component_prepared_head(q.shape[0], q.shape[0], 56, 0, head,
                    pointer(state["scratch"]), state["workspace_bytes"], *map(pointer, (pq, pk, pv, qe, ke, ve, flags)), stream()))
                score = torch.empty(len(rows), q.shape[0], device="cuda")
                selected = pq[rows].contiguous()
                code = probe.scaling_qk(*map(pointer, (selected, pk, score)), len(rows), q.shape[0], int(not bool(flags.any())), stream())
                if code:
                    raise RuntimeError(f"QK probe CUDA error {code}")
                restored = torch.ldexp(score * mantissa, qe[rows, None]+ke[None]+exponent)
                exact = (torch.ldexp(selected.double(), qe[rows, None]) @ torch.ldexp(pk.double(), ke[:, None]).T) * scale
                wanted = exact.logsumexp(-1)
                probed = restored.double().logsumexp(-1)
                actual = state["lse"][head, rows].double()
                ulp = (torch.nextafter(wanted.float(), torch.full_like(wanted.float(), torch.inf))-wanted.float()).double().abs()
                error, residual = probed-wanted, actual-probed
                worst = int((actual-wanted).abs().argmax())
                entry["heads"].append(dict(head=head, rows=rows, fast=not bool(flags.any()),
                    qk_logit_max_abs=float((restored.double()-exact).abs().max()),
                    qk_lse_max_abs=float(error.abs().max()),
                    native_lse_max_abs=float((actual-wanted).abs().max()),
                    after_qk_lse_residual_max_abs=float(residual.abs().max()),
                    after_qk_lse_residual_max_ulp=float((residual.abs()/ulp).max()),
                    worst=dict(query=rows[worst], exact=float(wanted[worst]),
                        tensor_core_qk=float(probed[worst]), native=float(actual[worst]),
                        qk_component=float(error[worst]), remaining=float(residual[worst]))))
        report["results"].append(entry)
        save(args.output, report)
        print(source["step"], max(h["after_qk_lse_residual_max_abs"] for h in entry["heads"]), flush=True)
        del tensors, q, k, v, state, pq, pk, pv, qe, ke, ve, flags, score, selected, restored, exact, wanted, probed, actual
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
