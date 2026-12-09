#!/usr/bin/env python3
"""Large-buffer HBM/PCIe and unfused conversions; no model or system cache changes."""

import argparse

import torch

from common import environment, measure, prepare_gpu, save, telemetry


def range_oracle():
    values = torch.tensor([0., 1e-40, -1e-40, 1e-8, -1e-8, 65504., -65504.,
                           65520., -65520., 200000., -200000., float("inf"), float("nan")], device="cuda")
    bf16 = values.bfloat16().float()
    direct = bf16.half().float()
    finite = torch.isfinite(bf16)
    scale = bf16[finite].abs().max() / 32752
    restored = (bf16[finite] / scale).half().float() * scale
    cancelling = torch.tensor([200000., -200000., 1.], device="cuda").bfloat16().float()
    cancellation_expected = cancelling.sum()
    cancellation_scaled = ((cancelling / scale).half().float() * scale).sum()
    return dict(input="0,tiny,±65504,±65520,±200000,+Inf,NaN; BF16 rounding first",
                bf16_finite_count=int(finite.sum()),
                direct_fp16_overflow_count=int((finite & ~torch.isfinite(direct)).sum()),
                direct_is_compatible=False, scale=scale.item(),
                scaled_restore_finite=bool(torch.isfinite(restored).all()),
                scaled_restore_max_abs=(restored - bf16[finite]).abs().max().item(),
                scaled_restore_relative_l2=((restored - bf16[finite]).norm() / bf16[finite].norm()).item(),
                tiny_nonzero_lost=int(((bf16[finite] != 0) & (restored == 0)).sum()),
                cancellation_fp32=cancellation_expected.item(), cancellation_scaled=cancellation_scaled.item(),
                nonfinite_policy="detect and reject/retain FP32; never clamp", production_bridge_validated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare_gpu()
    output = dict(environment=environment(), range_oracle=range_oracle(), results=[])
    def record(name, fn, traffic, **meta):
        result = measure(fn)
        result.update(name=name, traffic_bytes=traffic,
                      gbs=traffic / (result["event_ms"]["median"] / 1000) / 1e9, **meta)
        output["results"].append(result)
        save(args.output, output)
        print(name, meta, result["gbs"], flush=True)
    for size in [256 * 1024**2, 1024**3]:
        x = torch.ones(size // 4, device="cuda")
        y = torch.empty_like(x)
        record("hbm_read_sum", lambda: x.sum(), size, buffer_bytes=size, traffic_definition="input reads; reduction intermediates excluded")
        record("hbm_write_fill", lambda: y.fill_(1), size, buffer_bytes=size)
        record("hbm_copy", lambda: y.copy_(x), 2 * size, buffer_bytes=size, traffic_definition="source read plus destination write")
        del x, y
    for size in [64 * 1024**2, 256 * 1024**2, 1024**3]:
        device = torch.empty(size, device="cuda", dtype=torch.uint8)
        for pinned in [False, True]:
            host = torch.ones(size, dtype=torch.uint8, pin_memory=pinned)
            record("h2d", lambda: device.copy_(host, non_blocking=True), size, buffer_bytes=size, pinned=pinned)
            record("d2h", lambda: host.copy_(device, non_blocking=True), size, buffer_bytes=size, pinned=pinned)
            del host
        del device
    size = 256 * 1024**2
    host_in = torch.ones(size, dtype=torch.uint8, pin_memory=True)
    host_out = torch.empty_like(host_in, pin_memory=True)
    device_in = torch.empty(size, device="cuda", dtype=torch.uint8)
    device_out = torch.ones_like(device_in)
    h2d, d2h = torch.cuda.Stream(), torch.cuda.Stream()
    def duplex():
        current = torch.cuda.current_stream()
        h2d.wait_stream(current)
        d2h.wait_stream(current)
        with torch.cuda.stream(h2d):
            device_in.copy_(host_in, non_blocking=True)
        with torch.cuda.stream(d2h):
            host_out.copy_(device_out, non_blocking=True)
        current.wait_stream(h2d)
        current.wait_stream(d2h)
    record("pcie_duplex", duplex, 2 * size, buffer_bytes_per_direction=size, pinned=True,
           traffic_definition="H2D+D2H aggregate; separate buffers and two streams, both joined before end event")
    output["results"][-1]["correctness"] = bool((host_out == 1).all() and (device_in == 1).all())
    del host_in, host_out, device_in, device_out
    for n, k in [(21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336)]:
        for role, shape in [("weight", (n, k)), ("input", (2048, k)), ("output", (2048, n))]:
            a = torch.ones(shape, device="cuda", dtype=torch.int8)
            h = torch.empty(shape, device="cuda", dtype=torch.float16)
            f = torch.ones(shape, device="cuda", dtype=torch.float32)
            b = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            count = a.numel()
            record("int8_to_fp16", lambda: h.copy_(a), 3 * count, shape=list(shape), role=role)
            record("fp32_to_bf16", lambda: b.copy_(f), 6 * count, shape=list(shape), role=role)
            record("bf16_to_fp32", lambda: f.copy_(b), 6 * count, shape=list(shape), role=role)
            conversion_ok = bool((h == 1).all() and (b == 1).all() and (f == 1).all())
            row_scale = torch.full((shape[0], 1), .5, device="cuda")
            col_scale = torch.full((1, shape[1]), .75, device="cuda")
            bias = torch.ones(1, shape[1], device="cuda")
            def epilogue():
                f.mul_(row_scale).mul_(col_scale).add_(bias)
                return f
            record("row_column_scale_bias_unfused", epilogue, 24 * count,
                   shape=list(shape), role=role, traffic_definition="three FP32 read/write passes, scales/bias cache traffic excluded")
            f.fill_(2)
            epilogue()
            output["results"][-1]["correctness"] = dict(conversion_ones=conversion_ok, scale_bias_exact=bool((f == 1.75).all()))
            del a, h, f, b, row_scale, col_scale, bias
    output["gpu_after"] = telemetry()
    save(args.output, output)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
