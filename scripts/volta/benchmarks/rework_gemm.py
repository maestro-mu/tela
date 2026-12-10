#!/usr/bin/env python3
"""Real production API, historical prototype, tlsneo and FT on identical inputs."""
import argparse
import ctypes as C
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open

from candidates import Libraries, Projection, bind, pointer, stream, P, I, Z
from common import environment, measure, save, telemetry
from compare_gemm import STEMS, inputs, metrics, references, rotation, sample_rows
from gemm import MATRICES
from compare_phase2c import finite_all


class Events(C.Structure):
    _fields_ = [(name, P) for name in ("input", "product", "output")]


class Production:
    def __init__(self, x, w, scale, bias, chunk, workspace=32 * 1024**2, library_path="build-volta-rework/liba16.so", numeric_policy=None):
        self.x, self.w, self.scale, self.bias = x, w, scale, bias
        self.m, self.k = x.shape
        self.n = w.shape[0]
        self.chunk, self.workspace = chunk, workspace
        self.lib = bind(library_path, [
            ("a16_error", [], C.c_char_p), ("a16_weight_bytes", [I, I], Z),
            ("a16_scratch_bytes", [I]*4+[Z], Z), ("a16_destroy", [P], None),
            ("a16_create", [P]*3+[I]*2+[P,Z,P], P),
            ("a16_run", [P]*4+[I]*3+[P,Z,Z,P,P,Z], I)])
        self.numeric_policy = numeric_policy
        self.warnings = torch.empty(1, device="cuda", dtype=torch.int32) if numeric_policy is not None else None
        if numeric_policy is not None:
            self.lib.a16_run_numeric.argtypes = [P]*4+[I]*3+[P,Z,Z,P,P,Z,I,P]
            self.lib.a16_run_numeric.restype = I
        wb = self.lib.a16_weight_bytes(self.n, self.k)
        sb = self.lib.a16_scratch_bytes(self.m, self.n, self.k, chunk, workspace)
        if not wb or not sb: raise RuntimeError(self.lib.a16_error().decode())
        self.snapshot = torch.empty(wb, device="cuda", dtype=torch.uint8)
        self.scratch = torch.empty(sb, device="cuda", dtype=torch.uint8)
        self.y = torch.empty(self.m, self.n, device="cuda")
        self.status = torch.empty(1, device="cuda", dtype=torch.int32)
        self.handle = None
        self.prepare()

    def prepare(self):
        if self.handle: self.lib.a16_destroy(self.handle)
        self.handle = self.lib.a16_create(pointer(self.w), pointer(self.scale), pointer(self.bias),
            self.n, self.k, pointer(self.snapshot), self.snapshot.numel(), stream())
        if not self.handle: raise RuntimeError(self.lib.a16_error().decode())

    def run(self, cold=False, trace=None):
        if cold: self.prepare()
        weight, events, count = trace if trace else (0, 0, 0)
        args = (self.handle, pointer(self.x), pointer(self.y), pointer(self.status),
            self.m, self.chunk, int(self.x.dtype == torch.bfloat16), pointer(self.scratch), self.scratch.numel(),
            self.workspace, weight, events, count)
        code = (self.lib.a16_run_numeric(*args, self.numeric_policy, pointer(self.warnings))
            if self.numeric_policy is not None else self.lib.a16_run(*args))
        if code: raise RuntimeError(self.lib.a16_error().decode())
        return self.y

    def phases(self):
        owned = [torch.cuda.Event(enable_timing=True) for _ in range(1+3*((self.m+self.chunk-1)//self.chunk))]
        for event in owned: event.record()
        array = (Events * ((len(owned)-1)//3))(*[Events(*[event.cuda_event for event in owned[i:i+3]])
            for i in range(1, len(owned), 3)])
        self.run(trace=(owned[0].cuda_event, C.cast(array, P), len(array)))
        owned[-1].synchronize()
        totals = dict(activation_ms=0., gemm_ms=0., epilogue_ms=0.)
        previous = owned[0]
        for i in range(1, len(owned), 3):
            for name, event in zip(totals, owned[i:i+3]):
                totals[name] += previous.elapsed_time(event)
                previous = event
        return totals

    def close(self):
        if self.handle:
            self.lib.a16_destroy(self.handle)
            self.handle = None


def ft_projection(prototype, library):
    p = prototype
    packed = torch.empty(p.w.numel(),device="cuda",dtype=torch.uint8)
    scales = torch.ones(p.n, device="cuda", dtype=torch.float16)
    def prepare():
        code=library.ft_pack(pointer(p.w),pointer(packed),p.n,p.k,stream())
        if code:raise RuntimeError(f"FT pack CUDA status {code}")
    prepare()
    def run():
        for offset in range(0, p.m, p.chunk):
            rows = p.prepare_chunk(offset)
            code = library.probe_fp32(pointer(p.half), pointer(packed), pointer(scales), pointer(p.y[offset:]),
                rows, p.n, p.k, 0, stream())
            if code: raise RuntimeError(f"FT CUTLASS status {code}")
            p.libs.check(p.libs.candidate.candidate_finish(pointer(p.y[offset:]), pointer(p.y[offset:]),
                pointer(p.exponent), 0, pointer(p.scale), pointer(p.bias), rows, p.n, 0, stream()))
        return p.y
    return run, prepare, packed, scales


def validate_ft(library):
    m,n,k=129,256,256
    rows=torch.arange(m,device="cuda")[:,None]
    cols=torch.arange(k,device="cuda")[None,:]
    x=(((rows*7+cols*11)%17-8).float()/8*torch.pow(2.,3*(rows%4))).half()
    codes=(((torch.arange(n,device="cuda")[:,None]*37+cols*13)%256)-128).to(torch.int8)
    packed=torch.empty(n*k,device="cuda",dtype=torch.uint8)
    scales=torch.ones(n,device="cuda",dtype=torch.float16)
    y=torch.empty(m,n,device="cuda")
    if library.ft_pack(pointer(codes),pointer(packed),n,k,stream()) or library.probe_fp32(
        pointer(x),pointer(packed),pointer(scales),pointer(y),m,n,k,0,stream()):
        raise RuntimeError("FT shape regression launch failure")
    reference=x.double()@codes.double().T
    err=metrics(y,reference)
    if not torch.equal(y,reference.float()):raise RuntimeError("FT M129 row/tail oracle failed")
    return dict(m=m,n=n,k=k,bit_exact=True,error=err,tile="CTA64x128x64 warp64x32x64")


def benchmark(libs, ft, x, w, scale, bias, name, chunk, r):
    production = Production(x, w, scale, bias, chunk)
    prior = Projection(libs, x, w, scale, bias, chunk=chunk)
    try:
        xr = sample_rows(len(x))
        columns = torch.linspace(0, len(w)-1, 16, device="cuda").long()
        ref, _, identity = references(x, w, scale, bias, xr, columns, r)
        production.run()
        got = production.y[xr][:, columns].clone()
        status = int(production.status.item())
        error = metrics(got, ref)
        finite = finite_all(production.y)
        out = dict(name=name, m=len(x), n=len(w), k=x.shape[1], chunk=chunk, tail=len(x)%chunk,
            input_dtype=str(x.dtype), output_dtype="FP32", activation="synthetic; BF16-grid values with eight row gains",
            source_scope="public real block0 INT8 weight" if scale is not None else "synthetic BF16 weight",
            status=status,
            finite_all=finite, error=error, full_k=True, sampled_rows=xr, sampled_columns=columns.tolist(),
            original_rotated_oracle_abs=identity, snapshot_bytes=production.snapshot.numel(),
            scratch_bytes=production.scratch.numel(), workspace_bytes=production.workspace,
            qualified=status == 0 and finite and error["relative_l2"] < .002,
            phases_single_call=production.phases(), timings={})
        functions = dict(production_warm=production.run, production_cold=lambda:production.run(cold=True),
                         prototype_warm=prior.run, prototype_cold=lambda:prior.run(cold=True),
                         tlsneo_warm=prior.prior, tlsneo_cold=lambda:prior.prior(cold=True))
        if scale is not None and x.dtype == torch.float32:
            ft_run, ft_prepare, packed, ft_scale = ft_projection(prior, ft)
            ft_run()
            ft_error = metrics(prior.y[xr][:, columns], ref)
            out["ft"] = dict(error=ft_error, qualified=ft_error["finite"] and ft_error["relative_l2"] < .002,
                storage_bytes=packed.numel()+ft_scale.numel()*2,
                boundary="already packed immutable uint8 W; scale1 before MMA; external FP32 xs/ws/bias")
            if out["ft"]["qualified"]:
                functions["ft_warm"] = ft_run
                functions["ft_cold"] = lambda:(ft_prepare(),ft_run())[1]
            out["ft"]["pack_timing"] = measure(ft_prepare,2,5)
        if chunk != 4096 and len(x) >= 1024:
            for label in ["prototype_warm","prototype_cold","tlsneo_warm","tlsneo_cold"]:
                functions.pop(label)
        # Alternating complete invocation rounds; individual medians are never summed as a vector.
        for label in functions: out["timings"][label] = []
        for turn in range(2):
            labels = list(functions)
            if turn: labels.reverse()
            for label in labels:
                out["timings"][label].append(measure(functions[label], 1 if len(x)>4096 else 2, 3 if len(x)>4096 else 5))
        out["weight_prepare"] = measure(production.prepare, 2, 5)
        out["telemetry_after"] = telemetry()
        return out
    finally:
        torch.cuda.synchronize()
        production.close()
        prior.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=[1,128,1024,4096,30801,34457,31222,34878,75626])
    parser.add_argument("--chunks", nargs="+", type=int, default=[1024,2048,4096,8192])
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(702026)
    libs, r = Libraries(), rotation()
    if not torch.equal(r@r,torch.eye(256,device="cuda",dtype=torch.float64)):
        raise ValueError("canonical FP64 rotation must be orthogonal")
    ft = bind("build-volta-rework/libft.so", [("probe_fp32", [P]*4+[I]*3+[P,P], I),("ft_pack",[P,P,I,I,P],I)])
    ft_validation=validate_ft(ft)
    with args.model.open("rb") as f: digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779":
        raise ValueError("fixed public Ref2VA required")
    out = dict(environment=environment(), model_sha256=digest, ft_validation=ft_validation,results=[],
        library_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("build-volta-rework").glob("*.so")})
    with safe_open(str(args.model), framework="pt", device="cpu") as model:
        for name, (n,k) in MATRICES.items():
            stem = "blocks.0."+STEMS[name]
            w = model.get_tensor(stem+".weight").cuda()
            scale = model.get_tensor(stem+".weight_scale").flatten().cuda()
            bias = model.get_tensor(stem+".bias").bfloat16().cuda() if stem+".bias" in model.keys() else None
            for m in args.rows:
                # BF16 grid prevents accidental half-underflow in the timing fixture; natural and real admission are separate.
                x = inputs(m,k).bfloat16().float()
                for chunk in args.chunks:
                    if m in {31222,34878} and chunk != 4096: continue
                    if m < chunk and chunk != min(args.chunks): continue
                    for bf16 in ([False, True] if args.bf16 else [False]):
                        live_before=torch.cuda.memory_allocated()
                        result = benchmark(libs, ft, x.bfloat16() if bf16 else x, w, scale, bias, name, chunk, r)
                        live_after=torch.cuda.memory_allocated()
                        result["live_allocation_delta_bytes"]=live_after-live_before
                        if live_before!=live_after:raise RuntimeError("comparison retains a case allocation after completion")
                        out["results"].append(result)
                        save(args.output, out)
                        print(name, m, chunk, bf16, result["qualified"], result["status"], flush=True)
                del x
            del w, scale, bias
            torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode(): main()
