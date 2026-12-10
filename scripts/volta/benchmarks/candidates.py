"""Isolated C ABI bindings; external implementation stays in its separate checkout."""
import ctypes as C
from pathlib import Path

import torch

from native import Plan, library


def pointer(tensor):
    return tensor.data_ptr() if tensor is not None else 0


def stream():
    return torch.cuda.current_stream().cuda_stream


def bind(path, declarations):
    lib = C.CDLL(str(Path(path).resolve()))
    for name, args, result in declarations:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


P, I, Z = C.c_void_p, C.c_int, C.c_size_t


class Libraries:
    def __init__(self):
        self.prior = bind("build-volta-prior/libprior.so", [
            ("prior_error", [], C.c_char_p), ("prior_create", [], P), ("prior_destroy", [P], None),
            ("prior_weight", [P]*4+[I]*3+[P,Z,P], I),
            ("prior_run", [P]*3+[I]*3+[P,Z,P], I),
            ("prior_attention", [P]*5+[I]*8+[P], I),
            ("prior_norm", [P]*3+[I]*3+[C.c_float,P], I),
            ("prior_prepare", [P]*7+[I]*3+[P], I)])
        self.candidate = bind("build-volta-prior/libcandidate.so", [
            ("candidate_norm", [P]*3+[I]*3+[C.c_float,P], I),
            ("candidate_prepare", [P]*3+[I]*4+[P], I),
            ("candidate_weight", [P,P,Z,P], I),
            ("candidate_finish", [P]*6+[I]*3+[P], I)])
        self.baseline = bind("build-volta-prior/libbaseline.so", [
            ("baseline_error", [], C.c_char_p), ("baseline_bytes", [I]*3, Z),
            ("baseline_run", [P]*6+[I]*3+[P,Z,P], I)])
        self.gemm = library("build-volta-probe/libprobe.so")

    def check(self, status, family="candidate"):
        if status:
            lib = getattr(self, family)
            detail = getattr(lib, family+"_error")().decode() if family != "candidate" else str(status)
            raise RuntimeError(f"{family}: {detail}")

    def prepare(self, x, half, exponent, rotate):
        self.check(self.candidate.candidate_prepare(pointer(x), pointer(half), pointer(exponent),
            x.shape[0], x.shape[1], int(x.dtype == torch.bfloat16), int(rotate), stream()))


class Projection:
    def __init__(self, libs, x, w, scale, bias, chunk=4096):
        self.libs, self.x, self.w, self.scale, self.bias = libs, x, w, scale, bias
        self.m, self.k = x.shape
        self.n = w.shape[0]
        self.chunk = min(chunk, self.m)
        self.half = torch.empty(self.chunk, self.k, device="cuda", dtype=torch.float16)
        self.exponent = torch.empty(self.chunk, device="cuda", dtype=torch.int32)
        self.whalf = torch.empty_like(w, dtype=torch.float16)
        self.wexp = torch.empty(self.n, device="cuda", dtype=torch.int32) if scale is None else None
        self.y = torch.empty(self.m, self.n, device="cuda", dtype=torch.float32)
        self.ybf = self.y.view(torch.bfloat16).flatten()[:self.m*self.n].view(self.m,self.n)
        self.product = torch.empty(self.chunk, self.n, device="cuda", dtype=torch.float32)
        self.workspace = torch.empty(32*1024**2, device="cuda", dtype=torch.uint8)
        self.storage = torch.empty(2*w.numel()+12*self.n+1024, device="cuda", dtype=torch.uint8)
        self.scratch = torch.empty(2*self.chunk*self.k+4*self.chunk+32*1024**2+1024,
                                   device="cuda", dtype=torch.uint8)
        self.handle = libs.prior.prior_create()
        self.plans = {}
        if not self.handle:
            raise RuntimeError(libs.prior.prior_error().decode())
        try:
            for m in {self.chunk,self.m%self.chunk}-{0}:
                self.plans[m]=Plan(libs.gemm,m,self.n,self.k,self.k)
            self.prepare_weight()
            self.snapshot()
        except BaseException:
            self.close()
            raise

    def close(self):
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()
        if self.handle:
            self.libs.prior.prior_destroy(self.handle)
            self.handle=None

    def prepare_weight(self):
        if self.scale is None:
            self.libs.prepare(self.w,self.whalf,self.wexp,False)
        else:
            self.libs.check(self.libs.candidate.candidate_weight(pointer(self.w),pointer(self.whalf),self.w.numel(),stream()))

    def snapshot(self):
        self.libs.check(self.libs.prior.prior_weight(self.handle,pointer(self.w),pointer(self.scale),pointer(self.bias),
            self.n,self.k,int(self.scale is None),pointer(self.storage),self.storage.numel(),stream()),"prior")

    def prior(self, cold=False):
        if cold:
            self.snapshot()
        self.libs.check(self.libs.prior.prior_run(self.handle,pointer(self.x),pointer(self.y),self.m,self.chunk,
            int(self.x.dtype == torch.bfloat16),pointer(self.scratch),self.scratch.numel(),stream()),"prior")
        return self.y

    def prepare_chunk(self, offset):
        rows=min(self.chunk,self.m-offset)
        self.libs.prepare(self.x[offset:offset+rows],self.half[:rows],self.exponent[:rows],self.scale is not None)
        return rows

    def run(self, cold=False, output_bf16=False):
        if cold:
            self.prepare_weight()
        for offset in range(0,self.m,self.chunk):
            rows=self.prepare_chunk(offset)
            self.plans[rows].run(self.half[:rows],self.whalf,self.product[:rows],self.workspace)
            output = self.ybf if output_bf16 else self.y
            self.libs.check(self.libs.candidate.candidate_finish(pointer(self.product),pointer(output[offset:]),
                pointer(self.exponent),pointer(self.wexp),pointer(self.scale),pointer(self.bias),
                rows,self.n,int(output_bf16),stream()))
        return self.ybf if output_bf16 else self.y

    def gemm_only(self):
        # Every row executes; each chunk reuses the same prepared X values, with its actual tail size.
        for offset in range(0,self.m,self.chunk):
            rows=min(self.chunk,self.m-offset)
            self.plans[rows].run(self.half[:rows],self.whalf,self.product[:rows],self.workspace)

    def activation_only(self):
        for offset in range(0,self.m,self.chunk):
            self.prepare_chunk(offset)

    def epilogue_only(self):
        for offset in range(0,self.m,self.chunk):
            rows=min(self.chunk,self.m-offset)
            self.libs.check(self.libs.candidate.candidate_finish(pointer(self.product),pointer(self.y[offset:]),
                pointer(self.exponent),pointer(self.wexp),pointer(self.scale),pointer(self.bias),rows,self.n,0,stream()))
