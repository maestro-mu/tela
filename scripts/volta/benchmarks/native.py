"""ctypes boundary for the isolated CUDA 12.9/C++20 probe."""

import ctypes as C
from pathlib import Path

import torch


def library(path):
    lib = C.CDLL(str(Path(path).resolve()))
    lib.volta_error.restype = C.c_char_p
    lib.volta_plan.argtypes = [C.c_int] * 4
    lib.volta_plan.restype = C.c_void_p
    lib.volta_destroy.argtypes = [C.c_void_p]
    lib.volta_algorithm.argtypes = [C.c_void_p]
    lib.volta_gemm.argtypes = [C.c_void_p] * 6
    lib.volta_foundation.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
    return lib


class Plan:
    def __init__(self, lib, m, n, k, stride):
        self.lib = lib
        self.handle = lib.volta_plan(m, n, k, stride)
        if not self.handle:
            raise RuntimeError(lib.volta_error().decode())
        self.algorithm = lib.volta_algorithm(self.handle)
        if self.algorithm < 0:
            self.close()
            raise RuntimeError(lib.volta_error().decode())

    def close(self):
        if self.handle:
            self.lib.volta_destroy(self.handle)
            self.handle = None

    def run(self, x, w, y, workspace):
        status = self.lib.volta_gemm(self.handle, x.data_ptr(), w.data_ptr(), y.data_ptr(),
                                     workspace.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(self.lib.volta_error().decode())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
