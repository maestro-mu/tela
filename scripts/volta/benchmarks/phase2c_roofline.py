"""Empirical in-process canonical ceilings, with no datasheet SOL denominator."""
import ctypes as C

import torch

from candidates import bind,pointer,stream
from common import measure,telemetry


def ceilings():
    p,i,z=C.c_void_p,C.c_int,C.c_size_t
    lib=bind("build-volta-phase2c/libroofline.so",[
        ("roof_memory",[p,p,p,z,i,i,p],i),("roof_tc",[p]*4+[i]*3+[p,C.POINTER(C.c_double)],i)])
    def check(status):
        if status:raise RuntimeError("canonical ceiling CUDA failure "+str(status))
    prop=torch.cuda.get_device_properties(0)
    report=dict(telemetry_before=telemetry(),memory=[],tensor_core=[],
        unsupported=["TC_INT8","TC_FP8","TC_BF16","TC_TF32"],
        scope="canonical functions extracted from native/tests/l0/kernels_roofline.cu; same process before attention")
    x=torch.ones(512*1024**2//4,device="cuda")
    y=torch.empty(256*1024**2//4,device="cuda")
    sink=torch.zeros(prop.multi_processor_count*16,device="cuda")
    for mode,size,name in [(0,512*1024**2,"HBM_READ"),(1,256*1024**2,"HBM_COPY"),(2,256*1024**2,"HBM_D2D")]:
        fn=lambda:check(lib.roof_memory(pointer(x),pointer(y),pointer(sink),size,mode,prop.multi_processor_count*16,stream()))
        timing=measure(fn,20,30)
        traffic=size*(1 if mode==0 else 2)
        report["memory"].append(dict(name=name,timing=timing,gbs=traffic/timing["event_ms"]["median"]/1e6,traffic_bytes=traffic))
    assert bool(y.eq(1).all())
    del x,y,sink
    host=torch.ones(128*1024**2,pin_memory=True,dtype=torch.uint8)
    device=torch.empty_like(host,device="cuda")
    for name,fn in [("PCIe_H2D_pinned",lambda:device.copy_(host,non_blocking=True)),
                    ("PCIe_D2H_pinned",lambda:host.copy_(device,non_blocking=True))]:
        timing=measure(fn,10,30)
        report["memory"].append(dict(name=name,timing=timing,gbs=host.numel()/timing["event_ms"]["median"]/1e6,traffic_bytes=host.numel()))
    assert bool(host.eq(1).all())
    del host,device
    ws=torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
    for m,n,k in [(30801,21504,5376),(30801,5376,7168),(30801,28672,5376),(30801,5376,14336)]:
        a=torch.full((m,k),.01,device="cuda",dtype=torch.float16)
        b=torch.full((n,k),.01,device="cuda",dtype=torch.float16)
        out=torch.empty(m,n,device="cuda")
        values=(C.c_double*4)()
        check(lib.roof_tc(pointer(b),pointer(a),pointer(out),pointer(ws),m,n,k,stream(),values))
        assert bool(out.isfinite().all())
        report["tensor_core"].append(dict(m=m,n=n,k=k,best_us=values[0],tflops=values[1],tested_algorithms=int(values[2]),best_index=int(values[3])))
        del a,b,out
    report["telemetry_after"]=telemetry()
    torch.cuda.empty_cache()
    return report
