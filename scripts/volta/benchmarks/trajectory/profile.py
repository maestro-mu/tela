#!/usr/bin/env python3
"""Existing CUPTI/Kineto capture of one real full 50-block native step with streamed weights."""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profile_stream import union,covered
from compare import digest


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,default=Path('build-phase3a'))
 p.add_argument('--model',type=Path,required=True)
 p.add_argument('--fixture',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--source',type=int,default=2)
 p.add_argument('--analyze-only',action='store_true',help='recompute metadata from the existing local raw CUPTI trace')
 args=p.parse_args()
 args.output.parent.mkdir(parents=True,exist_ok=True)
 library=args.build/'libtrajectory.so'
 command=['tela-volta-trajectory',str(args.model),str(args.fixture),str(args.output), '1','47','1','0','0',str(args.source)]
 trace=args.output.with_suffix('.trace.json')
 if not args.analyze_only:
  lib=C.CDLL(str(library))
  lib.main.argtypes=[C.c_int,C.POINTER(C.c_char_p)]
  lib.main.restype=C.c_int
  argv=(C.c_char_p*len(command))(*(x.encode() for x in command))
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
   code=lib.main(len(command),argv)
  if code:raise RuntimeError('native full-step profiler call failed')
  profiler.export_chrome_trace(str(trace))
 events=json.loads(trace.read_text())['traceEvents']
 kernels=[e for e in events if e.get('cat')=='kernel']
 starts=[e['ts'] for e in kernels if 'patchify_kernel' in e.get('name','')]
 if not starts:raise RuntimeError('no native embedding boundary in CUPTI trace')
 cutoff=min(starts)
 steady=[e for e in events if e.get('cat')=='gpu_memcpy' and 'HtoD' in e.get('name','') and e['ts']>=cutoff]
 copy_streams={e['args']['stream'] for e in steady if int(e.get('args',{}).get('bytes',0))>=16*1024*1024}
 copies=[e for e in steady if e.get('args',{}).get('stream') in copy_streams]
 if not copies:raise RuntimeError('no large native streamed-weight H2D in CUPTI trace')
 dma=union([(e['ts'],e['ts']+e['dur']) for e in copies])
 spans=union([(e['ts'],e['ts']+e['dur']) for e in kernels if e['ts']>=cutoff])
 copy_us=sum(b-a for a,b in dma)
 overlap=covered(dma,spans)
 correlations={e.get('args',{}).get('correlation') for e in copies}-{None}
 calls=[e for e in events if e.get('cat')=='cuda_runtime' and e.get('args',{}).get('correlation') in correlations]
 total_bytes=sum(int(e.get('args',{}).get('bytes',0)) for e in copies)
 initial=[e for e in events if e.get('cat')=='gpu_memcpy' and 'HtoD' in e.get('name','') and e['ts']<cutoff]
 initial_spans=union([(e['ts'],e['ts']+e['dur']) for e in initial])
 exports=[e for e in events if e.get('cat')=='gpu_memcpy' and 'DtoH' in e.get('name','') and e['ts']>=cutoff]
 last_kernel=max(e['ts']+e['dur'] for e in kernels)
 drain=[e for e in events if e.get('cat')=='cuda_runtime' and 'Synchronize' in e.get('name','') and e['ts']>=last_kernel]
 result=dict(command=command,checkpoint_sha256=digest(args.model),input_sha256=digest(args.fixture/'inputs.safetensors'),library_sha256=digest(library),
   source=args.source,steps=1,blocks=50,kernel_count=len(kernels),stream_h2d_count=len(copies),stream_h2d_bytes=total_bytes,
   stream_h2d_ms=copy_us/1000,h2d_overlap_ms=overlap/1000,h2d_unhidden_ms=(copy_us-overlap)/1000,overlap_fraction=overlap/copy_us,
   h2d_gbs=total_bytes/(copy_us*1000),host_copy_api_ms=sum(e['dur'] for e in calls)/1000,trace_sha256=digest(trace),trace_bytes=trace.stat().st_size,
   copy_streams=sorted(copy_streams),scope='CUPTI intersection of all H2D on Ring copy streams identified by large weight transfers after first patchify; includes small chunks/headers, excludes initial upload and compute-stream input/noise; not a latency speedup ratio')
 result.update(steady_kernel_union_ms=sum(b-a for a,b in spans)/1000,
   initial_all_h2d_bytes=sum(int(e.get('args',{}).get('bytes',0)) for e in initial),initial_all_h2d_union_ms=sum(b-a for a,b in initial_spans)/1000,
   export_d2h_ms=sum(e['dur'] for e in exports)/1000,post_last_kernel_sync_api_ms=sum(e['dur'] for e in drain)/1000,
   outputs={name:digest(args.output/name) for name in ['prediction-0.safetensors','latent-0.safetensors']},
   copy_intervals=[dict(start_after_embed_ms=(e['ts']-cutoff)/1000,duration_ms=e['dur']/1000,
     kernel_overlap_ms=covered([(e['ts'],e['ts']+e['dur'])],spans)/1000,bytes=int(e['args'].get('bytes',0))) for e in copies])
 if args.analyze_only:
  log=args.output.with_suffix('.log')
  body=log.read_text() if log.exists() else ''
  at=body.find('{\n  "arena_bytes"')
  if at>=0:
   result['native_summary']=json.JSONDecoder().raw_decode(body[at:])[0]
 args.output.with_suffix('.cupti.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps(result),flush=True)


if __name__=='__main__':main()
