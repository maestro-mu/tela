#!/usr/bin/env python3
"""Run the native fixed-input entry with exact model/input/binary/source identity and telemetry."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def telemetry():
    fields='name,driver_version,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,pstate,memory.used,memory.free'
    p=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True,capture_output=True)
    return dict(fields=fields,values=p.stdout.strip(),error=p.stderr.strip(),exit_code=p.returncode)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--fixture',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--build',type=Path,default=Path('build-phase3a'))
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--resident',type=int,default=50)
    p.add_argument('--margin',type=float,default=1.)
    p.add_argument('--graph',type=int,default=0)
    p.add_argument('--trace',type=int,default=0)
    p.add_argument('--source',type=int,default=2)
    p.add_argument('--cap',type=float,default=0.,help='optional total VRAM cap in GiB; zero uses device free memory')
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('output must be a fresh dedicated directory')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    binary=(args.build/'tela-volta-trajectory').resolve()
    command=list(map(str,[binary,args.model.resolve(),args.fixture.resolve(),args.output.resolve(),args.steps,args.resident,args.margin,args.graph,args.trace,args.source,args.cap]))
    source_paths=[*Path('native/src/models/h3').glob('trajectory.*'),*Path('native/src/models/h3').glob('dense.*'),
        *Path('native/src/models/h3').glob('checkpoint.*'),Path('native/src/core/arena.h'),Path('native/CMakeLists.txt'),
        Path('native/src/kernels/norm/adaln.cu'),Path('native/src/models/h3/kernels/dit_embed.cu'),
        Path('native/src/kernels/attn/compat/component.cpp'),Path('native/src/kernels/norm/f32.cu')]
    identity=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=command,
        checkpoint_sha256=digest(args.model),checkpoint_bytes=args.model.stat().st_size,
        input_sha256=digest(args.fixture/'inputs.safetensors'),binary_sha256=digest(binary),
        source_sha256={str(x):digest(x) for x in source_paths},status='running',telemetry_before=telemetry())
    stem=args.output.parent/args.output.name
    samples=[]
    begin=time.perf_counter()
    with stem.with_suffix('.json').open('w') as out,stem.with_suffix('.log').open('w') as err:
        process=subprocess.Popen(command,stdout=out,stderr=err)
        while process.poll() is None:
            samples.append(dict(elapsed_s=time.perf_counter()-begin,**telemetry()))
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: pass
    identity.update(exit_code=process.returncode,wall_s=time.perf_counter()-begin,status='complete' if process.returncode==0 else 'failed',telemetry_samples=samples)
    if process.returncode==0:
        summary=json.loads(stem.with_suffix('.json').read_text())
        identity['result']=summary
        identity['outputs']={x.name:dict(sha256=digest(x),bytes=x.stat().st_size) for x in args.output.glob('*.safetensors')}
        temporary=args.output/'run.json.tmp'
        temporary.write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n')
        temporary.replace(args.output/'run.json')
    else:
        stem.with_suffix('.failure.json').write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=identity['status'],wall_s=identity['wall_s'],exit_code=process.returncode)))
    return process.returncode


if __name__=='__main__':
    raise SystemExit(main())
