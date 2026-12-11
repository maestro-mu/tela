#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'candidate'
BUILD=SOURCE/'build-sm70'
OUT=ROOT/'mutants';OUT.mkdir(exist_ok=True)
ENV=dict(os.environ,PATH='/usr/local/cuda-12.9/bin:/usr/bin:/bin')
records=[]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def commands(target):
    return subprocess.check_output(['ninja','-t','commands',target],cwd=BUILD,env=ENV,text=True).splitlines()
def execute(args,cwd=BUILD,env=ENV):
    p=subprocess.run(list(map(str,args)),cwd=cwd,env=env,capture_output=True,text=True)
    if p.returncode:raise RuntimeError((args,p.returncode,p.stdout,p.stderr))
    return p.stdout+p.stderr
def one(name,path,old,new,program,expected):
    out=OUT/name;out.mkdir(exist_ok=True)
    original=SOURCE/path
    text=original.read_text();assert text.count(old)==1,(name,text.count(old))
    mutant=out/original.name;mutant.write_text(text.replace(old,new,1))
    object_name='CMakeFiles/'+('tela_volta_pipeline' if name=='packed-control' else 'tela')+'.dir/'+path.removeprefix('native/')+'.o'
    lines=commands(object_name)
    line=next(x for x in reversed(lines) if str(original) in x and ' -c ' in x)
    args=shlex.split(line)
    obj=out/(original.name+'.o')
    args[args.index('-o')+1]=str(obj);args[args.index('-c')+1]=str(mutant)
    if '-MF' in args:args[args.index('-MF')+1]=str(out/'mutant.d')
    if '-MT' in args:args[args.index('-MT')+1]=str(obj)
    compile_log=execute(args)
    (out/'compile.log').write_text(compile_log)
    link=shlex.split(commands('libtela.so')[-1])
    start=next(i for i,x in enumerate(link) if x.endswith('/g++-14'))
    end=link.index('&&',start) if '&&' in link[start:] else len(link)
    link=link[start:end];link[link.index('-o')+1]=str(out/'libtela.so')
    if name=='packed-control':
        archive=out/'libtela_volta_pipeline.a';shutil.copy2(BUILD/archive.name,archive)
        execute(['ar','r',archive,obj])
        archive_index=next(i for i,x in enumerate(link) if Path(x).name==archive.name)
        link[archive_index]=str(archive)
    else:
        assert object_name in link,object_name
        link[link.index(object_name)]=str(obj)
    (out/'link.log').write_text(execute(link))
    runtime=dict(ENV,LD_LIBRARY_PATH=str(out)+':'+str(BUILD))
    resolved=execute(['ldd',program[0]],env=runtime)
    assert 'libtela.so => '+str(out/'libtela.so') in resolved,resolved
    (out/'ldd.log').write_text(resolved)
    start=time.monotonic()
    p=subprocess.run(['flock','/tmp/tela-volta-phase2a.lock',*map(str,program)],cwd=SOURCE,env=runtime,capture_output=True,text=True)
    output=p.stdout+p.stderr;(out/'test.log').write_text(output)
    record={'id':name,'source_path':path,'original_source_sha256':digest(original),'mutant_source_sha256':digest(mutant),
       'mutation':{'before':old,'after':new},'compile_command':args,'link_command':link,'compile_exit':0,'link_exit':0,
       'original_library_sha256':digest(BUILD/'libtela.so'),'mutant_library_sha256':digest(out/'libtela.so'),
       'test_command':list(map(str,program)),'test_binary_sha256':digest(program[0]),'exit_code':p.returncode,
       'expected_assertion':expected,'detected':p.returncode!=0 and expected in output,'wall_s':time.monotonic()-start,
       'test_log_sha256':digest(out/'test.log'),'runtime_library_verified':True}
    records.append(record)
    (ROOT/'mutations.json').write_text(json.dumps(records,indent=2)+'\n')
    print(name,record['detected'],p.returncode,flush=True)
    assert record['detected'],output

model='/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
models='/home/mune/ComfyUI/models'
prompt=SOURCE/'native/tests/fixtures/volta_t2va.txt'
fixture='/home/mune/tela-phase3a/build-phase3a/reference/tensors/inputs.safetensors'
initial=digest(BUILD/'libtela.so')
one('packed-control','native/src/models/h3/pipeline_dense.cpp','!request.control_latent.empty() || ','',
    [BUILD/'test_volta_pipeline',model,models,prompt,OUT/'packed-request',fixture,'--request-only'],
    'packed ControlNet is refused before sampling or publication')
one('control-capability','native/src/engine/engine.cpp',
    '    validate_control(next, primary_spec, true);\n    if (target->validate) target->validate(next);\n    resolved_up =',
    '    if (target->validate) target->validate(next);\n    resolved_up =',
    [ROOT/'api-admission',model,models,prompt],'ControlNet is not supported by SM70')
assert digest(BUILD/'libtela.so')==initial
