#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT=Path(__file__).resolve().parent
BUILD=ROOT/'candidate/build-sm70'
CASES={
 'latent_upscaler':('models/h3/pipeline_dense.cpp','o.latent_upscaler.active() || ','','unsupported setting refused: latent-upscaler='),
 'stop_after_step':('models/h3/pipeline_dense.cpp','o.stop_after_step || ','','unsupported setting refused: stop-after-step='),
 'resume_step':('models/h3/pipeline_dense.cpp','o.pack.resume_step || ','','unsupported setting refused: resume-step='),
 'decode':('models/h3/pipeline_dense.cpp','!o.is_decode','false','unsupported setting refused: decode=off'),
 'audio_getter':('engine/c_api.cpp','*data = nullptr;','(void)data;','SM70 does not publish an unsupported audio latent'),
}
cache={}
for line in (BUILD/'CMakeCache.txt').read_text().splitlines():
 if '=' in line and not line.startswith(('#','//')):
  key,value=line.split('=',1);cache[key.split(':')[0]]=value
entries=json.loads((BUILD/'compile_commands.json').read_text())
records=[]
for name,(suffix,old,new,expected) in CASES.items():
 folder=ROOT/'mutations'/name;folder.mkdir(parents=True,exist_ok=True)
 entry=next(x for x in entries if x['file'].endswith(suffix) and ('/c_api.cpp' not in x['file'] or 'h3_engine.dir' in x['command']))
 source=Path(entry['file']);body=source.read_text()
 if body.count(old)!=1:raise RuntimeError((name,'anchor changed',body.count(old)))
 mutant=folder/source.name;obj=folder/'mutant.o';binary=folder/'test'
 mutant.write_text(body.replace(old,new))
 command=shlex.split(entry['command']);command[command.index(str(source))]=str(mutant);command[command.index('-o')+1]=str(obj)
 with (folder/'build.log').open('w') as log:
  subprocess.run(command,cwd=entry['directory'],stdout=log,stderr=subprocess.STDOUT,check=True)
  libraries=['h3_engine','h3_volta_pipeline','h3_volta_text','h3_volta_codecs','h3_volta_dit','h3_volta_nn','h3_volta','h3_core']
  subprocess.run([cache['CMAKE_CXX_COMPILER'],str(BUILD/'CMakeFiles/test_volta_pipeline.dir/tests/volta/pipeline.cpp.o'),str(obj),
    '-Wl,--start-group',*[str(BUILD/('lib'+x+'.a')) for x in libraries],'-Wl,--end-group',
    '-L/usr/local/cuda-12.9/lib64','-Wl,-rpath,/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-ldl','-pthread','-o',str(binary)],stdout=log,stderr=subprocess.STDOUT,check=True)
 model='/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
 command=['flock','/tmp/tela-volta-phase2a.lock',str(binary),model,'/home/mune/ComfyUI/models',
          str(ROOT/'candidate/native/tests/fixtures/volta_t2va.txt'),str(folder/'outputs'),
          '/home/mune/tela-phase3a/build-phase3a/reference/tensors/inputs.safetensors','--request-only']
 result=subprocess.run(command,cwd=ROOT/'candidate',capture_output=True,text=True)
 (folder/'run.log').write_text(result.stdout+result.stderr)
 killed=result.returncode==1 and expected in result.stderr
 records.append({'case':name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'mutant_sha256':hashlib.sha256(mutant.read_bytes()).hexdigest(),'test_binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
    'exit_code':result.returncode,'expected_assertion':expected,'killed':killed,
    'log_sha256':hashlib.sha256((folder/'run.log').read_bytes()).hexdigest()})
 (ROOT/'mutations.json').write_text(json.dumps(records,indent=2)+'\n')
 print(name,'KILLED' if killed else 'ESCAPED',flush=True)
 if not killed:raise RuntimeError((name,'mutation escaped',result.stderr))
