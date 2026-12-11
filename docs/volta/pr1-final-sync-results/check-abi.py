#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'abi'
OUT.mkdir(exist_ok=True)
results=[]
env=dict(os.environ,PATH='/usr/local/cuda-12.9/bin:/usr/bin:/bin')
for name,kind in [('base','modern'),('candidate','modern'),('candidate','sm70')]:
 source=ROOT/name;build=source/('build-'+kind);install=source/('install-'+kind)
 header=(install/'include/h3/engine.h').read_text()
 declarations=sorted(re.findall(r'H3_API[^;]*?\b(h3_\w+)\s*\(',header))
 raw=subprocess.check_output(['nm','-D','--defined-only',str(install/'lib/libh3.so')],text=True)
 exports=sorted(line.split()[-1] for line in raw.splitlines() if line.split()[-1].startswith('h3_'))
 if declarations!=exports:raise RuntimeError((name,kind,'exports differ',declarations,exports))
 record={'name':name,'kind':kind,'declarations':declarations,'exports':exports,
   'libh3_sha256':hashlib.sha256((install/'lib/libh3.so').read_bytes()).hexdigest(),
   'libtela_alias':os.readlink(install/'lib/libtela.so'),'consumers':{}}
 for library in ['h3','tela']:
  binary=OUT/(name+'-'+kind+'-'+library)
  command=['gcc','-std=c11','-Wall','-Wextra','-Werror','-I'+str(install/'include'),str(ROOT/'abi.c'),
    '-L'+str(install/'lib'),'-Wl,-rpath,'+str(install/'lib'),'-l'+library,'-o',str(binary)]
  subprocess.run(command,check=True,capture_output=True)
  p=subprocess.run(['flock','/tmp/tela-volta-phase2a.lock',str(binary)],capture_output=True,text=True,env=env)
  if p.returncode:raise RuntimeError((name,kind,library,p.stdout,p.stderr))
  record['consumers'][library]={'command':command,'result':json.loads(p.stdout),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
 obj=OUT/(name+'-'+kind+'-static.o');binary=OUT/(name+'-'+kind+'-static')
 subprocess.run(['gcc','-std=c11','-Wall','-Wextra','-Werror','-DH3_STATIC','-I'+str(source/'native/include'),
    '-c',str(ROOT/'abi.c'),'-o',str(obj)],check=True,capture_output=True)
 command=['g++-14',str(obj),'-Wl,--start-group',*map(str,sorted(build.glob('*.a'))),'-Wl,--end-group',
    '-L/usr/local/cuda-12.9/lib64','-Wl,-rpath,/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-lcuda','-ldl','-pthread','-o',str(binary)]
 subprocess.run(command,check=True,capture_output=True)
 p=subprocess.run(['flock','/tmp/tela-volta-phase2a.lock',str(binary)],capture_output=True,text=True,env=env)
 if p.returncode:raise RuntimeError((name,kind,'static',p.stdout,p.stderr))
 record['consumers']['static']={'command':command,'result':json.loads(p.stdout),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
 record['sm70_cubins']=subprocess.check_output(['cuobjdump','-lelf',str(install/'bin/tela')],env=env,text=True).splitlines() if kind=='sm70' else None
 record['installed_licenses']=[str(p.relative_to(install)) for p in (install/'share/tela/licenses').glob('*')]
 results.append(record)
 (ROOT/'abi.json').write_text(json.dumps(results,indent=2)+'\n')
 print(name,kind,'PASS',len(exports),record['consumers']['h3']['result'],flush=True)
assert all(r['consumers']['h3']['result']==results[0]['consumers']['h3']['result'] for r in results)
