import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'abi';OUT.mkdir(exist_ok=True)
ENV=dict(os.environ,PATH='/usr/local/cuda-12.9/bin:/usr/bin:/bin')
results=[]
def command(args):return subprocess.check_output(list(map(str,args)),env=ENV,text=True,stderr=subprocess.STDOUT)
for name,kind in [('base','modern'),('candidate','modern'),('candidate','sm70')]:
    source=ROOT/name;build=source/('build-'+kind);install=source/('install-'+kind)
    header=(install/'include/tela/engine.h').read_text()
    declarations=sorted(re.findall(r'TELA_API[^;]*?\b(tela_\w+)\s*\(',header))
    raw=command(['nm','-D','--defined-only',install/'lib/libtela.so'])
    exports=sorted(line.split()[-1] for line in raw.splitlines())
    assert declarations==exports,(name,kind,'exports differ',declarations,exports)
    record={'name':name,'kind':kind,'declarations':declarations,'exports':exports,
       'libtela_sha256':hashlib.sha256((install/'lib/libtela.so').read_bytes()).hexdigest(),
       'header_sha256':hashlib.sha256(header.encode()).hexdigest(),'consumers':{}}
    for mode in ['shared','static']:
        binary=OUT/(name+'-'+kind+'-'+mode)
        args=['gcc','-std=c11','-pedantic','-Wall','-Wextra','-Werror','-I'+str(install/'include')]
        if mode=='shared':
            args += [ROOT/'abi.c','-L'+str(install/'lib'),'-Wl,-rpath,'+str(install/'lib'),'-ltela','-o',binary]
            command(args)
        else:
            obj=OUT/(name+'-'+kind+'-static.o')
            command([*args,'-DTELA_STATIC','-c',ROOT/'abi.c','-o',obj])
            args=['g++-14',obj,'-Wl,--start-group',*sorted(build.glob('*.a')),'-Wl,--end-group',
               '-L/usr/local/cuda-12.9/lib64','-Wl,-rpath,/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-lcuda','-ldl','-pthread','-o',binary]
            command(args)
        value=command(['flock','/tmp/tela-volta-phase2a.lock',binary])
        record['consumers'][mode]={'command':list(map(str,args)),'result':json.loads(value),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
    record['installed_files']=sorted(str(p.relative_to(install)) for p in install.rglob('*') if p.is_file())
    record['legacy_artifacts']=sorted(str(p.relative_to(install)) for p in install.rglob('*') if p.name in ('h3','h3.dll','libh3.so') or 'include/h3' in str(p))
    assert not record['legacy_artifacts']
    record['installed_licenses']=[str(p.relative_to(install)) for p in (install/'share/tela/licenses').glob('*')]
    record['sm70_cubins']=command(['cuobjdump','-lelf',install/'bin/tela']).splitlines() if kind=='sm70' else None
    results.append(record)
    (ROOT/'abi.json').write_text(json.dumps(results,indent=2)+'\n')
    print(name,kind,'PASS',len(exports),'exports',flush=True)
assert all(c['result']==results[0]['consumers']['shared']['result'] for r in results for c in r['consumers'].values())
print('all six C11 consumers, every size/alignment/offset identical',flush=True)
