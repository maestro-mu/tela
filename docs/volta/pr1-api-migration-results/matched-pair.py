#!/usr/bin/env python3
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'matched-pair';OUT.mkdir(exist_ok=True)
OLD=Path('/home/mune/tela-pr1-final-sync/candidate')
NEW=ROOT/'candidate'
ENV=dict(os.environ,PATH='/usr/local/cuda-12.9/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin')
ENV.pop('LD_PRELOAD',None)
completed=json.loads((ROOT/'runs.json').read_text())
assert completed['status']=='complete'
assert all(r['exit_code']==0 or (r['label'] in ('base-modern-spills','candidate-modern-spills') and r['exit_code']==1) for r in completed['runs'])
assert all(x['exit_code']==0 for x in json.loads((ROOT/'aux-results.json').read_text()))
assert (ROOT/'packaging.json').exists()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(16*1024*1024),b''):h.update(data)
    return h.hexdigest()
def text_section(path):
    data=Path(path).read_bytes()
    assert data[:6]==b'\x7fELF\x02\x01'
    offset=struct.unpack_from('<Q',data,40)[0]
    entsize,count,strings=struct.unpack_from('<HHH',data,58)
    section=lambda i:struct.unpack_from('<IIQQQQIIQQ',data,offset+i*entsize)
    s=section(strings);names=data[s[4]:s[4]+s[5]]
    result={}
    for i in range(count):
        h=section(i);name=names[h[0]:].split(b'\0',1)[0].decode()
        if name in ('.text','.rodata'):result[name]=hashlib.sha256(data[h[4]:h[4]+h[5]]).hexdigest()
    return result

# The historical installed program is tied to the previously recorded build
# plus identical executable code/constant sections; install changes RUNPATH.
historical=json.loads(Path('/home/mune/tela-pr1-final-sync/final-source-identity.json').read_text())
old_record=next(x for x in historical['binaries']['candidate-sm70'] if x['path']=='candidate/build-sm70/tela')
old_build=OLD/'build-sm70/tela';old_bin=OLD/'install-sm70/bin/tela';new_bin=NEW/'install-sm70/bin/tela'
assert sha(old_build)==old_record['sha256']
assert text_section(old_build)==text_section(old_bin)
profile=NEW/'scripts/profile_mem.py'
assert sha(profile)==sha(OLD/'scripts/profile_mem.py')
models=Path('/home/mune/ComfyUI/models')
expected=json.loads((ROOT/'model-identity.json').read_text())
model_files=[models/p for p in expected]
base_command=json.loads((ROOT/'logs/cli-memory.json').read_text())['command']
prompt=NEW/'native/tests/fixtures/volta_t2va.txt'
assert sha(prompt)==sha(OLD/'native/tests/fixtures/volta_t2va.txt')
warm_files={profile,prompt,old_bin,new_bin,Path('/usr/bin/ffmpeg'),Path('/usr/bin/ffprobe')}
for program in [old_bin,new_bin,Path('/usr/bin/ffmpeg'),Path('/usr/bin/ffprobe')]:
    p=subprocess.run(['ldd',program],env=ENV,capture_output=True,text=True,check=True)
    warm_files.update(Path(x) for x in re.findall(r'=> (/\S+)',p.stdout))
    warm_files.update(Path(line.split()[0]) for line in p.stdout.splitlines() if line.strip().startswith('/'))
for prefix in [OLD/'install-sm70',NEW/'install-sm70']:
    warm_files.update(p for p in (prefix/'assets').rglob('*') if p.is_file())
    warm_files.update(p for p in (prefix/'presets').rglob('*') if p.is_file())

manifest={'status':'running','order':['old','new'],'additional_pairs_allowed':0,
 'reason':'First fresh media is exact, but historical latency comparison has unmatched read I/O/cache. One predeclared old-to-new pair resolves the requested latency check without changing inference or searching optimizations.',
 'old_sha':'1c02110bad18a7e6bd49c61b697b4c7642a7779b','new_sha':'6b3d9166bce353e1746ba210826c9a701accc5b6',
 'profile_mem_sha256':sha(profile),'old_historical_build_binary_sha256':sha(old_build),
 'old_build_and_install_code_sections_equal':True,'old_build_sections':text_section(old_build),
 'old_installed_binary_sha256':sha(old_bin),'new_installed_binary_sha256':sha(new_bin),'prompt_sha256':sha(prompt),
 'cache_method':'Warm the same known binaries/shared libraries/tokenizers/presets and stream/hash the exact four model files before EACH run. Existing fincore verifies model residency after prewarm. No drop_caches/tool installation/clock change. No concurrent task build or sanitizer.',
 'prewarmed_auxiliary_files':[str(p) for p in sorted(warm_files)],'runs':[]}
def save():(ROOT/'matched-pair.json').write_text(json.dumps(manifest,indent=2)+'\n')
save()
with open('/tmp/tela-volta-phase2a.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for name,binary in [('old',old_bin),('new',new_bin)]:
        case={'name':name,'start_jst':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()}
        before=json.loads(subprocess.check_output(['fincore','--json','--bytes','--output','FILE,SIZE,RES',*map(str,model_files)],text=True))
        case['residency_before_prewarm']=before
        start=time.monotonic()
        buffer=bytearray(16*1024*1024)
        for path in sorted(warm_files):
            with path.open('rb') as f:
                while f.readinto(buffer):pass
        case['models']={}
        for path in model_files:
            digest=sha(path);rel=str(path.relative_to(models))
            assert digest==expected[rel]['sha256'],rel
            case['models'][rel]={'sha256':digest,'bytes':path.stat().st_size}
        case['prewarm_s']=time.monotonic()-start
        resident=json.loads(subprocess.check_output(['fincore','--json','--bytes','--output','FILE,SIZE,RES',*map(str,model_files)],text=True))
        case['residency_after_prewarm']=resident
        assert all(int(x['res'])>=int(x['size']) for x in resident['fincore']),resident
        case['all_model_pages_resident_before_run']=True
        case['gpu_before']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader'],text=True).strip()
        case['host_load_before']=list(os.getloadavg())
        command=list(base_command);command[0]=str(binary);command[command.index('-o')+1]=str(OUT/(name+'.mp4'))
        args=['python3',str(profile),'--repeat','1','--max-vram-leak-mb','0','--max-swap-mb','0','--forbid-nonzero','--forbid-oom','--forbid-orphans',
              '--json',str(OUT/(name+'-memory.json')),'--',*command]
        case['command']=args;manifest['runs'].append(case);save()
        print('START matched',name,flush=True)
        with (OUT/(name+'.log')).open('w') as f:
            p=subprocess.run(args,cwd=NEW,env=ENV,stdout=f,stderr=subprocess.STDOUT)
        case['exit_code']=p.returncode
        case['memory']=json.loads((OUT/(name+'-memory.json')).read_text())
        log=(OUT/(name+'.log')).read_text()
        m=re.search(r'encode_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+) s=([\d.]+)',log)
        assert m,log
        a,b,c,d=map(float,m.groups());case['stages_s']={'encode':a/1000,'dit':b/1000,'decode':c/1000,'cli_interval':d}
        case['media_sha256']=sha(OUT/(name+'.mp4'));case['log_sha256']=sha(OUT/(name+'.log'))
        case['gpu_after']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader'],text=True).strip()
        save();print('END matched',name,p.returncode,case['memory']['runs'][0]['wall_s'],flush=True)
        assert p.returncode==0 and case['memory']['passed']
        assert case['media_sha256']==sha(NEW/'outputs/native-cli.mp4')
manifest['status']='complete'
a,b=[x['memory']['runs'][0] for x in manifest['runs']]
manifest['wall_delta_s']=b['wall_s']-a['wall_s'];manifest['wall_delta_percent']=100*(b['wall_s']/a['wall_s']-1)
manifest['interpretation']='One predeclared pair only; no statistical or causal claim and no post-hoc tolerance. First unmatched sample remains separately reported.'
save();print('matched pair complete',manifest['wall_delta_s'],manifest['wall_delta_percent'],flush=True)
