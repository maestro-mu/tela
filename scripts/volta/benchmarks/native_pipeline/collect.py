#!/usr/bin/env python3
"""Collect bounded Phase3B.2 identities/metrics after copying dedicated logs to mandarin."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

START='0242d9abbe2f3cb4210380b27d1d98be9feea42a'


def record(path):
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=path.stat().st_size,sha256=digest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('docs/volta/benchmarks'))
    args=p.parse_args()
    work=args.work; logs=work/'logs'; out=args.output
    assert (logs/'final-verify.complete').read_text().strip()=='complete'
    out.mkdir(parents=True,exist_ok=True)
    def save(kind,value): (out/f'phase-3b.2-{kind}.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    def content(name): return (logs/name).read_text()
    def mutations(name):
        values=[json.loads(line) for line in content(name).splitlines() if line.startswith('{')]
        assert values and all(v.get('killed',v.get('detected',False)) for v in values),name
        return [{**v,'error':v.get('error','').splitlines()[-1]} for v in values]
    tracked=subprocess.check_output(['git','diff','--name-only',START,'--','native','scripts'],text=True).splitlines()
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard','native','scripts'],text=True).splitlines()
    source={str(path):record(path) for path in sorted(map(Path,set(tracked+untracked))) if path.is_file()}
    export_names=lambda path:{line.split()[-1] for line in path.read_text().splitlines() if line.split()[-1].startswith('h3_')}
    assert export_names(work/'abi-exports.txt')==export_names(work/'modern-abi-exports.txt') and len(export_names(work/'abi-exports.txt'))==20
    identity=dict(upstream_start='2a4c37f6116aa1f9122abae6b385699cd616bc7a',upstream_end='46952b79fe5d3be242ed2567910352296fda29db',
        upstream_delta='House Builder multi-render/5frame/crop gate only,14 added lines; no native source delta; not merged',start_sha=START,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope='source file hashes authoritative for measured uncommitted implementation; ending commit is in git log/report',source_files=source,
        machine=dict(host='sweet',gpu='Tesla V100-PCIE-32GB',driver='580.196.07',cuda='12.9',compiler='GCC14',lock='/tmp/tela-volta-phase2a.lock'),
        model_and_binary_sha256=content('binary-model-sha256.txt').splitlines(),frozen_binary_sha256=content('binary-frozen-sha256.txt').splitlines(),
        fixture=dict(prompt=record(work/'toy-boat.txt'),seed=702026,width=640,height=1152,frames=141,fps=24,
          sampler='LCM/simple8, CFG1, Dense, shift12/3',input_sha256='66a656b6d9bfc394c8929aef4e382464295f9e121eef18ab368d8abf8fe4cbed',
          dit_sha256='267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2',
          video_vae_sha256='7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522',
          audio_vae_sha256='8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48',
          initial_native_video_sha256='e19ea84dd8509f1bb4eca708760735146a5d5b64645e28c859edc502d2211e91',
          initial_native_audio_sha256='6b0f95ef30f637248b25e4b8dcdac6247ba6ce1c5b98d5c26f3b09ccd3dbc784'),
        abi=dict(version=5,exports=(work/'abi-exports.txt').read_text().splitlines(),c_consumer=content('abi-c-consumer.log').strip(),
                 same_20_export_names_as_modern=True,public_struct_change=False),
        dependencies=[line.strip().split(' => ')[0] for line in (work/'dependencies.txt').read_text().splitlines() if ' => ' in line],
        canonical_loras_expected_root=content('canonical-lora-inventory.txt').splitlines(),
        log_hashes={x.name:record(x) for x in sorted(logs.glob('*.log'))})
    save('identity',identity)
    profile=json.loads(content('final-api-memory.json'))
    assert profile['passed'] and len(profile['runs'])==2
    lines=[]
    for line in content('final-api.log').splitlines():
        if line.startswith('repeat='):
            lines.append({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',line)})
    assert len(lines)==4 and content('final-api.log').count('volta_pipeline ok')==2
    final_clips=[line for line in content('frozen-cli.log').splitlines() if line.startswith('clip i=')]
    assert len(final_clips)==1
    final_stages={k:float(v) for k,v in re.findall(r'(encode_ms|sample_ms|decode_ms|s)=([\d.]+)',final_clips[0])}
    assert len(final_stages)==4 and all(value>0 for value in final_stages.values())
    final_stages['output']=re.search(r'out=(\S+)',final_clips[0])[1]
    performance=dict(frozen_cli_stages=final_stages,cli=dict(process_wall_s=451.50,clip_render_and_mux_s=450.978726,encode_ms=3904.321455,
        sample_ms=413192.071316,decode_ms=32257.356739,max_rss_kib=20472788,major_faults=9),
        cli_source_log=record(logs/'native-cli.log'),final_api_renders=lines,final_api_profile=profile,
        first_api_profile=json.loads((work/'initial-api-memory.json').read_text()),
        frozen_cli_profile=json.loads(content('frozen-cli-memory.json')),component_profiles={name:json.loads(content(f'profile-{name}.json')) for name in ['text','video','audio']},
        scope='CLI process wall includes load/configure/mux/cleanup. Final API wall_ms stops at h3_render return; mux_ms separate. Each profile process has two full renders+cancel/cap/ownership checks. Warm OS cache, not cold disk. No same-quality2x claim.',
        not_measured=['stage NVML/pinned high-water','separate cold disk load','per-stage H2D bytes/unhidden waits','TE partial residency','margin0.5/1/2GiB sweep','full158f/text512/high','new same-condition Comfy full generation'])
    save('performance',performance)
    for name,count in [('ctest-frozen.log',10),('asan.log',10),('cpu-modern.log',54)]:
        text=content(name)
        assert f'100% tests passed, 0 tests failed out of {count}' in text and '***Skipped' not in text,name
    cpu_asan=content('asan-cpu-modern.log')
    assert 'alloc-dealloc-mismatch' not in cpu_asan and 'runtime error:' not in cpu_asan
    assert cpu_asan.count('SUMMARY: AddressSanitizer: 300 byte(s) leaked in 2 allocation(s).')==10
    assert 'libcuda.so.1' in cpu_asan and '300 byte(s) leaked' in content('wsl-driver-probe.log')
    cpu_asan_summary=[line for line in cpu_asan.splitlines() if re.search(r'Test\s+#|tests passed|The following tests FAILED| - .*\(Failed\)',line)]
    race=content('racecheck.log')
    assert race.count('PASS  ')==14 and 'FAIL ' not in race and 'SKIP ' not in race
    for name in ['component','a16','integration','trajectory','video_ops','text']:
        text=content(f'memcheck-{name}.log')
        assert 'ERROR SUMMARY: 0 errors' in text and f'volta_{name} ok' in text,name
    negative=json.loads(content('negative-summary.json'))
    assert len(negative)==11 and all(x['passed'] for x in negative)
    for name,count in [('python-tests.log',92),('quality-tests.log',5)]:
        assert f'Ran {count} tests' in content(name) and '\nOK' in content(name),name
    for tool in ['memcheck','synccheck','racecheck']:
        text=content(f'text-final-{tool}.log')
        assert 'volta_text ok' in text and ('0 errors' in text or '0 hazards' in text),tool
    mutation={name:mutations(name) for name in ['mutation-component.log','mutation-a16.log','mutation-integration.log','mutation-trajectory.log','mutation-native-final.log','mutation-request.log','mutation-slots.log']}
    verification=dict(mutations=mutation,mutation_count=sum(map(len,mutation.values())),
        tokens=json.loads(content('tokens.json')),ctest=content('ctest-frozen.log'),asan_sm70=content('asan.log'),
        cpu_modern=content('cpu-modern.log'),asan_cpu_modern=dict(status='FAIL',passed=44,failed=10,skipped=0,reason='WSL libcuda startup leak300B in2allocations, reproduced by standalone cudaGetDeviceCount; no suppression applied',summary=cpu_asan_summary,minimal_reproducer=content('wsl-driver-probe.log').splitlines()[-18:]),
        python=content('python-tests.log'),quality_tests=content('quality-tests.log'),racecheck=content('racecheck.log'),
        memcheck={x.name:x.read_text().splitlines()[-6:] for x in logs.glob('memcheck-*.log')},
        trajectory_api=content('safety-api.log').splitlines()[-10:],
        negative=json.loads(content('negative-summary.json')),tsan_passes=content('tsan.log').count('concurrency ok'),
        final_request=content('request-final.log').splitlines()[-5:],
        sm70_spills=content('spills-frozen.log').splitlines()[-1],modern_spills=content('modern-spills.log').splitlines()[-1],
        style=content('style.log').splitlines()[:10],perf_lint=content('perf-lint.log').strip(),
        not_run=['official Sage/modern golden','dual sm86/sm89 canonical quality/performance','full-model CFG1/2 graph','official VAE fixtures','Windows/MSVC/UTF8 runtime','ref/vision/prefix/video encode/LoRA integration','new native human approval'])
    assert verification['tsan_passes']==5
    save('verification',verification)
    probes={}
    for path in sorted((work/'review').glob('*.mp4')):
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(path)],text=True))
        video=next(x for x in probe['streams'] if x['codec_type']=='video')
        audio=[x for x in probe['streams'] if x['codec_type']=='audio']
        assert video['nb_read_frames']=='141' and video['r_frame_rate']=='24/1'
        assert audio and all(x['sample_rate']=='32000' and x['channels']==2 for x in audio)
        hashes=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:v:0','-f','framemd5','-'],text=True)
        frames=[line.split(',')[-1].strip() for line in hashes.splitlines() if line and not line.startswith('#')]
        assert len(frames)==141 and all(a!=b for a,b in zip(frames,frames[1:])),path
        probes[path.name]=dict(video={k:video.get(k) for k in ['width','height','r_frame_rate','nb_read_frames','duration','pix_fmt','color_space','color_range']},
                              audio=[{k:x.get(k) for k in ['sample_rate','channels','duration','codec_name']} for x in audio],all_adjacent_decoded_frames_differ=True)
    media={str(x.relative_to(work/'review')):record(x) for x in sorted((work/'review').iterdir()) if x.is_file()}
    save('media',dict(probes=probes,root=str((work/'review').resolve()),artifacts=media,
         scope='new native pending human review; original volume. Same-latent raw WAVs separate from AAC-decoded full-native WAV. Raw tensors/binaries/media remain ignored, not Git.'))
    print(json.dumps(dict(source_files=len(source),media_files=len(media),mutations=verification['mutation_count'],api_renders=len(lines))))


if __name__=='__main__':main()
