#!/usr/bin/env python3
"""Publish bounded Phase 3A metadata from completed runs; never copy tensor payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def header(path):
    with path.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build-phase3a'))
    p.add_argument('--output', type=Path, default=Path('build-phase3a/public'))
    p.add_argument('--partial', action='store_true', help='allow an explicitly incomplete work-in-progress collection')
    args = p.parse_args()
    root, out = args.build, args.output
    out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (out / ('phase-3a-' + name + '.json')).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')

    ref = root / 'reference/tensors'
    identity = read(ref / 'identity.json')
    h, offset = header(ref / 'inputs.safetensors')
    with (ref / 'inputs.safetensors').open('rb') as f:
        a, b = h['sigmas']['data_offsets']
        f.seek(offset + a)
        sigmas = list(struct.unpack('<' + 'f' * ((b-a)//4), f.read(b-a)))
    recheck = [json.loads(x) for x in (root / 'refiner-reference/tensors/capture.jsonl').read_text().splitlines()]
    proof = next(x for x in recheck if x['event'] == 'refiner_recheck')
    assert proof['bit_exact'] and proof['max_abs'] == 0
    save('input', dict(identity=identity, input_tensors=h, sigmas=sigmas,
        refiner_recheck=proof, refiner_recheck_request='0f4b9074-3e5d-445a-9515-926f06722bfb',
        historical_unused_files=['text-input.safetensors', 'text-output.safetensors'],
        positive_text_source='text-reference/tensors/text-input-positive.safetensors; raw positive text regenerated and original Comfy refiner output bit-exact against actual captured positive initial-hidden',
        video=dict(shape=[1,24,42,72,40], dtype='F32', scale=1),
        audio=dict(shape=[1,32,2,235], dtype='F32', carried_scale=4, exported_scale=1),
        raw_location='sweet:/home/mune/tela-phase3a/build-phase3a; excluded from public repository'))

    captures = [json.loads(x) for x in (ref / 'capture.jsonl').read_text().splitlines()]
    forwards = [x for x in captures if x['event'] == 'forward']
    request = read(root / 'reference-request-v2.json')
    messages = dict(request['status']['messages'])
    assert request['status']['completed'] and request['status']['status_str'] == 'success' and len(forwards) == 8
    save('reference', dict(checkpoint_sha256=identity['checkpoint_sha256'], input_sha256=identity['input_sha256'],
        comfy_sha=identity['comfy_sha'], request=identity['reference_request'], forwards=forwards,
        forward_wall_s=sum(x['wall_s'] for x in forwards),
        request_wall_s=(messages['execution_success']['timestamp']-messages['execution_start']['timestamp'])/1000,
        scope='8 real DiT forwards including sparse capture hook cost; request includes TE/load/refiner; no VAE/decode; clocks not locked',
        source_capture_sha256=digest(ref / 'capture.jsonl'), request_sha256=digest(root / 'reference-request-v2.json')))

    runs = {}
    names = ['final-normal', 'final-trace', 'final-graph', 'final-stream47', 'margin-0.5', 'margin-2', 'cap-24']
    for name in names:
        path = root / name / 'run.json'
        if not path.exists():
            continue
        record = read(path)
        assert record['status'] == 'complete' and record['exit_code'] == 0
        assert record['checkpoint_sha256'] == identity['checkpoint_sha256'] and record['input_sha256'] == identity['input_sha256']
        for file, item in record['outputs'].items():
            assert digest(root / name / file) == item['sha256']
        r = record['result']
        assert r['blocks'] == 50 and r['forwards'] == (8 if name.startswith('final-') else 1)
        assert all(s['status'] == [0,0,0,0] for s in r['steps'])
        record['measured_peak_gib'] = (r['total_bytes']-r['free_peak']) / 2**30
        record['task_allocation_delta_gib'] = (r['free_before']-r['free_peak']) / 2**30
        record['minimum_free_gib'] = r['free_peak'] / 2**30
        record['event_totals_ms'] = {key: sum(s[key] for s in r['steps']) for key in
            ['embed_ms', 'blocks_ms', 'head_ms', 'sampler_ms', 'h2d_ms', 'lease_wall_ms']}
        record['run_manifest_sha256'] = digest(path)
        runs[name] = record
    for name in ['final-trace', 'final-graph', 'final-stream47']:
        assert runs[name]['outputs']['video.safetensors'] == runs['final-normal']['outputs']['video.safetensors']
        assert runs[name]['outputs']['audio.safetensors'] == runs['final-normal']['outputs']['audio.safetensors']
        for step in range(8):
            for kind in ['latent', 'prediction']:
                file = f'{kind}-{step}.safetensors'
                assert runs[name]['outputs'][file] == runs['final-normal']['outputs'][file]
    assert len({runs['final-normal']['outputs'][f'latent-{step}.safetensors']['sha256'] for step in range(8)}) == 8
    for name in ['margin-0.5', 'margin-2', 'cap-24']:
        if name in runs:
            for kind in ['latent', 'prediction']:
                file = f'{kind}-0.safetensors'
                assert runs[name]['outputs'][file] == runs['final-normal']['outputs'][file]
    save('trajectory', dict(runs=runs, all_full_runs_all_step_outputs_bit_exact=True,
        cold_scope='new process; model/input hashes read before timing, OS page cache therefore warm; load includes fixture metadata/conversion/upload; not cold SSD time',
        timing_scope='wall_ms excludes per-step tensor archive/output, load/refiner/plan; event stage sums are diagnostic and overlap, not an end-to-end sum',
        graph_scope='step0 eager warm, step1 capture, step2..7 replay; no persistent cache outside trajectory owner'))
    save('numerics', dict(trajectory=read(root/'comparison-final.json'), fixed_oracle=read(root/'oracle-final.json'),
        refiner_oracle=read(root/'refiner-oracle.json'),
        judgment='local original A16 gates pass; finite real trajectory completed; final same-checkpoint latent differences reported, no quality or official golden pass',
        historical_deferrals='Phase2C/2D raw/row/LSE failures remain approved deferrals; thresholds unchanged'))
    cupti = [read(x) for x in sorted(root.glob('cupti-source-*.cupti.json'))]
    for profile in cupti:
        for name, sha in profile.get('outputs',{}).items():
            assert sha == runs['final-normal']['outputs'][name]['sha256']
    save('streaming', dict(cupti=cupti,
        scope='one real full50-block step with exact original initial latent, 47resident,2slots; instrumented, not full8step timing',
        comparison='full8step staged result in trajectory artifact; no speedup inferred from overlap ratio'))
    memories = {name: read(root/(name+'.json')) for name in ['memory-api', 'memory-full-repeat'] if (root/(name+'.json')).exists()}
    if not args.partial:
        assert len(runs) == len(names) and len(cupti) == 2
        assert len(memories) == 2 and all(x['passed'] and not x['failures'] for x in memories.values())
    save('memory', dict(profiles=memories, cold_graph_context_reserve_bytes=20*1024**2,
        reserve_scope='first use on small API fixture; exact release compared after graph+stream warm; full fixture repeat separately profiled',
        plans={name:{k:r[k] for k in ['measured_peak_gib','task_allocation_delta_gib','minimum_free_gib']} for name,r in runs.items()},
        scope='cudaMemGetInfo sampled after plan and every step plus nvidia-smi10sec; transient peaks between samples not guaranteed captured; VRAM task allocations preplanned'))

    previous = read(Path('docs/volta/benchmarks/phase-2d-model.json'))
    standard = next(x for x in previous['practical141'] if x['cost_sensitivity'] == 'standard')
    stages = standard['stages']
    proxy_keys = ['load_configure_s','text_encode_s','input_encode_s','video_vae_s','audio_vae_s','output_s']
    proxy = {key:stages[key] for key in proxy_keys}
    measured = runs['final-normal']['result']
    dit = measured['wall_ms']/1000
    refiner = measured['refiner_ms']/1000
    old_dit = standard['total_s']-sum(proxy.values())-stages['refiner_s']
    reference_time = sum(x['wall_s'] for x in forwards)
    save('model', dict(measured_native_dit_s=dit, measured_native_refiner_s=refiner,
        phase2d_standard_dit_estimate_s=old_dit, actual_minus_phase2d_dit_s=dit-old_dit,
        phase2d_total_estimate_s=standard['total_s'], unmeasured_in_phase3a_proxy_stages_s=proxy,
        conditional_total_s=dit+refiner+sum(proxy.values()), measured_same_checkpoint_reference_dit_s=reference_time,
        diagnostic_reference_time_ratio=reference_time/dit, generated_timing=False, quality_validated=False,
        scope='replace entire old DiT/fixed-projection estimate and old refiner; retain old load/TE/VAE/output proxies separately; no double counting of native upload/output; reference includes different activation precision and hook cost; no same-quality speedup claim',
        phase2d_source_sha256=digest(Path('docs/volta/benchmarks/phase-2d-model.json'))))
    logs = {}
    for path in sorted(root.glob('*.log')):
        if path.name.startswith(('ctest','asan','memcheck','racecheck','mutation','negative','memory','spills','python','api-v3')):
            logs[path.name] = dict(sha256=digest(path), bytes=path.stat().st_size)
    verification = {}
    if not args.partial:
        for name, count in [('mutation-component.log',33), ('mutation-a16.log',13), ('mutation-integration.log',18), ('mutation-trajectory-final.log',8)]:
            records = []
            for line in (root/name).read_text().splitlines():
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if 'detected' in item or 'killed' in item:
                    records.append(item)
            assert len(records) == count and all(x.get('detected',x.get('killed',False)) for x in records)
            verification[name] = records
        negatives = read(root/'negative-fixtures-final/summary.json')
        assert len(negatives) == 11 and all(x['passed'] for x in negatives)
        verification['negative_fixtures'] = negatives
        for name in ['ctest-review-final.log', 'asan-review-final.log']:
            assert '100% tests passed, 0 tests failed out of 7' in (root/name).read_text()
        assert '10 passed, 0 skipped, 0 failed' in (root/'racecheck.log').read_text()
        for name in ['integration','component','a16','dense','trajectory']:
            assert 'ERROR SUMMARY: 0 errors' in (root/f'memcheck-{name}.log').read_text()
        python_log = (root/'python-suite-final.log').read_text()
        assert 'Ran 92 tests' in python_log and '\nOK\n' in python_log
        verification['local_checks'] = read(root/'local-checks.json')
        verification['sm70_spills'] = read(root/'spills-final.json')
        verification['summary'] = dict(cpu=54,volta_release=7,volta_sanitizers=7,memcheck=5,race_synccheck=10,python=92,mutation=73,negative=11,tsan=5,skipped=0,
            scope='sanitizers use small/representative shapes; actual model API and full repeat are separate opt-in tests; modern strict spill remains historical fail')
    save('verification',verification)
    source_paths = [Path('native/CMakeLists.txt'), *Path('native/src').rglob('*'), *Path('native/apps/volta').glob('*.cpp'), *Path('native/tests/volta').glob('*.cpp'), *Path(__file__).parent.glob('*')]
    sources = {str(x):digest(x) for x in source_paths if x.is_file() and x.suffix in ['.h','.cpp','.cu','.py','.sh']}
    cache = {}
    for line in (root/'CMakeCache.txt').read_text().splitlines():
        if line.startswith(('CMAKE_BUILD_TYPE:', 'CMAKE_CUDA_ARCHITECTURES:', 'CMAKE_CUDA_COMPILER:', 'CMAKE_CXX_COMPILER:', 'H3_VOLTA_FMHA_ROOT:', 'H3_VOLTA_CUTLASS_ROOT:')):
            key,value = line.split('=',1)
            cache[key] = value
    save('manifest', dict(schema_version=1, branch='feature/volta-sm70', initial_sha='a95e86921ddf92207c3d1c7090209c80d958cb94', synchronized_sha='5a43f0f753320f5c8e004c862550cc54c6e4e80a',
        upstream_start='281db8b924423e0029c4c15f5a81ea80ae748857', upstream_end='2a4c37f6116aa1f9122abae6b385699cd616bc7a',
        hardware='sweet V100-PCIE-32GB; CUDA12.9/GCC14; unlocked clocks; dedicated worktree and /tmp/tela-volta-phase2a.lock',
        sources_sha256=sources, logs=logs,
        cmake_configuration=cache,
        complete_collection=not args.partial,
        executed_reference_hook={str(x.relative_to(root)):digest(x) for x in (root/'executed-sources').glob('*') if x.is_file()},
        binaries={x.name:digest(x) for x in [root/'tela-volta-trajectory',root/'libtrajectory.so',root/'test_volta_trajectory_api',root/'test_volta_trajectory_repeat']},
        external_roots=dict(onecat='d02a050666497ba88c9c048f656f46ae544fc170',cutlass='da5e086dab31d63815acafdac9a9c5893b1c69e2'),
        artifacts={x.name:dict(sha256=digest(x),bytes=x.stat().st_size) for x in sorted(out.glob('phase-3a-*.json')) if x.name!='phase-3a-manifest.json'},
        provenance='per-run source+binary hashes distinguish measured builds from final source; late host validation/staging rejection, modal timing, CLI cap exposure and unused metadata removal do not change numerical kernels; no tensor/source-vendor/binary/raw profiler trace published'))


if __name__ == '__main__':
    main()
