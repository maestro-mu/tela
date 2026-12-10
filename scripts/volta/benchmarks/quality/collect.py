"""Validate completion/recovery and collect bounded public evidence, excluding media/tensors."""
import argparse
import json
from pathlib import Path

from identity import digest, record, require


def read(path):
    return json.loads(path.read_text())


def collect(root, old_model, destination):
    results = root/'results'
    metrics = read(results/'comparison.json')
    decoding = {side: read(root/f'media/{side}/decode.json') for side in
                ('reference', 'tela', 'reference-repeat', 'failure-recovery')}
    require(all(decoding[k]['status'] == 'complete' for k in ('reference', 'tela', 'reference-repeat')), 'incomplete decode')
    require(decoding['failure-recovery']['status'] == 'failed', 'missing injected failure')
    for side in ('reference', 'tela'):
        for frame in metrics['video']['health'][side]:
            require(frame['std'] > 1e-6 and 0 <= frame['min'] <= frame['max'] <= 1, 'blank/out-of-range frame')
        require(metrics['video']['temporal'][side]['delta_rms']['min'] > 0, 'frozen frame')
        audio = metrics['audio']['sides'][side]
        require(audio['clipped_fraction'] == 0 and audio['rms'] > 0, 'clipped or silent audio')
        require(decoding[side]['audio_node_divisor'] == 1., 'unexpected audio node gain')
        require(digest(root/f'media/{side}/pcm.npy') == digest(root/f'media/{side}/pcm-before-node.npy'), 'audio node changed PCM')
    require(decoding['reference']['decoder'] == decoding['tela']['decoder'] == decoding['reference-repeat']['decoder'], 'decoder mismatch')
    repeat = {}
    for name in ('frames.npy', 'pcm.npy', 'pcm-before-node.npy'):
        first, second = [root/f'media/{side}/{name}' for side in ('reference', 'reference-repeat')]
        repeat[name] = dict(original=record(first), repeated=record(second), file_bit_exact=digest(first) == digest(second))
        require(repeat[name]['file_bit_exact'], 'same-latent nondeterminism')
    baseline = decoding['tela']['cleanup']
    recovered = decoding['reference-repeat']['cleanup']
    for key in ('allocated_bytes', 'reserved_bytes', 'cuda_free_bytes'):
        require(baseline[key] == recovered[key], 'memory did not converge after repeat: '+key)
    requests = {}
    for name in ('reference', 'tela', 'failure', 'repeat'):
        value = read(results/f'request-{name}.json')
        status = value['history']['status']['status_str']
        require(status == ('error' if name == 'failure' else 'success'), 'request status mismatch')
        requests[name] = dict(prompt_id=value['prompt_id'], wall_s=value['wall_s'], status=status,
                              graph=value['graph'], file_sha256=digest(results/f'request-{name}.json'))
    media = read(results/'media.json')
    for name, probe in media['ffprobe'].items():
        streams = probe['streams']
        video = next(s for s in streams if s['codec_type'] == 'video')
        require(video['nb_read_frames'] == '141' and video['duration'] == '5.875000', 'video duration/count')
        if name in ('reference.mp4', 'tela.mp4'):
            require((video['width'], video['height']) == (640, 1152), 'source video resolution')
        for stream in streams:
            if stream['codec_type'] == 'audio':
                require(stream['sample_rate'] == '32000' and stream['channels'] == 2 and stream['duration'] == '5.875000', 'audio format/sync mismatch')
    old = read(old_model)
    proxies = old['unmeasured_in_phase3a_proxy_stages_s']
    replace = sum(proxies[k] for k in ('video_vae_s', 'audio_vae_s', 'output_s'))
    budget = {}
    for side, decoded in decoding.items():
        if side == 'failure-recovery':
            continue
        stages = {x['stage']: x for x in decoded['stages']}
        replacement = sum(stages[k]['wall_s'] for k in ('video_decode', 'audio_decode', 'create_video', 'encode_mux_save'))
        budget[side] = dict(external_vae_output_s=replacement,
                            dit_plus_external_vae_output_s=old['measured_native_dit_s']+replacement,
                            conditional_total_s=old['conditional_total_s']-replace+replacement,
                            vae_file_load_s=sum(x['wall_s'] for k,x in stages.items() if k.endswith('_file_load')),
                            sampled_device_used_peak_bytes=max(x['before']['cuda_total_bytes']-x['sampled_free_min_bytes'] for x in stages.values()),
                            host_rss_peak_bytes=max(x['host_rss_peak_bytes'] for x in stages.values()))
    performance = dict(old_total_s=old['conditional_total_s'], replaced_proxy_s=replace,
                       retained_proxies_s={k:v for k,v in proxies.items() if k not in ('video_vae_s', 'audio_vae_s', 'output_s')},
                       dit_s=old['measured_native_dit_s'], native_refiner_s=old['measured_native_refiner_s'], runs=budget,
                       scope='conditional budget substitution; external VAE decode includes GPU model staging; VAE file-load/raw-save/analysis/review construction separate; no native TE/VAE timing, fit or same-quality speedup claim',
                       cache='vae_cache_before in each decode record identifies cached CPU VAE objects; GPU models unloaded after every request; source files were pre-read for hashing; first-call/order effects remain; recorded process grouping is in the report',
                       measurement='stage fences; GPU event elapsed includes host gaps and stream waits, not kernel-only time; 100ms CUDA driver free and /proc RSS sampling; device-used includes other resident process, aimdo weights outside torch allocator')
    verification = dict(gates={f'Q{i}':'Pass' for i in range(1,6)}, Q6='Pending user audiovisual review',
                        same_latent_repeat=repeat, same_decoder=True, all_141_frames_finite_nonblank_nonfrozen=True,
                        full_pcm_finite_unclipped_nonzero=True, av_duration_s=5.875, requests=requests,
                        cleanup_after_failure=decoding['failure-recovery']['cleanup'], cleanup_after_recovery=recovered,
                        recovery_allocated_reserved_free_converged=True,
                        actual_oom_test='Not run; injected harness exception after successful full video decode',
                        viewed='five representative still frames only; no video playback/audio listening by agent',
                        sources={p.name: digest(p) for p in (root/'scripts/quality').glob('*') if p.is_file()},
                        initial_executed_sources={p.name: digest(p) for p in (results/'executed-initial').glob('*') if p.is_file()})
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in [('decoding', decoding), ('performance', performance), ('verification', verification)]:
        path = destination/f'{name}.json'
        require(not path.exists(), 'refusing evidence overwrite')
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('old_model', type=Path)
    parser.add_argument('--output-directory', type=Path)
    args = parser.parse_args()
    collect(args.root, args.old_model, args.output_directory or args.root/'results')
