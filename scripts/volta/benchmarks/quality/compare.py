"""Compare all decoded float frames/PCM in bounded memory; build local review media."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.signal import stft

from identity import record, require


def summary(values):
    data = np.asarray(values, dtype=np.float64)
    return dict(mean=float(data.mean()), min=float(data.min()), max=float(data.max()))


def ssim(a, b):
    means = [gaussian_filter(x, sigma=(1.5, 1.5, 0), truncate=3.5) for x in (a, b)]
    ma, mb = means
    va = gaussian_filter(a*a, sigma=(1.5, 1.5, 0), truncate=3.5)-ma*ma
    vb = gaussian_filter(b*b, sigma=(1.5, 1.5, 0), truncate=3.5)-mb*mb
    cov = gaussian_filter(a*b, sigma=(1.5, 1.5, 0), truncate=3.5)-ma*mb
    score = ((2*ma*mb+0.01**2)*(2*cov+0.03**2))/((ma*ma+mb*mb+0.01**2)*(va+vb+0.03**2))
    return float(score[5:-5, 5:-5].mean())


def frame_metrics(reference, tela):
    require(reference.shape == tela.shape == (141, 1152, 640, 3), 'frame shape mismatch')
    per_frame, health = [], {k: [] for k in ('reference', 'tela')}
    temporal = {k: dict(delta_rms=[], second_delta_rms=[]) for k in health}
    previous, previous_delta = {}, {}
    squared_error, abs_error, count = 0., 0., 0
    for i, (ref, actual) in enumerate(zip(reference, tela)):
        a, b = ref.astype(np.float64), actual.astype(np.float64)
        error = b-a
        mse = float(np.mean(error*error))
        squared_error += float(np.sum(error*error))
        abs_error += float(np.sum(np.abs(error)))
        count += error.size
        per_frame.append(dict(frame=i, time_s=i/24, psnr_db=float(-10*np.log10(mse)),
                              ssim=ssim(a, b), mae=float(np.mean(np.abs(error))), rms=float(np.sqrt(mse))))
        for key, frame in [('reference', a), ('tela', b)]:
            require(bool(np.isfinite(frame).all()), f'nonfinite {key} frame {i}')
            health[key].append(dict(mean=float(frame.mean()), std=float(frame.std()), min=float(frame.min()), max=float(frame.max())))
            if i:
                delta = frame-previous[key]
                temporal[key]['delta_rms'].append(float(np.sqrt(np.mean(delta*delta))))
                if i > 1:
                    second = delta-previous_delta[key]
                    temporal[key]['second_delta_rms'].append(float(np.sqrt(np.mean(second*second))))
                previous_delta[key] = delta
            previous[key] = frame
    totals = dict(pixel_mae=abs_error/count, pixel_rms=float(np.sqrt(squared_error/count)),
                  global_psnr_db=float(-10*np.log10(squared_error/count)),
                  per_frame_psnr_db=summary([x['psnr_db'] for x in per_frame]),
                  per_frame_ssim=summary([x['ssim'] for x in per_frame]))
    return dict(totals=totals, per_frame=per_frame, health=health,
                temporal={k: {metric: summary(v) for metric, v in fields.items()} for k, fields in temporal.items()})


def audio_metrics(a, b):
    require(a.shape == b.shape == (1, 2, 188000), 'PCM shape mismatch')
    a, b = a.astype(np.float64), b.astype(np.float64)
    sides = {}
    for name, pcm in [('reference', a), ('tela', b)]:
        require(bool(np.isfinite(pcm).all()), 'nonfinite PCM')
        complete = pcm.shape[-1]//320*320
        windows = pcm[0, :, :complete].reshape(2, -1, 320)
        window_rms = np.sqrt(np.mean(windows*windows, axis=-1))
        if complete < pcm.shape[-1]:
            tail = pcm[0, :, complete:]
            window_rms = np.concatenate([window_rms, np.sqrt(np.mean(tail*tail, axis=-1, keepdims=True))], axis=-1)
        sides[name] = dict(rms=float(np.sqrt(np.mean(pcm*pcm))), peak=float(np.abs(pcm).max()),
                           clipped_fraction=float(np.mean(np.abs(pcm) >= 1)),
                           sample_silent_fraction_below_1e_4=float(np.mean(np.abs(pcm) < 1e-4)),
                           window_silent_fraction_rms_below_1e_4=float(np.mean(window_rms < 1e-4)),
                           per_channel_rms=np.sqrt(np.mean(pcm*pcm, axis=-1)).tolist(),
                           channel_correlation=float(np.corrcoef(pcm[0])[0, 1]))
    flat_a, flat_b = a.flatten(), b.flatten()
    spectral = []
    for ch in range(2):
        spectra = [np.abs(stft(pcm[0, ch], fs=32000, window='hann', nperseg=1024,
                              noverlap=768, boundary='zeros', padded=True)[2]) for pcm in (a, b)]
        spectral.append(float(np.linalg.norm(spectra[1]-spectra[0])/np.linalg.norm(spectra[0])))
    return dict(shape=list(a.shape), sample_rate=32000, duration_s=a.shape[-1]/32000, sides=sides,
                relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                correlation=float(np.corrcoef(flat_a, flat_b)[0, 1]),
                stft_magnitude_relative_l2_per_channel=spectral,
                alignment='unaltered gain, time, length, channels; no alignment search')


def picture(a, b, index, destination):
    panels = [a, b, np.minimum(np.abs(a-b)*4, 1)]
    canvas = Image.new('RGB', (1920, 1184), 'black')
    draw = ImageDraw.Draw(canvas)
    for x, panel, label in zip((0, 640, 1280), panels, ('ComfyUI reference', 'native tela', 'absolute RGB difference x4')):
        canvas.paste(Image.fromarray(np.clip(panel*255, 0, 255).astype(np.uint8)), (x, 32))
        draw.text((x+12, 9), f'{label} | frame {index} | {index/24:.3f}s', fill='white')
    canvas.save(destination)


def command(args, commands):
    begin = time.perf_counter()
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    commands.append(dict(argv=[str(x) for x in args], wall_s=time.perf_counter()-begin))


def media(root, review, frames):
    review.mkdir(exist_ok=False)
    commands = []
    for name in ('reference', 'tela'):
        for source, target in [('video.mp4', name+'.mp4'), ('audio.wav', name+'.wav')]:
            command(['cp', '--reflink=auto', root/'media'/name/source, review/target], commands)
    for i in (0, 35, 70, 105, 140):
        picture(frames[0][i], frames[1][i], i, review/f'frame-{i:03}.png')
    filters = "[0:v]pad=iw:ih+32:0:32:color=black,drawtext=text='ComfyUI reference':x=16:y=6:fontsize=20:fontcolor=white[a];[1:v]pad=iw:ih+32:0:32:color=black,drawtext=text='native tela':x=16:y=6:fontsize=20:fontcolor=white[b];[a][b]hstack=inputs=2[v]"
    command(['ffmpeg', '-nostdin', '-v', 'error', '-i', review/'reference.mp4', '-i', review/'tela.mp4',
             '-filter_complex', filters, '-map', '[v]', '-map', '0:a:0', '-map', '1:a:0',
             '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-c:a', 'copy',
             '-metadata:s:a:0', 'title=ComfyUI reference', '-metadata:s:a:1', 'title=native tela',
             '-disposition:a:0', 'default', '-disposition:a:1', '0', '-movflags', '+faststart', review/'side-by-side.mp4'], commands)
    command(['ffmpeg', '-nostdin', '-v', 'error', '-i', review/'side-by-side.mp4', '-map', '0:v:0', '-map', '0:a:1',
             '-c', 'copy', '-disposition:a:0', 'default', '-movflags', '+faststart', review/'side-by-side-tela-audio.mp4'], commands)
    probes = {}
    for path in review.glob('*.mp4'):
        probes[path.name] = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
                         '-show_streams', '-show_format', '-of', 'json', str(path)], text=True))
        video = next(s for s in probes[path.name]['streams'] if s['codec_type'] == 'video')
        require(video['nb_read_frames'] == '141' and video['r_frame_rate'] == '24/1', 'bad video stream')
    links = ['reference.mp4', 'tela.mp4', 'side-by-side.mp4', 'side-by-side-tela-audio.mp4', 'reference.wav', 'tela.wav']
    html = '<!doctype html><meta charset="utf-8"><title>Phase 3B.1 toy boat comparison</title><h1>Phase 3B.1</h1><p>Comparison: left ComfyUI reference / right native tela. No audio mixing. The default comparison audio is reference; the tela-audio file plays tela. Original videos: 640×1152, 141 frames, 24fps. Final quality awaits your review.</p>'
    html += ''.join(f'<p><a href="{x}">{x}</a></p>' for x in links)
    html += ''.join(f'<p>Frame {i}: reference / tela / absolute RGB difference ×4<br><a href="frame-{i:03}.png"><img width="960" src="frame-{i:03}.png"></a></p>' for i in (0, 35, 70, 105, 140))
    (review/'index.html').write_text(html+'\n')
    return dict(commands=commands, ffprobe=probes, artifacts={p.name: record(p) for p in sorted(review.iterdir())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    begin = time.perf_counter()
    root = args.root
    frames = [np.load(root/f'media/{side}/frames.npy', mmap_mode='r') for side in ('reference', 'tela')]
    metrics = dict(video=frame_metrics(*frames),
                   audio=audio_metrics(*[np.load(root/f'media/{side}/pcm.npy') for side in ('reference', 'tela')]),
                   audio_before_node=audio_metrics(*[np.load(root/f'media/{side}/pcm-before-node.npy') for side in ('reference', 'tela')]))
    metrics['analysis_wall_s'] = time.perf_counter()-begin
    metrics['method'] = dict(video='float32 decoder sRGB RGB [0,1], float64 one frame at a time; all 141 frames/all pixels',
                            ssim='per RGB channel, Gaussian sigma1.5/truncate3.5 (11x11), population covariance, C1=.01^2 C2=.03^2, 5px valid crop, mean channels/pixels/frames',
                            temporal='raw RGB first/second finite difference RMS; includes motion; no optical flow/perceptual quality threshold',
                            audio='full stereo float32 PCM accumulated as float64; STFT Hann1024 hop256, zero padding; silence <1e-4; no gain/time adjustment')
    (root/'results/comparison.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    result = media(root, root/'review', frames)
    result['wall_s'] = time.perf_counter()-begin-metrics['analysis_wall_s']
    (root/'results/media.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
