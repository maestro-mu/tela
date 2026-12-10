#!/usr/bin/env python3
"""Same-input TE/VAE oracles and local review artifacts; CPU-only analysis, never runtime."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from safetensors.numpy import load_file
from scipy.io.wavfile import write as write_wav

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'quality'))
from compare import frame_metrics, audio_metrics, picture
from identity import record, INPUT_SHA, require, digest


def relative(reference, actual):
    a, b = reference.astype(np.float64).ravel(), actual.astype(np.float64).ravel()
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'finite matching arrays')
    return dict(shape=list(actual.shape), relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))), max_abs=float(np.abs(b-a).max()),
                reference_rms=float(np.sqrt(np.mean(a*a))), native_rms=float(np.sqrt(np.mean(b*b))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--phase3a',type=Path,required=True)
    p.add_argument('--stock',type=Path,required=True)
    args=p.parse_args()
    start=time.perf_counter()
    root=args.root
    review=root/'review'
    review.mkdir(exist_ok=True)
    inputs=args.phase3a/'reference/tensors/inputs.safetensors'
    require(digest(inputs)==INPUT_SHA,'positive conditioning identity')
    text=relative(load_file(str(inputs))['text_states'],load_file(str(root/'outputs/text.safetensors'))['states'])
    a=np.load(args.stock/'frames.npy',mmap_mode='r')
    b=load_file(str(root/'outputs/video-stock-tiling.safetensors'))['output']
    video=frame_metrics(a,b)
    for i in (0,35,70,105,140):
        picture(a[i],b[i],i,review/f'same-latent-{i:03}.png')
    pcm=load_file(str(root/'outputs/audio.safetensors'))['output']
    stock=np.load(args.stock/'pcm-before-node.npy')
    audio=audio_metrics(stock,pcm.T[None])
    write_wav(review/'same-latent-native.wav',32000,pcm)
    write_wav(review/'same-latent-stock.wav',32000,stock[0].T)
    encode=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','640x1152','-r','24','-i','pipe:0','-i',str(review/'same-latent-native.wav'),
        '-c:v','libx264','-crf','18','-preset','medium','-pix_fmt','yuv420p','-c:a','aac',
        '-movflags','+faststart','-y',str(review/'same-latent-native.mp4')],stdin=subprocess.PIPE)
    for frame in b:
        encode.stdin.write(np.clip(frame*255,0,255).astype(np.uint8).tobytes())
    encode.stdin.close()
    require(encode.wait()==0,'native review encode')
    result=dict(text=text,video=video,audio_before_node=audio,
        scope='Same positive states / same final Phase3A native latents / fixed stock VAEs. Audio has no node gain. Full native CLI uses tela RNG; no paired full-pipeline PSNR claim.',
        wall_s=time.perf_counter()-start,
        artifacts={x.name:record(x) for x in sorted(review.iterdir()) if x.is_file()})
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(text=text,video=video['totals'],audio=audio['relative_l2'],wall_s=result['wall_s'])),flush=True)


if __name__=='__main__':main()
