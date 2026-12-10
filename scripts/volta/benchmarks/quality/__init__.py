"""Isolated ComfyUI output node; call the existing decoders and media nodes."""
import gc
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import soundfile as sf
import torch
import comfy.model_management as management
from comfy.nested_tensor import NestedTensor
import nodes
from comfy_extras.nodes_audio import VAEDecodeAudio
from comfy_extras.nodes_video import CreateVideo, SaveVideo

from .identity import digest, latents, record, require

ROOT = Path(os.environ['TELA_QUALITY_ROOT'])
VAES = {}


def memory():
    free, total = torch.cuda.mem_get_info()
    rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    return dict(cuda_free_bytes=free, cuda_total_bytes=total, rss_bytes=rss,
                allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())


def stage(name, function, records):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = memory()
    peak_rss, min_free, samples = before['rss_bytes'], before['cuda_free_bytes'], 0
    stop = threading.Event()

    def sample():
        nonlocal peak_rss, min_free, samples
        while not stop.is_set():
            current = memory()
            peak_rss = max(peak_rss, current['rss_bytes'])
            min_free = min(min_free, current['cuda_free_bytes'])
            samples += 1
            stop.wait(0.1)

    watcher = threading.Thread(target=sample)
    watcher.start()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    begin = time.perf_counter()
    success = False
    try:
        value = function()
        end.record()
        end.synchronize()
        success = True
        return value
    finally:
        wall = time.perf_counter() - begin
        stop.set()
        watcher.join()
        after = memory()
        records.append(dict(stage=name, success=success, wall_s=wall,
                            gpu_stream_elapsed_ms=start.elapsed_time(end) if success else None,
                            before=before, after=after, host_rss_peak_bytes=max(peak_rss, after['rss_bytes']),
                            sampled_free_min_bytes=min(min_free, after['cuda_free_bytes']), samples=samples,
                            allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                            reserved_peak_bytes=torch.cuda.max_memory_reserved()))
        print(json.dumps(records[-1]), flush=True)


def config(vae):
    model = vae.first_stage_model
    fields = ['tiling', 'tile_size', 'tile_overlap_min', 'clip_length', 'token_drop', 'frame_pre_padding',
              'tokens_chunk_size', 'token_overlap', 'frame_overlap', 'vae_ratio', 'vae_ratio_t', 'noncausal',
              'still_frame', 'sample_rate', 'hop_length']
    return dict(model=type(model).__name__, dtype=str(vae.vae_dtype), device=str(vae.device),
                offload_device=str(vae.patcher.offload_device), output_device=str(vae.output_device),
                parameter_dtypes=sorted({str(x.dtype) for x in model.parameters()}),
                decoder_layers=len(getattr(model.decoder, 'transformer_blocks', [])),
                **{k: getattr(model, k) for k in fields if hasattr(model, k)})


def raw_save(directory, images, audio, raw_pcm):
    require(list(images.shape) == [141, 1152, 640, 3], 'unexpected image shape')
    require(list(audio['waveform'].shape) == [1, 2, 188000] and audio['sample_rate'] == 32000, 'unexpected audio shape/rate')
    target = np.lib.format.open_memmap(directory/'frames.npy', mode='w+', dtype=np.float32, shape=tuple(images.shape))
    for i, frame in enumerate(images):
        require(bool(frame.isfinite().all()), f'nonfinite frame {i}')
        target[i] = frame.numpy()
    target.flush()
    del target
    for name, pcm in [('pcm', audio['waveform']), ('pcm-before-node', raw_pcm)]:
        require(bool(pcm.isfinite().all()), 'nonfinite PCM')
        np.save(directory/f'{name}.npy', pcm.numpy())
    sf.write(directory/'audio.wav', audio['waveform'][0].numpy().T, 32000, subtype='FLOAT')


class DecodePhase3B1:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'side': (['reference', 'tela'],), 'label': ('STRING', {'default': 'reference'})},
                'optional': {'fail_after_video': ('BOOLEAN', {'default': False})}}
    RETURN_TYPES = ()
    FUNCTION = 'decode'
    OUTPUT_NODE = True
    CATEGORY = 'testing'

    def decode(self, side, label, fail_after_video=False):
        require(label in ('reference', 'tela', 'reference-repeat', 'failure-recovery'), 'invalid output label')
        directory = ROOT/'media'/label
        directory.mkdir(parents=True, exist_ok=False)
        records, result = [], dict(side=side, label=label, status='failed', stages=[])
        begin = time.perf_counter()
        raw_pcm = images = audio = video = samples = values = None
        result['harness_sha256'] = digest(Path(__file__))
        result['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        try:
            values = stage('latent_load', lambda: latents(side), records)
            samples = {'samples': NestedTensor([values['video'], values['audio']])}
            result['vae_cache_before'] = sorted(VAES)
            for kind, precision in [('video', 'fp16'), ('audio', 'fp32')]:
                if kind not in VAES:
                    VAES[kind] = stage(kind+'_file_load', lambda k=kind, p=precision: nodes.VAELoader().load_vae(f'minimax_h3_{k}_vae_{p}.safetensors')[0], records)
            result['decoder'] = {k: config(v) for k, v in VAES.items()}
            images = stage('video_decode', lambda: nodes.VAEDecode().decode(VAES['video'], samples)[0], records)
            if fail_after_video:
                raise RuntimeError('Phase3B1 injected failure after full video decode')
            vae = VAES['audio']
            original = vae.decode

            def capture(*args, **kwargs):
                nonlocal raw_pcm
                decoded = original(*args, **kwargs)
                raw_pcm = decoded.movedim(-1, 1).clone()
                return decoded

            vae.decode = capture
            try:
                audio = stage('audio_decode', lambda: VAEDecodeAudio.execute(vae, samples)[0], records)
            finally:
                del vae.decode
            result['audio_node_divisor'] = max(1.0, float(raw_pcm.std())*5)
            stage('raw_save', lambda: raw_save(directory, images, audio, raw_pcm), records)
            video = stage('create_video', lambda: CreateVideo.execute(images, 24., audio)[0], records)
            stage('encode_mux_save', lambda: SaveVideo.execute(video, filename_prefix=label,
                  format={'format': 'mp4', 'codec': {'codec': 'h264', 'encoding': {'crf': 18}}}), records)
            output = list((ROOT/'comfy/output').glob(label+'_*.mp4'))
            require(len(output) == 1, 'unexpected saved video count')
            output[0].rename(directory/'video.mp4')
            result['status'] = 'complete'
            result['video'] = record(directory/'video.mp4')
        finally:
            raw_pcm = images = audio = video = samples = values = None
            gc.collect()
            stage('unload_cleanup', lambda: (management.unload_all_models(), management.soft_empty_cache()), records)
            result.update(stages=records, wall_s=time.perf_counter()-begin, cleanup=memory())
            (directory/'decode.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        return {}


NODE_CLASS_MAPPINGS = {'DecodePhase3B1': DecodePhase3B1}
