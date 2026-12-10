#!/usr/bin/env python3
"""Compile semantic mutants of actual native TE/VAE code and require the real oracle to fail."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

CASES = {
 'text_kv_order': ('models/qwen3vl/f32.cpp', '{"self_attn.k_proj",cfg.kv_dim()},{"self_attn.v_proj",cfg.kv_dim()}', '{"self_attn.v_proj",cfg.kv_dim()},{"self_attn.k_proj",cfg.kv_dim()}', 'text'),
 'text_gate_order': ('models/qwen3vl/f32.cpp', '{"mlp.gate_proj",cfg.ffn},{"mlp.up_proj",cfg.ffn}', '{"mlp.up_proj",cfg.ffn},{"mlp.gate_proj",cfg.ffn}', 'text'),
 'text_norm': ('models/qwen3vl/f32.cpp', '{{cfg.rms_eps,block.q_norm},rotation},{{cfg.rms_eps,block.k_norm},rotation}', '{{cfg.rms_eps,block.k_norm},rotation},{{cfg.rms_eps,block.q_norm},rotation}', 'text'),
 'text_rope_axis': ('models/qwen3vl/qwen3vl_tokens.cpp', '? h_pos : (j < w_lim', '? t_pos : (j < w_lim', 'text'),
 'video_postquant': ('models/h3/kernels/video_vae_patch.cu', '>(z, T, H, W, true, sw, x, nullptr, nullptr);', '>(z, T, H, W, false, sw, x, nullptr, nullptr);', 'video_ops'),
 'video_scale_axis': ('models/h3/kernels/video_vae_patch.cu', 'scale[i % cols]', 'scale[0]', 'video_ops'),
 'video_gate_half': ('models/h3/kernels/video_vae_patch.cu', 'up = __half2float(dual[at + cols])', 'up = __half2float(dual[at])', 'video_ops'),
 'video_finite': ('models/h3/kernels/video_vae_patch.cu', 'atomicOr(status, 1u)', 'atomicOr(status, 0u)', 'video_ops'),
}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,required=True)
 p.add_argument('--compile-only',action='store_true')
 p.add_argument('--run-only',action='store_true')
 args=p.parse_args()
 build=args.build.resolve()
 commands=json.loads((build/'compile_commands.json').read_text())
 for name,(suffix,old,new,test) in CASES.items():
  folder=build/'mutation_native'/name
  folder.mkdir(parents=True,exist_ok=True)
  executable=folder/'test'
  if not args.run_only:
   entry=next(x for x in commands if x['file'].endswith(suffix))
   source=Path(entry['file']); body=source.read_text()
   if body.count(old)!=1: raise ValueError((name,'anchor count',body.count(old)))
   mutant=folder/source.name;mutant.write_text(body.replace(old,new));obj=folder/'mutant.o'
   command=shlex.split(entry['command'])
   command[command.index(str(source))]=str(mutant);command[command.index('-o')+1]=str(obj)
   subprocess.run(command,cwd=entry['directory'],check=True,capture_output=True)
   libraries=['text','codecs','nn','dit','']
   subprocess.run(['/usr/bin/g++-14',str(build/f'CMakeFiles/test_volta_{test}.dir/tests/volta/{test}.cpp.o'),str(obj),
       '-Wl,--start-group',*[str(build/('libh3_volta'+('_'+x if x else '')+'.a')) for x in libraries],
       str(build/'libh3_core.a'),'-Wl,--end-group','-L/usr/local/cuda-12.9/lib64',
       '-Wl,-rpath,/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-ldl','-pthread','-o',str(executable)],check=True,capture_output=True)
  if not args.compile_only:
   result=subprocess.run([str(executable)],capture_output=True,text=True)
   killed=result.returncode==1 and f'volta_{test} FAILED:' in result.stderr
   print(json.dumps(dict(case=name,killed=killed,returncode=result.returncode,error=result.stderr.strip())),flush=True)
   if not killed:raise RuntimeError('mutation escaped: '+name)


if __name__=='__main__':main()
