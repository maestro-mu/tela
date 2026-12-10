#!/usr/bin/env python3
"""Mutate the actual full caller and compare to an unchanged same-input native regression artifact."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

CASES={
 'rms_overflow':('models/h3/kernels/dit_embed.cu','using Acc = std::conditional_t<std::is_same_v<T, float>, double, float>;','using Acc = float;'),
 'block_skip':('models/h3/trajectory.cpp','      if (i < options.resident) bound[i]->run(i + 1, 1, 1, options.graph && step > 0, trace);','      if (i < options.resident) { if (i != 49) bound[i]->run(i + 1, 1, 1, options.graph && step > 0, trace); }'),
 'sigma':('models/h3/trajectory.cpp','const float sigma = sigmas[step], sigma_a','const float sigma = 1.f, sigma_a'),
 'latent_update':('models/h3/trajectory.cpp','steps::linear(x, prediction,','steps::linear(noise, prediction,'),
 'audio_head':('models/h3/trajectory.cpp','"final_layer.audio_out.weight"),','"final_layer.video_out.weight"),'),
 'row_mod':('models/h3/trajectory.cpp','cudaMemcpyAsync(row_mod, input.row_mod.data() + std::size_t(step) * rows,','cudaMemcpyAsync(row_mod, input.row_mod.data(),'),
 'fixed_projection':('models/h3/kernels/dit_embed.cu','y[std::size_t(row) * hidden + col] = from_f32<T>(acc[i][j] + (std::is_same_v<T, float> ? bias[col] : round_bf16(bias[col])));','y[std::size_t(row) * hidden + col] = from_f32<T>(0.f);'),
 'audio_export':('models/h3/trajectory.cpp','value /= shift_video / shift_audio;','value *= 1.f;'),
}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,default=Path('build-phase3a'))
 p.add_argument('--model',type=Path)
 p.add_argument('--fixture',type=Path)
 p.add_argument('--expected',type=Path)
 p.add_argument('--compile-only',action='store_true')
 p.add_argument('--run-only',action='store_true')
 p.add_argument('--only',nargs='+')
 args=p.parse_args()
 build=args.build.resolve()
 commands=json.loads((build/'compile_commands.json').read_text())
 for name in args.only or CASES:
  suffix,old,new=CASES[name]
  folder=build/'mutation_trajectory'/name
  folder.mkdir(parents=True,exist_ok=True)
  executable=folder/'test_api'
  if not args.run_only:
   entry=next(x for x in commands if x['file'].endswith(suffix))
   source=Path(entry['file'])
   body=source.read_text()
   if body.count(old)!=1:raise ValueError((name,'mutation anchor count',body.count(old)))
   mutant=folder/source.name
   mutant.write_text(body.replace(old,new))
   obj=folder/'mutant.o'
   cmd=shlex.split(entry['command'])
   cmd[cmd.index(str(source))]=str(mutant)
   cmd[cmd.index('-o')+1]=str(obj)
   subprocess.run(cmd,cwd=entry['directory'],check=True,capture_output=True)
   test_object='CMakeFiles/test_volta_trajectory.dir/tests/volta/trajectory.cpp.o' if name=='rms_overflow' else 'CMakeFiles/test_volta_trajectory_api.dir/tests/volta/trajectory_api.cpp.o'
   subprocess.run(['g++-14',str(build/test_object),str(obj),
    '-Wl,--start-group',str(build/'libh3_volta_dit.a'),str(build/'libh3_volta_nn.a'),str(build/'libh3_volta.a'),str(build/'libh3_core.a'),'-Wl,--end-group',
    '-L/usr/local/cuda/lib64','-Wl,-rpath,/usr/local/cuda/lib64','-lcudart','-lcublasLt','-ldl','-pthread','-o',str(executable)],check=True,capture_output=True)
  if not args.compile_only:
   out=Path(tempfile.mkdtemp(prefix='run-',dir=folder))/'output'
   command=[str(executable)] if name=='rms_overflow' else [str(executable),str(args.model),str(args.fixture),str(out),str(args.expected)]
   result=subprocess.run(command,capture_output=True,text=True)
   expected_failure='volta_trajectory FAILED:' if name=='rms_overflow' else 'full caller detects changed blocks'
   killed=result.returncode==1 and expected_failure in result.stderr
   print(json.dumps(dict(case=name,killed=killed,returncode=result.returncode,error=result.stderr.strip(),command=command)),flush=True)
   if not killed:raise RuntimeError('full-caller mutation escaped: '+name)


if __name__=='__main__':main()
