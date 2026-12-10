#!/usr/bin/env python3
"""Mutate real C API admission/final-cancel code and run the derived request regression."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

CASES={
 'video_schema':('  vae::Fp16Decoder::validate_checkpoint(o.video_vae);','  (void)o.video_vae;','wrong codec schema refused'),
 'audio_schema':('  audio_vae::validate_decoder_checkpoint(o.audio_vae);','  (void)o.audio_vae;','wrong codec schema refused'),
 'tokenizer_root':('  if (!o.tokenizer.empty()) o.tokenizer=parse::resolve_model(o.tokenizer,"text_encoders",roots,"tokenizer");','  (void)o.tokenizer;','bare tokenizer name resolves'),
 'final_cancel':('    if (cancel_ && cancel_->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");\n    emit(H3_STAGE_DONE,elapsed(render_start));','    emit(H3_STAGE_DONE,elapsed(render_start));','final diagnostic X0 cancellation'),
}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,required=True)
 p.add_argument('--model',type=Path)
 p.add_argument('--models',type=Path)
 p.add_argument('--prompt',type=Path)
 p.add_argument('--fixture',type=Path)
 p.add_argument('--compile-only',action='store_true')
 p.add_argument('--run-only',action='store_true')
 args=p.parse_args();build=args.build.resolve()
 entries=json.loads((build/'compile_commands.json').read_text())
 entry=next(x for x in entries if x['file'].endswith('models/h3/pipeline_dense.cpp'))
 source=Path(entry['file']);body=source.read_text()
 for name,(old,new,expected) in CASES.items():
  folder=build/'mutation_request'/name;folder.mkdir(parents=True,exist_ok=True);executable=folder/'test'
  if not args.run_only:
   assert body.count(old)==1,(name,body.count(old))
   mutant=folder/source.name;mutant.write_text(body.replace(old,new));obj=folder/'mutant.o'
   command=shlex.split(entry['command']);command[command.index(str(source))]=str(mutant);command[command.index('-o')+1]=str(obj)
   subprocess.run(command,cwd=entry['directory'],check=True,capture_output=True)
   libs=['h3_engine','h3_volta_pipeline','h3_volta_text','h3_volta_codecs','h3_volta_dit','h3_volta_nn','h3_volta','h3_core']
   subprocess.run(['/usr/bin/g++-14',str(build/'CMakeFiles/test_volta_pipeline.dir/tests/volta/pipeline.cpp.o'),str(obj),
      '-Wl,--start-group',*[str(build/f'lib{x}.a') for x in libs],'-Wl,--end-group',
      '-L/usr/local/cuda-12.9/lib64','-Wl,-rpath,/usr/local/cuda-12.9/lib64',
      '-lcudart','-lcublasLt','-ldl','-pthread','-o',str(executable)],check=True,capture_output=True)
  if not args.compile_only:
   directory=Path(tempfile.mkdtemp(prefix='run-',dir=folder))
   result=subprocess.run(list(map(str,[executable,args.model,args.models,args.prompt,directory,args.fixture,'--request-only'])),capture_output=True,text=True)
   killed=result.returncode==1 and expected in result.stderr and 'volta_pipeline FAILED:' in result.stderr
   print(json.dumps(dict(case=name,killed=killed,returncode=result.returncode,error=result.stderr.strip())),flush=True)
   if not killed:raise RuntimeError('request mutation escaped: '+name)


if __name__=='__main__':main()
