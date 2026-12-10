#!/usr/bin/env python3
"""Reject malformed inputs before upload and unavailable staging before final latent export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import torch
from safetensors.torch import load_file,save_file


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,default=Path('build-phase3a'))
 p.add_argument('--model',type=Path,required=True)
 p.add_argument('--fixture',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 args=p.parse_args()
 original=load_file(str(args.fixture/'inputs.safetensors'))
 cases={
  'nan_time':('times',lambda x:x.fill_(float('nan'))),
  'out_of_range_time':('times',lambda x:x.fill_(2.)),
  'sigma_time_mismatch':('times',lambda x:x.fill_(.125)),
  'sigma_order':('sigmas',lambda x:x.fill_(1.)),
  'nan_sigma':('sigmas',lambda x:x.fill_(float('nan'))),
  'negative_mod':('row_mod',lambda x:x.fill_(-1)),
  'wrong_modality':('row_mod',lambda x:x.fill_(0)),
  'nan_position':('positions',lambda x:x.fill_(float('nan'))),
  'wrong_noise_dtype':('step_noise',lambda x:x.bfloat16()),
  'mixed_audio_times':('row_mod',lambda x:x.index_fill_(1,torch.tensor([len(original['text_states'])+1]),5)),
 }
 results=[]
 for name,(key,change) in cases.items():
  folder=args.output/name
  folder.mkdir(parents=True,exist_ok=True)
  data={k:v.clone() for k,v in original.items()}
  data[key]=change(data[key])
  save_file(data,str(folder/'inputs.safetensors'))
  out=folder/'output'
  command=list(map(str,[args.build/'tela-volta-trajectory',args.model,folder,out]))
  r=subprocess.run(command,capture_output=True,text=True)
  passed=r.returncode==1 and not out.exists()
  results.append(dict(case=name,passed=passed,exit_code=r.returncode,error=r.stderr.strip()))
  if not passed:raise RuntimeError(results[-1])
 out=args.output/'pin-budget-output'
 command=list(map(str,[args.build/'tela-volta-trajectory',args.model,args.fixture,out,1,47,1,0,0,2]))
 r=subprocess.run(command,capture_output=True,text=True,env={**os.environ,'H3_HOST_PIN_LIMIT_MB':'0'})
 passed=r.returncode==1 and 'requested pinned staging is unavailable' in r.stderr and not (out/'video.safetensors').exists() and not (out/'audio.safetensors').exists()
 results.append(dict(case='staging_pin_budget',passed=passed,exit_code=r.returncode,error=r.stderr.strip()))
 if not passed:raise RuntimeError(results[-1])
 (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
 print(json.dumps(dict(passed=len(results),failed=0)))


if __name__=='__main__':main()
