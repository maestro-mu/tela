#!/usr/bin/env python3
"""CPU-only actual Comfy tokenizer vs native IDs/positions; all files local, no download."""
import argparse
import json
from pathlib import Path
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--comfy',type=Path,required=True)
p.add_argument('--prompt',type=Path,required=True)
p.add_argument('--native',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
# Force Comfy's CPU mode before imports; no model weights or CUDA context are loaded.
sys.argv=[sys.argv[0],'--cpu']
sys.path.insert(0,str(args.comfy))
import comfy.options
comfy.options.enable_args_parsing()
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
import numpy as np
from safetensors.numpy import load_file

prompt=args.prompt.read_text()
tokenizer=MiniMaxH3Tokenizer()
stock=tokenizer.tokenize_with_weights(prompt)['qwen3vl_32b']
assert len(stock)==1
ids=np.asarray([item[0] for item in stock[0]],dtype=np.int32)
actual=load_file(str(args.native))
assert np.array_equal(ids,actual['token_ids'])
positions=np.tile(np.arange(len(ids),dtype=np.float32),(3,1))
assert np.array_equal(positions,actual['positions'])
result=dict(tokens=len(ids),all_ids_exact=True,all_positions_exact=True,
            native_file=str(args.native),reference='actual comfy.text_encoders.minimax.MiniMaxH3Tokenizer; --cpu, no TE weights/CUDA/model; pure-text positions arange each axis',
            ids=ids.tolist())
args.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({key:result[key] for key in ['tokens','all_ids_exact','all_positions_exact']}))
