#!/usr/bin/env python3
"""Prove that the real CPU Slots regression rejects a partial two-vector commit."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--build',type=Path,required=True)
 args=p.parse_args()
 build=args.build.resolve()
 folder=build/'mutation_slots'
 include=folder/'include/core'
 include.mkdir(parents=True,exist_ok=True)
 body=Path('native/src/core/arena.h').read_text()
 old='''    slots_.reserve(slots_.size() + 1);
    targets_.reserve(targets_.size() + 1);
    slots_.push_back({count * width, first, last});'''
 new='''    slots_.push_back({count * width, first, last});
    targets_.reserve(targets_.size() + 1);'''
 if body.count(old)!=1:raise ValueError('Slots mutation anchor changed')
 (include/'arena.h').write_text(body.replace(old,new))
 entries=json.loads((build/'compile_commands.json').read_text())
 entry=next(e for e in entries if e['file'].endswith('tests/cpu/core_arena.cpp'))
 command=shlex.split(entry['command'])
 command.insert(1,'-I'+str(folder/'include'))
 obj=folder/'mutant.o'
 command[command.index('-o')+1]=str(obj)
 subprocess.run(command,cwd=entry['directory'],check=True,capture_output=True)
 executable=folder/'test_core_arena'
 subprocess.run(['g++-14',str(obj),str(build/'libh3_core.a'),'-L/usr/local/cuda/lib64','-Wl,-rpath,/usr/local/cuda/lib64',
  '-lcudart','-ldl','-pthread','-o',str(executable)],check=True,capture_output=True)
 r=subprocess.run([str(executable)],text=True,capture_output=True)
 killed=r.returncode==1 and 'typed slots preserve state' in r.stderr
 print(json.dumps(dict(case='slots_atomic',killed=killed,returncode=r.returncode,error=r.stderr.strip())))
 if not killed:raise RuntimeError('non-atomic Slots mutation escaped')


if __name__=='__main__':main()
