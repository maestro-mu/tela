"""Prove new PR admission tests by mutating isolated production object copies."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

CASES = {
    'status_read': ('kernels/norm/f32.cu', 'kernels::disjoint(binding(status,1), input);', '(void)input;', 'contract', 2),
    'output_metadata': ('kernels/norm/f32.cu', 'kernels::disjoint(output, metadata);', '(void)metadata;', 'contract', 2),
    'dual_status': ('kernels/norm/f32.cu', 'kernels::disjoint(binding(dual, std::size_t(rows) * cols * 2), binding(status, 1));', '(void)dual;', 'contract', 1),
    'early_decode_shape': ('models/h3/pipeline_dense.cpp', 'vae::check_fp16_decode_shape(geometry.video_t,geometry.height/16,geometry.width/16);', '(void)geometry;', 'pipeline', 1),
    'unsupported_tuning': ('models/h3/pipeline_dense.cpp', 'o.attention.qkv_chunk>0 || !o.attention.swiglu_quant ||', '', 'pipeline', 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--run-only', action='store_true')
    for key in ('model', 'models', 'prompt', 'fixture'):
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    entries = json.loads((build / 'compile_commands.json').read_text())
    cache = {}
    for line in (build / 'CMakeCache.txt').read_text().splitlines():
        if '=' in line and not line.startswith(('#', '//')):
            key, value = line.split('=', 1)
            cache[key.split(':')[0]] = value
    cuda_lib = Path(cache['CMAKE_CUDA_COMPILER']).parent.parent / 'lib64'
    for name, (suffix, old, new, test, count) in CASES.items():
        folder = build / 'mutation_pr1' / name
        folder.mkdir(parents=True, exist_ok=True)
        binary = folder / 'test'
        if not args.run_only:
            entry = next(x for x in entries if x['file'].endswith(suffix))
            source = Path(entry['file'])
            body = source.read_text()
            if body.count(old) != count:
                raise ValueError((name, 'changed mutation anchor', body.count(old)))
            mutant, obj = folder / source.name, folder / 'mutant.o'
            mutant.write_text(body.replace(old, new))
            command = shlex.split(entry['command'])
            command[command.index(str(source))] = str(mutant)
            command[command.index('-o') + 1] = str(obj)
            if '-MF' in command:
                command[command.index('-MF') + 1] = str(folder / 'mutant.d')
            subprocess.run(command, cwd=entry['directory'], check=True, capture_output=True)
            libraries = ['h3_volta', 'h3_core'] if test == 'contract' else [
                'h3_engine', 'h3_volta_pipeline', 'h3_volta_text', 'h3_volta_codecs',
                'h3_volta_dit', 'h3_volta_nn', 'h3_volta', 'h3_core']
            subprocess.run([
                cache['CMAKE_CXX_COMPILER'],
                str(build / f'CMakeFiles/test_volta_{test}.dir/tests/volta/{test}.cpp.o'), str(obj),
                '-Wl,--start-group', *[str(build / f'lib{x}.a') for x in libraries], '-Wl,--end-group',
                '-L' + str(cuda_lib), '-Wl,-rpath,' + str(cuda_lib),
                '-lcudart', '-lcublasLt', '-ldl', '-pthread', '-o', str(binary)], check=True, capture_output=True)
        if not args.compile_only:
            command = [str(binary)]
            if test == 'pipeline':
                output = tempfile.mkdtemp(prefix='run-', dir=folder)
                command += list(map(str, [args.model, args.models, args.prompt, output, args.fixture, '--request-only']))
            result = subprocess.run(command, capture_output=True, text=True)
            killed = result.returncode == 1 and f'volta_{test} FAILED:' in result.stderr
            print(json.dumps(dict(case=name, killed=killed, returncode=result.returncode,
                                  error=result.stderr.strip())), flush=True)
            if not killed:
                raise RuntimeError('mutation escaped: ' + name)


if __name__ == '__main__':
    main()
