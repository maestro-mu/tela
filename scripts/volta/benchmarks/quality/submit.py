"""Submit only the fixed decode node to the dedicated localhost service."""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8291'+path, body,
                                {'Content-Type': 'application/json'}), timeout=60) as response:
        return json.load(response)


def wait_ready():
    deadline = time.monotonic()+60
    while time.monotonic() < deadline:
        try:
            if 'DecodePhase3B1' in request('/object_info/DecodePhase3B1'):
                return
        except urllib.error.URLError:
            pass
        time.sleep(1)
    raise TimeoutError('dedicated Phase3B1 service on localhost:8291 is not ready')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', choices=['reference', 'tela'])
    parser.add_argument('label', choices=['reference', 'tela', 'reference-repeat', 'failure-recovery'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--expect-failure', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    wait_ready()
    graph = {'1': dict(class_type='DecodePhase3B1', inputs=dict(side=args.side, label=args.label,
                                                            fail_after_video=args.expect_failure))}
    begin = time.perf_counter()
    response = request('/prompt', dict(prompt=graph))
    prompt_id = response['prompt_id']
    print(prompt_id, flush=True)
    while time.perf_counter()-begin < 1800:
        history = request('/history/'+prompt_id)
        if prompt_id in history:
            result = dict(prompt_id=prompt_id, graph=graph, wall_s=time.perf_counter()-begin,
                          history=history[prompt_id])
            args.output.write_text(json.dumps(result, indent=2)+'\n')
            success = result['history']['status']['status_str'] == 'success'
            injected = 'Phase3B1 injected failure after full video decode' in json.dumps(result['history'])
            if (args.expect_failure and (success or not injected)) or (not args.expect_failure and not success):
                raise RuntimeError('decode failed: '+str(args.output))
            break
        time.sleep(1)
    else:
        raise TimeoutError(prompt_id)
