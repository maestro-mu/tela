#!/usr/bin/env python3
"""Submit the established CC0 toy boat without TE/VAE implementation changes or decoding."""
import argparse
import json
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_baseline import graph, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8290')
    parser.add_argument('--output', required=True)
    parser.add_argument('--text-only', action='store_true')
    parser.add_argument('--refiner-check', action='store_true')
    args = parser.parse_args()
    fixture = graph(640, 1152, 141, 8, '10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors', 'lcm', 'simple')
    fixture = {k: v for k, v in fixture.items() if int(k) <= 7}
    fixture['8'] = dict(class_type='SavePhase3ALatent', inputs=dict(samples=['7', 0]))
    if args.text_only:
        fixture = {k: v for k, v in fixture.items() if k in ('2', '3')}
        fixture['8'] = dict(class_type='SavePhase3AText', inputs=dict(conditioning=['3', 0]))
    if args.refiner_check:
        fixture = {k: v for k, v in fixture.items() if k == '1'}
        fixture['8'] = dict(class_type='CheckPhase3ARefiner', inputs=dict(model=['1', 0]))
    response = request(args.url, '/prompt', dict(prompt=fixture, client_id=str(uuid.uuid4())))
    path = Path(args.output)
    path.write_text(json.dumps(dict(prompt_id=response['prompt_id'], graph=fixture), indent=2) + '\n')
    while True:
        history = request(args.url, '/history/' + response['prompt_id'])
        if response['prompt_id'] in history:
            value = history[response['prompt_id']]
            path.write_text(json.dumps(dict(prompt_id=response['prompt_id'], graph=fixture, status=value['status']), indent=2) + '\n')
            print(json.dumps(value['status']), flush=True)
            return 0 if value['status'].get('status_str') == 'success' else 1
        time.sleep(2)


if __name__ == '__main__':
    raise SystemExit(main())
