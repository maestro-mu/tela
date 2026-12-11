"""Adapt the preserved 85-case harnesses to the scoped PR source ownership."""
import argparse
from pathlib import Path

SCRIPTS = {
    'a16': 'scripts/volta/mutation_a16.py',
    'component': 'scripts/volta/mutation_component.py',
    'integration': 'scripts/volta/mutation_integration.py',
    'trajectory': 'scripts/volta/benchmarks/trajectory/mutate.py',
    'native': 'scripts/volta/benchmarks/native_pipeline/mutate.py',
    'request': 'scripts/volta/benchmarks/native_pipeline/mutate_request.py',
    'slots': 'scripts/volta/benchmarks/trajectory/mutate_slots.py',
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, path in SCRIPTS.items():
        body = (repo / path).read_text()
        if name == 'integration':
            body = body.replace('linear::compat::disjoint', 'kernels::disjoint')
        (args.output / (name + '.py')).write_text(body)
