#!/usr/bin/env python3
"""Run the repo-local Volta Python suites without importing Comfy custom-node packages."""
import importlib.util
from pathlib import Path
import sys
import unittest


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    folders = [here.parents[1], here.parent]
    sys.path[:0] = list(map(str, folders))
    suite = unittest.TestSuite()
    paths = [x for folder in folders for x in sorted(folder.glob('test_*.py'))]
    paths.append(here/'test_fixture.py')
    for i, path in enumerate(paths):
        spec = importlib.util.spec_from_file_location(f'volta_python_{i}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    raise SystemExit(0 if unittest.TextTestRunner().run(suite).wasSuccessful() else 1)
