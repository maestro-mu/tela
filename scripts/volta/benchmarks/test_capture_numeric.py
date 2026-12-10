"""CPU checks for the dedicated capture hook's tensor boundaries and provenance."""

import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        package = types.ModuleType("comfy")
        ldm = types.ModuleType("comfy.ldm")
        minimax = types.ModuleType("comfy.ldm.minimax")
        model = types.ModuleType("comfy.ldm.minimax.model")
        ops = types.ModuleType("comfy.ops")
        model.MiniMaxH3Model = type("Model", (), dict(forward=lambda *a, **k: None))
        model.Attention = type("Attention", (), dict(forward=lambda *a, **k: None))
        model.optimized_attention = lambda *a, **k: None
        ops.linear_input_act = lambda *a, **k: None
        package.ldm, package.ops = ldm, ops
        ldm.minimax, minimax.model = minimax, model
        modules = {"comfy": package, "comfy.ldm": ldm, "comfy.ldm.minimax": minimax,
                   "comfy.ldm.minimax.model": model, "comfy.ops": ops}
        self.modules = modules
        with patch.dict(sys.modules, modules), patch.dict(os.environ,
                VOLTA_NUMERIC_DIR=self.directory.name, VOLTA_NUMERIC_FULL_GEMM="1"):
            self.hook = runpy.run_path(str(Path(__file__).with_name("capture_numeric.py")))
        self.root = Path(self.directory.name)
        self.hook["STATE"].update(step=0, block=0, selected=True, segments=[(0, 3, "text"), (3, 40, "video")])

    def test_actual_linear_input_full_and_stratified_are_preserved(self):
        x = torch.arange(40 * 256, dtype=torch.float32).reshape(40, 256) / 7
        self.hook["capture_gemm"]("qkv", x)
        captured = torch.load(self.root / "gemm-step0-block0-qkv.pt", weights_only=True)
        self.assertTrue(torch.equal(captured["full_x"], x))
        self.assertTrue(torch.equal(captured["x"], x[captured["rows"]]))
        self.assertTrue({0, 2, 3, 39}.issubset(captured["rows"]))
        self.assertEqual(captured["boundary"], "actual linear module input")

    def test_swiglu_source_and_derived_boundary_stay_distinct(self):
        source = torch.arange(40 * 512, dtype=torch.float32).reshape(40, 512) / 1024 - 5
        self.hook["capture_gemm"]("fc2", source, "swiglu")
        captured = torch.load(self.root / "gemm-step0-block0-fc2.pt", weights_only=True)
        raw = torch.load(self.root / captured["preactivation"]["file"], weights_only=True)
        self.assertTrue(torch.equal(raw, source))
        self.assertEqual(tuple(captured["full_x"].shape), (40, 256))
        self.assertIn("fused hidden is not materialized", captured["boundary"])

    def test_attention_layout_and_source_are_preserved(self):
        qkv = [torch.arange(1 * 2 * 40 * 8).reshape(1, 2, 40, 8).float() + i for i in range(3)]
        self.hook["optimized"](*qkv)
        for key, tensor in zip(("q", "k", "v"), qkv):
            captured = torch.load(self.root / f"step0-block0-{key}.pt", weights_only=True)
            self.assertTrue(torch.equal(captured, tensor[0].transpose(0, 1)))
        record = json.loads((self.root / "statistics.jsonl").read_text())
        self.assertEqual(record["segments"], [[0, 3, "text"], [3, 40, "video"]])
        self.assertEqual(record["tensors"]["q"]["shape"], [40, 2, 8])

    def test_unselected_scope_cannot_capture_and_overwrite_fails(self):
        x = torch.ones(40, 256)
        self.hook["STATE"]["selected"] = False
        self.hook["capture_gemm"]("qkv", x)
        self.assertEqual(list(self.root.iterdir()), [])
        self.hook["STATE"]["selected"] = True
        self.hook["capture_gemm"]("qkv", x)
        with self.assertRaisesRegex(RuntimeError, "overwrite"):
            self.hook["capture_gemm"]("qkv", x)

    def test_trajectory_ignores_refiner_attention(self):
        with patch.dict(sys.modules, self.modules), patch.dict(os.environ, VOLTA_SCALING_DIR=self.directory.name):
            hook = runpy.run_path(str(Path(__file__).with_name("capture_scaling.py")))
        hook["attention_forward"](types.SimpleNamespace(), torch.ones(1, 128))
        hook["optimized"](*[torch.ones(1, 2, 3, 128) for _ in range(3)])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_trajectory_scans_full_rows_across_chunk_boundaries(self):
        with patch.dict(sys.modules, self.modules), patch.dict(os.environ, VOLTA_SCALING_DIR=self.directory.name):
            hook = runpy.run_path(str(Path(__file__).with_name("capture_scaling.py")))
        tensor = torch.ones(1, 2, 2051, 128)
        tensor[0, 0, -1, 0] = 64
        tensor[0, 1] = 2**-20
        record = hook["summarize"](tensor)
        self.assertEqual(record["full_head_peak"], [64, 2**-20])
        self.assertEqual(record["scaled_rows"], [1, 2051])
        self.assertEqual(record["head_common_exponent"], [2, -24])
        self.assertTrue(record["finite"])


if __name__ == "__main__":
    unittest.main()
