#!/usr/bin/env python3
"""Independent arithmetic and input-contract checks for the analytic tool."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import performance_model as pm
from benchmarks.update_model import check_baseline


class PerformanceModelTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(Path(__file__).with_name("example-input.json").read_text())

    def test_projection_cost_is_not_discounted_by_int8_optimization(self):
        point = lambda value: dict(value=value, kind="estimate", source="sweet_inventory")
        self.raw["model"]["projection_fraction"]["value"] = 0
        before = pm.calculate(self.raw)
        self.raw["workloads"]["daily"]["measurements"] = {
            "projection": [{key: point(value) for key, value in dict(m=31222, n=21504, k=5376, seconds=.25).items()}]}
        after = pm.calculate(self.raw)
        for old, new in zip(before["results"], after["results"]):
            if old["workload"] == "daily":
                self.assertAlmostEqual(new["stages"]["gemm_s"] - old["stages"]["gemm_s"], 100)
                self.assertEqual(new["stages"]["conversion_s"], old["stages"]["conversion_s"])

    def test_non_square_operations_and_units(self):
        self.assertEqual(pm.gemm_flops(3, 5, 7), 210)
        self.assertEqual(pm.attention_flops(3, 5, 2, 4), 480)
        self.assertEqual(pm.attention_flops(6, 5, 2, 4), 960)
        self.assertEqual(pm.GB, 1000000000)
        self.assertEqual(pm.GIB, 1073741824)

    def test_roofline_and_overlap_boundaries(self):
        self.assertEqual(pm.roofline(2e12, 3e9, 1, 1), 3)
        self.assertEqual(3 + pm.uncovered_transfer(3, 4, 0), 7)
        self.assertEqual(3 + pm.uncovered_transfer(3, 4, 1), 4)
        self.assertEqual(3 + pm.uncovered_transfer(3, 4, .5), 5.5)

    def test_geometry_oracles(self):
        data = pm.validate(self.raw)
        model = data["model"]
        self.assertEqual([pm.latent_frames(f, model) for f in (1, 5, 22, 141, 243)], [1, 2, 7, 42, 72])
        daily = data["workloads"]["daily"]
        dimensions = pm.shape(daily, daily["forwards"][0], model)
        self.assertEqual(dimensions, {"video":30240, "audio":470, "text":512, "reference":0, "q":31222, "k":31222})
        high = data["workloads"]["high"]
        dimensions = pm.shape(high, high["forwards"][0], model)
        self.assertEqual((dimensions["video"], dimensions["audio"], dimensions["k"]), (74304, 810, 75626))

    def test_explicit_cfg_schedule_and_refiner_once(self):
        self.raw["scenarios"] = {"standard": self.raw["scenarios"]["standard"]}
        self.raw["backends"] = {"initial": self.raw["backends"]["initial"]}
        self.raw["workloads"] = {"daily": self.raw["workloads"]["daily"]}
        first = pm.calculate(self.raw)["results"][0]
        forward = self.raw["workloads"]["daily"]["forwards"][0]
        forward["count"]["value"] = 2
        negative = copy.deepcopy(forward)
        negative.update(branch="unconditional")
        negative["count"]["value"] = 1
        self.raw["workloads"]["daily"]["forwards"].append(negative)
        changed = pm.calculate(self.raw)["results"][0]
        self.assertEqual(changed["forward_count"], 3)
        self.assertAlmostEqual(changed["main_gemm_pflops"], 3.609435045888)
        self.assertAlmostEqual(changed["main_gemm_pflops"] / first["main_gemm_pflops"], 3/8)
        self.assertEqual(changed["stages"]["refiner_s"], first["stages"]["refiner_s"])

    def test_active_queries_do_not_shrink_keys(self):
        data = pm.validate(self.raw)
        workload = data["workloads"]["daily"]
        forward = workload["forwards"][0]
        forward.update(active_rows=30000, reference_rows=720)
        dims = pm.shape(workload, forward, data["model"])
        self.assertEqual((dims["q"], dims["k"]), (30000, 31942))

    def test_stage_sum_bounds_and_residency(self):
        output = pm.calculate(self.raw)
        for result in output["results"]:
            self.assertAlmostEqual(sum(result["stages"].values()), result["total_s"])
            lo, hi = result["dit_overlap_bounds_s"]
            self.assertLessEqual(lo, result["dit_s"])
            self.assertLessEqual(result["dit_s"], hi)
            self.assertGreaterEqual(result["cold_total_s"], result["total_s"])
            if result["scenario"] == "optimistic":
                self.assertEqual(result["streamed_gb"], 0)
                self.assertEqual(result["memory"]["ring_gib"], 0)
        daily = next(r for r in output["results"] if r["workload"]=="daily")
        self.assertAlmostEqual(daily["main_compute_lower_s"], 185.7598099456)
        self.assertAlmostEqual(daily["memory"]["main_weights_gib"], 17.9443359375)

    def test_missing_and_unmatched_baseline(self):
        baseline = self.raw["workloads"]["daily"]["comfy_total_s"]
        baseline.update(value=None, kind="missing")
        output = pm.calculate(self.raw)
        self.assertEqual(output["inputs"], self.raw)
        for row in output["results"]:
            if row["workload"] == "daily":
                self.assertIsNone(row["speedup_estimate"])
                self.assertIsNone(row["conditional_ratio"])
        baseline.update(value=1200, kind="measured")
        for row in pm.calculate(self.raw)["results"]:
            if row["workload"] == "daily":
                self.assertEqual(row["comparison"], "unavailable")

    def test_fractional_checkpoint_size(self):
        self.raw["model"]["dit_weights_gib"]["value"] = 20.5
        pm.calculate(self.raw)

    def test_measured_shape_overrides_are_exact_and_do_not_change_identity(self):
        point = lambda value: dict(value=value, kind="measured", source="sweet_inventory")
        workload = self.raw["workloads"]["daily"]
        before = pm.calculate(self.raw)["results"][0]
        workload["measurements"] = {
            "attention": [{key: point(value) for key, value in dict(q=31222, k=31222, heads=56, dim=128, seconds=1.25).items()}],
            "gemm": [{key: point(value) for key, value in dict(m=31222, n=21504, k=5376, seconds=.3).items()}],
        }
        after = pm.calculate(self.raw)["results"][0]
        self.assertEqual(after["signature"], before["signature"])
        self.assertEqual(after["stages"]["attention_s"], 500)
        self.assertNotEqual(after["stages"]["gemm_s"], before["stages"]["gemm_s"])
        workload["measurements"]["attention"][0]["q"]["value"] = 31221
        unmatched = pm.calculate(self.raw)["results"][0]
        self.assertEqual(unmatched["stages"]["attention_s"], before["stages"]["attention_s"])
        workload["measurements"]["attention"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate measurement"):
            pm.calculate(self.raw)

    def test_measured_sensitivity_replaces_measurement_with_efficiency_sweep(self):
        point = lambda value: dict(value=value, kind="measured", source="sweet_inventory")
        self.raw["workloads"]["daily"]["measurements"] = {
            "attention": [{key: point(value) for key, value in dict(q=31222, k=31222, heads=56, dim=128, seconds=1.25).items()}]}
        points = [p for p in pm.sensitivity(self.raw) if p["workload"] == "daily" and p["parameter"] == "attention_eff"]
        self.assertEqual(len(points), 3)
        self.assertGreater(points[0]["total_s"], points[-1]["total_s"])

    def test_conversion_measurements_include_every_matrix_once(self):
        point = lambda value: dict(value=value, kind="estimate", source="assumptions")
        model = pm.validate(self.raw)["model"]
        self.raw["workloads"]["daily"]["measurements"] = {"conversion": [
            {key: point(value) for key, value in dict(m=31222, n=n, k=k, seconds=2).items()}
            for n, k in pm.matrices(model)]}
        results = pm.calculate(self.raw)["results"]
        self.assertEqual(results[0]["stages"]["conversion_s"], 400 * 4 * 2)
        fused = next(r for r in results if r["workload"] == "daily" and r["backend"] == "optimized")
        self.assertEqual(fused["stages"]["conversion_s"], 0)

    def test_baseline_adoption_rejects_different_compute_and_incomplete_runs(self):
        path = Path(__file__).resolve().parents[2] / "docs/volta/benchmarks/comfy-daily141-manifest.json"
        baseline = json.loads(path.read_text())
        check_baseline(baseline)
        for change in [
            lambda d: d["graph"]["7"]["inputs"].update(sampler_name="euler"),
            lambda d: d["graph"]["1"]["inputs"].update(unet_name="standard-H3.safetensors"),
            lambda d: d["graph"]["7"]["inputs"].update(cfg=2),
            lambda d: d["forwards"].pop(),
            lambda d: next(e for e in d["forwards"] if e["event"] == "forward_end").update(finite=False),
        ]:
            candidate = copy.deepcopy(baseline)
            change(candidate)
            with self.assertRaises(ValueError):
                check_baseline(candidate)

    def test_fp32_attention_cannot_be_adopted_as_fp16(self):
        row = dict(length=31222, heads=56, dim=128, passed=True, dtype="torch.float32 Q/K/V/output", reference_peak_tflops=14,
                   kernels=[], forward_with_layout=dict(kernels=[]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attention.json"
            path.write_text(json.dumps(dict(results=[row])))
            result = subprocess.run([sys.executable, str(Path(__file__).parent / "benchmarks/update_model.py"),
                "--attention", str(path), "--snapshot", str(Path(directory) / "snapshot.json"),
                "--output", str(Path(directory) / "output.json")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must be FP16", result.stderr)

    def test_matrix_traffic_and_cast_oracle(self):
        hardware = {"hbm_gbs": 1, "tensor_tflops": 1e6, "fp32_tflops": 1}
        scenario = {"chunk_rows": 2, "hbm_eff": 1, "cast_eff": 1, "gemm_eff": 1, "fp32_eff": 1}
        backend = {"mode": "materialized", "gemm_scale": 1}
        gemm, cast = pm.matrix_time(3, 5, 7, hardware, scenario, backend)
        self.assertAlmostEqual(gemm, 242 / 1e9)
        self.assertAlmostEqual(cast, 258 / 1e9)
        backend["mode"] = "fused"
        gemm, cast = pm.matrix_time(3, 5, 7, hardware, scenario, backend)
        self.assertAlmostEqual(gemm, 121 / 1e9)
        self.assertEqual(cast, 0)

    def test_cached_queries_require_full_prefill(self):
        forward = self.raw["workloads"]["daily"]["forwards"][0]
        forward["active_rows"] = copy.deepcopy(forward["text_rows"])
        forward["active_rows"]["value"] = 31000
        with self.assertRaisesRegex(ValueError, "prefill"):
            pm.calculate(self.raw)
        prefill = copy.deepcopy(forward)
        del prefill["active_rows"]
        prefill["count"]["value"] = 1
        forward["count"]["value"] = 7
        self.raw["workloads"]["daily"]["forwards"].insert(0, prefill)
        pm.calculate(self.raw)

    def test_conditional_and_complete_measured_baseline(self):
        output = pm.calculate(self.raw)
        self.assertTrue(all(r["speedup_estimate"] is None for r in output["results"]))
        self.assertTrue(all(r["conditional_ratio"] is None for r in output["results"] if r["backend"]=="weight_only"))
        for row in output["results"]:
            if row["backend"] != "weight_only":
                budget = self.raw["workloads"][row["workload"]]["comfy_total_s"]["value"]
                self.assertEqual(row["comparison"], "conditional_budget")
                self.assertAlmostEqual(row["conditional_ratio"], budget / row["total_s"])
        workload = self.raw["workloads"]["daily"]
        workload["fixture_id"] = "synthetic-contract-test-only"
        workload["identity"].update(quality="validated", prompt_sha256="1"*64, reference_sha256="none", negative_prompt_sha256="none", seed="42")
        workload["comfy_total_s"]["kind"] = "measured"
        data = pm.validate(self.raw)
        workload["comfy_scope"] = pm.signature(data["workloads"]["daily"], data["model"], data["hardware"])
        for r in pm.calculate(self.raw)["results"]:
            if r["workload"]=="daily" and r["backend"]!="weight_only":
                self.assertEqual(r["comparison"], "matched_baseline_over_estimate")
                self.assertGreater(r["speedup_estimate"], 0)
        workload["identity"]["prompt_sha256"] = "2"*64
        self.assertTrue(all(r["speedup_estimate"] is None for r in pm.calculate(self.raw)["results"]))
        workload["identity"]["prompt_sha256"] = "1"*64
        workload["identity"]["quality"] = "unverified"
        self.assertTrue(all(r["speedup_estimate"] is None for r in pm.calculate(self.raw)["results"]))
        workload["identity"] = {"anything": "x"}
        with self.assertRaises(ValueError):
            pm.calculate(self.raw)

    def test_inapplicable_sensitivity_points_do_not_abort(self):
        self.raw["workloads"]["daily"]["forwards"][0]["count"]["value"] = 7
        points = pm.sensitivity(self.raw)
        self.assertTrue(any(p.get("status")=="inapplicable_noninteger_forwards" for p in points))
        self.raw["scenarios"]["standard"]["other_vram_gib"]["value"] = 4.5
        pm.calculate(self.raw)
        points = pm.sensitivity(self.raw)
        self.assertTrue(any(p.get("status")=="infeasible_memory_plan" for p in points))

    def test_reject_invalid_inputs(self):
        mutations = [
            lambda d: d["hardware"]["vram_gib"].update(value=1),
            lambda d: d["hardware"]["hbm_gbs"].update(value=0),
            lambda d: d["model"]["blocks"].update(value=True),
            lambda d: d["model"]["heads"].update(value=-1),
            lambda d: d["model"]["hidden"].update(value=2**32),
            lambda d: d["workloads"]["daily"]["frames"].update(value=144),
            lambda d: d["workloads"]["daily"]["forwards"][0]["text_rows"].update(value=0),
            lambda d: d["model"]["hidden"].update(value=2.5),
            lambda d: d["model"]["blocks"].update(value=None),
            lambda d: d["model"]["blocks"].pop("source"),
            lambda d: d["scenarios"]["standard"]["gemm_eff"].update(value=1.1),
            lambda d: d["scenarios"]["standard"]["overlap"].update(value=1.1),
            lambda d: d["scenarios"]["standard"]["resident_fraction"].update(value=2),
            lambda d: d["model"].update(unknown={"value":1,"kind":"estimate","source":"assumptions"}),
            lambda d: d["model"]["blocks"].update(source="unknown"),
            lambda d: d["model"]["aux_ops_per_row"].update(value=float("inf")),
            lambda d: d["model"]["aux_ops_per_row"].update(value=1e308),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                data = copy.deepcopy(self.raw)
                mutate(data)
                with self.assertRaises((ValueError, OverflowError)):
                    pm.calculate(data)

    def test_cli_nonfinite_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for bad in ("NaN", "Infinity", "-Infinity", "1e309"):
                with self.subTest(value=bad):
                    path.write_text('{"schema_version": '+bad+'}')
                    result = subprocess.run([sys.executable, str(Path(pm.__file__)), "--input", str(path)], text=True, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("error:", result.stderr)


if __name__ == "__main__":
    unittest.main()
