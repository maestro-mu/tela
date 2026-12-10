import copy
import hashlib
import json
from pathlib import Path
import unittest

import phase2c2_model as model


class NumericPolicyBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("scripts/volta/phase-2c.2-input.json").read_text())
        cls.config["gemm"] = "docs/volta/benchmarks/phase-2b-rework-gemm.json"
        cls.data = {name: json.loads(Path(cls.config[name]).read_text()) for name in
                    ("gemm", "previous", "base", "comparison", "previous_budget")}
        historical = json.loads(Path("docs/volta/benchmarks/phase-2b-rework-attention.json").read_text())
        cases = []
        for case in historical["results"]:
            strict = copy.deepcopy(case["rounds"][0]["after"])
            normal = copy.deepcopy(strict)
            saved = 2 * ((16 * case["length"] * 56 + 255) // 256 * 256) + 256
            normal["workspace_bytes"] -= saved
            normal["minimum_live_bytes"] -= saved
            cases.append(dict(length=case["length"], policies=dict(normal=normal, strict=strict, diagnostic=copy.deepcopy(strict))))
        cls.data["attention"] = dict(passed=True, results=cases)

    def test_policy_capacity_solver_and_conditional_costs(self):
        result = model.calculate(self.config, **self.data)
        self.assertEqual(len(result["recommended_by_margin"]) + len(result["infeasible"]), 3 * 45)
        self.assertEqual({r["numeric_policy"] for r in result["results"]}, set(model.POLICIES))
        self.assertFalse(result["semantic_sensitivity"])
        for row in result["results"]:
            self.assertTrue(row["reuse_staged_q"])
            self.assertLessEqual(row["peak_gib"] + row["margin_gib"], self.config["capacity_gib"] + 1e-10)
            self.assertAlmostEqual(row["total_s"], sum(row["stages"].values()))
            self.assertEqual(row["stages"]["conversion_s"], 0)
            self.assertEqual(row["fallback_reserve_gib"], 0)
            self.assertFalse(row["fallback_implemented"])
            self.assertFalse(row["integrated_allocator_measured"])
            self.assertIsNone(row["real_scaled_frequency"])
        best = {(r["workload"], r["scenario"], r["margin_gib"], r["numeric_policy"]): r for r in result["recommended_by_margin"]}
        for key, strict in best.items():
            if key[-1] != "strict":
                continue
            normal = best[*key[:3], "normal"]
            self.assertLessEqual(normal["total_s"], strict["total_s"] + 1e-8)
            self.assertLess(normal["phase_working_gib"]["qkv_prepare"], strict["phase_working_gib"]["qkv_prepare"])
            if normal["peak_gib"] > strict["peak_gib"] + 1e-8:
                self.assertGreater(normal["resident_blocks"], strict["resident_blocks"])
            self.assertEqual(strict["total_s"], best[*key[:3], "diagnostic"]["total_s"])

    def test_rejects_false_qualification_missing_policy_and_bad_scratch(self):
        for key, value in [("passed", False), ("admission", 64), ("admission", False), ("finite_all", False),
                           ("minimum_live_bytes", 1), ("sampled_rows", [0])]:
            report = copy.deepcopy(self.data["attention"])
            report["results"][0]["policies"]["normal"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.normalized(report)
        report = copy.deepcopy(self.data["attention"])
        report["results"][0]["policies"].pop("strict")
        with self.assertRaises(ValueError):
            model.normalized(report)
        report = copy.deepcopy(self.data["attention"])
        report["results"][0]["policies"]["normal"]["workspace_bytes"] += 256
        report["results"][0]["policies"]["normal"]["minimum_live_bytes"] += 256
        with self.assertRaises(ValueError):
            model.normalized(report)
        report = copy.deepcopy(self.data["attention"])
        report["results"][0]["policies"]["normal"]["timing"][0]["samples"][0]["total_ms"] *= 2
        with self.assertRaises(ValueError):
            model.normalized(report)

    def test_real_semantic_cost_is_matched_and_explicit_sensitivity(self):
        real = dict(performance=[dict(length=30801, policy="normal", heads=56, admission=0, leaf="semantic",
            finite_all=True, passed=True, attention_ms=1000, numeric_gates=dict(raw_strict_passed=True)),
            dict(length=30801, policy="normal", heads=56, admission=0, leaf="semantic",
            finite_all=True, passed=False, attention_ms=2000, numeric_gates=dict(raw_strict_passed=False))])
        result = model.calculate(self.config, **self.data, real_attention=real)
        self.assertTrue(result["semantic_sensitivity"])
        defaults = {(r["workload"], r["scenario"], r["margin_gib"]): r for r in result["recommended_by_margin"]
                    if r["numeric_policy"] == "normal"}
        for row in result["semantic_sensitivity"]:
            self.assertEqual(row["numeric_policy"], "normal")
            self.assertEqual(row["workload"], "practical-141")
            self.assertEqual(row["real_measurements"], 2)
            self.assertEqual(row["real_semantic_median_ms"], 1500)
            self.assertEqual(row["numeric_qualification"]["raw_strict_passed"], dict(passed=1, failed=1, unknown=0))
            self.assertFalse(row["successful_generation_claim"])
            original = defaults[row["workload"], row["scenario"], row["margin_gib"]]
            if row["semantic_fraction_assumed"] == 0:
                self.assertEqual(row["total_s_fixed_residency"], original["total_s"])
            else:
                self.assertGreater(row["total_s_fixed_residency"], original["total_s"])
        for key, value in [("finite_all", False), ("admission", 32), ("heads", 1), ("leaf", "full"), ("length", 30802)]:
            bad = copy.deepcopy(real)
            bad["performance"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.calculate(self.config, **self.data, real_attention=bad)

    def test_no_double_counting_and_inputs_immutable(self):
        before = copy.deepcopy(self.data)
        hashes = {name: hashlib.sha256(Path(self.config[name]).read_bytes()).hexdigest() for name in
                  ("gemm", "previous", "base", "comparison", "previous_budget")}
        one = model.calculate(self.config, **self.data)
        self.assertEqual(one, model.calculate(self.config, **self.data))
        self.assertEqual(before, self.data)
        self.assertEqual(hashes, {name: hashlib.sha256(Path(self.config[name]).read_bytes()).hexdigest() for name in hashes})
        for value in (1.2, True):
            config = copy.deepcopy(self.config)
            config["attention_future_gain"] = value
            with self.assertRaises(ValueError):
                model.calculate(config, **self.data)
        config = copy.deepcopy(self.config)
        config["semantic_frequencies"] = [float("nan")]
        with self.assertRaises(ValueError):
            model.calculate(config, **self.data)

    def test_gemm_policy_uses_its_own_qualified_cold_cost(self):
        row = copy.deepcopy(next(r for r in self.data["gemm"]["results"] if r["input_dtype"] == "torch.float32"))
        row["policies"] = {}
        for index, policy in enumerate(model.POLICIES):
            timings = copy.deepcopy(row["timings"])
            timings["production_cold"]["median_ms"] *= index+1
            row["policies"][policy] = dict(passed=True, finite_all=True, status=0, warnings=0,
                sampled_bit_exact_to_normal=True, original_per_cell_bound_pass=True, error=row["error"], timings=timings)
        report = dict(passed=True, results=[row])
        saved = copy.deepcopy(report)
        for index, policy in enumerate(model.POLICIES):
            selected = model.gemm_for_policy(report, policy)["results"][0]
            self.assertEqual(selected["timings"]["production_cold"]["median_ms"],
                row["timings"]["production_cold"]["median_ms"] * (index+1))
        self.assertEqual(saved, report)
        for key, value in (("passed", False), ("status", False), ("status", 2), ("warnings", 2),
                           ("sampled_bit_exact_to_normal", False), ("original_per_cell_bound_pass", False)):
            bad = copy.deepcopy(report)
            bad["results"][0]["policies"]["normal"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.gemm_for_policy(bad, "normal")


if __name__ == "__main__":
    unittest.main()
