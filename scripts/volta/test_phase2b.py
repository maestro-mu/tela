#!/usr/bin/env python3
"""Regression checks for measured-shape/provenance boundaries in Phase 2B."""

import copy
import json
from pathlib import Path
import unittest

import bridge_analysis
import performance_model as pm
import phase2b_model


class Phase2BTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.source = json.loads((root / "scripts/volta/phase-2a-input.json").read_text())
        self.leaf = json.loads((root / "docs/volta/benchmarks/phase-2b-leaf.json").read_text())
        self.model = pm.validate(self.source)["model"]

    def test_requires_exact_production_shape_set_and_valid_times(self):
        for field, value in [("n", 21505), ("median_s", float("nan"))]:
            broken = copy.deepcopy(self.leaf)
            row = next(r for r in broken["cases"] if r.get("m") == 30801)
            row[field] = value
            with self.assertRaises(ValueError):
                phase2b_model.checked_cases(broken, self.model)
        broken = copy.deepcopy(self.leaf)
        row = next(r for r in broken["cases"] if r.get("m") == 30801)
        row["phase_single_warm_call"]["dot_and_sum_s"] = -1
        with self.assertRaisesRegex(ValueError, "stage timing"):
            phase2b_model.checked_cases(broken, self.model)

    def test_input_is_preserved_and_only_matched_shapes_recalibrate(self):
        before = copy.deepcopy(self.source)
        changed = phase2b_model.update(self.source, self.leaf)
        self.assertEqual(before, self.source)
        for name in ["daily-141", "daily-158", "high"]:
            self.assertEqual(self.source["workloads"][name], changed["workloads"][name])
        measured = changed["workloads"]["practical-141"]["measurements"]
        self.assertEqual(len(measured["projection"]), 4)
        self.assertTrue(all(p["seconds"]["kind"] == "estimate" for p in measured["projection"]))
        self.assertTrue(all(r["speedup_estimate"] is None for r in pm.calculate(changed)["results"]))

    def test_scale_does_not_prove_small_values_preserved(self):
        analysis = bridge_analysis.analyze()
        self.assertEqual(analysis["raw_half"]["overflow"], 6)
        self.assertEqual(analysis["power_of_two"]["overflow"], 0)
        self.assertEqual(analysis["power_of_two"]["nonzero_lost"], 4)
        self.assertFalse(analysis["broad_power_of_two"]["exact"])


if __name__ == "__main__":
    unittest.main()
