import copy
import json
from pathlib import Path
import unittest

from collect_integration import compact
from phase2d_model import calculate, caller_costs, refit, schedules


class IntegrationEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("scripts/volta/phase-2d-input.json").read_text())
        cls.data = {name: json.loads(Path(cls.config[name]).read_text())
                    for name in ("previous", "blocks", "shapes", "streaming", "representative")}
        cls.profiles = [json.loads(Path(p).read_text()) for p in cls.config["profiles"]]

    def test_budget_keeps_fixed_projection_and_removes_unimplemented_fallback(self):
        old = next(r for r in self.data["previous"]["trajectory_sensitivity"]
                   if r["workload"] == "practical-141" and r["scenario"] == "standard" and r["margin_gib"] == 1)
        result = refit(old, 389, 400)
        self.assertAlmostEqual(result["stages"]["fixed_projection_estimate_s"], 21.122187191884246)
        self.assertAlmostEqual(result["legacy_main_gemm_fallback_removed_s"], 5.58950814721336)
        self.assertAlmostEqual(result["total_excluding_load_s"], result["total_s"] - result["stages"]["load_configure_s"])
        self.assertNotIn("conditional_comfy_ratio", result)
        self.assertNotIn("peak_gib", result)
        self.assertEqual(result["previous_capacity_estimate"]["peak_gib"], old["peak_gib"])

    def test_failed_oracles_and_sequence_are_never_deferred(self):
        for key, subkey in (("status", "ok"), ("replay_status", "ok"),
                            ("two_block_sequence", "ok"), ("two_block_finite", "finite"), ("fp64_final", "passed")):
            broken = copy.deepcopy(self.data["blocks"])
            broken["results"][0][key][subkey] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                caller_costs(broken)
        for key in ("norm1", "qkv", "out_projection_local", "gate_residual_local", "mlp_gate_residual_local"):
            broken = copy.deepcopy(self.data["blocks"])
            next(r for r in broken["results"] if r["rows"] == 30801)["long_fp64"][key]["passed"] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                caller_costs(broken)

    def test_qualified_measurements_and_required_dma_cannot_be_replaced(self):
        broken = copy.deepcopy(self.data)
        replacement = copy.deepcopy(next(r for r in broken["blocks"]["results"] if r["rows"] == 30801))
        replacement.pop("long_fp64")
        broken["shapes"]["results"].append(replacement)
        with self.assertRaisesRegex(ValueError, "replace"):
            calculate(self.config, **broken, profiles=self.profiles)
        with self.assertRaisesRegex(ValueError, "three required DMA"):
            calculate(self.config, **self.data, profiles=[])

    def test_streamed_identity_and_nonempty_schedule_are_required(self):
        for key in ("identity", "empty_trials", "empty_timeline"):
            broken = copy.deepcopy(self.data["streaming"])
            row = next(r for r in broken["results"] if r["legal"] and r["resident"] < 50)
            if key == "identity": row["sampled_weight_identity_to_resident"] = False
            elif key == "empty_trials": row["trials"] = []
            else: row["trials"][0]["timeline"] = []
            with self.subTest(key=key), self.assertRaises(ValueError):
                schedules(broken)

    def test_publishing_strips_sampled_tensor_values(self):
        report = dict(completed=True, results=[dict(legal=True, verification_bits=list(range(800)))])
        result = compact(report)
        self.assertNotIn("verification_bits", result["results"][0])
        self.assertEqual(len(result["results"][0]["verification_sha256"]), 64)
        self.assertEqual(len(report["results"][0]["verification_bits"]), 800)

    def test_full_recalculation_preserves_non_generation_boundary(self):
        report = calculate(self.config, **self.data, profiles=self.profiles)
        self.assertFalse(report["phase3_started"])
        self.assertFalse(report["full_model_measured"])
        self.assertEqual(len(report["practical141"]), 3)
        self.assertEqual(set(report["caller_points"]), {30801, 34457, 31222, 34878, 75626})
        self.assertTrue(report["transfer_sensitivity"])
        for row in report["practical141"]:
            self.assertAlmostEqual(sum(row["stages"].values()), row["total_s"])
            self.assertFalse(row["generated_timing"])


if __name__ == "__main__":
    unittest.main()
