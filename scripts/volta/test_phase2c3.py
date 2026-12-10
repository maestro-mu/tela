import copy
import unittest

from phase2c3_model import native_points, refit, trajectory_counts


class ScalingModel(unittest.TestCase):
    def test_failed_precision_is_retained_in_finite_cost_points(self):
        results = []
        for step in (0, 3, 7):
            for block in (0, 24, 49):
                oracle = dict(fast_heads=list(range(56)), semantic_heads=[],
                    heads=[dict(raw=dict(passed=block != 49), prepared=dict(lse_passed=block != 49)) for _ in range(56)])
                results.append(dict(step=step, block=block, variants=dict(heads=dict(admission=0,
                    finite_all=True, oracle=oracle, stages_ms={name: dict(median=1.) for name in
                        ("attention_ms", "range_prepare_ms", "finish_ms")}))))
        report = dict(completed_nine=True, results=results)
        self.assertEqual(sum(p["raw_passed"] for p in native_points(report)), 6)
        broken = copy.deepcopy(report)
        broken["results"][0]["variants"]["heads"]["oracle"]["semantic_heads"] = [0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            native_points(broken)
        report["results"][0]["variants"]["heads"]["finite_all"] = False
        with self.assertRaisesRegex(ValueError, "finite"):
            native_points(report)

    def test_trajectory_counts_union_heads_and_rejects_incomplete_or_nonfinite(self):
        tensor = dict(shape=[1, 56, 30801, 128], finite=True, scaled_rows=[0]*56)
        records = [dict(step=s, block=b, tensors={name: copy.deepcopy(tensor) for name in "qkv"})
                   for s in range(8) for b in range(50)]
        records[0]["tensors"]["q"]["scaled_rows"][1] = 1
        records[0]["tensors"]["k"]["scaled_rows"][1] = 30801
        records[0]["tensors"]["k"]["scaled_rows"][2] = 1
        self.assertEqual(trajectory_counts(dict(results=records))[0], 2)
        with self.assertRaises(ValueError):
            trajectory_counts(dict(results=records[:-1]))
        records[0]["tensors"]["v"]["finite"] = False
        with self.assertRaises(ValueError):
            trajectory_counts(dict(results=records))

    def test_refit_preserves_norm_and_rejects_cross_length_extrapolation(self):
        row = dict(attention_length=30801, total_s=600., total_excluding_load_s=570.,
            target_500_gap_s=100., extra_s_over_previous=5., delta_s_over_rework_best=7.,
            conditional_comfy_ratio=2., stages=dict(attention_s=200., attention_prepare_s=20.,
                attention_output_conversion_s=10., normalization_s=3.))
        result = refit(row, dict(attention_ms=500., range_prepare_ms=50., finish_ms=25.), 400, 10.)
        self.assertEqual(result["total_s"], 604.)
        self.assertEqual(result["stages"]["attention_prepare_s"], 24.)
        self.assertEqual(result["stages"]["normalization_s"], 3.)
        self.assertEqual(result["target_500_gap_s"], 104.)
        self.assertEqual(result["target_600_gap_s"], 4.)
        self.assertEqual(result["extra_s_over_previous"], 9.)
        self.assertEqual(result["delta_s_over_rework_best"], 11.)
        self.assertFalse(result["successful_generation_claim"])
        row["attention_length"] = 34457
        with self.assertRaises(ValueError):
            refit(row, dict(attention_ms=1., range_prepare_ms=1., finish_ms=1.), 400, 10.)


if __name__ == "__main__":
    unittest.main()
