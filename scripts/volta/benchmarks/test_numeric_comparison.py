"""The comparison tier preserves strict failures and rejects hidden row/outlier error."""
import unittest

import torch

from numeric_attention import criterion
from numeric_comparison import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.raw = torch.ones(2, 4, dtype=torch.float64)
        self.lse = torch.zeros(2, dtype=torch.float64)

    def test_comparison_can_qualify_without_rewriting_strict_failure(self):
        actual, bf16 = self.raw.clone(), self.raw.clone()
        actual[0, 0] += .02
        bf16[0, 0] += .03
        self.assertFalse(criterion(actual, self.raw, self.lse, self.lse, 1.)["passed"])
        result = compare(actual, self.raw, bf16, self.lse, self.lse, 1.)
        self.assertTrue(result["passed"])
        self.assertGreater(result["native_relative_l2"], .004)
        self.assertLess(result["native_to_bf16_l2_ratio"], 1.)

    def test_other_row_baseline_error_cannot_hide_failed_row(self):
        actual, bf16 = self.raw.clone(), self.raw.clone()
        actual[0, 0] += .02
        bf16[1, 0] += .03
        result = compare(actual, self.raw, bf16, self.lse, self.lse, 1.)
        self.assertTrue(result["head_passed"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["failing_row_indices"], [0])

    def test_l2_baseline_cannot_hide_larger_component_outlier(self):
        actual, bf16 = self.raw.clone(), self.raw.clone()
        actual[0, 0] += .025
        bf16[0] += .015
        result = compare(actual, self.raw, bf16, self.lse, self.lse, 1.)
        self.assertLess(result["native_l2_error"], result["bf16_qkv_l2_error"])
        self.assertFalse(result["passed"])
        self.assertGreater(result["native_max_abs"], result["absolute_bar"])

    def test_near_zero_alternative_and_raw_lse_bar_stay_unchanged(self):
        raw = torch.zeros(2, 4, dtype=torch.float64)
        actual = torch.full_like(raw, 1e-7)
        self.assertTrue(compare(actual, raw, raw, self.lse, self.lse, 1.)["passed"])
        self.assertFalse(compare(actual*20, raw, raw, self.lse, self.lse, 1.)["passed"])
        self.assertFalse(compare(self.raw, self.raw, self.raw, self.lse+.02, self.lse, 1.)["passed"])


if __name__ == "__main__":
    unittest.main()
