"""Fail-closed numerical policy and real C ABI boundary regressions."""
import unittest

import torch

from compare_gemm import accepted, metrics, sample_rows
from compare_attention import lse_contract


class NumericPolicyTests(unittest.TestCase):
    def test_nonfinite_output_and_reference_are_rejected(self):
        for actual,reference in [([float("nan")]*4,[1.]*4),([1.,float("inf")],[1.,2.]),
                                  ([1.,2.],[1.,float("nan")])]:
            self.assertFalse(accepted(metrics(torch.tensor(actual),torch.tensor(reference)),.002))

    def test_zero_and_tiny_errors_are_not_hidden_by_scale(self):
        ref=torch.tensor([1e-37]*9,dtype=torch.float64)
        self.assertFalse(accepted(metrics(torch.zeros_like(ref),ref),.002))
        self.assertTrue(accepted(metrics(torch.zeros(9),torch.zeros(9)),.002,0))

    def test_production_samples_cover_every_row_gain_and_tail(self):
        for rows in [30801,34457,31222,34878,75626]:
            samples=sample_rows(rows)
            self.assertEqual({r%8 for r in samples},set(range(8)))
            self.assertIn(rows-1,samples)
        self.assertEqual(sample_rows(1),[0])

    def test_lse_corruption_and_empty_row_are_rejected(self):
        reference=torch.tensor([2.,-torch.inf])
        self.assertTrue(lse_contract(reference.clone(),reference)["lse_passed"])
        for values in [[2.1,-torch.inf],[2.,0.],[float("nan"),-torch.inf],[torch.inf,-torch.inf]]:
            self.assertFalse(lse_contract(torch.tensor(values),reference)["lse_passed"])
        for invalid in [float("nan"),float("inf")]:
            self.assertFalse(lse_contract(torch.tensor([-torch.inf]),torch.tensor([invalid]))["lse_passed"])


if __name__=="__main__":unittest.main()
