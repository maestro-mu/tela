"""Frozen oracle decisions apply to each native-output row independently."""
import unittest
import torch
from numeric_attention import criterion, rows_for_head


class NumericTests(unittest.TestCase):
    def test_small_row_cannot_hide_behind_large_output(self):
        expected=torch.tensor([[100.,100.],[.001,.001]],dtype=torch.float64)
        actual=expected.clone()
        actual[1,0]+=.0001
        logs=torch.zeros(2,dtype=torch.float64)
        result=criterion(actual,expected,logs,logs,100.)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failing_rows"],[1])
        self.assertLess(result["relative_l2"],.004)

    def test_near_zero_absolute_rule_is_preserved(self):
        expected=torch.zeros(2,128,dtype=torch.float64)
        actual=torch.full_like(expected,1e-7)
        logs=torch.zeros(2,dtype=torch.float64)
        self.assertTrue(criterion(actual,expected,logs,logs,1.)["passed"])
        self.assertFalse(criterion(actual*20,expected,logs,logs,1.)["passed"])

    def test_lse_raw_and_prepared_bars_remain_distinct(self):
        expected=torch.ones(2,128,dtype=torch.float64)
        logs=torch.zeros(2,dtype=torch.float64)
        self.assertTrue(criterion(expected,expected,logs+.001,logs,1.)["passed"])
        self.assertFalse(criterion(expected,expected,logs+.001,logs,1.,True)["passed"])

    def test_repeated_modality_spans_all_survive_stratification(self):
        x=torch.ones(40,1,128)
        _,groups=rows_for_head(x,x,x,0,[(0,5,"video"),(5,20,"text"),(20,40,"video")],False)
        self.assertTrue({0,4,20,39}<=set(groups["video"]))


if __name__=="__main__":
    unittest.main()
