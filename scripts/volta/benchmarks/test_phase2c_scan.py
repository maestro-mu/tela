import unittest
from unittest.mock import patch

import torch

from compare_phase2c import finite_all


class Scan(unittest.TestCase):
    def test_bounded_scan_of_contiguous_and_strided_values(self):
        original=torch.Tensor.isfinite
        seen=[]
        def checked(tensor):
            seen.append(tensor.numel())
            self.assertLessEqual(tensor.numel(),7)
            return original(tensor)
        with patch.object(torch.Tensor,"isfinite",checked):
            values=torch.arange(120.).reshape(3,5,8)
            for tensor in [values,values.permute(2,0,1),values[:,:,::2]]:
                self.assertTrue(finite_all(tensor,7))
            self.assertGreater(len(seen),3)

    def test_nonfinite_values_and_invalid_limit(self):
        for value in [float("nan"),float("inf"),-float("inf")]:
            tensor=torch.zeros(3,7,11)
            tensor[-1,-1,-1]=value
            self.assertFalse(finite_all(tensor.transpose(0,2),5))
        with self.assertRaises(ValueError):finite_all(torch.ones(1),0)


if __name__=="__main__":unittest.main()
