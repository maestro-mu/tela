"""CPU checks for the fixed full-block Sage quantization comparison contract."""
import unittest

import torch

from scaling_precision import quantized


class ScalingPrecision(unittest.TestCase):
    def test_half_away_rounding_and_full_block_peak(self):
        tensor = torch.tensor([[.5, -.5], [127., -127.], [254., -254.]])
        codes, scale = quantized(tensor, 2, 1.)
        self.assertEqual(codes.tolist(), [[1, -1], [127, -127], [127, -127]])
        self.assertEqual(scale.tolist(), [1., 1., 2.])

    def test_zero_and_partial_blocks_have_no_nonfinite_codes(self):
        tensor = torch.zeros(3, 128)
        codes, scale = quantized(tensor, 128, .1)
        self.assertTrue(bool((codes == 0).all()))
        self.assertTrue(bool((scale == 0).all()))
        self.assertEqual(tuple(codes.shape), (3, 128))


if __name__ == "__main__":
    unittest.main()
