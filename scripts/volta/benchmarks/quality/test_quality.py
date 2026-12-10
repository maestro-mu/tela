"""CPU checks for metric definitions, tail coverage and fixed-fixture rejection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import compare
import identity
import submit


class Metrics(unittest.TestCase):
    def test_dedicated_service_startup_retry(self):
        responses = [submit.urllib.error.URLError('not listening'), {'DecodePhase3B1': {}}]
        with patch.object(submit, 'request', side_effect=responses) as request, patch.object(submit.time, 'sleep') as sleep:
            submit.wait_ready()
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_ssim_identity_and_constant_oracle(self):
        rng = np.random.default_rng(17)
        image = rng.random((25, 29, 3))
        self.assertAlmostEqual(compare.ssim(image, image), 1., places=12)
        a, b = np.full_like(image, .2), np.full_like(image, .4)
        expected = (2*.2*.4+.01**2)/(.2**2+.4**2+.01**2)
        self.assertAlmostEqual(compare.ssim(a, b), expected, places=10)

    def test_audio_gain_oracle_and_partial_tail(self):
        rng = np.random.default_rng(23)
        pcm = rng.normal(0, .01, (1, 2, 188000))
        result = compare.audio_metrics(pcm, pcm*1.5)
        self.assertAlmostEqual(result['relative_l2'], .5, places=12)
        self.assertAlmostEqual(result['correlation'], 1., places=12)
        for value in result['stft_magnitude_relative_l2_per_channel']:
            self.assertAlmostEqual(value, .5, places=12)
        pcm[:, :, 187840:] = 0
        tail = compare.audio_metrics(pcm, pcm)
        self.assertAlmostEqual(tail['sides']['reference']['window_silent_fraction_rms_below_1e_4'], 1/588)

    def test_audio_rejects_wrong_shape_and_nonfinite(self):
        with self.assertRaises(ValueError):
            compare.audio_metrics(np.zeros((1, 2, 100)), np.zeros((1, 2, 100)))
        bad = np.zeros((1, 2, 188000))
        bad[0, 0, -1] = np.nan
        with self.assertRaises(ValueError):
            compare.audio_metrics(bad, bad)

    def test_changed_native_fixture_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'final-normal').mkdir()
            (root/'final-normal/video.safetensors').write_bytes(b'corrupt or unrelated fixture')
            with patch.object(identity, 'PHASE3A', root), self.assertRaisesRegex(ValueError, 'hash mismatch'):
                identity.latents('tela')


if __name__ == '__main__':
    unittest.main()
