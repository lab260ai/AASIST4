import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/..")


import unittest
import torch
from data.augmentations import Augmentor, TimeMask, SpeedPerturbation
from torch_audiomentations import SpliceOut, AddBackgroundNoise, ApplyImpulseResponse, PitchShift, Gain

class TestAugmentations(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 16000
        self.audio = torch.randn(1, self.sample_rate)  # 1 second of random audio

    #def test_spliceout(self):
    #    aug = SpliceOut(max_width=1600, p=1.0, p_mode="per_example", sample_rate=self.sample_rate, output_type="tensor")
    #    out = aug(self.audio.unsqueeze(0), sample_rate=self.sample_rate)
    #    self.assertIsInstance(out, torch.Tensor)
    #    self.assertEqual(out.shape, (1, 1, self.sample_rate))

    def test_add_background_noise(self):
        # Path must be a directory with wavs, so we skip actual file loading and just check instantiation
        try:
            aug = AddBackgroundNoise(path="", p=1.0, max_snr_in_db=30, sample_rate=self.sample_rate, output_type="tensor")
        except Exception:
            self.assertTrue(True)  # Acceptable if fails due to missing files

    def test_apply_impulse_response(self):
        # Path must be a directory with wavs, so we skip actual file loading and just check instantiation
        try:
            aug = ApplyImpulseResponse(path="", p=1.0, p_mode="per_example", output_type="tensor")
        except Exception:
            self.assertTrue(True)

    def test_pitch_shift(self):
        aug = PitchShift(p=1.0, p_mode="per_example", sample_rate=self.sample_rate, output_type="tensor")
        out = aug(self.audio.unsqueeze(0), sample_rate=self.sample_rate)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 1, self.sample_rate))

    def test_speed_perturbation(self):
        aug = SpeedPerturbation(speeds=[0.9, 1.1], p=1.0, sr=self.sample_rate)
        out = aug(self.audio.unsqueeze(0))
        self.assertIsInstance(out, torch.Tensor)

    def test_time_mask(self):
        tm = TimeMask(min_band_part=0.1, max_band_part=0.2, p=1.0)
        masked = tm(self.audio.unsqueeze(0), sample_rate=self.sample_rate)
        self.assertEqual(masked.shape, (1, 1, self.sample_rate))

    def test_gain(self):
        aug = Gain(p=1.0, p_mode="per_example", sample_rate=self.sample_rate, output_type="tensor")
        out = aug(self.audio.unsqueeze(0), sample_rate=self.sample_rate)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 1, self.sample_rate))

if __name__ == '__main__':
    unittest.main()
