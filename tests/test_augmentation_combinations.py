import copy
from pathlib import Path
import random
import tempfile
import unittest

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
import torch

from data.augmentations import Augmentor
from data.codec_utils import Codecs
from data.rawboost import RawBoostCfg
from scripts.run_augmentation_combinations import JOBS, ROOT, overrides
from utils.audio_utils import pad_random


WAVEFORM = ('spliceout', 'background_noise', 'rir', 'pitch_shift', 'speed', 'time_mask', 'filters', 'gain')


class CombinationTests(unittest.TestCase):
    def test_composed_profiles_enable_exactly_the_requested_groups(self):
        expected = [(1,1,0,0), (1,0,1,0), (1,0,0,1), (0,1,1,1),
                    (1,1,0,1), (1,1,1,0), (1,0,1,1)]
        self.assertEqual([j['number'] for j in JOBS], list(range(6, 13)))
        for job, wanted in zip(JOBS, expected):
            with self.subTest(job=job['name']), initialize_config_dir(config_dir=str(ROOT / 'configs'), version_base='1.1'):
                cfg = compose(config_name='config', overrides=overrides(job))
                actual = (cfg.data.train_config.force_apply_codec,
                          any(cfg.augmentations[k].p > 0 for k in WAVEFORM),
                          cfg.augmentations.rawboost.p > 0,
                          bool(cfg.model.config.feature_augmentation))
                self.assertEqual(actual, tuple(bool(x) for x in wanted))
                self.assertEqual(cfg.data.train_config.force_apply_augs, bool(wanted[1] or wanted[2]))
                self.assertTrue(cfg.augmentations.safe_audio_shapes)
                self.assertEqual(cfg.train.max_epochs, 10)
                self.assertEqual(cfg.train.early_stopping_patience_steps, 50000)
                self.assertEqual(cfg.val.training_steps_to_eval, 25000)
                self.assertIsNone(cfg.continue_from_checkpoint)
                self.assertIsNone(cfg.data.train_config.train_single_csv)
                self.assertIsNone(cfg.data.dev_config.val_csv_dir)


class ActualAugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ('noise', 'rir'):(self.root / folder).mkdir()
        t = torch.arange(16000) / 16000
        self.audio = (0.3 * torch.sin(2 * torch.pi * 220 * t) + 0.05 * torch.sin(2 * torch.pi * 731 * t))
        sf.write(self.root / 'voice.wav', self.audio.numpy(), 16000)
        sf.write(self.root / 'noise/noise.wav', np.random.default_rng(7).normal(0, 0.1, 32000), 16000)
        impulse = np.zeros(2048); impulse[0] = 1.; impulse[160] = 0.3
        sf.write(self.root / 'rir/impulse.wav', impulse, 16000)
        self.cfg = OmegaConf.to_container(OmegaConf.load(ROOT / 'configs/augmentations/augmentations.yaml'), resolve=False)
        self.cfg['background_noise']['path'] = str(self.root / 'noise')
        self.cfg['rir']['path'] = str(self.root / 'rir')
        self.cfg['safe_audio_shapes'] = True
        for key in (*WAVEFORM, 'rawboost'):self.cfg[key]['p'] = 0.
        random.seed(7); np.random.seed(7); torch.manual_seed(7)

    def test_real_waveform_transforms_and_rawboost_accept_one_dimensional_audio(self):
        for transform in (*WAVEFORM, 'rawboost'):
            with self.subTest(transform=transform):
                cfg = copy.deepcopy(self.cfg); cfg[transform]['p'] = 1.
                result = Augmentor(cfg, RawBoostCfg)(self.audio, 16000)
                self.assertIsNotNone(result)
                self.assertEqual(tuple(result.shape[:2]), (1, 1))
                self.assertTrue(torch.isfinite(result).all())
                self.assertEqual(pad_random(result, 64600).shape, (64600,))
                if result.numel() == self.audio.numel():
                    self.assertFalse(torch.equal(result.flatten(), self.audio), transform)

    def test_all_waveform_transforms_and_rawboost_can_be_combined(self):
        for key in (*WAVEFORM, 'rawboost'):self.cfg[key]['p'] = 1.
        result = Augmentor(self.cfg, RawBoostCfg)(self.audio, 16000)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(pad_random(result, 64600).shape, (64600,))

    def test_real_codec_output_can_feed_the_combined_augmentor(self):
        audio, sr = Codecs.encode_decode_mp3(str(self.root / 'voice.wav'), 'wav')
        self.assertEqual(sr, 16000)
        for key in (*WAVEFORM, 'rawboost'):self.cfg[key]['p'] = 1.
        result = Augmentor(self.cfg, RawBoostCfg)(audio, sr)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(pad_random(result, 64600).shape, (64600,))

    def test_safe_shape_handling_is_opt_in(self):
        self.cfg.pop('safe_audio_shapes')
        augment = Augmentor(self.cfg, RawBoostCfg)
        self.assertFalse(augment.augs.transforms[4].integer_sample_rates)
        result = augment(self.audio.unsqueeze(0), 16000)
        self.assertTrue(torch.equal(result, self.audio.reshape(1, 1, -1)))


if __name__ == '__main__':
    unittest.main()
