import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from models.wrappers import FeatureSpecAugment, FullModel
from scripts.run_augmentation_experiments import JOBS


class Identity(torch.nn.Module):
    def forward(self, x):
        return x


class AugmentationExperimentTests(unittest.TestCase):
    def test_five_profiles_are_complete_and_unique(self):
        self.assertEqual([j['number'] for j in JOBS], [1, 2, 3, 4, 5])
        self.assertEqual(len({j['name'] for j in JOBS}), 5)
        self.assertEqual([j['validation_interval'] for j in JOBS], [1000, 25000, 25000, 25000, 25000])
        self.assertEqual([j['eval_after_epoch'] for j in JOBS], ['true', 'false', 'false', 'false', 'false'])
        self.assertEqual(JOBS[-1]['model'], 'w2v2x300m_2mlp_mlp_aasist_specaugment')

    def test_dataset_level_flags_can_be_forced(self):
        from datasets import Dataset
        from data.datasets.registry import load_datasets
        source = Dataset.from_dict({'audio_path': ['/tmp/a.wav'], 'label': [1]})
        with tempfile.TemporaryDirectory() as temp:
            arrow = Path(temp) / 'data.arrow'
            arrow.touch()
            for codec, augs in ((False, False), (True, False), (False, True)):
                with patch('data.datasets.registry.load_arrow_dataset', return_value=source):
                    dataset = load_datasets(
                        {'sample': {'arrow_path': str(arrow), 'apply_codec': not codec,
                                    'apply_augs': not augs}},
                        {'force_apply_codec': codec, 'force_apply_augs': augs,
                         'codec_prob': 0.5, 'use_orig_audio_prob': 0.7},
                        aug_cfg=None,
                    )
                row = dataset.metadata[0]
                self.assertEqual(row['apply_codec'], codec)
                self.assertEqual(row['apply_augs'], augs)

    def test_legacy_monitor_waits_for_finished_validation(self):
        from scripts.watch_running_augmentation_early_stop import plateau_reached
        args = dict(train_steps=216000, best_step=166000, best_eer=2.58,
                    latest_eer=3.0, patience=50000,
                    eval_interval=1000, epoch_steps=89198)
        self.assertFalse(plateau_reached(validation_count=217, **args))
        self.assertTrue(plateau_reached(validation_count=218, **args))
        self.assertFalse(plateau_reached(validation_count=218,
                                         **{**args, 'latest_eer': 2.50}))
        self.assertFalse(plateau_reached(validation_count=218,
                                         **{**args, 'train_steps': 215999}))

    def test_feature_masking_is_training_only(self):
        augment = FeatureSpecAugment(
            time_mask_prob=1.0, time_mask_max_fraction=1.0,
            feature_mask_prob=1.0, feature_mask_max_fraction=1.0,
        )
        x = torch.ones(2, 4, 3)
        augment.train()
        masked = augment(x)
        self.assertTrue(torch.any(masked == 0))
        self.assertFalse(torch.equal(masked, x))
        augment.eval()
        self.assertTrue(torch.equal(augment(x), x))

    def test_full_model_applies_feature_augmentation_before_bridge(self):
        class Recorder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = None
            def forward(self, x):
                self.seen = x
                return x
        bridge = Recorder()
        model = FullModel(Identity(), bridge, Identity(), feature_augmentation={
            'time_mask_prob': 1.0, 'time_mask_max_fraction': 1.0,
            'feature_mask_prob': 1.0, 'feature_mask_max_fraction': 1.0,
        })
        model.train()
        model(torch.ones(2, 4, 3))
        self.assertTrue(torch.any(bridge.seen == 0))
        self.assertFalse(torch.equal(bridge.seen, torch.ones(2, 4, 3)))


if __name__ == '__main__':
    unittest.main()
