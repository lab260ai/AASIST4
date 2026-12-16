import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecision
from omegaconf import OmegaConf

from evaluation.precision_aware_evaluation import run_original
from scripts.run_xlsr_evaluation import evaluation_entrypoint
from scripts.run_separate_test_evaluations import seed_checkpoints, selected_checkpoints


class SeparateEvaluationTests(unittest.TestCase):
    def fake_evaluator(self):
        bn = nn.BatchNorm2d(3)
        policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                                buffer_dtype=torch.bfloat16)
        plugin = SimpleNamespace(mixed_precision_policy=policy)
        accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
        module = SimpleNamespace(Accelerator=Mock(return_value=accelerator),
                                 instantiate=Mock(return_value=bn), calculate_minDCF_EER_CLLR=Mock())
        def original_main(cfg):
            module.Accelerator(split_batches=False)
            return module.instantiate(cfg.model)
        module.main = SimpleNamespace(__wrapped__=original_main)
        return module, bn, plugin

    def test_seed_evaluation_preserves_fp32_buffers_and_batchnorm(self):
        original, model, plugin = self.fake_evaluator()
        cfg = OmegaConf.create({'train': {'fsdp_buffer_dtype': 'float32'}, 'evaluation': {}, 'model': {}})
        result = run_original(cfg, original)
        self.assertIs(result, model)
        self.assertEqual(plugin.mixed_precision_policy.buffer_dtype, torch.float32)
        self.assertEqual(plugin.mixed_precision_policy.param_dtype, torch.bfloat16)
        self.assertEqual(model.forward.__func__.__module__, 'utils.fsdp_precision')
        self.assertIsInstance(original.Accelerator, Mock)

    def test_legacy_evaluation_keeps_its_original_numeric_policy(self):
        original, model, plugin = self.fake_evaluator()
        forward = model.forward.__func__
        cfg = OmegaConf.create({'train': {}, 'evaluation': {}, 'model': {}})
        self.assertIs(run_original(cfg, original), model)
        self.assertEqual(plugin.mixed_precision_policy.buffer_dtype, torch.bfloat16)
        self.assertIs(model.forward.__func__, forward)

    def test_unsupported_precision_fails_before_scoring(self):
        original, _, _ = self.fake_evaluator()
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            run_original(OmegaConf.create({'train': {'fsdp_buffer_dtype': 'float16'}, 'evaluation': {}}), original)
        original.Accelerator.assert_not_called()

    def test_existing_and_opt_in_evaluator_paths(self):
        self.assertEqual(evaluation_entrypoint({}).name, 'single_class_evaluation.py')
        self.assertEqual(evaluation_entrypoint({'evaluation_entrypoint': 'evaluation/precision_aware_evaluation.py'}).name,
                         'precision_aware_evaluation.py')

    def test_checkpoint_groups_are_complete_separate_and_precision_checked(self):
        seeds = seed_checkpoints(); legacy = selected_checkpoints('ssl_adaptation')
        self.assertEqual(len(seeds), 4); self.assertEqual(len(legacy), 10)
        self.assertEqual([j['training_seed'] for j in seeds], [42, 43, 42, 43])
        self.assertTrue(all(j['inference_buffer_dtype'] == 'float32' for j in seeds))
        self.assertEqual(len({j['checkpoint'] for j in seeds + legacy}), 14)


if __name__ == '__main__':
    unittest.main()
