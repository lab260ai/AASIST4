from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import torch
from train.trainer import Trainer
from utils.checkpoint_utils import read_resume_progress


class ResumeTests(unittest.TestCase):
    def test_remaining_batches_and_epochs_only(self):
        with tempfile.TemporaryDirectory() as root:
            accelerator = MagicMock()
            accelerator.accumulate.side_effect = lambda _: nullcontext()
            accelerator.skip_first_batches.side_effect = lambda loader, n: loader[n:]
            model = MagicMock()
            trainer = Trainer(model, accelerator, root,
                              train_loader=[(i, i) for i in range(5)], max_epochs=3,
                              steps_to_eval=100, eval_after_epoch=True)
            trainer.train_asserts = MagicMock()
            trainer.train_step = MagicMock(return_value=(torch.tensor(1.), 0.))
            trainer.optimizer = MagicMock()
            trainer.optimizer.param_groups = [{'lr': 1e-5}]
            trainer.validate = MagicMock()
            trainer.train(total_steps=7)
            self.assertEqual(trainer.train_step.call_count, 8)
            self.assertEqual([c.args[0] for c in trainer.validate.call_args_list], [10, 15])
            accelerator.skip_first_batches.assert_called_once_with(trainer.train_loader, 2)

    def test_early_stop_returns_after_validation(self):
        with tempfile.TemporaryDirectory() as root:
            accelerator = MagicMock()
            accelerator.accumulate.side_effect = lambda _: nullcontext()
            model = MagicMock()
            trainer = Trainer(model, accelerator, root,
                              train_loader=[(i, i) for i in range(10)], max_epochs=10,
                              steps_to_eval=1, early_stopping_patience_steps=5)
            trainer.train_asserts = MagicMock()
            trainer.train_step = MagicMock(return_value=(torch.tensor(1.), 0.))
            trainer.optimizer = MagicMock()
            trainer.optimizer.param_groups = [{'lr': 1e-5}]
            def validate(step):
                if step == 1:
                    trainer.best_step = 1
                    trainer.best_eer = 5.0
            trainer.validate = MagicMock(side_effect=validate)
            trainer.train()
            self.assertEqual(trainer.train_step.call_count, 6)
            self.assertEqual(trainer.validate.call_count, 6)

    def test_best_checkpoint_progress_and_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'step_1000.pt'
            path.mkdir()
            meta = Path(root) / 'best.json'
            meta.write_text(json.dumps({'step': 1000, 'overall_eer': 20.5, 'checkpoint': path.name}))
            self.assertEqual(read_resume_progress(path), (1000, 20.5))
            meta.write_text(json.dumps({'step': 1235, 'overall_eer': 19., 'checkpoint': 'step_1235.pt'}))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                read_resume_progress(path)


if __name__ == '__main__':
    unittest.main()
