import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from train.trainer import Trainer
from utils.checkpoint_utils import retain_best_checkpoint


class CheckpointRetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'experiment' / 'checkpoints'
        self.root.mkdir(parents=True)

    def checkpoint(self, step):
        path = self.root / f'step_{step}.pt'
        path.mkdir()
        (path / 'weights.bin').write_text('saved')
        return path

    def trainer(self):
        accelerator = MagicMock()
        accelerator.is_main_process = True
        accelerator.device = 'cpu'
        trainer = Trainer(None, accelerator, self.root)
        trainer.save_state = MagicMock(side_effect=self.checkpoint)
        return trainer

    def test_retains_best_and_preserves_other_runs_and_in_progress(self):
        self.checkpoint(0)
        self.checkpoint(100)
        best = self.checkpoint(200)
        future = self.checkpoint(300)
        unrelated = self.root / 'manual.pt'
        unrelated.write_text('keep')
        outside = self.root.parent.parent / 'other-experiment'
        outside.mkdir()
        (self.root / 'step_50.pt').symlink_to(outside, target_is_directory=True)
        removed = retain_best_checkpoint(self.root, 200, 4.5)
        self.assertEqual(set(removed), {'step_0.pt', 'step_100.pt'})
        self.assertTrue(best.exists())
        self.assertTrue(future.exists())
        self.assertTrue(unrelated.exists())
        self.assertTrue(outside.exists())
        self.assertTrue((self.root / 'step_50.pt').is_symlink())
        self.assertEqual(json.loads((self.root / 'best.json').read_text())['overall_eer'], 4.5)

    def test_missing_new_checkpoint_keeps_previous(self):
        old = self.checkpoint(100)
        with self.assertRaises(FileNotFoundError):
            retain_best_checkpoint(self.root, 200, 4.5)
        self.assertTrue(old.exists())
        self.assertFalse((self.root / 'best.json').exists())

    @patch('torch.distributed.broadcast')
    def test_successful_improvement_replaces_old(self, broadcast):
        old = self.checkpoint(100)
        trainer = self.trainer()
        trainer.best_eer = 5.0
        trainer.maybe_save_best(200, 4.5)
        trainer.save_state.assert_called_once_with(200)
        self.assertFalse(old.exists())
        self.assertTrue((self.root / 'step_200.pt').exists())

    @patch('torch.distributed.broadcast')
    def test_failed_save_does_not_remove_previous(self, broadcast):
        old = self.checkpoint(100)
        trainer = self.trainer()
        trainer.best_eer = 5.0
        trainer.save_state.side_effect = OSError('disk full')
        with self.assertRaisesRegex(OSError, 'disk full'):
            trainer.maybe_save_best(200, 4.5)
        self.assertTrue(old.exists())
        self.assertFalse((self.root / 'best.json').exists())

    @patch('torch.distributed.broadcast')
    def test_worse_equal_or_invalid_eer_does_not_save(self, broadcast):
        old = self.checkpoint(100)
        trainer = self.trainer()
        trainer.best_eer = 5.0
        for eer in (6.0, 5.0, float('nan'), None):
            trainer.maybe_save_best(200, eer)
        trainer.save_state.assert_not_called()
        self.assertTrue(old.exists())

    @patch('torch.distributed.broadcast')
    def test_step_patience_resets_only_after_strict_eer_improvement(self, broadcast):
        trainer = self.trainer()
        trainer.early_stopping_patience_steps = 50000
        trainer.maybe_save_best(1000, 5.0)
        self.assertEqual(trainer.best_step, 1000)
        self.assertFalse(trainer.should_stop_early(50999))
        trainer.maybe_save_best(51000, 5.0)
        self.assertTrue(trainer.should_stop_early(51000))
        trainer.maybe_save_best(51000, 4.9)
        self.assertEqual(trainer.best_step, 51000)
        self.assertFalse(trainer.should_stop_early(51000))

    @patch('torch.distributed.broadcast')
    def test_retention_can_be_disabled(self, broadcast):
        old = self.checkpoint(100)
        trainer = self.trainer()
        trainer.keep_best_only = False
        trainer.maybe_save_best(200, 4.5)
        self.assertTrue(old.exists())
        self.assertTrue((self.root / 'step_200.pt').exists())


if __name__ == '__main__':
    unittest.main()
