import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.run_augmentation_evaluation import score_metrics, single_class_metric


class AugmentationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.csv'
        self.scores = self.root / 'scores.csv'
        pd.DataFrame({'audio_path': ['real.wav', 'fake.wav'],
                      'label': ['bonafide', 'spoof']}).to_csv(self.source, index=False)
        self.dataset = {'subset': 'toy', 'annot_path': str(self.source), 'samples': 2,
                        'bonafide': 1, 'spoof': 1, 'partition': 'test'}
        self.frame = pd.DataFrame({'audio_path': ['real.wav', 'fake.wav'],
                                   'score_bonafide': [3., -3.], 'score_spoof': [-3., 3.],
                                   'label': [1, 0]})

    def test_complete_scores_produce_correct_eer(self):
        self.frame.to_csv(self.scores, index=False)
        result = score_metrics(self.scores, self.dataset)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['eer_percent'], 0.)
        self.assertEqual(result['samples'], 2)

    def test_incomplete_scores_cannot_be_accepted(self):
        self.frame.iloc[:1].to_csv(self.scores, index=False)
        with self.assertRaisesRegex(ValueError, 'scored 1/2 samples'):
            score_metrics(self.scores, self.dataset)

    def test_reordered_paths_cannot_be_accepted(self):
        self.frame.iloc[::-1].to_csv(self.scores, index=False)
        with self.assertRaisesRegex(ValueError, 'input order'):
            score_metrics(self.scores, self.dataset)

    def test_wrong_labels_cannot_be_accepted(self):
        self.frame['label'] = [0, 1]
        self.frame.to_csv(self.scores, index=False)
        with self.assertRaisesRegex(ValueError, 'input labels'):
            score_metrics(self.scores, self.dataset)

    def test_nonfinite_scores_cannot_be_accepted(self):
        self.frame.loc[0, 'score_bonafide'] = float('inf')
        self.frame.to_csv(self.scores, index=False)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            score_metrics(self.scores, self.dataset)

    def test_single_class_has_no_numeric_eer(self):
        result = single_class_metric(self.dataset | {'bonafide': 2, 'spoof': 0})
        self.assertEqual(result['status'], 'single_class')
        self.assertIsNone(result['eer_percent'])


if __name__ == '__main__':
    unittest.main()
