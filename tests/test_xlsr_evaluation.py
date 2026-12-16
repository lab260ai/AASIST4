import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.run_augmentation_evaluation import score_metrics
from evaluation.single_class_evaluation import metrics_with_optional_eer


class SingleClassScoringTests(unittest.TestCase):
    def test_single_class_scores_are_validated_and_preserved(self):
        for label, text in ((0, 'spoof'), (1, 'bonafide')):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as root:
                source = Path(root) / 'input.csv'
                scored = Path(root) / 'scores.csv'
                pd.DataFrame({'audio_path': ['a.wav', 'b.wav'], 'label': [text, text]}).to_csv(source, index=False)
                frame = pd.DataFrame({'audio_path': ['a.wav', 'b.wav'], 'label': [label, label],
                                      'score_bonafide': [0.3, -1.2], 'score_spoof': [-0.4, 2.1]})
                frame.to_csv(scored, index=False)
                dataset = {'subset': 'one_class', 'annot_path': str(source), 'samples': 2,
                           'bonafide': 2 * label, 'spoof': 2 * (1 - label), 'partition': 'test'}
                before = scored.read_bytes()
                with patch('scripts.run_augmentation_evaluation.calculate_minDCF_EER_CLLR') as compute:
                    result = score_metrics(scored, dataset)
                    compute.assert_not_called()
                self.assertEqual(result['status'], 'single_class')
                self.assertIsNone(result['eer_percent'])
                self.assertEqual(result['score_csv'], str(scored))
                self.assertEqual(scored.read_bytes(), before)
                frame.iloc[:1].to_csv(scored, index=False)
                with self.assertRaisesRegex(ValueError, 'scored 1/2'):
                    score_metrics(scored, dataset)
                frame.iloc[::-1].to_csv(scored, index=False)
                with self.assertRaisesRegex(ValueError, 'input order'):
                    score_metrics(scored, dataset)
                frame.loc[0, 'score_spoof'] = float('inf')
                frame.to_csv(scored, index=False)
                with self.assertRaisesRegex(ValueError, 'non-finite'):
                    score_metrics(scored, dataset)

    def test_single_class_guard_does_not_compute_eer(self):
        import math
        for labels in ([0, 0], [1, 1]):
            with patch('evaluation.single_class_evaluation.original_metrics') as compute:
                result = metrics_with_optional_eer([0.2, -0.3], labels)
                self.assertTrue(all(math.isnan(x) for x in result))
                compute.assert_not_called()

    def test_two_class_metrics_use_the_original_implementation(self):
        with patch('evaluation.single_class_evaluation.original_metrics', return_value=(0.2, 3., 0.4)) as compute:
            self.assertEqual(metrics_with_optional_eer([1., -1.], [1, 0]), (0.2, 3., 0.4))
            compute.assert_called_once_with([1., -1.], [1, 0])

    def test_empty_invalid_and_misaligned_labels_are_rejected(self):
        for scores, labels in (([], []), ([1.], [0, 0]), ([1.], [2])):
            with self.assertRaises(ValueError):
                metrics_with_optional_eer(scores, labels)


if __name__ == '__main__':
    unittest.main()
