import unittest
from evaluation.architecture_eval import subset_metrics
from scripts.run_architecture_evaluation import selected_checkpoints


class ArchitectureEvaluationTests(unittest.TestCase):
    def test_metrics_use_indices_and_handle_single_class(self):
        rows = [('real.wav', 1), ('fake.wav', 0)]
        groups = {'tts/a': [0, 1], 'vc/a': [0]}
        result = subset_metrics(rows, groups, [-1., 1.], [0, 1], [1, 0])
        self.assertEqual(result[0]['eer_percent'], 0.)
        self.assertEqual(result[1]['status'], 'single_class')
        self.assertIsNone(result[1]['eer_percent'])

    def test_incomplete_scoring_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'exactly once'):
            subset_metrics([('a', 1), ('b', 0)], {'test': [0, 1]}, [1.], [1], [0])

    def test_all_completed_experiments_have_best_checkpoint(self):
        jobs = selected_checkpoints()
        self.assertEqual([j['experiment'] for j in jobs], list(range(1, 37)))
        self.assertEqual(len(set(j['checkpoint'] for j in jobs)), 36)


if __name__ == '__main__':
    unittest.main()
