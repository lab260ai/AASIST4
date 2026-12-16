import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from evaluation.dataset import EvalDataset
from evaluation.multisegment_data import audio_segments, crop_starts
from evaluation.multisegment_evaluation import save_chunk, validate_chunk
from evaluation.multisegment_results import aggregate_model, prefix_means


class MultiSegmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'audio.wav'
        self.csv = self.root / 'audio.csv'
        self.cfg = {'sr': 16000, 'window_size': 64600, 'window_slicing': False, 'use_tta': False}

    def write_audio(self, frames, sr):
        wave = np.sin(np.arange(frames) * 0.01).astype(np.float32) * 0.3
        sf.write(self.path, np.stack([wave, wave * 0.5], axis=1), sr, subtype='FLOAT')
        pd.DataFrame({'audio_path': [str(self.path)], 'label': [1]}).to_csv(self.csv, index=False)

    def test_short_stereo_resampling_and_padding_match_original_evaluator(self):
        self.write_audio(24000, 8000)
        result = audio_segments(str(self.path))
        original, _, _ = EvalDataset(self.csv, self.cfg)[0]
        torch.testing.assert_close(result['segments'][0], original, rtol=0, atol=0)
        self.assertEqual(result['unique_windows'], 1)
        self.assertTrue((result['restore'] == 0).all())
        self.assertTrue((result['start_samples'] == 0).all())

    def test_long_crop_matches_original_evaluator_at_same_start(self):
        self.write_audio(120000, 16000)
        result = audio_segments(str(self.path))
        start = int(result['start_samples'][0])
        with patch('utils.audio_utils.random.randint', return_value=start):
            original, _, _ = EvalDataset(self.csv, self.cfg)[0]
        torch.testing.assert_close(result['segments'][0], original, rtol=0, atol=0)
        self.assertEqual(result['unique_windows'], 32)
        self.assertEqual(len(set(result['start_samples'])), 32)

    def test_crop_positions_repeat_across_models_and_global_random_seeds(self):
        first = crop_starts(150000, 64600, '/audio.wav', 123)
        torch.manual_seed(999)
        second = crop_starts(150000, 64600, '/audio.wav', 123)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, crop_starts(150000, 64600, '/audio.wav', 124)))
        self.assertTrue(((first >= 0) & (first <= 150000 - 64600)).all())

    def test_too_few_distinct_offsets_are_explicitly_repeated(self):
        starts = crop_starts(64603, 64600, '/short.wav', 123)
        self.assertEqual(starts.shape, (32,))
        self.assertEqual(set(starts), {0, 1, 2, 3})

    def test_saved_scores_support_nested_fusion_without_inference(self):
        scores = np.arange(128, dtype=np.float32).reshape(2, 32, 2)
        means = prefix_means(scores)
        self.assertEqual(means.shape, (2, 6, 2))
        np.testing.assert_array_equal(means[:, 0], scores[:, 0])
        for i, n in enumerate([1, 2, 4, 8, 16, 32]):
            np.testing.assert_array_equal(means[:, i], scores[:, :n].astype(np.float64).mean(axis=1))
        scores[0, 0, 0] = float('nan')
        with self.assertRaises(ValueError):
            prefix_means(scores)

    def test_chunks_reject_wrong_signature_or_audio_coverage(self):
        path = self.root / 'chunk.npz'
        records = [{'audio_index': i, 'scores': np.zeros((32, 2)),
                    'start_samples': np.zeros(32, dtype=np.int64), 'audio_length': 100,
                    'unique_windows': 1, 'fallback': 0} for i in range(2)]
        save_chunk(path, records, 'signature')
        self.assertTrue(validate_chunk(path, 0, 2, 'signature'))
        self.assertFalse(validate_chunk(path, 0, 2, 'other'))
        self.assertFalse(validate_chunk(path, 1, 3, 'signature'))

    def test_offline_metrics_preserve_duplicate_dataset_membership_and_single_class(self):
        output = self.root / 'model'
        (output / 'chunks').mkdir(parents=True)
        records = [{'audio_index': i, 'scores': np.tile([(-3 if i == 0 else 3), (3 if i == 0 else -3)], (32, 1)),
                    'start_samples': np.zeros(32, dtype=np.int64), 'audio_length': 100,
                    'unique_windows': 1, 'fallback': 0} for i in range(2)]
        save_chunk(output / 'chunks/0000000.npz', records, 'signature')
        mixed = self.root / 'mixed.npz'
        single = self.root / 'single.npz'
        np.savez(mixed, audio_indices=np.array([0, 1, 1]), labels=np.array([1, 0, 0]))
        np.savez(single, audio_indices=np.array([0]), labels=np.array([1]))
        manifest = {'unique_audio_count': 2, 'chunk_size': 256, 'datasets': [
            {'subset': 'mixed', 'partition': 'test', 'membership_path': str(mixed)},
            {'subset': 'single', 'partition': 'test', 'membership_path': str(single)}]}
        result = aggregate_model(output, manifest, 'signature')
        self.assertEqual(len(result), 12)
        self.assertTrue(all(r['samples'] == 3 and r['eer_percent'] == 0 for r in result[:6]))
        self.assertTrue(all(r['status'] == 'single_class' and r['eer_percent'] is None for r in result[6:]))


if __name__ == '__main__':
    unittest.main()
