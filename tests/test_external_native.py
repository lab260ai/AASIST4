import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from evaluation.external_native import load_waveform, infer, resume_count, author_extractor, FIELDS
from scripts import run_external_native_evaluation as queue
from scripts.external_native_common import JOBS, protocol, label, source_dir


class NativeProtocolTests(unittest.TestCase):
    def test_full_utterance_normalization_without_trim_or_repeat(self):
        for length in (1200, 100000):
            wave = torch.stack([torch.linspace(-.8, .9, length), torch.linspace(.2, -.7, length)])
            with patch('torchaudio.load', return_value=(wave, 16000)):
                actual, duration = load_waveform('sample.wav', 'antideepfake')
            expected = torch.nn.functional.layer_norm(wave.mean(0), (length,))
            torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
            self.assertEqual(actual.shape, (1, length))
            self.assertEqual(duration, length / 16000)

    def test_empty_audio_is_an_error_instead_of_silence(self):
        with patch('torchaudio.load', return_value=(torch.empty(1, 0), 16000)):
            with self.assertRaisesRegex(ValueError, 'Empty audio'):
                load_waveform('empty.wav', 'antideepfake')

    @unittest.skipUnless((source_dir(JOBS[2]) / 'feature_extraction_antispoofing.py').exists(),
                         'Pinned author code has not been downloaded')
    def test_df_arena_uses_author_first_window_without_normalizing(self):
        extractor = author_extractor(JOBS[2])
        for length in [1200, 100000]:
            audio = np.linspace(.2, .6, length, dtype=np.float32)
            with patch('librosa.load', return_value=(audio, 16000)):
                result, duration = load_waveform('sample.wav', 'df_arena', extractor)
            self.assertEqual(result.shape, (64600,))
            self.assertTrue(torch.equal(result[:min(length, 64600)], torch.from_numpy(audio[:64600])))
            self.assertEqual(duration, length / 16000)
            self.assertGreater(result.mean().item(), .2)

    def test_author_forward_uses_fp32_and_softmax_not_raw_logit(self):
        class Detector(torch.nn.Module):
            def forward(self, wave, inference=False):
                assert inference
                assert wave.dtype == torch.float32
                assert not torch.is_grad_enabled()
                return torch.tensor([[2., 3.]])
        logits, probabilities = infer(Detector(), torch.zeros(1, 1000), 'antideepfake', 'cpu')
        self.assertEqual(logits, [2., 3.])
        self.assertAlmostEqual(probabilities[1], .7310586)

    def test_four_models_have_distinct_correct_input_protocols(self):
        self.assertEqual(len(JOBS), 4)
        self.assertEqual(len({j['repo'] for j in JOBS}), 4)
        for job in JOBS:
            p = protocol(job)
            self.assertEqual(p['precision'], 'float32')
            self.assertEqual(p['batch_size'], 1)
            self.assertFalse(p['audio']['preemphasis'])
            if job['family'] == 'antideepfake':
                self.assertEqual(p['audio']['window'], 'full utterance')
            else:self.assertEqual(p['audio']['window'], 'first 64600 samples')

    def test_label_mapping(self):
        self.assertEqual([label(x) for x in ['spoof', 'fake', 0, 'bonafide', 'real', 1]], [0, 0, 0, 1, 1, 1])

    def test_resume_rejects_a_wrong_path(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'rank.csv'
            frame = pd.DataFrame(dict(audio_path=['a', 'b', 'c'], label=[0, 1, 0]))
            pd.DataFrame(dict(row_index=[0, 2], audio_path=['a', 'wrong'], label=[0, 0])).to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, 'Resume CSV'):
                resume_count(p, frame, 0, 2)

    def test_merge_keeps_single_class_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(queue, 'STATE', Path(directory)):
            root = Path(directory); source = root / 'source.csv'
            pd.DataFrame(dict(audio_path=['valid.wav', 'empty.wav'], label=[1, 1])).to_csv(source, index=False)
            part = root / '01/parts/hds'; part.mkdir(parents=True)
            for rank in range(2):
                with (part / f'rank{rank}.csv').open('w') as stream:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader()
                    row = dict(row_index=rank, audio_path=['valid.wav', 'empty.wav'][rank], label=1,
                               status='ok' if rank == 0 else 'invalid_audio', error='' if rank == 0 else 'Empty audio')
                    if rank == 0:row.update(logit_spoof=0., logit_bonafide=1.,
                                           score_spoof=.2689414214, score_bonafide=.7310585786)
                    writer.writerow(row)
                (part / f'rank{rank}.completed.json').write_text(json.dumps(dict(signature='test', rows=1)))
            result = queue.merge_subset(JOBS[0], dict(subset='hds', partition='test', annot_path=str(source)), 'test', 2)
            self.assertEqual(result['samples'], 2)
            self.assertEqual(result['scored'], 1)
            self.assertEqual(result['invalid_audio'], 1)
            self.assertIsNone(result['eer_percent'])
            scored = pd.read_csv(result['score_csv'])
            self.assertTrue(pd.isna(scored.iloc[1].score_bonafide))


if __name__ == '__main__':
    unittest.main()
