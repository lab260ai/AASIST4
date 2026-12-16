import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from data.csv_validation import validation_manifest, load_csv_validation
from data.datasets.registry import load_val_datasets
from train.trainer import Trainer
from utils.evaluation_utils import produce_evaluation_file


class CSVValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.real = self.root / 'real.wav'
        self.fake = self.root / 'fake.wav'
        sf.write(self.real, np.zeros(8000, dtype=np.float32), 16000)
        sf.write(self.fake, np.ones(8000, dtype=np.float32) * .1, 16000)
        self.write('bonafide.csv', [(self.real, 'bonafide')])
        self.write('tts/a.csv', [(self.real, 'bonafide'), (self.fake, 'spoof')])
        self.write('vc/a.csv', [(self.real, 'bonafide')])

    def write(self, name, rows):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['audio_path', 'label'])
            writer.writerows(rows)

    def test_discovery_and_shared_files(self):
        rows, groups = validation_manifest(self.root)
        self.assertEqual(len(rows), 2)
        self.assertEqual(set(groups), {'tts/a', 'vc/a'})
        self.assertEqual(groups['tts/a'][0], groups['vc/a'][0])

    def test_conflicting_labels_rejected(self):
        self.write('vc/a.csv', [(self.real, 'spoof')])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            validation_manifest(self.root)

    def test_loader_override_and_audio(self):
        config = {'val_csv_dir': str(self.root), 'max_audio_length': 16000}
        with patch('data.datasets.registry.get_dataset') as legacy:
            dataset = load_val_datasets({'old': {}}, config)['__csv_union__']
            legacy.assert_not_called()
        audio, label, idx = dataset[0]
        self.assertEqual(audio.shape, (16000,))
        self.assertEqual((label, idx), (1, 0))
        self.assertTrue(torch.equal(audio, dataset[0][0]))

    def test_legacy_fallback(self):
        with patch('data.datasets.registry.get_dataset') as lookup:
            result = load_val_datasets({'old': {}}, {'val_csv_dir': None})
        lookup.assert_called_once_with('old')
        self.assertEqual(list(result), ['old'])

    def test_inference_metrics_and_single_class(self):
        ds = load_csv_validation({'val_csv_dir': str(self.root)})['__csv_union__']
        accelerator = MagicMock()
        accelerator.device = torch.device('cpu')
        accelerator.is_main_process = True
        accelerator.gather_for_metrics.side_effect = lambda x: x

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                from types import SimpleNamespace
                self.module = SimpleNamespace(ssl_encoder=object())
            def forward(self, audio):
                score = audio.mean(dim=1)
                return torch.stack((score, -score), dim=1)

        trainer = Trainer(Model(), accelerator, '.',
                          val_loader={'__csv_union__': DataLoader(ds, batch_size=2)},
                          val_fn=produce_evaluation_file)
        trainer.maybe_save_best = MagicMock()
        trainer.validate(1)
        logged = {}
        for call in accelerator.log.call_args_list:
            logged.update(call.args[0])
        self.assertEqual(logged['train_epoch/vc/a/metrics_defined'], 0)
        self.assertNotIn('train_epoch/vc/a/eer', logged)
        self.assertIn('train_epoch/tts/a/eer', logged)
        self.assertIn('train_epoch/all_datasets/eer', logged)
        trainer.maybe_save_best.assert_called_once()

    def test_existing_opus_copy_selected(self):
        spec = importlib.util.spec_from_file_location('runner', Path(__file__).resolve().parents[1] / 'scripts/run_architecture_experiments.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        source = self.root / 'source.m4a'
        source.touch()
        opus = source.with_suffix('.opus')
        opus.touch()
        self.assertEqual(runner.decodable_path(str(source), self.root / 'out.csv'), str(opus))

    def test_missing_report_not_discovered_as_validation(self):
        spec = importlib.util.spec_from_file_location('runner', Path(__file__).resolve().parents[1] / 'scripts/run_architecture_experiments.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        self.write('input.csv', [(self.real, 'bonafide'), (self.root / 'absent.wav', 'spoof')])
        destination = self.root / 'prepared' / 'group.csv'
        with self.assertRaises(FileNotFoundError):
            runner.prepare(self.root / 'input.csv', destination, None, {})
        self.assertTrue(destination.with_suffix('.missing.tsv').is_file())
        self.assertEqual(list(destination.parent.glob('*.csv')), [destination])

    def test_runner_excludes_only_authorized_source(self):
        spec = importlib.util.spec_from_file_location('runner', Path(__file__).resolve().parents[1] / 'scripts/run_architecture_experiments.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        self.write('input.csv', [(self.real, 'bonafide'), ('/mnt/datasets/raw_tts_examples_ru/a.wav', 'spoof'), ('/mnt/drive2_8tb/multilingual_mtuci_speech/a.wav', 'spoof')])
        with patch.object(runner, 'ROOT', self.root):
            counts = runner.prepare(self.root / 'input.csv', self.root / 'out.csv', None, {})
        self.assertEqual(counts, {'retained': 1, 'excluded_raw_tts_examples_ru': 1, 'excluded_multilingual_mtuci_speech': 1})
        self.assertEqual([int(p.parent.name.split('_')[0]) for p in runner.experiments()], list(range(1, 37)))


if __name__ == '__main__':
    unittest.main()
