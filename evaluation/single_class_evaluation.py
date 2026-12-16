"""Use the original evaluator, including score export, for single-class CSVs."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))

from utils.evaluation_utils import calculate_minDCF_EER_CLLR as original_metrics


def metrics_with_optional_eer(scores, labels):
    if not len(labels) or len(scores) != len(labels):
        raise ValueError('Expected nonempty, aligned scores and labels')
    classes = set(labels)
    if not classes.issubset({0, 1}):
        raise ValueError('Expected bonafide/spoof labels 1/0')
    if len(classes) < 2:
        print('Single-class dataset: exporting all scores; EER/minDCF/CLLR are N/A.', flush=True)
        return float('nan'), float('nan'), float('nan')
    return original_metrics(scores, labels)


if __name__ == '__main__':
    import mlop
    import utils
    mlop.Settings.mode = 'noop'
    # Only metric handling changes. The original loader, model forward, score
    # ordering, crop and CSV export still run inside evaluation/evaluation.py.
    utils.calculate_minDCF_EER_CLLR = metrics_with_optional_eer
    runpy.run_path(str(ROOT / 'evaluation/evaluation.py'), run_name='__main__')
