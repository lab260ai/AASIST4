"""Run the original evaluator with local tracking for the augmentation test queue.

The queue launches this entrypoint through evaluation/eval.sh in a private
PROJECT_ROOT. All scoring, datasets, audio preparation, and weight loading are
executed by the original evaluation.py. MLOP's native noop mode removes the
external tracker requirement; the queue persists metrics and score CSVs.
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))

import mlop

if __name__ == '__main__':
    mlop.Settings.mode = 'noop'
    print('Augmentation evaluation: MLOP noop; local CSV/JSON tracking enabled.', flush=True)
    runpy.run_path(str(ROOT / 'evaluation/evaluation.py'), run_name='__main__')
