#!/usr/bin/env python3
"""Apply best-only retention to an already-running, unpatched training process."""
import argparse
import importlib.util
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('checkpoint_utils', ROOT / 'utils/checkpoint_utils.py')
retention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retention)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--completed-marker', required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    checkpoint_dir = run_dir / 'checkpoints'
    # Restrict parsing to this launch, since numbered logs include failed attempts.
    pattern = re.compile(r'New best overall EER: ([0-9.eE+-]+) at step (\d+)')
    last_step = -1
    with args.log.open(errors='replace') as stream:
        text = stream.read()
        starts = [m.end() for m in re.finditer(re.escape(f'Copied configs to {run_dir}/configs'), text)]
        if not starts:
            raise RuntimeError(f'Cannot identify run startup in {args.log}')
        pending = text[starts[-1]:]
        while True:
            complete, separator, remainder = pending.rpartition('\n')
            if not separator:
                complete, remainder = '', pending
            pending = remainder
            matches = list(pattern.finditer(complete))
            if matches:
                match = matches[-1]
                step, eer = int(match[2]), float(match[1])
                if step > last_step:
                    removed = retention.retain_best_checkpoint(checkpoint_dir, step, eer)
                    print(f'Keeping step_{step}.pt (EER {eer}); removed {removed}', flush=True)
                    last_step = step
            if args.completed_marker.exists():
                print('Experiment completed; retention monitor finished.', flush=True)
                return
            time.sleep(30)
            pending += stream.read()


if __name__ == '__main__':
    main()
