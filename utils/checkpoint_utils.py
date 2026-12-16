"""Retention for completed best checkpoints within a single run directory."""
import json
import math
import os
from pathlib import Path
import re
import shutil


def retain_best_checkpoint(checkpoint_dir, step, eer):
    """Call only after every rank has finished saving the new best checkpoint.

    Never remove newer step directories: another process may be writing them.
    Non-checkpoint files, symlinks, and other experiment directories are untouched.
    """
    root = Path(checkpoint_dir)
    step = int(step)
    if step < 0 or not math.isfinite(float(eer)):
        raise ValueError('Best checkpoint requires a nonnegative step and finite EER')
    best = root / f'step_{step}.pt'
    if best.is_symlink() or not best.exists():
        raise FileNotFoundError(f'Completed best checkpoint not found: {best}')
    metadata = {'step': step, 'overall_eer': float(eer), 'checkpoint': best.name}
    temporary = root / '.best.json.tmp'
    with temporary.open('w') as stream:
        json.dump(metadata, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(root / 'best.json')
    removed = []
    for path in root.iterdir():
        match = re.fullmatch(r'step_(\d+)\.pt', path.name)
        if not match or int(match[1]) >= step or path.is_symlink():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            continue
        removed.append(path.name)
    return removed


def read_resume_progress(checkpoint):
    """Recover the step and best EER from a completed best checkpoint."""
    path = Path(checkpoint)
    match = re.fullmatch(r'step_(\d+)\.pt', path.name)
    if not match or not path.is_dir():
        raise ValueError(f'Expected a saved step_<number>.pt directory: {path}')
    metadata = json.loads((path.parent / 'best.json').read_text())
    step = int(match[1])
    if metadata['checkpoint'] != path.name or int(metadata['step']) != step:
        raise ValueError(f'Checkpoint does not match best.json: {path}')
    eer = float(metadata['overall_eer'])
    if not math.isfinite(eer):
        raise ValueError('Saved best EER must be finite')
    return step, eer
