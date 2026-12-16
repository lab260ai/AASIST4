#!/usr/bin/env python3
"""Apply step-based early stopping to the first run launched before it existed.

This is only for the already-running 2026-09-25 no-augmentation process. Later
runs use Trainer.should_stop_early directly.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

import psutil
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'augmentation-experiments' / 'runs' / 'sequence_20260925'
RUN_NAME = 'augmentation_w2v2x300m_01_no_augmentations'


def completed_validation_count(train_steps: int, eval_interval: int, epoch_steps: int) -> int:
    """Number of EER results expected after all due validations finish."""
    return train_steps // eval_interval + train_steps // epoch_steps


def plateau_reached(train_steps: int, validation_count: int, best_step: int,
                    best_eer: float, latest_eer: float, patience: int,
                    eval_interval: int, epoch_steps: int) -> bool:
    """Wait for the validation result, including an optional epoch-end check."""
    return (
        train_steps - best_step >= patience
        and validation_count >= completed_validation_count(train_steps, eval_interval, epoch_steps)
        and math.isfinite(best_eer)
        and math.isfinite(latest_eer)
        and latest_eer >= best_eer - 1e-5
    )


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def wait_until_gone(pid: int, timeout: int) -> bool:
    def active() -> bool:
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not active():
            return True
        time.sleep(2)
    return not active()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--launcher-pid', type=int, required=True)
    parser.add_argument('--runner-pid', type=int, required=True)
    parser.add_argument('--patience-steps', type=int, default=50000)
    parser.add_argument('--eval-interval', type=int, default=1000)
    parser.add_argument('--epoch-steps', type=int, default=89198)
    parser.add_argument('--poll-seconds', type=int, default=30)
    parser.add_argument('--tmux-session', default='augmentation-experiments')
    args = parser.parse_args()
    if min(args.patience_steps, args.eval_interval, args.epoch_steps, args.poll_seconds) <= 0:
        parser.error('all step counts and poll-seconds must be positive')

    runner = psutil.Process(args.runner_pid)
    launcher = psutil.Process(args.launcher_pid)
    if not any('run_augmentation_experiments.py' in part for part in runner.cmdline()):
        raise RuntimeError(f'PID {runner.pid} is not the augmentation runner')
    if not any('accelerate.commands.launch' in part for part in launcher.cmdline()):
        raise RuntimeError(f'PID {launcher.pid} is not the accelerate launcher')
    runner_started = runner.create_time()
    launcher_started = launcher.create_time()

    run_dir = ROOT / 'outputs' / RUN_NAME / 'run_2026-09-25_20-45-08'
    event_files = list((run_dir / 'logs' / RUN_NAME).glob('events.out.tfevents*'))
    if len(event_files) != 1:
        raise RuntimeError(f'Expected one TensorBoard event file; found {len(event_files)}')
    accumulator = EventAccumulator(str(event_files[0]), size_guidance={'scalars': 0})
    best_path = run_dir / 'checkpoints' / 'best.json'
    monitor_path = STATE / 'early_stop_monitor.json'
    completion_path = STATE / '01.completed.json'

    while True:
        if completion_path.exists():
            print('Experiment 1 already completed; monitor exiting', flush=True)
            return
        if (not runner.is_running() or runner.create_time() != runner_started or
                not launcher.is_running() or launcher.create_time() != launcher_started):
            raise RuntimeError('Original experiment exited before the early-stop threshold')
        accumulator.Reload()
        tags = accumulator.Tags()['scalars']
        if 'train/loss' not in tags or 'train_epoch/all_datasets/eer' not in tags:
            time.sleep(args.poll_seconds)
            continue
        train_steps = len(accumulator.Scalars('train/loss'))
        eers = accumulator.Scalars('train_epoch/all_datasets/eer')
        metadata = json.loads(best_path.read_text())
        best_step = int(metadata['step'])
        best_eer = float(metadata['overall_eer'])
        latest_eer = float(eers[-1].value)
        snapshot = {
            'state': 'watching', 'train_steps': train_steps,
            'completed_validations': len(eers), 'best_step': best_step,
            'best_eer': best_eer, 'steps_without_improvement': train_steps - best_step,
            'threshold_step': best_step + args.patience_steps,
            'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        write_json(monitor_path, snapshot)
        if plateau_reached(train_steps, len(eers), best_step, best_eer, latest_eer,
                           args.patience_steps, args.eval_interval, args.epoch_steps):
            # The TensorBoard scalar is written before the best-checkpoint metadata.
            # Give a newly improved checkpoint time to finish and reread its metadata.
            time.sleep(20)
            refreshed = json.loads(best_path.read_text())
            if int(refreshed['step']) != best_step:
                continue
            print(f'Early stopping experiment 1 at step {train_steps}; '
                  f'best EER {best_eer:.6f} at step {best_step}', flush=True)
            children = [p.pid for p in launcher.children(recursive=True)]
            launcher.send_signal(signal.SIGTERM)
            if not wait_until_gone(launcher.pid, 120):
                raise RuntimeError('Accelerate launcher did not exit after SIGTERM')
            for child_pid in children:
                if not wait_until_gone(child_pid, 60):
                    raise RuntimeError(f'Training child {child_pid} did not exit')
            if not wait_until_gone(runner.pid, 120):
                raise RuntimeError('Original sequence runner did not exit')
            write_json(completion_path, {
                'run_name': RUN_NAME,
                'completion_reason': 'early_stopping',
                'stopped_step': train_steps,
                'best_step': best_step,
                'best_eer': best_eer,
                'patience_steps': args.patience_steps,
                'completed_at': time.time(),
            })
            command = (
                f'cd {shlex.quote(str(ROOT))} && '
                'source /miniconda3/etc/profile.d/conda.sh && '
                'conda activate antispoof3 && set -o pipefail && '
                'python -u scripts/run_augmentation_experiments.py 2>&1 | '
                f'tee -a {shlex.quote(str(STATE / "runner.log"))}; exec bash'
            )
            subprocess.run(['/miniconda3/bin/tmux', 'new-window', '-d', '-t', args.tmux_session,
                            '-n', 'continued', f'bash -c {shlex.quote(command)}'], check=True)
            snapshot.update(state='early_stopped_and_continued', stopped_step=train_steps)
            write_json(monitor_path, snapshot)
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
