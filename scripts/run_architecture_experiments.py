#!/usr/bin/env python3
"""Sequential 10-epoch architecture experiments; launch inside antispoof3."""
import argparse
import csv
import fcntl
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('csv_validation', ROOT / 'data/csv_validation.py')
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


def experiments():
    paths = list((ROOT / 'tts-architecture-experiments/train').rglob('train.csv'))
    paths.sort(key=lambda p: int(p.parent.name.split('_', 1)[0]))
    if [int(p.parent.name.split('_', 1)[0]) for p in paths] != list(range(1, 37)):
        raise ValueError('Expected exactly experiments 01 through 36')
    return paths


def decodable_path(path, destination):
    """Use existing OPUS copies, or locally decode unsupported M4A to WAV."""
    source = Path(path)
    if source.suffix.lower() != '.m4a' or not source.is_file():
        return path
    opus = source.with_suffix('.opus')
    if opus.is_file():
        return str(opus)
    stamp = f'{source}:{source.stat().st_size}:{source.stat().st_mtime_ns}'
    key = hashlib.sha256(stamp.encode()).hexdigest()
    cache = destination.parent / 'decoded_audio'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f'{key}.wav'
    if not target.exists():
        temporary = cache / f'{key}.tmp.wav'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(source),
                        '-vn', '-c:a', 'pcm_f32le', str(temporary)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        temporary.replace(target)
    return str(target)


def prepare(source, destination, audio_root, existence):
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    missing = []
    with source.open(newline='') as stream, destination.open('w', newline='') as out:
        reader = csv.DictReader(stream)
        if not {'audio_path', 'label'} <= set(reader.fieldnames or []):
            raise ValueError(f'Invalid CSV columns: {source}')
        writer = csv.DictWriter(out, fieldnames=['audio_path', 'label'])
        writer.writeheader()
        for row in reader:
            original = row['audio_path']
            if original.startswith('/mnt/datasets/raw_tts_examples_ru/'):
                counts['excluded_raw_tts_examples_ru'] += 1
                continue
            if original.startswith('/mnt/drive2_8tb/multilingual_mtuci_speech/'):
                counts['excluded_multilingual_mtuci_speech'] += 1
                continue
            path = manifest.resolve_audio_path(original, audio_root)
            decoded = decodable_path(path, destination)
            if decoded != path:
                counts['mapped_m4a'] += 1
            path = decoded
            if path not in existence:
                existence[path] = Path(path).is_file()
            if not existence[path]:
                missing.append((original, path))
                continue
            if row['label'] not in ('bonafide', 'spoof', 'real', 'fake', '0', '1'):
                raise ValueError(f'Invalid label in {source}: {row["label"]}')
            writer.writerow({'audio_path': path, 'label': row['label']})
            counts['retained'] += 1
    if missing:
        report = destination.with_suffix('.missing.tsv')
        with report.open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['original_path', 'resolved_path'])
            writer.writerows(missing)
        raise FileNotFoundError(f'{source}: {len(missing)} unresolved rows; see {report}')
    if not counts['retained']:
        raise ValueError(f'No rows remain in {source}')
    print(f'Prepared {source.relative_to(ROOT)}: {dict(counts)}', flush=True)
    return dict(counts)


def update_env(values):
    env_path = ROOT / '.env'
    lines = env_path.read_text().splitlines()
    found = set()
    for i, line in enumerate(lines):
        match = re.match(r'^(?:export\s+)?([A-Za-z_][A-Za-z_0-9]*)=', line)
        if match and match[1] in values:
            key = match[1]
            lines[i] = f'{key}={shlex.quote(str(values[key]))}'
            found.add(key)
    lines.extend(f'{key}={shlex.quote(str(value))}' for key, value in values.items() if key not in found)
    temporary = env_path.with_name('.env.architecture.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write('\n'.join(lines) + '\n')
    os.chmod(temporary, env_path.stat().st_mode & 0o777)
    temporary.replace(env_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-dir', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume-checkpoint', type=Path, help='Resume the first incomplete experiment from its best checkpoint')
    parser.add_argument('--audio-root', default='/data/additional/DATASETS/audio')
    args = parser.parse_args()
    os.chdir(ROOT)
    state = args.state_dir.resolve()
    state.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'tts-architecture-experiments/.runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = state / 'status.json'

    def status(**values):
        values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        status_path.write_text(json.dumps(values, indent=2) + '\n')
        print(json.dumps(values), flush=True)

    try:
        if Path(os.environ.get('CONDA_PREFIX', '')).name != 'antispoof3':
            raise RuntimeError('Activate conda antispoof3 before running this script')
        if not re.search(r'^MAX_EPOCHS=[\"\x27]?10[\"\x27]?\s*$', (ROOT / '.env').read_text(), re.M):
            raise ValueError('Expected MAX_EPOCHS=10 in .env')
        paths = experiments()
        resume_checkpoint = args.resume_checkpoint.resolve() if args.resume_checkpoint else None
        (state / 'experiments.json').write_text(json.dumps([str(p) for p in paths], indent=2))
        status(state='preparing_validation')
        existence = {}
        val_root = ROOT / 'tts-architecture-experiments/val'
        prepared_val = state / 'prepared/val'
        for source in sorted(val_root.rglob('*.csv')):
            if source == val_root / 'bonafide.csv':
                continue
            prepare(source, prepared_val / source.relative_to(val_root), args.audio_root, existence)
        manifest.validation_manifest(prepared_val)
        for source in paths:
            number = int(source.parent.name.split('_', 1)[0])
            run_name = 'tts_arch_' + '_'.join(source.parent.relative_to(ROOT / 'tts-architecture-experiments/train').parts)
            done = state / f'{number:02d}.completed.json'
            if done.exists():
                print(f'Skipping completed {run_name}', flush=True)
                continue
            status(state='preparing_train', experiment=number, run_name=run_name)
            prepared_train = state / 'prepared/train' / source.parent.name / 'train.csv'
            prepare(source, prepared_train, args.audio_root, existence)
            if args.prepare_only:
                continue
            backup = state / '.env.before-loop'
            if not backup.exists():
                fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'w') as stream:
                    stream.write((ROOT / '.env').read_text())
            update_env({'TRAIN_SINGLE_CSV': prepared_train, 'VAL_CSV_DIR': prepared_val,
                        'WANDB_RUN_NAME': run_name, 'MLOP_RUN': run_name})
            launch = ['./train/train.sh']
            if resume_checkpoint is not None:
                run_dir = resume_checkpoint.parent.parent
                if run_dir.parent.name != run_name:
                    raise ValueError(f'Resume checkpoint belongs to another experiment: {resume_checkpoint}')
                if not (resume_checkpoint / 'optimizer.bin').is_file():
                    raise ValueError(f'Resume checkpoint is missing optimizer state: {resume_checkpoint}')
                launch += [f'continue_from_checkpoint={resume_checkpoint}', f'hydra.run.dir={run_dir}']
            status(state='running', experiment=number, run_name=run_name,
                   resume_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
            # Use the project's launcher, which sources .env before Accelerate.
            with (state / f'{number:02d}.log').open('a') as log:
                result = subprocess.run(launch, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Experiment {number:02d} exited {result.returncode}; see {state / f"{number:02d}.log"}')
            done.write_text(json.dumps({'run_name': run_name, 'completed_at': time.time()}))
            resume_checkpoint = None
        status(state='prepared' if args.prepare_only else 'complete')
    except KeyboardInterrupt:
        status(state='interrupted')
        raise
    except Exception as exc:
        status(state='blocked', error=str(exc))
        raise


if __name__ == '__main__':
    main()
