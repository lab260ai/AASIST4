"""Opt-in CSV validation, with one inference per unique audio file."""
import csv
from pathlib import Path


def resolve_audio_path(value, audio_root=None):
    path = str(value)
    if not audio_root or not path.startswith('/mnt/datasets/'):
        return path
    relative = path[len('/mnt/datasets/'):]
    aliases = {
        'VoxCeleb2': 'voxceleb2',
        'FMFCC-Adataset': 'FMFCC',
        'Deepfake-Eval-2024': 'Deepfake_eval_2024',
        'j-spaw_ver1': 'j_spaw',
        'petrichorwq-DECRO-dataset-6fc9884': 'DECRO',
        'dataset_spoof_multilingual_nda': 'dataset_spoof_nda',
    }
    first, _, rest = relative.partition('/')
    if first == 'asvspoof5' and rest.startswith('last_eval/'):
        rest = rest[len('last_eval/'):]
    return str(Path(audio_root) / aliases.get(first, first) / rest)


def read_rows(csv_path, audio_root=None):
    labels = {'bonafide': 1, 'real': 1, '1': 1, 'spoof': 0, 'fake': 0, '0': 0}
    with open(csv_path, newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'audio_path', 'label'} <= set(reader.fieldnames or []):
            raise ValueError(f'{csv_path}: expected audio_path,label columns')
        count = 0
        for line, row in enumerate(reader, 2):
            if not row.get('audio_path') or row.get('label') not in labels:
                raise ValueError(f'{csv_path}:{line}: invalid audio path or binary label')
            count += 1
            yield resolve_audio_path(row['audio_path'], audio_root), labels[row['label']]
        if not count:
            raise ValueError(f'{csv_path}: empty CSV')


def validation_manifest(directory, audio_root=None):
    root = Path(directory).expanduser().resolve()
    files = sorted(p for p in root.rglob('*.csv') if p != root / 'bonafide.csv')
    if not files:
        raise ValueError(f'No validation CSVs found in {root}')
    rows, indices, groups = [], {}, {}
    for path in files:
        group = []
        for audio, label in read_rows(path, audio_root):
            if audio not in indices:
                indices[audio] = len(rows)
                rows.append((audio, label))
            idx = indices[audio]
            if rows[idx][1] != label:
                raise ValueError(f'Conflicting validation labels for {audio}')
            group.append(idx)
        groups[path.relative_to(root).with_suffix('').as_posix()] = group
    return rows, groups


def load_csv_validation(config):
    from torch.utils.data import Dataset
    import torch
    import torchaudio
    from utils import load_audio

    rows, groups = validation_manifest(config['val_csv_dir'], config.get('csv_audio_root'))

    class CSVValidationDataset(Dataset):
        csv_groups = groups

        def __len__(self):
            return len(rows)

        def __getitem__(self, idx):
            path, label = rows[idx]
            audio, sr = load_audio(path)
            if audio.ndim == 2:
                audio = audio.mean(dim=0)
            if sr != 16000:
                audio = torchaudio.functional.resample(audio, sr, 16000)
            audio = torchaudio.functional.preemphasis(audio)
            length = int(config.get('max_audio_length', 64600))
            if not audio.numel():
                raise ValueError(f'Empty audio: {path}')
            # Stable center crop makes shared-file scores reproducible across groups.
            if audio.numel() >= length:
                start = (audio.numel() - length) // 2
                audio = audio[start:start + length]
            else:
                audio = audio.repeat((length + audio.numel() - 1) // audio.numel())[:length]
            return audio, label, idx

    return {'__csv_union__': CSVValidationDataset()}
