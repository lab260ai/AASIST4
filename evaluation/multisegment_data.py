"""Reproducible multi-crop input using the original evaluator's audio protocol."""
import hashlib
import random
from pathlib import Path
import sqlite3

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset
from utils import load_audio, pad_random


def prepare_audio(path, sr=16000):
    fallback = 0
    try:
        audio, loaded_sr = load_audio(path)
    except Exception as exc:
        print(f'Error loading {path}: {exc}; using original silence fallback', flush=True)
        audio, loaded_sr, fallback = torch.zeros(1, sr), sr, 1
    if audio.numel() == 0:
        print(f'Warning: Empty audio file found: {path}; using original silence fallback', flush=True)
        audio, loaded_sr, fallback = torch.zeros(1, sr), sr, 2
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if loaded_sr != sr:
        audio = torchaudio.transforms.Resample(loaded_sr, sr)(audio)
    audio = torchaudio.functional.preemphasis(audio)
    if audio.ndim > 1:
        audio = audio.squeeze(0)
    return audio, fallback


def crop_starts(length, window_size, path, seed, count=32, mode='random'):
    available = max(1, length - window_size + 1)
    digest = hashlib.sha256(f'{seed}\0{path}'.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], 'big'))
    unique_count = min(count, available)
    if mode == 'random':
        chosen = rng.sample(range(available), unique_count)
    elif mode == 'uniform':
        chosen = np.linspace(0, available - 1, unique_count).round().astype(np.int64).tolist()
        rng.shuffle(chosen)  # Prefixes span the recording, rather than only its beginning.
    else:
        raise ValueError(f'Unknown crop mode: {mode}')
    return np.asarray([chosen[i % unique_count] for i in range(count)], dtype=np.int64)


def audio_segments(path, window_size=64600, sr=16000, seed=20261004, count=32, mode='random'):
    audio, fallback = prepare_audio(path, sr)
    length = audio.numel()
    starts = crop_starts(length, window_size, path, seed, count, mode)
    unique = list(dict.fromkeys(starts.tolist()))
    if length <= window_size:
        segments = pad_random(audio, window_size).unsqueeze(0)
    else:
        segments = torch.stack([audio[start:start + window_size] for start in unique])
    by_start = {start: i for i, start in enumerate(unique)}
    restore = np.asarray([by_start[int(start)] for start in starts], dtype=np.int64)
    return {'segments': segments, 'restore': restore, 'start_samples': starts,
            'audio_length': length, 'unique_windows': len(unique), 'fallback': fallback}


class MultiSegmentDataset(Dataset):
    def __init__(self, database, settings, total):
        self.database = str(database)
        self.settings = settings
        self.total = total
        self.connection = None

    def __len__(self):
        return self.total

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect(Path(self.database).as_uri() + '?mode=ro', uri=True)
        row = self.connection.execute('SELECT audio_path FROM audios WHERE audio_index=?', (int(index),)).fetchone()
        if row is None:
            raise IndexError(index)
        result = audio_segments(row[0], **self.settings)
        result['audio_index'] = int(index)
        return result


def collate_segments(items):
    return items
