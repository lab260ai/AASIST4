#!/usr/bin/env python3
"""One independent FP32 replica. Calls pinned authors' model code directly."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'local/vendor/external-native-deps'))
from scripts.external_native_common import (STATE, AUTHOR_ROOT, FAIRSEQ_ROOT, JOBS,
    atomic_json, timestamp, weights_path, source_dir, ssl_config, label)

FIELDS = ['row_index', 'audio_path', 'logit_spoof', 'logit_bonafide',
          'score_spoof', 'score_bonafide', 'label', 'status', 'error', 'duration_seconds', 'device']


def author_package(job):
    name = '_external_author_' + job['profile']
    if name not in sys.modules:
        module = types.ModuleType(name); module.__path__ = [str(source_dir(job))]
        sys.modules[name] = module
    return name


def author_extractor(job):
    module = importlib.import_module(author_package(job) + '.feature_extraction_antispoofing')
    return module.AntispoofingFeatureExtractor()


def load_model(job, device):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    torch.set_default_dtype(torch.float32)
    if job['family'] == 'antideepfake':
        for name, value in [('float', float), ('int', int), ('bool', bool), ('complex', complex)]:
            if name not in np.__dict__:setattr(np, name, value)
        sys.path.insert(0, str(FAIRSEQ_ROOT)); sys.path.insert(0, str(AUTHOR_ROOT))
        import fairseq
        if not Path(fairseq.__file__).resolve().is_relative_to(FAIRSEQ_ROOT):
            raise RuntimeError('The pinned native fairseq was not imported')
        from models.W2V import Model
        import fairseq.models.wav2vec.wav2vec2 as wav2vec2
        # Meta initialization does not alter inference. Every tensor is strictly
        # replaced by the published checkpoint, avoiding random-weight allocation.
        with patch.object(wav2vec2, 'init_bert_params', lambda module: None), torch.device('meta'):
            model = Model(job['backbone'])
        state = load_file(str(weights_path(job)), device='cpu')
    else:
        from transformers import Wav2Vec2Config
        module = importlib.import_module(author_package(job) + '.backbone')
        config = Wav2Vec2Config.from_json_file(str(ssl_config(job)))
        def local_config(name, *args, **kwargs):
            if name != job['ssl_repo']:raise ValueError('Unexpected author SSL config request')
            return config
        # Only replace the network config lookup with that exact pinned local
        # config. The authors' backbone and Conformer source run unchanged.
        with patch.object(Wav2Vec2Config, 'from_pretrained', side_effect=local_config), torch.device('meta'):
            model = getattr(module, job['backbone'])()
        published = torch.load(weights_path(job), map_location='cpu', weights_only=True, mmap=True)
        state = {key.removeprefix('backbone.'): value for key, value in published.items()}
        if len(state) != len(published):raise ValueError('Duplicate DF Arena tensor keys')
    model.load_state_dict(state, strict=True, assign=True)
    count = sum(t.numel() for t in state.values())
    tensor_count = len(state)
    model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    del state
    return model, dict(strict_load=True, tensor_count=tensor_count, parameter_elements=count,
                       model_class=type(model).__module__ + '.' + type(model).__name__,
                       parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}))


def load_waveform(path, family, extractor=None):
    """The authors' two distinct input paths, with no project augmentations."""
    import torch
    if family == 'antideepfake':
        import torchaudio
        wav, sample_rate = torchaudio.load(path)
        wav = wav.mean(dim=0)
        duration = wav.numel() / sample_rate
        if not wav.numel():raise ValueError('Empty audio')
        if sample_rate != 16000:
            wav = torchaudio.functional.resample(wav, sample_rate, new_freq=16000)
        if wav.numel() < 400:raise ValueError('Audio shorter than the author SSL convolution receptive field (400 samples)')
        with torch.no_grad():wav = torch.nn.functional.layer_norm(wav, wav.shape)
        wav = wav.unsqueeze(0)
    else:
        import librosa
        wav, sample_rate = librosa.load(path, sr=16000)
        duration = len(wav) / sample_rate
        if not len(wav):raise ValueError('Empty audio')
        wav = extractor(wav)['input_values']
    if not torch.isfinite(wav).all():raise ValueError('Non-finite audio')
    return wav, duration


def infer(model, wave, family, device):
    import torch
    with torch.no_grad():
        data = wave.to(device=device, dtype=torch.float32)
        output = model(data, inference=True) if family == 'antideepfake' else model(data)
        logits = output.detach().float().cpu()
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError('Invalid author model output')
        probabilities = torch.nn.functional.softmax(logits, dim=1)
        return logits[0].tolist(), probabilities[0].tolist()


def resume_count(path, frame, rank, world):
    """Resume a flushed prefix; reject another dataset or shard ordering."""
    import pandas as pd
    import numpy as np
    if not path.exists():return 0
    with path.open('rb+') as stream:
        stream.seek(0, 2); size = stream.tell()
        if size:
            stream.seek(max(0, size - 65536)); tail = stream.read()
            if not tail.endswith(b'\n'):
                boundary = tail.rfind(b'\n')
                if boundary < 0:raise ValueError('Incomplete CSV header')
                stream.truncate(max(0, size - 65536) + boundary + 1)
    saved = pd.read_csv(path)
    expected = frame.iloc[rank:rank + world * len(saved):world]
    if (len(expected) != len(saved) or
        not np.array_equal(saved.row_index.to_numpy(), expected.index.to_numpy()) or
        saved.audio_path.tolist() != expected.audio_path.tolist() or
        saved.label.tolist() != expected.label.map(label).tolist()):
        raise ValueError(f'Resume CSV does not match source: {path}')
    return len(saved)


def prepare_rows(rows, family, extractor):
    """Bounded CPU prefetch; CUDA model operations remain in the main thread."""
    def prepare(row):
        try:
            wave, duration = load_waveform(row['audio_path'], family, extractor)
            return row, wave, duration, None
        except Exception as exc:
            return row, None, None, f'{type(exc).__name__}: {exc}'.replace('\n', ' ').replace('\r', ' ')
    with ThreadPoolExecutor(max_workers=2) as pool:
        source = iter(rows); pending = deque()
        for _ in range(4):
            row = next(source, None)
            if row is not None:pending.append(pool.submit(prepare, row))
        while pending:
            result = pending.popleft().result()
            row = next(source, None)
            if row is not None:pending.append(pool.submit(prepare, row))
            yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=int, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import pandas as pd
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    job = JOBS[args.job - 1]; output = STATE / f"{job['number']:02d}"
    output.mkdir(exist_ok=True)
    manifest = json.loads((STATE / 'manifest.json').read_text())
    signature = manifest['sha256']
    model, metadata = load_model(job, device)
    metadata.update(rank=args.rank, world=args.world, device_name=torch.cuda.get_device_name(),
                    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, torch_version=torch.__version__)
    atomic_json(output / f"{'smoke' if args.smoke else 'load_rank' + str(args.rank)}.json", metadata)
    extractor = author_extractor(job) if job['family'] == 'df_arena' else None
    if args.smoke:
        dataset = manifest['datasets'][0]
        frame = pd.read_csv(dataset['annot_path'])
        examples = pd.concat([part.head(2) for _, part in frame.groupby('label')])
        records = []
        for _, row in examples.iterrows():
            wave, duration = load_waveform(row.audio_path, job['family'], extractor)
            logits, probabilities = infer(model, wave, job['family'], device)
            records.append(dict(audio_path=row.audio_path, input_samples=wave.shape[-1],
                duration_seconds=duration, logits=logits, probabilities=probabilities))
        atomic_json(output / 'smoke.json', dict(**metadata, examples=records, status='passed'))
        return
    started = time.monotonic(); total = invalid = 0
    for dataset in manifest['datasets']:
        subset = dataset['subset']; frame = pd.read_csv(dataset['annot_path'])
        directory = output / 'parts' / subset; directory.mkdir(parents=True, exist_ok=True)
        part = directory / f'rank{args.rank}.csv'
        count = resume_count(part, frame, args.rank, args.world)
        expected = len(frame.iloc[args.rank::args.world])
        done = directory / f'rank{args.rank}.completed.json'
        if done.exists():
            saved = json.loads(done.read_text())
            if saved != dict(signature=signature, rows=expected) or count != expected:
                raise ValueError('Completed shard signature changed')
            total += count; continue
        rows = [dict(row_index=int(index), audio_path=row.audio_path, label=label(row.label))
                for index, row in frame.iloc[args.rank + args.world * count::args.world].iterrows()]
        with part.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if part.stat().st_size == 0:writer.writeheader()
            for row, wave, duration, error in prepare_rows(rows, job['family'], extractor):
                record = dict(**row, status='invalid_audio' if error else 'ok', error=error or '',
                              duration_seconds=duration, device='cuda')
                if error:
                    invalid += 1
                else:
                    retry_on_cpu = False
                    try:
                        logits, probabilities = infer(model, wave, job['family'], device)
                    except torch.cuda.OutOfMemoryError:
                        retry_on_cpu = True
                    if retry_on_cpu:
                        # Preserve the full author input and FP32 numerics on CPU.
                        # Leave the exception scope first so its GPU temporaries
                        # and traceback are released before moving the model.
                        torch.cuda.empty_cache(); model.to('cpu'); torch.cuda.empty_cache()
                        logits, probabilities = infer(model, wave, job['family'], 'cpu')
                        record['device'] = 'cpu'; model.to(device)
                    record.update(logit_spoof=logits[0], logit_bonafide=logits[1],
                                  score_spoof=probabilities[0], score_bonafide=probabilities[1])
                writer.writerow(record); count += 1; total += 1
                if count % 16 == 0:stream.flush()
                if count % 64 == 0 or count == expected:
                    stream.flush()
                    atomic_json(output / f'progress_rank{args.rank}.json', dict(state='running',
                        profile=job['profile'], subset=subset, subset_rows=count, subset_total=expected,
                        processed_this_launch=total, invalid_this_launch=invalid,
                        elapsed_seconds=time.monotonic()-started, updated_at=timestamp()))
            stream.flush(); os.fsync(stream.fileno())
        if count != expected:raise ValueError('Incomplete shard')
        atomic_json(done, dict(signature=signature, rows=expected))
    atomic_json(output / f'worker_rank{args.rank}.completed.json', dict(signature=signature, updated_at=timestamp()))


if __name__ == '__main__':
    main()
