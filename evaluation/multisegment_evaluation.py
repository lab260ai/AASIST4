"""Independent GPU workers scoring each unique audio's 32 deterministic crops."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from evaluation.multisegment_data import MultiSegmentDataset, collate_segments


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def forward_windows(model, windows, device):
    if hasattr(model.ssl_encoder, 'extract_feats'):
        inputs = model.ssl_encoder.extract_feats(windows)
        inputs = {key: value.to(device) for key, value in inputs.items()}
    else:
        inputs = windows.to(device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(inputs)
    if result.shape != (len(windows), 2):
        raise RuntimeError(f'Expected two class scores per segment, got {result.shape}')
    if not torch.isfinite(result).all():
        raise RuntimeError('Non-finite segment scores')
    return result.float().cpu()


def tune_batch(model, device, window_size, output, signature, rank):
    path = output / f'batch_tuning.rank{rank}.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['signature'] == signature:
            return previous['selected_batch_size']
    capacity = torch.cuda.get_device_properties(device).total_memory
    trials = []
    selected = None
    # Probe the actual model and its feature extractor, rather than estimating from parameter count.
    for size in [1, 2, 4, 8, 16, 32, 64, 128]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        try:
            x = torch.linspace(-0.1, 0.1, window_size).repeat(size, 1)
            y = forward_windows(model, x, device)
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            trial = {'batch_size': size, 'status': 'ok', 'peak_bytes': peak,
                     'seconds': time.monotonic() - start}
            del x, y
            trials.append(trial)
            if peak > 0.80 * capacity:
                break
            selected = size
        except torch.cuda.OutOfMemoryError:
            trials.append({'batch_size': size, 'status': 'oom'})
            gc.collect()
            torch.cuda.empty_cache()
            break
    if selected is None:
        raise RuntimeError('The model cannot run one segment within the GPU memory budget')
    atomic_json(path, {'signature': signature, 'rank': rank, 'device': torch.cuda.get_device_name(device),
                       'capacity_bytes': capacity, 'selected_batch_size': selected, 'trials': trials})
    print(json.dumps({'rank': rank, 'selected_batch_size': selected, 'trials': trials}), flush=True)
    return selected


def infer_windows(model, windows, device, batch_size):
    outputs, position = [], 0
    while position < len(windows):
        try:
            end = min(position + batch_size, len(windows))
            outputs.append(forward_windows(model, windows[position:end], device))
            position = end
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            gc.collect()
            torch.cuda.empty_cache()
            print(f'Reducing segment batch size to {batch_size} after OOM', flush=True)
    return torch.cat(outputs).numpy(), batch_size


def validate_chunk(path, start, end, signature):
    try:
        with np.load(path) as data:
            return (str(data['signature']) == signature
                    and np.array_equal(data['audio_indices'], np.arange(start, end))
                    and data['scores'].shape == (end - start, 32, 2)
                    and data['start_samples'].shape == (end - start, 32)
                    and np.isfinite(data['scores']).all())
    except (OSError, ValueError, KeyError):
        return False


def save_chunk(path, records, signature):
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as handle:
        np.savez(handle, signature=np.asarray(signature),
                 audio_indices=np.asarray([r['audio_index'] for r in records], dtype=np.int64),
                 scores=np.stack([r['scores'] for r in records]).astype(np.float32),
                 start_samples=np.stack([r['start_samples'] for r in records]),
                 audio_lengths=np.asarray([r['audio_length'] for r in records], dtype=np.int64),
                 unique_windows=np.asarray([r['unique_windows'] for r in records], dtype=np.uint8),
                 fallback=np.asarray([r['fallback'] for r in records], dtype=np.uint8))
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--signature', required=True)
    parser.add_argument('--probe-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    rank, world = int(os.environ.get('LOCAL_RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint)
    manifest = json.loads(Path(args.manifest).read_text())
    signature = args.signature
    cfg = OmegaConf.load(checkpoint.parent.parent / '.hydra/config.yaml')
    print(f'Rank {rank}: loading saved model configuration and {checkpoint}', flush=True)
    model = instantiate(cfg.model)
    weights = torch.load(checkpoint / 'pytorch_model_fsdp.bin', map_location='cpu', weights_only=True, mmap=True)
    if all(key.startswith('_orig_mod.') for key in weights):
        weights = {key.removeprefix('_orig_mod.'): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    del weights
    model.requires_grad_(False).eval()
    # The original evaluator uses FSDP's BF16 parameter/compute policy.
    model.to(device=device, dtype=torch.bfloat16)
    gc.collect()
    print(f'Rank {rank}: checkpoint loaded strictly; BF16 inference ready', flush=True)
    settings = manifest['crop_settings']
    batch_size = tune_batch(model, device, settings['window_size'], output, signature, rank)
    if args.probe_only:
        return
    count, chunk_size = manifest['unique_audio_count'], manifest['chunk_size']
    chunk_dir = output / 'chunks'
    chunk_dir.mkdir(exist_ok=True)
    chunk_ids, indices = [], []
    skipped = 0
    for chunk in range(rank, math.ceil(count / chunk_size), world):
        start, end = chunk * chunk_size, min(count, (chunk + 1) * chunk_size)
        path = chunk_dir / f'{chunk:07d}.npz'
        if path.exists() and validate_chunk(path, start, end, signature):
            skipped += end - start
            continue
        chunk_ids.append(chunk)
        indices.extend(range(start, end))
    atomic_json(output / f'progress.rank{rank}.json', {'rank': rank, 'state': 'running', 'completed_audio': skipped,
                                                    'selected_batch_size': batch_size})
    if not indices:
        atomic_json(output / f'progress.rank{rank}.json', {'rank': rank, 'state': 'complete',
                                                        'completed_audio': skipped, 'selected_batch_size': batch_size})
        return
    dataset = MultiSegmentDataset(manifest['audio_database'], settings, count)
    loader = DataLoader(dataset, batch_size=16, sampler=indices, num_workers=args.workers,
                        collate_fn=collate_segments, persistent_workers=args.workers > 0)
    buffer, completed, calls, started = [], skipped, 0, time.monotonic()
    for items in loader:
        windows = torch.cat([item['segments'] for item in items])
        scores, batch_size = infer_windows(model, windows, device, batch_size)
        position = 0
        for item in items:
            size = len(item['segments'])
            item['scores'] = scores[position:position + size][item['restore']]
            position += size
            del item['segments'], item['restore']
            buffer.append(item)
        calls += len(windows)
        current = buffer[0]['audio_index'] // chunk_size
        expected = min(chunk_size, count - current * chunk_size)
        if len(buffer) == expected:
            save_chunk(chunk_dir / f'{current:07d}.npz', buffer, signature)
            completed += len(buffer)
            buffer = []
            atomic_json(output / f'progress.rank{rank}.json', {
                'rank': rank, 'state': 'running', 'completed_audio': completed,
                'selected_batch_size': batch_size, 'unique_window_forwards': calls,
                'seconds': time.monotonic() - started,
                'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    if buffer:
        raise RuntimeError('Incomplete chunk at end of worker')
    atomic_json(output / f'progress.rank{rank}.json', {'rank': rank, 'state': 'complete',
                                                    'completed_audio': completed, 'selected_batch_size': batch_size,
                                                    'unique_window_forwards': calls, 'seconds': time.monotonic() - started})
    print(f'Rank {rank} complete: {completed} audios, {calls} unique crop forwards', flush=True)


if __name__ == '__main__':
    main()
