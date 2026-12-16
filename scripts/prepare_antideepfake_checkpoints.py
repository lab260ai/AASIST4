#!/usr/bin/env python3
"""Strictly repackage pinned published native weights for the original evaluator."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prefetch_antideepfake import MODELS, STATE as QUEUE

STATE = ROOT / 'model-experiments/antideepfake_test_evaluation_20261129'
FAIRSEQ_REVISION = '862efab86f649c04ea31545ce28d13c59560113d'


def ensure_fairseq():
    target = ROOT / 'local/vendor/fairseq-antideepfake'
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'fairseq/models/wav2vec/wav2vec2.py').exists():
        revision = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != FAIRSEQ_REVISION:
            raise ValueError('Unexpected native fairseq source revision')
        return
    # Downloads are isolated from the conda environment and never modify it.
    subprocess.run(['git', 'init', '-q', str(target)], check=True)
    subprocess.run(['git', '-C', str(target), 'fetch', '--depth', '1',
                    'https://github.com/facebookresearch/fairseq.git', FAIRSEQ_REVISION], check=True, timeout=600)
    subprocess.run(['git', '-C', str(target), 'checkout', '--detach', '-q', 'FETCH_HEAD'], check=True)


def main():
    os.chdir(ROOT); STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.prepare.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX)
    download_path = QUEUE / 'antideepfake_download.json'
    while True:
        state = json.loads(download_path.read_text()) if download_path.exists() else {}
        if state.get('state') == 'complete':
            break
        if state.get('state') == 'failed':
            raise RuntimeError('AntiDeepfake prefetch failed; see the private download log')
        print('Waiting for the pinned AntiDeepfake downloads to finish', flush=True)
        time.sleep(30)
    ensure_fairseq()
    import torch
    from safetensors import safe_open
    from omegaconf import OmegaConf
    from models.antideepfake import AntiDeepfakeDetector, fairseq_types
    fairseq_types()
    import fairseq.models.wav2vec.wav2vec2 as wav2vec2_module
    torch.set_num_threads(2)
    jobs = []
    for number, definition in enumerate(MODELS, 1):
        ready = next(x for x in state['ready'] if x['model_id'] == definition['model_id'])
        snapshot = Path(ready['snapshot'])
        run = ROOT / 'local/checkpoints/antideepfake_prepared' / definition['size']
        checkpoint = run / 'checkpoints/step_0.pt'; checkpoint.mkdir(parents=True, exist_ok=True)
        config_dir = run / '.hydra'; config_dir.mkdir(exist_ok=True)
        weights = checkpoint / 'pytorch_model_fsdp.bin'; metadata = run / 'preparation.json'
        expected = {**ready, 'fairseq_revision': FAIRSEQ_REVISION,
                    'adapter_sha256': hashlib.sha256((ROOT / 'models/antideepfake.py').read_bytes()).hexdigest(),
                    'preparer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        if not metadata.exists() or not weights.exists():
            # fairseq's random BERT initializer explicitly copies tensors to CPU.
            # No initialization is needed: every tensor is strictly replaced by
            # published weights below. The real inference constructor is unchanged.
            with patch.object(wav2vec2_module, 'init_bert_params', lambda module: None), torch.device('meta'):
                model = AntiDeepfakeDetector(str(snapshot / 'config.json'))
            reference = model.state_dict(); converted = {}; remapped = 0
            with safe_open(str(snapshot / 'model.safetensors'), framework='pt', device='cpu') as source:
                for original in source.keys():
                    key = original.removeprefix('net.')
                    if key != original:
                        remapped += 1
                    if key not in reference or key in converted:
                        raise ValueError(f'Unexpected or duplicate published tensor: {original}')
                    tensor = source.get_tensor(original)
                    if tensor.shape != reference[key].shape:
                        raise ValueError(f'Published tensor shape mismatch: {key}')
                    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                        raise ValueError(f'Non-finite published tensor: {key}')
                    converted[key] = tensor
            if set(converted) != set(reference):
                raise ValueError(f'Missing published tensors: {set(reference) - set(converted)}')
            model.load_state_dict(converted, strict=True, assign=True)
            temporary = weights.with_suffix('.tmp'); torch.save(converted, temporary); temporary.replace(weights)
            metadata.write_text(json.dumps({'signature': expected, 'tensor_count': len(converted),
                'removed_net_prefix_count': remapped, 'strict_load': True, 'all_tensors_finite': True,
                'parameter_elements': sum(t.numel() for t in converted.values())}, indent=2) + '\n')
            del model, converted, reference
        elif json.loads(metadata.read_text())['signature'] != expected:
            raise ValueError('Prepared AntiDeepfake checkpoint inputs changed')
        cfg = OmegaConf.create({'model': {'_target_': 'models.antideepfake.AntiDeepfakeDetector',
            'config_path': str(snapshot / 'config.json')}, 'train': {'compile_model': False,
            'fsdp_buffer_dtype': 'float32', 'seed': None}})
        OmegaConf.save(cfg, config_dir / 'config.yaml')
        jobs.append({'experiment': number, 'profile': 'antideepfake_' + definition['size'] + ('_nda' if number == 1 else ''),
            'run_name': 'external_antideepfake_' + definition['size'], 'checkpoint': str(checkpoint),
            'best_step': 0, 'validation_eer_percent': None, 'model_id': definition['model_id'],
            'source_revision': definition['revision'], 'published_weights_sha256': ready['weights_sha256'],
            'hf_cache': str(ROOT / 'local/checkpoints/huggingface_antideepfake'),
            'evaluation_entrypoint': 'evaluation/precision_aware_evaluation.py',
            'inference_param_dtype': 'bfloat16', 'inference_buffer_dtype': 'float32',
            'waveform_normalization': 'per-clip LayerNorm before FSDP input casting',
            'evaluation_batch_size': 8 if definition['size'] == '2b' else 16, 'evaluation_seed': 42,
            'model_config_sha256': hashlib.sha256((config_dir / 'config.yaml').read_bytes()).hexdigest(),
            'weights_size': weights.stat().st_size, 'weights_mtime_ns': weights.stat().st_mtime_ns})
    p = STATE / 'prepared_checkpoints.json'; p.write_text(json.dumps(jobs, indent=2) + '\n')
    print('Prepared strict published AntiDeepfake checkpoints:', [job['profile'] for job in jobs], flush=True)


if __name__ == '__main__':
    main()
