"""Independent frozen-SSL replay; never modifies the running model/checkpoint."""
import copy
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'evaluation'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from hydra.utils import instantiate
from omegaconf import OmegaConf
import models
from dataset import EvalDataset
from utils.formating import format_label
from utils.evaluation_utils import calculate_minDCF_EER_CLLR

STATE = ROOT / 'finetuning-experiments/runs/sequence_20261107'
OUT = STATE / 'frozen_diagnostic'


def metric(outputs, labels):
    outputs = outputs.float(); y = np.asarray(labels)
    raw = outputs[:, 1].numpy(); margin = (outputs[:, 1] - outputs[:, 0]).numpy()
    probabilities = outputs.softmax(-1)[:, 1].numpy()
    return {'eer_raw_logit1': calculate_minDCF_EER_CLLR(raw, y)[1],
            'eer_margin': calculate_minDCF_EER_CLLR(margin, y)[1],
            'eer_softmax': calculate_minDCF_EER_CLLR(probabilities, y)[1],
            'accuracy': float((outputs.argmax(-1).numpy() == y).mean()),
            'cross_entropy': float(nn.functional.cross_entropy(outputs, torch.tensor(y))),
            'mean_raw_by_class': {str(k): float(raw[y == k].mean()) for k in (0, 1)},
            'mean_margin_by_class': {str(k): float(margin[y == k].mean()) for k in (0, 1)}}


def main():
    torch.set_num_threads(4); random.seed(20261110); np.random.seed(20261110); torch.manual_seed(20261110)
    OUT.mkdir(exist_ok=True)
    status = json.loads((STATE / 'status.json').read_text()); run = Path(status['output_directory'])
    best = json.loads((run / 'checkpoints/best.json').read_text())
    cfg = OmegaConf.load(run / '.hydra/config.yaml')
    cfg.model.config.ssl_encoder.params.model_name_or_path = '/data/home/maslov/.cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/snapshots/1a640f32ac3e39899438a2931f9924c02f080a54'
    model = instantiate(cfg.model)
    saved = torch.load(run / 'checkpoints' / best['checkpoint'] / 'pytorch_model_fsdp.bin', map_location='cpu', weights_only=False, mmap=True)
    saved = {k.removeprefix('_orig_mod.'): v for k, v in saved.items()}
    model.load_state_dict(saved, strict=True); del saved
    device = torch.device('cuda', 5); model.to(device); model.eval()
    head_buffers = {n: b.detach().clone() for n, b in model.named_buffers() if not n.startswith('ssl_encoder.')}
    modes = ('eval', 'eval_bridge_dropout', 'eval_all_head_dropout', 'batchnorm_batch_stats', 'head_train')
    report = {'checkpoint': str(run / 'checkpoints' / best['checkpoint']), 'samples_per_class': 128,
              'note': 'Diagnostic only: balanced small replay, not official full validation; no data used for training', 'datasets': {}}
    for role, source in [('validation', ROOT / 'local/metadata_dev/asvspoof2019_dev.csv'),
                         ('train_clean', ROOT / 'local/metadata/asvspoof2019_train.csv')]:
        if not source.exists():continue
        frame = pd.read_csv(source); y = frame.label.map(format_label)
        frame = pd.concat([frame[y == k].sample(n=min(128, int((y == k).sum())), random_state=123) for k in (0, 1)])
        frame = frame.sample(frac=1, random_state=456).reset_index(drop=True)
        csv_path = OUT / f'{role}_sample.csv'; frame.to_csv(csv_path, index=False)
        data = EvalDataset(str(csv_path), {'sr': 16000, 'window_size': 64600, 'use_tta': False, 'window_slicing': False})
        features, labels = [], []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for audio, label, _ in DataLoader(data, batch_size=8, num_workers=2):
                features.append(model.ssl_encoder(audio.to(device)).cpu()); labels.extend(label.tolist())
        features = torch.cat(features)
        torch.save({'features': features, 'labels': torch.tensor(labels), 'audio_paths': frame.audio_path.tolist()}, OUT / f'{role}_features.pt')
        print(role, 'features', list(features.shape), 'feature std', float(features.float().std()), flush=True)
        result = {}
        for mode in modes:
            model.eval()
            for name, b in model.named_buffers():
                if name in head_buffers:b.copy_(head_buffers[name])
            if mode == 'eval_bridge_dropout':
                model.bridge.train()
            elif mode == 'eval_all_head_dropout':
                for name, module in model.named_modules():
                    if not name.startswith('ssl_encoder.') and isinstance(module, nn.Dropout):module.train()
            elif mode == 'batchnorm_batch_stats':
                for module in model.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.train(); module.momentum = 0.
            elif mode == 'head_train':
                model.train()
            assert not model.ssl_encoder.training
            outputs = []
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for chunk in features.split(32):outputs.append(model.aasist(model.bridge(chunk.to(device))).float().cpu())
            outputs = torch.cat(outputs); result[mode] = metric(outputs, labels)
            np.savez(OUT / f'{role}_{mode}_scores.npz', logits=outputs.numpy(), labels=np.asarray(labels), audio_path=frame.audio_path.to_numpy(dtype=str))
            print(role, mode, json.dumps(result[mode]), flush=True)
        report['datasets'][role] = result
        (OUT / 'replay.json').write_text(json.dumps(report, indent=2) + '\n')
    # Recalibration is a diagnostic on train samples only. It never changes the
    # original checkpoint or the scores used to select a training checkpoint.
    if (OUT / 'train_clean_features.pt').exists():
        train = torch.load(OUT / 'train_clean_features.pt', weights_only=False)
        validation = torch.load(OUT / 'validation_features.pt', weights_only=False)
        report['calibration'] = {}
        for dropout in (False, True):
            model.eval()
            for name, b in model.named_buffers():
                if name in head_buffers:b.copy_(head_buffers[name])
            for name, module in model.named_modules():
                if name.startswith('ssl_encoder.'):continue
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.reset_running_stats(); module.momentum = None; module.train()
                elif isinstance(module, nn.Dropout):module.train(dropout)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for chunk in train['features'].split(32):model.aasist(model.bridge(chunk.to(device)))
            model.eval(); outputs = []
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for chunk in validation['features'].split(32):outputs.append(model.aasist(model.bridge(chunk.to(device))).float().cpu())
            key = 'train_calibration_dropout_on' if dropout else 'train_calibration_dropout_off'
            report['calibration'][key] = metric(torch.cat(outputs), validation['labels'].numpy())
            print(key, json.dumps(report['calibration'][key]), flush=True)
        (OUT / 'replay.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':main()
